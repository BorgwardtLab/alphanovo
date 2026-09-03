"""Validated precision curves, bootstrap bands, and availability reporting."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger

from experiments.benchmark.export_psm import CFG as PSM_CFG
from experiments.benchmark.export_psm import PSM_STATUSES, psm_artifact_status
from experiments.benchmark.registry import DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.staging import count_mgf_spectra, normalize_species, prediction_dir

AvailabilityStatus = Literal[
    "observed",
    "missing_export",
    "missing_species",
    "unsweepable",
    "insufficient_variation",
    "not_evaluated",
]
_AVAILABILITY_COLUMNS = ["dataset", "species", "model", "status", "detail"]
UNSWEEPABLE_PR_MODELS = frozenset({"RNoVA"})


_REQUIRED_COLUMNS = {"species", "is_correct", "score"}


@dataclass(frozen=True)
class PrCurveCatalog:
    """Species-specific PR curves and explicit availability states."""

    curves: dict[str, dict[str, dict[str, pd.DataFrame]]]
    availability: pd.DataFrame


@dataclass(frozen=True)
class PrCurveRequirements:
    """Expected inputs and validation policy for precision curves.

    Parameters
    ----------
    expected_species : mapping, optional
        Expected species per cell.
    require_complete : bool, default=False
        Require complete species coverage, exact spectrum denominators, and
        observed export statuses.
    expected_models : mapping, optional
        Expected sweepable models per cell. Required in strict mode.
    expected_counts : mapping, optional
        Exact per-cell, per-species spectrum counts. Strict mode reads
        manifest metadata when these counts are not supplied.
    evaluated_pairs : collection of tuple, optional
        Model/cell pairs known to have benchmark metrics. Other pairs are
        reported as ``not_evaluated`` in permissive mode.
    """

    expected_species: Mapping[str, Collection[str]] | None = None
    require_complete: bool = False
    expected_models: Mapping[str, Collection[str]] | None = None
    expected_counts: Mapping[str, Mapping[str, int]] | None = None
    evaluated_pairs: Collection[tuple[str, str]] | None = None


@dataclass(frozen=True)
class PrBootstrapConfig:
    """Configure pointwise precision-curve confidence bands.

    Parameters
    ----------
    num_replicates : int, default=5000
        Number of stratified spectrum-bootstrap replicates.
    confidence_level : float, default=0.95
        Central pointwise interval coverage.
    seed : int, default=42
        Base seed. Each dataset, panel, and model receives a deterministic
        derived seed.
    """

    num_replicates: int = 5000
    confidence_level: float = 0.95
    seed: int = 42

    def __post_init__(self) -> None:
        if self.num_replicates < 2:
            raise ValueError("num_replicates must be at least two")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be between zero and one")


@dataclass(frozen=True)
class PrCurveSettings:
    """Configure precision-curve resolution, uncertainty, and parallelism.

    Parameters
    ----------
    n_points : int, default=200
        Maximum tied confidence thresholds retained per curve.
    bootstrap : PrBootstrapConfig, optional
        Spectrum-bootstrap configuration. ``None`` omits confidence bands.
    workers : int, default=1
        Processes used to build per-model curves. Every curve's bootstrap seed is
        derived from its own ``cell/species/model`` key, so results do not depend
        on how the work is divided; the default stays at one so a caller opts into
        the extra processes rather than inheriting them.
    """

    n_points: int = 200
    bootstrap: PrBootstrapConfig | None = None
    workers: int = 1

    def __post_init__(self) -> None:
        if self.n_points < 1:
            raise ValueError("n_points must be positive")
        if self.workers < 1:
            raise ValueError("workers must be positive")


def precision_band(
    frame: pd.DataFrame,
    x_metric: Literal["recall", "coverage"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Read a pointwise precision band from a curve frame.

    Parameters
    ----------
    frame : pandas.DataFrame
        Precision curve produced with a bootstrap configuration.
    x_metric : {"recall", "coverage"}
        Horizontal metric whose interpolation grid defines the band.

    Returns
    -------
    tuple of numpy.ndarray or None
        Horizontal coordinates, lower bounds, and upper bounds. ``None`` is
        returned when the curve was built without bootstrap bands.

    Raises
    ------
    ValueError
        If only part of a stored band is present.
    """
    columns = (x_metric, f"{x_metric}_precision_ci_low", f"{x_metric}_precision_ci_high")
    present = [column in frame for column in columns]
    if not any(present[1:]):
        return None
    if not all(present):
        raise ValueError(f"incomplete {x_metric} precision confidence band")
    return (
        frame[columns[0]].to_numpy(dtype=float),
        frame[columns[1]].to_numpy(dtype=float),
        frame[columns[2]].to_numpy(dtype=float),
    )


def precision_band_label(frames: Iterable[pd.DataFrame]) -> str | None:
    """Summarize shared precision-band provenance for a figure.

    Parameters
    ----------
    frames : iterable of pandas.DataFrame
        Curve frames drawn in one figure.

    Returns
    -------
    str or None
        Concise band definition, or ``None`` when no frame contains a band.

    Raises
    ------
    ValueError
        If banded curves lack provenance or use inconsistent configurations.
    """
    metadata = set()
    for frame in frames:
        if precision_band(frame, "recall") is None and precision_band(frame, "coverage") is None:
            continue
        required = (
            "bootstrap_method",
            "bootstrap_replicates",
            "bootstrap_confidence_level",
        )
        if any(key not in frame.attrs for key in required):
            raise ValueError("precision confidence band is missing bootstrap provenance")
        metadata.add(
            (
                str(frame.attrs["bootstrap_method"]),
                int(frame.attrs["bootstrap_replicates"]),
                float(frame.attrs["bootstrap_confidence_level"]),
            )
        )

    if not metadata:
        return None
    if len(metadata) != 1:
        raise ValueError(f"precision confidence bands use inconsistent configurations: {sorted(metadata)}")
    method, num_replicates, confidence_level = metadata.pop()
    return (
        f"{confidence_level:.0%} pointwise {method.replace(' bootstrap', '-bootstrap')} bands "
        f"($B$ = {num_replicates:,})"
    )


@dataclass(frozen=True)
class _CellPrSpec:
    expected_species: frozenset[str]
    denominator_counts: dict[str, int]
    require_complete: bool
    require_species: bool


def _ranked_curve(
    frame: pd.DataFrame,
    n_points: int,
    total: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if n_points < 1:
        raise ValueError("n_points must be positive")

    scores = pd.to_numeric(frame["score"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(scores)
    correct = frame["is_correct"].to_numpy(dtype=bool)[finite]
    score = scores[finite]
    n_scored = len(score)
    denominator = len(frame) if total is None else total
    if denominator < n_scored:
        raise ValueError(
            f"curve denominator ({denominator}) cannot be smaller than the number of scored predictions ({n_scored})"
        )
    if denominator == 0 or n_scored == 0:
        empty = np.array([])
        return empty, empty, empty, empty

    order = np.argsort(-score, kind="stable")
    correct_sorted = correct[order]
    score_sorted = score[order]
    kept = np.arange(1, n_scored + 1)
    hits = np.cumsum(correct_sorted)
    recall_all = hits / denominator
    coverage_all = kept / denominator
    precision_all = hits / kept

    group_ends = np.concatenate((np.flatnonzero(score_sorted[:-1] != score_sorted[1:]), [n_scored - 1]))
    if len(group_ends) > n_points:
        selected = np.linspace(0, len(group_ends) - 1, n_points, dtype=int)
        group_ends = group_ends[selected]
    indices = group_ends[::-1]
    return (
        recall_all[indices],
        coverage_all[indices],
        precision_all[indices],
        score_sorted[indices],
    )


def pr_curve(
    frame: pd.DataFrame, n_points: int = 200, total: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep peptide precision and recall without splitting tied scores.

    ``total`` is the full spectrum denominator. Rows without a finite measured
    score remain in that denominator but do not enter the confidence sweep. If
    the number of observed tie groups exceeds ``n_points``, operating points
    are sampled uniformly over those ranked groups while always retaining the
    tightest and loosest thresholds.

    Returns the ``recall``, ``precision``, and ascending ``threshold`` arrays.
    """
    recall, _, precision, thresholds = _ranked_curve(frame, n_points, total)
    return recall, precision, thresholds


def precision_coverage_curve(
    frame: pd.DataFrame, n_points: int = 200, total: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep peptide precision and Casanovo-style spectrum coverage.

    Coverage is the number of finite-confidence predictions retained at a
    threshold divided by ``total``, the number of spectra in the test set.
    Consequently, a model without a scored prediction for every spectrum ends
    below 100% coverage. Tied scores always enter together.

    Returns the ``coverage``, ``precision``, and ascending ``threshold`` arrays.
    """
    _, coverage, precision, thresholds = _ranked_curve(frame, n_points, total)
    return coverage, precision, thresholds


@cache
def _psm_registry() -> tuple[dict[str, ModelSpec], dict[str, DatasetCell]]:
    """Load the registries used to validate publication PSM provenance."""
    return load_models(PSM_CFG / "models.yaml"), load_datasets(PSM_CFG / "datasets.yaml")


def _configured_psm_pair(model: str, cell: str) -> tuple[ModelSpec, DatasetCell] | None:
    """Return the configured model/cell pair when publication provenance applies."""
    models, cells = _psm_registry()
    if model not in models or cell not in cells:
        return None
    return models[model], cells[cell]


def _status_sidecar(root: Path, model: str, cell: str) -> Path:
    return root / "psm" / f"{model}_{cell}.status.json"


@dataclass(frozen=True)
class _PsmExportStatus:
    """Validated export state and the current artifact digest, when provenance was checked."""

    status: str
    detail: str
    content_digest: str | None


def _read_export_status(root: Path, model: str, cell: str) -> _PsmExportStatus | None:
    path = _status_sidecar(root, model, cell)
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"{path} has an invalid non-object export status")
    status = payload.get("status")
    detail = payload.get("detail", "")
    if status not in PSM_STATUSES:
        raise ValueError(f"{path} has invalid export status: {status!r}")
    configured = _configured_psm_pair(model, cell)
    content_digest = None
    # ALPHANOVO_TRUST_LOCAL_ARTIFACTS also relaxes the digest-profile sidecar check in
    # report.load_digest_profile; both gates re-hash prediction and MGF trees that a
    # laptop copy does not hold. Unset -- the default -- provenance is enforced.
    if configured is not None and not os.environ.get("ALPHANOVO_TRUST_LOCAL_ARTIFACTS"):
        model_spec, cell_spec = configured
        valid, reason = psm_artifact_status(
            root,
            model_spec,
            cell_spec,
            prediction_dir(root, model, cell),
        )
        if not valid:
            raise ValueError(f"{model}/{cell}: unusable PSM provenance: {reason}")
        if status == "observed":
            artifact = payload.get("artifact")
            assert isinstance(artifact, dict), "validated observed export has no artifact identity"
            artifact_digest = artifact.get("sha256")
            assert isinstance(artifact_digest, str), "validated observed export has no content digest"
            content_digest = artifact_digest
    return _PsmExportStatus(str(status), str(detail), content_digest)


# Reading the PSM exports dominates a figure run. The corpus is 80 CSVs and 2.5 GB, every
# consumer parses the same files, and parsing the largest export costs 4.16 s against 0.17 s
# to read the three columns back from parquet. That ratio is worth a sidecar because the
# figures are re-rendered for layout work far more often than the PSMs change.
#
# Validated production reads use the artifact's content digest; permissive reads fall back to the
# resolved source path, nanosecond mtime, and size. The current implementation digest invalidates
# derived frames whenever parsing or species normalization changes.
_PSM_CACHE_ENV = "ALPHANOVO_PSM_CACHE"


@cache
def _implementation_digest() -> bytes:
    """Fingerprint this module so changed derived-data code invalidates old entries automatically."""
    return hashlib.sha256(Path(__file__).read_bytes()).digest()


def _psm_cache_path(
    path: Path,
    *,
    require_species: bool,
    content_digest: str | None = None,
) -> Path | None:
    """Sidecar parquet path for *path*, or ``None`` when the source cannot be stat'd."""
    try:
        stat = path.stat()
    except OSError:
        return None
    root = Path(os.environ.get(_PSM_CACHE_ENV) or path.parent / ".psm_cache")
    if content_digest is None:
        source = hashlib.sha256(os.fsencode(path.resolve())).hexdigest()
        identity = f"stat-{source}-{stat.st_mtime_ns}-{stat.st_size}"
    else:
        identity = f"sha256-{content_digest}"
    columns = "species" if require_species else "bare"
    return root / f"{path.stem}-{identity}-{_implementation_digest().hex()}-{columns}.parquet"


def _write_psm_cache(cache: Path, frame: pd.DataFrame) -> None:
    """Write the sidecar atomically. A cache that cannot be written is a slow read, not an error."""
    temporary = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(temporary, index=False)
        temporary.replace(cache)
    except OSError as error:
        logger.warning(f"not caching {cache.name}: {error}")
        # The directory itself can be the thing that is wrong, in which case removing the
        # temporary file fails for the same reason writing it did.
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)


def _read_psm(
    path: Path,
    *,
    require_species: bool,
    content_digest: str | None = None,
) -> pd.DataFrame:
    cache = _psm_cache_path(
        path,
        require_species=require_species,
        content_digest=content_digest,
    )
    if cache is not None and cache.exists():
        return pd.read_parquet(cache)
    required = {"is_correct", "score"} | ({"species"} if require_species else set())
    frame = pd.read_csv(path, usecols=lambda column: column in required)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
    if require_species:
        present = frame["species"].notna()
        frame.loc[present, "species"] = frame.loc[present, "species"].map(normalize_species)
    if cache is not None:
        _write_psm_cache(cache, frame)
    return frame


def _manifest_spectrum_counts(root: Path, cell: str) -> dict[str, int]:
    path = root / "manifests" / cell / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"{cell}: missing manifest metadata: {path}")
    payload = json.loads(path.read_text())
    outputs = payload.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError(f"{path} has no output spectrum counts")
    counts: dict[str, int] = {}
    for species, details in outputs.items():
        if not isinstance(details, dict) or "retained" not in details:
            raise ValueError(f"{path} has no retained count for {species}")
        normalized = normalize_species(str(species))
        if normalized in counts:
            raise ValueError(f"{path} has duplicate normalized species {normalized}")
        count = int(details["retained"])
        if count < 0:
            raise ValueError(f"{path} has a negative retained count for {species}")
        counts[normalized] = count
    recorded_total = int(payload.get("retained", -1))
    if sum(counts.values()) != recorded_total:
        raise ValueError(
            f"{path} retained total is inconsistent: species sum {sum(counts.values())}, recorded {recorded_total}"
        )
    return counts


def _cached_mgf_spectrum_counts(mgf_dir: Path) -> dict[str, int] | None:
    """Return precomputed spectrum counts for *mgf_dir*, or ``None`` to count for real.

    Scanning every MGF for ``BEGIN IONS`` is the only reason the multi-gigabyte MGF
    trees have to be present, even though the result is a handful of integers. Setting
    ``ALPHANOVO_MGF_COUNT_CACHE`` to a JSON file supplies those integers directly, so a
    laptop can render curves from the per-PSM tables alone. Unset -- the default -- the
    counts are read from the MGFs exactly as before.

    The JSON maps a directory key to ``{species: count}``. A key matches when it equals
    the full directory path, its parent's name (the curated-set name, e.g.
    ``five_v083_deleaked``), or its own name.
    """
    location = os.environ.get("ALPHANOVO_MGF_COUNT_CACHE")
    if not location:
        return None
    payload = json.loads(Path(location).read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"{location} must hold a JSON object of directory keys")
    directory = Path(mgf_dir)
    for key in (str(directory), directory.parent.name, directory.name):
        entry = payload.get(key)
        if entry is None:
            continue
        if not entry:
            raise ValueError(f"{location} has an empty count map for {key}")
        counts = {normalize_species(species): int(count) for species, count in entry.items()}
        if any(count <= 0 for count in counts.values()):
            raise ValueError(f"{location} has a non-positive spectrum count for {key}")
        logger.warning("using cached MGF spectrum counts for {} from {}", key, location)
        return counts
    raise KeyError(
        f"{location} has no entry for {directory} (tried full path, {directory.parent.name}, {directory.name})"
    )


def load_mgf_spectrum_counts(mgf_dir: Path) -> dict[str, int]:
    """Count spectra per species in a benchmark MGF directory.

    Parameters
    ----------
    mgf_dir : Path
        Directory containing one ``.mgf`` file per species.

    Returns
    -------
    dict[str, int]
        Normalized species names mapped to exact ``BEGIN IONS`` counts.

    Raises
    ------
    ValueError
        If no MGF files exist, two names normalize to the same species, or a
        file contains no spectra.
    """
    cached = _cached_mgf_spectrum_counts(mgf_dir)
    if cached is not None:
        return cached
    counts: dict[str, int] = {}
    paths = sorted(Path(mgf_dir).glob("*.mgf"))
    if not paths:
        raise ValueError(f"{mgf_dir} has no MGF files")
    for path in paths:
        species = normalize_species(path.stem)
        if species in counts:
            raise ValueError(f"{mgf_dir} has duplicate normalized species {species}")
        count = count_mgf_spectra(path)
        if count == 0:
            raise ValueError(f"{path} has no spectra")
        counts[species] = count
    return counts


def _curve_frame(
    frame: pd.DataFrame,
    n_points: int,
    total: int | None = None,
) -> pd.DataFrame | None:
    scores = pd.to_numeric(frame["score"], errors="coerce")
    finite = np.isfinite(scores.to_numpy(dtype=float))
    scored = frame.loc[finite].copy()
    scored["score"] = scores.loc[finite]
    if scored.empty or scored["score"].nunique() < 2:
        return None
    denominator = len(frame) if total is None else total
    recall, coverage, precision, thresholds = _ranked_curve(scored, n_points, denominator)
    curve = pd.DataFrame(
        {
            "recall": recall,
            "coverage": coverage,
            "precision": precision,
            "threshold": thresholds,
        }
    )
    curve.attrs["n_scored"] = len(scored)
    curve.attrs["n_predictions"] = len(frame)
    curve.attrs["n_total"] = denominator
    return curve


def _derived_bootstrap_seed(config: PrBootstrapConfig, key: str) -> int:
    payload = f"{config.seed}:{key}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


PR_BAND_CACHE_ENV = "BENCHMARK_PR_BAND_CACHE"


def _band_cache_key(
    strata: Sequence[tuple[pd.DataFrame, int]],
    thresholds: np.ndarray,
    config: PrBootstrapConfig,
    key: str,
) -> str:
    """Fingerprint every input and the implementation, so a hit cannot be stale.

    The bootstrap is a pure function of the resampled rows, the grid, the denominators and the
    derived seed, so the digest covers exactly those. ``key`` is included because the seed derives
    from it: two models with identical scores must still draw different replicates. The source
    digest replaces a hand-maintained cache version: any implementation change invalidates entries
    without relying on someone to remember a counter.
    """
    digest = hashlib.sha256(_implementation_digest())
    digest.update(f"\0{key}\0".encode())
    digest.update(f"{config.num_replicates}:{config.confidence_level}:{config.seed}:{len(thresholds)}\0".encode())
    digest.update(thresholds.astype("<f8").tobytes())
    for stratum, total in strata:
        digest.update(f"{total}:{len(stratum)}\0".encode())
        digest.update(pd.to_numeric(stratum["score"], errors="coerce").to_numpy("<f8").tobytes())
        digest.update(stratum["is_correct"].to_numpy(bool).tobytes())
    return digest.hexdigest()


def _band_cache_dir() -> Path | None:
    location = os.environ.get(PR_BAND_CACHE_ENV)
    if not location:
        return None
    path = Path(location)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _bootstrap_strata(
    frame: pd.DataFrame,
    total: int,
    strata_counts: Mapping[str, int] | None,
) -> list[tuple[pd.DataFrame, int]]:
    if strata_counts is None:
        return [(frame, total)]
    if "species" not in frame:
        raise ValueError("stratified precision bootstrap requires a species column")

    strata = [(frame.loc[frame["species"].eq(species)], count) for species, count in strata_counts.items()]
    if sum(len(stratum) for stratum, _ in strata) != len(frame):
        raise ValueError("precision bootstrap strata do not partition the PSM frame")
    if sum(count for _, count in strata) != total:
        raise ValueError("precision bootstrap strata do not sum to the curve denominator")
    return strata


def _bootstrap_ranked_counts(
    strata: Sequence[tuple[pd.DataFrame, int]],
    thresholds: np.ndarray,
    config: PrBootstrapConfig,
    key: str,
) -> tuple[np.ndarray, np.ndarray]:
    n_replicates = config.num_replicates
    n_thresholds = len(thresholds)
    hits = np.zeros((n_replicates, n_thresholds), dtype=np.int64)
    kept = np.zeros_like(hits)
    rng = np.random.default_rng(_derived_bootstrap_seed(config, key))

    for stratum, stratum_total in strata:
        if stratum_total <= 0 or len(stratum) > stratum_total:
            raise ValueError("precision bootstrap stratum has an invalid spectrum denominator")

        scores = pd.to_numeric(stratum["score"], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(scores)
        score = scores[finite]
        correct = stratum["is_correct"].to_numpy(dtype=bool)[finite]
        membership = np.searchsorted(thresholds, score, side="right")
        retained = membership > 0
        category = membership[retained] - 1
        correct_counts = np.bincount(category[correct[retained]], minlength=n_thresholds)
        incorrect_counts = np.bincount(category[~correct[retained]], minlength=n_thresholds)
        remainder = stratum_total - int(retained.sum())
        category_counts = np.concatenate((correct_counts, incorrect_counts, [remainder]))
        draws = rng.multinomial(
            stratum_total,
            category_counts / stratum_total,
            size=n_replicates,
        )
        drawn_correct = draws[:, :n_thresholds]
        drawn_incorrect = draws[:, n_thresholds : 2 * n_thresholds]
        stratum_hits = np.cumsum(drawn_correct[:, ::-1], axis=1)[:, ::-1]
        stratum_kept = stratum_hits + np.cumsum(drawn_incorrect[:, ::-1], axis=1)[:, ::-1]
        hits += stratum_hits
        kept += stratum_kept

    return hits, kept


def _interpolated_precision_band(
    x_samples: np.ndarray,
    precision_samples: np.ndarray,
    target_x: np.ndarray,
    confidence_level: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertically average replicate curves and take pointwise quantiles.

    Each replicate's achieved ``(x, precision)`` points are interpolated onto
    ``target_x`` before the per-``x`` quantiles are taken, which is vertical
    averaging with bootstrap pointwise intervals [1]_.

    Linear interpolation between operating points is not exact in PR space
    [2]_. The band is built on the caller's dense threshold grid rather than on
    sparse operating points, and tied abscissae collapse to their min/max
    precision envelope, which widens the band rather than narrowing it. The
    residual bias is not quantified.

    References
    ----------
    .. [1] Fawcett, T. (2006). An introduction to ROC analysis. *Pattern
           Recognition Letters*, 27(8), 861-874.
           doi:10.1016/j.patrec.2005.10.010
    .. [2] Davis, J. and Goadrich, M. (2006). The relationship between
           Precision-Recall and ROC curves. *ICML*, 233-240.
           doi:10.1145/1143844.1143874
    """
    interpolated_low = np.full((len(x_samples), len(target_x)), np.nan)
    interpolated_high = np.full_like(interpolated_low, np.nan)
    for index, (sample_x, sample_precision) in enumerate(zip(x_samples, precision_samples, strict=True)):
        finite = np.isfinite(sample_x) & np.isfinite(sample_precision)
        anchored_x = np.concatenate(([0.0], sample_x[finite]))
        anchored_precision = np.concatenate(([1.0], sample_precision[finite]))
        order = np.argsort(anchored_x, kind="stable")
        ordered_x = anchored_x[order]
        ordered_precision = anchored_precision[order]
        unique_x, inverse = np.unique(ordered_x, return_inverse=True)
        unique_low = np.full(len(unique_x), np.inf)
        unique_high = np.full(len(unique_x), -np.inf)
        np.minimum.at(unique_low, inverse, ordered_precision)
        np.maximum.at(unique_high, inverse, ordered_precision)
        interpolated_low[index] = np.interp(
            target_x,
            unique_x,
            unique_low,
            left=np.nan,
            right=np.nan,
        )
        interpolated_high[index] = np.interp(
            target_x,
            unique_x,
            unique_high,
            left=np.nan,
            right=np.nan,
        )

    support = (np.isfinite(interpolated_low) & np.isfinite(interpolated_high)).mean(axis=0)
    low = np.full(len(target_x), np.nan)
    high = np.full(len(target_x), np.nan)
    supported = support > 0
    alpha = (1 - confidence_level) / 2
    if supported.any():
        low[supported] = np.nanquantile(
            interpolated_low[:, supported],
            alpha,
            axis=0,
        )
        high[supported] = np.nanquantile(
            interpolated_high[:, supported],
            1 - alpha,
            axis=0,
        )
    return low, high, support


def _attach_precision_bands(
    curve: pd.DataFrame,
    frame: pd.DataFrame,
    strata_counts: Mapping[str, int] | None,
    config: PrBootstrapConfig,
    key: str,
) -> None:
    """Attach pointwise bootstrap precision bands to ``curve`` in place.

    Each stratum is resampled to its own spectrum denominator, the replicate
    curves are vertically averaged onto the observed grid, and the central
    ``config.confidence_level`` quantiles form the band [1]_. The bands are
    pointwise, not simultaneous: the stated coverage holds at each abscissa
    separately, not for the curve as a whole. See [2]_ for confidence
    intervals on precision-recall curves specifically.

    References
    ----------
    .. [1] Fawcett, T. (2006). An introduction to ROC analysis. *Pattern
           Recognition Letters*, 27(8), 861-874.
           doi:10.1016/j.patrec.2005.10.010
    .. [2] Boyd, K., Eng, K. H. and Page, C. D. (2013). Area under the
           precision-recall curve: point estimates and confidence intervals.
           *ECML PKDD*, LNCS 8190. doi:10.1007/978-3-642-40994-3_29
    """
    thresholds = curve["threshold"].to_numpy(dtype=float)
    total = int(curve.attrs["n_total"])
    strata = _bootstrap_strata(frame, total, strata_counts)

    # The bootstrap is 62% of a curve render and deterministic in its inputs, so a re-render of
    # unchanged predictions should not pay for it twice. Six 400-point vectors per curve, ~19 KB,
    # against 1.35 s of compute.
    cache_dir = _band_cache_dir()
    cache_path = None
    if cache_dir is not None:
        cache_path = cache_dir / f"{_band_cache_key(strata, thresholds, config, key)}.npz"
        if cache_path.is_file():
            with np.load(cache_path) as cached:
                for x_metric in ("recall", "coverage"):
                    for suffix in ("low", "high", "support"):
                        curve[f"{x_metric}_precision_ci_{suffix}"] = cached[f"{x_metric}_{suffix}"]
            _attach_bootstrap_attrs(curve, config)
            return

    hits, kept = _bootstrap_ranked_counts(strata, thresholds, config, key)
    precision = np.full(hits.shape, np.nan)
    np.divide(hits, kept, out=precision, where=kept > 0)

    bands: dict[str, np.ndarray] = {}
    for x_metric, samples in (("recall", hits / total), ("coverage", kept / total)):
        low, high, support = _interpolated_precision_band(
            samples,
            precision,
            curve[x_metric].to_numpy(dtype=float),
            config.confidence_level,
        )
        curve[f"{x_metric}_precision_ci_low"] = low
        curve[f"{x_metric}_precision_ci_high"] = high
        curve[f"{x_metric}_precision_ci_support"] = support
        bands[f"{x_metric}_low"] = low
        bands[f"{x_metric}_high"] = high
        bands[f"{x_metric}_support"] = support

    if cache_path is not None:
        # Written through a sibling temp file: several models render concurrently and a reader must
        # never observe a half-written band.
        temporary = cache_path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(temporary, **bands)
        temporary.replace(cache_path)

    _attach_bootstrap_attrs(curve, config)


def _attach_bootstrap_attrs(curve: pd.DataFrame, config: PrBootstrapConfig) -> None:
    """Stamp the band provenance a caption reads. Shared so a cache hit records it identically."""
    curve.attrs["bootstrap_method"] = "species-stratified spectrum bootstrap"
    curve.attrs["bootstrap_replicates"] = config.num_replicates
    curve.attrs["bootstrap_confidence_level"] = config.confidence_level
    curve.attrs["bootstrap_seed"] = config.seed


def _availability_row(
    dataset: str,
    species: str,
    model: str,
    status: AvailabilityStatus,
    detail: str,
) -> dict[str, str]:
    return {
        "dataset": dataset,
        "species": species,
        "model": model,
        "status": status,
        "detail": detail,
    }


def _read_species_model_frame(
    root: Path,
    cell: str,
    model: str,
    spec: _CellPrSpec,
    evaluated_pairs: Collection[tuple[str, str]] | None,
) -> tuple[pd.DataFrame | None, AvailabilityStatus | None, str]:
    if evaluated_pairs is not None and (model, cell) not in evaluated_pairs:
        if spec.require_complete:
            raise ValueError(f"{model}/{cell}: expected model/dataset pair was not evaluated")
        return None, "not_evaluated", "model/dataset has no observed benchmark metrics"

    csv_path = root / "psm" / f"{model}_{cell}.csv"
    if spec.require_complete:
        frame = _read_cell_psm(root, cell, (model, csv_path), spec)
        if frame is None or not _has_expected_cell_counts(frame, cell, model, spec):
            raise AssertionError("strict PSM validation returned no frame")
        return frame, None, ""

    export_status = _read_export_status(root, model, cell)
    if not csv_path.exists():
        if export_status is not None and export_status.status == "unsweepable":
            return None, "unsweepable", export_status.detail
        return None, "missing_export", "per-PSM export is absent"
    # A correctness-only export exists on purpose and still cannot be curved: it has no
    # confidence to rank by. It is skipped here exactly as an absent one is, rather than
    # failing the provenance gate that only sweepable exports can satisfy.
    if export_status is not None and export_status.status == "correctness_only":
        return None, "unsweepable", export_status.detail
    if _configured_psm_pair(model, cell) is not None and (export_status is None or export_status.status != "observed"):
        raise ValueError(f"{model}/{cell}: PSM export lacks current observed provenance")
    content_digest = None if export_status is None else export_status.content_digest
    return _read_psm(csv_path, require_species=True, content_digest=content_digest), None, ""


def _species_model_curves(
    frame: pd.DataFrame,
    model_cell: tuple[str, str],
    species_order: Sequence[str],
    spec: _CellPrSpec,
    settings: PrCurveSettings,
) -> tuple[dict[str, pd.DataFrame], list[dict[str, str]]]:
    model, cell = model_cell
    curves: dict[str, pd.DataFrame] = {}
    availability: list[dict[str, str]] = []
    for species in species_order:
        species_frame = frame.loc[frame["species"].eq(species)].copy()
        if species_frame.empty:
            if spec.require_complete:
                raise ValueError(f"{model}/{cell}: PSM export is missing expected species: {species}")
            availability.append(
                _availability_row(
                    cell,
                    species,
                    model,
                    "missing_species",
                    "species is absent from the per-PSM export",
                )
            )
            continue

        total = spec.denominator_counts[species] if spec.require_complete else len(species_frame)
        curve = _curve_frame(species_frame, settings.n_points, total)
        if curve is None:
            if spec.require_complete:
                raise ValueError(f"{model}/{cell}/{species}: insufficient score variation for a precision-recall curve")
            availability.append(
                _availability_row(
                    cell,
                    species,
                    model,
                    "insufficient_variation",
                    "fewer than two distinct finite measured scores",
                )
            )
            continue
        if settings.bootstrap is not None:
            _attach_precision_bands(
                curve,
                species_frame,
                {species: total},
                settings.bootstrap,
                f"{cell}/{species}/{model}",
            )

        curves[species] = curve
        availability.append(
            _availability_row(
                cell,
                species,
                model,
                "observed",
                f"{curve.attrs['n_scored']} finite scores from {len(species_frame)} PSMs",
            )
        )
    return curves, availability


def _model_curve_task(
    task: tuple[Path, str, str, _CellPrSpec, PrCurveSettings, Collection[tuple[str, str]] | None, Sequence[str]],
) -> tuple[str, AvailabilityStatus | None, str, dict[str, pd.DataFrame] | None, list[dict[str, str]]]:
    """Read one model's PSM export and build its per-species curves.

    Module-level and taking a single tuple so it can be dispatched to a process pool: the per-model
    work is 6.7 s of numeric bootstrap that holds the GIL, and the curves it returns are small.

    Returns the model name alongside its result because a pool may complete out of order.
    """
    root, cell, model, spec, settings, evaluated_pairs, species_order = task
    frame, status, detail = _read_species_model_frame(root, cell, model, spec, evaluated_pairs)
    if frame is None:
        return model, status, detail, None, []
    curves, availability = _species_model_curves(frame, (model, cell), species_order, spec, settings)
    return model, None, "", curves, availability


def load_species_pr_curves(
    root: Path,
    expected_species: Mapping[str, Sequence[str]],
    models: Sequence[str],
    settings: PrCurveSettings | None = None,
    requirements: PrCurveRequirements | None = None,
) -> PrCurveCatalog:
    """Load one curve and availability state for every expected tuple.

    Existing valid CSV exports do not require a status sidecar in permissive
    mode. A partial CSV contributes curves for species it contains while absent
    expected species receive ``missing_species`` rows. Configured model/dataset
    pairs absent from ``requirements.evaluated_pairs`` are reported as
    ``not_evaluated`` rather than as missing exports.

    Strict mode requires observed status sidecars and uses the exact per-species
    spectrum counts as curve denominators. It fails rather than drawing a
    partial or stale comparison.

    Parameters
    ----------
    root : pathlib.Path
        Benchmark root containing ``psm`` exports and manifest metadata.
    expected_species : mapping
        Expected species per dataset cell, in display order.
    models : sequence of str
        Models considered in permissive mode.
    settings : PrCurveSettings, optional
        Curve resolution and optional bootstrap-band configuration.
    requirements : PrCurveRequirements, optional
        Expected models, spectrum counts, evaluated pairs, and strict
        validation policy.

    Returns
    -------
    PrCurveCatalog
        Species-specific curves and availability records.

    Raises
    ------
    ValueError
        If strict loading finds a missing, partial, stale, or unsweepable
        expected export.
    """
    settings = settings or PrCurveSettings()
    requirements = requirements or PrCurveRequirements()
    if requirements.require_complete and requirements.expected_models is None:
        raise ValueError("expected_models is required when require_complete=True")

    curves: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}
    availability: list[dict[str, str]] = []
    for cell, configured_species in expected_species.items():
        species_order = list(dict.fromkeys(normalize_species(value) for value in configured_species))
        spec = _cell_pr_spec(root, cell, requirements)
        if spec.expected_species and set(species_order) != spec.expected_species:
            raise ValueError(
                f"{cell}: configured species disagree with curve requirements: "
                f"configured={sorted(species_order)}, required={sorted(spec.expected_species)}"
            )
        curves[cell] = {species: {} for species in species_order}
        cell_models = requirements.expected_models[cell] if requirements.expected_models is not None else models

        tasks = [
            (root, cell, model, spec, settings, requirements.evaluated_pairs, species_order)
            for model in dict.fromkeys(cell_models)
        ]
        # One process per model, not per curve: a model's five species share the PSM read and its
        # provenance check, which is 3.4 s of the 6.7 s a model costs. Splitting finer would pay that
        # again per species. Seeds derive from `cell/species/model`, so the split cannot move a number.
        if settings.workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=min(settings.workers, len(tasks))) as pool:
                results = list(pool.map(_model_curve_task, tasks))
        else:
            results = [_model_curve_task(task) for task in tasks]

        assert len(results) == len(tasks), "every model task must return exactly one result"
        for model, status, detail, model_curves, model_availability in results:
            if model_curves is None:
                if status is None:
                    raise AssertionError("missing species frame has no availability status")
                availability.extend(
                    _availability_row(cell, species, model, status, detail) for species in species_order
                )
                continue
            for species, curve in model_curves.items():
                curves[cell][species][model] = curve
            availability.extend(model_availability)

    availability_frame = pd.DataFrame(availability, columns=_AVAILABILITY_COLUMNS)
    return PrCurveCatalog(curves=curves, availability=availability_frame)


def _cell_pr_spec(root: Path, cell: str, requirements: PrCurveRequirements) -> _CellPrSpec:
    expected_species = requirements.expected_species
    if not requirements.require_complete:
        species = (
            frozenset(normalize_species(value) for value in expected_species[cell])
            if expected_species is not None
            else frozenset()
        )
        return _CellPrSpec(
            expected_species=species,
            denominator_counts={},
            require_complete=False,
            require_species=expected_species is not None,
        )

    expected_counts = requirements.expected_counts
    if expected_counts is None or cell not in expected_counts:
        denominator_counts = _manifest_spectrum_counts(root, cell)
    else:
        denominator_counts = {
            normalize_species(species): int(count) for species, count in expected_counts[cell].items()
        }
        if not denominator_counts or any(count <= 0 for count in denominator_counts.values()):
            raise ValueError(f"{cell}: expected spectrum counts must be positive")

    species = frozenset(denominator_counts)
    if expected_species is not None:
        configured = {normalize_species(value) for value in expected_species[cell]}
        if configured != species:
            raise ValueError(
                f"{cell}: configured species disagree with spectrum counts: "
                f"configured={sorted(configured)}, counted={sorted(species)}"
            )
    return _CellPrSpec(
        expected_species=species,
        denominator_counts=denominator_counts,
        require_complete=True,
        require_species=True,
    )


def _cell_model_paths(
    root: Path,
    cell: str,
    spec: _CellPrSpec,
    expected_models: Collection[str],
) -> list[tuple[str, Path]]:
    if spec.require_complete:
        return [(model, root / "psm" / f"{model}_{cell}.csv") for model in dict.fromkeys(expected_models)]
    suffix = f"_{cell}.csv"
    return [(path.name[: -len(suffix)], path) for path in sorted((root / "psm").glob(f"*{suffix}"))]


def _read_cell_psm(
    root: Path,
    cell: str,
    model_path: tuple[str, Path],
    spec: _CellPrSpec,
) -> pd.DataFrame | None:
    model, path = model_path
    configured = _configured_psm_pair(model, cell)
    content_digest = None
    if spec.require_complete and not path.exists():
        raise ValueError(f"{model}/{cell}: missing PSM export: {path}")
    if path.exists() and (spec.require_complete or configured is not None):
        status = _read_export_status(root, model, cell)
        if status is None or status.status != "observed":
            raise ValueError(f"{model}/{cell}: expected an observed export status, found {status}")
        content_digest = status.content_digest

    frame = _read_psm(
        path,
        require_species=spec.require_species,
        content_digest=content_digest,
    )
    if not frame.empty:
        return frame
    if spec.require_complete:
        raise ValueError(f"{model}/{cell}: empty PSM export")
    logger.warning(f"empty PSM export: {path}")
    return None


def _has_expected_cell_counts(
    frame: pd.DataFrame,
    cell: str,
    model: str,
    spec: _CellPrSpec,
) -> bool:
    if not spec.expected_species:
        return True

    observed_counts = frame["species"].value_counts().astype(int).to_dict()
    observed_species = set(observed_counts)
    if spec.require_complete:
        unexpected = observed_species - spec.expected_species
        missing = spec.expected_species - observed_species
        if missing:
            raise ValueError(f"{model}/{cell}: PSM export is missing expected species: {sorted(missing)}")
        excess = {
            species: count
            for species, count in observed_counts.items()
            if species in spec.denominator_counts and count > spec.denominator_counts[species]
        }
        if unexpected or excess:
            raise ValueError(
                f"{model}/{cell}: PSM predictions exceed the spectrum denominator: "
                f"unexpected_species={sorted(unexpected)}, excess_counts={excess}, "
                f"expected={spec.denominator_counts}"
            )
        return True

    if observed_species == spec.expected_species:
        return True
    logger.warning(
        f"{model}/{cell}: omitting incomplete PSM export "
        f"({len(observed_species & spec.expected_species)}/"
        f"{len(spec.expected_species)} expected species)"
    )
    return False


def _load_cell_model_curve(
    root: Path,
    cell: str,
    model_path: tuple[str, Path],
    spec: _CellPrSpec,
    settings: PrCurveSettings,
) -> pd.DataFrame | None:
    model, _ = model_path
    frame = _read_cell_psm(root, cell, model_path, spec)
    if frame is None or not _has_expected_cell_counts(frame, cell, model, spec):
        return None

    total = sum(spec.denominator_counts.values()) if spec.require_complete else len(frame)
    curve = _curve_frame(frame, settings.n_points, total)
    if curve is None:
        if spec.require_complete:
            raise ValueError(f"{model}/{cell}: insufficient score variation for a precision-recall curve")
        logger.warning(f"{model}/{cell}: insufficient score variation for a precision-recall curve")
    elif settings.bootstrap is not None:
        strata_counts = (
            spec.denominator_counts
            if spec.require_complete
            else frame["species"].value_counts().astype(int).to_dict()
            if "species" in frame
            else None
        )
        _attach_precision_bands(curve, frame, strata_counts, settings.bootstrap, f"{cell}/{model}")
    return curve


def _cell_model_curve_task(
    task: tuple[Path, str, tuple[str, Path], _CellPrSpec, PrCurveSettings],
) -> tuple[str, str, pd.DataFrame | None]:
    """Build one aggregate curve in a worker and return its ordered catalog keys."""
    root, cell, model_path, spec, settings = task
    curve = _load_cell_model_curve(root, cell, model_path, spec, settings)
    return cell, model_path[0], curve


def load_cell_pr_curves(
    root: Path,
    cells: Sequence[str],
    settings: PrCurveSettings | None = None,
    requirements: PrCurveRequirements | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Load aggregate cell curves for the headline comparison panel.

    Parameters
    ----------
    root : Path
        Benchmark root containing ``psm`` exports and manifest metadata.
    cells : sequence of str
        Dataset cells to load.
    settings : PrCurveSettings, optional
        Curve resolution and optional bootstrap-band configuration.
    requirements : PrCurveRequirements, optional
        Expected species, models, spectrum counts, and validation policy.

    Returns
    -------
    dict
        Dataset-to-model mappings of precision-recall curve frames.

    Raises
    ------
    ValueError
        If strict loading finds a missing, partial, stale, or unsweepable
        expected export.
    """
    settings = settings or PrCurveSettings()
    requirements = requirements or PrCurveRequirements()
    if requirements.require_complete and requirements.expected_models is None:
        raise ValueError("expected_models is required when require_complete=True")
    started = time.perf_counter()

    curves: dict[str, dict[str, pd.DataFrame]] = {cell: {} for cell in cells}
    tasks = []
    for cell in cells:
        spec = _cell_pr_spec(root, cell, requirements)
        expected_models = requirements.expected_models[cell] if requirements.expected_models is not None else ()
        tasks.extend(
            (root, cell, model_path, spec, settings)
            for model_path in _cell_model_paths(root, cell, spec, expected_models)
        )

    # One pool across every cell: opening one per cell would serialize pool startup and leave
    # workers idle whenever a cell has fewer models than the requested concurrency.
    if settings.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(settings.workers, len(tasks))) as pool:
            results = list(pool.map(_cell_model_curve_task, tasks))
    else:
        results = [_cell_model_curve_task(task) for task in tasks]

    assert len(results) == len(tasks), "every aggregate model task must return exactly one result"
    for cell, model, curve in results:
        if curve is not None:
            curves[cell][model] = curve
    logger.info(
        f"loaded {len(results)} aggregate precision curves in {time.perf_counter() - started:.1f} s "
        f"with {min(settings.workers, len(tasks)) if tasks else 0} worker(s)"
    )
    return curves


def load_regime_pr_curves(
    root: Path,
    dataset: str,
    regime_groups: Sequence[tuple[str, Sequence[str]]],
    models: Sequence[str],
    settings: PrCurveSettings | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Pool per-PSM exports into one precision-recall curve per digest regime.

    Each regime group's species are concatenated into a single frame per model,
    so a group such as the three non-tryptic species yields one pooled curve with
    a shared recall denominator rather than three separate curves.

    Parameters
    ----------
    root : pathlib.Path
        Benchmark suite root containing ``psm/<model>_<dataset>.csv`` exports.
    dataset : str
        Dataset cell whose per-PSM exports are pooled.
    regime_groups : collections.abc.Sequence[tuple[str, collections.abc.Sequence[str]]]
        Ordered ``(label, species)`` groups; each group's species are pooled.
    models : collections.abc.Sequence[str]
        Models to consider, in configuration order.
    settings : PrCurveSettings, optional
        Curve resolution and optional bootstrap-band configuration.

    Returns
    -------
    dict[str, dict[str, pandas.DataFrame]]
        ``{regime_label: {model: curve}}`` with one pooled curve per model that
        covers every one of the group's species with a scorable export. A model
        missing its export, missing any of the group's species, or lacking score
        variation is omitted with a warning rather than plotted against a
        smaller recall denominator than its neighbours.
    """
    settings = settings or PrCurveSettings()
    curves: dict[str, dict[str, pd.DataFrame]] = {label: {} for label, _ in regime_groups}
    for model in dict.fromkeys(models):
        csv_path = root / "psm" / f"{model}_{dataset}.csv"
        if not csv_path.exists():
            logger.warning(f"{model}/{dataset}: no per-PSM export at {csv_path}; omitting from every regime curve")
            continue
        status = _read_export_status(root, model, dataset)
        if status is not None and status.status == "correctness_only":
            logger.warning(f"{model}/{dataset}: correctness-only export has no confidence to rank; omitting")
            continue
        if _configured_psm_pair(model, dataset) is not None and (status is None or status.status != "observed"):
            raise ValueError(f"{model}/{dataset}: PSM export lacks current observed provenance")
        content_digest = None if status is None else status.content_digest
        frame = _read_psm(csv_path, require_species=True, content_digest=content_digest)
        for label, group_species in regime_groups:
            wanted = {normalize_species(value) for value in group_species}
            subset = frame.loc[frame["species"].isin(wanted)]
            observed = set(subset["species"].dropna())
            if observed != wanted:
                logger.warning(
                    f"{model}/{label}: omitting incomplete PSM export ({len(observed)}/{len(wanted)} regime species)"
                )
                continue
            curve = _curve_frame(subset, settings.n_points)
            if curve is None:
                logger.warning(f"{model}/{label}: insufficient score variation for a precision-recall curve")
                continue
            if settings.bootstrap is not None:
                strata_counts = subset["species"].value_counts().astype(int).to_dict()
                _attach_precision_bands(
                    curve,
                    subset,
                    strata_counts,
                    settings.bootstrap,
                    f"{dataset}/{label}/{model}",
                )
            curves[label][model] = curve
    return curves


def _regime_model_task(
    task: tuple[Path, str, tuple[str, Path], _CellPrSpec, PrCurveSettings, Sequence[tuple[str, tuple[str, ...]]]],
) -> tuple[str, dict[str, pd.DataFrame]]:
    """Read one model's PSM export and build its pooled curve for every regime group.

    Module-level and single-tuple for the same reason as :func:`_model_curve_task`: it is dispatched
    to a process pool, and the pooled curves it returns are small next to the frame it reads.
    """
    root, dataset, model_path, spec, settings, normalized_groups = task
    model, _ = model_path
    frame = _read_cell_psm(root, dataset, model_path, spec)
    if frame is None or not _has_expected_cell_counts(frame, dataset, model, spec):
        raise AssertionError("strict PSM validation returned no frame")

    model_curves: dict[str, pd.DataFrame] = {}
    for label, group_species in normalized_groups:
        subset = frame.loc[frame["species"].isin(group_species)]
        total = sum(spec.denominator_counts[species] for species in group_species)
        curve = _curve_frame(subset, settings.n_points, total)
        if curve is None:
            raise ValueError(f"{model}/{dataset}/{label}: insufficient score variation for a precision-recall curve")
        if settings.bootstrap is not None:
            strata_counts = {species: spec.denominator_counts[species] for species in group_species}
            _attach_precision_bands(curve, subset, strata_counts, settings.bootstrap, f"{dataset}/{label}/{model}")
        model_curves[label] = curve
    return model, model_curves


def load_complete_regime_pr_curves(
    root: Path,
    dataset: str,
    regime_groups: Sequence[tuple[str, Sequence[str]]],
    requirements: PrCurveRequirements,
    settings: PrCurveSettings | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Load strict pooled precision curves for complete digest regimes.

    Parameters
    ----------
    root : pathlib.Path
        Benchmark root containing per-PSM exports.
    dataset : str
        Dataset cell whose exports are pooled.
    regime_groups : sequence of tuple
        Ordered regime labels and member species. The groups must partition the
        expected species exactly once.
    requirements : PrCurveRequirements
        Strict expected models and per-species spectrum denominators.
    settings : PrCurveSettings, optional
        Curve resolution and optional bootstrap-band configuration.

    Returns
    -------
    dict
        Regime-to-model mappings of pooled curve frames.

    Raises
    ------
    ValueError
        If requirements are permissive, groups do not partition the expected
        species, or an expected export is incomplete.
    """
    settings = settings or PrCurveSettings()
    if not requirements.require_complete or requirements.expected_models is None:
        raise ValueError("complete regime curves require strict expected models")

    spec = _cell_pr_spec(root, dataset, requirements)
    normalized_groups = [
        (label, tuple(normalize_species(species) for species in group_species))
        for label, group_species in regime_groups
    ]
    labels = [label for label, _ in normalized_groups]
    grouped_species = [species for _, group_species in normalized_groups for species in group_species]
    if len(labels) != len(set(labels)):
        raise ValueError("regime labels must be unique")
    if len(grouped_species) != len(set(grouped_species)) or set(grouped_species) != spec.expected_species:
        raise ValueError("regime groups must partition expected species exactly once")

    curves: dict[str, dict[str, pd.DataFrame]] = {label: {} for label in labels}
    expected_models = requirements.expected_models[dataset]
    tasks = [
        (root, dataset, model_path, spec, settings, normalized_groups)
        for model_path in _cell_model_paths(root, dataset, spec, expected_models)
    ]
    # Same split as the species loader: one process per model, each owning that model's PSM read and
    # every pooled group built from it. Seeds derive from `dataset/label/model`, so the division
    # cannot move a number.
    if settings.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(settings.workers, len(tasks))) as pool:
            results = list(pool.map(_regime_model_task, tasks))
    else:
        results = [_regime_model_task(task) for task in tasks]

    assert len(results) == len(tasks), "every regime model task must return exactly one result"
    for model, model_curves in results:
        for label, curve in model_curves.items():
            curves[label][model] = curve
    return curves
