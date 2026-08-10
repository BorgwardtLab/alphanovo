"""Rescoring features from Koina-hosted spectrum and retention-time predictors.

The de novo ``Score`` in ``psm_results.parquet`` is the sequencing model's own
confidence. It is produced before any genome search, so a target peptide and a
decoy peptide never compete on it. This module adds two features that do depend
on the proposed sequence explaining the observed data, following pXg (Choi &
Paek, *Mol Cell Proteomics* 2024;23(4):100743):

``feat_spectral_angle``
    How well the peptide's *predicted* fragmentation pattern matches the peaks
    actually recorded for that spectrum. Prosit predicts, for a given peptide
    sequence, precursor charge and collision energy, the relative intensity of
    every b- and y-ion (the two fragment series produced when a peptide
    backbone breaks). We compare that prediction to the observed peak list.

``feat_neg_abs_delta_rt``
    How far the peptide eluted from where a retention-time model says it should
    have. DeepLC predicts an *indexed* retention time in arbitrary units; it is
    calibrated to this run's chromatographic gradient before differencing.

Both models are served remotely by Koina (https://koina.wilhelmlab.org). Every
call is treated as fallible: requests are batched, retried with exponential
backoff, and a service that stays unreachable raises
:class:`KoinaUnreachableError` rather than returning a column of nulls that a
downstream rescorer would read as "bad peptide".

Domain terms used below, each defined once:

precursor charge
    Number of protons on the intact peptide ion. Determines which fragment
    charge states are possible and is a required Prosit input.
normalized collision energy (NCE)
    Instrument setting controlling how hard peptides are fragmented. Prosit is
    conditioned on it; the wrong value shifts the whole predicted intensity
    pattern. Neither cohort's HDF records a usable value, so it is calibrated
    from the data (see :func:`calibrate_collision_energy`).
spectral contrast angle (SA)
    ``1 - 2 * arccos(cosine) / pi`` where ``cosine`` is the cosine similarity
    between the predicted and observed intensity vectors. This maps a cosine of
    1 to SA 1 and a cosine of 0 to SA 0, but spreads the high-similarity region
    out, which is why the field prefers it to raw cosine. pXg accepted
    synthetic-peptide validation at SA > 0.75.
CDS
    Protein-coding sequence. Peptides annotated ``CDS`` are the canonical,
    high-prior-probability identifications; they are used here as the anchor
    set for both calibrations.

Feature values follow the shared table contract: higher is more target-like, so
the retention-time error is negated.
"""

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import h5py
import numpy as np
import pandas as pd
import typer
from koinapy import Koina

PROSIT_MODEL = "Prosit_2020_intensity_HCD"
DEEPLC_MODEL = "Deeplc_hela_hf"
KOINA_SERVER = "koina.wilhelmlab.org:443"

PROSIT_MIN_LENGTH = 7
PROSIT_MAX_LENGTH = 30
PROSIT_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")

DEFAULT_TOLERANCE_PPM = 20.0
DEFAULT_BATCH_SIZE = 5000
DEFAULT_RETRY_ATTEMPTS = 4
DEFAULT_RETRY_DELAY_S = 2.0

# Table 1 of the pXg paper lists NCE 25-35 for comparable Orbitrap HCD data; the
# grid brackets that range because neither cohort records the true setting.
DEFAULT_CE_GRID = (20.0, 23.0, 26.0, 28.0, 30.0, 32.0, 35.0, 38.0)
DEFAULT_CE_ANCHORS = 300
MIN_RT_ANCHORS = 25

FEATURE_COLUMNS = ("feat_spectral_angle", "feat_neg_abs_delta_rt")
IDENTITY_COLUMNS = (
    "sample",
    "spec_idx",
    "Sequence",
    "Decoy",
    "Annotation",
    "competition_state",
)


class KoinaUnreachableError(RuntimeError):
    """Koina failed to answer a prediction request after every retry."""


# ``koinapy.Koina.predict`` is annotated ``dict[str, np.ndarray]``, but it
# actually answers with the long frame its private ``__construct_df`` builds
# whenever it is handed a DataFrame and left at ``df_output=True`` -- the only
# way this module calls it. Both arms of the union are therefore real, and
# ``_require_long_frame`` insists on the frame one.
KoinaAnswer = pd.DataFrame | dict[str, np.ndarray]


class PredictionClient(Protocol):
    """Minimal surface of ``koinapy.Koina`` that this module uses."""

    def predict(self, inputs: pd.DataFrame) -> KoinaAnswer:
        """Answer every input row, in input order.

        Either as the long frame indexed by input row position, or as the raw
        ``{output name: array}`` dict koinapy returns with ``df_output=False``.
        """


@dataclass(frozen=True)
class KoinaClients:
    """The Prosit and DeepLC clients one feature build talks to.

    ``None`` defers to :func:`_build_client`, which contacts the service the
    moment it is constructed; offline tests substitute fakes here.

    Attributes
    ----------
    fragment
        Client answering Prosit fragment-intensity requests.
    retention
        Client answering DeepLC indexed-retention-time requests.
    """

    fragment: PredictionClient | None = None
    retention: PredictionClient | None = None


DEFAULT_KOINA_CLIENTS = KoinaClients()


@dataclass(frozen=True)
class KoinaSettings:
    """How predictions are conditioned, matched against peaks and cached.

    Attributes
    ----------
    collision_energy
        NCE to condition Prosit on. ``None`` calibrates it over ``ce_grid``.
    cache_dir
        Directory holding the cross-run prediction cache. ``None`` disables it.
    tolerance_ppm
        Half-width of the fragment m/z match window.
    ce_grid
        Collision energies tried when ``collision_energy`` is ``None``.
    ce_anchors
        Most anchor spectra scored per grid point. Every anchor costs one
        Prosit prediction at each energy in ``ce_grid``, so the calibration
        subsamples the CDS targets rather than scoring all of them.
    """

    collision_energy: float | None = None
    cache_dir: Path | None = None
    tolerance_ppm: float = DEFAULT_TOLERANCE_PPM
    ce_grid: Sequence[float] = DEFAULT_CE_GRID
    ce_anchors: int = DEFAULT_CE_ANCHORS


DEFAULT_KOINA_SETTINGS = KoinaSettings()


@dataclass(frozen=True)
class RetentionTimeCalibration:
    """Affine map from DeepLC indexed retention time to this run's minutes.

    Attributes
    ----------
    slope, intercept
        ``observed_rt ~= slope * indexed_rt + intercept``.
    n_anchors
        Number of anchor peptides surviving outlier trimming.
    residual_mad
        Median absolute residual of the fit, in minutes. This is the scale of
        ``feat_neg_abs_delta_rt`` for a correct identification.
    """

    slope: float
    intercept: float
    n_anchors: int
    residual_mad: float

    def apply(self, indexed_rt: np.ndarray) -> np.ndarray:
        """Map indexed retention times onto the run's gradient, in minutes."""
        return self.slope * indexed_rt + self.intercept


@dataclass
class KoinaFeatureReport:
    """Everything needed to judge whether the features are trustworthy."""

    n_rows: int
    collision_energy: float
    collision_energy_source: str
    collision_energy_grid: list[tuple[float, float]] = field(default_factory=list)
    retention_calibration: RetentionTimeCalibration | None = None
    n_out_of_domain: int = 0
    n_prosit_peptides: int = 0
    n_deeplc_peptides: int = 0
    n_prosit_cached: int = 0
    seconds_prosit: float = 0.0
    seconds_deeplc: float = 0.0
    seconds_spectra: float = 0.0
    seconds_matching: float = 0.0


@dataclass
class ObservedRun:
    """Peak lists and metadata for one LC-MS/MS run, read from its HDF.

    ``mz`` and ``intensity`` are flat concatenations of every spectrum's peaks;
    ``start``/``stop`` slice one spectrum out of them. Peaks are ascending in
    m/z within each spectrum, which the matcher relies on.
    """

    spec_idx: np.ndarray
    charge: np.ndarray
    retention_time: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    mz: np.ndarray
    intensity: np.ndarray

    def peaks(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(mz, intensity)`` for the spectrum at table position ``row``."""
        lo, hi = self.start[row], self.stop[row]
        return self.mz[lo:hi], self.intensity[lo:hi]


# Equality is left as identity: an ndarray field makes a generated ``__eq__``
# raise on the ambiguous truth value of the elementwise comparison.
@dataclass(frozen=True, eq=False)
class PsmSpectra:
    """PSM rows paired with the spectra they claim, aligned element for element.

    Attributes
    ----------
    sequences, charges
        Peptide and precursor charge, the two per-row Prosit inputs.
    positions
        Row of the :class:`ObservedRun` holding each PSM's spectrum, so row
        ``i``'s peaks are ``run.peaks(positions[i])`` while its peptide is
        ``sequences[i]``. These are run rows, not PSM rows.
    anchors
        Rows trusted enough to calibrate on: CDS targets Prosit can predict.
    """

    sequences: np.ndarray
    charges: np.ndarray
    positions: np.ndarray
    anchors: np.ndarray


def build_koina_features(
    psm: pd.DataFrame,
    hdf_path: Path,
    *,
    settings: KoinaSettings = DEFAULT_KOINA_SETTINGS,
    clients: KoinaClients = DEFAULT_KOINA_CLIENTS,
) -> tuple[pd.DataFrame, KoinaFeatureReport]:
    """Compute both Koina features for one run.

    Parameters
    ----------
    psm
        ``psm_results.parquet`` for the run. Must carry the identity columns.
    hdf_path
        Spectrum HDF for the same run.
    settings
        Collision energy, cache location, match tolerance and NCE grid. The
        defaults calibrate the collision energy and cache nothing.
    clients
        Prosit and DeepLC clients. The default constructs real Koina clients,
        which contacts the service immediately.

    Returns
    -------
    features
        One row per input row, with the identity columns and both ``feat_``
        columns. A feature is ``NaN`` only where the model cannot speak to the
        peptide at all (see Notes); it is never ``NaN`` because of a network
        problem.
    report
        Calibration outcome, coverage and timings.

    Raises
    ------
    KoinaUnreachableError
        The service failed every retry.
    ValueError
        The PSM table and the HDF disagree on which spectra exist, or too few
        anchor peptides remain for retention-time calibration.

    Notes
    -----
    Prosit accepts 7-30 residues over the 20 standard amino acids. Longer or
    non-standard peptides get ``NaN`` for ``feat_spectral_angle``; they are
    counted in ``report.n_out_of_domain``. Downstream rescoring must decide
    explicitly what to do with them rather than treating ``NaN`` as a low score.
    """
    missing = [c for c in IDENTITY_COLUMNS if c not in psm.columns]
    if missing:
        raise ValueError(f"psm table is missing identity columns: {missing}")

    started = time.monotonic()
    run = read_observed_run(hdf_path)
    seconds_spectra = time.monotonic() - started

    row_of_spec = pd.Series(np.arange(run.spec_idx.size), index=run.spec_idx)
    positions = row_of_spec.reindex(psm["spec_idx"].to_numpy())
    if positions.isna().any():
        n_missing = int(positions.isna().sum())
        raise ValueError(f"{n_missing} spec_idx values in the PSM table are absent from {hdf_path}")
    positions = positions.to_numpy(dtype=np.int64)

    sequences = psm["Sequence"].astype(str).to_numpy()
    in_domain = np.array([is_prosit_compatible(s) for s in sequences])

    # DeepLC predicts any peptide, so retention time calibrates on every CDS
    # target; the collision-energy grid only sees the ones Prosit accepts.
    cds_targets = anchor_mask(psm)
    spectra = PsmSpectra(
        sequences=sequences,
        charges=run.charge[positions],
        positions=positions,
        anchors=cds_targets & in_domain,
    )
    cache = FragmentCache(settings.cache_dir)

    collision_energy = settings.collision_energy
    if collision_energy is None:
        collision_energy, grid_scores = calibrate_collision_energy(
            spectra=spectra,
            run=run,
            client=clients.fragment,
            cache=cache,
            settings=settings,
        )
        ce_source = "grid-calibrated on CDS target anchors"
    else:
        grid_scores = []
        ce_source = "supplied by caller"

    started = time.monotonic()
    fragments, n_cached = cache.fetch(
        keys=list(zip(spectra.sequences[in_domain], spectra.charges[in_domain], strict=True)),
        collision_energy=collision_energy,
        client=clients.fragment,
    )
    seconds_prosit = time.monotonic() - started

    started = time.monotonic()
    angles = np.full(len(psm), np.nan)
    for i in np.flatnonzero(in_domain):
        predicted = fragments[(spectra.sequences[i], int(spectra.charges[i]))]
        observed_mz, observed_intensity = run.peaks(spectra.positions[i])
        angles[i] = spectral_angle(
            predicted_mz=predicted[0],
            predicted_intensity=predicted[1],
            observed_mz=observed_mz,
            observed_intensity=observed_intensity,
            tolerance_ppm=settings.tolerance_ppm,
        )
    seconds_matching = time.monotonic() - started
    cache.flush()

    started = time.monotonic()
    indexed_rt = predict_indexed_rt(
        sequences=spectra.sequences,
        client=clients.retention,
        cache_dir=settings.cache_dir,
    )
    seconds_deeplc = time.monotonic() - started

    predicted_irt = np.array([indexed_rt[s] for s in spectra.sequences])
    observed_rt = run.retention_time[spectra.positions]
    calibration = calibrate_retention_time(
        indexed_rt=predicted_irt[cds_targets],
        observed_rt=observed_rt[cds_targets],
    )
    delta_rt = calibration.apply(predicted_irt) - observed_rt

    features = psm.loc[:, list(IDENTITY_COLUMNS)].copy()
    features["feat_spectral_angle"] = angles
    features["feat_neg_abs_delta_rt"] = -np.abs(delta_rt)

    report = KoinaFeatureReport(
        n_rows=len(features),
        collision_energy=collision_energy,
        collision_energy_source=ce_source,
        collision_energy_grid=grid_scores,
        retention_calibration=calibration,
        n_out_of_domain=int((~in_domain).sum()),
        n_prosit_peptides=len(fragments),
        n_deeplc_peptides=len(indexed_rt),
        n_prosit_cached=n_cached,
        seconds_prosit=seconds_prosit,
        seconds_deeplc=seconds_deeplc,
        seconds_spectra=seconds_spectra,
        seconds_matching=seconds_matching,
    )
    return features, report


def spectral_angle(
    predicted_mz: np.ndarray,
    predicted_intensity: np.ndarray,
    observed_mz: np.ndarray,
    observed_intensity: np.ndarray,
    tolerance_ppm: float = DEFAULT_TOLERANCE_PPM,
) -> float:
    """Normalized spectral contrast angle between a predicted and an observed spectrum.

    The comparison runs over the *predicted* ion list: each predicted b/y ion is
    paired with the most intense observed peak inside ``+/- tolerance_ppm`` of
    its m/z, or with zero if the spectrum has no peak there. Observed peaks that
    no predicted ion claims are ignored, which is the usual convention and the
    reason a noisy spectrum is not penalised for its noise.

    Both intensity vectors are L2-normalised, so only the *shape* of the
    fragmentation pattern is compared, then

    ``SA = 1 - 2 * arccos(cosine) / pi``

    which is 1 for identical shapes and 0 for disjoint ones.

    Parameters
    ----------
    predicted_mz, predicted_intensity
        Prosit's b/y ion series for the peptide.
    observed_mz, observed_intensity
        The recorded peak list, ascending in m/z.
    tolerance_ppm
        Half-width of the match window.

    Returns
    -------
    float
        SA in ``[0, 1]``, or ``NaN`` if the peptide has no predicted ions.
    """
    if predicted_mz.size == 0:
        return float("nan")
    matched = match_intensities(observed_mz, observed_intensity, predicted_mz, tolerance_ppm)
    predicted_norm = float(np.linalg.norm(predicted_intensity))
    matched_norm = float(np.linalg.norm(matched))
    if predicted_norm == 0.0 or matched_norm == 0.0:
        return 0.0
    cosine = float(predicted_intensity @ matched) / (predicted_norm * matched_norm)
    cosine = min(1.0, max(0.0, cosine))
    return 1.0 - 2.0 * float(np.arccos(cosine)) / np.pi


def match_intensities(
    observed_mz: np.ndarray,
    observed_intensity: np.ndarray,
    predicted_mz: np.ndarray,
    tolerance_ppm: float,
) -> np.ndarray:
    """Intensity of the tallest observed peak near each predicted ion, else zero.

    ``observed_mz`` must be ascending; the two binary searches per ion make this
    O(n_ions * log n_peaks) rather than a full outer comparison, which matters
    because spectra here carry a median of 2,600 peaks.
    """
    tolerance = predicted_mz * (tolerance_ppm * 1e-6)
    lower = np.searchsorted(observed_mz, predicted_mz - tolerance, side="left")
    upper = np.searchsorted(observed_mz, predicted_mz + tolerance, side="right")
    matched = np.zeros(predicted_mz.size)
    for k in range(predicted_mz.size):
        if upper[k] > lower[k]:
            matched[k] = observed_intensity[lower[k] : upper[k]].max()
    return matched


def calibrate_retention_time(
    indexed_rt: np.ndarray,
    observed_rt: np.ndarray,
    *,
    min_anchors: int = MIN_RT_ANCHORS,
    trim_rounds: int = 2,
    trim_sigmas: float = 3.0,
) -> RetentionTimeCalibration:
    """Fit ``observed_rt ~ a * indexed_rt + b`` on anchor peptides, robustly.

    DeepLC returns an indexed retention time on an arbitrary scale, so the
    difference against a real gradient is meaningless until the scale is fixed.
    The fit is ordinary least squares followed by ``trim_rounds`` rounds of
    dropping points more than ``trim_sigmas`` robust standard deviations
    (1.4826 * MAD) from the line, which keeps a handful of badly mispredicted or
    misidentified anchors from tilting it.

    Parameters
    ----------
    indexed_rt, observed_rt
        Paired values for the anchor peptides only.
    min_anchors
        Refuse to fit fewer than this many surviving points.
    trim_rounds, trim_sigmas
        Outlier rejection schedule.

    Returns
    -------
    RetentionTimeCalibration

    Raises
    ------
    ValueError
        Too few anchors, or the anchors carry no spread in ``indexed_rt``.
    """
    keep = np.isfinite(indexed_rt) & np.isfinite(observed_rt)
    x, y = indexed_rt[keep], observed_rt[keep]
    if x.size < min_anchors:
        raise ValueError(f"retention-time calibration needs >= {min_anchors} anchors, got {x.size}")
    if np.ptp(x) == 0:
        raise ValueError("anchor peptides all share one predicted retention time")

    slope, intercept = np.polyfit(x, y, 1)
    for _ in range(trim_rounds):
        residual = y - (slope * x + intercept)
        centred = residual - np.median(residual)
        # 1.4826 * MAD is the robust standard deviation. A handful of anchors
        # sitting exactly on the line drives MAD to zero, which would leave the
        # outliers in, so fall back to the plain standard deviation there.
        mad = float(np.median(np.abs(centred)))
        scale = 1.4826 * mad if mad > 0.0 else float(np.std(centred))
        if scale == 0.0:
            break
        inliers = np.abs(centred) <= trim_sigmas * scale
        if inliers.sum() < min_anchors:
            break
        x, y = x[inliers], y[inliers]
        slope, intercept = np.polyfit(x, y, 1)

    residual = y - (slope * x + intercept)
    return RetentionTimeCalibration(
        slope=float(slope),
        intercept=float(intercept),
        n_anchors=int(x.size),
        residual_mad=float(np.median(np.abs(residual))),
    )


def calibrate_collision_energy(
    *,
    spectra: PsmSpectra,
    run: ObservedRun,
    client: PredictionClient | None,
    cache: "FragmentCache",
    settings: KoinaSettings = DEFAULT_KOINA_SETTINGS,
) -> tuple[float, list[tuple[float, float]]]:
    """Pick the NCE that best explains known-good spectra.

    Neither cohort's HDF records a usable collision energy (the MPNST files
    carry ``nce == 0`` for every spectrum; the plasma files have no such field),
    so the setting is recovered from the data: predict ``spectra.anchors`` at
    every energy in ``settings.ce_grid`` and keep the one with the highest
    median spectral angle. Anchors are CDS-annotated targets, which are the
    identifications least likely to be wrong.

    Returns
    -------
    best_energy, grid_scores
        The chosen NCE and every ``(energy, median SA)`` pair, so the curve can
        be inspected for a flat or bimodal optimum.

    Raises
    ------
    ValueError
        No usable anchor spectra.
    """
    candidates = np.flatnonzero(spectra.anchors)
    if candidates.size == 0:
        raise ValueError("no CDS target anchors available for collision-energy calibration")
    if candidates.size > settings.ce_anchors:
        rng = np.random.default_rng(0)
        candidates = np.sort(rng.choice(candidates, size=settings.ce_anchors, replace=False))

    keys = list(zip(spectra.sequences[candidates], spectra.charges[candidates], strict=True))
    grid_scores: list[tuple[float, float]] = []
    for energy in settings.ce_grid:
        fragments, _ = cache.fetch(keys=keys, collision_energy=energy, client=client)
        angles = np.array(
            [
                spectral_angle(
                    *fragments[(spectra.sequences[i], int(spectra.charges[i]))],
                    *run.peaks(spectra.positions[i]),
                    tolerance_ppm=settings.tolerance_ppm,
                )
                for i in candidates
            ]
        )
        grid_scores.append((float(energy), float(np.nanmedian(angles))))

    best_energy = max(grid_scores, key=lambda pair: pair[1])[0]
    return best_energy, grid_scores


def predict_indexed_rt(
    sequences: Iterable[str],
    *,
    client: PredictionClient | None = None,
    cache_dir: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, float]:
    """Indexed retention time per unique peptide, from DeepLC via Koina.

    Results are cached on disk keyed by sequence alone, because DeepLC takes no
    other input; the same peptide recurs across spectra and across samples.
    """
    unique = sorted(set(sequences))
    cache_path = None if cache_dir is None else Path(cache_dir) / "deeplc_irt.parquet"
    cached: dict[str, float] = {}
    if cache_path is not None and cache_path.exists():
        table = pd.read_parquet(cache_path)
        cached = dict(zip(table["sequence"], table["irt"], strict=True))

    wanted = [s for s in unique if s not in cached]
    if wanted:
        client = client or _build_client(DEEPLC_MODEL)
        for start in range(0, len(wanted), batch_size):
            chunk = wanted[start : start + batch_size]
            frame = pd.DataFrame({"peptide_sequences": chunk})
            answer = _predict_with_retry(client, frame, f"{DEEPLC_MODEL} batch")
            irt = np.asarray(answer["irt"], dtype=float)
            if irt.size != len(chunk):
                raise KoinaUnreachableError(f"{DEEPLC_MODEL} returned {irt.size} values for {len(chunk)} peptides")
            cached.update(zip(chunk, irt.tolist(), strict=True))
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"sequence": list(cached), "irt": list(cached.values())}).to_parquet(cache_path, index=False)

    return {s: cached[s] for s in unique}


class FragmentCache:
    """Disk-backed Prosit predictions keyed by ``(sequence, charge, NCE)``.

    A run proposes ~38,000 distinct (peptide, charge) pairs and most of them
    recur in the next run, so the cache is shared across samples. The collision
    energy is part of the key because grid calibration queries several.
    """

    def __init__(self, cache_dir: Path | None) -> None:
        self.path = None if cache_dir is None else Path(cache_dir) / "prosit_fragments.parquet"
        self.entries: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._dirty = False
        if self.path is not None and self.path.exists():
            table = pd.read_parquet(self.path)
            for sequence, charge, energy, mz, intensity in table.itertuples(index=False):
                self.entries[(sequence, int(charge), int(energy))] = (
                    np.asarray(mz, dtype=float),
                    np.asarray(intensity, dtype=float),
                )

    def fetch(
        self,
        *,
        keys: Sequence[tuple[str, int]],
        collision_energy: float,
        client: PredictionClient | None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> tuple[dict[tuple[str, int], tuple[np.ndarray, np.ndarray]], int]:
        """Predicted ion series for every ``(sequence, charge)``, hitting Koina only as needed.

        Returns the mapping plus the number of pairs served from cache.
        """
        energy_key = round(collision_energy)
        unique = sorted({(sequence, int(charge)) for sequence, charge in keys})
        hits = [k for k in unique if (k[0], k[1], energy_key) in self.entries]
        wanted = [k for k in unique if (k[0], k[1], energy_key) not in self.entries]

        if wanted:
            client = client or _build_client(PROSIT_MODEL)
            for start in range(0, len(wanted), batch_size):
                chunk = wanted[start : start + batch_size]
                frame = pd.DataFrame(
                    {
                        "peptide_sequences": [k[0] for k in chunk],
                        "precursor_charges": [k[1] for k in chunk],
                        "collision_energies": [float(collision_energy)] * len(chunk),
                    }
                )
                answer = _predict_with_retry(client, frame, f"{PROSIT_MODEL} batch")
                self._absorb(chunk, energy_key, answer)
            # Flushing here would rewrite the whole cache once per batch and
            # once per collision energy on the grid; the caller flushes instead.
            self._dirty = True

        return (
            {k: self.entries[(k[0], k[1], energy_key)] for k in unique},
            len(hits),
        )

    def _absorb(
        self,
        chunk: Sequence[tuple[str, int]],
        energy_key: int,
        answer: pd.DataFrame,
    ) -> None:
        """Split Koina's long-format answer back into per-peptide ion series.

        Koina returns every ion of every peptide stacked into one frame, with
        the index naming the input row. Boolean-masking once per peptide would
        be quadratic (5,000 peptides x 300,000 rows), so the block boundaries
        are found with two binary searches instead.
        """
        positions = np.asarray(answer.index, dtype=np.int64)
        if positions.size and np.any(np.diff(positions) < 0):
            raise KoinaUnreachableError(f"{PROSIT_MODEL} returned rows out of input order; cannot split them")
        mz = np.asarray(answer["mz"], dtype=float)
        intensity = np.asarray(answer["intensities"], dtype=float)
        bounds = np.searchsorted(positions, np.arange(len(chunk) + 1))
        for offset, key in enumerate(chunk):
            lo, hi = bounds[offset], bounds[offset + 1]
            # Koina emits non-positive intensity for ions the precursor charge
            # makes impossible; they carry no information about the match.
            block_mz, block_intensity = mz[lo:hi], intensity[lo:hi]
            keep = block_intensity > 0.0
            order = np.argsort(block_mz[keep])
            self.entries[(key[0], key[1], energy_key)] = (
                block_mz[keep][order],
                block_intensity[keep][order],
            )

    def flush(self) -> None:
        """Persist the cache if anything new was fetched."""
        if self.path is None or not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "sequence": [k[0] for k in self.entries],
                "charge": [k[1] for k in self.entries],
                "collision_energy": [k[2] for k in self.entries],
                "mz": [v[0].tolist() for v in self.entries.values()],
                "intensity": [v[1].tolist() for v in self.entries.values()],
            }
        ).to_parquet(self.path, index=False)
        self._dirty = False


def read_observed_run(hdf_path: Path) -> ObservedRun:
    """Load one run's peak lists, precursor charges and retention times.

    The two cohorts were converted by different tool versions: the plasma HDFs
    name the retention time ``rt``, the unenriched MPNST HDFs name it ``rt_x``.
    Both are minutes since injection. Peaks are loaded in blocks and cast to
    float32 so a 139-million-peak run stays near 1 GB.
    """
    with h5py.File(hdf_path, "r") as handle:
        precursors = handle["library/precursor_df"]
        rt_name = next((name for name in ("rt", "rt_x") if name in precursors), None)
        if rt_name is None:
            raise ValueError(f"{hdf_path} has no retention-time column (tried rt, rt_x)")
        spec_idx = np.asarray(precursors["spec_idx"][()], dtype=np.int64)
        charge = np.asarray(precursors["charge"][()], dtype=np.int64)
        retention_time = np.asarray(precursors[rt_name][()], dtype=float)
        start = np.asarray(precursors["flat_frag_start_idx"][()], dtype=np.int64)
        stop = np.asarray(precursors["flat_frag_stop_idx"][()], dtype=np.int64)
        mz = _read_float32(handle["library/fragment_df/mz"])
        intensity = _read_float32(handle["library/fragment_df/intensity"])

    return ObservedRun(
        spec_idx=spec_idx,
        charge=charge,
        retention_time=retention_time,
        start=start,
        stop=stop,
        mz=mz,
        intensity=intensity,
    )


def anchor_mask(psm: pd.DataFrame) -> np.ndarray:
    """Rows used to calibrate collision energy and retention time.

    CDS-annotated targets that won their genome-search competition: the subset
    whose sequences are most likely to be correct, and therefore the only subset
    whose spectra and elution times can teach us about the instrument.
    """
    return (
        (psm["competition_state"].astype("string") == "target") & (psm["Annotation"].astype("string") == "CDS")
    ).to_numpy(dtype=bool)


def is_prosit_compatible(sequence: str) -> bool:
    """Whether Prosit can predict this peptide at all.

    The 2020 HCD model was trained on tryptic peptides of 7-30 residues over the
    20 standard amino acids; anything else is outside its domain and gets a
    missing feature rather than a fabricated one.
    """
    return PROSIT_MIN_LENGTH <= len(sequence) <= PROSIT_MAX_LENGTH and set(sequence) <= PROSIT_ALPHABET


def _read_float32(dataset: h5py.Dataset, block: int = 1 << 23) -> np.ndarray:
    """Read a large 1-D HDF dataset into float32 without a float64 temporary."""
    out = np.empty(dataset.shape[0], dtype=np.float32)
    for start in range(0, out.size, block):
        out[start : start + block] = dataset[start : start + block]
    return out


def _build_client(model_name: str) -> PredictionClient:
    """Construct a real Koina client, which contacts the service immediately."""
    try:
        return Koina(model_name, server_url=KOINA_SERVER, ssl=True)
    # Broad for the same reason as the retry loop below: the constructor pings
    # the server, so it can fail from anywhere in the tritonclient/grpc/TLS
    # stack. Ruff does not flag this one because the handler re-raises.
    except Exception as error:
        raise KoinaUnreachableError(f"could not reach Koina model {model_name} at {KOINA_SERVER}: {error}") from error


def _require_long_frame(answer: KoinaAnswer, description: str) -> pd.DataFrame:
    """Insist on koinapy's long-format answer, the only shape this module reads.

    Parameters
    ----------
    answer
        Whatever :meth:`PredictionClient.predict` returned.
    description
        Which request produced it, for the error message.

    Returns
    -------
    pd.DataFrame
        ``answer`` unchanged.

    Raises
    ------
    TypeError
        If the client answered with the raw ``{output name: array}`` dict.
    """
    if isinstance(answer, pd.DataFrame):
        return answer
    # Reshaping the dict here would skip the ``min_intensity`` cut koinapy
    # applies while building the frame. The near-zero predicted ions it drops
    # would then be paired against whatever tall observed peak sits within the
    # 20 ppm window, moving every spectral angle already reported.
    raise TypeError(
        f"{description} answered with a dict of {sorted(answer)}; this module reads koinapy's long frame "
        "(df_output=True), which is what the reported feature values were measured from"
    )


@dataclass(frozen=True)
class _RetryPolicy:
    """How hard to push a Koina request before declaring the service unreachable.

    Attributes
    ----------
    attempts
        Total calls, including the first.
    base_delay
        Seconds to wait after the first failure; each later wait doubles it.
    sleep
        How to wait. Tests pass a recorder so the suite spends none of the
        backoff; production leaves it as :func:`time.sleep`.
    """

    attempts: int = DEFAULT_RETRY_ATTEMPTS
    base_delay: float = DEFAULT_RETRY_DELAY_S
    sleep: Callable[[float], None] = time.sleep


DEFAULT_RETRY_POLICY = _RetryPolicy()


def _predict_with_retry(
    client: PredictionClient,
    frame: pd.DataFrame,
    description: str,
    *,
    retry: _RetryPolicy = DEFAULT_RETRY_POLICY,
) -> pd.DataFrame:
    """Call Koina, retrying transient failures, then give up loudly.

    Silence is the dangerous failure mode here: a null feature column would be
    read downstream as "every peptide explains its spectrum badly". So an
    exhausted retry budget raises instead.
    """
    last_error: Exception | None = None
    for attempt in range(1, retry.attempts + 1):
        try:
            answer = client.predict(frame)
        # Anything under koinapy surfaces here: InferenceServerException from
        # tritonclient, RpcError from grpc, OSError/SSLError from the TLS
        # transport below it, NotImplementedError or KeyError from koinapy's own
        # batch merging. Naming them would mean importing two more packages just
        # to reference exception classes, and any class left off the list would
        # turn one transient fault into a dead multi-hour run. Nothing is
        # swallowed: the last failure is re-raised as KoinaUnreachableError.
        except Exception as error:  # noqa: BLE001
            last_error = error
            if attempt < retry.attempts:
                retry.sleep(retry.base_delay * 2.0 ** (attempt - 1))
        else:
            return _require_long_frame(answer, description)
    raise KoinaUnreachableError(f"{description} failed after {retry.attempts} attempts: {last_error}") from last_error


app = typer.Typer(
    add_completion=False,
    help="Prosit spectral-angle and DeepLC retention-time features from Koina.",
)


@app.command()
def run(
    psm_path: Path = typer.Option(..., help="psm_results.parquet for one run."),
    hdf_path: Path = typer.Option(..., help="Spectrum HDF for the same run."),
    output_path: Path = typer.Option(..., help="Where to write koina_features.parquet."),
    cache_dir: Path = typer.Option(Path(".context/dark/koina_cache"), help="Cross-run prediction cache."),
    collision_energy: float | None = typer.Option(None, help="Fixed NCE; omit to calibrate on CDS target anchors."),
) -> None:
    """Write the Koina feature table for one run and print the calibration report."""
    psm = pd.read_parquet(psm_path)
    features, report = build_koina_features(
        psm,
        hdf_path,
        settings=KoinaSettings(collision_energy=collision_energy, cache_dir=cache_dir),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=False)
    typer.echo(
        f"rows={report.n_rows} nce={report.collision_energy} ({report.collision_energy_source})\n"
        f"grid={report.collision_energy_grid}\n"
        f"rt={report.retention_calibration}\n"
        f"out_of_domain={report.n_out_of_domain} "
        f"prosit_peptides={report.n_prosit_peptides} cached={report.n_prosit_cached}\n"
        f"seconds spectra={report.seconds_spectra:.1f} prosit={report.seconds_prosit:.1f} "
        f"match={report.seconds_matching:.1f} deeplc={report.seconds_deeplc:.1f}"
    )


def main() -> None:
    """Entry point for ``python -m kaleidoscope.koina_features``."""
    app()


if __name__ == "__main__":
    main()
