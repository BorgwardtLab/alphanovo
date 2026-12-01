"""Validated precision curves, bootstrap bands, and availability reporting."""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger

from experiments.benchmark.staging import normalize_species

AvailabilityStatus = Literal[
    "observed",
    "missing_export",
    "missing_species",
    "unsweepable",
    "insufficient_variation",
]
_AVAILABILITY_COLUMNS = ["dataset", "species", "model", "status", "detail"]


@dataclass(frozen=True)
class PrCurveCatalog:
    """Species-specific PR curves and explicit availability states."""

    curves: dict[str, dict[str, dict[str, pd.DataFrame]]]
    availability: pd.DataFrame


@dataclass(frozen=True)
class PrBootstrapConfig:
    """Configure pointwise precision-curve confidence bands.

    Parameters
    ----------
    num_replicates : int, default=5000
        Number of stratified benchmark-entry-bootstrap replicates.
    confidence_level : float, default=0.95
        Central pointwise interval coverage.
        Bounds are shown only where every bootstrap replicate reaches the
        requested recall or coverage. Elsewhere, retain the support fraction
        and set the bounds to NaN.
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
    """Configure precision-curve resolution and uncertainty.

    Parameters
    ----------
    n_points : int, default=200
        Maximum tied confidence thresholds retained per curve.
    bootstrap : PrBootstrapConfig, optional
        Benchmark-entry bootstrap configuration. ``None`` omits confidence bands.
    """

    n_points: int = 200
    bootstrap: PrBootstrapConfig | None = None

    def __post_init__(self) -> None:
        if self.n_points < 1:
            raise ValueError("n_points must be positive")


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


def _ranked_scores(frame: pd.DataFrame) -> pd.Series:
    emitted = frame["emitted"]
    if emitted.isna().any() or not emitted.isin([True, False]).all():
        raise ValueError("precision curves require boolean prediction emission flags")
    return pd.to_numeric(frame["score"], errors="coerce").where(emitted.astype(bool))


def _ranked_curve(
    frame: pd.DataFrame,
    n_points: int,
    total: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if n_points < 1:
        raise ValueError("n_points must be positive")

    scores = _ranked_scores(frame).to_numpy(dtype=float)
    scored = ~np.isnan(scores)
    correct = frame["is_correct"].to_numpy(dtype=bool)[scored]
    score = scores[scored]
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


def full_threshold_curve(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate every complete score-tie operating point on a PSM population.

    Parameters
    ----------
    frame : pandas.DataFrame
        One benchmark entry per PSM, containing ``score`` and binary ``emitted``
        and ``is_correct`` columns. Pool species before calling. Empty
        predictions cannot be correct. The existing curve policy ranks emitted
        predictions with non-NaN numeric scores, including positive and negative
        infinity; unparseable scores are treated as missing. All entries remain
        in the recall and coverage denominator.

    Returns
    -------
    pandas.DataFrame
        Ascending native ``threshold`` values with ``recall``, ``coverage``,
        ``precision``, integer ``retained_predictions`` and
        ``correct_retained_predictions``. Every threshold retains all predictions
        with scores greater than or equal to it. No score groups are sampled,
        split or removed, and no origin, interpolation, smoothing, envelope or
        confidence interval is added. An empty scored population produces an
        empty table; one distinct score produces one complete operating point.
        Attributes record ``n_total``, ``n_predictions``, ``n_emitted``,
        ``n_scored``, ``n_missing_score`` among emissions, and ``n_abstained``.
    """
    required = {"score", "emitted", "is_correct"}
    if not required <= set(frame):
        raise ValueError(f"Full threshold curves require columns {sorted(required)}")
    if not frame[["emitted", "is_correct"]].isin([True, False]).all().all():
        raise ValueError("Prediction emission and correctness must be binary")
    emitted = frame["emitted"].to_numpy(dtype=bool)
    correct = frame["is_correct"].to_numpy(dtype=bool)
    if (correct & ~emitted).any():
        raise ValueError("Empty predictions cannot be correct")
    total = len(frame)
    scores = _ranked_scores(frame)
    recall, coverage, precision, thresholds = _ranked_curve(frame, n_points=max(1, total), total=total)
    retained = np.rint(coverage * total).astype(np.int64)
    matched = np.rint(recall * total).astype(np.int64)
    assert len(thresholds) == scores.nunique()
    assert ((matched >= 0) & (matched <= retained) & (retained <= total)).all()
    if len(thresholds):
        assert retained[0] == scores.notna().sum()
        assert np.array_equal(retained / total, coverage)
        assert np.array_equal(matched / total, recall)
        assert np.array_equal(matched / retained, precision)
    curve = pd.DataFrame(
        {
            "threshold": thresholds,
            "recall": recall,
            "coverage": coverage,
            "precision": precision,
            "retained_predictions": retained,
            "correct_retained_predictions": matched,
        }
    )
    curve.attrs.update(
        n_total=total,
        n_predictions=total,
        n_emitted=int(emitted.sum()),
        n_scored=int(scores.notna().sum()),
        n_missing_score=int((emitted & scores.isna().to_numpy()).sum()),
        n_abstained=int((~emitted).sum()),
    )
    assert curve.attrs["n_scored"] + curve.attrs["n_missing_score"] + curve.attrs["n_abstained"] == total
    return curve


def pr_curve(
    frame: pd.DataFrame, n_points: int = 200, total: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep peptide precision and recall without splitting tied scores.

    ``total`` is the full PSM denominator. Abstaining entries and predictions
    without a non-NaN measured score remain in that denominator but do not enter
    the confidence sweep. If the number of observed tie groups exceeds
    ``n_points``, sample operating points uniformly over the ranked groups, retaining the
    tightest and loosest thresholds.

    Returns the ``recall``, ``precision``, and ascending ``threshold`` arrays.
    """
    recall, _, precision, thresholds = _ranked_curve(frame, n_points, total)
    return recall, precision, thresholds


def precision_coverage_curve(
    frame: pd.DataFrame, n_points: int = 200, total: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep peptide precision and Casanovo-style coverage of reference PSMs.

    Coverage is the number of emitted non-NaN-confidence predictions retained at a
    threshold divided by ``total``, the number of reference PSMs in the test set.
    Consequently, a model without a scored prediction for every reference entry ends
    below 100% coverage. Tied scores always enter together.

    Returns the ``coverage``, ``precision``, and ascending ``threshold`` arrays.
    """
    _, coverage, precision, thresholds = _ranked_curve(frame, n_points, total)
    return coverage, precision, thresholds


def _read_psm(path: Path) -> tuple[pd.DataFrame | None, AvailabilityStatus, str]:
    if not path.exists():
        return None, "missing_export", "per-PSM export is absent"
    columns = pd.read_csv(path, nrows=0).columns
    if "score" not in columns:
        return None, "unsweepable", ""

    required = {"is_correct", "score", "emitted", "species"}
    missing = sorted(required.difference(columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
    frame = pd.read_csv(path, usecols=list(required))
    present = frame["species"].notna()
    frame.loc[present, "species"] = frame.loc[present, "species"].map(normalize_species)
    return frame, "observed", ""


def _curve_frame(frame: pd.DataFrame, n_points: int) -> pd.DataFrame | None:
    scores = _ranked_scores(frame)
    if scores.nunique() < 2:
        return None
    recall, coverage, precision, thresholds = _ranked_curve(frame, n_points, len(frame))
    curve = pd.DataFrame(
        {
            "recall": recall,
            "coverage": coverage,
            "precision": precision,
            "threshold": thresholds,
        }
    )
    curve.attrs["n_scored"] = int(scores.notna().sum())
    curve.attrs["n_predictions"] = len(frame)
    curve.attrs["n_total"] = len(frame)
    return curve


def _derived_bootstrap_seed(config: PrBootstrapConfig, key: str) -> int:
    payload = f"{config.seed}:{key}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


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
            raise ValueError("precision bootstrap stratum has an invalid PSM denominator")

        scores = _ranked_scores(stratum).to_numpy(dtype=float)
        scored = ~np.isnan(scores)
        score = scores[scored]
        correct = stratum["is_correct"].to_numpy(dtype=bool)[scored]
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
    """Vertically average replicate curves; suppress partial-support intervals.

    Each replicate's achieved ``(x, precision)`` points are interpolated onto
    ``target_x`` before the per-``x`` quantiles are taken, which is vertical
    averaging with bootstrap pointwise intervals [1]_.

    Linear interpolation between operating points is not exact in PR space
    [2]_. The band is built on the caller's dense threshold grid rather than on
    sparse operating points, and tied abscissae collapse to their min/max
    precision envelope, which widens the band rather than narrowing it. The
    residual bias is not quantified.

    Conservative support rule: an interval is reported only if every replicate
    reaches this abscissa. Quantiles of the surviving subset at a tail condition
    on an unusually successful draw and are not the advertised bootstrap CI.
    ``support`` is always returned, including at suppressed abscissae.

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
        if not finite.any():
            continue
        order = np.argsort(sample_x[finite], kind="stable")
        ordered_x = sample_x[finite][order]
        ordered_precision = sample_precision[finite][order]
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
    supported = support == 1.0
    alpha = (1 - confidence_level) / 2
    if supported.any():
        low[supported] = np.quantile(
            interpolated_low[:, supported],
            alpha,
            axis=0,
        )
        high[supported] = np.quantile(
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

    Each stratum is resampled to its own PSM denominator, the replicate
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

    hits, kept = _bootstrap_ranked_counts(strata, thresholds, config, key)
    precision = np.full(hits.shape, np.nan)
    np.divide(hits, kept, out=precision, where=kept > 0)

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

    curve.attrs["bootstrap_method"] = "species-stratified benchmark-entry bootstrap"
    curve.attrs["bootstrap_replicates"] = config.num_replicates
    curve.attrs["bootstrap_confidence_level"] = config.confidence_level
    curve.attrs["bootstrap_seed"] = config.seed
    curve.attrs["bootstrap_support_rule"] = "all_replicates"
    curve.attrs["bootstrap_inference_scope"] = "conditional_on_entries"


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


def _species_curve(
    frame: pd.DataFrame, settings: PrCurveSettings, key: str
) -> tuple[pd.DataFrame | None, AvailabilityStatus, str]:
    if frame.empty:
        return None, "missing_species", "species is absent from the per-PSM export"
    curve = _curve_frame(frame, settings.n_points)
    if curve is None:
        return None, "insufficient_variation", "fewer than two distinct non-NaN scores among emitted predictions"

    if settings.bootstrap is not None:
        _attach_precision_bands(curve, frame, None, settings.bootstrap, key)
    return curve, "observed", f"{curve.attrs['n_scored']} scored predictions from {len(frame)} reference PSMs"


def load_species_pr_curves(
    root: Path,
    expected_species: Mapping[str, Sequence[str]],
    models: Sequence[str],
    settings: PrCurveSettings | None = None,
) -> PrCurveCatalog:
    """Load precision curves and availability for each requested species and model.

    Parameters
    ----------
    root : pathlib.Path
        Benchmark root containing per-model PSM exports.
    expected_species : mapping
        Species per benchmark dataset, in display order.
    models : sequence of str
        Model identities in configuration order.
    settings : PrCurveSettings, optional
        Curve resolution and optional bootstrap-band configuration.

    Returns
    -------
    PrCurveCatalog
        Species-specific curves and an availability record for each requested
        combination. Exports without a score column are unsweepable.
    """
    settings = settings or PrCurveSettings()
    curves: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}
    availability: list[dict[str, str]] = []
    for dataset, configured_species in expected_species.items():
        species_order = list(dict.fromkeys(normalize_species(value) for value in configured_species))
        curves[dataset] = {species: {} for species in species_order}
        for model in dict.fromkeys(models):
            frame, status, detail = _read_psm(root / "psm" / f"{model}_{dataset}.csv")
            for species in species_order:
                if frame is not None:
                    species_frame = frame.loc[frame["species"].eq(species)]
                    curve, status, detail = _species_curve(species_frame, settings, f"{dataset}/{species}/{model}")
                    if curve is not None:
                        curves[dataset][species][model] = curve
                availability.append(_availability_row(dataset, species, model, status, detail))
    return PrCurveCatalog(curves, pd.DataFrame(availability, columns=_AVAILABILITY_COLUMNS))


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
        Benchmark dataset whose per-PSM exports are pooled.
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
        frame, status, _ = _read_psm(csv_path)
        if frame is None:
            if status == "missing_export":
                logger.warning(f"{model}/{dataset}: no per-PSM export at {csv_path}; omitting from every regime curve")
            else:
                logger.warning(f"{model}/{dataset}: correctness-only export has no confidence to rank; omitting")
            continue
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
