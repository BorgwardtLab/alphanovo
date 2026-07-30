"""Fail-closed ECDF mixture-model FDR for spectrum-level competitions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import mannwhitneyu

MIN_CALIBRATION_TARGETS = 100
MIN_CALIBRATION_DECOYS = 100
CALIBRATION_ALPHA = 0.01


def _ecdf(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Evaluate the empirical CDF of ``values`` on ``grid``."""
    sorted_values = np.sort(values)
    return np.searchsorted(sorted_values, grid, side="right") / len(sorted_values)


def _dkw_radius(sample_size: int, alpha: float = CALIBRATION_ALPHA / 4) -> float:
    """Return a two-sided Dvoretzky-Kiefer-Wolfowitz ECDF radius."""
    return float(np.sqrt(np.log(2.0 / alpha) / (2.0 * sample_size)))


def _tail_and_local_mass(values: np.ndarray, queries: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Return inclusive upper-tail and ``±eps`` masses at each query score."""
    sorted_values = np.sort(values)
    tail = (len(sorted_values) - np.searchsorted(sorted_values, queries, side="left")) / len(sorted_values)
    lower = np.searchsorted(sorted_values, queries - eps, side="left")
    upper = np.searchsorted(sorted_values, queries + eps, side="right")
    return tail, (upper - lower) / len(sorted_values)


def _subtracted_target_ecdf(
    anchor_targets: np.ndarray,
    anchor_decoys: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """Build the anchor-decoy-subtracted target ECDF used by Peptide-PRISM."""
    if len(anchor_decoys) == 0 or len(anchor_targets) <= len(anchor_decoys):
        raise ValueError("anchor target ECDF is not identifiable from the available anchor decoys")
    n_targets, n_decoys = len(anchor_targets), len(anchor_decoys)
    raw = (n_targets * _ecdf(anchor_targets, grid) - n_decoys * _ecdf(anchor_decoys, grid)) / (n_targets - n_decoys)
    monotone = np.minimum(1.0, np.maximum(0.0, np.maximum.accumulate(raw)))
    monotone = monotone / max(monotone[-1], np.finfo(float).eps)
    return np.minimum(1.0, monotone)


def _subtracted_target_error(
    anchor_targets: np.ndarray,
    anchor_decoys: np.ndarray,
    alpha: float,
) -> float:
    target_error = _dkw_radius(len(anchor_targets), alpha)
    decoy_error = _dkw_radius(len(anchor_decoys), alpha)
    numerator = len(anchor_targets) * target_error + len(anchor_decoys) * decoy_error
    return min(1.0, numerator / (len(anchor_targets) - len(anchor_decoys)))


def _probability_target_exceeds_decoy(targets: np.ndarray, decoys: np.ndarray) -> float:
    """Return the empirical target-vs-decoy AUC, with ties worth one half."""
    ordered_decoys = np.sort(decoys)
    lower = np.searchsorted(ordered_decoys, targets, side="left")
    upper = np.searchsorted(ordered_decoys, targets, side="right")
    return float(np.mean((lower + 0.5 * (upper - lower)) / len(ordered_decoys)))


@dataclass(frozen=True)
class _GroupCalibration:
    n_targets: int
    n_decoys: int
    target_decoy_auc: float
    target_decoy_pvalue: float
    reason: str

    @property
    def valid(self) -> bool:
        return self.reason == "ok"


@dataclass(frozen=True)
class _ReferenceDistribution:
    decoys: np.ndarray
    score_grid: np.ndarray
    target_ecdf: np.ndarray
    diagnostic_grid: np.ndarray
    target_diagnostic_ecdf: np.ndarray
    decoy_diagnostic_ecdf: np.ndarray
    decoy_ecdf: np.ndarray
    target_error: float
    decoy_error: float
    component_separation: float


@dataclass(frozen=True)
class _AnnotationCalibration:
    pi: float
    pi_lower: float
    pep: np.ndarray | None
    q_values: np.ndarray | None
    gof_distance: float
    gof_bound: float
    reason: str

    @property
    def valid(self) -> bool:
        return self.reason == "ok"


def _assess_group(targets: np.ndarray, decoys: np.ndarray) -> _GroupCalibration:
    if len(targets) < MIN_CALIBRATION_TARGETS:
        return _GroupCalibration(
            len(targets),
            len(decoys),
            np.nan,
            np.nan,
            "fewer_than_100_anchor_targets",
        )
    if len(decoys) < MIN_CALIBRATION_DECOYS:
        return _GroupCalibration(len(targets), len(decoys), np.nan, np.nan, "fewer_than_100_decoys")
    auc = _probability_target_exceeds_decoy(targets, decoys)
    if auc <= 0.5:
        return _GroupCalibration(
            len(targets),
            len(decoys),
            auc,
            np.nan,
            "anchor_targets_not_better_than_decoys",
        )
    pvalue = float(mannwhitneyu(targets, decoys, alternative="greater", method="asymptotic").pvalue)
    if pvalue > CALIBRATION_ALPHA:
        return _GroupCalibration(
            len(targets),
            len(decoys),
            auc,
            pvalue,
            "anchor_target_decoy_separation_not_significant",
        )
    return _GroupCalibration(len(targets), len(decoys), auc, pvalue, "ok")


def _prepare_result(df: pd.DataFrame, seq_col: str, out_col: str) -> pd.DataFrame:
    required = {seq_col, "Score", "Annotation", "Decoy"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"FDR input is missing required columns: {sorted(missing)}")
    result = df.copy().reset_index(drop=True)
    scores = pd.to_numeric(result["Score"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("FDR scores must all be finite")
    if result[seq_col].isna().any() or not result[seq_col].map(lambda value: isinstance(value, str)).all():
        raise ValueError("FDR sequences must be non-null strings")
    if (
        result["Annotation"].isna().any()
        or not result["Annotation"].map(lambda value: isinstance(value, str) and bool(value)).all()
    ):
        raise ValueError("FDR annotations must be non-empty strings")
    invalid_labels = set(result["Decoy"]) - {"T", "D"}
    if invalid_labels:
        raise ValueError(f"FDR target/decoy labels must be T or D: {sorted(invalid_labels, key=str)}")
    result["Score"] = scores
    if "UniqueGenome" not in result.columns:
        result["UniqueGenome"] = "All"
    elif result["UniqueGenome"].isna().any():
        raise ValueError("FDR grouping labels must not be missing")
    result["_length"] = result[seq_col].str.len()
    result["_group"] = result["UniqueGenome"].astype(str) + "_" + result["_length"].astype(str)
    result["pi"] = np.nan
    result["pi_lower"] = np.nan
    result["PEP"] = np.nan
    result[out_col] = np.nan
    result["calibration_valid"] = False
    result["calibration_reason"] = "not_evaluated"
    result["calibration_n_targets"] = 0
    result["calibration_n_decoys"] = 0
    result["calibration_n_anchor_decoys"] = 0
    result["calibration_target_decoy_auc"] = np.nan
    result["calibration_target_decoy_pvalue"] = np.nan
    result["calibration_component_separation"] = np.nan
    result["calibration_gof_distance"] = np.nan
    result["calibration_gof_bound"] = np.nan
    return result


def _fit_annotation(
    observed_scores: np.ndarray,
    reference: _ReferenceDistribution,
    eps: float,
    dkw_alpha: float,
) -> _AnnotationCalibration:
    observed_ecdf = _ecdf(observed_scores, reference.score_grid)
    fit = minimize_scalar(
        lambda p: float(np.sum((observed_ecdf - (p * reference.target_ecdf + (1 - p) * reference.decoy_ecdf)) ** 2)),
        bounds=(0, 1),
        method="bounded",
    )
    if not fit.success or not np.isfinite(fit.x):
        return _AnnotationCalibration(
            np.nan,
            np.nan,
            None,
            None,
            np.nan,
            np.nan,
            "mixture_fit_failed",
        )

    pi = float(fit.x)
    diagnostic_observed_ecdf = _ecdf(observed_scores, reference.diagnostic_grid)
    diagnostic_fitted_ecdf = pi * reference.target_diagnostic_ecdf + (1 - pi) * reference.decoy_diagnostic_ecdf
    gof_distance = float(np.max(np.abs(diagnostic_observed_ecdf - diagnostic_fitted_ecdf)))
    reference_error = pi * reference.target_error + (1 - pi) * reference.decoy_error
    gof_bound = min(1.0, _dkw_radius(len(observed_scores), dkw_alpha) + reference_error)
    if gof_distance > gof_bound:
        return _AnnotationCalibration(
            pi,
            np.nan,
            None,
            None,
            gof_distance,
            gof_bound,
            "annotation_mixture_misfit",
        )

    pi_uncertainty = (
        gof_distance + _dkw_radius(len(observed_scores), dkw_alpha) + max(reference.target_error, reference.decoy_error)
    ) / reference.component_separation
    pi_lower = max(0.0, pi - pi_uncertainty)
    tail_observed, mass_observed = _tail_and_local_mass(observed_scores, observed_scores, eps)
    tail_decoy, mass_decoy = _tail_and_local_mass(reference.decoys, observed_scores, eps)
    observed_count = len(observed_scores)
    tail_counts = observed_count * tail_observed
    local_counts = observed_count * mass_observed
    decoy_count = len(reference.decoys)
    null_scale = (1 - pi_lower) * observed_count / decoy_count
    fdr = np.minimum(1.0, null_scale * (decoy_count * tail_decoy + 1.0) / tail_counts)
    pep = np.minimum(1.0, null_scale * (decoy_count * mass_decoy + 1.0) / local_counts)
    order = np.argsort(observed_scores, kind="stable")
    q_values = np.empty_like(fdr)
    q_values[order] = np.minimum.accumulate(fdr[order])
    return _AnnotationCalibration(pi, pi_lower, pep, q_values, gof_distance, gof_bound, "ok")


def _calibrate_group(  # noqa: PLR0913
    result: pd.DataFrame,
    group: pd.DataFrame,
    *,
    grid_size: int,
    eps: float,
    out_col: str,
    anchor_annotation: str,
) -> None:
    anchor_targets = group.loc[
        (group["Annotation"] == anchor_annotation) & (group["Decoy"] == "T"),
        "Score",
    ].to_numpy()
    decoys = group.loc[group["Decoy"] == "D", "Score"].to_numpy()
    anchor_decoys = group.loc[
        (group["Annotation"] == anchor_annotation) & (group["Decoy"] == "D"),
        "Score",
    ].to_numpy()
    assessment = _assess_group(anchor_targets, decoys)
    result.loc[group.index, "calibration_reason"] = assessment.reason
    result.loc[group.index, "calibration_n_targets"] = assessment.n_targets
    result.loc[group.index, "calibration_n_decoys"] = assessment.n_decoys
    result.loc[group.index, "calibration_n_anchor_decoys"] = len(anchor_decoys)
    result.loc[group.index, "calibration_target_decoy_auc"] = assessment.target_decoy_auc
    result.loc[group.index, "calibration_target_decoy_pvalue"] = assessment.target_decoy_pvalue
    if not assessment.valid:
        return
    if len(anchor_decoys) == 0:
        result.loc[group.index, "calibration_reason"] = "no_anchor_decoys"
        return
    if len(anchor_targets) <= len(anchor_decoys):
        result.loc[group.index, "calibration_reason"] = "anchor_target_component_not_identifiable"
        return

    annotation_groups = list(group.groupby("Annotation", sort=False))
    dkw_alpha = CALIBRATION_ALPHA / (len(annotation_groups) + 3)
    score_min = float(group["Score"].min())
    score_max = float(group["Score"].max())
    score_grid = np.linspace(score_min, score_max, grid_size)
    diagnostic_grid = np.sort(group["Score"].unique())
    target_ecdf = _subtracted_target_ecdf(anchor_targets, anchor_decoys, score_grid)
    decoy_ecdf = _ecdf(decoys, score_grid)
    target_diagnostic_ecdf = _subtracted_target_ecdf(anchor_targets, anchor_decoys, diagnostic_grid)
    decoy_diagnostic_ecdf = _ecdf(decoys, diagnostic_grid)
    target_error = _subtracted_target_error(anchor_targets, anchor_decoys, dkw_alpha)
    decoy_error = _dkw_radius(len(decoys), dkw_alpha)
    component_separation = float(np.max(np.abs(target_diagnostic_ecdf - decoy_diagnostic_ecdf)))
    result.loc[group.index, "calibration_component_separation"] = component_separation
    if component_separation <= target_error + decoy_error:
        result.loc[group.index, "calibration_reason"] = "reference_components_not_separated"
        return
    reference = _ReferenceDistribution(
        decoys=decoys,
        score_grid=score_grid,
        target_ecdf=target_ecdf,
        decoy_ecdf=decoy_ecdf,
        diagnostic_grid=diagnostic_grid,
        target_diagnostic_ecdf=target_diagnostic_ecdf,
        decoy_diagnostic_ecdf=decoy_diagnostic_ecdf,
        target_error=target_error,
        decoy_error=decoy_error,
        component_separation=component_separation,
    )

    for _annotation, annotated in annotation_groups:
        fitted = _fit_annotation(annotated["Score"].to_numpy(), reference, eps, dkw_alpha)
        result.loc[annotated.index, "pi"] = fitted.pi
        result.loc[annotated.index, "pi_lower"] = fitted.pi_lower
        result.loc[annotated.index, "calibration_gof_distance"] = fitted.gof_distance
        result.loc[annotated.index, "calibration_gof_bound"] = fitted.gof_bound
        result.loc[annotated.index, "calibration_reason"] = fitted.reason
        if not fitted.valid:
            continue
        result.loc[annotated.index, "PEP"] = fitted.pep
        result.loc[annotated.index, out_col] = fitted.q_values
        result.loc[annotated.index, "calibration_valid"] = True


def ecdf_fdr(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    grid: int = 100,
    eps: float = 0.05,
    seq_col: str = "Sequence",
    out_col: str = "Q",
    anchor_annotation: str = "CDS",
) -> pd.DataFrame:
    """Compute uncertainty-gated, fail-closed ECDF mixture-model Q-values.

    Calibration is independent for every ``(UniqueGenome, peptide length)``
    group. A group needs at least 100 anchor targets, 100 pooled decoys, at
    least one anchor-annotation decoy, a positive target-minus-anchor-decoy
    count, significant target/decoy separation, and empirically distinguishable
    reference components. Each annotation mixture is checked on every observed
    score against family-wise Bonferroni-DKW uncertainty bands. Invalid groups
    or annotations retain ``NaN`` Q-values and carry a machine-readable
    ``calibration_reason``.

    One decoy count is added to the empirical decoy tail and local counts before
    projecting the decoy distribution to the annotation's estimated null scale.
    The false-component fraction uses a conservative lower confidence bound for
    the fitted target fraction, so finite samples cannot produce literal zero
    confidence estimates.

    Parameters
    ----------
    df : pandas.DataFrame
        Spectrum-level target/decoy competition rows with sequence, ``Score``,
        ``Annotation``, and ``Decoy`` columns.
    grid : int, optional
        Number of points used for the Peptide-PRISM least-squares mixture fit.
        Identifiability and goodness-of-fit checks use every observed score.
    eps : float, optional
        Half-width of the local PEP score window.
    seq_col : str, optional
        Sequence column used to define peptide length.
    out_col : str, optional
        Q-value output column.
    anchor_annotation : str, optional
        Biological annotation used as the target reference component.

    Returns
    -------
    pandas.DataFrame
        Input rows plus mixture, Q-value, and calibration diagnostics.
    """
    if grid < 2:
        raise ValueError("grid must be at least 2")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if not anchor_annotation:
        raise ValueError("anchor_annotation must not be empty")

    result = _prepare_result(df, seq_col, out_col)
    for _group, group in result.groupby("_group", sort=False):
        _calibrate_group(
            result,
            group,
            grid_size=grid,
            eps=eps,
            out_col=out_col,
            anchor_annotation=anchor_annotation,
        )
    return result.drop(columns=["_length", "_group"])
