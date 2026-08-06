"""Empirical FDR estimators for spectrum-level competitions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaincinv
from scipy.stats import beta, mannwhitneyu

CALIBRATION_TARGETS_MIN = 100
CALIBRATION_DECOYS_MIN = 100
CALIBRATION_ALPHA = 0.01
# Confidence level for the Clopper-Pearson bound on the null score tail. Deliberately NOT
# Bonferroni-divided with CALIBRATION_ALPHA: the DKW bands are simultaneous coverage statements
# about whole ECDFs, whereas this bound is used pointwise to form one q-value, and FDR control is
# an expectation statement rather than a simultaneous-coverage one. Sharing the family-wise budget
# would set the zero-count bound at ln(1/0.00077) = 7.2 decoys instead of 3, which on the MPNST
# cohort pushed every genomic q-value above the 0.01 cutoff and accepted nothing at all. At 0.05
# this is the textbook rule of three and costs 12% of genomic acceptances on C7 (1,436 -> 1,265).
NULL_TAIL_ALPHA = 0.05


def _ecdf(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Evaluate the empirical CDF of ``values`` on ``grid``."""
    sorted_values = np.sort(values)
    return np.searchsorted(sorted_values, grid, side="right") / len(sorted_values)


def _dkw_radius(sample_size: int, alpha: float = CALIBRATION_ALPHA / 4) -> float:
    """Return a two-sided Dvoretzky-Kiefer-Wolfowitz ECDF radius."""
    return float(np.sqrt(np.log(2.0 / alpha) / (2.0 * sample_size)))


def _binomial_upper_bound(successes: np.ndarray, trials: int, alpha: float) -> np.ndarray:
    """Return the exact one-sided Clopper-Pearson upper bound on a binomial rate.

    Used to bound the probability that a null score reaches a threshold, given how many pooled
    decoys did. The zero-count case is the rule of three: observing no decoy above a threshold in
    ``n`` draws bounds the rate at about ``ln(1/alpha) / n``, never at zero, and never at a value
    that depends on the size of the annotation being calibrated.

    Parameters
    ----------
    successes : numpy.ndarray
        Decoy count at or above each query score. Fractional inputs are not expected; the counts
        arrive as ``decoy_count * mass``, so they are rounded before the bound is taken.
    trials : int
        Pooled decoy count.
    alpha : float
        One-sided error rate, already Bonferroni-divided across the group's uncertainty budget.

    Returns
    -------
    numpy.ndarray
        Upper bound in ``(0, 1]``, elementwise.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.fdr import _binomial_upper_bound
    >>> float(np.round(_binomial_upper_bound(np.array([0.0]), 1000, 0.05)[0], 5))
    0.00299
    """
    assert trials > 0, "a binomial bound needs at least one trial"
    assert 0.0 < alpha < 1.0, "an error rate is a probability"
    counts = np.rint(np.asarray(successes, dtype=float))
    assert np.all(counts >= 0), "a decoy count is non-negative"
    assert np.all(counts <= trials), "no more decoys can exceed a threshold than exist"
    # Beta(k+1, n-k) is the Clopper-Pearson upper limit; at k == n the bound is exactly 1 and the
    # Beta second shape parameter would be 0, so that case is filled in directly.
    saturated = counts >= trials
    bounded = beta.ppf(1.0 - alpha, counts + 1.0, np.maximum(trials - counts, 1.0))
    return np.where(saturated, 1.0, bounded)


def _poisson_upper_bound(counts: np.ndarray, searches: int, alpha: float) -> np.ndarray:
    """Return the exact one-sided upper confidence limit on a Poisson rate.

    Used to bound the expected number of null matches produced by one search, given how many
    were pooled across ``searches`` independent null searches. This is the count-domain sibling
    of :func:`_binomial_upper_bound`: the genomic pool draws from a fixed pool of decoys and
    bounds a probability, the AIRR pool repeats a whole search and bounds a rate. Both agree on
    the zero case, which is the rule of three, so a pool that never saw its null match is bounded
    at ``ln(1/alpha) / searches`` rather than at a value that depends on how many targets happen
    to be under calibration.

    Parameters
    ----------
    counts : numpy.ndarray
        Pooled null match count at or above each query score, across every replicate search.
    searches : int
        Number of complete, independent null searches the counts were pooled over.
    alpha : float
        One-sided error rate.

    Returns
    -------
    numpy.ndarray
        Upper bound on the expected null matches per search, elementwise and strictly positive.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.fdr import _poisson_upper_bound
    >>> bound = _poisson_upper_bound(np.array([0.0]), 1000, 0.05)
    >>> float(np.round(bound[0] * 1000, 4))
    2.9957
    """
    assert searches > 0, "a rate bound needs at least one search"
    assert 0.0 < alpha < 1.0, "an error rate is a probability"
    pooled = np.rint(np.asarray(counts, dtype=float))
    assert np.all(pooled >= 0), "a null match count is non-negative"
    # The exact limit solves P(X <= k | mu) = alpha for mu, which is the inverse regularized
    # lower incomplete gamma at k + 1. Equivalent to chi2.ppf(1 - alpha, 2 * (k + 1)) / 2.
    return gammaincinv(pooled + 1.0, 1.0 - alpha) / searches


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
    if len(targets) < CALIBRATION_TARGETS_MIN:
        return _GroupCalibration(
            len(targets),
            len(decoys),
            np.nan,
            np.nan,
            "fewer_than_100_anchor_targets",
        )
    if len(decoys) < CALIBRATION_DECOYS_MIN:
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
    # Bound the null tail rather than estimating it. The previous form added one pooled decoy to
    # the count, which is a Laplace point estimate of the tail probability, not a bound: with zero
    # decoys above a threshold it claimed 1/decoy_count, so the reported expected-false count fell
    # to (1 - pi_lower) * observed_count / decoy_count and shrank linearly with annotation size.
    # A 30-row annotation against 2,000 decoys reported Q = 0.00375 for its four top rows when all
    # thirty were drawn from the decoy distribution. Clopper-Pearson is the exact one-sided
    # binomial bound on "decoys_above out of decoy_count"; its zero-count case is the rule of
    # three, and it is a statement about the evidence rather than about the annotation's size.
    decoys_above = decoy_count * tail_decoy
    decoys_local = decoy_count * mass_decoy
    tail_upper = _binomial_upper_bound(decoys_above, decoy_count, NULL_TAIL_ALPHA)
    local_upper = _binomial_upper_bound(decoys_local, decoy_count, NULL_TAIL_ALPHA)
    fdr = np.minimum(1.0, (1 - pi_lower) * observed_count * tail_upper / tail_counts)
    pep = np.minimum(1.0, (1 - pi_lower) * observed_count * local_upper / local_counts)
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

    # Q is the FDR among the rows that can be reported, and `calibrate_competition_table` accepts
    # only `competition_state == "target"`, so each annotation is fit and evaluated on its target
    # rows alone. Decoy rows stay in `decoys` as the pooled null reference; putting them into the
    # observed mixture as well used the same rows twice: once as the null component being fit
    # against, once as data being fit. That made `pi` the target fraction of target-union-decoy.
    # Measured on the eight published MPNST samples at q <= 0.01, against the same code with the
    # decoys left in the mixture: 9,336 -> 9,535 accepted genomic targets (+2.1%), with individual
    # Q-values falling by up to 2.3x. The accepted count moves far less than the Q-values because
    # the Clopper-Pearson tail bound steps with the pooled decoy count, so Q takes only 5-23
    # distinct values below 0.02 per sample. Rejected alternative: keeping decoys in the mixture
    # as a conservatism margin. Conservatism here is already explicit and auditable (`pi_lower`,
    # the tail bound, the DKW bands); a silent one that scales with the stratum's decoy-to-target
    # ratio is not, and it prices in evidence that no reported row can ever be.
    annotation_groups = list(group.loc[group["Decoy"] == "T"].groupby("Annotation", sort=False))
    # Three simultaneous ECDF statements per annotation share this budget: two DKW bands inside
    # `_subtracted_target_error`, one for the pooled decoy ECDF, and one per-annotation
    # goodness-of-fit band. The Clopper-Pearson tail bound is deliberately NOT in this family --
    # see NULL_TAIL_ALPHA.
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

    # The group-level verdicts above apply to every row in the stratum, decoys included, and they
    # stay where they were written. Only the per-annotation verdict is target-only, so decoy rows
    # that reached this point carry the reason their Q is absent rather than the "ok" of a
    # calibration they were never part of. `calibration_valid` implies a finite Q everywhere in
    # the pipeline (`cohort_attribution._validate_psm_table`), so it stays False for them.
    result.loc[group.index[group["Decoy"] == "D"], "calibration_reason"] = "q_defined_over_targets_only"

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

    ``Q`` is the false discovery rate among target rows. Each annotation's observed mixture is its
    target rows only; the stratum's decoy rows are the null reference component and nothing else,
    so a decoy row receives the group diagnostics, ``NaN`` Q, and
    ``calibration_reason="q_defined_over_targets_only"``. Adding or removing decoy rows moves the
    null reference and the group gates, never a target's Q through the observed denominator.

    The decoy tail and local masses are bounded, not estimated: each is the exact one-sided
    Clopper-Pearson upper limit on "how many pooled decoys reached this score", so an annotation
    with no decoy above its top score is bounded by the evidence available rather than by its own
    row count. The false-component fraction uses a conservative lower confidence bound for the
    fitted target fraction, so finite samples cannot produce literal zero confidence estimates.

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


def empirical_replicate_fdr(  # noqa: C901, PLR0913, PLR0915
    df: pd.DataFrame,
    null_scores: pd.DataFrame,
    replicate_count: int,
    *,
    seq_col: str = "Sequence",
    out_col: str = "Q",
    eps: float = 0.05,
) -> pd.DataFrame:
    """Compute length-stratified expected FDR from repeated null searches.

    Each null replicate represents one independent search of the same spectra
    against a target-disjoint null repertoire with the same cardinality and
    composition constraints as the target search space. At every observed
    target-score threshold, the expected number of false discoveries per search
    is bounded above by the exact one-sided Poisson upper confidence limit on
    the pooled null count, at ``NULL_TAIL_ALPHA``. A length group whose null
    never matched is therefore bounded at ``ln(1 / NULL_TAIL_ALPHA) /
    replicate_count``, the same rule of three the genomic decoy tail uses,
    rather than estimated at ``1 / replicate_count``: a q-value never rests on
    a rate the replicates did not observe. Such a group carries
    ``calibration_reason="ok_null_unobserved"``, because with one bound shared
    across every threshold its q-value describes the accepted set and does not
    rank the rows within it.

    Parameters
    ----------
    df : pandas.DataFrame
        Target rows to calibrate.
    null_scores : pandas.DataFrame
        Pooled spectrum matches from repeated null searches. It must contain
        ``null_replicate``, ``spec_idx``, ``Score``, and the sequence column.
        An empty table is valid evidence of zero matches when
        ``replicate_count`` is positive.
    replicate_count : int
        Number of complete, independent null searches represented by
        ``null_scores``.
    seq_col : str, default="Sequence"
        Peptide sequence column used for length grouping.
    out_col : str, default="Q"
        Output Q-value column.
    eps : float, default=0.05
        Score half-width used for the local empirical PEP estimate.

    Returns
    -------
    pandas.DataFrame
        Input rows with empirical calibration diagnostics, PEP, and Q-values.

    Raises
    ------
    ValueError
        If the null table is malformed or does not represent the declared
        replicate count.
    """
    if isinstance(replicate_count, bool) or not isinstance(replicate_count, int) or replicate_count < 1:
        raise ValueError("replicate_count must be a positive integer")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    required_null = {seq_col, "Score", "null_replicate", "spec_idx"}
    missing_null = required_null - set(null_scores.columns)
    if missing_null:
        raise ValueError(f"empirical null scores are missing columns: {sorted(missing_null)}")

    null = null_scores.copy().reset_index(drop=True)
    null["Score"] = pd.to_numeric(null["Score"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(null["Score"].to_numpy(dtype=float)).all():
        raise ValueError("empirical null scores must all be finite")
    if null[seq_col].isna().any() or not all(isinstance(value, str) for value in null[seq_col]):
        raise ValueError("empirical null sequences must be non-null strings")
    int64_max = np.iinfo(np.int64).max
    for column in ("null_replicate", "spec_idx"):
        valid_identifiers = null[column].map(
            lambda value: (
                isinstance(value, (int, np.integer))
                and not isinstance(value, (bool, np.bool_))
                and 0 <= value <= int64_max
            )
        )
        if not valid_identifiers.all():
            raise ValueError(f"empirical null {column} values must be non-negative integers")
        null[column] = null[column].astype("int64")
        if null[column].lt(0).any():
            raise ValueError(f"empirical null {column} values must be non-negative integers")
    if null["null_replicate"].ge(replicate_count).any():
        raise ValueError("empirical null replicate identifiers fall outside replicate_count")
    if null.duplicated(["null_replicate", "spec_idx"]).any():
        raise ValueError("empirical null contains a duplicate spectrum within a replicate")

    result = _prepare_result(df, seq_col, out_col)
    target_mask = result["Decoy"].eq("T")
    result.loc[~target_mask, "calibration_reason"] = "empirical_null_requires_targets"
    null["_length"] = null[seq_col].str.len()
    null_by_length = {int(length): group["Score"].to_numpy() for length, group in null.groupby("_length")}

    for length, target_group in result.loc[target_mask].groupby("_length", sort=False):
        target_scores = target_group["Score"].to_numpy()
        group_null = null_by_length.get(int(length), np.empty(0, dtype=float))
        result.loc[target_group.index, "calibration_n_targets"] = len(target_scores)
        result.loc[target_group.index, "calibration_n_decoys"] = len(group_null)

        if len(group_null):
            auc = _probability_target_exceeds_decoy(target_scores, group_null)
            pvalue = float(
                mannwhitneyu(
                    target_scores,
                    group_null,
                    alternative="greater",
                    method="asymptotic",
                ).pvalue
            )
            diagnostic_grid = np.unique(np.concatenate((target_scores, group_null)))
            component_separation = float(
                np.max(np.abs(_ecdf(target_scores, diagnostic_grid) - _ecdf(group_null, diagnostic_grid)))
            )
            result.loc[target_group.index, "calibration_target_decoy_auc"] = auc
            result.loc[target_group.index, "calibration_target_decoy_pvalue"] = pvalue
            result.loc[target_group.index, "calibration_component_separation"] = component_separation

        sorted_null = np.sort(group_null)
        sorted_targets = np.sort(target_scores)
        null_tail_counts = len(sorted_null) - np.searchsorted(sorted_null, target_scores, side="left")
        target_tail_counts = len(sorted_targets) - np.searchsorted(sorted_targets, target_scores, side="left")
        null_local_counts = np.searchsorted(sorted_null, target_scores + eps, side="right") - np.searchsorted(
            sorted_null,
            target_scores - eps,
            side="left",
        )
        target_local_counts = np.searchsorted(
            sorted_targets,
            target_scores + eps,
            side="right",
        ) - np.searchsorted(sorted_targets, target_scores - eps, side="left")

        # Bound the null rate rather than estimating it, as the genomic tail does. The previous
        # form added one pooled null match to the count, which is the posterior mean of a Poisson
        # rate under a flat prior, not a bound: with no null match above a threshold it claimed
        # 1/replicate_count on evidence that supports ln(1/alpha)/replicate_count, three times
        # larger. On the 18-sample plasma cohort the two agree on every acceptance (20,670 of
        # 20,670 either way), because that pool sits orders of magnitude below the cutoff; the
        # difference is load-bearing for a small target set, which is exactly where a point
        # estimate dressed as a floor does its damage.
        expected_false_tail = _poisson_upper_bound(null_tail_counts, replicate_count, NULL_TAIL_ALPHA)
        expected_false_local = _poisson_upper_bound(null_local_counts, replicate_count, NULL_TAIL_ALPHA)
        fdr = np.minimum(1.0, expected_false_tail / target_tail_counts)
        pep = np.minimum(1.0, expected_false_local / target_local_counts)
        order = np.argsort(target_scores, kind="stable")
        q_values = np.empty_like(fdr)
        q_values[order] = np.minimum.accumulate(fdr[order])

        pooled_matches = np.array([float(len(group_null))])
        observed_false_fraction = len(group_null) / (replicate_count * len(target_scores))
        bounded_false_fraction = float(_poisson_upper_bound(pooled_matches, replicate_count, NULL_TAIL_ALPHA)[0]) / len(
            target_scores
        )
        result.loc[target_group.index, "pi"] = max(0.0, 1.0 - observed_false_fraction)
        result.loc[target_group.index, "pi_lower"] = max(0.0, 1.0 - bounded_false_fraction)
        result.loc[target_group.index, "PEP"] = pep
        result.loc[target_group.index, out_col] = q_values
        result.loc[target_group.index, "calibration_valid"] = True
        # A stratum whose null never matched is calibrated against the absence of evidence: every
        # threshold then shares one bound, the FDR rises with the score because only the target
        # denominator shrinks, and the standard `min over thresholds at or below` hands the whole
        # stratum the value computed at its loosest threshold. That is a property of the accepted
        # set rather than a ranking of its rows, so the published reason says which one it is.
        result.loc[target_group.index, "calibration_reason"] = "ok" if len(group_null) else "ok_null_unobserved"

    return result.drop(columns=["_length", "_group"])
