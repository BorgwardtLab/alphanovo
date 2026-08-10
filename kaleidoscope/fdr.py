"""Empirical FDR estimators for spectrum-level competitions.

"Anchor" here means something different from the anchors in ``kaleidoscope.search``, which are
exactly-ordered residue runs. Nothing in this module's use of the word refers to sequence. Here the
**anchor annotation** is one genomic category -- ``CDS``, the peptides the reference genome already
predicts -- used as the reference class: its targets and decoys are the only rows assumed to stand in
1:1 correspondence, and subtracting its decoy ECDF out of its target ECDF is what yields an estimate
of the true-target score distribution. Every other annotation is then fitted as a mixture of that
estimate and the pooled decoy distribution.

Two decoy row sets therefore do two disjoint jobs, and the published columns count them
separately. The **anchor decoys** (``calibration_n_anchor_decoys``) are only subtracted out of the
anchor targets to estimate the shape of the true-target distribution; that subtraction is the one
place assuming a 1:1 target:decoy correspondence. The **pooled decoys** (``calibration_n_decoys``,
every decoy row in the stratum) are the null distribution the mixture is fitted against and the
denominator of the Clopper-Pearson tail bound, where the ratio to targets is explicitly not 1:1.

**FDR** is the expected fraction of false positives among the rows a threshold accepts. **``Q``** is
the smallest FDR at which a given row would still be accepted, computed as the running minimum of the
estimated FDR down the score ranking. **``PEP``** (posterior error probability) is the same quantity
for a single row rather than for a tail: the chance that *this one* row is false, estimated in a
narrow score window of half-width ``eps``. **``pi``** is the mixture weight fitted by the genomic
estimator: the fraction of an annotation's rows drawn from the true-target score distribution rather
than the decoy one. ``pi_lower`` is its lower confidence bound, and every FDR here uses ``pi_lower``
rather than ``pi`` so a finite sample can never report a false fraction of exactly zero.

Calibration is stratified: the rows are partitioned, and each part is fitted against its own null
reference. The partition starts at one part per peptide length and then merges adjacent lengths
whose decoy scores cannot be told apart, so the pipeline splits only where the decoy distribution
actually moves with length. ``_merge_length_strata`` states that rule. Every row publishes the
lengths in its own part as ``calibration_length_stratum``, a label such as ``"8-11"``.

The genomic estimator follows Peptide-PRISM: model each annotation's score ECDF as a two-component
mixture of a true-target component and a decoy component, where the true-target component is obtained
by subtracting the decoy ECDF out of the reference annotation's target ECDF.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaincinv
from scipy.stats import beta, mannwhitneyu

CALIBRATION_TARGETS_MIN = 100
CALIBRATION_DECOYS_MIN = 100
CALIBRATION_ALPHA = 0.01
# Confidence level for the Clopper-Pearson bound on the null score tail. Not Bonferroni-divided
# with CALIBRATION_ALPHA: the DKW bands must cover whole ECDFs at once, this bound is used at one
# point to form one q-value, and FDR control is about an average. Sharing that budget puts the
# zero-count bound at ln(1/0.00077) = 7.2 decoys instead of 3, which on MPNST pushed every genomic
# q-value past the 0.01 cutoff and accepted nothing. At 0.05 it is the rule of three and costs 12%
# of genomic acceptances on C7 (1,436 -> 1,265).
NULL_TAIL_ALPHA = 0.05
# A length that contributed no decoy row still has to be placed by the stratum sweep, so it needs
# a decoy sample of size zero rather than a missing entry.
_NO_DECOYS = np.empty(0, dtype=float)


def _ecdf(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Evaluate the empirical CDF of ``values`` on ``grid``."""
    sorted_values = np.sort(values)
    return np.searchsorted(sorted_values, grid, side="right") / len(sorted_values)


def _dkw_radius(sample_size: int, alpha: float = CALIBRATION_ALPHA / 4) -> float:
    """Return a two-sided Dvoretzky-Kiefer-Wolfowitz ECDF radius."""
    return float(np.sqrt(np.log(2.0 / alpha) / (2.0 * sample_size)))


def _binomial_upper_bound(successes: np.ndarray, trials: int, alpha: float) -> np.ndarray:
    """Return the exact one-sided Clopper-Pearson upper bound on a binomial rate.

    Bounds the chance a null score reaches a threshold from how many pooled decoys did. With no
    decoy above it in ``n`` draws the rule of three gives about ``ln(1/alpha) / n``: never zero,
    never tied to the size of the annotation being calibrated.

    Parameters
    ----------
    successes : numpy.ndarray
        Decoy count at or above each query score. Counts arrive as ``decoy_count * mass``, so
        they are rounded first.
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
    # Beta(k+1, n-k) is the Clopper-Pearson upper limit. At k == n the bound is exactly 1 and the
    # second Beta shape would be 0, so that case is filled in directly.
    saturated = counts >= trials
    bounded = beta.ppf(1.0 - alpha, counts + 1.0, np.maximum(trials - counts, 1.0))
    return np.where(saturated, 1.0, bounded)


def _poisson_upper_bound(counts: np.ndarray, searches: int, alpha: float) -> np.ndarray:
    """Return an upper bound on how many null matches one search can produce.

    No null match does not mean the rate is zero. With none in ``searches`` tries the bound is
    ``ln(1/alpha) / searches``, set by the evidence and not by the number of targets.

    Parameters
    ----------
    counts : numpy.ndarray
        Null matches at or above each score, pooled over every search.
    searches : int
        Number of complete null searches.
    alpha : float
        One-sided error rate.

    Returns
    -------
    numpy.ndarray
        Upper bound per search, elementwise and above zero.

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
    # Solves P(X <= k) = alpha for the rate. Same value as chi2.ppf(1 - alpha, 2 * (k + 1)) / 2.
    return gammaincinv(pooled + 1.0, 1.0 - alpha) / searches


def _tail_and_local_counts(values: np.ndarray, queries: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Return how many values sit at or above each query score, and within ``±eps`` of it.

    Division-free, so an empty ``values`` reports zero matches instead of dividing by zero. The
    replicate estimator needs that: a peptide length its null never matched still has to be
    placed by the stratum sweep.
    """
    sorted_values = np.sort(values)
    tail = len(sorted_values) - np.searchsorted(sorted_values, queries, side="left")
    lower = np.searchsorted(sorted_values, queries - eps, side="left")
    upper = np.searchsorted(sorted_values, queries + eps, side="right")
    return tail, upper - lower


def _tail_and_local_mass(values: np.ndarray, queries: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Return inclusive upper-tail and ``±eps`` masses at each query score."""
    tail, local = _tail_and_local_counts(values, queries, eps)
    return tail / len(values), local / len(values)


def _running_min_q(scores: np.ndarray, fdr: np.ndarray) -> np.ndarray:
    """Return each row's q-value: the smallest FDR of any threshold that would accept it.

    A threshold accepts every row at or above it, so a row's q-value is the running minimum of
    the FDR over ascending score. The sort is stable, so tied scores keep their input order.
    """
    order = np.argsort(scores, kind="stable")
    q_values = np.empty_like(fdr)
    q_values[order] = np.minimum.accumulate(fdr[order])
    return q_values


def _subtracted_target_ecdf(
    anchor_targets: np.ndarray,
    anchor_decoys: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """Build the anchor-decoy-subtracted target ECDF used by Peptide-PRISM.

    The only place the genomic estimator assumes a 1:1 target:decoy correspondence: the anchor
    targets are treated as holding exactly ``len(anchor_decoys)`` false members. Elsewhere the
    decoy pool is only a rate denominator, and the real ratio is nowhere near 1:1: 2.9:1 to 10.4:1
    on MPNST, 31:1 to 52:1 on plasma. Getting the subtracted count wrong by 2x moves MPNST
    acceptances by 2.1%.
    """
    # Zero anchor decoys is the clean limiting case, not a degenerate one: the formula below
    # reduces to the plain target ECDF, which is what "this anchor set holds no measured false
    # members" should mean. Only having at least as many decoys as targets leaves nothing to
    # estimate from.
    if len(anchor_decoys) and len(anchor_targets) <= len(anchor_decoys):
        raise ValueError("anchor target ECDF is not identifiable from the available anchor decoys")
    n_targets, n_decoys = len(anchor_targets), len(anchor_decoys)
    if n_decoys == 0:
        # Written out rather than left to the formula: `_ecdf` of an empty array is NaN, and
        # multiplying that by a zero count gives NaN rather than the nothing it represents.
        raw = _ecdf(anchor_targets, grid)
    else:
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
    numerator = len(anchor_targets) * target_error
    if len(anchor_decoys):
        # Guarded because `_dkw_radius(0)` divides by zero, and the term it would contribute is
        # zero anyway: no decoys, no decoy sampling error to propagate.
        numerator += len(anchor_decoys) * _dkw_radius(len(anchor_decoys), alpha)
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


def _assess_group(anchor_targets: np.ndarray, pooled_decoys: np.ndarray) -> _GroupCalibration:
    """Run the four group-level gates that decide whether a stratum may be calibrated at all.

    The gates are sequential and fail closed, and each is named by the ``calibration_reason`` it
    publishes: enough anchor targets, enough pooled decoys, anchor targets scoring above the pooled
    decoys, and that ordering being significant. Failing any one leaves the whole stratum, decoy
    rows included, uncalibrated.
    """

    def reject(reason: str, *, auc: float = np.nan, pvalue: float = np.nan) -> _GroupCalibration:
        return _GroupCalibration(len(anchor_targets), len(pooled_decoys), auc, pvalue, reason)

    if len(anchor_targets) < CALIBRATION_TARGETS_MIN:
        return reject("fewer_than_100_anchor_targets")
    if len(pooled_decoys) < CALIBRATION_DECOYS_MIN:
        return reject("fewer_than_100_decoys")
    auc = _probability_target_exceeds_decoy(anchor_targets, pooled_decoys)
    if auc <= 0.5:
        return reject("anchor_targets_not_better_than_decoys", auc=auc)
    pvalue = float(mannwhitneyu(anchor_targets, pooled_decoys, alternative="greater", method="asymptotic").pvalue)
    if pvalue > CALIBRATION_ALPHA:
        return reject("anchor_target_decoy_separation_not_significant", auc=auc, pvalue=pvalue)
    return _GroupCalibration(len(anchor_targets), len(pooled_decoys), auc, pvalue, "ok")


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
    # Nothing in the repository writes a `UniqueGenome` column, so this fallback always fires and
    # the genome dimension of the key is constant: today the stratum is peptide length alone. The
    # published contract already says so -- `statistical_control_contract` in
    # `kaleidoscope.competition` reports `"calibration_grouping": "pool and peptide length"`.
    if "UniqueGenome" not in result.columns:
        result["UniqueGenome"] = "All"
    result["_length"] = result[seq_col].str.len()
    # The starting partition: one stratum per peptide length, each row labelled with its own
    # length. `ecdf_fdr` merges the lengths it cannot tell apart and rewrites both columns;
    # `empirical_replicate_fdr` calibrates every length on its own and leaves them as written.
    result["calibration_length_stratum"] = result["_length"].astype(str)
    result["_group"] = result["UniqueGenome"].astype(str) + "_" + result["calibration_length_stratum"]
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


def _merge_length_strata(result: pd.DataFrame) -> None:
    """Merge adjacent peptide lengths whose decoy scores are indistinguishable, in place.

    One stratum per peptide length is only worth paying for where the decoy score distribution
    really does move with length, and across this project's 25 completed runs it does so in one
    cohort and not the other: MPNST decoy scores differ across lengths (Kruskal-Wallis
    p = 6e-135), plasma decoy scores do not (p = 0.14). Splitting where there is nothing to split
    costs calibration outright, because every gate downstream needs 100 decoys in the stratum it
    is handed: plasma shreds 3,210 decoys over 33 length strata, only 2 of which clear that floor,
    and calibrates 0% of its rows. Pooling those lengths instead calibrates 57.7%. One rule has to
    produce both answers from the decoys alone -- nothing here may read which cohort it is looking
    at.

    Lengths are merged within each ``UniqueGenome`` value, since that is the other dimension of
    the calibration key. Both the key and the published ``calibration_length_stratum`` label are
    rewritten.
    """
    for _genome, rows in result.groupby("UniqueGenome", sort=False):
        decoy_rows = rows.loc[rows["Decoy"] == "D"]
        # Every length in the frame needs an entry, including the lengths that contributed no
        # decoy row at all: those are strata the sweep must still place somewhere.
        decoys_by_length = {int(length): _NO_DECOYS for length in rows["_length"].unique()}
        for length, decoy_group in decoy_rows.groupby("_length", sort=False):
            decoys_by_length[int(length)] = decoy_group["Score"].to_numpy()
        for merged in _merged_length_runs(decoys_by_length):
            label = str(merged[0]) if len(merged) == 1 else f"{merged[0]}-{merged[-1]}"
            result.loc[rows.index[rows["_length"].isin(merged)], "calibration_length_stratum"] = label
    result["_group"] = result["UniqueGenome"].astype(str) + "_" + result["calibration_length_stratum"]


def _merged_length_runs(decoys_by_length: dict[int, np.ndarray]) -> list[list[int]]:
    """Group peptide lengths into runs of adjacent lengths that share one decoy distribution.

    ``decoys_by_length`` maps every length in the frame to its decoy scores, empty where a length
    contributed none. The returned runs are ascending, disjoint, and cover every key. "Adjacent"
    means neighbouring in the sorted lengths present, so a length no peptide happens to have does
    not break a run.

    Two samples are merged when the two-sample Kolmogorov-Smirnov distance between them is no
    larger than the sum of their two DKW radii. The KS distance is the largest gap between the two
    empirical CDFs and each DKW radius is how far one such curve can sit from the truth, so a gap
    inside that sum is smaller than the error in drawing either curve and splitting on it would be
    modelling noise. This is the yardstick the ``reference_components_not_separated`` gate already
    applies to the two reference components in ``_calibrate_group``, reused here on two decoy
    samples at ``_dkw_radius``'s own CALIBRATION_ALPHA / 4. That alpha is deliberately not divided
    again across the sweep's comparisons: dividing widens every band, a wider band merges more
    strata, and over-merging is the direction with measured harm. Pooling all MPNST lengths into
    one stratum gives non-coding peptides the same median q of 0.957 at every length, hiding that
    12-mers and longer sit at 0.219 while 8- and 9-mers are chance matches at 0.998.

    The sweep runs from the shortest length upward and tests the pool of everything merged so far
    against the next length, so a run of indistinguishable lengths transitively becomes one
    stratum. Only adjacent lengths are ever compared: 8- and 9-mers are comparable populations in
    a way that 8- and 30-mers are not, and a non-adjacent merge would let two unlike ends be
    joined through an unrelated middle group. Testing the accumulated pool rather than the
    previous length alone keeps such a chain from drifting, because what has to be
    indistinguishable is the stratum that will actually be calibrated.

    Below CALIBRATION_DECOYS_MIN decoys on either side the test is skipped and the lengths are
    merged. That is the safe fallback: merging only adds decoys, and it is the same 100 decoys
    ``_assess_group`` demands before it will calibrate anything, so a stratum under the floor has
    no future standing alone. The test would have little to say there in any case -- the DKW
    radius at 99 decoys is 0.184, over half the largest length effect in the corpus (KS 0.343
    between MPNST's shortest and longest strata).
    """
    runs: list[list[int]] = []
    pooled = _NO_DECOYS
    for length in sorted(decoys_by_length):
        decoys = decoys_by_length[length]
        if not runs:
            runs.append([length])
            pooled = decoys
            continue
        too_sparse_to_test = len(pooled) < CALIBRATION_DECOYS_MIN or len(decoys) < CALIBRATION_DECOYS_MIN
        if too_sparse_to_test or _ks_distance(pooled, decoys) <= _dkw_radius(len(pooled)) + _dkw_radius(len(decoys)):
            runs[-1].append(length)
            pooled = np.concatenate((pooled, decoys))
        else:
            runs.append([length])
            pooled = decoys
    return runs


def _ks_distance(left: np.ndarray, right: np.ndarray) -> float:
    """Return the two-sample Kolmogorov-Smirnov distance: the largest gap between two ECDFs.

    Evaluated on the union of the observed values, which is the only place an ECDF steps, so the
    maximum is exact rather than sampled. ``_calibrate_group`` measures its ``component_separation``
    the same way, on its own grid of observed scores. Both samples must be non-empty.
    """
    grid = np.union1d(left, right)
    return float(np.max(np.abs(_ecdf(left, grid) - _ecdf(right, grid))))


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
    # Masses, then multiplied back by the count they were divided by. Not a round trip that
    # `_tail_and_local_counts` could shorten: `n * ((n - k) / n)` is not bit-identical to
    # `n - k` in IEEE-754, and these divisors feed published Q and PEP values.
    tail_observed, mass_observed = _tail_and_local_mass(observed_scores, observed_scores, eps)
    tail_decoy, mass_decoy = _tail_and_local_mass(reference.decoys, observed_scores, eps)
    observed_count = len(observed_scores)
    tail_counts = observed_count * tail_observed
    local_counts = observed_count * mass_observed
    decoy_count = len(reference.decoys)
    # Bound the null tail, do not estimate it. Adding one decoy to the count is an average, not a
    # bound: with no decoy above a threshold it claimed 1/decoy_count, so the expected-false count
    # shrank with the annotation's size. A 30-row annotation against 2,000 decoys reported
    # Q = 0.00375 for its top four rows when all thirty came from the decoy distribution.
    # Clopper-Pearson bounds "decoys_above out of decoy_count" exactly and its zero-count case is
    # the rule of three, answering to the evidence rather than the annotation's size.
    decoys_above = decoy_count * tail_decoy
    decoys_local = decoy_count * mass_decoy
    tail_upper = _binomial_upper_bound(decoys_above, decoy_count, NULL_TAIL_ALPHA)
    local_upper = _binomial_upper_bound(decoys_local, decoy_count, NULL_TAIL_ALPHA)
    fdr = np.minimum(1.0, (1 - pi_lower) * observed_count * tail_upper / tail_counts)
    pep = np.minimum(1.0, (1 - pi_lower) * observed_count * local_upper / local_counts)
    q_values = _running_min_q(observed_scores, fdr)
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
    """Calibrate one stratum in place, or record which gate refused it.

    Six gates run in order and every one of them fails the whole stratum closed. The first four
    are the group-level gates of ``_assess_group``. Then: the anchor annotation must contribute
    strictly fewer decoys than targets, because the subtracted target component holds
    ``len(anchor_targets) - len(anchor_decoys)`` members and there is nothing to estimate from at
    zero or below (``anchor_target_component_not_identifiable``); and the two reference components
    must be further apart than the sum of their own DKW band widths, so that the mixture weight is
    telling them apart rather than reading sampling error (``reference_components_not_separated``).
    A stratum that clears all six still faces one goodness-of-fit gate per annotation inside
    ``_fit_annotation``.

    Group diagnostics are written for every row of the stratum whatever the verdict, so a refused
    row carries the reason its Q is missing.
    """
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
    if len(anchor_targets) <= len(anchor_decoys):
        result.loc[group.index, "calibration_reason"] = "anchor_target_component_not_identifiable"
        return

    # Q is the FDR among reportable rows and `calibrate_competition_table` accepts only
    # `competition_state == "target"`, so each annotation is fit on its target rows alone. Decoys
    # stay in `decoys` as the pooled null reference; feeding them to the observed mixture too used
    # the same rows as both the null and the data, making `pi` the target fraction of targets plus
    # decoys. On the eight published MPNST samples at q <= 0.01, against the same code with decoys
    # left in: 9,336 -> 9,535 accepted genomic targets (+2.1%), single Q-values down up to 2.3x.
    # Acceptances move less than the Q-values because the Clopper-Pearson tail bound steps with the
    # pooled decoy count, so Q takes only 5-23 distinct values below 0.02 per sample. Rejected:
    # leave the decoys in as a safety margin. The margins here are already visible and auditable
    # (`pi_lower`, the tail bound, the DKW bands); a hidden one that grows with the stratum's
    # decoy-to-target ratio is not, and it counts evidence no reported row can have.
    annotation_groups = list(group.loc[group["Decoy"] == "T"].groupby("Annotation", sort=False))
    # Three group-wide ECDF bands plus one per annotation share this budget: two DKW bands in
    # `_subtracted_target_error`, one for the pooled decoy ECDF, one goodness-of-fit band per
    # annotation. The Clopper-Pearson tail bound is deliberately NOT in this family, see
    # NULL_TAIL_ALPHA.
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

    # The group-level verdicts above cover every row in the stratum, decoys included, and stay as
    # written. Only the per-annotation verdict is target-only, so decoy rows reaching here say why
    # their Q is missing instead of claiming an "ok" they had no part in. `calibration_valid`
    # implies a finite Q everywhere in the pipeline (`cohort_validation.validate_psm_table`), so
    # it stays False for them.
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

    Each stratum is calibrated on its own. Strata are ``UniqueGenome`` crossed
    with peptide length, except that adjacent lengths whose decoy scores cannot
    be told apart are merged first, so the pipeline splits only where the decoy
    distribution moves with length (``_merge_length_strata``). The lengths a row
    was calibrated with are published as ``calibration_length_stratum``. A
    stratum needs at least 100 anchor targets, 100 pooled decoys, more anchor targets
    than anchor decoys, significant target/decoy separation, and reference components
    that can be told apart. Zero anchor decoys is the clean limiting case: there is no
    measured anchor contamination to subtract, but the pooled decoy gates still apply.
    Each annotation mixture is checked at every observed score against
    family-wise Bonferroni-DKW bands. Strata or annotations that fail keep
    ``NaN`` Q-values and a machine-readable ``calibration_reason``.

    ``Q`` is the false discovery rate among target rows. Each annotation's mixture is fit on its
    target rows only and the stratum's decoy rows are just the null reference, so a decoy row gets
    the group diagnostics, ``NaN`` Q, and ``calibration_reason="q_defined_over_targets_only"``.
    Adding or removing decoy rows moves the null reference and the group gates, never a target's Q.

    The decoy tail and local masses are bounded, not estimated, by the exact one-sided
    Clopper-Pearson limit on how many pooled decoys reached that score, so an annotation with no
    decoy above its top score is bounded by the evidence and not by its own row count. ``pi_lower``
    is a lower confidence bound, so a finite sample never reports a false fraction of exactly
    zero.

    Parameters
    ----------
    df : pandas.DataFrame
        Spectrum-level target/decoy competition rows with sequence, ``Score``,
        ``Annotation``, and ``Decoy`` columns.
    grid : int, optional
        Points used for the Peptide-PRISM least-squares mixture fit.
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
    _merge_length_strata(result)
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

    Each replicate is one independent search of the same spectra against a null
    repertoire matching the target one in size and composition. At every target
    score the false discoveries one search can produce are bounded, not
    estimated, so a q-value never rests on a rate the replicates did not see.

    A length group whose null never matched is bounded at
    ``ln(1 / NULL_TAIL_ALPHA) / replicate_count`` and marked
    ``calibration_reason="ok_null_unobserved"``. One bound covers every
    threshold there, so its q-value describes the accepted set as a whole and
    does not rank the rows in it.

    Parameters
    ----------
    df : pandas.DataFrame
        Target rows to calibrate.
    null_scores : pandas.DataFrame
        Pooled spectrum matches from repeated null searches. Must contain
        ``null_replicate``, ``spec_idx``, ``Score``, and the sequence column. An
        empty table is valid evidence of zero matches when ``replicate_count``
        is positive.
    replicate_count : int
        Complete independent null searches behind ``null_scores``.
    seq_col : str, default="Sequence"
        Sequence column used for length grouping.
    out_col : str, default="Q"
        Output Q-value column.
    eps : float, default=0.05
        Score half-width for the local PEP estimate.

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

        null_tail_counts, null_local_counts = _tail_and_local_counts(group_null, target_scores, eps)
        target_tail_counts, target_local_counts = _tail_and_local_counts(target_scores, target_scores, eps)

        # Bound the rate, do not estimate it. Adding one to the count is an average, not a bound:
        # with no null match above a threshold it claimed 1/replicate_count where the evidence
        # supports three times that. Free on the plasma cohort, where 20,670 of 20,670 targets are
        # accepted either way, but it matters when the target set is small.
        expected_false_tail = _poisson_upper_bound(null_tail_counts, replicate_count, NULL_TAIL_ALPHA)
        expected_false_local = _poisson_upper_bound(null_local_counts, replicate_count, NULL_TAIL_ALPHA)
        fdr = np.minimum(1.0, expected_false_tail / target_tail_counts)
        pep = np.minimum(1.0, expected_false_local / target_local_counts)
        q_values = _running_min_q(target_scores, fdr)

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
        # With no null match one bound covers every threshold, so the FDR rises with the score and
        # the running minimum gives the whole group its loosest value. That describes the accepted
        # set rather than ranking it, so the published reason says which case it is.
        result.loc[target_group.index, "calibration_reason"] = "ok" if len(group_null) else "ok_null_unobserved"

    return result.drop(columns=["_length", "_group"])
