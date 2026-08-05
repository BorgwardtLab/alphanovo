"""Target/decoy separation diagnostics for candidate PSM features.

Calibration consumes one score. Before another feature is allowed near it, this module
measures how well that feature separates competed targets from competed decoys, using the
same statistics the calibration itself trusts: the tie-aware AUC from
``probability_target_exceeds_decoy`` and a Mann-Whitney test.

Two deliberate differences from ``fdr._assess_group``, which measures the calibration score:

1. Direction is not assumed. ``_assess_group`` rejects an AUC at or below one half because a
   calibration score is known to run high for targets. A candidate feature has no such prior:
   absolute precursor mass error runs *low* for targets, so an AUC of 0.2 is as strong a signal
   as 0.8. This module reports the raw AUC, the direction, and the direction-free strength.
2. The Mann-Whitney test is two-sided, for the same reason.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from kaleidoscope.fdr import probability_target_exceeds_decoy

MIN_SEPARATION_TARGETS = 100
MIN_SEPARATION_DECOYS = 100
SEPARATION_ALPHA = 0.01

# Only these two competition states carry an unambiguous label. `target_decoy_collision` and
# `cross_pool_decoy` are deliberate no-calls (`competition._competition_state`); counting them
# would measure how well a feature scores ambiguity, which is not the question.
LABELLED_STATES = ("target", "decoy")

SEPARATION_COLUMNS = (
    "feature",
    "calibration_pool",
    "length",
    "n_targets",
    "n_decoys",
    "auc",
    "auc_strength",
    "direction",
    "pvalue",
    "reason",
)


@dataclass(frozen=True)
class FeatureSeparation:
    """One feature's target/decoy separation within one calibration group."""

    feature: str
    calibration_pool: str
    length: int
    n_targets: int
    n_decoys: int
    auc: float
    auc_strength: float
    direction: str
    pvalue: float
    reason: str

    @property
    def valid(self) -> bool:
        """Whether the group was populous enough and separated significantly."""
        return self.reason == "ok"


def assess_separation(targets: np.ndarray, decoys: np.ndarray) -> tuple[float, float, str, float, str]:
    """Score one target/decoy pair without assuming which side runs high.

    Parameters
    ----------
    targets, decoys : numpy.ndarray
        Finite feature values for competed targets and competed decoys.

    Returns
    -------
    tuple[float, float, str, float, str]
        AUC, direction-free strength, direction, two-sided p-value, and reason.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.separation import assess_separation
    >>> auc, strength, direction, _, reason = assess_separation(np.arange(200.0), np.arange(200.0))
    >>> round(auc, 3), round(strength, 3), direction, reason
    (0.5, 0.5, 'none', 'targets_not_separated_from_decoys')
    """
    assert targets.ndim == 1, "targets must be a one-dimensional feature vector"
    assert decoys.ndim == 1, "decoys must be a one-dimensional feature vector"
    if len(targets) < MIN_SEPARATION_TARGETS:
        return np.nan, np.nan, "unknown", np.nan, "fewer_than_100_targets"
    if len(decoys) < MIN_SEPARATION_DECOYS:
        return np.nan, np.nan, "unknown", np.nan, "fewer_than_100_decoys"
    auc = probability_target_exceeds_decoy(targets, decoys)
    assert 0.0 <= auc <= 1.0, "an AUC must be a probability"
    # Distance from chance, mirrored onto [0.5, 1.0]: a feature that runs low for targets is
    # exactly as usable as one that runs high, once its sign is flipped.
    strength = max(auc, 1.0 - auc)
    direction = "higher_in_targets" if auc > 0.5 else "lower_in_targets"
    if auc == 0.5:
        direction = "none"
    pvalue = float(mannwhitneyu(targets, decoys, alternative="two-sided", method="asymptotic").pvalue)
    if pvalue > SEPARATION_ALPHA:
        return auc, strength, direction, pvalue, "targets_not_separated_from_decoys"
    return auc, strength, direction, pvalue, "ok"


def _labelled_frame(psms: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Restrict to unambiguously labelled rows carrying a finite value for ``feature``."""
    assert feature in psms.columns, f"feature column {feature!r} is absent from the PSM table"
    assert "competition_state" in psms.columns, "separation needs the competition state"
    labelled = psms.loc[psms["competition_state"].isin(LABELLED_STATES)]
    values = pd.to_numeric(labelled[feature], errors="coerce").to_numpy(dtype=float)
    finite = labelled.loc[np.isfinite(values)].copy()
    finite["_value"] = values[np.isfinite(values)]
    finite["_length"] = finite["Sequence"].str.len().astype("int64")
    assert len(finite) <= len(labelled), "filtering cannot invent rows"
    return finite


def _group_separation(group: pd.DataFrame, feature: str, pool: str, length: int) -> FeatureSeparation:
    """Assess one feature within one (pool, length) calibration group."""
    assert not group.empty, "an assessed group must hold at least one row"
    assert length >= 1, "a peptide length is at least one residue"
    is_target = group["competition_state"].eq("target").to_numpy()
    values = group["_value"].to_numpy(dtype=float)
    auc, strength, direction, pvalue, reason = assess_separation(values[is_target], values[~is_target])
    return FeatureSeparation(
        feature=feature,
        calibration_pool=pool,
        length=length,
        n_targets=int(is_target.sum()),
        n_decoys=int((~is_target).sum()),
        auc=auc,
        auc_strength=strength,
        direction=direction,
        pvalue=pvalue,
        reason=reason,
    )


def feature_separation(psms: pd.DataFrame, features: tuple[str, ...]) -> pd.DataFrame:
    """Measure every feature's target/decoy separation per pool and peptide length.

    Grouping matches the calibration contract's ``"calibration_grouping": "pool and peptide
    length"`` so a separation number is comparable with the calibration diagnostic beside it.

    Parameters
    ----------
    psms : pandas.DataFrame
        Competed PSM results carrying ``competition_state``, ``calibration_pool``, ``Sequence``,
        and one column per named feature.
    features : tuple[str, ...]
        Feature column names to assess.

    Returns
    -------
    pandas.DataFrame
        One row per feature, pool, and length, ordered for stable comparison.

    Example
    -------
    >>> import pandas as pd
    >>> from kaleidoscope.separation import feature_separation
    >>> psms = pd.DataFrame(
    ...     {
    ...         "spec_idx": range(4),
    ...         "Sequence": ["PEPTIDEK"] * 4,
    ...         "competition_state": ["target", "target", "decoy", "decoy"],
    ...         "calibration_pool": ["genomic"] * 4,
    ...         "Score": [0.9, 0.8, 0.2, 0.1],
    ...     }
    ... )
    >>> report = feature_separation(psms, ("Score",))
    >>> report.loc[0, "reason"]
    'fewer_than_100_targets'
    """
    assert features, "at least one feature must be assessed"
    assert len(set(features)) == len(features), "feature names must be distinct"
    rows: list[FeatureSeparation] = []
    for feature in features:
        frame = _labelled_frame(psms, feature)
        for (pool, length), group in frame.groupby(["calibration_pool", "_length"], sort=True, observed=True):
            rows.append(_group_separation(group, feature, str(pool), int(length)))
    report = pd.DataFrame([vars(row) for row in rows], columns=list(SEPARATION_COLUMNS))
    assert list(report.columns) == list(SEPARATION_COLUMNS), "the published column order is stable"
    return report.sort_values(["feature", "calibration_pool", "length"], ignore_index=True)
