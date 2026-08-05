"""Measure how well a feature separates competed targets from decoys.

Calibration reads one score. Before another feature goes near it, this weighs the feature on
the statistics calibration already trusts: the tie-aware AUC from
``probability_target_exceeds_decoy``, and a Mann-Whitney test.

It differs from ``fdr._assess_group`` in one way, and the difference matters. That function
knows its score runs high for targets, so it rejects an AUC at or below one half. A candidate
feature carries no such prior. Absolute precursor mass error runs *low* for a correct call, so
an AUC of 0.2 is as strong a signal as 0.8 and only its sign differs. Direction is therefore
measured rather than assumed: the raw AUC, the direction, and a direction-free strength are
all reported, and the test is two-sided.

Reading it the other way round would have thrown away the best feature available. On MPNST,
mass error scores 0.065 by raw AUC and 0.935 by strength.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from kaleidoscope.fdr import probability_target_exceeds_decoy

SEPARATION_TARGETS_MIN = 100
SEPARATION_DECOYS_MIN = 100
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
    if len(targets) < SEPARATION_TARGETS_MIN:
        return np.nan, np.nan, "unknown", np.nan, "fewer_than_100_targets"
    if len(decoys) < SEPARATION_DECOYS_MIN:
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


def attach_match_mode(
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
) -> pd.DataFrame:
    """Label each spectrum with how its target evidence was realized.

    Near-isobaric swaps in the mass-equivalent table reach 0.0186 Da, which is 18.6 ppm on a
    1000 Da peptide. A correct assignment realized through such a swap therefore carries real
    apparent precursor error, so precursor mass error must be read per realization route
    rather than pooled, or a route effect reads as a weak feature.

    A spectrum whose mappings disagree is labelled ``mixed`` rather than assigned one route.

    Parameters
    ----------
    psm_results : pandas.DataFrame
        Competed PSM results keyed by ``spec_idx``.
    psm_mappings : pandas.DataFrame
        Spectrum-to-mapping links.
    provenance : pandas.DataFrame
        Target mapping provenance carrying ``match_mode``.

    Returns
    -------
    pandas.DataFrame
        ``psm_results`` with a ``match_mode`` column; unmapped spectra carry ``none``.
    """
    assert "spec_idx" in psm_results.columns, "match modes attach to spectra"
    assert "match_mode" in provenance.columns, "provenance must carry the realization route"
    linked = psm_mappings.merge(provenance[["mapping_id", "match_mode"]], on="mapping_id", how="left")
    per_spectrum = linked.groupby("spec_idx")["match_mode"].agg(
        lambda modes: next(iter(unique)) if len(unique := set(modes.dropna())) == 1 else "mixed"
    )
    result = psm_results.copy()
    result["match_mode"] = result["spec_idx"].map(per_spectrum).fillna("none")
    assert len(result) == len(psm_results), "labelling cannot change the spectrum population"
    return result


def feature_separation(
    psms: pd.DataFrame,
    features: tuple[str, ...],
    *,
    extra_strata: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Measure every feature's target/decoy separation per pool and peptide length.

    Groups match how calibration itself groups, by pool and peptide length, so a separation
    number sits beside the calibration diagnostic for the same group and means the same thing.

    Parameters
    ----------
    psms : pandas.DataFrame
        Competed PSM results carrying ``competition_state``, ``calibration_pool``, ``Sequence``,
        and one column per named feature.
    features : tuple[str, ...]
        Feature column names to assess.
    extra_strata : tuple[str, ...], optional
        Further grouping columns, for example ``("match_mode",)``. The default is no extra
        stratification.

    Returns
    -------
    pandas.DataFrame
        One row per feature, pool, length, and extra stratum, ordered for stable comparison.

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
    assert all(column in psms.columns for column in extra_strata), "extra strata must be present"
    rows: list[dict[str, object]] = []
    for feature in features:
        frame = _labelled_frame(psms, feature)
        keys = ["calibration_pool", "_length", *extra_strata]
        for key, group in frame.groupby(keys, sort=True, observed=True):
            pool, length, *extra = key
            record = vars(_group_separation(group, feature, str(pool), int(length)))
            record.update(dict(zip(extra_strata, extra, strict=True)))
            rows.append(record)
    columns = [*SEPARATION_COLUMNS, *extra_strata]
    report = pd.DataFrame(rows, columns=columns)
    assert list(report.columns) == columns, "the published column order is stable"
    return report.sort_values(["feature", "calibration_pool", "length", *extra_strata], ignore_index=True)
