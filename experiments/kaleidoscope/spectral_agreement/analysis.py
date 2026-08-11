"""Small, deterministic operations used by the spectral-agreement experiment."""

from pathlib import Path

import numpy as np
import pandas as pd

NON_CDS_GROUP = "non-CDS"
CDS_CONTROL_GROUP = "CDS control"


def _prediction_source_name(path: str | Path) -> str:
    """Return the acquisition stem for a production prediction CSV."""
    name = Path(path).name
    for suffix in ("_predictions_enriched.csv", "_predictions.csv"):
        if name.endswith(suffix):
            return name.removesuffix(suffix)
    raise ValueError(f"prediction filename has no supported production suffix: {path}")


def normalize_il(values: pd.Series) -> pd.Series:
    """Normalize peptide text for isoleucine/leucine-equivalent matching."""
    return values.astype(str).str.upper().str.replace("I", "L", regex=False)


def accepted_spectrum_groups(psms: pd.DataFrame) -> pd.DataFrame:
    """Classify accepted spectrum identities as non-CDS targets or CDS controls.

    A peptide observed under any non-CDS annotation is excluded from the control pool, so one
    sequence cannot appear on both sides of the comparison.
    """
    required = {"sample", "spec_idx", "Sequence", "Annotation", "competition_state", "cohort_accepted"}
    missing = required - set(psms.columns)
    if missing:
        raise ValueError(f"cohort PSM table is missing columns: {sorted(missing)}")

    accepted = psms.loc[
        psms["cohort_accepted"] & psms["competition_state"].eq("target"),
        ["sample", "spec_idx", "Sequence", "Annotation"],
    ].copy()
    if accepted.duplicated(["sample", "spec_idx"]).any():
        raise ValueError("accepted cohort PSMs contain duplicate sample/spectrum identities")
    accepted["key"] = normalize_il(accepted["Sequence"])
    non_cds_keys = frozenset(accepted.loc[accepted["Annotation"].ne("CDS"), "key"])
    non_cds = accepted.loc[accepted["Annotation"].ne("CDS")].assign(group=NON_CDS_GROUP)
    cds = accepted.loc[accepted["Annotation"].eq("CDS") & ~accepted["key"].isin(non_cds_keys)].assign(
        group=CDS_CONTROL_GROUP
    )
    return pd.concat([non_cds, cds], ignore_index=True)[["sample", "spec_idx", "key", "group"]]


def cosine_against_observed(
    predicted_mz: np.ndarray,
    predicted_intensity: np.ndarray,
    observed_mz: np.ndarray,
    observed_intensity: np.ndarray,
    tolerance_ppm: float = 20.0,
) -> tuple[float, int]:
    """Return cosine similarity and the number of predicted fragments observed.

    Every predicted fragment contributes to the cosine. An absent ion contributes zero rather than
    being dropped, so a prediction cannot score well using only the few ions that matched.
    """
    if len(predicted_mz) != len(predicted_intensity):
        raise ValueError("predicted m/z and intensity arrays must have equal length")
    if len(observed_mz) != len(observed_intensity):
        raise ValueError("observed m/z and intensity arrays must have equal length")
    if tolerance_ppm <= 0:
        raise ValueError("tolerance_ppm must be positive")

    keep = predicted_intensity > 0
    predicted_mz = predicted_mz[keep]
    predicted_intensity = predicted_intensity[keep]
    if predicted_mz.size == 0 or observed_mz.size == 0:
        return float("nan"), 0

    order = np.argsort(observed_mz)
    observed_mz = observed_mz[order]
    observed_intensity = observed_intensity[order]
    matched = np.zeros_like(predicted_intensity)
    tolerance = predicted_mz * tolerance_ppm * 1e-6
    left = np.searchsorted(observed_mz, predicted_mz - tolerance, side="left")
    right = np.searchsorted(observed_mz, predicted_mz + tolerance, side="right")
    for index, (start, stop) in enumerate(zip(left, right, strict=True)):
        if stop > start:
            matched[index] = observed_intensity[start:stop].max()

    denominator = np.linalg.norm(predicted_intensity) * np.linalg.norm(matched)
    if denominator == 0:
        return 0.0, 0
    return float(np.dot(predicted_intensity, matched) / denominator), int((matched > 0).sum())


def _sample_matched_control(
    candidates: pd.DataFrame,
    target: pd.DataFrame,
    *,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    candidate_positions = candidates.groupby(["nAA", "charge"], sort=False).indices
    picks: list[pd.DataFrame] = []
    for (n_aa, charge), count in target.groupby(["nAA", "charge"]).size().items():
        positions = candidate_positions.get((n_aa, charge))
        found = 0 if positions is None else len(positions)
        if found < count:
            raise ValueError(
                f"no CDS control for every non-CDS peptide with length {n_aa} and charge {charge}: "
                f"need {count}, found {found}"
            )
        assert positions is not None, "a non-empty control pool has candidate positions"
        picks.append(candidates.iloc[positions[rng.choice(found, size=count, replace=False)]])
    return pd.concat(picks, ignore_index=True)


def select_representatives(
    predictions: pd.DataFrame,
    *,
    max_per_group: int = 4_000,
    seed: int = 0,
) -> pd.DataFrame:
    """Select one accepted spectrum per peptide and matched accepted CDS controls.

    The highest-scoring accepted spectrum represents each peptide identity. Controls are sampled
    without replacement, exactly matching the non-CDS length and precursor-charge composition.
    """
    required = {"key", "score", "nAA", "charge", "group"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"prediction table is missing columns: {sorted(missing)}")
    if max_per_group < 1:
        raise ValueError("max_per_group must be at least 1")
    groups_by_key = predictions.groupby("key")["group"].nunique()
    if groups_by_key.gt(1).any():
        raise ValueError("one peptide identity cannot be both non-CDS and a CDS control")

    representatives = predictions.sort_values("score", ascending=False).drop_duplicates("key", keep="first")
    target = representatives[representatives["group"].eq(NON_CDS_GROUP)]
    if target.empty:
        raise ValueError("the accepted cohort contains no non-CDS peptide with a prediction")
    if len(target) > max_per_group:
        target = target.sample(max_per_group, random_state=seed)

    candidates = representatives[representatives["group"].eq(CDS_CONTROL_GROUP)]
    control = _sample_matched_control(candidates, target, seed=seed)
    return pd.concat([target, control], ignore_index=True)
