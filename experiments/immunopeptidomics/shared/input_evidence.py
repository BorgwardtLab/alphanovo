"""Load declared HLA cohorts and check reference spectrum membership."""

import json
from pathlib import Path

import pandas as pd


def spectrum_keys(frame: pd.DataFrame) -> set[tuple[str, int]]:
    if frame[["rawbase", "scan"]].isna().any().any():
        raise ValueError("null spectrum identity")
    scans = pd.to_numeric(frame["scan"], errors="raise")
    if (scans != scans.astype("int64")).any():
        raise ValueError("non-integral spectrum identity")
    return set(zip(frame["rawbase"].astype(str), scans.astype("int64"), strict=True))


def load_cohort(path: str | Path) -> dict:
    """Read the configured reference path and selected runs."""
    cohort = json.loads(Path(path).read_text())
    runs = cohort["runs"]
    if not runs or len(runs) != len(set(runs)) or not all(isinstance(run, str) and run for run in runs):
        raise ValueError("cohort requires nonempty unique run names")
    if not Path(cohort["reference"]["path"]).is_file():
        raise FileNotFoundError(cohort["reference"]["path"])
    return cohort


def cohort_labels(gt_parquet: str | Path, cohort_path: str | Path) -> pd.DataFrame:
    """Select configured runs and preserve each spectrum's reference label."""
    cohort = load_cohort(cohort_path)
    frame = pd.read_parquet(gt_parquet)
    full = pd.read_parquet(cohort["reference"]["path"])
    runs = set(cohort["runs"])
    if runs - set(full["rawbase"]):
        raise ValueError("declared runs are absent from the reference")
    frame = frame[frame["rawbase"].isin(runs)].copy()
    full = full[full["rawbase"].isin(runs)]
    for labels in (frame, full):
        spectrum_keys(labels)
        if labels["peptide_unmod"].isna().any() or labels["peptide_unmod"].astype(str).str.strip().eq("").any():
            raise ValueError("missing reference peptide")
        if labels.groupby(["rawbase", "scan"])["peptide_unmod"].nunique(dropna=False).gt(1).any():
            raise ValueError("conflicting reference labels for a spectrum")
    joined = frame.merge(
        full[["rawbase", "scan", "peptide_unmod"]].drop_duplicates(),
        on=["rawbase", "scan"],
        how="left",
        suffixes=("", "_full"),
        validate="many_to_one",
    )
    if not joined["peptide_unmod"].eq(joined["peptide_unmod_full"]).all():
        raise ValueError("variant labels are not a subset of the configured reference cohort")
    return frame
