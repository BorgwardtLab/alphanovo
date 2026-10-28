"""Load declared HLA cohorts and check prepared reference-entry membership."""

import json
from pathlib import Path

import pandas as pd

from experiments.benchmark.evaluation import ENTRY_KEYS


def entry_keys(frame: pd.DataFrame) -> pd.MultiIndex:
    """Validate and return unique prepared benchmark identities."""
    for column in ENTRY_KEYS:
        if not frame[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{column} must contain nonempty prepared entry identifiers")
    keys = pd.MultiIndex.from_frame(frame[ENTRY_KEYS])
    if keys.has_duplicates:
        raise ValueError("table repeats a benchmark entry")
    return keys


def reference_annotations(frame: pd.DataFrame) -> pd.DataFrame:
    """Expose acquisition and peptide aliases used by the HLA figure analyses."""
    entry_keys(frame)
    return frame.assign(
        rawbase=frame.source_file.map(lambda value: Path(value).stem),
        scan=frame.source_spectrum_id,
        peptide_unmod=frame.sequence,
    )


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
    """Validate the configured prepared PSM population and its complete labels."""
    cohort = load_cohort(cohort_path)
    frame = reference_annotations(pd.read_parquet(gt_parquet))
    full = reference_annotations(pd.read_parquet(cohort["reference"]["path"]))
    runs = set(cohort["runs"])
    if runs != set(full["rawbase"]):
        raise ValueError("declared runs differ from the prepared reference population")
    for labels in (frame, full):
        if labels["peptide_unmod"].isna().any() or labels["peptide_unmod"].astype(str).str.strip().eq("").any():
            raise ValueError("missing reference peptide")
    annotations = ["source_file", "source_spectrum_id", "sequence", "mods", "mod_sites"]
    joined = frame.merge(
        full[[*ENTRY_KEYS, *annotations]],
        on=ENTRY_KEYS,
        how="left",
        suffixes=("", "_full"),
        validate="one_to_one",
    )
    if any(not joined[column].eq(joined[f"{column}_full"]).all() for column in annotations):
        raise ValueError("variant labels are not a subset of the configured reference cohort")
    return frame
