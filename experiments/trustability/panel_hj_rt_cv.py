"""Retention-time and repeat-injection CV tables for the manuscript MPNST population."""

from pathlib import Path

import pandas as pd

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.trustability.mpnst_inputs import library_retention_times


def retention_time_table(frame: pd.DataFrame, speclib: Path) -> pd.DataFrame:
    """Observed median RT per peptide and charge beside the library prediction."""
    table = frame.rename(columns={"Precursor.Charge": "charge", "RT": "rt"})
    best = table.loc[table.groupby(["peptide", "charge"]).PEP.idxmin(), ["peptide", "charge", "sequence"]]
    summary = table.groupby(["side", "peptide", "charge"], as_index=False).agg(
        rt=("rt", "median"), n_runs=("Run", "nunique")
    )
    summary = summary.merge(best, on=["peptide", "charge"])
    library = library_retention_times(speclib, set(summary.sequence))
    return summary.merge(library, on=["sequence", "charge"], how="left")


def cv_table(frame: pd.DataFrame, min_replicates: int) -> pd.DataFrame:
    """Coefficient of variation of precursor quantity across injections of one well.

    A precursor is an I/L-equivalent modified sequence at one charge. A run that reports
    several I/L spellings of it contributes its lowest-PEP row, a run whose lowest-PEP row
    is unquantified drops out, and the precursor needs at least ``min_replicates`` distinct
    runs of the cell line and IFNg condition.
    """
    selected = frame.assign(precursor=frame["Modified.Sequence"].map(normalize_peptide_sequence))
    selected = selected.sort_values("PEP", kind="stable").drop_duplicates(["Run", "precursor", "Precursor.Charge"])
    quantified = selected[selected["Precursor.Normalised"] > 0]
    grouped = quantified.groupby(["well", "line", "side", "precursor", "Precursor.Charge"])
    table = grouped.agg(
        n_injections=("Run", "nunique"),
        mean_quantity=("Precursor.Normalised", "mean"),
        sd_quantity=("Precursor.Normalised", "std"),
    ).reset_index()
    table = table[table.n_injections >= min_replicates].copy()
    table["cv_pct"] = 100 * table.sd_quantity / table.mean_quantity
    return table.rename(columns={"Precursor.Charge": "charge"})
