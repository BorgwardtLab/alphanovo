"""Retention-time and repeat-injection CV calculations for Figure 3."""

from pathlib import Path

import pandas as pd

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


def cv_table(frame: pd.DataFrame, min_runs: int) -> pd.DataFrame:
    """Calculate within-condition CV for an I/L-equivalent modified sequence and charge.

    Parameters
    ----------
    frame : pd.DataFrame
        Accepted DIA rows, including DIA-NN UniMod-formatted modified sequence,
        quantity, PEP, run, well and population.
    min_runs : int
        Required distinct runs with positive quantity after within-run selection.

    Returns
    -------
    pd.DataFrame
        One CV per modified sequence, charge and well. The lowest-PEP row is kept
        among I/L-equivalent entries within each run before filtering quantities.
    """
    rows = frame.assign(modified_peptide=frame["Modified.Sequence"].str.replace("L", "I", regex=False))
    keys = ["modified_peptide", "Precursor.Charge"]
    rows = rows.sort_values("PEP", kind="stable").drop_duplicates(["Run", *keys])
    quantified = rows.loc[rows["Precursor.Normalised"].gt(0)]
    grouped = quantified.groupby(["well", "line", "side", *keys])
    table = grouped.agg(
        n_injections=("Run", "nunique"),
        mean_quantity=("Precursor.Normalised", "mean"),
        sd_quantity=("Precursor.Normalised", "std"),
    ).reset_index()
    table = table.loc[table.n_injections.ge(min_runs)].copy()
    table["cv_pct"] = 100 * table.sd_quantity / table.mean_quantity
    return table.rename(columns={"Precursor.Charge": "charge"})
