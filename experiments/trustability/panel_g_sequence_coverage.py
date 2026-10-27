"""Backbone bond coverage from recorded DIA fragments."""

import pandas as pd


def coverage_table(best: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Calculate the fraction of backbone bonds covered by b/y fragments.

    Bond i counts as covered by an observed b_i or y_(n-i) at any fragment charge.

    Parameters
    ----------
    best : pd.DataFrame
        Selected precursor spelling and best-PEP run, with population assignments.
    observed : pd.DataFrame
        Measured fragments from those same selections.

    Returns
    -------
    pd.DataFrame
        Covered and total bonds and their ratio for every selected precursor.
    """
    observed = observed[observed.kind.isin(["b", "y"])].copy()
    length = observed.sequence.str.len()
    observed["bond"] = observed.number.where(observed.kind == "b", length - observed.number)
    observed = observed[(observed.bond >= 1) & (observed.bond <= length - 1)]

    covered = (
        observed.drop_duplicates(["sequence", "precursor_charge", "bond"])
        .groupby(["sequence", "precursor_charge"])
        .size()
        .rename("covered_bonds")
        .reset_index()
    )
    table = best.rename(columns={"charge": "precursor_charge"}).merge(
        covered, on=["sequence", "precursor_charge"], how="left"
    )
    table["covered_bonds"] = table.covered_bonds.fillna(0).astype(int)
    table["n_bonds"] = table.sequence.str.len() - 1
    table["coverage"] = table.covered_bonds / table.n_bonds
    return table[["peptide", "sequence", "precursor_charge", "side", "origin", "covered_bonds", "n_bonds", "coverage"]]
