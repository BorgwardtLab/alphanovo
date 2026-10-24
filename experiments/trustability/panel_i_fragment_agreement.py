"""Fragment-intensity agreement using recorded DIA measurements and library predictions."""

import pandas as pd


def fragment_agreement_table(
    best: pd.DataFrame, observed: pd.DataFrame, predicted: pd.DataFrame, min_shared: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlate measured b/y fragments with the recorded no-loss library intensities.

    Parameters
    ----------
    best : pd.DataFrame
        Selected precursor spellings, runs and population assignments.
    observed : pd.DataFrame
        Measured fragment intensities for the selected precursor/run combinations.
    predicted : pd.DataFrame
        Recorded library fragment predictions.
    min_shared : int
        Minimum shared fragments required to report correlation.

    Returns
    -------
    tuple of pd.DataFrame
        Accepted correlations and excluded precursors with their shared-fragment counts.
    """
    shared = observed.merge(
        predicted.rename(columns={"series": "kind"}),
        on=["sequence", "precursor_charge", "kind", "fragment_charge", "number"],
        validate="one_to_one",
    )
    correlations = (
        shared.groupby(["sequence", "precursor_charge"])
        .apply(
            lambda group: pd.Series({"n_shared": len(group), "pearson": group.measured.corr(group.predicted)}),
            include_groups=False,
        )
        .reset_index()
    )
    table = best.rename(columns={"charge": "precursor_charge"}).merge(
        correlations, on=["sequence", "precursor_charge"], how="left", validate="one_to_one"
    )
    table["n_shared"] = table.n_shared.fillna(0).astype(int)
    accepted = table.n_shared.ge(min_shared)
    return table.loc[accepted].copy(), table.loc[~accepted].copy()
