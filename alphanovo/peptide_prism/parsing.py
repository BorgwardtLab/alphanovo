"""Normalize Peptide-PRISM FDR-filtered per-PSM output."""

from pathlib import Path

import pandas as pd


def load_identifications(psms: pd.DataFrame, q: float) -> pd.DataFrame:
    """Return FDR-filtered target identifications with a normalized category.

    Parameters
    ----------
    psms : pd.DataFrame
        Peptide-PRISM rows with ``Decoy``, ``Q``, and either ``Annotation`` or
        ``Category``.
    q : float
        Inclusive per-PSM q-value threshold.

    Returns
    -------
    pd.DataFrame
        Non-decoy, non-``Unknown`` rows with a normalized ``category`` column.
    """
    stratum_column = "Annotation" if "Annotation" in psms.columns else "Category"
    result = psms[(psms["Decoy"] != "D") & (psms[stratum_column] != "Unknown") & (psms["Q"] <= q)].copy()
    result["category"] = result[stratum_column]
    return result.reset_index(drop=True)


def read_pep(path: str | Path, q: float) -> pd.DataFrame:
    """Read a Peptide-PRISM per-PSM table and filter its identifications.

    Parameters
    ----------
    path : str or Path
        Path to a ``*.pep.csv.gz`` table.
    q : float
        Inclusive per-PSM q-value threshold.

    Returns
    -------
    pd.DataFrame
        Result from :func:`load_identifications`.
    """
    return load_identifications(pd.read_csv(path), q=q)


def category_counts(identifications: pd.DataFrame) -> pd.DataFrame:
    """Count distinct peptide sequences within each category.

    Parameters
    ----------
    identifications : pd.DataFrame
        Rows containing ``category`` and ``Sequence``.

    Returns
    -------
    pd.DataFrame
        ``category`` and ``n_peptides`` columns sorted by category.
    """
    return (
        identifications.groupby("category")["Sequence"]
        .nunique()
        .rename("n_peptides")
        .reset_index()
        .sort_values("category")
        .reset_index(drop=True)
    )
