"""Normalize Peptide-PRISM's FDR-filtered per-PSM table.

Input is a ``*.pep.csv.gz`` frame carrying ``Decoy``, ``Q``, and either
``Annotation`` or ``Category``. Output retains target rows at the requested
q-value, excludes ``Unknown``, and exposes the selected stratum as
``category`` without dropping the remaining PRISM columns.
"""

from pathlib import Path

import pandas as pd


def load_identifications(pep: pd.DataFrame, q: float = 0.01) -> pd.DataFrame:
    """Return FDR-filtered target identifications with a ``category`` column.

    Parameters
    ----------
    pep : pd.DataFrame
        Contents of a Prism ``*.pep.csv.gz`` (needs ``Decoy``, ``Q`` and a stratum
        column ``Annotation`` or ``Category``).
    q : float
        Per-PSM q-value threshold (keep ``Q <= q``).

    Returns
    -------
    pd.DataFrame
        Target rows (``Decoy != 'D'``, not ``Unknown``, ``Q <= q``) with
        ``category`` = the stratum.

    Examples
    --------
    >>> import pandas as pd
    >>> from parse_prism_output import load_identifications
    >>> df = pd.DataFrame({
    ...     "Peptide": ["P1", "P2"],
    ...     "Annotation": ["CDS", "Unknown"],
    ...     "Decoy": ["T", "T"],
    ...     "Q": [0.005, 0.005],
    ...     "Sequence": ["SEQ1", "SEQ2"],
    ... })
    >>> ids = load_identifications(df, q=0.01)
    >>> ids["category"].tolist()
    ['CDS']
    """
    strat = "Annotation" if "Annotation" in pep.columns else "Category"
    out = pep[(pep["Decoy"] != "D") & (pep[strat] != "Unknown") & (pep["Q"] <= q)].copy()
    out["category"] = out[strat]
    return out.reset_index(drop=True)


def read_pep(path: str | Path, q: float = 0.01) -> pd.DataFrame:
    """Read a gzipped ``*.pep.csv.gz`` and return :func:`load_identifications`.

    Parameters
    ----------
    path : str or Path
        Path to a gzip-compressed Prism ``*.pep.csv.gz`` file.
    q : float
        Per-PSM q-value threshold passed to :func:`load_identifications`.

    Returns
    -------
    pd.DataFrame
        FDR-filtered target identifications with a ``category`` column.
    """
    return load_identifications(pd.read_csv(path), q=q)


def category_counts(ids: pd.DataFrame) -> pd.DataFrame:
    """Return unique-peptide counts per category.

    Parameters
    ----------
    ids : pd.DataFrame
        FDR-filtered identifications with ``category`` and ``Sequence`` columns
        (e.g. from :func:`load_identifications`).

    Returns
    -------
    pd.DataFrame
        Columns ``category, n_peptides`` sorted by ``category``. ``n_peptides``
        is the count of distinct ``Sequence`` values within each category.

    Examples
    --------
    >>> import pandas as pd
    >>> from parse_prism_output import category_counts
    >>> ids = pd.DataFrame({
    ...     "category": ["CDS", "CDS", "UTR5"],
    ...     "Sequence": ["PEPTIDE", "PEPTIDE", "OTHERSEQ"],
    ... })
    >>> category_counts(ids)
      category  n_peptides
    0      CDS           1
    1     UTR5           1
    """
    return (
        ids.groupby("category")["Sequence"]
        .nunique()
        .rename("n_peptides")
        .reset_index()
        .sort_values("category")
        .reset_index(drop=True)
    )
