"""Shared DIA-NN report and spectral library loading helpers."""

from collections.abc import Collection, Sequence
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

DEFAULT_FDR_COLUMNS = ("Q.Value", "Global.Q.Value")
LIBRARY_PEPTIDOFORM_COLUMNS = ("ModifiedPeptide", "StrippedPeptide", "ProteinID")


def read_diann_report(
    report_path: Path,
    required_columns: Collection[str],
    fdr_columns: Sequence[str] = DEFAULT_FDR_COLUMNS,
) -> tuple[pd.DataFrame, str]:
    """Read selected DIA-NN columns and resolve the available FDR column.

    Parameters
    ----------
    report_path : pathlib.Path
        DIA-NN ``report.parquet`` path.
    required_columns : collections.abc.Collection[str]
        Columns required in addition to the selected FDR column.
    fdr_columns : collections.abc.Sequence[str], optional
        Acceptable FDR columns in preference order.

    Returns
    -------
    tuple[pandas.DataFrame, str]
        Selected report columns and the chosen FDR column name.

    Raises
    ------
    FileNotFoundError
        If the report does not exist.
    ValueError
        If a required column or every acceptable FDR column is absent.
    """
    if not report_path.is_file():
        raise FileNotFoundError(f"DIA-NN report not found: {report_path}")
    available = set(pq.read_schema(report_path).names)
    missing = set(required_columns) - available
    if missing:
        raise ValueError(f"DIA-NN report is missing required columns: {', '.join(sorted(missing))}")
    fdr_column = next((column for column in fdr_columns if column in available), None)
    if fdr_column is None:
        choices = ", ".join(fdr_columns)
        raise ValueError(f"DIA-NN report is missing an FDR column; expected one of: {choices}")
    columns = list(dict.fromkeys([*required_columns, fdr_column]))
    return pq.read_table(report_path, columns=columns).to_pandas(), fdr_column


def read_library_peptidoforms(library_path: Path, chunksize: int = 5_000_000) -> pd.DataFrame:
    """Read the distinct peptidoforms of a DIA-NN TSV spectral library.

    A peptidoform is one ``ModifiedPeptide`` collapsed over charge, described by its first library
    row. The library is read in chunks, so only the distinct peptidoforms are held in memory.

    Parameters
    ----------
    library_path : pathlib.Path
        DIA-NN TSV library.
    chunksize : int, optional
        Library rows read at once.

    Returns
    -------
    pandas.DataFrame
        ``ModifiedPeptide``, ``StrippedPeptide`` and ``ProteinID`` of each peptidoform, in library order.

    Example
    -------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from alphanovo.utils.dia_report import read_library_peptidoforms
    >>> library = Path(tempfile.mkdtemp()) / "speclib.tsv"
    >>> _ = library.write_text(
    ...     "ModifiedPeptide\\tStrippedPeptide\\tProteinID\\tPrecursorCharge\\n"
    ...     "_PEPMK_\\tPEPMK\\tP1\\t2\\n_PEPMK_\\tPEPMK\\tP1\\t3\\n_PEPM[Oxidation]K_\\tPEPMK\\tP1\\t2\\n"
    ... )
    >>> read_library_peptidoforms(library, chunksize=2)["ModifiedPeptide"].tolist()
    ['_PEPMK_', '_PEPM[Oxidation]K_']
    """
    chunks = pd.read_csv(
        library_path, sep="\t", usecols=list(LIBRARY_PEPTIDOFORM_COLUMNS), dtype=str, chunksize=chunksize
    )
    forms = pd.concat(chunk.drop_duplicates("ModifiedPeptide") for chunk in chunks)
    return forms.drop_duplicates("ModifiedPeptide", ignore_index=True)
