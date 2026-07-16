"""Exact and descriptive comparisons for DIA pipeline outputs."""

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

SHARED_ROW_KEYS = ("Run", "Precursor.Id")
REQUIRED_REPORT_COLUMNS = ("Run", "Stripped.Sequence", "Protein.Ids")
FDR_COLUMNS = ("Q.Value", "Global.Q.Value")


@dataclass(frozen=True, slots=True)
class DiaReportSummary:
    """Summarize accepted identifications in a DIA-NN report.

    Parameters
    ----------
    accepted_rows : int
        Number of rows at or below the requested false-discovery rate.
    unique_peptides : int
        Number of distinct accepted stripped peptide sequences.
    alphanovo_peptides : int
        Number of distinct accepted peptides assigned to an AlphaNovo protein.
    per_run_counts : dict[str, int]
        Accepted row counts keyed by run.
    peptide_set : frozenset[str]
        Distinct accepted stripped peptide sequences.
    alphanovo_peptide_set : frozenset[str]
        Distinct accepted stripped peptides assigned to an AlphaNovo protein.
    """

    accepted_rows: int
    unique_peptides: int
    alphanovo_peptides: int
    per_run_counts: dict[str, int]
    peptide_set: frozenset[str]
    alphanovo_peptide_set: frozenset[str]


def read_table(path: Path) -> pd.DataFrame:
    """Read a supported prediction or DIA-NN table.

    Parameters
    ----------
    path : pathlib.Path
        Parquet, comma-separated, or tab-separated table path.

    Returns
    -------
    pandas.DataFrame
        Loaded table.

    Raises
    ------
    ValueError
        If the path does not use a supported suffix.
    """
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".csv", ".tsv"}:
        return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")
    raise ValueError(f"Unsupported table format: {path}")


def canonicalize_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize column and row ordering without changing values.

    Parameters
    ----------
    frame : pandas.DataFrame
        Table to canonicalize.

    Returns
    -------
    pandas.DataFrame
        Table with sorted columns and rows and a fresh integer index.
    """
    columns = sorted(frame.columns)
    canonical = frame.loc[:, columns]
    if columns:
        canonical = canonical.sort_values(columns, kind="stable", na_position="first")
    return canonical.reset_index(drop=True)


def assert_exact_table(reference: Path, candidate: Path) -> None:
    """Require exact table equality after canonical ordering.

    Parameters
    ----------
    reference : pathlib.Path
        Reference table.
    candidate : pathlib.Path
        Candidate table.

    Raises
    ------
    AssertionError
        If schemas, dtypes, or values differ.
    ValueError
        If either table format is unsupported.
    """
    pd.testing.assert_frame_equal(
        canonicalize_table(read_table(reference)),
        canonicalize_table(read_table(candidate)),
        check_exact=True,
        check_like=False,
    )


def compare_prediction_directories(reference: Path, candidate: Path) -> dict[str, object]:
    """Require exact equality for matching prediction CSV directories.

    Parameters
    ----------
    reference : pathlib.Path
        Directory containing reference prediction CSV files.
    candidate : pathlib.Path
        Directory containing candidate prediction CSV files.

    Returns
    -------
    dict[str, object]
        JSON-serializable matched file counts and relative names.

    Raises
    ------
    AssertionError
        If relative CSV inventories or any matched table differ.
    """
    reference_files = {path.relative_to(reference).as_posix(): path for path in reference.rglob("*.csv")}
    candidate_files = {path.relative_to(candidate).as_posix(): path for path in candidate.rglob("*.csv")}
    reference_names = sorted(reference_files)
    candidate_names = sorted(candidate_files)
    if reference_names != candidate_names:
        raise AssertionError(f"CSV inventories differ: reference={reference_names}, candidate={candidate_names}")

    for name in reference_names:
        assert_exact_table(reference_files[name], candidate_files[name])

    return {
        "reference_file_count": len(reference_names),
        "candidate_file_count": len(candidate_names),
        "files": reference_names,
    }


def summarize_diann_report(path: Path, fdr: float = 0.01) -> DiaReportSummary:
    """Summarize DIA-NN identifications accepted at a false-discovery rate.

    ``Q.Value`` takes precedence over ``Global.Q.Value`` when both are present.

    Parameters
    ----------
    path : pathlib.Path
        DIA-NN Parquet or TSV report.
    fdr : float
        Maximum accepted false-discovery rate.

    Returns
    -------
    DiaReportSummary
        Accepted row, peptide, AlphaNovo, and per-run summaries.

    Raises
    ------
    ValueError
        If required report or false-discovery-rate columns are absent.
    """
    frame = read_table(path)
    missing = [column for column in REQUIRED_REPORT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"DIA-NN report is missing required columns: {', '.join(missing)}")
    fdr_column = next((column for column in FDR_COLUMNS if column in frame.columns), None)
    if fdr_column is None:
        raise ValueError(f"DIA-NN report requires one false-discovery-rate column: {', '.join(FDR_COLUMNS)}")

    accepted = frame.loc[frame[fdr_column] <= fdr]
    peptide_set = frozenset(accepted["Stripped.Sequence"].dropna().astype(str))
    alphanovo_rows = accepted.loc[
        accepted["Protein.Ids"].astype("string").str.contains("alphanovo", case=False, na=False)
    ]
    alphanovo_peptide_set = frozenset(alphanovo_rows["Stripped.Sequence"].dropna().astype(str))
    per_run_counts = {
        str(run): int(count) for run, count in accepted.groupby("Run", dropna=False, sort=True).size().items()
    }
    return DiaReportSummary(
        accepted_rows=len(accepted),
        unique_peptides=len(peptide_set),
        alphanovo_peptides=len(alphanovo_peptide_set),
        per_run_counts=per_run_counts,
        peptide_set=peptide_set,
        alphanovo_peptide_set=alphanovo_peptide_set,
    )


def _summary_dict(summary: DiaReportSummary) -> dict[str, object]:
    return {
        "accepted_rows": summary.accepted_rows,
        "unique_peptides": summary.unique_peptides,
        "alphanovo_peptides": summary.alphanovo_peptides,
        "per_run_counts": summary.per_run_counts,
    }


def _set_comparison(reference: frozenset[str], candidate: frozenset[str]) -> dict[str, object]:
    shared = sorted(reference & candidate)
    return {
        "intersection": len(shared),
        "shared": shared,
        "reference_only": sorted(reference - candidate),
        "candidate_only": sorted(candidate - reference),
    }


def _numeric_difference_summary(differences: pd.Series) -> dict[str, object]:
    not_missing = differences.dropna()
    finite = not_missing.loc[not_missing.map(math.isfinite)]
    absolute = finite.abs()
    has_finite = not finite.empty
    return {
        "count": len(differences),
        "finite_count": len(finite),
        "nan_count": int(differences.isna().sum()),
        "positive_infinity_count": int((not_missing == math.inf).sum()),
        "negative_infinity_count": int((not_missing == -math.inf).sum()),
        "minimum": float(finite.min()) if has_finite else None,
        "maximum": float(finite.max()) if has_finite else None,
        "mean": float(finite.mean()) if has_finite else None,
        "mean_absolute": float(absolute.mean()) if has_finite else None,
        "maximum_absolute": float(absolute.max()) if has_finite else None,
    }


def _shared_row_comparison(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
) -> tuple[dict[str, object], dict[str, object]]:
    keys_available = all(column in reference.columns and column in candidate.columns for column in SHARED_ROW_KEYS)
    keys_unique = (
        keys_available
        and not reference.duplicated(list(SHARED_ROW_KEYS)).any()
        and not candidate.duplicated(list(SHARED_ROW_KEYS)).any()
    )
    shared_rows: dict[str, object] = {
        "key_columns": list(SHARED_ROW_KEYS),
        "keys_unique": keys_unique,
        "count": 0,
        "changed_assignments": [],
    }
    if not keys_unique:
        return shared_rows, {}

    shared_columns = set(reference.columns) & set(candidate.columns)
    numeric_columns = sorted(
        column
        for column in shared_columns - set(SHARED_ROW_KEYS)
        if is_numeric_dtype(reference[column])
        and is_numeric_dtype(candidate[column])
        and not is_bool_dtype(reference[column])
        and not is_bool_dtype(candidate[column])
    )
    comparison_columns = [*SHARED_ROW_KEYS, "Stripped.Sequence", *numeric_columns]
    merged = reference.loc[:, comparison_columns].merge(
        candidate.loc[:, comparison_columns],
        on=list(SHARED_ROW_KEYS),
        how="inner",
        suffixes=("_reference", "_candidate"),
        sort=True,
    )
    shared_rows["count"] = len(merged)
    reference_assignments = merged["Stripped.Sequence_reference"]
    candidate_assignments = merged["Stripped.Sequence_candidate"]
    assignments_equal = reference_assignments.eq(candidate_assignments).fillna(value=False) | (
        reference_assignments.isna() & candidate_assignments.isna()
    )
    changed = merged.loc[~assignments_equal]
    shared_rows["changed_assignments"] = [
        {
            "Run": str(row["Run"]),
            "Precursor.Id": str(row["Precursor.Id"]),
            "reference": str(row["Stripped.Sequence_reference"]),
            "candidate": str(row["Stripped.Sequence_candidate"]),
        }
        for row in changed.to_dict(orient="records")
    ]

    numeric_differences = {}
    for column in numeric_columns:
        candidate_values = merged[f"{column}_candidate"].astype(object)
        reference_values = merged[f"{column}_reference"].astype(object)
        differences = candidate_values - reference_values
        numeric_differences[column] = _numeric_difference_summary(differences)
    return shared_rows, numeric_differences


def compare_historical_reports(
    reference: Path,
    candidate: Path,
    fdr: float = 0.01,
) -> dict[str, object]:
    """Describe differences between historical cross-version DIA-NN reports.

    This report is descriptive only and does not assert cross-version identity.

    Parameters
    ----------
    reference : pathlib.Path
        Historical DIA-NN report.
    candidate : pathlib.Path
        Candidate DIA-NN report.
    fdr : float
        Maximum accepted false-discovery rate for peptide summaries.

    Returns
    -------
    dict[str, object]
        JSON-serializable schema, accepted identification, set overlap,
        shared-row assignment, and numeric difference summaries.
    """
    reference_frame = read_table(reference)
    candidate_frame = read_table(candidate)
    reference_summary = summarize_diann_report(reference, fdr)
    candidate_summary = summarize_diann_report(candidate, fdr)
    reference_columns = set(reference_frame.columns)
    candidate_columns = set(candidate_frame.columns)
    shared_rows, numeric_differences = _shared_row_comparison(
        reference_frame,
        candidate_frame,
    )

    return {
        "comparison": "descriptive_cross_version",
        "schema": {
            "reference": sorted(reference_columns),
            "candidate": sorted(candidate_columns),
            "added": sorted(candidate_columns - reference_columns),
            "removed": sorted(reference_columns - candidate_columns),
        },
        "reference": _summary_dict(reference_summary),
        "candidate": _summary_dict(candidate_summary),
        "peptides": _set_comparison(
            reference_summary.peptide_set,
            candidate_summary.peptide_set,
        ),
        "alphanovo_peptides": _set_comparison(
            reference_summary.alphanovo_peptide_set,
            candidate_summary.alphanovo_peptide_set,
        ),
        "shared_rows": shared_rows,
        "numeric_differences": numeric_differences,
    }
