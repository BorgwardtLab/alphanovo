"""Shared DIA-NN report loading helpers."""

from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

DEFAULT_FDR_COLUMNS = ("Q.Value", "Global.Q.Value")


@dataclass(frozen=True, slots=True)
class DIAReportPolicy:
    """Explicit confidence thresholds for accepted DIA-NN observations.

    Parameters
    ----------
    q_value_max : float, optional
        Inclusive run precursor q-value limit.
    global_q_value_max, pep_value_max : float | None, optional
        Inclusive global precursor q-value and run detection PEP limits.
        ``None`` disables the corresponding requirement.
    min_peptide_length : int | None, optional
        Minimum literal Stripped.Sequence length, applied to individual rows.

    Notes
    -----
    Every enabled confidence value must be finite and within [0, 1]. When a
    ``Decoy`` column exists, only zero-valued rows are accepted. Its absence
    preserves the existing assumption that the input contains target rows.
    """

    q_value_max: float = 0.01
    global_q_value_max: float | None = 0.01
    pep_value_max: float | None = None
    min_peptide_length: int | None = None

    def __post_init__(self) -> None:
        if self.min_peptide_length is not None and self.min_peptide_length < 1:
            raise ValueError("min_peptide_length must be positive")
        if any(not 0 <= limit <= 1 for limit in self.enabled_thresholds.values()):
            raise ValueError("Confidence thresholds must lie within [0, 1]")

    def to_dict(self) -> dict[str, float | int | None]:
        """Return the configured thresholds, including disabled filters."""
        return asdict(self)

    @property
    def enabled_thresholds(self) -> dict[str, float]:
        """Return enabled report columns and their inclusive thresholds."""
        thresholds = {
            "Q.Value": self.q_value_max,
            "Global.Q.Value": self.global_q_value_max,
            "PEP": self.pep_value_max,
        }
        return {column: threshold for column, threshold in thresholds.items() if threshold is not None}


def filter_accepted_report(frame: pd.DataFrame, policy: DIAReportPolicy) -> pd.DataFrame:
    """Filter observations without deduplicating or changing their index.

    Parameters
    ----------
    frame : pandas.DataFrame
        DIA-NN observations. All enabled confidence columns must be present.
    policy : DIAReportPolicy
        Explicit confidence thresholds and target-row acceptance semantics.

    Returns
    -------
    pandas.DataFrame
        Independent copy of accepted rows in their original order, retaining
        duplicate observations and index labels. Missing, nonnumeric and
        nonfinite enabled confidence values fail acceptance.
    """
    if not frame.columns.is_unique:
        raise ValueError("DIA-NN report column names must be unique")
    missing = set(policy.enabled_thresholds) - set(frame.columns)
    if missing:
        raise ValueError(f"DIA-NN report is missing enabled confidence columns: {', '.join(sorted(missing))}")
    if policy.min_peptide_length is not None and "Stripped.Sequence" not in frame:
        raise ValueError("DIA-NN report is missing required column: Stripped.Sequence")
    accepted = pd.Series(data=True, index=frame.index)
    for column, threshold in policy.enabled_thresholds.items():
        values = pd.to_numeric(frame[column], errors="coerce")
        accepted &= values.between(0, threshold).fillna(value=False)
    if policy.min_peptide_length is not None:
        accepted &= frame["Stripped.Sequence"].str.len().ge(policy.min_peptide_length).fillna(value=False)
    if "Decoy" in frame:
        accepted &= pd.to_numeric(frame["Decoy"], errors="coerce").eq(0).fillna(value=False)
    return frame.loc[accepted].copy()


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
    if "Decoy" in available and "Decoy" not in columns:
        columns.append("Decoy")
    return pq.read_table(report_path, columns=columns).to_pandas(), fdr_column


def read_accepted_report(path: Path, policy: DIAReportPolicy, columns: Collection[str]) -> pd.DataFrame:
    """Read the requested DIA-NN columns and select accepted target observations."""
    required = set(columns).union(policy.enabled_thresholds)
    if policy.min_peptide_length is not None:
        required.add("Stripped.Sequence")
    frame, _ = read_diann_report(path, sorted(required))
    return filter_accepted_report(frame, policy)
