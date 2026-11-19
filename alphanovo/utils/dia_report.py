"""Shared DIA-NN report loading helpers."""

from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

DEFAULT_FDR_COLUMNS = ("Q.Value", "Global.Q.Value")


def classify_entrapment_proteins(
    protein_ids: str,
    target_marker: str = "alphanovo",
    entrapment_marker: str = "entrap",
) -> tuple[bool, bool, bool]:
    """Classify a semicolon-delimited protein assignment.

    Parameters
    ----------
    protein_ids : str
        Protein identifiers assigned to one discovery.
    target_marker : str, optional
        Substring identifying an appended target record.
    entrapment_marker : str, optional
        Substring identifying an entrapment record.

    Returns
    -------
    tuple[bool, bool, bool]
        Whether the assignment contains an entrapment, appended target, and
        original-reference protein, respectively.
    """
    accessions = str(protein_ids).split(";")
    return (
        any(entrapment_marker in accession for accession in accessions),
        any(target_marker in accession for accession in accessions),
        any(
            accession and entrapment_marker not in accession and target_marker not in accession
            for accession in accessions
        ),
    )


@dataclass
class BiologicalProteinIds:
    """Literal biological identifiers from one DIA-NN protein assignment."""

    alphanovo: set[str]
    contaminants: set[str]
    reference: set[str]
    origin_missing: bool


def classify_biological_protein_ids(value: object) -> BiologicalProteinIds:
    """Group a DIA-NN assignment by case-insensitive markers, preserving identifier spelling.

    Parameters
    ----------
    value : str or missing
        Semicolon-delimited Protein.Ids from one report observation.

    Returns
    -------
    BiologicalProteinIds
        AlphaNovo, contaminant and reference identifiers, excluding entrapment controls.
        An empty or missing assignment is marked as having a missing origin.
    """
    if not isinstance(value, str):
        if pd.isna(value):
            return BiologicalProteinIds(set(), set(), set(), origin_missing=True)
        raise TypeError("DIA-NN Protein.Ids must contain strings or missing values")
    identifiers = {identifier.strip() for identifier in value.split(";")} - {""}
    biological = {identifier for identifier in identifiers if "entrap" not in identifier.lower()}
    alphanovo = {identifier for identifier in biological if "alphanovo" in identifier.lower()}
    contaminants = {identifier for identifier in biological if identifier.lower().startswith(("crap", "cont_"))}
    return BiologicalProteinIds(alphanovo, contaminants, biological - alphanovo - contaminants, not identifiers)


def split_entrapment_observations(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate observations assigned only to entrapment controls.

    Parameters
    ----------
    frame : pandas.DataFrame
        Report observations containing ``Protein.Ids``. Apply confidence filters
        before calling this function when counting accepted exclusions.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Biological or unknown-origin observations, then control-only observations.
        Mixed biological/control assignments, empty identifiers, original columns,
        duplicate observations and index labels are retained. Identifier matching
        ignores case and surrounding whitespace.
    """
    classifications = {}
    for value in frame["Protein.Ids"].dropna().unique():
        if not isinstance(value, str):
            raise TypeError("DIA-NN Protein.Ids must contain strings or missing values")
        identifiers = ";".join(identifier.strip().lower() for identifier in value.split(";") if identifier.strip())
        entrapment, target, reference = classify_entrapment_proteins(identifiers)
        classifications[value] = entrapment and not (target or reference)
    control_only = frame["Protein.Ids"].map(classifications).eq(other=True)
    return frame.loc[~control_only].copy(), frame.loc[control_only].copy()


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
    lib_q_value_max, lib_peptidoform_q_value_max : float | None, optional
        Inclusive library precursor and peptidoform limits. ``None`` disables
        the corresponding requirement; both are disabled by default.

    Notes
    -----
    Every enabled confidence value must be finite and within [0, 1]. When a
    ``Decoy`` column exists, only zero-valued rows are accepted. Its absence
    preserves the existing assumption that the input contains target rows.
    """

    q_value_max: float = 0.01
    global_q_value_max: float | None = 0.01
    lib_q_value_max: float | None = None
    lib_peptidoform_q_value_max: float | None = None
    pep_value_max: float | None = None
    min_peptide_length: int | None = None

    def __post_init__(self) -> None:
        thresholds = asdict(self)
        minimum = thresholds.pop("min_peptide_length")
        if minimum is not None and (isinstance(minimum, bool) or not isinstance(minimum, Integral) or minimum < 1):
            raise ValueError("min_peptide_length must be a positive integer or None")
        for name, threshold in thresholds.items():
            if threshold is None and name != "q_value_max":
                continue
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, Real)
                or not isfinite(threshold)
                or not 0 <= threshold <= 1
            ):
                raise ValueError(f"{name} must be a finite threshold within [0, 1]")

    def to_dict(self) -> dict[str, float | int | None]:
        """Return manifest-ready configuration, retaining disabled thresholds."""
        values = asdict(self)
        minimum = values.pop("min_peptide_length")
        thresholds = {name: float(value) if value is not None else None for name, value in values.items()}
        return {**thresholds, "min_peptide_length": int(minimum) if minimum is not None else None}

    @property
    def enabled_thresholds(self) -> dict[str, float]:
        """Return enabled report columns and their inclusive thresholds."""
        thresholds = {
            "Q.Value": self.q_value_max,
            "Global.Q.Value": self.global_q_value_max,
            "PEP": self.pep_value_max,
            "Lib.Q.Value": self.lib_q_value_max,
            "Lib.Peptidoform.Q.Value": self.lib_peptidoform_q_value_max,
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


def accepted_biological_observations(frame: pd.DataFrame, policy: DIAReportPolicy) -> pd.DataFrame:
    """Select accepted DIA observations and exclude hits assigned exclusively to entrapment controls.

    Parameters
    ----------
    frame : pandas.DataFrame
        Report rows with protein IDs and the columns required by the policy.
    policy : DIAReportPolicy
        Confidence and peptide-length thresholds for individual observations.

    Returns
    -------
    pandas.DataFrame
        Accepted biological and unknown-origin hits, retaining mixed target/control
        assignments and the original rows and columns.
    """
    biological, _ = split_entrapment_observations(filter_accepted_report(frame, policy))
    return biological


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
