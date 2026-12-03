from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.utils.dia_report import DIAReportPolicy, read_accepted_report, read_diann_report


def _write_report(path: Path, **columns: list[object]) -> None:
    pq.write_table(pa.table(columns), path)


def test_report_loader_falls_back_to_global_q_value(tmp_path: Path) -> None:
    report = tmp_path / "report.parquet"
    _write_report(
        report,
        **{
            "Global.Q.Value": [0.01],
            "Protein.Ids": ["alphanovo_1"],
            "Stripped.Sequence": ["PEPTIDEK"],
        },
    )

    frame, fdr_column = read_diann_report(report, {"Protein.Ids", "Stripped.Sequence"})

    assert fdr_column == "Global.Q.Value"
    assert set(frame.columns) == {"Global.Q.Value", "Protein.Ids", "Stripped.Sequence"}


def test_report_loader_rejects_missing_required_column(tmp_path: Path) -> None:
    report = tmp_path / "report.parquet"
    _write_report(report, **{"Q.Value": [0.01], "Protein.Ids": ["alphanovo_1"]})

    with pytest.raises(ValueError, match=r"Stripped\.Sequence"):
        read_diann_report(report, {"Protein.Ids", "Stripped.Sequence"})


def test_read_accepted_report_applies_enabled_cutoffs_and_drops_decoys(tmp_path):
    path = tmp_path / "report.parquet"
    _write_report(
        path,
        Run=["threshold", "duplicate", "high_pep", "short"],
        **{"Stripped.Sequence": ["PEPTIDEK", "PEPTIDEK", "PEPTIDEK", "AA"]},
        **{"Q.Value": [0.01] * 4},
        PEP=[0.01, 0.01, 0.02, 0.0],
        Decoy=[0, 1, 0, 0],
    )
    policy = DIAReportPolicy(global_q_value_max=None, pep_value_max=0.01, min_peptide_length=8)
    assert read_accepted_report(path, policy, ["Run"]).Run.tolist() == ["threshold"]


def test_read_accepted_report_rejects_a_report_without_decoy_labels(tmp_path):
    path = tmp_path / "report.parquet"
    _write_report(path, Run=["target"], **{"Stripped.Sequence": ["PEPTIDEK"]}, **{"Q.Value": [0.01]}, PEP=[0.01])
    policy = DIAReportPolicy(global_q_value_max=None, pep_value_max=0.01, min_peptide_length=8)
    with pytest.raises(ValueError, match="Decoy"):
        read_accepted_report(path, policy, ["Run"])
