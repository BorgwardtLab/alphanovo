from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.utils.dia_report import read_diann_report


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
