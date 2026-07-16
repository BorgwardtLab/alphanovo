import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.cli.dia_compare import (
    assert_exact_table,
    compare_historical_reports,
    compare_prediction_directories,
    summarize_diann_report,
)
from scripts.dia_compare import app


def test_assert_exact_table_ignores_row_order(tmp_path: Path) -> None:
    reference = tmp_path / "reference.csv"
    candidate = tmp_path / "candidate.csv"
    pd.DataFrame({"spec_idx": [2, 1], "sequence": ["B", "A"], "score": [0.2, 0.1]}).to_csv(
        reference,
        index=False,
    )
    pd.DataFrame({"score": [0.1, 0.2], "sequence": ["A", "B"], "spec_idx": [1, 2]}).to_csv(
        candidate,
        index=False,
    )

    assert_exact_table(reference, candidate)


def test_assert_exact_table_rejects_changed_float(tmp_path: Path) -> None:
    reference = tmp_path / "reference.parquet"
    candidate = tmp_path / "candidate.parquet"
    pd.DataFrame({"Run": ["r"], "Precursor.Id": ["p"], "Q.Value": [0.001]}).to_parquet(reference)
    pd.DataFrame({"Run": ["r"], "Precursor.Id": ["p"], "Q.Value": [0.0010001]}).to_parquet(candidate)

    with pytest.raises(AssertionError):
        assert_exact_table(reference, candidate)


def test_compare_prediction_directories_reports_relative_csv_inventory(tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    for directory in (reference, candidate):
        (directory / "nested").mkdir(parents=True)
        pd.DataFrame({"spec_idx": [1]}).to_csv(directory / "a.csv", index=False)
        pd.DataFrame({"spec_idx": [2]}).to_csv(directory / "nested" / "b.csv", index=False)
        (directory / "ignored.txt").write_text("not a prediction table", encoding="utf-8")

    result = compare_prediction_directories(reference, candidate)

    assert result == {
        "reference_file_count": 2,
        "candidate_file_count": 2,
        "files": ["a.csv", "nested/b.csv"],
    }


def test_compare_prediction_directories_rejects_inventory_difference(tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    pd.DataFrame({"spec_idx": [1]}).to_csv(reference / "a.csv", index=False)
    pd.DataFrame({"spec_idx": [1]}).to_csv(candidate / "b.csv", index=False)

    with pytest.raises(AssertionError, match="CSV inventories differ"):
        compare_prediction_directories(reference, candidate)


def test_compare_historical_reports_counts_peptides_and_alphanovo(tmp_path: Path) -> None:
    reference = tmp_path / "reference.parquet"
    candidate = tmp_path / "candidate.parquet"
    pd.DataFrame(
        {
            "Run": ["r1", "r1", "r2"],
            "Precursor.Id": ["a", "b", "c"],
            "Stripped.Sequence": ["AAA", "BBB", "CCC"],
            "Protein.Ids": ["ref", "alphanovo_1", "ref"],
            "Q.Value": [0.001, 0.005, 0.02],
        }
    ).to_parquet(reference)
    pd.DataFrame(
        {
            "Run": ["r1", "r2"],
            "Precursor.Id": ["a", "d"],
            "Stripped.Sequence": ["AAA", "DDD"],
            "Protein.Ids": ["ref", "alphanovo_2"],
            "Global.Q.Value": [0.001, 0.002],
        }
    ).to_parquet(candidate)

    result = compare_historical_reports(reference, candidate)

    assert result["reference"]["accepted_rows"] == 2
    assert result["reference"]["unique_peptides"] == 2
    assert result["reference"]["alphanovo_peptides"] == 1
    assert result["reference"]["per_run_counts"] == {"r1": 2}
    assert result["candidate"]["accepted_rows"] == 2
    assert result["candidate"]["per_run_counts"] == {"r1": 1, "r2": 1}
    assert result["peptides"]["intersection"] == 1
    assert result["peptides"]["shared"] == ["AAA"]
    assert result["peptides"]["reference_only"] == ["BBB"]
    assert result["peptides"]["candidate_only"] == ["DDD"]
    assert result["alphanovo_peptides"] == {
        "intersection": 0,
        "shared": [],
        "reference_only": ["BBB"],
        "candidate_only": ["DDD"],
    }
    assert result["schema"]["added"] == ["Global.Q.Value"]
    assert result["schema"]["removed"] == ["Q.Value"]


def test_compare_historical_reports_summarizes_unique_shared_rows(tmp_path: Path) -> None:
    reference = tmp_path / "reference.tsv"
    candidate = tmp_path / "candidate.tsv"
    pd.DataFrame(
        {
            "Run": ["r1", "r1"],
            "Precursor.Id": ["a", "b"],
            "Stripped.Sequence": ["AAA", "BBB"],
            "Protein.Ids": ["ref", "ref"],
            "Q.Value": [0.001, 0.002],
            "Quantity": [10.0, 20.0],
        }
    ).to_csv(reference, sep="\t", index=False)
    pd.DataFrame(
        {
            "Run": ["r1", "r1"],
            "Precursor.Id": ["a", "b"],
            "Stripped.Sequence": ["AAA", "CHANGED"],
            "Protein.Ids": ["ref", "ref"],
            "Q.Value": [0.0015, 0.002],
            "Quantity": [13.0, 18.0],
        }
    ).to_csv(candidate, sep="\t", index=False)

    result = compare_historical_reports(reference, candidate)

    assert result["shared_rows"] == {
        "key_columns": ["Run", "Precursor.Id"],
        "keys_unique": True,
        "count": 2,
        "changed_assignments": [
            {
                "Run": "r1",
                "Precursor.Id": "b",
                "reference": "BBB",
                "candidate": "CHANGED",
            }
        ],
    }
    assert result["numeric_differences"]["Quantity"] == {
        "count": 2,
        "minimum": -2.0,
        "maximum": 3.0,
        "mean": 0.5,
        "mean_absolute": 2.5,
        "maximum_absolute": 3.0,
    }


def test_summarize_diann_report_prefers_q_value_and_requires_columns(tmp_path: Path) -> None:
    report = tmp_path / "report.parquet"
    pd.DataFrame(
        {
            "Run": ["r1", "r2"],
            "Stripped.Sequence": ["AAA", "BBB"],
            "Protein.Ids": ["ref", "ref"],
            "Q.Value": [0.02, 0.001],
            "Global.Q.Value": [0.001, 0.02],
        }
    ).to_parquet(report)

    summary = summarize_diann_report(report)

    assert summary.accepted_rows == 1
    assert summary.peptide_set == frozenset({"BBB"})

    missing = tmp_path / "missing.tsv"
    pd.DataFrame({"Run": ["r1"], "Q.Value": [0.001]}).to_csv(missing, sep="\t", index=False)
    with pytest.raises(ValueError, match=r"Stripped\.Sequence.*Protein\.Ids"):
        summarize_diann_report(missing)


def test_exact_cli_writes_report_and_refuses_existing_output(tmp_path: Path) -> None:
    reference = tmp_path / "reference.csv"
    candidate = tmp_path / "candidate.csv"
    output = tmp_path / "exact.json"
    frame = pd.DataFrame({"spec_idx": [1], "score": [0.5]})
    frame.to_csv(reference, index=False)
    frame.to_csv(candidate, index=False)
    runner = CliRunner()

    result = runner.invoke(app, ["exact", str(reference), str(candidate), "--output", str(output)])

    assert result.exit_code == 0
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "candidate": str(candidate),
        "exact": True,
        "reference": str(reference),
    }
    assert list(tmp_path.glob(".exact.json.*.tmp")) == []

    repeated = runner.invoke(app, ["exact", str(reference), str(candidate), "--output", str(output)])
    assert repeated.exit_code == 1
    assert isinstance(repeated.exception, FileExistsError)
