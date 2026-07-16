import json
import os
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
from scripts import dia_compare as dia_compare_script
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


def test_assert_exact_table_rejects_dtype_mismatch(tmp_path: Path) -> None:
    reference = tmp_path / "reference.parquet"
    candidate = tmp_path / "candidate.parquet"
    pd.DataFrame({"value": pd.Series([1], dtype="int64")}).to_parquet(reference)
    pd.DataFrame({"value": pd.Series([1.0], dtype="float64")}).to_parquet(candidate)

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


def test_compare_prediction_directories_checks_inventory_before_shared_contents(tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    pd.DataFrame({"spec_idx": [1]}).to_csv(reference / "shared.csv", index=False)
    pd.DataFrame({"spec_idx": [2]}).to_csv(candidate / "shared.csv", index=False)
    pd.DataFrame({"spec_idx": [1]}).to_csv(reference / "reference_only.csv", index=False)
    pd.DataFrame({"spec_idx": [1]}).to_csv(candidate / "candidate_only.csv", index=False)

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
        "finite_count": 2,
        "nan_count": 0,
        "positive_infinity_count": 0,
        "negative_infinity_count": 0,
        "minimum": -2.0,
        "maximum": 3.0,
        "mean": 0.5,
        "mean_absolute": 2.5,
        "maximum_absolute": 3.0,
    }


def test_compare_historical_reports_does_not_wrap_unsigned_differences(tmp_path: Path) -> None:
    reference = tmp_path / "reference.parquet"
    candidate = tmp_path / "candidate.parquet"
    columns = {
        "Run": ["r1"],
        "Precursor.Id": ["a"],
        "Stripped.Sequence": ["AAA"],
        "Protein.Ids": ["ref"],
        "Q.Value": [0.001],
    }
    pd.DataFrame({**columns, "Quantity": pd.Series([20], dtype="uint64")}).to_parquet(reference)
    pd.DataFrame({**columns, "Quantity": pd.Series([18], dtype="uint64")}).to_parquet(candidate)

    result = compare_historical_reports(reference, candidate)

    assert result["numeric_differences"]["Quantity"]["minimum"] == -2.0


def test_compare_historical_reports_counts_nonfinite_differences(tmp_path: Path) -> None:
    reference = tmp_path / "reference.parquet"
    candidate = tmp_path / "candidate.parquet"
    columns = {
        "Run": ["r1", "r1", "r1"],
        "Precursor.Id": ["a", "b", "c"],
        "Stripped.Sequence": ["AAA", "BBB", "CCC"],
        "Protein.Ids": ["ref", "ref", "ref"],
        "Q.Value": [0.001, 0.001, 0.001],
    }
    pd.DataFrame({**columns, "Quantity": [0.0, 0.0, 0.0]}).to_parquet(reference)
    pd.DataFrame({**columns, "Quantity": [float("nan"), float("inf"), -float("inf")]}).to_parquet(candidate)

    result = compare_historical_reports(reference, candidate)

    assert result["numeric_differences"]["Quantity"] == {
        "count": 3,
        "finite_count": 0,
        "nan_count": 1,
        "positive_infinity_count": 1,
        "negative_infinity_count": 1,
        "minimum": None,
        "maximum": None,
        "mean": None,
        "mean_absolute": None,
        "maximum_absolute": None,
    }
    json.dumps(result, allow_nan=False)


def test_compare_historical_reports_treats_paired_missing_assignments_as_equal(tmp_path: Path) -> None:
    reference = tmp_path / "reference.parquet"
    candidate = tmp_path / "candidate.parquet"
    columns = {
        "Run": ["r1"],
        "Precursor.Id": ["a"],
        "Stripped.Sequence": [None],
        "Protein.Ids": ["ref"],
        "Q.Value": [0.001],
    }
    pd.DataFrame(columns).to_parquet(reference)
    pd.DataFrame(columns).to_parquet(candidate)

    result = compare_historical_reports(reference, candidate)

    assert result["shared_rows"]["changed_assignments"] == []


def test_compare_historical_reports_skips_nonunique_shared_keys(tmp_path: Path) -> None:
    reference = tmp_path / "reference.parquet"
    candidate = tmp_path / "candidate.parquet"
    columns = {
        "Run": ["r1", "r1"],
        "Precursor.Id": ["a", "a"],
        "Stripped.Sequence": ["AAA", "BBB"],
        "Protein.Ids": ["ref", "ref"],
        "Q.Value": [0.001, 0.001],
        "Quantity": [10.0, 20.0],
    }
    pd.DataFrame(columns).to_parquet(reference)
    pd.DataFrame(columns).to_parquet(candidate)

    result = compare_historical_reports(reference, candidate)

    assert result["shared_rows"] == {
        "key_columns": ["Run", "Precursor.Id"],
        "keys_unique": False,
        "count": 0,
        "changed_assignments": [],
    }
    assert result["numeric_differences"] == {}


def test_json_writer_rejects_nonstandard_nan(tmp_path: Path) -> None:
    output = tmp_path / "report.json"

    with pytest.raises(ValueError, match="Out of range float values"):
        dia_compare_script._write_json(output, {"value": float("nan")})

    assert not output.exists()
    assert list(tmp_path.glob(".report.json.*.tmp")) == []


def test_json_writer_does_not_clobber_racing_destination(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    reference = tmp_path / "reference.csv"
    candidate = tmp_path / "candidate.csv"
    output = tmp_path / "exact.json"
    pd.DataFrame({"spec_idx": [1]}).to_csv(reference, index=False)
    pd.DataFrame({"spec_idx": [1]}).to_csv(candidate, index=False)
    real_link = os.link

    def create_destination_then_link(source: Path, destination: Path) -> None:
        destination.write_text("racer", encoding="utf-8")
        real_link(source, destination)

    monkeypatch.setattr(
        dia_compare_script,
        "link",
        create_destination_then_link,
        raising=False,
    )

    result = CliRunner().invoke(
        app,
        ["exact", str(reference), str(candidate), "--output", str(output)],
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, FileExistsError)
    assert output.read_text(encoding="utf-8") == "racer"
    assert list(tmp_path.glob(".exact.json.*.tmp")) == []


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


def test_summarize_diann_report_requires_fdr_column(tmp_path: Path) -> None:
    report = tmp_path / "report.parquet"
    pd.DataFrame(
        {
            "Run": ["r1"],
            "Stripped.Sequence": ["AAA"],
            "Protein.Ids": ["ref"],
        }
    ).to_parquet(report)

    with pytest.raises(ValueError, match=r"Q\.Value.*Global\.Q\.Value"):
        summarize_diann_report(report)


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


def test_historical_cli_writes_report_and_refuses_existing_output(tmp_path: Path) -> None:
    reference = tmp_path / "reference.parquet"
    candidate = tmp_path / "candidate.parquet"
    output = tmp_path / "historical.json"
    frame = pd.DataFrame(
        {
            "Run": ["r1"],
            "Precursor.Id": ["a"],
            "Stripped.Sequence": ["AAA"],
            "Protein.Ids": ["ref"],
            "Q.Value": [0.001],
        }
    )
    frame.to_parquet(reference)
    frame.to_parquet(candidate)
    runner = CliRunner()

    result = runner.invoke(app, ["historical", str(reference), str(candidate), str(output)])

    assert result.exit_code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["comparison"] == "descriptive_cross_version"
    assert report["peptides"]["shared"] == ["AAA"]

    repeated = runner.invoke(app, ["historical", str(reference), str(candidate), str(output)])
    assert repeated.exit_code == 1
    assert isinstance(repeated.exception, FileExistsError)
