"""Tests for the package-level Peptide-PRISM CLI."""

import json
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from alphanovo.cli.peptide_prism import app


def test_convert_cohort_cli_requires_and_uses_instance_values(tmp_path: Path) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    pd.DataFrame(
        {
            "score": [0.0, 1.0],
            "spec_idx": [10, 11],
            "peptide_prediction_detokenized_unmodified": ["PEPTIDEA", "PEPTIDEB"],
        }
    ).to_csv(predictions_dir / "run_predictions.csv", index=False)
    output_dir = tmp_path / "peaks"

    result = CliRunner().invoke(
        app,
        [
            "convert-cohort",
            "--predictions-dir",
            str(predictions_dir),
            "--output-dir",
            str(output_dir),
            "--cohort",
            "test_cohort",
            "--min-length",
            "8",
            "--max-length",
            "8",
            "--p-low",
            "0",
            "--p-high",
            "100",
        ],
    )

    assert result.exit_code == 0, result.output
    manifest = pd.read_csv(output_dir / "manifest.tsv", sep="\t")
    assert manifest["cohort"].tolist() == ["test_cohort"]
    assert json.loads((output_dir / "calibration.json").read_text()) == {
        "files": {"run_predictions.csv": {"lo": 0.0, "hi": 1.0}},
        "min_len": 8,
        "max_len": 8,
    }


def test_aggregate_cli_uses_the_supplied_annotation_priority(tmp_path: Path) -> None:
    prism_output = tmp_path / "prism"
    prism_output.mkdir()
    pd.DataFrame(
        {
            "Sequence": ["SHARED", "SHARED", "UTR_ONLY"],
            "Annotation": ["UTR5", "CDS", "UTR5"],
            "Decoy": ["T", "T", "T"],
            "Q": [0.001, 0.002, 0.003],
        }
    ).to_csv(prism_output / "run.pep.csv.gz", index=False)
    output_tsv = tmp_path / "counts.tsv"

    result = CliRunner().invoke(
        app,
        [
            "aggregate",
            "--prism-output",
            str(prism_output),
            "--output-tsv",
            str(output_tsv),
            "--annotation-priority",
            "CDS,UTR5",
            "--q",
            "0.01",
        ],
    )

    assert result.exit_code == 0, result.output
    counts = pd.read_csv(output_tsv, sep="\t")
    assert dict(zip(counts["annotation"], counts["n_peptides"], strict=True)) == {"CDS": 1, "UTR5": 1}
