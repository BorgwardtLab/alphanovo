"""Tests for reusable Peptide-PRISM input conversion."""

import json
from pathlib import Path

import pandas as pd
import pytest

from alphanovo.peptide_prism.conversion import (
    CohortConversionOptions,
    PeaksConversionOptions,
    convert_cohort,
    find_prediction_files,
)


def _write_predictions(path: Path, scores: list[float], peptides: list[str]) -> None:
    pd.DataFrame(
        {
            "score": scores,
            "spec_idx": range(len(scores)),
            "peptide_prediction_detokenized_unmodified": peptides,
        }
    ).to_csv(path, index=False)


def test_convert_cohort_uses_explicit_paths_and_one_shared_calibration(tmp_path: Path) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    _write_predictions(predictions_dir / "run_b_predictions.csv", [0.75, 1.0], ["PEPTIDEC", "TOO_LONG_PEPTIDE"])
    _write_predictions(predictions_dir / "run_a_predictions.csv", [0.0, 0.25], ["PEPTIDEA", "PEPTIDEB"])
    _write_predictions(predictions_dir / "confidence_summary_predictions.csv", [100.0], ["IGNOREDX"])

    output_dir = tmp_path / "converted"
    manifest, calibration = convert_cohort(
        predictions_dir=predictions_dir,
        output_dir=output_dir,
        options=CohortConversionOptions(
            cohort="example_cohort",
            p_low=0.0,
            p_high=100.0,
            peaks=PeaksConversionOptions(min_length=8, max_length=8),
        ),
    )

    assert manifest["cohort"].tolist() == ["example_cohort", "example_cohort"]
    assert [Path(path).name for path in manifest["peaks_csv"]] == [
        "run_a_predictions.peaks.csv",
        "run_b_predictions.peaks.csv",
    ]
    assert calibration == {"lo": 0.0, "hi": 1.0, "min_len": 8, "max_len": 8}
    assert json.loads((output_dir / "calibration.json").read_text()) == calibration
    assert pd.read_csv(output_dir / "run_a_predictions.peaks.csv")["ALC (%)"].tolist() == [0, 25]
    assert pd.read_csv(output_dir / "run_b_predictions.peaks.csv")["Peptide"].tolist() == ["PEPTIDEC"]


def test_find_prediction_files_rejects_an_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"No \*_predictions.csv"):
        find_prediction_files(tmp_path)
