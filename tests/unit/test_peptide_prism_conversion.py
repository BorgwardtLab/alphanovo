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


def test_convert_cohort_calibrates_each_file_independently(tmp_path: Path) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    _write_predictions(
        predictions_dir / "run_b_predictions.csv",
        [10.0, 20.0, 40.0, 80.0],
        ["PEPTIDED", "PEPTIDEE", "PEPTIDEF", "TOO_LONG_PEPTIDE"],
    )
    _write_predictions(
        predictions_dir / "run_a_predictions.csv",
        [0.0, 0.2, 0.6, 1.0],
        ["SHORT", "PEPTIDEA", "PEPTIDEB", "PEPTIDEC"],
    )
    _write_predictions(predictions_dir / "confidence_summary_predictions.csv", [100.0], ["IGNOREDX"])

    output_dir = tmp_path / "converted"
    manifest, calibration = convert_cohort(
        predictions_dir=predictions_dir,
        output_dir=output_dir,
        options=CohortConversionOptions(
            cohort="example_cohort",
            p_low=25.0,
            p_high=75.0,
            peaks=PeaksConversionOptions(min_length=8, max_length=8),
        ),
    )

    assert manifest["cohort"].tolist() == ["example_cohort", "example_cohort"]
    assert [Path(path).name for path in manifest["peaks_csv"]] == [
        "run_a_predictions.peaks.csv",
        "run_b_predictions.peaks.csv",
    ]
    assert calibration["files"]["run_a_predictions.csv"] == pytest.approx({"lo": 0.15, "hi": 0.7})
    assert calibration["files"]["run_b_predictions.csv"] == pytest.approx({"lo": 17.5, "hi": 50.0})
    assert calibration["min_len"] == 8
    assert calibration["max_len"] == 8
    assert json.loads((output_dir / "calibration.json").read_text()) == calibration

    run_a = pd.read_csv(output_dir / "run_a_predictions.peaks.csv")
    assert run_a["Peptide"].tolist() == ["PEPTIDEA", "PEPTIDEB", "PEPTIDEC"]
    assert run_a["ALC (%)"].tolist() == [9, 82, 100]
    run_b = pd.read_csv(output_dir / "run_b_predictions.peaks.csv")
    assert run_b["Peptide"].tolist() == ["PEPTIDED", "PEPTIDEE", "PEPTIDEF"]
    assert run_b["ALC (%)"].tolist() == [0, 8, 69]


def test_convert_cohort_does_not_mutate_output_before_score_preflight_passes(tmp_path: Path) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    _write_predictions(
        predictions_dir / "run_a_predictions.csv",
        [0.1, 0.2],
        ["PEPTIDEA", "PEPTIDEB"],
    )
    _write_predictions(
        predictions_dir / "run_b_predictions.csv",
        [0.3, float("inf")],
        ["PEPTIDEC", "PEPTIDED"],
    )
    output_dir = tmp_path / "converted"
    output_dir.mkdir()
    marker = output_dir / "marker.txt"
    marker.write_text("keep me")
    contents_before = {path.name: path.read_bytes() for path in output_dir.iterdir()}

    with pytest.raises(ValueError, match=r"score has 1 non-finite value"):
        convert_cohort(
            predictions_dir=predictions_dir,
            output_dir=output_dir,
            options=CohortConversionOptions(
                cohort="example_cohort",
                p_low=25.0,
                p_high=75.0,
                peaks=PeaksConversionOptions(min_length=8, max_length=8),
            ),
        )

    assert {path.name: path.read_bytes() for path in output_dir.iterdir()} == contents_before


def test_find_prediction_files_rejects_an_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"No \*_predictions.csv"):
        find_prediction_files(tmp_path)
