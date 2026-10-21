"""Paired correctness counts retain score gates and reference denominators."""

import json

import pandas as pd
import pytest

from experiments.benchmark.isolation_window.transitions import (
    COHORTS,
    correctness_transitions,
    export_transitions,
    validate_effects,
)


@pytest.fixture
def spectra():
    return pd.DataFrame(
        [
            {
                "dataset": cohort,
                "spec_idx": index,
                "ppm_score": ppm_score,
                "window_score": window_score,
                "ppm_emitted": ppm_emitted,
                "window_emitted": window_emitted,
                "ppm_correct": ppm_correct,
                "window_correct": window_correct,
            }
            for cohort in COHORTS
            for index, (ppm_score, window_score, ppm_emitted, window_emitted, ppm_correct, window_correct) in enumerate(
                [
                    (0.8, 0.8, True, True, True, True),
                    (-0.2, -0.2, True, True, False, True),
                    (0.5, 0.5, True, True, True, False),
                    (float("nan"), float("nan"), False, False, False, False),
                ]
            )
        ]
    )


@pytest.fixture
def completed_analysis(tmp_path, spectra):
    root = tmp_path / "analysis"
    root.mkdir()
    spectra.to_csv(root / "paired_spectra.csv", index=False)
    pd.DataFrame(
        [
            {
                "dataset": cohort,
                "operating_point": point,
                "metric": metric,
                "n_spectra": 4,
                "delta_pp": -25.0 if point == "score_ge_zero" and metric == "recall" else 0.0,
                "lower_pp": -50.0,
                "upper_pp": 50.0,
                "status": "estimable",
                "undefined_replicates": 0,
            }
            for cohort in COHORTS
            for point in ("score_ge_zero", "all_emitted")
            for metric in ("precision", "recall")
        ]
    ).to_csv(root / "differences.csv", index=False)
    return root


def test_native_negative_scores_are_retained_only_at_all_emitted_point(spectra):
    counts = correctness_transitions(spectra).set_index(["dataset", "operating_point"])

    assert counts.n_spectra.eq(4).all()
    assert counts.loc[
        (COHORTS[0], "all_emitted"), ["both_correct", "window_gain", "window_loss", "neither_correct"]
    ].tolist() == [1, 1, 1, 1]
    assert counts.loc[
        (COHORTS[0], "score_ge_zero"), ["both_correct", "window_gain", "window_loss", "neither_correct"]
    ].tolist() == [1, 0, 1, 2]


@pytest.mark.parametrize("invalid", ["duplicate_spectrum", "correct_nonemission", "nonfinite_emission"])
def test_invalid_source_pairing_or_prediction_flags_fail(spectra, invalid):
    if invalid == "duplicate_spectrum":
        spectra.loc[1, "spec_idx"] = 0
    elif invalid == "correct_nonemission":
        spectra.loc[3, "window_correct"] = True
    else:
        spectra.loc[0, "window_score"] = float("nan")
    with pytest.raises(ValueError):
        correctness_transitions(spectra)


def test_export_reads_configured_analysis_tables(completed_analysis, tmp_path):
    output = tmp_path / "paired_effects"
    exported = export_transitions(completed_analysis, output)

    pd.testing.assert_frame_equal(pd.read_csv(output / "correctness_transitions.csv"), exported)
    receipt = json.loads((output / "source.json").read_text())
    assert receipt["inputs"]["paired_spectra.csv"] == str((completed_analysis / "paired_spectra.csv").resolve())
    assert not list(output.glob("*.png"))


def test_editing_configured_source_in_place_does_not_require_new_receipts(completed_analysis, tmp_path):
    path = completed_analysis / "paired_spectra.csv"
    path.write_text(path.read_text() + "\n")
    output = tmp_path / "paired_effects"

    result = export_transitions(completed_analysis, output)
    assert len(result) == len(COHORTS) * 2


def test_saved_recall_difference_must_equal_net_correctness_gain(completed_analysis, spectra):
    differences = pd.read_csv(completed_analysis / "differences.csv")
    differences.loc[differences.metric.eq("recall").idxmax(), "delta_pp"] = 25.0

    with pytest.raises(ValueError, match="recall effect disagrees"):
        validate_effects(differences, correctness_transitions(spectra))
