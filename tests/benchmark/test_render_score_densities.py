"""Score density tables pair both rankings of the same predictions and count them per acquisition."""

import pandas as pd
import pytest

from experiments.benchmark.compositing import render_score_densities as densities
from experiments.benchmark.compositing.figure_data import DATASET
from experiments.benchmark.gallery_figures import RegimeColumn

COLUMNS = (RegimeColumn("Tryptic", ("a_first",)),)
MODELS = {"before": "Native", "after": "Head"}


@pytest.fixture
def psms():
    """Twenty PSMs of two acquisitions; only the first acquisition holds correct predictions."""
    return pd.DataFrame(
        {
            "species": "a_first",
            "source_file": ["run_1"] * 10 + ["run_2"] * 10,
            "is_correct": [True] * 8 + [False, True] + [False] * 10,
            "before": [0.9] * 10 + [0.8] * 9 + [-1.0],
            "after": [1.0] * 8 + [0.9] * 2 + [0.9] * 3 + [0.1] * 7,
        }
    )


@pytest.fixture
def write_ranking(tmp_path):
    def write(model: str, scores: dict[int, float], sequences: dict[int, str | None]) -> None:
        pd.DataFrame(
            {
                "species": "a_first",
                "source_file": "run_1",
                "source_input_position": list(scores),
                "sequence": [sequences[position] for position in scores],
                "is_correct": [position == 0 for position in scores],
                "score": list(scores.values()),
            }
        ).to_csv(tmp_path / f"{model}_{DATASET}.csv", index=False)

    return write


def test_paired_psms_joins_both_scores_of_each_prediction(tmp_path, write_ranking):
    sequences = {0: "PEPTIDE", 1: "PEPTIDER", 2: None}
    write_ranking("Native", {0: 0.9, 1: 0.8, 2: 0.7}, sequences)
    write_ranking("Head", {2: 0.2, 0: 0.99, 1: 0.01}, sequences)

    paired = densities.paired_psms(tmp_path, "Native", "Head")

    assert paired[["is_correct", "before", "after"]].to_numpy().tolist() == [
        [True, 0.9, 0.99],
        [False, 0.8, 0.01],
        [False, 0.7, 0.2],
    ]


@pytest.mark.parametrize(
    ("head_scores", "head_sequences", "message"),
    [
        ({0: 0.99, 1: 0.01, 2: 0.2}, {0: "PEPTIDE", 1: "PEPTIDEK", 2: None}, "different predictions"),
        ({0: 0.99, 1: 0.01, 3: 0.2}, {0: "PEPTIDE", 1: "PEPTIDER", 3: None}, "same reference PSMs"),
    ],
)
def test_paired_psms_rejects_rankings_of_other_predictions(
    tmp_path, write_ranking, head_scores, head_sequences, message
):
    write_ranking("Native", {0: 0.9, 1: 0.8, 2: 0.7}, {0: "PEPTIDE", 1: "PEPTIDER", 2: None})
    write_ranking("Head", head_scores, head_sequences)

    with pytest.raises(ValueError, match=message):
        densities.paired_psms(tmp_path, "Native", "Head")


def test_measure_accepts_each_acquisition_at_its_own_cutoff(psms):
    measured = densities.measure(psms, COLUMNS, MODELS).set_index("ranking")

    # One cutoff over both acquisitions would be 0.9 and accept the three 0.9 of run_2 as well.
    assert measured.loc["after", "accepted_at_5_percent_predicted_error"] == 10
    assert measured.loc["after", "incorrect_at_5_percent_predicted_error"] == 1
    assert measured.loc["before", "accepted_at_5_percent_predicted_error"] == 0
    assert measured.loc["after", ["reference_psms", "correct", "incorrect", "acquisitions"]].tolist() == [20, 9, 11, 2]
    assert measured.loc["before", ["median_score_correct", "median_score_incorrect"]].tolist() == [0.9, 0.8]
    assert measured["area_under_curve"].tolist() == pytest.approx([10.5 / 11, 97 / 99])


def test_calibration_bins_are_equal_width_with_intervals_from_resampled_psms(psms):
    bins = densities.calibration_bins(psms, COLUMNS, MODELS, densities.CALIBRATION_EDGES).set_index(["ranking", "bin"])

    # The score below 0 enters the first bin as 0, as in the histograms; a score of 1 enters the last bin.
    assert bins.loc["before", "psms"].to_dict() == {0: 1, 8: 9, 9: 10}
    assert bins.loc["before", "mean_score"].tolist() == pytest.approx([0.0, 0.8, 0.9])
    assert bins.loc["before", "correct_share"].tolist() == [0.0, 0.0, 0.9]
    assert bins.loc["after", "psms"].to_dict() == {1: 7, 9: 13}
    assert bins.loc["after", "correct_share"].tolist() == pytest.approx([0.0, 9 / 13])
    # Bins of one outcome have no interval width; the mixed bins vary with the resampled PSMs.
    assert bins.loc[("before", 8), ["correct_share_low", "correct_share_high"]].tolist() == [0.0, 0.0]
    for ranking in MODELS:
        low, share, high = bins.loc[(ranking, 9), ["correct_share_low", "correct_share", "correct_share_high"]]
        assert low < share < high


def test_calibration_bins_leave_out_psms_outside_the_edges(psms):
    zoom = densities.calibration_bins(psms, COLUMNS, MODELS, densities.ZOOM_EDGES).set_index(["ranking", "left"])

    # Of the "after" scores only the 0.9 and the 1.0 lie from 0.9; the seven 0.1 are left out.
    assert zoom.loc["after", "psms"].to_dict() == {0.9: 5, 0.99: 8}
    assert zoom.loc["after", "correct_share"].tolist() == [0.2, 1.0]
    assert zoom.loc["before", "psms"].to_dict() == {0.9: 10}
