import numpy as np
import pandas as pd
import pytest

from experiments.aa_score_fragment_evidence.figure_helpers import (
    calibration_bins,
    confident_mistakes,
    error_reliability,
    histogram_intervals,
    lowest_scores_wrong,
    precision_retained,
    reliability,
    support_class,
    within_group_spearman,
)
from experiments.aa_score_fragment_evidence.figures import (
    example_candidate,
    flank_intensity,
    flanking_predicted_intensity,
    predicted_site_intensity,
    relative_position_bin,
    residue_letter,
)


@pytest.fixture
def flanks() -> pd.DataFrame:
    """Interior residues with both, one or no covered site, and terminal residues with one site."""
    left = [0.2, 0.0, 0.0, np.nan, 0.0, np.nan]
    right = [0.1, 0.3, 0.0, 0.3, np.nan, np.nan]
    return pd.DataFrame(
        {
            "site_left_intensity": left,
            "site_right_intensity": right,
            "site_left_intensity_by": [0.0] * 6,
            "site_right_intensity_by": [0.0] * 6,
        }
    )


def test_support_class_counts_covered_sites_among_the_sites_a_residue_has(flanks: pd.DataFrame) -> None:
    assert support_class(flanks, "all").tolist() == ["2 of 2", "1 of 2", "0 of 2", "1 of 1", "0 of 1", np.nan]
    assert support_class(flanks, "by").tolist()[:3] == ["0 of 2"] * 3


@pytest.mark.parametrize(("flank", "expected"), [("weaker", [0.1, 0.0, 0.0]), ("sum", [0.3, 0.3, 0.0])])
def test_flank_intensity_is_defined_for_interior_residues_only(
    flanks: pd.DataFrame, flank: str, expected: list[float]
) -> None:
    intensity = flank_intensity(flanks, "all", flank)
    np.testing.assert_allclose(intensity[:3], expected)
    assert intensity[3:].isna().all()


def test_lowest_scores_wrong_against_drawing_residues_at_random() -> None:
    residues = pd.DataFrame(
        {
            "source_file": ["a"] * 4 + ["b"] * 3,
            "spec_idx": [0] * 7,
            "beam_rank": [0] * 7,
            "aa_score": [0.9, 0.1, 0.8, 0.7, 0.2, 0.9, 0.5],
            "residue_correct": [True, False, True, True, True, False, True],
        }
    )
    lowest = lowest_scores_wrong(residues, "aa_score", 1)
    assert lowest["observed"].tolist() == [True, False]
    np.testing.assert_allclose(lowest["random"], [1 / 4, 1 / 3])
    lowest_three = lowest_scores_wrong(residues, "aa_score", 3)
    assert lowest_three["observed"].tolist() == [True, True]
    np.testing.assert_allclose(lowest_three["random"], [1 - 3 / 4 * 2 / 3 * 1 / 2, 1.0])


def test_reliability_puts_a_score_of_one_in_the_last_bin() -> None:
    table = reliability(np.array([0.05, 0.15, 0.95, 1.0]), np.array([False, True, True, True]))
    assert table.index.tolist() == [0, 1, 9]
    assert table["observed"].tolist() == [0.0, 1.0, 1.0]
    assert table["n"].tolist() == [1, 1, 2]


def test_calibration_bins_resample_whole_spectra_within_each_stratum() -> None:
    # Stratum a holds one spectrum, so every resample returns it and its bin has no interval width. Stratum b
    # holds one spectrum of right and one of wrong residues in the upper bin. The middle bin is empty and dropped.
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.8, 0.9, 0.9])
    correct = np.array([False, True, False, False, True, True, False, False])
    spectrum = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    stratum = np.array(["a"] * 4 + ["b"] * 4)
    table = calibration_bins(scores, correct, spectrum, stratum, np.array([0.0, 0.5, 0.7, 1.0]), resamples=200)
    assert table["left"].tolist() == [0.0, 0.7]
    assert table["residues"].tolist() == [4, 4]
    np.testing.assert_allclose(table["mean_score"], [0.25, 0.85])
    assert table["correct_share"].tolist() == [0.25, 0.5]
    assert table.loc[0, ["low", "high"]].tolist() == [0.25, 0.25]
    assert table.loc[1, ["low", "high"]].tolist() == [0.0, 1.0]
    # Edges from 0.7 leave the lower residues out and keep the upper bin's counts and interval.
    upper = calibration_bins(scores, correct, spectrum, stratum, np.array([0.7, 1.0]), resamples=200)
    assert upper[["left", "residues", "correct_share", "low", "high"]].to_numpy().tolist() == [[0.7, 4, 0.5, 0.0, 1.0]]


def test_histogram_intervals_count_residues_per_bin_and_vary_only_with_the_resampled_spectra() -> None:
    # Stratum a holds one spectrum with all residues of the lower bin; stratum b two spectra of the upper bin,
    # one with a right and one with two wrong residues, and a score of 1 in the last bin.
    scores = np.array([0.1, 0.2, 0.6, 1.0, 1.0])
    correct = np.array([True, False, True, False, False])
    spectrum = np.array([0, 0, 1, 2, 2])
    stratum = np.array(["a", "a", "b", "b", "b"])
    table = histogram_intervals(scores, correct, spectrum, stratum, np.array([0.0, 0.5, 1.0]), resamples=200)
    assert table[["right", "wrong", "all"]].to_numpy().tolist() == [[1, 1, 2], [1, 2, 3]]
    assert table.loc[0, ["all_low", "all_high"]].tolist() == [2, 2]
    assert table.loc[1, ["right_low", "right_high", "wrong_low", "wrong_high"]].tolist() == [0, 2, 0, 4]


def test_error_reliability_bins_the_stated_error_and_drops_small_bins() -> None:
    # Stated errors 0.002 (four residues, one wrong), 0.05 (two residues) and 0.5 (one residue, dropped).
    scores = np.array([0.998, 0.998, 0.998, 0.998, 0.95, 0.95, 0.5])
    correct = np.array([True, True, True, False, True, False, False])
    spectrum = np.array([0, 0, 1, 1, 2, 3, 4])
    table = error_reliability(scores, correct, spectrum, np.array([0.0, 0.01, 0.1, 1.0]), n_min=2, resamples=200)
    assert table["edge"].tolist() == [0.0, 0.01]
    np.testing.assert_allclose(table["stated"], [0.002, 0.05], rtol=1e-6)
    assert table["observed"].tolist() == [0.25, 0.5]
    assert table["wrong_spectra"].tolist() == [1, 1]
    assert ((table["low"] <= table["observed"]) & (table["observed"] <= table["high"])).all()


def test_confident_mistakes_counts_wrong_residues_at_or_above_each_threshold() -> None:
    residues = pd.DataFrame(
        {
            "spectra": ["a", "a", "a", "b"],
            "source_file": ["f"] * 4,
            "spec_idx": [0, 0, 1, 0],
            "score": [0.995, 0.95, 0.5, 0.999],
            "residue_correct": [False, True, False, True],
        }
    )
    table = confident_mistakes(residues, "score", (0.9, 0.99)).set_index(["spectra", "threshold"])
    assert table.loc[("all", 0.9), ["wrong", "wrong_spectra"]].tolist() == [1, 1]
    assert table.loc[("all", 0.99), "error"] == 0.5
    assert table.loc[("all", 0.99), "share_of_wrong"] == 0.5
    assert table.loc[("b", 0.99), "share_of_residues"] == 1.0


def test_precision_retained_keeps_the_highest_scores_first() -> None:
    retained, precision = precision_retained(np.array([0.9, 0.1, 0.5]), np.array([True, False, True]))
    np.testing.assert_allclose(retained, [1 / 3, 2 / 3, 1.0])
    np.testing.assert_allclose(precision, [1.0, 1.0, 2 / 3])


@pytest.mark.parametrize(
    ("residue", "letter"), [("M", "M"), ("[Oxidation@M]", "m"), ("[Gln->pyro-Glu@Q^Any_N-term]", "q")]
)
def test_residue_letter_lower_cases_modified_residues(residue: str, letter: str) -> None:
    assert residue_letter(residue) == letter


def test_example_candidate_needs_two_adjacent_residues_without_covered_sites() -> None:
    def candidate(spec_idx: int, supports: list[str], scores: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "spectra": "species",
                "source_file": "file",
                "spec_idx": spec_idx,
                "beam_rank": 0,
                "candidate_correct": pd.array([True] * len(supports), dtype="boolean"),
                "n_residues": len(supports),
                "residue_index": np.arange(1, len(supports) + 1),
                "support": supports,
                "aa_score": scores,
            }
        )

    alternating = candidate(0, ["1 of 1", *["0 of 2", "2 of 2"] * 3, "1 of 1"], [0.9] * 8)
    adjacent = candidate(1, ["1 of 1", "0 of 2", "0 of 2", *["2 of 2"] * 4, "1 of 1"], [0.9, 0.5, 0.5, *[0.9] * 5])
    chosen = example_candidate(pd.concat([alternating, adjacent], ignore_index=True), quantile=0.5)
    assert chosen["spec_idx"] == 1


def test_within_group_spearman_ranks_inside_each_group() -> None:
    frame = pd.DataFrame(
        {
            "group": ["a"] * 4 + ["b"] * 3 + ["c"] * 2,
            "x": [1, 2, 3, 4, 1, 2, 3, 5, 5],
            "y": [10, 20, 30, 100, 3, 2, 1, 1, 2],
        }
    )
    rho = within_group_spearman(frame, ["group"], "x", "y")
    np.testing.assert_allclose(rho[["a", "b"]], [1.0, -1.0])
    assert np.isnan(rho["c"])


@pytest.fixture
def three_residues() -> pd.DataFrame:
    """One first candidate of three residues: sites 1 and 2 lie between them."""
    return pd.DataFrame(
        {
            "spectra": "species",
            "source_file": "file",
            "spec_idx": 0,
            "beam_rank": 0,
            "residue_index": [1, 2, 3],
            "n_residues": 3,
        }
    )


def test_predicted_intensity_lands_on_the_flanking_sites_of_each_residue(three_residues: pd.DataFrame) -> None:
    predicted = pd.DataFrame(
        {
            "spectra": "species",
            "source_file": "file",
            "spec_idx": 0,
            "beam_rank": 0,
            "site": [1, 2],
            "predicted_b": [0.5, 0.0],
            "predicted_y": [0.5, 0.25],
        }
    )
    left, right = flanking_predicted_intensity(three_residues, predicted_site_intensity(predicted))
    np.testing.assert_allclose(left, [np.nan, 1.0, 0.25])
    np.testing.assert_allclose(right, [1.0, 0.25, np.nan])


def test_relative_position_bin_spans_the_termini(three_residues: pd.DataFrame) -> None:
    assert relative_position_bin(three_residues).tolist() == [0, 5, 9]
