import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.pr_reporting import (
    PrCurveRequirements,
    load_cell_pr_curves,
    pr_curve,
    precision_coverage_curve,
)


@pytest.fixture
def perfect_ranking() -> pd.DataFrame:
    """Every correct PSM outranks every incorrect one."""
    return pd.DataFrame(
        {
            "is_correct": [True, True, False, False],
            "score": [0.9, 0.8, 0.2, 0.1],
        }
    )


def test_lowest_threshold_recovers_full_accuracy(perfect_ranking):
    """At the loosest threshold every PSM is kept, so recall is the raw correct fraction.

    This is the point the suite's own pep_recall corresponds to, since pep_recall
    counts every prediction, so the two must match exactly.
    """
    recall, precision, _ = pr_curve(perfect_ranking, n_points=50)

    assert recall[0] == pytest.approx(0.5)
    assert precision[0] == pytest.approx(0.5)


def test_precision_coverage_uses_all_test_spectra_as_denominator(perfect_ranking):
    coverage, precision, _ = precision_coverage_curve(perfect_ranking, n_points=50, total=5)

    assert coverage[0] == pytest.approx(4 / 5)
    assert coverage[-1] == pytest.approx(1 / 5)
    assert precision[0] == pytest.approx(0.5)


def test_precision_is_one_while_only_correct_psms_are_kept(perfect_ranking):
    """A perfect ranking keeps precision at 1.0 until the first wrong PSM is admitted."""
    recall, precision, _ = pr_curve(perfect_ranking, n_points=50)

    assert precision[-1] == pytest.approx(1.0)
    assert precision[np.argmax(recall >= 0.5)] == pytest.approx(0.5)


def test_recall_is_monotone_as_the_threshold_loosens(perfect_ranking):
    """Lowering the threshold can only ever admit more PSMs, never fewer."""
    recall, _, _ = pr_curve(perfect_ranking, n_points=50)

    assert np.all(np.diff(recall[::-1]) >= 0)


def test_thresholds_are_ascending_and_align_with_recall(perfect_ranking):
    """The swept thresholds ascend across the measured score range, aligned with recall/precision."""
    recall, precision, thresholds = pr_curve(perfect_ranking, n_points=50)

    assert thresholds.shape == recall.shape == precision.shape
    assert np.all(np.diff(thresholds) >= 0)
    assert thresholds[0] == pytest.approx(0.1)
    assert thresholds[-1] == pytest.approx(0.9)


def test_decimation_uses_observed_ranked_tie_groups():
    frame = pd.DataFrame(
        {
            "is_correct": [True, False, True, False, True],
            "score": [100.0, 99.0, 1.0, 0.99, 0.98],
        }
    )

    _, _, thresholds = pr_curve(frame, n_points=3)

    assert len(thresholds) == 3
    assert set(thresholds).issubset(set(frame["score"]))
    assert thresholds[[0, -1]].tolist() == [0.98, 100.0]


def test_tied_scores_are_not_split_across_the_threshold():
    """PSMs sharing a score must be kept or dropped together.

    Sorting by a negated score and locating thresholds by binary search is easy
    to get subtly wrong on ties: an off-by-one admits half a tie group and
    invents a precision the data does not support.
    """
    frame = pd.DataFrame(
        {
            "is_correct": [True, False, True, False],
            "score": [0.5, 0.5, 0.5, 0.5],
        }
    )

    recall, precision, _ = pr_curve(frame, n_points=3)

    assert np.all(recall == pytest.approx(0.5))
    assert np.all(precision == pytest.approx(0.5))


def test_all_incorrect_gives_zero_precision_everywhere():
    """A model that is never right must not show precision above zero at any threshold."""
    frame = pd.DataFrame({"is_correct": [False, False, False], "score": [0.9, 0.5, 0.1]})

    recall, precision, _ = pr_curve(frame, n_points=10)

    assert np.all(recall == pytest.approx(0.0))
    assert np.all(precision == pytest.approx(0.0))


def test_declining_to_predict_costs_recall_not_precision():
    """Recall counts every ground-truth spectrum, so a confident-but-sparse model is capped.

    Two of four spectra carry near-zero confidence; thresholding them away keeps
    precision at 1.0 but holds recall at 0.5, which is the whole trade-off the
    curve exists to show.
    """
    frame = pd.DataFrame(
        {
            "is_correct": [True, True, False, False],
            "score": [0.99, 0.98, 0.01, 0.001],
        }
    )

    recall, precision, _ = pr_curve(frame, n_points=100)
    tight = np.isclose(precision, 1.0)

    assert tight.any()
    assert recall[tight].max() == pytest.approx(0.5)


def test_load_cell_pr_curves_keeps_declined_rows_in_denominator(tmp_path):
    psm_dir = tmp_path / "psm"
    psm_dir.mkdir()
    pd.DataFrame(
        {
            "is_correct": [True, True, False, False],
            "score": [0.9, 0.8, 0.2, np.nan],
        }
    ).to_csv(psm_dir / "ToyModel_five_deleaked.csv", index=False)

    curves = load_cell_pr_curves(tmp_path, ["five_deleaked"])
    curve = curves["five_deleaked"]["ToyModel"]

    assert list(curve.columns) == ["recall", "coverage", "precision", "threshold"]
    assert curve["recall"].max() == pytest.approx(0.5)
    assert curve["coverage"].max() == pytest.approx(0.75)


def test_load_cell_pr_curves_omits_incomplete_species_export(tmp_path):
    psm_dir = tmp_path / "psm"
    psm_dir.mkdir()
    pd.DataFrame(
        {
            "species": ["species_a", "species_a", "species_a"],
            "is_correct": [True, False, True],
            "score": [0.9, 0.5, 0.1],
        }
    ).to_csv(psm_dir / "ToyModel_five_deleaked.csv", index=False)

    curves = load_cell_pr_curves(
        tmp_path,
        ["five_deleaked"],
        requirements=PrCurveRequirements(expected_species={"five_deleaked": {"species_a", "species_b"}}),
    )

    assert curves["five_deleaked"] == {}
