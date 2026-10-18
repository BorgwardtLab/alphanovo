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
def psm_export(tmp_path):
    psm_dir = tmp_path / "psm"
    psm_dir.mkdir()

    def write(columns):
        pd.DataFrame(columns).to_csv(psm_dir / "ToyModel_five_deleaked.csv", index=False)
        return tmp_path

    return write


@pytest.mark.parametrize(
    ("correct", "scores", "expected_recall", "expected_precision", "expected_thresholds"),
    [
        pytest.param(
            [True, True, False, False],
            [0.9, 0.8, 0.2, 0.1],
            [0.5, 0.5, 0.5, 0.25],
            [0.5, 2 / 3, 1.0, 1.0],
            [0.1, 0.2, 0.8, 0.9],
            id="perfect-ranking",
        ),
        pytest.param(
            [True, False, True, False],
            [0.5, 0.5, 0.5, 0.5],
            [0.5],
            [0.5],
            [0.5],
            id="tied-scores",
        ),
        pytest.param(
            [False, False, False],
            [0.9, 0.5, 0.1],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.1, 0.5, 0.9],
            id="all-incorrect",
        ),
    ],
)
def test_pr_curve_operating_points(correct, scores, expected_recall, expected_precision, expected_thresholds):
    frame = pd.DataFrame({"is_correct": correct, "score": scores})

    recall, precision, thresholds = pr_curve(frame, n_points=50)

    np.testing.assert_allclose(recall, expected_recall, strict=True)
    np.testing.assert_allclose(precision, expected_precision, strict=True)
    np.testing.assert_allclose(thresholds, expected_thresholds, strict=True)


@pytest.mark.parametrize(
    ("curve_function", "expected_fraction"),
    [
        pytest.param(pr_curve, [2 / 5, 2 / 5, 1 / 5], id="recall"),
        pytest.param(precision_coverage_curve, [3 / 5, 2 / 5, 1 / 5], id="coverage"),
    ],
)
def test_curves_use_all_test_spectra_as_denominator(curve_function, expected_fraction):
    frame = pd.DataFrame({"is_correct": [True, True, False, False], "score": [0.9, 0.8, 0.2, np.nan]})

    fraction, precision, thresholds = curve_function(frame, n_points=50, total=5)

    np.testing.assert_allclose(fraction, expected_fraction, strict=True)
    np.testing.assert_allclose(precision, [2 / 3, 1.0, 1.0], strict=True)
    np.testing.assert_allclose(thresholds, [0.2, 0.8, 0.9], strict=True)


def test_decimation_uses_observed_ranked_tie_groups():
    frame = pd.DataFrame({"is_correct": [True, False, True, False, True], "score": [100.0, 99.0, 1.0, 0.99, 0.98]})

    _, _, thresholds = pr_curve(frame, n_points=3)

    np.testing.assert_allclose(thresholds, [0.98, 1.0, 100.0], strict=True)


def test_load_cell_pr_curves_keeps_declined_predictions_in_denominator(psm_export):
    root = psm_export({"is_correct": [True, True, False, False], "score": [0.9, 0.8, 0.2, np.nan]})

    curves = load_cell_pr_curves(root, ["five_deleaked"])
    curve = curves["five_deleaked"]["ToyModel"]

    assert list(curve.columns) == ["recall", "coverage", "precision", "threshold"]
    assert curve["recall"].max() == pytest.approx(0.5)
    assert curve["coverage"].max() == pytest.approx(0.75)


def test_load_cell_pr_curves_omits_incomplete_species_export(psm_export):
    root = psm_export(
        {
            "species": ["species_a", "species_a", "species_a"],
            "is_correct": [True, False, True],
            "score": [0.9, 0.5, 0.1],
        }
    )

    curves = load_cell_pr_curves(
        root,
        ["five_deleaked"],
        requirements=PrCurveRequirements(expected_species={"five_deleaked": {"species_a", "species_b"}}),
    )

    assert curves["five_deleaked"] == {}
