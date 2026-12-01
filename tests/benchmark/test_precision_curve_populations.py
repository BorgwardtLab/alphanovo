import numpy as np
import pandas as pd
import pytest

from experiments.benchmark import pr_reporting
from experiments.benchmark.scoring import score_predictions


@pytest.fixture
def scored_spectra() -> pd.DataFrame:
    references = pd.DataFrame(
        {
            "dataset": ["benchmark"] * 4,
            "species": ["species"] * 4,
            "spectrum_id": ["correct", "invalid", "abstention", "unscored"],
            "backbone_id": ["A"] * 4,
            "target_masses": [[71.0]] * 4,
            "pred_masses": [[71.0], [np.nan], [], [71.0]],
            "score": [0.9, 0.8, 1.0, np.nan],
        }
    )
    return score_predictions(references, "Model")


def _catalog(frame: pd.DataFrame) -> pr_reporting.PrCurveCatalog:
    return pr_reporting.compute_pr_curves(
        {"Model": frame}, {"benchmark": {"species": ["species"]}}, pr_reporting.PrCurveSettings()
    )


def test_precision_curve_preserves_all_reference_spectra(scored_spectra: pd.DataFrame) -> None:
    catalog = _catalog(scored_spectra)
    curve = catalog.curves["benchmark"]["species"]["Model"]

    np.testing.assert_array_equal(curve["threshold"], [0.8, 0.9])
    np.testing.assert_array_equal(curve["coverage"], [0.5, 0.25])
    np.testing.assert_array_equal(curve["recall"], [0.25, 0.25])
    np.testing.assert_array_equal(curve["precision"], [0.5, 1.0])
    assert curve.attrs["n_scored"] == 2
    assert curve.attrs["n_total"] == 4
    assert catalog.availability["status"].tolist() == ["observed"]


@pytest.mark.parametrize(
    "scores",
    [pd.Series([0.1, np.nextafter(0.1, np.inf)]), pd.Series([2**53, 2**53 + 1, None], dtype="Int64")],
    ids=["float", "nullable_integer"],
)
def test_adjacent_scores_tied_by_the_psm_export_preserve_insufficient_variation(scores: pd.Series) -> None:
    frame = pd.DataFrame(
        {"dataset": "benchmark", "species": "species", "score": scores, "emitted": True, "is_correct": False}
    )
    catalog = _catalog(frame)
    assert catalog.availability["status"].tolist() == ["insufficient_variation"]
    assert catalog.curves["benchmark"]["species"] == {}


def test_precision_bootstrap_keeps_unranked_spectra_in_sampling_population(
    scored_spectra: pd.DataFrame,
) -> None:
    hits, kept = pr_reporting._bootstrap_ranked_counts(
        [scored_spectra],
        np.array([0.8, 0.9]),
        pr_reporting.PrBootstrapConfig(num_replicates=1000),
        "benchmark/species/Model",
    )

    np.testing.assert_allclose(hits.mean(axis=0), [1.0, 1.0], atol=0.1)
    np.testing.assert_allclose(kept.mean(axis=0), [2.0, 1.0], atol=0.1)
    assert np.all(hits[:, 1] == kept[:, 1])
    assert np.all(kept[:, 0] <= 4)


def test_missing_emitted_confidence_cannot_be_replaced_by_abstention_scores(scored_spectra: pd.DataFrame) -> None:
    frame = pd.concat(
        [scored_spectra, scored_spectra.iloc[[2]].assign(spectrum_id="abstention_2", score=0.8)],
        ignore_index=True,
    )
    frame.loc[frame["emitted"], "score"] = np.nan
    catalog = _catalog(frame)

    assert catalog.curves["benchmark"]["species"] == {}
    assert catalog.availability["status"].tolist() == ["insufficient_variation"]


@pytest.mark.parametrize(
    ("scores", "correct", "emitted", "thresholds", "retained", "matched"),
    [
        (
            [0.9, 0.8, 0.8, 0.7, 0.6],
            [True, False, False, True, True],
            [True] * 5,
            [0.6, 0.7, 0.8, 0.9],
            [5, 4, 3, 1],
            [3, 2, 1, 1],
        ),
        ([0.5, 0.5], [True, False], [True, True], [0.5], [2], [1]),
        (
            [np.inf, 0.5, 0.5, -np.inf, np.nan, 0.9],
            [True, True, False, False, True, False],
            [True, True, True, True, True, False],
            [-np.inf, 0.5, np.inf],
            [4, 3, 1],
            [2, 2, 1],
        ),
        ([np.nan, 0.9], [True, False], [True, False], [], [], []),
        ([], [], [], [], [], []),
    ],
    ids=["tied-groups-and-precision-dip", "single-group", "infinities-missing-and-abstention", "unscored", "empty"],
)
def test_full_threshold_curve_preserves_all_complete_groups(scores, correct, emitted, thresholds, retained, matched):
    frame = pd.DataFrame(
        {"score": scores, "is_correct": pd.Series(correct, dtype=bool), "emitted": pd.Series(emitted, dtype=bool)}
    ).sample(frac=1, random_state=42)
    curve = pr_reporting.full_threshold_curve(frame)
    np.testing.assert_array_equal(curve.threshold, thresholds)
    np.testing.assert_array_equal(curve.retained_predictions, retained)
    np.testing.assert_array_equal(curve.correct_retained_predictions, matched)
    assert curve.retained_predictions.dtype == np.int64
    assert curve.correct_retained_predictions.dtype == np.int64
    assert curve.attrs["n_total"] == curve.attrs["n_predictions"] == len(frame)
    assert curve.attrs["n_emitted"] == sum(emitted)
    assert curve.attrs["n_abstained"] == len(frame) - sum(emitted)
    assert curve.attrs["n_missing_score"] == sum(
        flag and pd.isna(score) for flag, score in zip(emitted, scores, strict=True)
    )
    assert curve.attrs["n_scored"] == (retained[0] if retained else 0)
    assert not any("_ci_" in column for column in curve)
    for point in curve.itertuples():
        selected = frame.loc[frame.emitted & frame.score.ge(point.threshold)]
        assert point.retained_predictions == len(selected)
        assert point.correct_retained_predictions == int(selected.is_correct.sum())
        assert point.coverage == len(selected) / len(frame)
        assert point.recall == selected.is_correct.sum() / len(frame)
        assert point.precision == selected.is_correct.mean()


def test_full_threshold_curve_does_not_downsample():
    count = 501
    frame = pd.DataFrame({"score": np.arange(count), "emitted": True, "is_correct": np.arange(count) % 3 == 0})
    curve = pr_reporting.full_threshold_curve(frame)
    np.testing.assert_array_equal(curve.threshold, np.arange(count))
    np.testing.assert_array_equal(curve.retained_predictions, np.arange(count, 0, -1))
    assert len(curve) == count


def test_full_threshold_curve_pools_reference_entry_denominator(scored_spectra):
    frame = scored_spectra.assign(species=["one", "one", "one", "two"])
    curve = pr_reporting.full_threshold_curve(frame)
    np.testing.assert_array_equal(curve.coverage, [0.5, 0.25])
    np.testing.assert_array_equal(curve.recall, [0.25, 0.25])
    assert curve.attrs["n_total"] == 4
    assert curve.attrs["n_scored"] == 2
    assert curve.attrs["n_missing_score"] == curve.attrs["n_abstained"] == 1


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [("emitted", np.nan, "binary"), ("is_correct", 0.5, "binary"), ("emitted", False, "Empty predictions")],
)
def test_full_threshold_curve_rejects_invalid_prediction_flags(scored_spectra, column, value, message):
    frame = scored_spectra.astype({column: object})
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        pr_reporting.full_threshold_curve(frame)


@pytest.mark.parametrize(
    ("x", "precision", "support", "low", "high"),
    [
        (
            [[0.25, 0.5], [0.5, 0.75]],
            [[0.2, 0.4], [0.6, 0.8]],
            [0, 0.5, 1, 0.5],
            [np.nan, np.nan, 0.405, np.nan],
            [np.nan, np.nan, 0.595, np.nan],
        ),
        ([[0.5], [0.5]], [[0.2], [0.6]], [0, 0, 1, 0], [np.nan, np.nan, 0.21, np.nan], [np.nan, np.nan, 0.59, np.nan]),
        ([[0.5], [np.nan]], [[0.2], [np.nan]], [0, 0, 0.5, 0], [np.nan] * 4, [np.nan] * 4),
    ],
    ids=["imperfect-top-points", "single-operating-point", "empty-replicate"],
)
def test_precision_bands_require_actual_operating_point_support(x, precision, support, low, high):
    actual = pr_reporting._interpolated_precision_band(
        np.array(x), np.array(precision), np.array([0, 0.25, 0.5, 0.75]), 0.95
    )
    for observed, expected in zip(actual, (low, high, support), strict=True):
        np.testing.assert_allclose(observed, expected, equal_nan=True)
