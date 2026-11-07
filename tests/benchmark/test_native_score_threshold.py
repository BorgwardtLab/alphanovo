import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.native_score_threshold import summarize_native_scores


@pytest.fixture
def scored_entries():
    return pd.DataFrame(
        {
            "species": ["one"] * 3 + ["two"] * 6,
            "spectrum_id": [str(index) for index in range(9)],
            "backbone_id": list("ACDAEFGHK"),
            "score": [0.9, np.nextafter(0.9, 1), 1.2, np.nan, np.inf, -np.inf, 0.99, 0.95, 0.95],
            "emitted": [True] * 6 + [False, True, True],
            "is_correct": [True, True, False, False, False, False, False, True, True],
        }
    )


@pytest.mark.parametrize(("threshold", "retained", "correct"), [(0.9, 4, 3), (0.95, 1, 0), (2.0, 0, 0)])
def test_strict_native_selection_and_undefined_precision(scored_entries, threshold, retained, correct):
    summary, draws = summarize_native_scores({"model": scored_entries}, threshold, num_replicates=32)
    result = summary.iloc[0]
    assert result.retained_predictions == retained
    assert result.correct_retained_predictions == correct
    assert result.reference_entries == len(scored_entries)
    if retained:
        assert result.precision == correct / retained
    else:
        assert np.isnan(result.precision)
        assert np.isnan(result.ci_low)
        assert np.isnan(result.ci_high)
        assert result.interval_status == "undefined_point"
        assert np.isnan(draws["model"]).all()


@pytest.fixture(params=["campaign", "prepared"])
def pooled_entries(request):
    frame = pd.DataFrame(
        {
            "species": ["one", "one", "two", "two", "two", "two"],
            "spectrum_id": list("abcdef"),
            "backbone_id": list("AACADE"),
            "score": 1.0,
            "emitted": True,
            "is_correct": [True, True, False, True, False, False],
        }
    )
    if request.param == "prepared":
        frame = frame.assign(dataset="test", input_file="prepared.mgf", input_entry_id=frame.spectrum_id).drop(
            columns="spectrum_id"
        )
    return frame


def test_pooled_entry_precision_and_paired_backbone_replicates(pooled_entries):
    frames = {"first": pooled_entries, "second": pooled_entries.assign(is_correct=~pooled_entries.is_correct)}
    summary, draws = summarize_native_scores(frames, 0.9, num_replicates=5000, seed=42)
    assert summary.retained_predictions.tolist() == [6, 6]
    assert summary.reference_backbones.tolist() == [4, 4]
    assert summary.precision.tolist() == [0.5, 0.5]
    assert pooled_entries.groupby("species").is_correct.mean().mean() != 0.5
    weights = np.random.default_rng(42).multinomial(4, [0.25] * 4, size=5000)
    expected = weights[:, 0] * 3 / (weights @ np.array([3, 1, 1, 1]))
    np.testing.assert_array_equal(draws["first"], expected)
    np.testing.assert_allclose(draws["second"], 1 - expected)
    np.testing.assert_allclose(
        summary.loc[0, ["ci_low", "ci_high"]].to_numpy(dtype=float), np.quantile(expected, [0.025, 0.975])
    )
    assert summary.interval_status.tolist() == ["estimable", "estimable"]


@pytest.mark.parametrize(
    ("selection", "status"), [("one_backbone", "incomplete_support"), ("all_correct", "degenerate")]
)
def test_unavailable_interval_conventions(pooled_entries, selection, status):
    frame = pooled_entries.assign(is_correct=True)
    if selection == "one_backbone":
        frame = frame.assign(score=np.where(frame.backbone_id.eq("A"), 1.0, 0.0))
    summary, draws = summarize_native_scores({"model": frame}, 0.9, num_replicates=128)
    result = summary.iloc[0]
    assert result.precision == 1.0
    assert result.interval_status == status
    assert np.isnan(result.ci_low)
    assert np.isnan(result.ci_high)
    assert np.isnan(draws["model"]).any() == (selection == "one_backbone")


@pytest.mark.parametrize("problem", ["duplicate", "different_references", "empty_correct"])
def test_reject_inconsistent_scored_populations(scored_entries, problem):
    other = scored_entries.copy()
    if problem == "duplicate":
        other.loc[1, "spectrum_id"] = other.loc[0, "spectrum_id"]
    elif problem == "different_references":
        other.loc[0, "backbone_id"] = "W"
    else:
        other.loc[6, "is_correct"] = True
    with pytest.raises(ValueError):
        summarize_native_scores({"first": scored_entries, "second": other}, 0.9, num_replicates=4)


@pytest.fixture
def entries_log_probability(scored_entries):
    threshold_log = np.log(0.9)
    return scored_entries.assign(
        score=[
            threshold_log,
            np.nextafter(threshold_log, 0),
            np.nextafter(threshold_log, -np.inf),
            np.nan,
            np.inf,
            -np.inf,
            0.0,
            np.log(0.95),
            np.log(0.95),
        ]
    )


def test_log_probability_cutoff_is_strict_and_model_specific(scored_entries, entries_log_probability):
    frames = {"native": scored_entries, "log": entries_log_probability}
    summary, draws = summarize_native_scores(frames, 0.9, models_log_probability=("log",), num_replicates=32)
    native, draws_native = summarize_native_scores({"native": scored_entries}, 0.9, num_replicates=32)
    pd.testing.assert_series_equal(summary.iloc[0], native.iloc[0])
    np.testing.assert_array_equal(draws["native"], draws_native["native"])
    result = summary.iloc[1]
    assert result.retained_predictions == 3
    assert result.correct_retained_predictions == 3
    assert result.precision == 1.0
    assert result.selection_threshold == 0.9
    assert result.native_score_threshold == np.log(0.9)
    assert result.score_transform == "exp"


def test_log_probability_selection_matches_probability_space(pooled_entries):
    probabilities = np.array([0.98, 0.85, 0.94, 1.0, 0.7, 0.96])
    frames = {
        "probability": pooled_entries.assign(score=probabilities),
        "log": pooled_entries.assign(score=np.log(probabilities)),
    }
    summary, draws = summarize_native_scores(frames, 0.9, models_log_probability=("log",), num_replicates=128)
    assert summary.retained_predictions.tolist() == [4, 4]
    assert summary.correct_retained_predictions.tolist() == [2, 2]
    assert summary.precision.tolist() == [0.5, 0.5]
    assert summary.selection_threshold.tolist() == [0.9, 0.9]
    assert summary.native_score_threshold.tolist() == [0.9, np.log(0.9)]
    assert summary.score_transform.tolist() == ["identity", "exp"]
    np.testing.assert_array_equal(draws["probability"], draws["log"])


@pytest.mark.parametrize("problem", ["zero", "one", "negative", "nan", "unknown_model", "positive_score"])
def test_reject_invalid_log_probability_configuration(entries_log_probability, problem):
    threshold = {"zero": 0.0, "one": 1.0, "negative": -0.1, "nan": np.nan}.get(problem, 0.9)
    models = ("unknown",) if problem == "unknown_model" else ("log",)
    if problem == "positive_score":
        entries_log_probability.loc[0, "score"] = 0.1
    with pytest.raises(ValueError):
        summarize_native_scores(
            {"log": entries_log_probability}, threshold, models_log_probability=models, num_replicates=4
        )
