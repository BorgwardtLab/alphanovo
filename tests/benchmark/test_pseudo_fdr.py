import json

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.native_score_threshold import (
    attach_peptide_identities,
    count_unique_peptides,
    summarize_native_scores,
    summarize_pseudo_fdr,
    sweep_pseudo_fdr,
)


@pytest.fixture
def make_entries():
    def build(correct, scores=None):
        count = len(correct)
        return pd.DataFrame(
            {
                "species": "one",
                "spectrum_id": [str(index) for index in range(count)],
                "backbone_id": ["ACDE"[index % 4] for index in range(count)],
                "score": np.arange(count, 0, -1, dtype=float) if scores is None else scores,
                "emitted": True,
                "is_correct": correct,
            }
        )

    return build


@pytest.mark.parametrize(
    ("correct", "scores", "ranges_expected", "fdr_target"),
    [
        ([True] * 19 + [False], None, [(1, 20, 1, 20, 19, 1.0, 0.95)], 0.05),
        ([False] + [True] * 9, None, [(1, 10, 1, 10, 9, 0.0, 0.9)], 0.1),
        ([True] * 9 + [False] * 2, None, [(1, 10, 2, 11, 9, 1.0, 0.9)], 0.1),
        ([True] * 9 + [False] * 2, [2] * 10 + [1], [(1, 10, 2, 2, 9, 0.9, 0.9)], 0.1),
        ([True] * 9 + [False] * 2, [2] * 9 + [1] * 2, [(1, 9, 2, 2, 9, 1.0, 1.0)], 0.1),
        (
            [True] * 9 + [False] * 2 + [True] * 9 + [False],
            None,
            [(1, 20, 2, 21, 18, 1.0, 0.9)],
            0.1,
        ),
    ],
    ids=["exact-boundary", "initial-failure", "excluded-tail", "include-tie", "reject-tie", "recovered-prefix"],
)
def test_select_longest_qualifying_complete_tie_prefix(make_entries, correct, scores, ranges_expected, fdr_target):
    frame = make_entries(correct, scores).sample(frac=1, random_state=42)
    summary, _ = summarize_pseudo_fdr({"model": frame}, fdr_target, num_replicates=32)
    result = summary.iloc[0]
    intervals_expected = [
        {
            "rank_start": start,
            "rank_stop": stop,
            "score_low": low,
            "score_high": high,
            "retained_predictions": stop - start + 1,
            "correct_retained_predictions": matched,
            "precision_cumulative_start": precision_start,
            "precision_cumulative_end": precision_end,
        }
        for start, stop, low, high, matched, precision_start, precision_end in ranges_expected
    ]
    assert json.loads(result.score_intervals) == intervals_expected
    assert result.retained_predictions == sum(item["retained_predictions"] for item in intervals_expected)
    assert result.correct_retained_predictions == sum(
        item["correct_retained_predictions"] for item in intervals_expected
    )
    assert result.precision == result.correct_retained_predictions / result.retained_predictions
    assert result.interval_count == 1
    assert result.native_score_threshold == intervals_expected[0]["score_low"]
    assert result.selection_rule == "pseudo_fdr"
    assert result.selection_geometry == "score_prefix"
    assert result.selection_status == "selected"
    assert result.fdr_target == fdr_target
    assert result.precision_target == 1 - fdr_target
    assert result.score_comparison == ">="
    assert result.interval_conditioning == "selected_threshold_fixed"
    sweep = sweep_pseudo_fdr({"model": frame}, fdr_targets=(fdr_target,))
    columns = [
        "model",
        "fdr_target",
        "precision_target",
        "reference_entries",
        "retained_predictions",
        "correct_retained_predictions",
        "precision",
        "empirical_fdr",
        "native_score_threshold",
        "selection_status",
    ]
    pd.testing.assert_frame_equal(
        sweep.loc[sweep.fdr_target.eq(fdr_target), columns].reset_index(drop=True), summary[columns]
    )


@pytest.mark.parametrize(
    ("correct", "scores", "emitted", "status_expected"),
    [
        ([False, False], [2, 1], [True, True], "no_qualifying_cutoff"),
        ([True, False], [1, 1], [True, True], "no_qualifying_cutoff"),
        ([True, False], [np.nan, np.nan], [True, True], "no_scored_predictions"),
        ([False, False], [2, 1], [False, False], "no_scored_predictions"),
    ],
    ids=["incorrect", "mixed-tie", "missing-scores", "empty-predictions"],
)
def test_empty_selection_is_unavailable(make_entries, correct, scores, emitted, status_expected):
    frame = make_entries(correct, scores).assign(emitted=emitted)
    summary, draws = summarize_pseudo_fdr({"model": frame}, num_replicates=32)
    result = summary.iloc[0]
    assert result.retained_predictions == 0
    assert result.correct_retained_predictions == 0
    assert result.selection_status == status_expected
    assert np.isnan(result.precision)
    assert np.isnan(result.native_score_threshold)
    assert json.loads(result.score_intervals) == []
    assert result.interval_count == 0
    assert np.isnan(result.ci_low)
    assert np.isnan(result.ci_high)
    assert result.interval_status == "undefined_point"
    assert np.isnan(draws["model"]).all()
    sweep = sweep_pseudo_fdr({"model": frame})
    assert sweep.fdr_target.tolist() == [0, 0.1, 0.2]
    assert sweep.retained_predictions.eq(0).all()
    assert sweep.selection_status.eq(status_expected).all()
    assert sweep[["precision", "empirical_fdr", "native_score_threshold"]].isna().all().all()


def test_selection_excludes_nonfinite_scores_and_empty_predictions(make_entries):
    frame = make_entries([True] * 19 + [False, True, True, True, False, False])
    frame.loc[20:, "score"] = [np.nan, np.inf, -np.inf, 1000.0, 0.5]
    frame.loc[23, "emitted"] = False
    summary, _ = summarize_pseudo_fdr({"model": frame}, num_replicates=32)
    result = summary.iloc[0]
    assert result.retained_predictions == 20
    assert result.correct_retained_predictions == 19
    interval = json.loads(result.score_intervals)[0]
    assert interval["score_low"] == 6
    assert interval["score_high"] == 25
    assert interval["rank_start"] == 1
    assert interval["rank_stop"] == 20
    assert result.native_score_threshold == 6
    assert result.precision == 0.95
    assert result.reference_entries == 25
    sweep = sweep_pseudo_fdr({"model": frame})
    assert sweep.retained_predictions.tolist() == [19, 20, 21, 21, 21]
    assert sweep.correct_retained_predictions.eq(19).all()
    assert sweep.reference_entries.eq(25).all()


def test_pool_species_before_selecting_entry_weighted_precision(make_entries):
    frame = make_entries([True] * 19 + [False], [1.0] * 20).assign(
        species=["one"] * 19 + ["two"], backbone_id=["A"] * 19 + ["C"]
    )
    summary, _ = summarize_pseudo_fdr({"model": frame}, num_replicates=32)
    result = summary.iloc[0]
    assert result.retained_predictions == 20
    assert result.correct_retained_predictions == 19
    assert result.reference_backbones == 2
    assert result.precision == 0.95
    assert frame.groupby("species").is_correct.mean().mean() == 0.5
    sweep = sweep_pseudo_fdr({"model": frame})
    assert sweep.retained_predictions.tolist() == [0, 20, 20, 20]
    assert sweep.loc[sweep.retained_predictions.gt(0), "precision"].eq(0.95).all()


@pytest.mark.parametrize("transform", ["log", "negative_affine"])
def test_selection_and_draws_are_invariant_to_increasing_score_transforms(make_entries, transform):
    probabilities = np.linspace(0.99, 0.1, 21)
    scores_transformed = np.log(probabilities) if transform == "log" else probabilities * 2 - 3
    frame = make_entries([True] * 9 + [False] * 2 + [True] * 9 + [False], probabilities)
    summary, draws = summarize_pseudo_fdr(
        {"probability": frame, "transformed": frame.assign(score=scores_transformed)}, 0.1, num_replicates=64
    )
    assert summary.retained_predictions.tolist() == [20, 20]
    assert summary.correct_retained_predictions.tolist() == [18, 18]
    assert summary.precision.tolist() == [0.9, 0.9]
    assert summary.interval_count.tolist() == [1, 1]
    for row, scores in zip(summary.itertuples(), (probabilities, scores_transformed), strict=True):
        intervals = json.loads(row.score_intervals)
        assert [(item["score_low"], item["score_high"]) for item in intervals] == [
            (scores[19], scores[0]),
        ]
        assert row.native_score_threshold == scores[19]
    np.testing.assert_array_equal(draws["probability"], draws["transformed"])


def test_paired_bootstrap_holds_selected_thresholds_fixed(make_entries):
    first = make_entries([True] * 9 + [False] * 2 + [True] * 9 + [False])
    second = first.assign(is_correct=[False] + [True] * 19 + [False])
    frames = {"first": first, "second": second}
    fixed_frames = {
        "first": first.assign(score=first.score.ge(2).astype(float)),
        "second": second.assign(score=second.score.ge(1).astype(float)),
    }
    selected, draws_selected = summarize_pseudo_fdr(frames, 0.1, num_replicates=128, seed=42)
    fixed, draws_fixed = summarize_native_scores(fixed_frames, 0.5, num_replicates=128, seed=42)
    assert selected.native_score_threshold.tolist() == [2, 1]
    assert selected.retained_predictions.tolist() == [20, 21]
    assert selected.correct_retained_predictions.tolist() == [18, 19]
    columns = ["model", "precision", "ci_low", "ci_high", "interval_status", "replicates_finite"]
    pd.testing.assert_frame_equal(selected[columns], fixed[columns])
    for model in frames:
        np.testing.assert_array_equal(draws_selected[model], draws_fixed[model])


@pytest.mark.parametrize(
    ("correct", "scores", "fdr_max", "targets", "breakpoints", "counts"),
    [
        (
            [True] * 9 + [False] * 2 + [True] * 9 + [False],
            None,
            0.2,
            (0.1,),
            [1 - 0.9, 1 - 18 / 21],
            [9, 20, 20, 21, 21],
        ),
        ([False] + [True] * 9, None, 0.2, (0.1,), [1 - 0.9], [0, 10, 10, 10]),
        ([True] * 9 + [False] * 2, [2] * 9 + [1] * 2, 0.2, (0.1,), [1 - 9 / 11], [9, 9, 11, 11]),
        ([True] * 3 + [False] * 7, [1] * 10, 0.8, (0.7,), [np.nextafter(0.7, 1)], [0, 0, 10, 10]),
        ([False, False], [2, 1], 1.0, (0.1,), [], [0, 0, 2]),
        ([True, True], [2, 1], 0.0, (), [], [2]),
    ],
    ids=["recovered-dip", "initial-failure", "complete-ties", "complement-rounding", "all-candidates", "zero-only"],
)
def test_sweep_exact_steps_match_direct_prefix_scan(
    make_entries, correct, scores, fdr_max, targets, breakpoints, counts
):
    frame = make_entries(correct, scores).sample(frac=1, random_state=42)
    sweep = sweep_pseudo_fdr({"model": frame}, fdr_max, fdr_targets=targets)
    np.testing.assert_array_equal(sweep.fdr_target, np.unique([0, fdr_max, *targets, *breakpoints]))
    assert sweep.retained_predictions.tolist() == counts
    assert sweep.retained_predictions.is_monotonic_increasing
    for result in sweep.itertuples():
        qualifying = []
        for cutoff in frame.score.unique():
            selected = frame.loc[frame.score.ge(cutoff)]
            if selected.is_correct.mean() >= 1 - result.fdr_target:
                qualifying.append((len(selected), int(selected.is_correct.sum()), cutoff))
        if qualifying:
            count, matched, cutoff = max(qualifying)
            assert result.retained_predictions == count
            assert result.correct_retained_predictions == matched
            assert result.native_score_threshold == cutoff
            assert result.precision == matched / count
            assert result.empirical_fdr == (count - matched) / count
            assert result.selection_status == "selected"
        else:
            assert result.retained_predictions == result.correct_retained_predictions == 0
            assert np.isnan(result.precision)
            assert result.selection_status == "no_qualifying_cutoff"


@pytest.mark.parametrize(
    ("fdr_max", "targets"), [(-0.1, ()), (1.1, ()), (np.nan, ()), (0.2, (-0.1,)), (0.2, (0.3,)), (0.2, (np.nan,))]
)
def test_sweep_rejects_invalid_target_ranges(make_entries, fdr_max, targets):
    with pytest.raises(ValueError, match="pseudo-FDR|Pseudo-FDR"):
        sweep_pseudo_fdr({"model": make_entries([True])}, fdr_max, fdr_targets=targets)


def test_unique_peptides_preserve_modifications_and_pool_species(make_entries):
    frame = make_entries([True] * 7, [0.9, 0.7, 0.8, 0.8, 0.8, 0.0, -0.1]).assign(
        species=["one", "two", "one", "two", "one", "one", "two"],
        backbone_id="same-reference",
        predicted_peptide_id=["PEPTLDE", "PEPTLDE", "PEPTLDE|4:mod", "PEPTLDE|4:mod", "PEPTLDE|5:mod", "OTHER", "LAST"],
    )
    cutoffs = [0.8, np.nan, 0, 0.9, np.nextafter(0.9, 1), -0.1, 0.8, 0.7, np.nextafter(0.8, 1)]
    np.testing.assert_array_equal(count_unique_peptides(frame, cutoffs), [3, 0, 4, 1, 0, 5, 3, 3, 1])


@pytest.mark.parametrize("no_eligible", [False, True])
def test_unique_peptides_exclude_nonfinite_and_empty_predictions(make_entries, no_eligible):
    frame = make_entries([False] * 7, [0.9, np.nan, np.inf, -np.inf, 2.0, -0.2, 0.0]).assign(
        emitted=[True, True, True, True, False, True, True],
        predicted_peptide_id=["A", None, None, None, None, "B", "C"],
    )
    if no_eligible:
        frame["emitted"] = False
    cutoffs = [0.9, np.nextafter(0.9, 1), 0.0, -0.2, np.nan]
    expected = [0] * len(cutoffs) if no_eligible else [1, 0, 2, 3, 0]
    np.testing.assert_array_equal(count_unique_peptides(frame, cutoffs), expected)


@pytest.mark.parametrize("identity", [None, "", "   ", 17])
def test_unique_peptides_require_retained_prediction_identities(make_entries, identity):
    frame = make_entries([True]).assign(predicted_peptide_id=identity)
    with pytest.raises(ValueError, match="nonempty predicted_peptide_id"):
        count_unique_peptides(frame, [0])


@pytest.mark.parametrize(
    ("cutoffs", "expected"),
    [([0.6, np.nan, 0.8], [1, 0, 1]), ([0.6, 0.5], None), ([np.nan], [0]), ([], []), ([1.0], [0])],
    ids=["invalid-below-cutoffs", "invalid-at-minimum-cutoff", "no-selection", "no-cutoffs", "above-all-scores"],
)
def test_unique_peptides_validate_only_requested_selections(make_entries, cutoffs, expected):
    frame = make_entries([True, False], [0.9, 0.5]).assign(predicted_peptide_id=["VALID", None])
    if expected is None:
        with pytest.raises(ValueError, match="nonempty predicted_peptide_id"):
            count_unique_peptides(frame, cutoffs)
    else:
        np.testing.assert_array_equal(count_unique_peptides(frame, cutoffs), expected)


@pytest.mark.parametrize("cutoffs", [[np.inf], [-np.inf], [[0.5]]])
def test_unique_peptides_reject_invalid_cutoffs(make_entries, cutoffs):
    frame = make_entries([True]).assign(predicted_peptide_id="A")
    with pytest.raises(ValueError, match="thresholds"):
        count_unique_peptides(frame, cutoffs)


def test_unique_peptides_require_identity_column(make_entries):
    with pytest.raises(ValueError, match="predicted_peptide_id"):
        count_unique_peptides(make_entries([True]), [0])


@pytest.fixture(params=["campaign", "prepared"])
def peptide_identity_inputs(request, make_entries):
    frame = make_entries([True, False, True], [0.9, 0.8, 0.7])
    keys = ["species", "spectrum_id"]
    if request.param == "prepared":
        frame = frame.assign(dataset="five", input_file="one.mgf", input_entry_id=frame.spectrum_id).drop(
            columns="spectrum_id"
        )
        keys = ["dataset", "species", "input_file", "input_entry_id"]
    frame.index = [9, 3, 9]
    frames = {"first": frame, "second": frame.assign(score=[0.1, 0.2, 0.3])}
    identities = pd.concat(
        [
            value[keys].assign(model=model, predicted_peptide_id=[f"{model}-A", f"{model}-A|mod", f"{model}-B"])
            for model, value in frames.items()
        ],
        ignore_index=True,
    ).sample(frac=1, random_state=42)
    return frames, identities, keys


def test_attach_peptide_identities_matches_keys_preserving_scored_frames(peptide_identity_inputs):
    frames, identities, _ = peptide_identity_inputs
    attached = attach_peptide_identities(frames, identities)
    assert list(attached) == list(frames)
    for model, frame in frames.items():
        assert "predicted_peptide_id" not in frame
        pd.testing.assert_frame_equal(attached[model].drop(columns="predicted_peptide_id"), frame)
        assert attached[model].predicted_peptide_id.tolist() == [f"{model}-A", f"{model}-A|mod", f"{model}-B"]


@pytest.mark.parametrize("invalid", ["missing", "extra", "duplicate", "wrong-entry", "models", "keys", "column"])
def test_attach_peptide_identities_rejects_inexact_entry_mapping(peptide_identity_inputs, invalid):
    frames, identities, keys = peptide_identity_inputs
    extra = identities.iloc[:1].assign(**{keys[-1]: "extra"})
    malformed = {
        "missing": identities.iloc[:-1],
        "extra": pd.concat([identities, extra], ignore_index=True),
        "duplicate": pd.concat([identities, identities.iloc[:1]], ignore_index=True),
        "wrong-entry": pd.concat([extra, identities.iloc[1:]], ignore_index=True),
        "models": identities.assign(model="unknown"),
        "keys": identities.assign(**{keys[-1]: None}),
        "column": identities.drop(columns="predicted_peptide_id"),
    }[invalid]
    with pytest.raises(ValueError, match="[Pp]eptide"):
        attach_peptide_identities(frames, malformed)


def test_attach_peptide_identities_rejects_overwrite(peptide_identity_inputs):
    frames, identities, _ = peptide_identity_inputs
    frames["first"] = frames["first"].assign(predicted_peptide_id="existing")
    with pytest.raises(ValueError, match="already exists"):
        attach_peptide_identities(frames, identities)
