import numpy as np
import pandas as pd
import pytest

from alphanovo.utils.metrics import MassRecallAtFDR
from experiments.benchmark.compositing import render_benchmark
from experiments.benchmark.compositing.figure_data import DATASET, BenchmarkData
from experiments.benchmark.evaluation import ENTRY_KEYS
from experiments.benchmark.gallery_figures import RegimeColumn
from experiments.benchmark.native_score_threshold import (
    attach_peptide_identities,
    count_unique_peptides,
    summarize_pseudo_fdr,
)


@pytest.fixture
def make_entries():
    def build(correct, scores=None):
        count = len(correct)
        return pd.DataFrame(
            {
                "dataset": "five",
                "species": "one",
                "input_file": "one.mgf",
                "input_entry_id": [str(index) for index in range(count)],
                "backbone_id": ["ACDE"[index % 4] for index in range(count)],
                "score": np.arange(count, 0, -1, dtype=float) if scores is None else scores,
                "emitted": True,
                "is_correct": correct,
            }
        )

    return build


@pytest.mark.parametrize(
    ("correct", "scores", "fdr_target", "expected"),
    [
        ([True] * 19 + [False], None, 0.05, (1, 20, 20, 19, 1.0, 0.95)),
        ([False] + [True] * 9, None, 0.1, (1, 10, 10, 9, 0.0, 0.9)),
        ([True] * 9 + [False] * 2, None, 0.1, (2, 11, 10, 9, 1.0, 0.9)),
        ([True] * 9 + [False] * 2, [2] * 10 + [1], 0.1, (2, 2, 10, 9, 0.9, 0.9)),
        ([True] * 9 + [False] * 2, [2] * 9 + [1] * 2, 0.1, (2, 2, 9, 9, 1.0, 1.0)),
        ([True] * 9 + [False] * 2 + [True] * 9 + [False], None, 0.1, (2, 21, 20, 18, 1.0, 0.9)),
        ([True] * 3 + [False] * 7, [1] * 10, np.nextafter(0.7, 1), (1, 1, 10, 3, 0.3, 0.3)),
        ([True, True], [1, 1], 0.0, (1, 1, 2, 2, 1.0, 1.0)),
    ],
    ids=[
        "exact-boundary",
        "initial-failure",
        "excluded-tail",
        "include-tie",
        "reject-tie",
        "recovered-prefix",
        "complement-rounding-accepted",
        "zero-fdr",
    ],
)
def test_select_longest_qualifying_complete_tie_prefix(make_entries, alphabet, correct, scores, fdr_target, expected):
    frame = make_entries(correct, scores).sample(frac=1, random_state=42)
    summary, _ = summarize_pseudo_fdr({"model": frame}, fdr_target, num_replicates=32)
    result = summary.iloc[0]
    low, high, retained, matched, precision_start, precision_end = expected
    assert result.score_low == low
    assert result.score_high == high
    assert result.retained_predictions == retained
    assert result.correct_retained_predictions == matched
    assert result.precision_cumulative_start == precision_start
    assert result.precision_cumulative_end == precision_end
    assert result.precision == matched / retained
    assert result.selection_rule == "pseudo_fdr"
    assert result.selection_status == "selected"
    assert result.fdr_target == fdr_target
    assert result.precision_target == 1 - fdr_target
    assert result.score_comparison == ">="
    assert result.interval_conditioning == "selected_threshold_fixed"
    recall, cutoff = MassRecallAtFDR(alphabet, fdr=fdr_target).find_recall_at_fdr(
        frame.is_correct.to_numpy(), frame.score.to_numpy()
    )
    assert result.score_low == cutoff
    assert result.correct_retained_predictions / result.reference_entries == recall


@pytest.mark.parametrize(
    ("correct", "scores", "emitted", "status_expected", "fdr_target"),
    [
        ([False, False], [2, 1], [True, True], "no_qualifying_cutoff", 0.05),
        ([True, False], [1, 1], [True, True], "no_qualifying_cutoff", 0.05),
        ([True, False], [np.nan, np.nan], [True, True], "no_scored_predictions", 0.05),
        ([False, False], [2, 1], [False, False], "no_scored_predictions", 0.05),
        ([True] * 3 + [False] * 7, [1] * 10, [True] * 10, "no_qualifying_cutoff", 0.7),
    ],
    ids=["incorrect", "mixed-tie", "missing-scores", "empty-predictions", "complement-rounding-rejected"],
)
def test_empty_selection_is_unavailable(make_entries, correct, scores, emitted, status_expected, fdr_target):
    frame = make_entries(correct, scores).assign(emitted=emitted)
    summary, draws = summarize_pseudo_fdr({"model": frame}, fdr_target, num_replicates=32)
    result = summary.iloc[0]
    assert result.retained_predictions == 0
    assert result.correct_retained_predictions == 0
    assert result.selection_status == status_expected
    undefined = [
        "score_low",
        "score_high",
        "precision",
        "precision_cumulative_start",
        "precision_cumulative_end",
        "ci_low",
        "ci_high",
    ]
    assert result[undefined].isna().all()
    assert result.interval_status == "undefined_point"
    assert np.isnan(draws["model"]).all()


def test_interval_export_omits_empty_selections(make_entries, tmp_path, monkeypatch):
    psms = make_entries([True, True, False, False]).assign(dataset=DATASET, species=["one", "one", "two", "two"])
    data = BenchmarkData(
        direct=pd.DataFrame(),
        pooled=pd.DataFrame(),
        table=pd.DataFrame({"model": ["AlphaNovo"], "dataset": DATASET}),
        columns=(RegimeColumn("non-tryptic", ("one",)), RegimeColumn("tryptic", ("two",))),
        regime_curves={},
        totals=(2, 2),
        bootstrap_replicates=5000,
    )
    monkeypatch.setattr(render_benchmark, "SOURCE_ROOT", tmp_path)
    (tmp_path / "psm").mkdir()
    psms.to_csv(tmp_path / "psm" / f"AlphaNovo_{DATASET}.csv", index=False)
    (tmp_path / "cache").mkdir()
    render_benchmark._score_selection_statistics(data, tmp_path, 0.05)

    statistics = pd.read_csv(tmp_path / "statistics.csv")
    intervals = pd.read_csv(tmp_path / "score_intervals.csv")
    assert statistics.retained_predictions.tolist() == [2, 0]
    assert intervals.to_dict("records") == [
        {
            "model": "AlphaNovo",
            "dataset": DATASET,
            "benchmark": 0,
            "species": "one",
            "score_low": 3,
            "score_high": 4,
            "retained_predictions": 2,
            "correct_retained_predictions": 2,
            "precision_cumulative_start": 1.0,
            "precision_cumulative_end": 1.0,
        }
    ]


def test_selection_excludes_nonfinite_scores_and_empty_predictions(make_entries):
    frame = make_entries([True] * 19 + [False, True, True, True, False, False])
    frame.loc[20:, "score"] = [np.nan, np.inf, -np.inf, 1000.0, 0.5]
    frame.loc[23, "emitted"] = False
    summary, _ = summarize_pseudo_fdr({"model": frame}, num_replicates=32)
    result = summary.iloc[0]
    assert result.retained_predictions == 20
    assert result.correct_retained_predictions == 19
    assert result.score_low == 6
    assert result.score_high == 25
    assert result.precision == 0.95
    assert result.reference_entries == 25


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
    assert summary.score_low.tolist() == [probabilities[19], scores_transformed[19]]
    assert summary.score_high.tolist() == [probabilities[0], scores_transformed[0]]
    np.testing.assert_array_equal(draws["probability"], draws["transformed"])


def test_paired_bootstrap_holds_selected_thresholds_fixed(make_entries):
    first = make_entries([True] * 9 + [False] * 2 + [True] * 9 + [False])
    second = first.assign(is_correct=[False] + [True] * 19 + [False])
    frames = {"first": first, "second": second}
    summary, draws = summarize_pseudo_fdr(frames, 0.1, num_replicates=128, seed=42)
    assert summary.score_low.tolist() == [2, 1]
    assert summary.reference_backbones.tolist() == [4, 4]
    assert summary.retained_predictions.tolist() == [20, 21]
    assert summary.correct_retained_predictions.tolist() == [18, 19]
    assert summary.precision.tolist() == [18 / 20, 19 / 21]
    assert summary.interval_status.tolist() == ["estimable", "estimable"]

    # Counts in A, C, D, E order at each model's fixed cutoff.
    weights = np.random.default_rng(42).multinomial(4, [0.25] * 4, size=128)
    expected = {
        "first": (weights @ [5, 4, 4, 5]) / 20,
        "second": (weights @ [4, 5, 5, 5]) / (weights @ [6, 5, 5, 5]),
    }
    for result in summary.itertuples():
        np.testing.assert_array_equal(draws[result.model], expected[result.model])
        np.testing.assert_allclose([result.ci_low, result.ci_high], np.quantile(expected[result.model], [0.025, 0.975]))


@pytest.mark.parametrize(
    ("correct", "status"),
    [([True, False, False, False], "incomplete_support"), ([True] * 4, "degenerate")],
)
def test_unavailable_interval_with_finite_point_estimate(make_entries, correct, status):
    summary, draws = summarize_pseudo_fdr({"model": make_entries(correct)}, 0, num_replicates=128)
    result = summary.iloc[0]
    assert result.precision == 1
    assert result.interval_status == status
    assert np.isnan(result.ci_low)
    assert np.isnan(result.ci_high)
    assert np.isnan(draws["model"]).any() == (status == "incomplete_support")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"input_entry_id": ["0", "0"]}, "unique identities"),
        ({"backbone_id": ["E", "C"]}, "share reference entries"),
        ({"emitted": [False, True]}, "empty predictions cannot be correct"),
    ],
    ids=["duplicate-entries", "differing-references", "correct-abstention"],
)
def test_reject_inconsistent_scored_populations(make_entries, changes, message):
    frame = make_entries([True, False])
    with pytest.raises(ValueError, match=message):
        summarize_pseudo_fdr({"first": frame, "second": frame.assign(**changes)})


def test_reject_empty_scored_inputs(make_entries):
    with pytest.raises(ValueError, match="at least one scored model"):
        summarize_pseudo_fdr({})
    with pytest.raises(ValueError, match="model: scored PSMs must contain"):
        summarize_pseudo_fdr({"model": make_entries([])})


@pytest.mark.parametrize("fdr_target", [-0.1, 1.0, 1.1, np.nan, np.inf])
def test_selection_rejects_invalid_target(make_entries, fdr_target):
    with pytest.raises(ValueError, match="pseudo-FDR|Pseudo-FDR"):
        summarize_pseudo_fdr({"model": make_entries([True])}, fdr_target)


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


@pytest.fixture
def peptide_identity_inputs(make_entries):
    frame = make_entries([True, False, True], [0.9, 0.8, 0.7])
    frame.index = [9, 3, 9]
    frames = {"first": frame, "second": frame.assign(score=[0.1, 0.2, 0.3])}
    identities = pd.concat(
        [
            value[ENTRY_KEYS].assign(model=model, predicted_peptide_id=[f"{model}-A", f"{model}-A|mod", f"{model}-B"])
            for model, value in frames.items()
        ],
        ignore_index=True,
    ).sample(frac=1, random_state=42)
    return frames, identities


def test_attach_peptide_identities_matches_keys_preserving_scored_frames(peptide_identity_inputs):
    frames, identities = peptide_identity_inputs
    attached = attach_peptide_identities(frames, identities)
    assert list(attached) == list(frames)
    for model, frame in frames.items():
        assert "predicted_peptide_id" not in frame
        pd.testing.assert_frame_equal(attached[model].drop(columns="predicted_peptide_id"), frame)
        assert attached[model].predicted_peptide_id.tolist() == [f"{model}-A", f"{model}-A|mod", f"{model}-B"]


@pytest.mark.parametrize("invalid", ["missing", "extra", "duplicate", "wrong-entry", "models", "keys", "column"])
def test_attach_peptide_identities_rejects_inexact_entry_mapping(peptide_identity_inputs, invalid):
    frames, identities = peptide_identity_inputs
    extra = identities.iloc[:1].assign(input_entry_id="extra")
    malformed = {
        "missing": identities.iloc[:-1],
        "extra": pd.concat([identities, extra], ignore_index=True),
        "duplicate": pd.concat([identities, identities.iloc[:1]], ignore_index=True),
        "wrong-entry": pd.concat([extra, identities.iloc[1:]], ignore_index=True),
        "models": identities.assign(model="unknown"),
        "keys": identities.assign(input_entry_id=None),
        "column": identities.drop(columns="predicted_peptide_id"),
    }[invalid]
    with pytest.raises(ValueError, match="[Pp]eptide"):
        attach_peptide_identities(frames, malformed)


def test_attach_peptide_identities_rejects_overwrite(peptide_identity_inputs):
    frames, identities = peptide_identity_inputs
    frames["first"] = frames["first"].assign(predicted_peptide_id="existing")
    with pytest.raises(ValueError, match="already exists"):
        attach_peptide_identities(frames, identities)
