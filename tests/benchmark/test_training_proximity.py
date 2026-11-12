"""Minimum distances and precision/recall retain their scientific populations."""

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.training_proximity.distances import nearest_training
from experiments.benchmark.training_proximity.report import (
    KEYS,
    METRICS,
    RELATIVES,
    _attach_intervals,
    align_scores,
    confidence_intervals,
    distance_metrics,
    subset_metrics,
    summarize,
)


@pytest.fixture
def reference():
    return ["KKKKKK", "ACDE", "ACDEFG"]


@pytest.fixture
def scored_psms():
    frame = pd.DataFrame(
        {
            "model": ["AlphaNovo"] * 4,
            "cohort": ["HLA-I"] * 4,
            "species": ["human"] * 4,
            "raw_name": ["run"] * 4,
            "spec_idx": [0, 1, 2, 3],
            "seq_il": ["ACDE", "ACDE", "FGHK", "LMNP"],
            "pep_match": [1, 0, 0, 1],
            "pred_nonempty": [1, 0, 1, 1],
            "aa_target": [4] * 4,
            "aa_predicted": [4, 0, 4, 4],
            "aa_matches": [4, 0, 1, 4],
            "distance_min": [1, 1, 2, 2],
        }
    )
    for column in RELATIVES:
        frame[column] = [True, True, True, False]
    frame["exact"] = False
    frame["edit1"] = [True, True, False, False]
    return frame


@pytest.fixture
def compared_psms(scored_psms):
    return pd.concat([scored_psms, scored_psms.assign(model="InstaNovo+").iloc[::-1]], ignore_index=True)


@pytest.mark.parametrize(
    ("query", "expected"),
    [("ACDE", 0), ("ACDF", 1), ("ACD", 1), ("ACDEF", 1), ("ACGG", 2), ("YYYY", 4)],
)
def test_nearest_training_checks_the_full_reference(reference, query, expected):
    result = nearest_training([query], reference, workers=1)
    assert result.seq_il.tolist() == [query]
    assert result.distance_min.tolist() == [expected]
    assert result.training_witness.tolist() == ["ACDE"]


def test_nearest_training_retains_noncanonical_reference_residues():
    result = nearest_training(["ACDE"], ["ACDU"], workers=1)
    assert result.distance_min.tolist() == [1]
    assert result.training_witness.tolist() == ["ACDU"]


@pytest.mark.parametrize(
    ("selection", "psms", "emitted", "matched", "recall", "precision"),
    [(slice(None), 4, 3, 2, 0.5, 2 / 3), (slice(1, 2), 1, 0, 0, 0.0, 1.0), (slice(0, 0), 0, 0, 0, np.nan, np.nan)],
)
def test_precision_and_recall_keep_their_denominators(
    scored_psms, selection, psms, emitted, matched, recall, precision
):
    result = summarize(scored_psms.iloc[selection])
    assert result["psms"] == psms
    assert result["predictions_emitted"] == emitted
    assert result["psms_matched"] == matched
    assert result["peptide_recall"] == pytest.approx(recall, nan_ok=True)
    assert result["peptide_precision"] == pytest.approx(precision, nan_ok=True)


def test_subsets_overlap_but_each_complement_retains_all_psms(scored_psms):
    result = subset_metrics(scored_psms)
    for relationship in RELATIVES:
        assert result.loc[result.subset.eq(relationship), "psms"].sum() == len(scored_psms)
    selected = result.set_index(["subset", "membership"])
    edit = selected.loc[("edit1", "present")]
    assert edit.psms == 2
    assert edit.backbones == 1
    assert edit.peptide_recall == 0.5
    assert edit.peptide_precision == 1
    assert selected.loc[("shared9", "present"), "psms"] == 3
    assert selected.loc[("unfamiliar", "present"), "psms"] == 1
    assert np.isnan(selected.loc[("exact", "present"), "peptide_recall"])


def test_distance_bins_count_repeated_psms_and_retain_abstentions(scored_psms):
    result = distance_metrics(scored_psms, distance_max_separate=8).set_index("distance_bin")
    assert result.psms.to_dict() == {1: 2, 2: 2}
    assert result.backbones.to_dict() == {1: 1, 2: 2}
    assert result.peptide_recall.to_dict() == {1: 0.5, 2: 0.5}
    assert result.peptide_precision.to_dict() == {1: 1.0, 2: 0.5}


def test_tail_bin_pools_psms_before_metrics_and_bootstrap(scored_psms):
    scored_psms["distance_min"] = [9, 9, 12, 8]
    points = distance_metrics(scored_psms, distance_max_separate=8)
    intervals = confidence_intervals(scored_psms, replicates=512, seed=42, distance_max_separate=8)
    result = _attach_intervals(points, intervals).set_index("distance_bin")
    assert result.psms.to_dict() == {8: 1, 9: 3}
    assert result.backbones.to_dict() == {8: 1, 9: 2}
    assert result.distance_label.to_dict() == {8: "8", 9: ">8"}
    assert result.loc[9, "peptide_recall"] == pytest.approx(1 / 3)
    assert result.loc[9, "peptide_precision"] == 0.5
    assert set(intervals.loc[intervals.stratum.str.startswith("distance:"), "stratum"]) == {"distance:8", "distance:9"}
    assert scored_psms.distance_min.tolist() == [9, 9, 12, 8]


@pytest.mark.parametrize("backbone", ["ACDE", "ACDU", "ACDO"])
def test_model_scores_align_by_psm_identity(scored_psms, backbone):
    scored_psms.loc[:1, "seq_il"] = backbone
    result = align_scores(scored_psms.iloc[::-1], scored_psms, "AlphaNovo")
    pd.testing.assert_frame_equal(result, scored_psms)


@pytest.mark.parametrize("change", ["missing", "duplicate", "reference", "model"])
def test_model_comparisons_reject_changed_populations(scored_psms, change):
    changed = scored_psms.copy()
    if change == "missing":
        changed = changed.iloc[1:]
    elif change == "duplicate":
        changed.loc[1, KEYS] = changed.loc[0, KEYS]
    elif change == "reference":
        changed.loc[0, "seq_il"] = "YYYY"
    else:
        changed["model"] = "InstaNovo+"
    with pytest.raises(AssertionError):
        align_scores(changed, scored_psms, "AlphaNovo")


def test_intervals_pair_models_and_cluster_repeated_peptides(compared_psms):
    original = confidence_intervals(compared_psms, replicates=512, seed=42, distance_max_separate=8)
    expanded = pd.concat([compared_psms] * 20, ignore_index=True)
    expanded = expanded.sort_values(["model", *KEYS]).reset_index(drop=True)
    expanded["spec_idx"] = expanded.groupby("model").cumcount()
    repeated = confidence_intervals(expanded, replicates=512, seed=42, distance_max_separate=8)
    columns = [f"{metric}{suffix}" for metric in METRICS for suffix in ("", "_lo", "_hi", "_interval_status")]
    pd.testing.assert_frame_equal(original[columns], repeated[columns])
    left = original.loc[original.model.eq("AlphaNovo"), ["stratum", *columns]].reset_index(drop=True)
    right = original.loc[original.model.eq("InstaNovo+"), ["stratum", *columns]].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)
    subsets = _attach_intervals(subset_metrics(compared_psms), original)
    whole = subsets.loc[subsets.subset.eq("all")]
    assert whole.psms.eq(4).all()
    assert whole.backbones.eq(3).all()
    assert whole.peptide_recall.eq(0.5).all()
    assert whole.peptide_precision.eq(2 / 3).all()
    assert whole.peptide_recall_interval_status.eq("estimable").all()
    empty = subsets.loc[subsets.subset.eq("exact") & subsets.membership.eq("present")]
    assert empty.peptide_recall_interval_status.eq("empty_subset").all()
    assert empty.peptide_recall_lo.isna().all()
    distance = _attach_intervals(distance_metrics(compared_psms, distance_max_separate=8), original)
    singleton = distance.loc[distance.distance_bin.eq(1)]
    assert singleton.peptide_recall_interval_status.eq("insufficient_units").all()
    assert singleton.peptide_recall_lo.isna().all()


def test_intervals_reject_model_specific_bins(compared_psms):
    compared_psms.loc[compared_psms.model.eq("InstaNovo+"), "distance_min"] += 1
    with pytest.raises(AssertionError, match="same ordered reference PSMs and bins"):
        confidence_intervals(compared_psms, replicates=32, seed=42, distance_max_separate=8)
