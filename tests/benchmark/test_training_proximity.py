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
    _distance_groups,
    _subset_masks,
    confidence_intervals,
)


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


def test_nearest_training_checks_the_full_reference():
    result = nearest_training(["ACDEFG", "ACDEF"], ["KKKKKK", "ACDE", "ACDEFG"], workers=1)
    assert result.seq_il.tolist() == ["ACDEFG", "ACDEF"]
    assert result.distance_min.tolist() == [0, 1]
    # The second query is one edit from either of the last two training backbones.
    assert result.training_witness.tolist() == ["ACDEFG", "ACDE"]


def test_nearest_training_retains_noncanonical_reference_residues():
    result = nearest_training(["ACDE"], ["ACDU"], workers=1)
    assert result.distance_min.tolist() == [1]
    assert result.training_witness.tolist() == ["ACDU"]


def test_subsets_overlap_but_each_complement_retains_all_psms(scored_psms):
    masks = {(metadata["subset"], metadata["membership"]): mask for metadata, mask in _subset_masks(scored_psms)}
    for relationship in RELATIVES:
        pd.testing.assert_series_equal(masks[relationship, "present"], ~masks[relationship, "absent"])
    assert masks["edit1", "present"].tolist() == [True, True, False, False]
    assert masks["shared9", "present"].tolist() == [True, True, True, False]
    assert masks["unfamiliar", "present"].tolist() == [False, False, False, True]


def test_tail_bin_pools_psms_before_bootstrap(scored_psms):
    scored_psms["distance_min"] = [9, 9, 12, 8]
    groups = list(_distance_groups(scored_psms, distance_max_separate=8))
    assert [(metadata["distance_label"], group.spec_idx.tolist()) for metadata, group in groups] == [
        ("8", [3]),
        (">8", [0, 1, 2]),
    ]
    intervals = confidence_intervals(scored_psms, replicates=512, seed=42, distance_max_separate=8).set_index("stratum")
    tail = intervals.loc["distance:9"]
    assert tail.n_psms == 3
    assert tail.n_backbones == 2
    assert tail.peptide_recall == pytest.approx(1 / 3)
    assert tail.peptide_precision == 0.5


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


def test_attach_intervals_retains_empty_and_singleton_groups(scored_psms):
    intervals = confidence_intervals(scored_psms, replicates=512, seed=42, distance_max_separate=8)
    points = pd.DataFrame(
        {
            "model": "AlphaNovo",
            "cohort": "HLA-I",
            "stratum": ["subset:all:all", "subset:exact:present", "distance:1"],
            "psms": [4, 0, 2],
            "backbones": [3, 0, 1],
            "peptide_recall": [0.5, np.nan, 0.5],
            "peptide_precision": [2 / 3, np.nan, 1.0],
        }
    )
    result = _attach_intervals(points, intervals)
    assert result.peptide_recall_interval_status.tolist() == ["estimable", "empty_subset", "insufficient_units"]
    assert result.peptide_recall_lo.isna().tolist() == [False, True, True]


def test_intervals_reject_model_specific_bins(compared_psms):
    compared_psms.loc[compared_psms.model.eq("InstaNovo+"), "distance_min"] += 1
    with pytest.raises(AssertionError, match="same ordered reference PSMs and bins"):
        confidence_intervals(compared_psms, replicates=32, seed=42, distance_max_separate=8)
