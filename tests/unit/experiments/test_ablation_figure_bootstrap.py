"""Recall estimates preserve paired, spectrum-weighted backbone resampling."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.ablations.figures.inference_results import PairedSpectrumCorrectness
from experiments.ablations.figures.peptide_recall import absolute_bootstrap


@pytest.fixture
def panel():
    return PairedSpectrumCorrectness(
        "pooled",
        ("baseline", "removed"),
        (("first", 1), ("second", 1), ("second", 2), ("second", 3)),
        np.asarray(["PEPTLDE", "PEPTLDE", "MASS", "PEPTLDE"]),
        np.asarray([[True, False], [True, False], [False, True], [True, False]]),
        {
            species: {variant: {"training_seed": 3407} for variant in ("baseline", "removed")}
            for species in ("first", "second")
        },
    )


def test_full_cluster_draws_preserve_paired_spectrum_weighted_recall(panel):
    absolute = absolute_bootstrap(panel, replicates=200, seed=42)
    weights = np.random.default_rng(42).multinomial(2, [0.5, 0.5], size=200)
    denominators = weights @ np.asarray([1, 3])
    expected_baseline = weights[:, 1] * 3 / denominators * 100
    expected_removed = weights[:, 0] / denominators * 100
    np.testing.assert_array_equal(absolute.draws, np.column_stack([expected_baseline, expected_removed]))
    assert [row["recall_percent"] for row in absolute.rows] == [75, 25]
    assert all((row["n_spectra"], row["n_groups"]) == (4, 2) for row in absolute.rows)
    assert absolute.metadata["draw_size"] == 2
    assert absolute.metadata["estimand"] == "spectrum_weighted_absolute_peptide_recall"
    assert (absolute.rows[0]["lower_percent"], absolute.rows[0]["upper_percent"]) == (0, 100)
    assert (absolute.rows[1]["lower_percent"], absolute.rows[1]["upper_percent"]) == (0, 100)


def test_identical_models_retain_absolute_sampling_uncertainty(panel):
    identical = replace(panel, correctness=np.repeat(panel.correctness[:, :1], 2, axis=1))
    absolute = absolute_bootstrap(identical, replicates=100)
    np.testing.assert_array_equal(absolute.draws[:, 0], absolute.draws[:, 1])
    assert all(row["lower_percent"] < row["upper_percent"] for row in absolute.rows)
    assert all(row["status"] == "estimable" for row in absolute.rows)


def test_one_cluster_cannot_supply_empirical_interval(panel):
    one_group = replace(panel, backbone_ids=np.repeat("PEPTLDE", len(panel.spectrum_ids)))
    result = absolute_bootstrap(one_group, replicates=20)
    assert all(row["status"] == "insufficient_units" for row in result.rows)
    assert all(np.isnan(row[field]) for row in result.rows for field in ("lower_percent", "upper_percent"))


def test_reference_is_selected_by_name(panel):
    reordered = replace(panel, variants=("removed", "baseline"), correctness=panel.correctness[:, ::-1])
    absolute = absolute_bootstrap(reordered, replicates=100)
    assert [row["is_reference"] for row in absolute.rows] == [False, True]
    assert absolute.rows[1]["recall_percent"] == 75
    assert absolute.rows[1]["status"] == "estimable"
    assert absolute.rows[1]["lower_percent"] < absolute.rows[1]["upper_percent"]
