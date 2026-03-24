"""Tests for MS2-only precursor inference utilities."""

import numpy as np
import pytest
from alphabase.constants.atom import MASS_PROTON

from alphanovo.precursor_inference.charge_expansion import (
    expand_fragments_to_charge_hypotheses,
)
from alphanovo.precursor_inference.clustering import merge_bins_to_clusters
from alphanovo.precursor_inference.metrics import rank_of_expected
from alphanovo.precursor_inference.venable import VenableConfig, cross_correlation_candidates


@pytest.fixture
def charge_expansion_inputs():
    mz = np.array([100.0, 200.0], dtype=np.float64)
    intensity = np.array([10.0, 20.0], dtype=np.float64)
    charges = (1, 2, 3)
    return mz, intensity, charges


@pytest.fixture
def bin_width():
    return 0.02


@pytest.fixture
def cc_spectrum():
    mz = np.array([100.0, 400.0, 150.0, 350.0], dtype=np.float64)
    intensity = np.array([10.0, 10.0, 5.0, 5.0], dtype=np.float64)
    return mz, intensity


@pytest.fixture
def candidate_sums():
    return [100.0, 200.0, 300.0]


def test_charge_expansion_correctness(charge_expansion_inputs) -> None:
    mz, intensity, charges = charge_expansion_inputs
    expanded_mz, expanded_intensity = expand_fragments_to_charge_hypotheses(mz, intensity, charges)

    expanded_mz = expanded_mz.reshape(mz.size, len(charges))
    expected = np.array(
        [
            [
                100.0,
                100.0 * 2 - (2 - 1) * MASS_PROTON,
                100.0 * 3 - (3 - 1) * MASS_PROTON,
            ],
            [
                200.0,
                200.0 * 2 - (2 - 1) * MASS_PROTON,
                200.0 * 3 - (3 - 1) * MASS_PROTON,
            ],
        ]
    )

    assert expanded_mz.shape == expected.shape
    assert np.allclose(expanded_mz, expected)
    assert expanded_intensity.shape[0] == mz.size * len(charges)


def test_centroid_merge_stability(bin_width) -> None:
    bins_merge = {50000: 1.0, 50001: 1.0}
    clusters_merge = merge_bins_to_clusters(bins_merge, bin_width=bin_width, ppm_tolerance=20.0)
    assert len(clusters_merge) == 1

    bins_no_merge = {25000: 1.0, 25001: 1.0}
    clusters_no_merge = merge_bins_to_clusters(bins_no_merge, bin_width=bin_width, ppm_tolerance=20.0)
    assert len(clusters_no_merge) == 2


def test_cc_shift_window_correctness(cc_spectrum) -> None:
    mz, intensity = cc_spectrum
    # Precursor at 250 m/z charge 2 -> expected neutral ~498 Da
    # Fragments sum to ~500 Da which is within isolation window
    config = VenableConfig(bin_width=1.0, isolation_window=10.0, noise_threshold_factor=0.5)
    candidates = cross_correlation_candidates(mz, intensity, precursor_mz=250.0, precursor_charge=2, config=config)
    assert candidates
    # neutral_mass = sum - 2H, so sum ~ neutral_mass + 2H ~ 500
    assert abs(candidates[0].neutral_mass + 2 * MASS_PROTON - 500.0) < 1.0


def test_topk_rank_evaluation(candidate_sums) -> None:
    rank = rank_of_expected(candidate_sums, expected_sum=200.0, ppm_tolerance=20.0)
    assert rank == 2
