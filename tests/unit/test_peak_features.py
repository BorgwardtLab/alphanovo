"""Tests for engineered peak features."""

import os
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from pyprojroot import here

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import BaseSpectraDataset
from alphanovo.dataset.peak_features import NUM_PEAK_FEATURES, compute_peak_features
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.encoder import SpectrumEncoder
from alphanovo.model.rope import MassBasis


@pytest.fixture(scope="module")
def sample_mzs_intensities():
    """Load real test spectrum data (VHKPHK)."""
    data_dir = here() / "tests/test_data"
    mzs = np.load(os.path.join(data_dir, "vhkphk_mzs.npy"))
    intensities = np.load(os.path.join(data_dir, "vhkphk_intensities.npy"))
    return mzs, intensities


@pytest.mark.parametrize("n_peaks", [1, 10, 100, 800])
def test_shape_and_dtype(n_peaks):
    rng = np.random.default_rng(0)
    mzs = np.sort(rng.uniform(100, 2000, size=n_peaks))
    intensities = rng.uniform(0.01, 1.0, size=n_peaks)
    features = compute_peak_features(mzs, intensities)
    assert features.shape == (n_peaks, NUM_PEAK_FEATURES)
    assert features.dtype == np.float32


def test_single_peak():
    mzs = np.array([500.0])
    intensities = np.array([1.0])
    features = compute_peak_features(mzs, intensities)
    assert features.shape == (1, 8)

    # Global relative intensity = 1.0 (only peak)
    assert features[0, 1] == pytest.approx(1.0)
    # Local significance = 0.0 (local_min == I, so (I/I - 1)/2 = 0)
    assert features[0, 2] == pytest.approx(0.0)
    # Total rank = 0/1 = 0.0 (searchsorted(left) for the only element)
    assert features[0, 3] == pytest.approx(0.0)
    # Local rank = 0.0
    assert features[0, 5] == pytest.approx(0.0)
    # Local relative intensity = 1.0
    assert features[0, 7] == pytest.approx(1.0)


def test_uniform_intensities():
    n = 20
    mzs = np.linspace(100, 200, n)
    intensities = np.ones(n)
    features = compute_peak_features(mzs, intensities)

    # Global relative intensity = 1.0 for all
    np.testing.assert_allclose(features[:, 1], 1.0)
    # Local significance = 0.0 for all (all equal)
    np.testing.assert_allclose(features[:, 2], 0.0)
    # Local relative intensity = 1.0 for all
    np.testing.assert_allclose(features[:, 7], 1.0)


def test_two_peaks_far_apart():
    mzs = np.array([100.0, 300.0])
    intensities = np.array([0.5, 1.0])
    features = compute_peak_features(mzs, intensities, local_window=50.0)

    # Peaks are 200 Da apart, window is ±50 Da, so no overlap
    # Each peak is alone in its local window
    # Local rank = 0.0 (searchsorted of sole element)
    assert features[0, 5] == pytest.approx(0.0)
    assert features[1, 5] == pytest.approx(0.0)
    # Local relative intensity = 1.0 (each is max of its window)
    assert features[0, 7] == pytest.approx(1.0)
    assert features[1, 7] == pytest.approx(1.0)


def test_known_values():
    mzs = np.array([100.0, 150.0, 200.0])
    intensities = np.array([0.25, 1.0, 0.5])
    features = compute_peak_features(mzs, intensities, local_window=50.0, mz_max=2500.0)

    n = 3
    i_max = 1.0
    sorted_i = np.sort(intensities)  # [0.25, 0.5, 1.0]

    # Feature 0: exp(-mz / mz_max)
    expected_0 = np.exp(-mzs / 2500.0)

    # Feature 1: I / max(I)
    expected_1 = intensities / i_max

    # Feature 3: total rank
    expected_3 = np.searchsorted(sorted_i, intensities, side="left") / n

    # Feature 4: total half-rank
    expected_4 = np.searchsorted(sorted_i, intensities / 2.0, side="left") / n

    np.testing.assert_allclose(features[:, 0], expected_0, atol=1e-6)
    np.testing.assert_allclose(features[:, 1], expected_1, atol=1e-6)
    np.testing.assert_allclose(features[:, 3], expected_3, atol=1e-6)
    np.testing.assert_allclose(features[:, 4], expected_4, atol=1e-6)

    # All peaks are within 100 Da of each other with a 50 Da window
    # Peak at 100: window [50, 150] -> includes peaks at 100 and 150
    # Peak at 150: window [100, 200] -> includes all 3 peaks
    # Peak at 200: window [150, 250] -> includes peaks at 150 and 200

    # Peak 0 (mz=100, I=0.25): local window has [0.25, 1.0]
    local_0 = np.array([0.25, 1.0])
    local_0_sorted = np.sort(local_0)
    assert features[0, 5] == pytest.approx(np.searchsorted(local_0_sorted, 0.25, side="left") / 2, abs=1e-6)
    assert features[0, 7] == pytest.approx(0.25 / 1.0, abs=1e-6)

    # Peak 1 (mz=150, I=1.0): local window has [0.25, 1.0, 0.5]
    local_1 = np.array([0.25, 1.0, 0.5])
    local_1_sorted = np.sort(local_1)
    assert features[1, 5] == pytest.approx(np.searchsorted(local_1_sorted, 1.0, side="left") / 3, abs=1e-6)
    assert features[1, 7] == pytest.approx(1.0 / 1.0, abs=1e-6)

    # Peak 2 (mz=200, I=0.5): local window has [1.0, 0.5]
    local_2 = np.array([1.0, 0.5])
    local_2_sorted = np.sort(local_2)
    assert features[2, 5] == pytest.approx(np.searchsorted(local_2_sorted, 0.5, side="left") / 2, abs=1e-6)
    assert features[2, 7] == pytest.approx(0.5 / 1.0, abs=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_value_ranges(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(10, 500)
    mzs = np.sort(rng.uniform(50, 2500, size=n))
    intensities = rng.uniform(0.01, 1.0, size=n)
    features = compute_peak_features(mzs, intensities)

    assert np.all(features >= 0.0), f"Negative values found: {features.min()}"
    assert np.all(features <= 1.0), f"Values > 1.0 found: {features.max()}"


def test_empty_spectrum():
    features = compute_peak_features(np.array([]), np.array([]))
    assert features.shape == (0, 8)
    assert features.dtype == np.float32


def test_zero_intensities():
    n = 10
    mzs = np.linspace(100, 200, n)
    intensities = np.zeros(n)
    features = compute_peak_features(mzs, intensities)
    assert features.shape == (n, 8)
    np.testing.assert_array_equal(features, 0.0)


def test_rank_invariance_to_scaling():
    rng = np.random.default_rng(42)
    mzs = np.sort(rng.uniform(100, 1000, size=50))
    intensities = rng.uniform(0.01, 1.0, size=50)

    features_1x = compute_peak_features(mzs, intensities)
    features_10x = compute_peak_features(mzs, intensities * 10.0)

    # Rank features (3, 4, 5, 6) should be identical regardless of intensity scaling
    np.testing.assert_allclose(features_1x[:, 3], features_10x[:, 3], atol=1e-6)
    np.testing.assert_allclose(features_1x[:, 4], features_10x[:, 4], atol=1e-6)
    np.testing.assert_allclose(features_1x[:, 5], features_10x[:, 5], atol=1e-6)
    np.testing.assert_allclose(features_1x[:, 6], features_10x[:, 6], atol=1e-6)


def test_collator_pads_peak_features(alphabet):
    """Two items with different peak counts collate correctly."""
    ds = BaseSpectraDataset()
    ds._enable_peak_features = True
    ds._columns = ["charge", "precursor_mz_observed", "sequence", "mods", "mod_sites", "nAA", "spec_idx"]
    item_a = ds._build_item(
        {
            "charge": 2,
            "precursor_mz_observed": 400.0,
            "sequence": "PEP",
            "mods": "",
            "mod_sites": "",
            "nAA": 3,
            "spec_idx": 0,
        },
        np.array([100.0, 200.0, 300.0]),
        np.array([1.0, 0.5, 0.25]),
    )
    item_b = ds._build_item(
        {
            "charge": 2,
            "precursor_mz_observed": 500.0,
            "sequence": "PE",
            "mods": "",
            "mod_sites": "",
            "nAA": 2,
            "spec_idx": 1,
        },
        np.array([100.0, 200.0]),
        np.array([1.0, 0.5]),
    )
    collator = Collator(alphabet)
    batch = collator([item_a, item_b])

    assert "peak_features" in batch
    pf = batch["peak_features"]
    assert pf.shape == (2, 3, 8)
    # Shorter item should be zero-padded in the last position
    assert (pf[1, 2, :] == 0.0).all()


def test_build_item_skips_peak_features_when_disabled():
    """Default-disabled datasets must not compute or emit peak features."""
    ds = BaseSpectraDataset()
    assert ds._enable_peak_features is False
    ds._columns = ["charge", "precursor_mz_observed", "sequence", "mods", "mod_sites", "nAA", "spec_idx"]
    item = ds._build_item(
        {
            "charge": 2,
            "precursor_mz_observed": 400.0,
            "sequence": "PEP",
            "mods": "",
            "mod_sites": "",
            "nAA": 3,
            "spec_idx": 0,
        },
        np.array([100.0, 200.0, 300.0]),
        np.array([1.0, 0.5, 0.25]),
    )
    assert "peak_features" not in item


@pytest.fixture
def precursors():
    return torch.tensor([[500.0, 2.0, 251.0], [600.0, 3.0, 201.0]])


def test_encoder_with_peak_features(precursors):
    batch, n_peaks, dim = 2, 10, 32
    encoder = SpectrumEncoder(dim_model=dim, n_layers=1, n_head=2, enable_peak_features=True)

    spectra = torch.rand(batch, n_peaks, 2)
    peak_features = torch.rand(batch, n_peaks, NUM_PEAK_FEATURES)
    latent, mask, encoder_mz, _ = encoder(spectra, precursors, peak_features=peak_features, mass_basis=MassBasis(16))

    assert latent.shape == (batch, n_peaks + 1, dim)
    assert mask.shape == (batch, n_peaks + 1)
    assert encoder_mz.shape == (batch, n_peaks + 1)


def test_encoder_without_peak_features(precursors):
    batch, n_peaks, dim = 2, 10, 32
    encoder = SpectrumEncoder(dim_model=dim, n_layers=1, n_head=2, enable_peak_features=False)

    spectra = torch.rand(batch, n_peaks, 2)
    latent, _mask, _encoder_mz, _ = encoder(spectra, precursors, mass_basis=MassBasis(16))

    assert latent.shape == (batch, n_peaks + 1, dim)
    assert encoder.peak_feature_proj is None


def test_encoder_with_peak_features_and_precursor_pseudo_peak(precursors):
    batch, n_peaks, dim = 2, 10, 32
    encoder = SpectrumEncoder(
        dim_model=dim,
        n_layers=1,
        n_head=2,
        enable_peak_features=True,
        use_precursor_pseudo_peak=True,
    )

    spectra = torch.rand(batch, n_peaks, 2)
    peak_features = torch.rand(batch, n_peaks, NUM_PEAK_FEATURES)
    latent, mask, encoder_mz, _ = encoder(spectra, precursors, peak_features=peak_features, mass_basis=MassBasis(16))

    assert latent.shape == (batch, n_peaks + 2, dim)
    assert mask.shape == (batch, n_peaks + 2)
    assert encoder_mz.shape == (batch, n_peaks + 2)


def test_encoder_disabled_ignores_features(precursors):
    batch, n_peaks, dim = 2, 10, 32
    encoder = SpectrumEncoder(dim_model=dim, n_layers=1, n_head=2, enable_peak_features=False)
    mass_basis = MassBasis(16)

    spectra = torch.rand(batch, n_peaks, 2)
    peak_features = torch.rand(batch, n_peaks, NUM_PEAK_FEATURES)

    torch.manual_seed(0)
    out_with, _, _, _ = encoder(spectra, precursors, peak_features=peak_features, mass_basis=mass_basis)
    torch.manual_seed(0)
    out_without, _, _, _ = encoder(spectra, precursors, peak_features=None, mass_basis=mass_basis)

    torch.testing.assert_close(out_with, out_without)


def test_full_model_forward_with_features(tiny_model_kwargs, create_test_batch):
    model = AlphaNovo(**{**tiny_model_kwargs, "enable_peak_features": True})
    model._trainer = MagicMock()
    model._trainer.precision = "32-true"
    model._trainer.world_size = 1

    batch = create_test_batch(batch_size=2, n_peaks=50, enable_peak_features=True)
    assert "peak_features" in batch

    loss = model.training_step(batch)
    assert loss.isfinite()


def test_full_model_forward_without_features(tiny_model_kwargs, create_test_batch):
    model = AlphaNovo(**{**tiny_model_kwargs, "enable_peak_features": False})
    model._trainer = MagicMock()
    model._trainer.precision = "32-true"
    model._trainer.world_size = 1

    batch = create_test_batch(batch_size=2, n_peaks=50)
    loss = model.training_step(batch)
    assert loss.isfinite()


def test_real_spectrum_features(sample_mzs_intensities):
    """Verify features on real VHKPHK spectrum data."""
    mzs, intensities = sample_mzs_intensities
    features = compute_peak_features(mzs, intensities)
    assert features.shape == (len(mzs), 8)
    assert features.dtype == np.float32
    assert np.all(features >= 0.0)
    assert np.all(features <= 1.0)
