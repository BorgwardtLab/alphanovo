"""Unit tests for Venable cross-correlation precursor inference."""

import numpy as np
import pytest
from alphabase.constants.atom import MASS_ISOTOPE, MASS_PROTON

from alphanovo.precursor_inference.charge_deconvolution import (
    DeconvolutionConfig,
    convert_to_z1,
    deconvolve_fragments,
    detect_isotope_charges,
)
from alphanovo.precursor_inference.venable import (
    VenableConfig,
    analyze_spectrum,
    bin_spectrum_sparse,
    compute_expected_neutral_mass,
    compute_pair_sum_histogram,
    compute_ppm_error,
    find_correlation_maxima,
    refine_with_centroid,
    sum_bins_to_neutral_mass,
)


@pytest.fixture
def default_deconv_config():
    return DeconvolutionConfig()


@pytest.fixture
def default_venable_config():
    return VenableConfig()


@pytest.fixture
def z1_isotope_pair():
    """Peak at 500 Da with M+1 at +1.003 Da spacing, z=1."""
    return (
        np.array([500.0, 501.003]),
        np.array([1000.0, 500.0]),
    )


@pytest.fixture
def z2_isotope_pair():
    """Peak at 500 Da with M+1 at half C13 spacing, z=2."""
    spacing = MASS_ISOTOPE / 2
    return (
        np.array([500.0, 500.0 + spacing]),
        np.array([1000.0, 600.0]),
    )


@pytest.fixture
def complementary_pair():
    """Fragments at 400 and 600 Da summing to 1000 Da, plus noise."""
    return (
        np.array([400.0, 600.0, 300.0, 200.0]),
        np.array([10000.0, 10000.0, 1000.0, 500.0]),
    )


@pytest.fixture
def single_peak_cc():
    """Cross-correlation array with one clear maximum at index 2."""
    return np.array([1.0, 2.0, 10.0, 3.0, 1.0])


@pytest.fixture
def two_peak_cc():
    """Cross-correlation array with two separated maxima."""
    return np.array([1.0, 10.0, 1.0, 1.0, 8.0, 1.0])


@pytest.fixture
def symmetric_cc():
    """Symmetric cross-correlation peak centered at index 5."""
    return np.array([0, 0, 0, 1, 5, 10, 5, 1, 0, 0], dtype=np.float64)


@pytest.fixture
def asymmetric_cc():
    """Asymmetric cross-correlation peak, heavier on the right."""
    return np.array([0, 0, 0, 1, 5, 10, 8, 4, 0, 0], dtype=np.float64)


class TestComputeExpectedNeutralMass:
    @pytest.mark.parametrize(
        ("charge", "expected"),
        [
            (1, 500.0 - MASS_PROTON),
            (2, 1000.0 - 2 * MASS_PROTON),
            (3, 1500.0 - 3 * MASS_PROTON),
        ],
    )
    def test_charge_states(self, charge, expected):
        assert abs(compute_expected_neutral_mass(500.0, charge) - expected) < 1e-6


class TestComputePpmError:
    def test_exact_match(self):
        assert compute_ppm_error(1000.0, 1000.0) == 0.0

    @pytest.mark.parametrize(
        ("observed", "expected_ppm"),
        [
            (1000.01, 10.0),
            (1000.02, 20.0),
        ],
    )
    def test_known_errors(self, observed, expected_ppm):
        assert abs(compute_ppm_error(observed, 1000.0) - expected_ppm) < 1e-6


class TestDetectIsotopeCharges:
    def test_single_peak_defaults_z1(self, default_deconv_config):
        mz = np.array([500.0])
        intensity = np.array([1000.0])
        result = detect_isotope_charges(mz, intensity, default_deconv_config)
        assert result[0] == 1

    def test_z1_with_isotope(self, z1_isotope_pair, default_deconv_config):
        mz, intensity = z1_isotope_pair
        result = detect_isotope_charges(mz, intensity, default_deconv_config)
        assert result[0] == 1

    def test_z2_isotope_pattern(self, z2_isotope_pair, default_deconv_config):
        mz, intensity = z2_isotope_pair
        result = detect_isotope_charges(mz, intensity, default_deconv_config)
        assert result[0] == 2


class TestConvertToZ1:
    @pytest.mark.parametrize(
        ("charge", "expected"),
        [
            (1, 500.0),
            (2, 500.0 * 2 - MASS_PROTON),
            (3, 500.0 * 3 - 2 * MASS_PROTON),
        ],
    )
    def test_charge_conversion(self, charge, expected):
        mz = np.array([500.0])
        charges = np.array([charge], dtype=np.int32)
        result = convert_to_z1(mz, charges)
        assert abs(result[0] - expected) < 1e-6


class TestDeconvolveFragments:
    def test_all_z1_unchanged(self):
        mz = np.array([200.0, 300.0, 400.0])
        intensity = np.array([100.0, 200.0, 300.0])
        config = DeconvolutionConfig(max_fragment_charge=1)

        mz_z1, int_out, charges = deconvolve_fragments(mz, intensity, config)

        np.testing.assert_array_almost_equal(mz_z1, mz)
        np.testing.assert_array_almost_equal(int_out, intensity)
        assert all(c == 1 for c in charges)

    def test_empty_input(self, default_deconv_config):
        mz_z1, int_out, charges = deconvolve_fragments(np.array([]), np.array([]), default_deconv_config)
        assert len(mz_z1) == 0
        assert len(int_out) == 0
        assert len(charges) == 0


class TestBinSpectrumSparse:
    def test_single_peak(self):
        mz = np.array([500.0])
        intensity = np.array([1000.0])
        indices, weights = bin_spectrum_sparse(mz, intensity, 0.02)

        expected_bin = int(np.float32(500.0) / np.float32(0.02))
        pos = np.searchsorted(indices, expected_bin)
        assert abs(weights[pos] - np.log1p(1000.0)) < 1e-6

    def test_multiple_peaks_same_bin(self):
        mz = np.array([500.0, 500.01])
        intensity = np.array([1000.0, 500.0])
        indices, weights = bin_spectrum_sparse(mz, intensity, 0.02)

        expected_bin = int(np.float32(500.0) / np.float32(0.02))
        pos = np.searchsorted(indices, expected_bin)
        assert abs(weights[pos] - (np.log1p(1000.0) + np.log1p(500.0))) < 1e-6

    def test_empty_input(self):
        indices, weights = bin_spectrum_sparse(np.array([]), np.array([]), 0.02)
        assert len(indices) == 0
        assert len(weights) == 0


class TestComputePairSumHistogram:
    def test_perfect_complementary_pair(self):
        bin_indices = np.array([100, 200], dtype=np.int64)
        bin_weights = np.array([5.0, 3.0])
        histogram = compute_pair_sum_histogram(bin_indices, bin_weights, 290, 310)

        assert histogram[300 - 290] == 5.0 * 3.0 * 2

    def test_empty_bins(self):
        histogram = compute_pair_sum_histogram(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 0, 100)
        assert np.sum(histogram) == 0


class TestFindCorrelationMaxima:
    def test_single_maximum(self, single_peak_cc):
        maxima = find_correlation_maxima(single_peak_cc, threshold_factor=2.0)
        assert 2 in maxima

    def test_multiple_maxima(self, two_peak_cc):
        maxima = find_correlation_maxima(two_peak_cc, threshold_factor=2.0, min_separation=2)
        assert len(maxima) == 2
        assert 1 in maxima
        assert 4 in maxima

    def test_subthreshold_ignored(self):
        cc = np.array([1.0, 1.5, 1.0, 1.0])
        assert len(find_correlation_maxima(cc, threshold_factor=2.0)) == 0


class TestRefineWithCentroid:
    def test_symmetric_peak(self, symmetric_cc):
        result = refine_with_centroid(symmetric_cc, 5, window=2)
        assert abs(result - 5.0) < 0.1

    def test_asymmetric_peak_shifts_right(self, asymmetric_cc):
        result = refine_with_centroid(asymmetric_cc, 5, window=2)
        assert result > 5.0


class TestSumBinsToNeutralMass:
    def test_conversion(self):
        result = sum_bins_to_neutral_mass(50000, 0.02)
        expected = (50000 + 0.5) * 0.02 - 2 * MASS_PROTON
        assert abs(result - expected) < 1e-6


class TestAnalyzeSpectrum:
    def test_complementary_pair_detected(self, complementary_pair):
        mz, intensity = complementary_pair
        config = VenableConfig(
            isolation_window=3.0,
            noise_threshold_factor=1.5,
        )

        result = analyze_spectrum(mz, intensity, 500.0, 2, config)

        assert result.n_peaks_raw == 4
        assert len(result.candidates) > 0
        expected_neutral = 1000.0 - 2 * MASS_PROTON
        assert any(compute_ppm_error(c.neutral_mass, expected_neutral) < 50 for c in result.candidates)

    def test_empty_spectrum(self):
        result = analyze_spectrum(np.array([]), np.array([]), 500.0, 2)

        assert result.n_peaks_raw == 0
        assert len(result.candidates) == 0
        assert not result.matches_ms1

    def test_single_peak(self):
        result = analyze_spectrum(np.array([500.0]), np.array([1000.0]), 500.0, 2)
        assert result.n_peaks_raw == 1


class TestVenableConfig:
    def test_default_values(self, default_venable_config):
        assert default_venable_config.bin_width == 0.02
        assert default_venable_config.centroid_window == 3
        assert default_venable_config.noise_threshold_factor == 2.0
        assert default_venable_config.isolation_window == 2.0
        assert default_venable_config.ppm_tolerance == 20.0
        assert default_venable_config.max_fragment_charge == 3

    def test_custom_values(self):
        config = VenableConfig(bin_width=0.01, isolation_window=3.0)
        assert config.bin_width == 0.01
        assert config.isolation_window == 3.0
