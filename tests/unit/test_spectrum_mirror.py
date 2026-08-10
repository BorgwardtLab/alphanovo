"""Unit tests for alphanovo.utils.spectrum_mirror."""

import h5py
import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

mpl.use("Agg")

from alphanovo.utils.spectrum_mirror import (
    extract_experimental_peaks,
    iter_predicted_fragments,
    localize_variant,
    match_fragments,
    mirror_plot,
    spectral_angle,
    theoretical_by_ions,
)


@pytest.fixture
def frag_dfs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predicted fragments for a 4-residue peptide (3 backbone cleavages)."""
    frag_mz = pd.DataFrame(
        {"b_z1": [100.0, 200.0, 300.0], "y_z1": [400.0, 500.0, 600.0]},
    )
    frag_intensity = pd.DataFrame(
        {"b_z1": [0.5, 1.0, 0.2], "y_z1": [0.8, 0.3, 0.0]},
    )
    return frag_mz, frag_intensity


@pytest.fixture
def speclib_hdf(tmp_path) -> str:
    """A minimal speclib HDF with two precursors and flat fragment arrays."""
    path = str(tmp_path / "lib.hdf")
    with h5py.File(path, "w") as handle:
        precursors = handle.create_group("library/precursor_df")
        precursors.create_dataset("spec_idx", data=np.array([3, 9]))
        precursors.create_dataset("flat_frag_start_idx", data=np.array([0, 2]))
        precursors.create_dataset("flat_frag_stop_idx", data=np.array([2, 5]))
        handle.create_dataset("library/fragment_df/mz", data=np.array([100.0, 200.0, 300.0, 400.0, 500.0]))
        handle.create_dataset("library/fragment_df/intensity", data=np.array([1.0, 0.5, 0.9, 0.2, 0.7]))
    return path


def test_spectral_angle_identical_and_orthogonal():
    assert spectral_angle(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])) == pytest.approx(1.0)
    assert spectral_angle(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)


def test_extract_experimental_peaks_selects_correct_slice(speclib_hdf):
    mz, intensity = extract_experimental_peaks(speclib_hdf, 9)
    assert mz.tolist() == [300.0, 400.0, 500.0]
    assert intensity.tolist() == [0.9, 0.2, 0.7]


def test_extract_experimental_peaks_missing_returns_empty(speclib_hdf):
    mz, intensity = extract_experimental_peaks(speclib_hdf, 999)
    assert mz.size == 0
    assert intensity.size == 0


def test_iter_predicted_fragments_labels_and_skips_zeros(frag_dfs):
    frag_mz, frag_intensity = frag_dfs
    fragments = list(iter_predicted_fragments(frag_mz, frag_intensity))
    labels = {label for _mz, _intensity, label, _series in fragments}
    # 4-residue peptide -> b1,b2,b3 and y3,y2 (y1 has zero intensity and is skipped)
    assert labels == {"b1", "b2", "b3", "y3", "y2"}
    assert all(intensity > 0 for _mz, intensity, _label, _series in fragments)


def test_match_fragments_perfect_match_scores_one(frag_dfs):
    frag_mz, frag_intensity = frag_dfs
    # experimental peaks exactly at predicted m/z (b1,b2,b3,y3,y2), intensities proportional
    exp_mz = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    exp_intensity = np.array([0.5, 1.0, 0.2, 0.8, 0.3]) * 1000.0
    result = match_fragments(exp_mz, exp_intensity, frag_mz, frag_intensity)
    assert result.spectral_angle == pytest.approx(1.0, abs=1e-6)
    assert result.matched_intensity_fraction == pytest.approx(1.0)
    assert result.labels[0] == ("b1", "b")


def test_match_fragments_respects_ppm_tolerance(frag_dfs):
    frag_mz, frag_intensity = frag_dfs
    # 200 ppm off at m/z 100 => 0.02 Da, outside the default 20 ppm window
    exp_mz = np.array([100.02])
    exp_intensity = np.array([1.0])
    result = match_fragments(exp_mz, exp_intensity, frag_mz, frag_intensity, tolerance_ppm=20.0)
    assert result.labels == {}


def test_mirror_plot_returns_axes_and_match(frag_dfs):
    frag_mz, frag_intensity = frag_dfs
    exp_mz = np.array([100.0, 200.0, 300.0, 400.0, 123.4])
    exp_intensity = np.array([0.5, 1.0, 0.2, 0.8, 0.1])
    ax, match = mirror_plot(exp_mz, exp_intensity, frag_mz, frag_intensity, peptide="PEPK", charge=2)
    assert ax.get_ylim()[0] < 0 < ax.get_ylim()[1]
    assert 0.0 <= match.spectral_angle <= 1.0
    assert 123.4 not in {exp_mz[i] for i in match.labels}


def test_theoretical_by_ions_known_masses():
    ions = theoretical_by_ions("AK", max_charge=1)
    assert ions[("b", 1, 1)] == pytest.approx(72.0444, abs=1e-3)
    assert ions[("y", 1, 1)] == pytest.approx(147.1128, abs=1e-3)


def test_localize_variant_supports_called_hypothesis():
    # a spectrum containing exactly the called sequence's ions must localize to "called"
    called, alternative = "TGYSARIEPK", "TGYSTRIEPK"  # differ at position 5 (A vs T)
    ions = theoretical_by_ions(called, max_charge=1)
    exp_mz = np.array(sorted(ions.values()))
    result = localize_variant(exp_mz, np.ones_like(exp_mz), called, alternative, variant_position=5)
    assert result.supported == "called"
    assert result.called_spanning_matches > 0
    assert result.alternative_spanning_matches == 0


def test_localize_variant_rejects_bad_inputs():
    with pytest.raises(ValueError):
        localize_variant(np.array([100.0]), np.array([1.0]), "AAA", "AA", 2)
    with pytest.raises(ValueError):
        localize_variant(np.array([100.0]), np.array([1.0]), "AAA", "AGA", 3)
