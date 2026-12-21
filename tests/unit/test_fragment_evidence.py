"""Verify scan selection and fragment extraction on spectra with known answers."""

import numpy as np
import pandas as pd
import pytest

from alphanovo.utils.fragment_evidence import measure_fragments, select_scans

PRECURSOR_MZ = 614.8
MASS_ERROR_PPM = 4.0


@pytest.fixture
def predicted() -> pd.DataFrame:
    """Two measured fragments, one that is never seen and one below the recorded m/z range."""
    return pd.DataFrame(
        {
            "fragment": ["y1(+1)", "b2(+1)", "y3(+1)", "y7(+1)"],
            "library_mz": [60.0, 229.1, 346.2, 774.3],
            "predicted_intensity": [0.1, 0.9, 0.2, 1.0],
        }
    )


@pytest.fixture
def acquisition() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Alternate the target's own window, a wider overlapping one and another target's window over ten cycles."""
    elution = np.exp(-0.5 * ((np.arange(10) - 4) / 2) ** 2)
    windows = [(614.3, 615.3, 1.0), (612.0, 616.0, 7.0), (616.3, 617.3, 7.0)]
    spectra, mz, intensity, peak_count = [], [], [], 0
    for cycle, height in enumerate(elution):
        for lower, upper, scale in windows:
            shifted = np.array([229.1, 774.3]) * (1 + MASS_ERROR_PPM * 1e-6)
            # The second peak lies 100 ppm above b2, outside the tolerance.
            mz.append([100.0, shifted[0], 229.1 * (1 + 1e-4), shifted[1], 1500.0])
            intensity.append([1.0, 900.0 * height * scale, 1e6, 1000.0 * height * scale, 1.0])
            spectra.append((2, 6.0 + cycle * 0.01, lower, upper, peak_count, peak_count + 5))
            peak_count += 5
    columns = ["ms_level", "rt", "isolation_lower_mz", "isolation_upper_mz", "peak_start_idx", "peak_stop_idx"]
    peaks = pd.DataFrame({"mz": np.concatenate(mz), "intensity": np.concatenate(intensity)})
    return pd.DataFrame(spectra, columns=columns), peaks


def test_only_the_window_centred_on_the_precursor_is_used(acquisition):
    spectra, _ = acquisition
    scans = select_scans(spectra, PRECURSOR_MZ, 6.0, 6.045)
    assert scans.isolation_lower_mz.unique().tolist() == [614.3]
    assert len(scans) == 5


def test_fragments_are_measured_within_the_tolerance_and_missing_ones_are_kept(acquisition, predicted):
    spectra, peaks = acquisition
    scans = select_scans(spectra, PRECURSOR_MZ, 6.0, 7.0)
    fragments, xic = measure_fragments(peaks, scans, predicted, tolerance_ppm=20)

    assert fragments.fragment.tolist() == ["b2(+1)", "y3(+1)", "y7(+1)"]
    elution = np.exp(-0.5 * ((np.arange(10) - 4) / 2) ** 2)
    np.testing.assert_allclose(fragments.observed_intensity, [900 * elution.sum(), 0, 1000 * elution.sum()])
    np.testing.assert_allclose(fragments.apex_ppm, [MASS_ERROR_PPM, np.nan, MASS_ERROR_PPM], atol=1e-6)
    np.testing.assert_allclose(fragments.apex_rt_min, [6.04, np.nan, 6.04])
    np.testing.assert_allclose(xic["y7(+1)"], 1000 * elution)


@pytest.mark.parametrize(("precursor_mz", "rt_start"), [(500.0, 6.0), (PRECURSOR_MZ, 8.0)], ids=["mz", "rt"])
def test_a_precursor_that_was_not_isolated_is_rejected(acquisition, precursor_mz, rt_start):
    spectra, _ = acquisition
    with pytest.raises(ValueError, match="No MS2 scan isolates"):
        select_scans(spectra, precursor_mz, rt_start, 9.0)


def test_a_precursor_without_any_fragment_signal_is_rejected(acquisition, predicted):
    spectra, peaks = acquisition
    scans = select_scans(spectra, PRECURSOR_MZ, 6.0, 7.0)
    with pytest.raises(ValueError, match="None of the 1 predicted fragments"):
        measure_fragments(peaks, scans, predicted[predicted.fragment == "y3(+1)"], tolerance_ppm=20)
