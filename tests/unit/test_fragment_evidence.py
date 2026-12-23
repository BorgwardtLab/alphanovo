"""Verify scan selection and fragment extraction on spectra with known answers."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from alphanovo.utils.fragment_evidence import discovery_targets, measure_fragments, read_dda_spectrum, select_scans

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
def discovery_report(tmp_path) -> Path:
    """Two acquisitions reuse a spectrum ID, with a second prediction for the same I/L key."""
    data = pd.DataFrame(
        {
            "source_file": ["first.raw", "second.d", "first.raw"],
            "spec_idx": [91, 91, 12],
            "prec_charge": [2.0, 3.0, 2.0],
            "predictions": ["first_predictions.csv", "second_predictions.csv.gz", "first_predictions.csv"],
            "peptide_prediction_detokenized": ["PEPTIDEK", "PEPTIDEK", "PEPTLDEK"],
        }
    )
    data["predictions"] = data.predictions.map(lambda name: str(tmp_path / name))
    path = tmp_path / "spectra.tsv"
    data.to_csv(path, sep="\t", index=False)
    return path


@pytest.fixture
def dda_cache(tmp_path) -> Path:
    """Distinct offsets, scan IDs and retention times expose row-number indexing."""
    folder = tmp_path / "spectra"
    folder.mkdir()
    path = folder / "first.hdf"
    with h5py.File(path, "w") as hdf:
        precursor = hdf.create_group("library/precursor_df")
        precursor["rt"] = [5.0, 8.5]
        precursor["spec_idx"] = [12, 91]
        precursor["flat_frag_start_idx"] = [0, 1]
        precursor["flat_frag_stop_idx"] = [1, 5]
        fragments = hdf.create_group("library/fragment_df")
        fragments["mz"] = [229.1, 800, 229.101, 100, 229.102]
        fragments["intensity"] = [999.0, 2.0, 5.0, 3.0, 7.0]
    return path


def test_dda_targets_keep_every_reported_spectrum_and_its_own_cache(discovery_report):
    rows = discovery_targets(discovery_report, "PEPTIDEK")
    assert rows.spec_idx.tolist() == [91, 91]
    assert rows.charge.tolist() == [2, 3]
    assert [Path(path).name for path in rows.spectrum_file] == ["first.hdf", "second.hdf"]


def test_dda_measures_only_the_selected_spectrum(discovery_report, dda_cache, predicted):
    hit = discovery_targets(discovery_report, "PEPTIDEK").iloc[0]
    assert Path(hit.spectrum_file) == dda_cache
    peaks, scan = read_dda_spectrum(dda_cache, hit.spec_idx)
    fragments, _ = measure_fragments(peaks, scan, predicted, tolerance_ppm=20)
    assert fragments.observed_intensity.tolist() == [7, 0, 0]
    np.testing.assert_allclose(fragments.apex_mz, [229.102, np.nan, np.nan])
    assert fragments.apex_rt_min.iloc[0] == 8.5


def test_missing_spectrum_reports_the_id(dda_cache):
    with pytest.raises(ValueError, match=r"spec_idx 1 .*found 0"):
        read_dda_spectrum(dda_cache, 1)


def test_missing_prediction_is_not_replaced_by_another_peptide(discovery_report):
    with pytest.raises(ValueError, match="No spectra for the exact prediction PEPTIDE "):
        discovery_targets(discovery_report, "PEPTIDE")


def test_dda_does_not_assign_a_modified_spectrum_to_a_plain_sequence(discovery_report):
    rows = pd.read_table(discovery_report)
    rows.loc[0, "peptide_prediction_detokenized"] = "PEP[Carbamidomethyl@C]IDEK"
    rows.loc[0, "peptide_prediction_detokenized_unmodified"] = "PEPCIDEK"
    rows.to_csv(discovery_report, sep="\t", index=False)
    with pytest.raises(ValueError, match="No spectra for the exact prediction PEPCIDEK"):
        discovery_targets(discovery_report, "PEPCIDEK")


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
