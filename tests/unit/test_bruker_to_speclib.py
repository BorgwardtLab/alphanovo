"""Tests for reading Bruker timsTOF folders."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from alphabase.spectral_library.flat import SpecLibFlat
from scipy.special import factorial

from alphanovo.errors import AcquisitionNotDataDependent, InputFileError
from alphanovo.utils.converters import bruker_to_speclib
from alphanovo.utils.converters.bruker_to_speclib import (
    BrukerParser,
    centroid_peaks,
    fit_calibration,
    isotope_charge,
    open_library_calibration,
    read_tdf_tables,
)
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

ISOTOPE_SPACING = 1.00335


@pytest.fixture
def library(write_bruker_folder, tmp_path) -> SpecLibFlat:
    """Library read from the synthetic acquisition."""
    BrukerParser.process_single_file(write_bruker_folder(), tmp_path)
    library = SpecLibFlat()
    library.load_hdf(str(tmp_path / "run.hdf"))
    return library


def test_spectra_sum_the_pasef_frames_of_each_precursor(library):
    precursors = library.precursor_df
    spectra = [
        library.fragment_df.iloc[start:stop][["mz", "intensity"]].round(2).to_numpy().tolist()
        for start, stop in zip(precursors["flat_frag_start_idx"], precursors["flat_frag_stop_idx"], strict=True)
    ]

    assert precursors["spec_idx"].tolist() == [7, 8, 9]
    assert spectra == [[[200.0, 15.0], [300.0, 20.0], [350.0, 7.0]], [[400.0, 70000.0]], [[500.0, 40.0]]]
    assert precursors["rt"].tolist() == [2.0, 2.0, 3.0]
    assert precursors[list(ISOLATION_WINDOW_COLUMNS)].to_numpy().tolist() == [
        [450.5, 1.0, 1.0],
        [600.5, 1.0, 1.0],
        [700.0, 1.0, 1.0],
    ]
    assert set(precursors["source_file"]) == {"run.d"}


def test_missing_charge_is_imputed_only_from_a_clear_isotope_pattern(library):
    precursors = library.precursor_df

    np.testing.assert_equal(precursors["charge"].to_numpy(), [2.0, 2.0, np.nan])
    assert precursors["charge_imputed"].tolist() == [False, True, False]
    np.testing.assert_allclose(precursors["precursor_mz_observed"], [450.0, 600.0, 700.0], atol=1e-3)


@pytest.mark.parametrize(
    ("charge", "isotopes_below"), [(charge, below) for charge in range(1, 6) for below in range(charge + 1)]
)
def test_isotope_charge_finds_the_monoisotopic_peak(charge, isotopes_below):
    monoisotopic_mz = 700.0
    isotopes = np.arange(8)
    mz = monoisotopic_mz + isotopes * ISOTOPE_SPACING / charge
    heavy_isotopes_mean = 0.000594 * charge * monoisotopic_mz
    intensity = heavy_isotopes_mean**isotopes / factorial(isotopes)

    charge_found, mz_found = isotope_charge(mz, intensity, mz[isotopes_below])

    assert charge_found == charge
    assert mz_found == pytest.approx(monoisotopic_mz, abs=1e-3)


def test_isotope_charge_abstains_when_two_charges_fit():
    mz = np.array([500.0, 500.5, 501.0033])

    assert np.isnan(isotope_charge(mz, np.array([10.0, 3.0, 6.0]), 500.0)).all()


def test_isotope_charge_abstains_without_isotope_peaks():
    assert np.isnan(isotope_charge(np.array([700.0]), np.array([10.0]), 700.0)).all()
    assert np.isnan(isotope_charge(np.array([]), np.array([]), 700.0)).all()
    assert np.isnan(isotope_charge(np.array([700.0, 700.5017]), np.array([100.0, 10.0]), 700.0)).all()


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"software": "Bruker otofControl", "mz_range": (105.02, 1594.9)},
        {"calibrant_mz_range": (410.0, 590.0), "calibrant_count": 20},
    ],
)
def test_calibration_is_learned_from_the_recorded_precursors(write_bruker_folder, changes):
    folder = write_bruker_folder(**changes)
    metadata, frames, windows = read_tdf_tables(folder)
    precursors = windows.drop_duplicates("Precursor")
    misrecorded = np.where(precursors["Precursor"] % 10 == 0, 1.0001, 1.0)
    precursors = precursors.assign(LargestPeakMz=precursors["LargestPeakMz"] * misrecorded)
    mz = np.array([150.0, 300.0, 800.0, 1500.0])

    curve = fit_calibration(folder, metadata, frames, precursors)

    np.testing.assert_allclose(curve((np.sqrt(mz) - 10) / 5e-5) ** 2, mz, rtol=1e-5)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"mz_range": (100.5, 1600.5)}, "precursors have an MS1 peak at their recorded m/z"),
        ({"calibrant_count": 5}, "9 precursors to calibrate m/z with; at least 20 are needed"),
        (
            {
                "software": "Bruker otofControl",
                "mz_range": (105.02, 1594.9),
                "calibrant_mz_range": (600.0, 650.0),
                "calibrant_count": 20,
            },
            "precursors cover too little of the m/z range",
        ),
    ],
)
def test_failed_calibration_is_rejected(write_bruker_folder, tmp_path, changes, message):
    with pytest.raises(InputFileError, match=message):
        BrukerParser.process_single_file(write_bruker_folder(**changes), tmp_path)


def test_inconsistent_precursors_are_not_calibrated(write_bruker_folder):
    folder = write_bruker_folder()
    metadata, frames, windows = read_tdf_tables(folder)
    precursors = windows.drop_duplicates("Precursor")
    precursors = precursors.assign(LargestPeakMz=precursors["LargestPeakMz"] + np.tile([-0.1, 0.1], 62))

    with pytest.raises(InputFileError, match="ppm from the best curve"):
        fit_calibration(folder, metadata, frames, precursors)


@pytest.fixture
def bruker_library(monkeypatch) -> SimpleNamespace:
    """Stand-in for Bruker's library, whose m/z are the index in frame 2 and twice the index in frame 3."""

    def tims_index_to_mz(handle, frame, indices, mz, count):
        for position in range(count):
            mz[position] = indices[position] * (frame - 1)
        return library.success

    def tims_get_last_error_string(message, length):
        message.value = b"damaged calibration"

    @contextmanager
    def open_bruker_d_folder(folder):
        yield library, library.handle

    thread_counts = []
    library = SimpleNamespace(
        handle=1,
        success=1,
        tims_set_num_threads=thread_counts.append,
        thread_counts=thread_counts,
        tims_index_to_mz=tims_index_to_mz,
        tims_get_last_error_string=tims_get_last_error_string,
    )
    monkeypatch.setattr(bruker_to_speclib, "BRUKER_LIBRARY_AVAILABLE", True)
    monkeypatch.setattr(bruker_to_speclib, "open_bruker_d_folder", open_bruker_d_folder)
    return library


def test_bruker_library_calibrates_spectra_with_their_first_frame(
    write_bruker_folder, bruker_library, monkeypatch, tmp_path
):
    folder = write_bruker_folder()
    monkeypatch.setattr(bruker_to_speclib, "BRUKER_LIBRARY_AVAILABLE", True)

    BrukerParser.process_single_file(folder, tmp_path)

    library = SpecLibFlat()
    library.load_hdf(str(tmp_path / "run.hdf"))
    indices = (np.sqrt([200.0, 300.0, 350.0, 400.0, 500.0]) - 10) / 5e-5
    np.testing.assert_allclose(library.fragment_df["mz"], indices * [1, 1, 1, 1, 2], atol=1)
    assert bruker_library.thread_counts == [1, torch.get_num_threads()]


def test_patterns_select_only_what_the_converter_reads(write_bruker_folder, tmp_path):
    folder = write_bruker_folder()
    (tmp_path / "small.mgf").touch()
    (tmp_path / "._run.d").touch()

    assert BrukerParser.resolve_file_patterns([str(tmp_path / "*")]) == [folder]
    assert set(MGFParser.resolve_file_patterns([str(tmp_path / "*")])) == {tmp_path / "small.mgf", tmp_path / "._run.d"}


@pytest.mark.parametrize("failure", ["handle", "success"])
def test_errors_of_the_bruker_library_are_raised(bruker_library, tmp_path, failure):
    setattr(bruker_library, failure, 0)

    with (
        pytest.raises(InputFileError, match=r"cannot read .*run\.d: damaged calibration"),
        open_library_calibration(tmp_path / "run.d") as tof_to_mz,
    ):
        tof_to_mz(np.array([1.0]), 2)


def test_centroids_separate_neighbouring_peaks():
    centroid_tof, centroid_intensity = centroid_peaks(
        np.array([100, 101, 102, 105, 106, 107]), np.array([10.0, 40.0, 10.0, 5.0, 20.0, 5.0])
    )

    assert centroid_tof.tolist() == [101.0, 106.0]
    assert centroid_intensity.tolist() == [60.0, 30.0]


@pytest.mark.parametrize("msms_type", [9, 10])
def test_other_acquisition_modes_are_rejected(write_bruker_folder, tmp_path, msms_type):
    with pytest.raises(AcquisitionNotDataDependent, match=r"run\.d: 3 of 3 MS2 frames are not ddaPASEF"):
        BrukerParser.process_single_file(write_bruker_folder(msms_type=msms_type), tmp_path)


def test_unreadable_folders_are_rejected(write_bruker_folder, tmp_path):
    with pytest.raises(InputFileError, match="TimsCompressionType 1"):
        BrukerParser.process_single_file(write_bruker_folder("old.d", compression_type=1), tmp_path)
    (tmp_path / "agilent.d").mkdir()
    with pytest.raises(InputFileError, match=r"holds no analysis\.tdf"):
        BrukerParser.process_single_file(tmp_path / "agilent.d", tmp_path)


def test_converter_command_accepts_folders(write_bruker_folder, tmp_path):
    folders = [write_bruker_folder("run1.d"), write_bruker_folder("run[12] 50% #1?.d")]

    for folder in folders:
        assert BrukerParser.resolve_file_patterns([str(folder)]) == [folder]
        assert BrukerParser.process_single_file(folder, tmp_path) == 3
    assert sorted(BrukerParser.resolve_file_patterns([str(tmp_path / "*.d")])) == folders
