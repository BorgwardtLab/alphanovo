"""Tests for reading Bruker timsTOF folders."""

from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from alphabase.spectral_library.flat import SpecLibFlat
from scipy.stats import poisson

from alphanovo.errors import AcquisitionNotDataDependent, InputFileError
from alphanovo.utils.converters import bruker_to_speclib
from alphanovo.utils.converters.bruker_to_speclib import BrukerParser, isotope_charge
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

OTOF_CONTROL = {"software": "Bruker otofControl", "mz_range": (105.02, 1594.9)}


@pytest.fixture
def read_library(write_bruker_folder, tmp_path) -> Callable[..., SpecLibFlat]:
    """Read a synthetic acquisition, written with the given settings, into a library."""

    def read(**settings) -> SpecLibFlat:
        BrukerParser.process_single_file(write_bruker_folder(**settings), tmp_path)
        library = SpecLibFlat()
        library.load_hdf(str(tmp_path / "run.hdf"))
        return library

    return read


@pytest.fixture
def bruker_library(write_bruker_folder, monkeypatch) -> SimpleNamespace:
    """Stand-in for Bruker's library, whose m/z are the index times the frame number.

    Opening a folder raises the thread count it shares with torch from 3 to 8.
    """

    def tims_index_to_mz(handle, frame, indices, mz, count):
        for position in range(count):
            mz[position] = indices[position] * frame
        return library.success

    def tims_get_last_error_string(message, length):
        message.value = b"damaged calibration"

    def open_folder(folder):
        library.thread_counts.append(8)
        return nullcontext((library, library.handle))

    library = SimpleNamespace(
        handle=1,
        success=1,
        thread_counts=[3],
        tims_index_to_mz=tims_index_to_mz,
        tims_get_last_error_string=tims_get_last_error_string,
    )
    library.tims_set_num_threads = library.thread_counts.append
    monkeypatch.setattr(torch, "get_num_threads", lambda: library.thread_counts[-1])
    monkeypatch.setattr(bruker_to_speclib, "BRUKER_LIBRARY_AVAILABLE", True)
    monkeypatch.setattr(bruker_to_speclib, "open_bruker_d_folder", open_folder)
    return library


def test_pasef_frames_of_each_precursor_become_one_spectrum(read_library):
    library = read_library()

    precursors = library.precursor_df
    expected = pd.DataFrame(
        [
            (7, 2.0, 450.0, 2.0, 450.5, 1.0, 1.0, "run.d"),
            (8, 2.0, 600.0, 2.0, 600.5, 1.0, 1.0, "run.d"),
            (9, 3.0, 700.0, np.nan, 700.0, 1.0, 1.0, "run.d"),
        ],
        columns=["spec_idx", "rt", "precursor_mz_observed", "charge", *ISOLATION_WINDOW_COLUMNS, "source_file"],
    )
    pd.testing.assert_frame_equal(precursors[expected.columns], expected, check_dtype=False, rtol=0, atol=1e-3)
    spectra = [
        library.fragment_df.iloc[start:stop][["mz", "intensity"]].round(2).to_numpy().tolist()
        for start, stop in zip(precursors["flat_frag_start_idx"], precursors["flat_frag_stop_idx"], strict=True)
    ]
    assert spectra == [
        [[150.0, 15.0], [300.0, 20.0], [800.0, 10.0], [800.03, 1.0]],
        [[400.0, 70000.0]],
        [[1500.0, 40.0]],
    ]


@pytest.mark.parametrize("settings", [{}, OTOF_CONTROL, {"calibrant_mzs": range(410, 590, 9)}])
def test_calibration_is_learned_despite_misrecorded_precursors(read_library, settings):
    library = read_library(calibrant_error_ppm=[100] + 9 * [0], **settings)

    np.testing.assert_allclose(library.fragment_df["mz"], [150, 300, 800, 800.031, 400, 1500], rtol=5e-6)


@pytest.mark.parametrize(
    ("settings", "error", "message"),
    [
        ({"msms_type": 9}, AcquisitionNotDataDependent, "not ddaPASEF"),
        ({"msms_type": 10}, AcquisitionNotDataDependent, "not ddaPASEF"),
        ({"compression_type": 1}, InputFileError, "TimsCompressionType 1"),
        ({"calibrant_mzs": range(300, 1500, 300)}, InputFileError, "to calibrate m/z"),
        ({"mz_range": (100.5, 1600.5)}, InputFileError, "to calibrate m/z"),
        (
            {"calibrant_mzs": range(300, 1500, 70), "calibrant_error_ppm": [100] + 7 * [0]},
            InputFileError,
            "cannot be calibrated",
        ),
        (
            OTOF_CONTROL | {"calibrant_mzs": range(120, 1500, 5), "calibrant_error_ppm": [-8, 8]},
            InputFileError,
            "cannot be calibrated",
        ),
        (OTOF_CONTROL | {"calibrant_mzs": range(600, 650, 2)}, InputFileError, "uncertain"),
        (OTOF_CONTROL | {"calibrant_mzs": 10 * [700, 701]}, InputFileError, "cannot be calibrated"),
        (
            {"calibrant_mzs": range(600, 620), "calibrant_error_ppm": [-3, 3]},
            InputFileError,
            "uncertain",
        ),
        (
            {"calibrant_mzs": range(320, 1130, 45), "calibrant_error_ppm": [3, 5]},
            InputFileError,
            "cannot be calibrated",
        ),
    ],
)
def test_unusable_acquisitions_are_rejected(read_library, settings, error, message):
    with pytest.raises(error, match=message):
        read_library(**settings)


def test_folders_of_other_instruments_are_rejected(tmp_path):
    folder = tmp_path / "agilent.d"
    folder.mkdir()

    with pytest.raises(InputFileError, match=r"holds no analysis\.tdf"):
        BrukerParser.process_single_file(folder, tmp_path)


def test_bruker_library_calibrates_all_spectra_with_the_first_frame(bruker_library, read_library):
    library = read_library()

    indices = (np.sqrt([150, 300, 800, 800.031, 400, 1500]) - 10) / 5e-5
    np.testing.assert_allclose(library.fragment_df["mz"], indices, atol=1)
    assert torch.get_num_threads() == 3


@pytest.mark.parametrize("failure", ["handle", "success"])
def test_errors_of_the_bruker_library_are_raised(bruker_library, read_library, failure):
    setattr(bruker_library, failure, 0)

    with pytest.raises(InputFileError, match=r"cannot read .*run\.d: damaged calibration"):
        read_library()
    assert torch.get_num_threads() == 3


@pytest.mark.parametrize(
    ("charge", "isotopes_below"), [(charge, below) for charge in range(1, 6) for below in range(charge + 1)]
)
def test_isotope_charge_finds_the_monoisotopic_peak(charge, isotopes_below):
    mz = 700.0 + np.arange(8) * 1.00335 / charge
    intensity = poisson.pmf(np.arange(8), 0.000594 * charge * 700.0)

    assert isotope_charge(mz, intensity, mz[isotopes_below]) == pytest.approx((charge, 700.0), abs=1e-3)


@pytest.mark.parametrize(
    ("mz", "intensity"),
    [
        pytest.param([700.0, 700.5, 701.0033], [10.0, 3.0, 6.0], id="two charges fit"),
        pytest.param([], [], id="no peaks"),
        pytest.param([700.0, 700.5017], [100.0, 10.0], id="one peak fits"),
    ],
)
def test_isotope_charge_abstains_when_the_pattern_is_unclear(mz, intensity):
    assert np.isnan(isotope_charge(np.array(mz), np.array(intensity), 700.0)).all()


def test_patterns_select_what_the_converter_reads(write_bruker_folder, tmp_path):
    folder = write_bruker_folder("run[12] 50% #1?.d")
    files = {tmp_path / "small.mgf", tmp_path / "._run.d"}
    for file in files:
        file.touch()

    assert BrukerParser.resolve_file_patterns([str(tmp_path / "*")]) == [folder]
    assert set(MGFParser.resolve_file_patterns([str(tmp_path / "*")])) == files
    BrukerParser.process_file_patterns([str(folder)], tmp_path, BrukerParser)
    assert folder.with_suffix(".hdf").is_file()
