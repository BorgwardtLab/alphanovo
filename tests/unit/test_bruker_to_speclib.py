"""Tests for reading Bruker timsTOF folders."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.flat import SpecLibFlat
from scipy.stats import poisson

from alphanovo.errors import AcquisitionNotDataDependent, InputFileError
from alphanovo.utils.converters.bruker_to_speclib import BrukerParser, isotope_charge, mz_scale
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

# MzCalibration rows of real acquisitions, the T1 of their first frame, and the m/z that Bruker's library gives at
# the first, middle and last time-of-flight indices for that frame.
BRUKER_CALIBRATIONS = [
    pytest.param(
        {"DigitizerTimebase": 0.2, "DigitizerDelay": 25790.4, "T1": 25.488700208088915, "dC1": 20.0},
        {"C0": 319.6487414529256, "C1": 154129.96945134187, "C2": 0.0, "C4": 0.0},
        25.611400532426885,
        [0, 127359, 254719, 509438],
        [99.99298561921385, 399.9884112283911, 899.9909880883067, 2500.00503274066],
        id="C0 and C1",
    ),
    pytest.param(
        {"DigitizerTimebase": 0.2, "DigitizerDelay": 25876.2, "T1": 25.265167489968707, "dC1": 20.0},
        {"C0": 317.5416897769901, "C1": 153067.3452427447, "C2": 0.0004265516315457745, "C4": 0.0},
        25.22118268635259,
        [0, 99785, 199571, 399142],
        [99.99023442413579, 317.1042098710341, 656.148017778245, 1700.0101710303754],
        id="C2",
    ),
    pytest.param(
        {"DigitizerTimebase": 0.2, "DigitizerDelay": 25481.0, "T1": 25.305179, "dC1": 27.0},
        {"C0": 319.877789, "C1": 157929.905013, "C2": 0.000788, "C4": -0.016896},
        25.25131897151019,
        [0, 98238, 196477, 392955],
        [99.99900658099241, 317.10889306758736, 656.1497385434354, 1700.0123831400363],
        id="C2 and C4",
    ),
    pytest.param(
        {"DigitizerTimebase": 0.2, "DigitizerDelay": 25645.8, "T1": 25.42885699942382, "dC1": 20.0},
        {"C0": 318.7354839057225, "C1": 155859.9010218348, "C2": 4.336755329953036e-05, "C4": -0.02104030763308666},
        25.465274910961906,
        [0, 98888, 197776, 395552],
        [99.9988560712738, 317.1067930750501, 656.1446978985099, 1700.0100198091689],
        id="small C2 and C4",
    ),
]


@pytest.fixture
def read_library(write_bruker_folder, tmp_path) -> Callable[..., SpecLibFlat]:
    """Read a synthetic acquisition, written with the given settings, into a library."""

    def read(**settings) -> SpecLibFlat:
        BrukerParser.process_single_file(write_bruker_folder(**settings), tmp_path)
        library = SpecLibFlat()
        library.load_hdf(str(tmp_path / "run.hdf"))
        return library

    return read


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


@pytest.mark.parametrize(
    ("settings", "error", "message"),
    [
        ({"msms_type": 9}, AcquisitionNotDataDependent, "not ddaPASEF"),
        ({"msms_type": 10}, AcquisitionNotDataDependent, "not ddaPASEF"),
        ({"compression_type": 1}, InputFileError, "TimsCompressionType 1"),
        ({"mz_calibration": {"ModelType": 2}}, InputFileError, r"m/z calibration .* \(model 2,"),
        ({"mz_calibration": {"C3": 316.97}}, InputFileError, r"m/z calibration .* C3 316\.97,"),
        ({"mz_calibration": {"dC2": 1.0}}, InputFileError, r"m/z calibration .* dC2 1\.0\)"),
    ],
)
def test_unusable_acquisitions_are_rejected(read_library, settings, error, message):
    with pytest.raises(error, match=message):
        read_library(**settings)


def test_folders_of_other_instruments_are_rejected(tmp_path):
    folder = tmp_path / "agilent.d"
    folder.mkdir()

    with pytest.raises(InputFileError, match=r"has no analysis\.tdf"):
        BrukerParser.process_single_file(folder, tmp_path)


def test_all_spectra_use_the_calibration_of_the_first_frame(read_library):
    library = read_library()

    np.testing.assert_allclose(library.fragment_df["mz"], [150, 300, 800, 800.031, 400, 1500], rtol=5e-6)


@pytest.mark.parametrize(("digitizer", "coefficients", "frame_t1", "tof", "mz_bruker"), BRUKER_CALIBRATIONS)
def test_mz_scale_reproduces_bruker_library(digitizer, coefficients, frame_t1, tof, mz_bruker):
    calibration = pd.Series({"ModelType": 1, "dC2": 0.0, "C3": 0.0} | digitizer | coefficients)

    mz = mz_scale(calibration, frame_t1, tof[-1] + 1)

    np.testing.assert_allclose(mz[tof], mz_bruker, rtol=1e-8)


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
