"""Tests for reading raw, mzML and MGF inference inputs without a separate conversion step."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.flat import SpecLibFlat
from pyprojroot import here

from alphanovo.errors import AcquisitionNotDataDependent
from alphanovo.utils.converters.raw_to_speclib import fragment_spectrum_tables, require_data_dependent
from alphanovo.utils.dotnet import has_dotnet_runtime
from alphanovo.utils.spectrum_inputs import find_spectrum_files, read_spectrum_files, resolve_spectrum_inputs
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

CONVERSION_DATA_DIR = here() / "tests" / "test_data" / "conversion"
SMALL_MZML = CONVERSION_DATA_DIR / "small.mzML"
SMALL_HDF = CONVERSION_DATA_DIR / "small.hdf"


@pytest.fixture
def acquisition() -> tuple[pd.DataFrame, pd.DataFrame]:
    """alpharaw tables of an MS1 scan followed by two MS2 scans, the second without a recorded charge."""
    spectrum_df = pd.DataFrame(
        {
            "spec_idx": [0, 1, 2],
            "peak_start_idx": [0, 3, 5],
            "peak_stop_idx": [3, 5, 6],
            "rt": [0.1, 0.2, 0.4],
            "precursor_mz": [-1.0, 500.25, 620.5],
            "precursor_charge": [0, 2, 0],
            "isolation_lower_mz": [-1.0, 499.5, 620.0],
            "isolation_upper_mz": [-1.0, 501.5, 621.0],
            "ms_level": [1, 2, 2],
        }
    )
    peak_df = pd.DataFrame(
        {"mz": np.arange(100.0, 700.0, 100.0, dtype=np.float32), "intensity": np.arange(1.0, 7.0, dtype=np.float32)}
    )
    return spectrum_df, peak_df


@pytest.fixture
def spectrum_dir(tmp_path) -> Path:
    """Directory holding one mzML file and a file of an unrelated format."""
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "small.mzML").symlink_to(SMALL_MZML)
    (directory / "notes.txt").write_text("not spectra")
    return directory


def test_fragment_spectrum_tables_keeps_ms2_scans_with_their_peaks(acquisition):
    spectrum_df, peak_df = acquisition

    precursors, fragments = fragment_spectrum_tables(spectrum_df, peak_df, np.zeros(2), "run.raw")

    assert precursors["spec_idx"].tolist() == [2, 3]
    assert precursors["precursor_mz_observed"].tolist() == [500.25, 620.5]
    assert precursors["charge"].tolist()[0] == 2
    assert np.isnan(precursors["charge"].tolist()[1])
    assert precursors[list(ISOLATION_WINDOW_COLUMNS)].to_numpy().tolist() == [[500.5, 1.0, 1.0], [620.5, 0.5, 0.5]]
    assert precursors[["flat_frag_start_idx", "flat_frag_stop_idx"]].to_numpy().tolist() == [[0, 2], [2, 3]]
    assert fragments["mz"].tolist() == [400.0, 500.0, 600.0]
    assert fragments["intensity"].tolist() == [4.0, 5.0, 6.0]
    assert set(precursors["source_file"]) == {"run.raw"}


@pytest.mark.parametrize(
    ("monoisotopic_mz", "isolation_half_width", "expected_mz"),
    [
        (497.6, 1.0, 497.6),
        (497.4, 1.0, 500.5),
        (502.9, 1.0, 502.9),
        (503.1, 1.0, 500.5),
        (496.0, 5.0, 496.0),
        (495.0, 5.0, 500.5),
    ],
)
def test_fragment_spectrum_tables_keeps_monoisotopic_mz_only_near_the_isolation_target(
    acquisition, monoisotopic_mz, isolation_half_width, expected_mz
):
    spectrum_df, peak_df = acquisition
    spectrum_df.loc[1, ["precursor_mz", "isolation_lower_mz", "isolation_upper_mz"]] = [
        monoisotopic_mz,
        500.5 - isolation_half_width,
        500.5 + isolation_half_width,
    ]

    precursors, _ = fragment_spectrum_tables(spectrum_df, peak_df, np.zeros(2), "run.raw")

    assert precursors["precursor_mz_observed"].tolist()[0] == expected_mz


def test_fragment_spectrum_tables_shifts_the_window_by_the_isolation_offset(acquisition):
    spectrum_df, peak_df = acquisition

    precursors, _ = fragment_spectrum_tables(spectrum_df, peak_df, np.array([0.25, 0.0]), "run.raw")

    assert precursors[list(ISOLATION_WINDOW_COLUMNS)].to_numpy().tolist()[0] == [500.5, 0.75, 1.25]


def test_require_data_dependent_rejects_dia_scans():
    with pytest.raises(AcquisitionNotDataDependent, match=r"run.raw: 2 of 3 MS2 scans are not data-dependent"):
        require_data_dependent(pd.Series([False, True, False]), "run.raw")


def test_fragment_spectrum_tables_rejects_ms2_scan_without_peaks(acquisition):
    spectrum_df, peak_df = acquisition
    spectrum_df.loc[2, "peak_stop_idx"] = spectrum_df.loc[2, "peak_start_idx"]

    with pytest.raises(ValueError, match=r"without peaks in run.raw: \[3\]"):
        fragment_spectrum_tables(spectrum_df, peak_df, np.zeros(2), "run.raw")


def test_fragment_spectrum_tables_rejects_acquisition_without_ms2(acquisition):
    spectrum_df, peak_df = acquisition

    with pytest.raises(ValueError, match="no MS2 spectra"):
        fragment_spectrum_tables(spectrum_df[spectrum_df["ms_level"] == 1], peak_df, np.zeros(0), "run.raw")


def test_find_spectrum_files_leaves_hdf_inputs_to_the_hdf_resolver(spectrum_dir):
    assert find_spectrum_files(SMALL_HDF) == []
    assert find_spectrum_files(CONVERSION_DATA_DIR) == []
    assert find_spectrum_files(spectrum_dir) == [spectrum_dir / "small.mzML"]


def test_resolve_spectrum_inputs_reads_a_directory_once(spectrum_dir, tmp_path):
    cache_dir = tmp_path / "spectra"

    hdf_files, name, read_from_spectrum_files = resolve_spectrum_inputs(spectrum_dir, cache_dir)

    assert (hdf_files, name, read_from_spectrum_files) == ([cache_dir / "small.hdf"], "run", True)
    assert [path.name for path in cache_dir.iterdir()] == ["small.hdf"]
    reference = SpecLibFlat()
    reference.load_hdf(str(SMALL_HDF))
    spectra = SpecLibFlat()
    spectra.load_hdf(str(hdf_files[0]))
    assert len(spectra.precursor_df) == len(reference.precursor_df)

    modified_ns = hdf_files[0].stat().st_mtime_ns
    assert read_spectrum_files([spectrum_dir / "small.mzML"], cache_dir) == hdf_files
    assert hdf_files[0].stat().st_mtime_ns == modified_ns


def test_read_spectrum_files_reads_again_when_the_source_is_newer(spectrum_dir, tmp_path):
    cache_dir = tmp_path / "spectra"
    source = spectrum_dir / "small.mzML"
    (hdf_file,) = read_spectrum_files([source], cache_dir)
    os.utime(hdf_file, (0, 0))

    read_spectrum_files([source], cache_dir)

    assert hdf_file.stat().st_mtime > 0


def test_read_spectrum_files_rejects_repeated_stems(tmp_path):
    with pytest.raises(ValueError, match=r"repeated: \['run'\]"):
        read_spectrum_files([tmp_path / "run.raw", tmp_path / "run.mzML"], tmp_path / "spectra")


def test_resolve_spectrum_inputs_passes_hdf_inputs_through(tmp_path):
    assert resolve_spectrum_inputs(SMALL_HDF, tmp_path / "spectra") == ([SMALL_HDF], "small", False)
    assert not (tmp_path / "spectra").exists()


@pytest.mark.parametrize(("version", "expected"), [("8.0.34", True), ("10.0.1", True), ("6.0.36", False)])
def test_has_dotnet_runtime_needs_version_8_or_newer(tmp_path, version, expected):
    (tmp_path / "shared" / "Microsoft.NETCore.App" / version).mkdir(parents=True)

    assert has_dotnet_runtime(tmp_path) is expected
