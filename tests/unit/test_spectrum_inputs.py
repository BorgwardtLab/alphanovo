"""Tests for reading raw, mzML and MGF inference inputs without a separate conversion step."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.flat import SpecLibFlat
from pyprojroot import here

from alphanovo.errors import AcquisitionNotDataDependent
from alphanovo.utils.converters.raw_to_speclib import precursor_table, require_data_dependent
from alphanovo.utils.dotnet import has_dotnet_runtime
from alphanovo.utils.spectrum_inputs import find_spectrum_files, read_spectrum_files, resolve_spectrum_inputs
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

CONVERSION_DATA_DIR = here() / "tests" / "test_data" / "conversion"
SMALL_MZML = CONVERSION_DATA_DIR / "small.mzML"
SMALL_HDF = CONVERSION_DATA_DIR / "small.hdf"


@pytest.fixture
def scans() -> pd.DataFrame:
    """Scan metadata of two MS2 scans, the second without a recorded monoisotopic m/z or charge."""
    return pd.DataFrame(
        {
            "scan_number": [2, 3],
            "rt": [0.2, 0.4],
            "monoisotopic_mz": [500.25, 0.0],
            "charge": [2, 0],
            "isolation_target_mz": [500.5, 620.5],
            "isolation_width": [2.0, 1.0],
            "isolation_width_offset": [0.0, 0.0],
            "peak_count": [2, 1],
        }
    )


@pytest.fixture
def spectrum_dir(tmp_path) -> Path:
    """Directory holding one mzML file and a file of an unrelated format."""
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "small.mzML").symlink_to(SMALL_MZML)
    (directory / "notes.txt").write_text("not spectra")
    return directory


def test_precursor_table_maps_scan_metadata_to_library_columns(scans):
    precursors = precursor_table(scans, "run.raw")

    assert precursors["spec_idx"].tolist() == [2, 3]
    assert precursors["precursor_mz_observed"].tolist() == [500.25, 620.5]
    assert precursors["charge"].tolist()[0] == 2
    assert np.isnan(precursors["charge"].tolist()[1])
    assert precursors[list(ISOLATION_WINDOW_COLUMNS)].to_numpy().tolist() == [[500.5, 1.0, 1.0], [620.5, 0.5, 0.5]]
    assert precursors[["flat_frag_start_idx", "flat_frag_stop_idx"]].to_numpy().tolist() == [[0, 2], [2, 3]]
    assert set(precursors["source_file"]) == {"run.raw"}


@pytest.mark.parametrize(
    ("monoisotopic_mz", "isolation_width", "expected_mz"),
    [
        (497.6, 2.0, 497.6),
        (497.4, 2.0, 500.5),
        (502.9, 2.0, 502.9),
        (503.1, 2.0, 500.5),
        (496.0, 10.0, 496.0),
        (495.0, 10.0, 500.5),
        (500.50005, 2.0, 500.5),
    ],
)
def test_precursor_table_keeps_monoisotopic_mz_only_near_the_isolation_target(
    scans, monoisotopic_mz, isolation_width, expected_mz
):
    scans.loc[0, ["monoisotopic_mz", "isolation_width"]] = [monoisotopic_mz, isolation_width]

    assert precursor_table(scans, "run.raw")["precursor_mz_observed"].tolist()[0] == expected_mz


def test_precursor_table_shifts_the_window_by_the_isolation_offset(scans):
    scans.loc[0, "isolation_width_offset"] = 0.25

    precursors = precursor_table(scans, "run.raw")

    assert precursors[list(ISOLATION_WINDOW_COLUMNS)].to_numpy().tolist()[0] == [500.5, 0.75, 1.25]


def test_require_data_dependent_rejects_dia_scans():
    with pytest.raises(AcquisitionNotDataDependent, match=r"run.raw: 2 of 3 MS2 scans are not data-dependent"):
        require_data_dependent(pd.Series([False, True, False]), "run.raw")


def test_find_spectrum_files_leaves_hdf_inputs_to_the_hdf_resolver(spectrum_dir):
    assert find_spectrum_files(SMALL_HDF) == []
    assert find_spectrum_files(CONVERSION_DATA_DIR) == []
    assert find_spectrum_files(spectrum_dir) == [spectrum_dir / "small.mzML"]


@pytest.mark.parametrize("name", ["run.raw", "run.d"])
def test_find_spectrum_files_rejects_an_input_without_its_data(tmp_path, name):
    (tmp_path / "run.d").mkdir()

    with pytest.raises(FileNotFoundError, match=rf"{name} lacks its data files"):
        find_spectrum_files(tmp_path / name)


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


@pytest.mark.parametrize("changed_file", ["analysis.tdf", "analysis.tdf_bin"])
def test_bruker_folder_is_read_again_only_when_its_data_change(write_bruker_folder, tmp_path, changed_file):
    folder = write_bruker_folder()
    (tmp_path / "._run.d").touch()
    hdf_file = tmp_path / "spectra" / "run.hdf"

    assert find_spectrum_files(tmp_path) == [folder]
    assert resolve_spectrum_inputs(folder, hdf_file.parent) == ([hdf_file], "run", True)

    for file in folder.iterdir():
        os.utime(file, (0, 0))
    os.utime(hdf_file, (1, 1))
    (folder / "opened_by_another_program").touch()
    read_spectrum_files([folder], hdf_file.parent)
    assert hdf_file.stat().st_mtime == 1

    os.utime(folder / changed_file, (2, 2))
    read_spectrum_files([folder], hdf_file.parent)
    assert hdf_file.stat().st_mtime > 2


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
