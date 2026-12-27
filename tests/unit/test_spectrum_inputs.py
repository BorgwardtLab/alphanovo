"""Tests for reading raw, mzML and MGF inference inputs without a separate conversion step."""

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.flat import SpecLibFlat
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.errors import AcquisitionNotDataDependent, InputFileError, IsolationWindowMissing
from alphanovo.utils.converters.raw_to_speclib import precursor_table, require_data_dependent
from alphanovo.utils.dotnet import has_dotnet_runtime
from alphanovo.utils.spectrum_inputs import (
    check_inference_inputs,
    find_spectrum_files,
    read_spectrum_files,
    resolve_spectrum_inputs,
)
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


@pytest.fixture
def write_library(tmp_path):
    """Write the precursor charges of a library and the lower offsets of its isolation windows."""

    def write(name: str, charges: list[float], offsets: list[float] | list[str] | None) -> Path:
        path = tmp_path / name
        with h5py.File(path, "w") as handle:
            precursors = handle.create_group("library/precursor_df")
            precursors["charge"] = charges
            if offsets is not None:
                target, lower, upper = ISOLATION_WINDOW_COLUMNS
                precursors[target] = [500.0] * len(charges)
                precursors[lower] = offsets
                precursors[upper] = [0.7] * len(charges)
        return path

    return write


def inference_config(mode: str, dataset_type: str = "in_memory") -> DictConfig:
    return OmegaConf.create(
        {
            "inference": {"precursor_match_mode": mode},
            "data": {"dataset_type": dataset_type, "limit_loaded_files": None},
        }
    )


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


def test_read_spectrum_files_keeps_one_library_per_mgf_numbering(scans_mgf, tmp_path):
    cache_dir = tmp_path / "spectra"

    (by_scan,) = read_spectrum_files([scans_mgf], cache_dir)
    modified_ns = by_scan.stat().st_mtime_ns
    (by_position,), _, _ = resolve_spectrum_inputs(scans_mgf, cache_dir, mgf_spec_idx_by_position=True)

    assert by_position == cache_dir / "by_position" / "scans.hdf"
    assert read_spectrum_files([scans_mgf], cache_dir) == [by_scan]
    assert by_scan.stat().st_mtime_ns == modified_ns
    spec_idx = []
    for hdf_file in (by_scan, by_position):
        spectra = SpecLibFlat()
        spectra.load_hdf(str(hdf_file))
        spec_idx.append(spectra.precursor_df["spec_idx"].tolist())
    assert spec_idx == [[7, 3], [0, 2]]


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


@pytest.mark.parametrize(
    ("mode", "charges", "offsets", "expected"),
    [
        ("auto", [2, 3], [0.7, 0.7], "window"),
        ("auto", [2, np.nan, 0], [0.7, np.nan, np.nan], "window"),
        ("auto", [2, 3], [np.nan, np.nan], "ppm"),
        ("auto", [2, 3], None, "ppm"),
        ("window", [2, 3], [0.7, np.nan], "window"),
        ("ppm", [2, 3], [0.7, 0.7], "ppm"),
        ("ppm", [2, 3], ["0.7", "N/A"], "ppm"),
    ],
)
def test_auto_follows_the_isolation_windows_and_other_modes_are_kept(write_library, mode, charges, offsets, expected):
    """Only spectra with a charge decide, because the others are not sequenced."""
    config = inference_config(mode)

    check_inference_inputs(config, [write_library("run.hdf", charges, offsets)])

    assert config.inference.precursor_match_mode == expected


def test_auto_rejects_a_mix_of_spectra_with_and_without_windows(write_library):
    paths = [write_library("windows.hdf", [2, 3], [0.7, 0.7]), write_library("run.hdf", [2, 3], [0.7, np.nan])]

    with pytest.raises(IsolationWindowMissing, match=r"window: run \(1 of 2\).*precursor_match_mode=ppm"):
        check_inference_inputs(inference_config("auto"), paths)


def test_unknown_precursor_match_mode_is_rejected(write_library):
    with pytest.raises(ValueError, match=r"precursor_match_mode must be one of \('auto', 'ppm', 'window'\), got 'PPM'"):
        check_inference_inputs(inference_config("PPM"), [write_library("run.hdf", [2], [0.7])])


def test_file_limit_that_leaves_no_file_is_rejected(write_library):
    config = inference_config("auto")
    config.data.limit_loaded_files = 0

    with pytest.raises(ValueError, match=r"data\.limit_loaded_files=0 leaves no file"):
        check_inference_inputs(config, [write_library("run.hdf", [2], [0.7])])


def test_files_without_charges_are_left_out(write_library, caplog):
    uncharged = write_library("uncharged.hdf", [np.nan, 0], ["0.7", "N/A"])
    run = write_library("run.hdf", [2], [0.7])

    assert check_inference_inputs(inference_config("auto"), [uncharged, run]) == [run]
    assert "no spectrum has a precursor charge: uncharged (2 spectra)" in caplog.text
    with pytest.raises(InputFileError, match=r"none can be sequenced: uncharged \(2 spectra\)"):
        check_inference_inputs(inference_config("ppm"), [uncharged])


def test_missing_input_is_rejected(write_library, tmp_path):
    """A broken link next to a valid library stops the run instead of leaving its spectra out."""
    link = tmp_path / "absent.hdf"
    link.symlink_to(tmp_path / "moved.hdf")

    with pytest.raises(
        FileNotFoundError, match=r"No Thermo raw, Bruker \.d, mzML, MGF or HDF spectra at \S*absent.hdf\. Arrow"
    ):
        check_inference_inputs(inference_config("auto"), [link, write_library("run.hdf", [2], [0.7])])


def test_linked_libraries_keep_their_name(write_library, tmp_path):
    """The dataset recognizes HDF files by their suffix, which the target of a link can lack."""
    link = tmp_path / "run.hdf"
    link.symlink_to(write_library("blob", [2], [0.7]))

    assert check_inference_inputs(inference_config("auto"), [link]) == [link]


def test_streamed_input_is_not_checked(tmp_path):
    config = inference_config("auto", dataset_type="streaming")

    assert check_inference_inputs(config, [tmp_path]) == [tmp_path]
    assert config.inference.precursor_match_mode == "auto"


@pytest.mark.parametrize(("version", "expected"), [("8.0.34", True), ("10.0.1", True), ("6.0.36", False)])
def test_has_dotnet_runtime_needs_version_8_or_newer(tmp_path, version, expected):
    (tmp_path / "shared" / "Microsoft.NETCore.App" / version).mkdir(parents=True)

    assert has_dotnet_runtime(tmp_path) is expected
