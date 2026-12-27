"""Resolve inference inputs, reading raw, Bruker .d, mzML and MGF files into cached HDF spectral libraries."""

import os
import tempfile
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from loguru import logger
from omegaconf import DictConfig

from alphanovo.dataset.spectra_utils import VALID_HDF_SUFFIXES
from alphanovo.errors import InputFileError, IsolationWindowMissing
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.bruker_to_speclib import BrukerParser
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.converters.raw_to_speclib import ThermoRawParser
from alphanovo.utils.io import resolve_peak_paths
from alphanovo.utils.window_metadata import (
    ISOLATION_WINDOW_COLUMNS,
    validate_isolation_window_completeness,
    validate_precursor_match_mode,
)

SPECTRUM_FILE_READERS: dict[str, type[BaseSpectrumConverter]] = {
    ".raw": ThermoRawParser,
    ".d": BrukerParser,
    ".mzml": MzMLParser,
    ".mgf": MGFParser,
}


def find_spectrum_files(peak_path: str | Path) -> list[Path]:
    """List the raw, Bruker ``.d``, mzML and MGF inputs that ``peak_path`` names.

    Parameters
    ----------
    peak_path : str | pathlib.Path
        A spectrum input, or a directory of them. A directory that contains HDF files is an HDF input,
        whatever else it contains.

    Returns
    -------
    list[pathlib.Path]
        The input itself, the inputs of the directory in name order, or an empty list for HDF and
        Arrow inputs. Directory entries with a spectrum suffix but missing data files, such as the
        ``._`` files of macOS, are not inputs.

    Raises
    ------
    FileNotFoundError
        If ``peak_path`` has the suffix of a spectrum format but its data files do not exist.

    Example
    -------
    >>> from alphanovo.utils.spectrum_inputs import find_spectrum_files
    >>> find_spectrum_files("tests/test_data/conversion/small.hdf")
    []
    """
    path = Path(peak_path)
    reader = SPECTRUM_FILE_READERS.get(path.suffix.lower())
    if reader is not None:
        files_missing = [str(file) for file in reader.data_files(path) if not file.is_file()]
        if files_missing:
            raise FileNotFoundError(f"Spectrum input {path} lacks its data files: {files_missing}")
        return [path]
    if path.is_dir() and not any(path.glob("*.hdf")):
        return sorted(file for file in path.iterdir() if _is_spectrum_input(file))
    return []


def _is_spectrum_input(path: Path) -> bool:
    reader = SPECTRUM_FILE_READERS.get(path.suffix.lower())
    return reader is not None and reader.is_input(path)


def read_spectrum_files(
    spectrum_files: list[Path], cache_dir: Path, *, mgf_spec_idx_by_position: bool = False
) -> list[Path]:
    """Read spectrum files into HDF spectral libraries under ``cache_dir``.

    An input whose library exists and is newer than its data files is not read again. Each library
    is written under a temporary name and moved into place, so processes that start
    together, such as the ranks of a distributed run, never load a partial file.

    Parameters
    ----------
    spectrum_files : list[pathlib.Path]
        Raw, Bruker ``.d``, mzML or MGF files with distinct stems.
    cache_dir : pathlib.Path
        Directory for the HDF libraries, created if missing.
    mgf_spec_idx_by_position : bool, optional
        Number the spectra of MGF files by their position in the file. The libraries of
        such a call go to ``cache_dir/by_position``, so a library with the other numbering
        is not reused.

    Returns
    -------
    list[pathlib.Path]
        One ``<stem>.hdf`` per input file, in input order.

    Raises
    ------
    ValueError
        If two input files share a stem and would share a library.
    """
    stem_counts = Counter(file.stem for file in spectrum_files)
    stems_repeated = sorted(stem for stem, count in stem_counts.items() if count > 1)
    if stems_repeated:
        raise ValueError(f"Spectrum files must have distinct names without extension; repeated: {stems_repeated}")

    if mgf_spec_idx_by_position:
        cache_dir = cache_dir / "by_position"
    cache_dir.mkdir(parents=True, exist_ok=True)
    hdf_files = []
    for spectrum_file in spectrum_files:
        hdf_file = cache_dir / f"{spectrum_file.stem}.hdf"
        hdf_files.append(hdf_file)
        reader = SPECTRUM_FILE_READERS[spectrum_file.suffix.lower()]
        data_modified_time = max(file.stat().st_mtime for file in reader.data_files(spectrum_file))
        if hdf_file.exists() and hdf_file.stat().st_mtime >= data_modified_time:
            logger.info(f"Using spectra of {spectrum_file.name} read earlier: {hdf_file}")
            continue
        with tempfile.TemporaryDirectory(dir=cache_dir) as staging:
            options = {"spec_idx_by_position": mgf_spec_idx_by_position} if reader is MGFParser else {}
            reader.process_single_file(spectrum_file, Path(staging), mode=ConversionMode.SPECTRA_ONLY, **options)
            os.replace(Path(staging) / hdf_file.name, hdf_file)
    return hdf_files


def resolve_spectrum_inputs(
    peak_path: str | Path, cache_dir: Path, *, mgf_spec_idx_by_position: bool = False
) -> tuple[list[Path], str, bool]:
    """Resolve an inference input of any supported format to paths the datasets load.

    Parameters
    ----------
    peak_path : str | pathlib.Path
        Thermo raw file, Bruker ``.d`` folder, mzML or MGF file, a directory of them, or any input that
        :func:`alphanovo.utils.io.resolve_peak_paths` accepts.
    cache_dir : pathlib.Path
        Directory for the HDF libraries read from these files.
    mgf_spec_idx_by_position : bool, optional
        Number the spectra of MGF files by their position in the file.

    Returns
    -------
    tuple[list[pathlib.Path], str, bool]
        Input paths, the stem name derived from ``peak_path``, and whether the paths are
        HDF libraries read from spectrum files, which the in-memory dataset loads.
    """
    spectrum_files = find_spectrum_files(peak_path)
    if not spectrum_files:
        return *resolve_peak_paths(peak_path), False
    hdf_files = read_spectrum_files(spectrum_files, cache_dir, mgf_spec_idx_by_position=mgf_spec_idx_by_position)
    return hdf_files, Path(peak_path).stem, True


def check_inference_inputs(config: DictConfig, peak_paths: list[Path]) -> list[Path]:
    """Check the spectra before the model loads and resolve ``inference.precursor_match_mode=auto``.

    ``auto`` becomes ``window`` when every spectrum with a precursor charge has an isolation window
    and ``ppm`` when none has. One mode applies to the whole run, so a mix is an error. Streamed
    Arrow data is not checked and leaves ``auto`` unresolved.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Inference configuration, updated in place.
    peak_paths : list[pathlib.Path]
        HDF libraries, or the Arrow split directory of a streamed data set.

    Returns
    -------
    list[pathlib.Path]
        Input paths without the libraries in which no spectrum has a precursor charge.

    Raises
    ------
    FileNotFoundError
        If one of ``peak_paths`` is not an HDF library.
    InputFileError
        If no spectrum has a precursor charge.
    IsolationWindowMissing
        If ``auto`` finds isolation windows for only some of the spectra.
    ValueError
        If ``inference.precursor_match_mode`` is unknown, or ``data.limit_loaded_files`` leaves no file.
    """
    validate_precursor_match_mode(config.inference.precursor_match_mode, allow_auto=True)
    auto = config.inference.precursor_match_mode == "auto"
    if config.data.dataset_type == "streaming":
        return peak_paths

    unreadable = [path for path in peak_paths if not path.is_file() or path.suffix.lower() not in VALID_HDF_SUFFIXES]
    if unreadable:
        raise FileNotFoundError(
            f"No Thermo raw, Bruker .d, mzML, MGF or HDF spectra at {', '.join(map(str, unreadable))}. Arrow shards need "
            "data.dataset_type=streaming and inference.sort_by_precursor_mass=false."
        )
    hdf_files = sorted(peak_paths)[: config.data.limit_loaded_files]
    if not hdf_files:
        raise ValueError(f"data.limit_loaded_files={config.data.limit_loaded_files} leaves no file to sequence.")
    counts = pd.DataFrame([_count_spectra(hdf_file, windows=auto) for hdf_file in hdf_files])
    uncharged = counts["charged"] == 0
    uncharged_runs = ", ".join(f"{row.path.stem} ({row.spectra} spectra)" for row in counts[uncharged].itertuples())
    if uncharged.all():
        raise InputFileError(
            f"No spectrum has a precursor charge, so none can be sequenced: {uncharged_runs}. "
            "Export the spectra again with their charges."
        )
    if uncharged.any():
        logger.warning(f"Skipped files in which no spectrum has a precursor charge: {uncharged_runs}")
        counts = counts[~uncharged]

    if auto:
        without_window = counts[counts["windowed"] < counts["charged"]]
        if not without_window.empty and counts["windowed"].any():
            runs = ", ".join(
                f"{row.path.stem} ({row.charged - row.windowed} of {row.charged})"
                for row in without_window.itertuples()
            )
            raise IsolationWindowMissing(
                f"Spectra without an isolation window: {runs}. Match all spectra by precursor m/z with "
                "inference.precursor_match_mode=ppm, or sequence these files separately."
            )
        config.inference.precursor_match_mode = "window" if without_window.empty else "ppm"
        logger.info(f"Precursor matching: inference.precursor_match_mode={config.inference.precursor_match_mode}")
    return counts["path"].tolist()


def _count_spectra(hdf_file: Path, *, windows: bool) -> dict[str, Path | int]:
    """Count all spectra, those with a precursor charge and, with ``windows``, those that also have a window."""
    with h5py.File(hdf_file, "r") as handle:
        precursors = handle["library/precursor_df"]
        charge = precursors["charge"][:].astype(np.float64)
        charged = ~np.isnan(charge) & (charge != 0)
        counts = {"path": hdf_file, "spectra": len(charge), "charged": int(charged.sum()), "windowed": 0}
        if windows and validate_isolation_window_completeness(set(precursors), where=str(hdf_file)):
            values = np.column_stack([precursors[column][:][charged] for column in ISOLATION_WINDOW_COLUMNS])
            counts["windowed"] = int((~np.isnan(values.astype(np.float64)).any(axis=1)).sum())
    return counts
