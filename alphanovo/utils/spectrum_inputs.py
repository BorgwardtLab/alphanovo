"""Resolve inference inputs, reading raw, mzML and MGF files into cached HDF spectral libraries."""

import os
import tempfile
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from loguru import logger
from omegaconf import DictConfig

from alphanovo.dataset.spectra_utils import resolve_hdf_paths
from alphanovo.errors import InputFileError, IsolationWindowMissing
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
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
    ".mzml": MzMLParser,
    ".mgf": MGFParser,
}


def find_spectrum_files(peak_path: str | Path) -> list[Path]:
    """List the raw, mzML and MGF files that ``peak_path`` names.

    Parameters
    ----------
    peak_path : str | pathlib.Path
        A spectrum file, or a directory. A directory that holds HDF files is an HDF input,
        whatever else it holds.

    Returns
    -------
    list[pathlib.Path]
        The file itself, the spectrum files of the directory in name order, or an empty list
        for HDF and Arrow inputs.

    Example
    -------
    >>> from alphanovo.utils.spectrum_inputs import find_spectrum_files
    >>> find_spectrum_files("tests/test_data/conversion/small.hdf")
    []
    """
    path = Path(peak_path)
    if path.is_file():
        return [path] if path.suffix.lower() in SPECTRUM_FILE_READERS else []
    if path.is_dir() and not any(path.glob("*.hdf")):
        return sorted(file for file in path.iterdir() if file.suffix.lower() in SPECTRUM_FILE_READERS)
    return []


def read_spectrum_files(spectrum_files: list[Path], cache_dir: Path) -> list[Path]:
    """Read spectrum files into HDF spectral libraries under ``cache_dir``.

    A file whose library exists and is newer than the file is not read again. Each library
    is written under a temporary name and moved into place, so processes that start
    together, such as the ranks of a distributed run, never load a partial file.

    Parameters
    ----------
    spectrum_files : list[pathlib.Path]
        Raw, mzML or MGF files with distinct stems.
    cache_dir : pathlib.Path
        Directory for the HDF libraries, created if missing.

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

    cache_dir.mkdir(parents=True, exist_ok=True)
    hdf_files = []
    for spectrum_file in spectrum_files:
        hdf_file = cache_dir / f"{spectrum_file.stem}.hdf"
        hdf_files.append(hdf_file)
        if hdf_file.exists() and hdf_file.stat().st_mtime >= spectrum_file.stat().st_mtime:
            logger.info(f"Using spectra of {spectrum_file.name} read earlier: {hdf_file}")
            continue
        reader = SPECTRUM_FILE_READERS[spectrum_file.suffix.lower()]
        with tempfile.TemporaryDirectory(dir=cache_dir) as staging:
            reader.process_single_file(spectrum_file, Path(staging), mode=ConversionMode.SPECTRA_ONLY)
            os.replace(Path(staging) / hdf_file.name, hdf_file)
    return hdf_files


def resolve_spectrum_inputs(peak_path: str | Path, cache_dir: Path) -> tuple[list[Path], str, bool]:
    """Resolve an inference input of any supported format to paths the datasets load.

    Parameters
    ----------
    peak_path : str | pathlib.Path
        Thermo raw, mzML or MGF file, a directory of such files, or any input that
        :func:`alphanovo.utils.io.resolve_peak_paths` accepts.
    cache_dir : pathlib.Path
        Directory for the HDF libraries read from raw, mzML and MGF files.

    Returns
    -------
    tuple[list[pathlib.Path], str, bool]
        Input paths, the stem name derived from ``peak_path``, and whether the paths are
        HDF libraries read from spectrum files, which the in-memory dataset loads.
    """
    spectrum_files = find_spectrum_files(peak_path)
    if not spectrum_files:
        return *resolve_peak_paths(peak_path), False
    return read_spectrum_files(spectrum_files, cache_dir), Path(peak_path).stem, True


def check_inference_inputs(config: DictConfig, peak_paths: list[Path]) -> list[Path]:
    """Check the spectra before the model loads and resolve ``inference.precursor_match_mode=auto``.

    ``auto`` becomes ``window`` when every spectrum with a precursor charge has an isolation window
    and ``ppm`` when none has. One mode applies to the whole run, so a mix is an error. Streamed
    Arrow data is not checked, and ``auto`` becomes ``window`` for it.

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
        If there are no HDF libraries at ``peak_paths``.
    InputFileError
        If no spectrum has a precursor charge.
    IsolationWindowMissing
        If ``auto`` finds isolation windows for only some of the spectra.
    ValueError
        If ``inference.precursor_match_mode`` is unknown.
    """
    auto = config.inference.precursor_match_mode == "auto"
    if not auto:
        validate_precursor_match_mode(config.inference.precursor_match_mode)
    if config.data.dataset_type == "streaming":
        if auto:
            config.inference.precursor_match_mode = "window"
        return peak_paths

    hdf_files = resolve_hdf_paths(peak_paths, limit=config.data.limit_loaded_files)
    if not hdf_files:
        raise FileNotFoundError(
            f"No raw, mzML, MGF or HDF spectra at {', '.join(map(str, peak_paths))}. Arrow shards need "
            "data.dataset_type=streaming and inference.sort_by_precursor_mass=false."
        )
    counts = pd.DataFrame([_count_spectra(Path(hdf_file), windows=auto) for hdf_file in hdf_files])
    uncharged = counts["charged"] == 0
    uncharged_runs = ", ".join(path.stem for path in counts.loc[uncharged, "path"])
    if uncharged.all():
        raise InputFileError(
            f"None of the {counts['spectra'].sum()} spectra in {uncharged_runs} has a precursor charge, "
            "so none can be sequenced. Export the spectra again with their charges."
        )
    if uncharged.any():
        logger.warning(f"No spectrum has a precursor charge, so nothing is sequenced in: {uncharged_runs}")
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
            values = np.column_stack([precursors[column][:] for column in ISOLATION_WINDOW_COLUMNS])
            counts["windowed"] = int((charged & ~np.isnan(values.astype(np.float64)).any(axis=1)).sum())
    return counts
