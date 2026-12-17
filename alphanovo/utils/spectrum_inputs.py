"""Resolve inference inputs, reading raw, mzML and MGF files into cached HDF spectral libraries."""

import os
import tempfile
from collections import Counter
from pathlib import Path

from loguru import logger

from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.converters.raw_to_speclib import ThermoRawParser
from alphanovo.utils.io import resolve_peak_paths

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

    A library is named after the whole file name, so files that differ only in format,
    such as ``run.mzML`` and ``run.mgf``, keep separate libraries. A file whose library
    exists and is newer than the file is not read again. Each library is written under a
    temporary name and moved into place, so processes that start together, such as the
    ranks of a distributed run, never load a partial file.

    Parameters
    ----------
    spectrum_files : list[pathlib.Path]
        Raw, mzML or MGF files with distinct names.
    cache_dir : pathlib.Path
        Directory for the HDF libraries, created if missing.

    Returns
    -------
    list[pathlib.Path]
        One ``<file name>.hdf`` per input file, in input order.

    Raises
    ------
    ValueError
        If two input files from different directories share a name and would share a library.
    """
    name_counts = Counter(file.name for file in spectrum_files)
    names_repeated = sorted(name for name, count in name_counts.items() if count > 1)
    if names_repeated:
        raise ValueError(f"Spectrum files must have distinct names; repeated: {names_repeated}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    hdf_files = []
    for spectrum_file in spectrum_files:
        hdf_file = cache_dir / f"{spectrum_file.name}.hdf"
        hdf_files.append(hdf_file)
        if hdf_file.exists() and hdf_file.stat().st_mtime >= spectrum_file.stat().st_mtime:
            logger.info(f"Using spectra of {spectrum_file.name} read earlier: {hdf_file}")
            continue
        reader = SPECTRUM_FILE_READERS[spectrum_file.suffix.lower()]
        with tempfile.TemporaryDirectory(dir=cache_dir) as staging:
            reader.process_single_file(spectrum_file, Path(staging), mode=ConversionMode.SPECTRA_ONLY)
            os.replace(Path(staging) / f"{spectrum_file.stem}.hdf", hdf_file)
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
