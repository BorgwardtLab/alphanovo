"""Resolve inference inputs, reading raw, Bruker .d, mzML and MGF files into cached HDF spectral libraries."""

import os
import tempfile
from collections import Counter
from pathlib import Path

from loguru import logger

from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.bruker_to_speclib import BrukerParser
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.converters.raw_to_speclib import ThermoRawParser
from alphanovo.utils.io import resolve_peak_paths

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


def read_spectrum_files(spectrum_files: list[Path], cache_dir: Path) -> list[Path]:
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
        reader = SPECTRUM_FILE_READERS[spectrum_file.suffix.lower()]
        data_modified_time = max(file.stat().st_mtime for file in reader.data_files(spectrum_file))
        if hdf_file.exists() and hdf_file.stat().st_mtime >= data_modified_time:
            logger.info(f"Using spectra of {spectrum_file.name} read earlier: {hdf_file}")
            continue
        with tempfile.TemporaryDirectory(dir=cache_dir) as staging:
            reader.process_single_file(spectrum_file, Path(staging), mode=ConversionMode.SPECTRA_ONLY)
            os.replace(Path(staging) / hdf_file.name, hdf_file)
    return hdf_files


def resolve_spectrum_inputs(peak_path: str | Path, cache_dir: Path) -> tuple[list[Path], str, bool]:
    """Resolve an inference input of any supported format to paths the datasets load.

    Parameters
    ----------
    peak_path : str | pathlib.Path
        Thermo raw file, Bruker ``.d`` folder, mzML or MGF file, a directory of them, or any input that
        :func:`alphanovo.utils.io.resolve_peak_paths` accepts.
    cache_dir : pathlib.Path
        Directory for the HDF libraries read from these files.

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
