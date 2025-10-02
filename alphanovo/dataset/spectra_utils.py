"""Shared, stateless helpers used by dataset and loader classes.

The functions here SHOULD NOT depend on any Torch, lightning or class state -
that way they are import-light and can be re-used by preprocessing scripts or
interactive notebooks without pulling the full training stack.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import spectrum_utils.spectrum as sus
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

VALID_HDF_SUFFIXES = (".hdf", ".h5")


def ensure_mandatory_columns(columns: Sequence[str], mandatory: Sequence[str]) -> list[str]:
    """Return *columns* with any missing *mandatory* entries appended."""
    result = list(columns)
    for m in mandatory:
        if m not in result:
            result.append(m)
    return result


def calculate_total_rows(paths: Sequence[str | Path]) -> tuple[int, int]:
    """Return *(precursor_rows, fragment_rows)* over all given HDF paths."""
    total_precursor_rows = 0
    total_fragment_rows = 0
    for p in paths:
        with h5py.File(p, "r") as f:
            total_precursor_rows += f["library"]["precursor_df"]["charge"].shape[0]
            total_fragment_rows += f["library"]["fragment_df"]["mz"].shape[0]
    return total_precursor_rows, total_fragment_rows


def preallocate_arrays(
    total_precursor_rows: int,
    total_fragment_rows: int,
    precursor_columns: Sequence[str],
    fragment_columns: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Pre-allocate numpy arrays large enough to hold the merged library."""
    precursor_data: dict[str, np.ndarray] = {}
    fragment_data: dict[str, np.ndarray] = {}

    for col in precursor_columns:
        if col in {"sequence", "mods", "mod_sites", "raw_name", "activation"}:
            precursor_data[col] = np.zeros(total_precursor_rows, dtype=object)
        elif col in {"flat_frag_start_idx", "flat_frag_stop_idx", "spec_idx", "nAA", "charge"}:
            precursor_data[col] = np.zeros(total_precursor_rows, dtype=int)
        else:
            precursor_data[col] = np.zeros(total_precursor_rows, dtype=np.float64)

    for col in fragment_columns:
        fragment_data[col] = np.zeros(total_fragment_rows, dtype=np.float32)

    return precursor_data, fragment_data


def get_spectrum_data(
    container: Any,
    start: int,
    stop: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract m/z and intensity arrays from *container* between *start* and *stop*.

    *container* can be either:
    • a SpecLibFlat.fragment_df with *mz* and *intensity* columns, or
    • an h5py.File object with library.fragment_df.mz and library.fragment_df.intensity.
    """
    if isinstance(container, SpecLibFlat):
        mz_array = container.fragment_df["mz"].to_numpy()
        intensity_array = container.fragment_df["intensity"].to_numpy()
        return mz_array[start:stop], intensity_array[start:stop]

    if isinstance(container, h5py.File):
        mz = container["library"]["fragment_df"]["mz"][start:stop]
        intensity = container["library"]["fragment_df"]["intensity"][start:stop]
        return mz, intensity

    raise TypeError(f"Unsupported container type: {type(container)}")


def preprocess_spectrum(  # noqa: PLR0913
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float,
    precursor_charge: int,
    *,
    min_mz: float = 140.0,
    max_mz: float = 2500.0,
    min_intensity: float = 0.01,
    remove_precursor_tol: float = 2.0,
    n_peaks: int = 150,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove noise peaks and intensities, normalise and return (mzs, intensities)."""
    spectrum = sus.MsmsSpectrum("", precursor_mz, precursor_charge, mzs, intensities)
    spectrum.set_mz_range(min_mz, max_mz)
    if len(spectrum.mz) == 0:
        logger.warning("No peaks remain after setting m/z range.")
        return np.array([0]), np.array([0])

    spectrum.remove_precursor_peak(remove_precursor_tol, "Da")
    if len(spectrum.mz) == 0:
        logger.warning("No peaks remain after removing precursor peak.")
        return np.array([0]), np.array([0])

    spectrum.filter_intensity(min_intensity, n_peaks)
    if len(spectrum.mz) == 0:
        logger.warning("No peaks remain after intensity filtering.")
        return np.array([0]), np.array([0])

    spectrum.scale_intensity("root", 1)
    norm_intens = spectrum.intensity / np.linalg.norm(spectrum.intensity)
    return spectrum.mz, norm_intens


def load_fragments(
    file_handler: h5py.File,
    fragment_idx: int,
    fragment_data: dict[str, np.ndarray],
    fragment_columns: Sequence[str],
) -> int:
    """Copy fragment df columns from *file_handler* into *fragment_data* buffer.

    Returns the updated `fragment_idx`. This logic was duplicated in LibLoader
    and SpectraIterableDataset; now centralised.
    """
    fragment_df_current = file_handler["library"]["fragment_df"]
    n_fragments = fragment_df_current["mz"].shape[0]

    for col in fragment_columns:
        fragment_data[col][fragment_idx : fragment_idx + n_fragments] = fragment_df_current[col][:]

    return fragment_idx + n_fragments


def load_precursors(  # noqa: PLR0913
    file_handler: h5py.File,
    precursor_idx: int,
    fragment_idx: int,
    precursor_columns: Sequence[str],
    precursor_data: dict[str, np.ndarray],
    *,
    min_sequence_coverage: float = 0.0,
) -> tuple[int, int, dict[str, list[str]]]:
    """Copy precursor rows into the pre-allocated *precursor_data* arrays.

    Parameters
    ----------
    file_handler
        Open HDF5 library file.
    precursor_idx, fragment_idx
        Current write offsets for precursor and fragment tables.
    precursor_columns
        Columns to be copied.
    precursor_data
        Buffer returned by `preallocate_arrays` - modified **in-place**.
    min_sequence_coverage
        Optional filter. Rows with coverage < threshold are skipped.

    Returns
    -------
    precursor_idx, fragment_idx, missing_columns
        The updated precursor and fragment indices, and a dictionary of missing columns.
    """
    precursor_df_current = file_handler["library"]["precursor_df"]

    if min_sequence_coverage > 0 and "sequence_coverage" in precursor_df_current:
        seq_cov = precursor_df_current["sequence_coverage"][:]
        valid_mask = seq_cov >= min_sequence_coverage
        if not np.any(valid_mask):
            return precursor_idx, fragment_idx, {"missing_columns": []}
        valid_indices = np.where(valid_mask)[0]
    else:
        valid_indices = np.arange(precursor_df_current["charge"].shape[0])

    n_precursors = len(valid_indices)
    missing_columns: dict[str, list[str]] = {"missing_columns": []}

    for col in precursor_columns:
        if col not in precursor_df_current:
            missing_columns["missing_columns"].append(col)
            continue

        raw = precursor_df_current[col][:][valid_indices]
        data = _convert_column(col, raw)

        precursor_data[col][precursor_idx : precursor_idx + n_precursors] = data

    precursor_data["flat_frag_start_idx"][precursor_idx : precursor_idx + n_precursors] += fragment_idx
    precursor_data["flat_frag_stop_idx"][precursor_idx : precursor_idx + n_precursors] += fragment_idx

    return precursor_idx + n_precursors, fragment_idx, missing_columns


def load_speclibs(
    paths: Sequence[str | Path],
    precursor_columns: Sequence[str],
    fragment_columns: Sequence[str],
    *,
    min_sequence_coverage: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and merge multiple flat spectral libraries.

    This replaces the previously duplicated ``_load_speclibs`` methods in
    ``LibLoader`` and ``SpectraIterableDataset``.

    Parameters
    ----------
    paths
        Iterable of HDF5 library paths.
    precursor_columns, fragment_columns
        Columns to extract for the precursor and fragment tables.
    min_sequence_coverage
        Optional filtering threshold - precursors with sequence coverage below
        the given value are skipped.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The merged precursor and fragment DataFrames.
    """
    total_precursor_rows, total_fragment_rows = calculate_total_rows(paths)

    precursor_data, fragment_data = preallocate_arrays(
        total_precursor_rows,
        total_fragment_rows,
        precursor_columns,
        fragment_columns,
    )

    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )

    precursor_idx = 0
    fragment_idx = 0
    missing_columns_all: dict[str, list[str]] = {"path": [], "missing_columns": []}

    with Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    ) as progress:
        task = progress.add_task("Loading spectral libraries", total=len(paths))
        for p in paths:
            progress.update(task, advance=1)
            with h5py.File(p, "r") as f:
                precursor_idx, fragment_idx, missing_columns = load_precursors(
                    f,
                    precursor_idx,
                    fragment_idx,
                    precursor_columns,
                    precursor_data,
                    min_sequence_coverage=min_sequence_coverage,
                )
                for col in missing_columns["missing_columns"]:
                    missing_columns_all["path"].append(Path(p).name)
                    missing_columns_all["missing_columns"].append(col)

                fragment_idx = load_fragments(
                    f,
                    fragment_idx,
                    fragment_data,
                    fragment_columns,
                )

    if precursor_idx < total_precursor_rows:
        for col in precursor_columns:
            precursor_data[col] = precursor_data[col][:precursor_idx]

    if fragment_idx < total_fragment_rows:
        for col in fragment_columns:
            fragment_data[col] = fragment_data[col][:fragment_idx]

    if missing_columns_all["missing_columns"]:
        missing_df = pd.DataFrame(missing_columns_all)
        logger.warning(f"Missing columns across libraries:\n{missing_df}")

    return pd.DataFrame(precursor_data, copy=False), pd.DataFrame(fragment_data, copy=False)


def resolve_hdf_paths(
    root: str | Path | Sequence[str | Path],
    *,
    limit: int | None = None,
) -> list[str]:
    if isinstance(root, (str, Path)):
        roots = [Path(root)]
    else:
        roots = [Path(r) for r in root]

    paths: set[Path] = set()
    invalid: list[Path] = []

    for r in roots:
        if r.is_dir():
            for suffix in VALID_HDF_SUFFIXES:
                paths.update(r.glob(f"*{suffix}"))
        elif r.is_file() and r.suffix.lower() in VALID_HDF_SUFFIXES:
            paths.add(r)
        else:
            invalid.append(r)

    for p in invalid:
        logger.warning(f"Path {p} is not a valid HDF file or directory - skipped.")

    sorted_paths = sorted(paths)
    if limit is not None:
        sorted_paths = sorted_paths[:limit]
        logger.info(f"Limited loading to {len(sorted_paths)} files.")

    return [str(p.resolve()) for p in sorted_paths]


def _decode_utf8(arr: np.ndarray) -> np.ndarray:
    return np.vectorize(lambda x: x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else x)(arr)


_COLUMN_CONVERTERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "sequence": _decode_utf8,
    "mods": _decode_utf8,
    "mod_sites": _decode_utf8,
    "raw_name": _decode_utf8,
    "activation": _decode_utf8,
    "flat_frag_start_idx": lambda a: a.astype(int, copy=False),
    "flat_frag_stop_idx": lambda a: a.astype(int, copy=False),
    "precursor_mz": lambda a: a.astype(np.float32, copy=False),
}


def _convert_column(col: str, arr: np.ndarray) -> np.ndarray:
    """Apply the converter registered for *col* or return *arr* unchanged."""
    return _COLUMN_CONVERTERS.get(col, lambda x: x)(arr)


def convert_single_value(column: str, value: Any) -> Any:
    """
    Convert a single value based on column type.
    Handles both scalar values (HDF5 single access) and arrays (batch operations).

    Parameters
    ----------
    column : str
        Column name to determine conversion
    value : Any
        Value to convert

    Returns
    -------
    Any
        Converted value with appropriate type
    """
    if column in {"sequence", "mods", "mod_sites", "raw_name", "activation"}:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        if isinstance(value, np.ndarray) and value.dtype.kind in ("S", "U"):
            return _decode_utf8(value)

    elif column in {"flat_frag_start_idx", "flat_frag_stop_idx", "spec_idx", "nAA", "charge"}:
        return int(value) if np.isscalar(value) else value.astype(int, copy=False)

    elif column in {"precursor_mz", "rt_norm", "sequence_coverage"}:
        return float(value) if np.isscalar(value) else value.astype(np.float32, copy=False)

    return value


def build_precursor_dict(
    source: SpecLibFlat | h5py.File | h5py.Group,
    idx: int,
    columns: list[str],
    file_offset: int = 0,
) -> dict[str, Any]:
    """
    Build a dictionary of precursor data from any data source.

    Parameters
    ----------
    source : SpecLibFlat or h5py.File or h5py.Group
        Data source containing precursor information
    idx : int
        Local index within this source
    columns : list[str]
        Columns to extract
    file_offset : int
        Fragment index offset for multi-file scenarios

    Returns
    -------
    dict[str, Any]
        Dictionary with consistent typing regardless of source
    """
    if isinstance(source, SpecLibFlat):
        row = source.precursor_df.iloc[idx]
        result = {col: row[col] for col in columns}

    elif isinstance(source, (h5py.File, h5py.Group)):
        if isinstance(source, h5py.File):
            precursor_df = source["library"]["precursor_df"]
        else:
            precursor_df = source

        result = {}
        for col in columns:
            if col in precursor_df:
                value = precursor_df[col][idx]
                result[col] = convert_single_value(col, value)

    else:
        raise TypeError(f"Unsupported source type: {type(source)}")

    if file_offset > 0:
        if "flat_frag_start_idx" in result:
            result["flat_frag_start_idx"] += file_offset
        if "flat_frag_stop_idx" in result:
            result["flat_frag_stop_idx"] += file_offset

    return result
