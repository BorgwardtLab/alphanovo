"""Shared, stateless helpers used by dataset and loader classes.

The functions here SHOULD NOT depend on lightning or class state - that way
they stay reusable by preprocessing scripts or interactive notebooks.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from loguru import logger
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS, validate_isolation_window_completeness

VALID_HDF_SUFFIXES = (".hdf", ".h5")


def ensure_mandatory_columns(columns: Sequence[str], mandatory: Sequence[str]) -> list[str]:
    """Return *columns* with any missing *mandatory* entries appended."""
    result = list(columns)
    for m in mandatory:
        if m not in result:
            result.append(m)
    return result


def scan_hdf_files(
    paths: Sequence[str | Path],
    required_columns: set[str],
    optional_columns: set[str] | None = None,
) -> tuple[int, int]:
    """Scan HDF files: count rows and validate required columns exist.

    Parameters
    ----------
    paths
        HDF5 library paths to scan.
    required_columns
        Precursor columns that must exist in each file unless listed in
        ``optional_columns``.
    optional_columns
        Precursor columns that may be absent from an entire file. A partial
        isolation-window schema is treated as absent and filled with NaN.

    Returns
    -------
    tuple[int, int]
        (precursor_rows, fragment_rows) totals.

    Raises
    ------
    ValueError
        If required_columns missing from any file.
    """
    total_precursor_rows = 0
    total_fragment_rows = 0
    optional_columns = optional_columns or set()

    for p in paths:
        with h5py.File(p, "r") as f:
            precursor_df = f["library"]["precursor_df"]
            total_precursor_rows += precursor_df["charge"].shape[0]
            total_fragment_rows += f["library"]["fragment_df"]["mz"].shape[0]

            hdf_cols = set(precursor_df.keys())
            validate_isolation_window_completeness(hdf_cols, where=str(p))
            missing = (required_columns - optional_columns) - hdf_cols
            if missing:
                raise ValueError(f"Columns {missing} not found in {p}")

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

    string_columns = {
        "sequence",
        "mods",
        "mod_sites",
        "raw_name",
        "source_file",
        "activation",
        "metadata_project_name",
        "metadata_partition_name",
        "metadata_raw_name",
        "proteins",
    }
    integer_columns = {
        "flat_frag_start_idx",
        "flat_frag_stop_idx",
        "spec_idx",
        "nAA",
    }

    for col in precursor_columns:
        if col in string_columns:
            precursor_data[col] = np.zeros(total_precursor_rows, dtype=object)
        elif col in integer_columns:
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
    • a ``pandas.DataFrame`` with *mz* and *intensity* columns, or
    • an ``h5py.File`` object pointing at the HDF spectral library.
    """
    if isinstance(container, pd.DataFrame):
        slice_df = container.iloc[start:stop]
        return slice_df["mz"].to_numpy(), slice_df["intensity"].to_numpy()

    if isinstance(container, h5py.File):
        mz = container["library"]["fragment_df"]["mz"][start:stop]
        intensity = container["library"]["fragment_df"]["intensity"][start:stop]
        return mz, intensity

    raise TypeError(f"Unsupported container type: {type(container)}")


def select_peak_indices(
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float,
    precursor_charge: int,
    preprocessing: PreprocessingConfig,
) -> np.ndarray:
    """Return sorted indices of peaks surviving all filters.

    Applies the filter cascade (m/z range, precursor removal,
    relative-intensity threshold, top-k) and returns **indices** into the
    original arrays so that per-peak annotation columns can be sliced
    with the same selection.

    Parameters
    ----------
    mzs : np.ndarray
        Raw m/z values.
    intensities : np.ndarray
        Raw intensity values, same length as *mzs*.
    precursor_mz : float
        Precursor m/z for precursor-peak removal.
    precursor_charge : int
        Precursor charge state (unused, kept for API symmetry).
    preprocessing : PreprocessingConfig
        Filter thresholds.

    Returns
    -------
    np.ndarray
        Sorted integer indices into the original *mzs*/*intensities*.
    """
    idx = np.arange(len(mzs))

    mask = (mzs >= preprocessing.min_mz) & (mzs <= preprocessing.max_mz)
    idx = idx[mask]
    if len(idx) == 0:
        return idx

    mask = np.abs(mzs[idx] - precursor_mz) > preprocessing.remove_precursor_tol
    idx = idx[mask]
    if len(idx) == 0:
        return idx

    max_int = intensities[idx].max()
    if max_int > 0:
        mask = intensities[idx] >= preprocessing.min_intensity * max_int
        idx = idx[mask]
    if len(idx) == 0:
        return idx

    if len(idx) > preprocessing.n_peaks:
        top_k = np.argpartition(intensities[idx], -preprocessing.n_peaks)[-preprocessing.n_peaks :]
        idx = idx[top_k]

    return idx[np.argsort(mzs[idx])]


def scale_and_normalize_intensities(intensities: np.ndarray) -> np.ndarray:
    """Root-scale and L2-normalize intensities.

    Parameters
    ----------
    intensities : np.ndarray
        Raw intensity values.

    Returns
    -------
    np.ndarray
        Normalized intensity values (float32).
    """
    scaled = np.sqrt(intensities).astype(np.float32)
    norm = np.linalg.norm(scaled)
    if norm > 0:
        scaled /= norm
    return scaled


def apply_peak_selection(
    mzs: np.ndarray,
    intensities: np.ndarray,
    idx: np.ndarray,
    peak_fields: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Apply peak indices, normalize, and handle empty-spectrum sentinel.

    Parameters
    ----------
    mzs : np.ndarray
        Full m/z array.
    intensities : np.ndarray
        Full intensity array.
    idx : np.ndarray
        Indices from :func:`select_peak_indices`.
    peak_fields : dict[str, np.ndarray] | None
        Optional per-peak annotation columns to slice with *idx*.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]
        ``(filtered_mzs, filtered_intensities, filtered_peak_fields)``.
        On empty spectra, sentinel values are returned: ``[0.0]`` for
        mzs/intensities, ``[-100]`` (int64) for each peak field.
    """
    if len(idx) == 0:
        sentinel_fields = {k: np.array([-100], dtype=np.int64) for k in (peak_fields or {})}
        return np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32), sentinel_fields

    filtered_mzs = mzs[idx].astype(np.float32)
    filtered_int = scale_and_normalize_intensities(intensities[idx])
    filtered_fields = {k: v[idx] for k, v in (peak_fields or {}).items()}
    return filtered_mzs, filtered_int, filtered_fields


def preprocess_spectrum(
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float,
    precursor_charge: int,
    preprocessing: PreprocessingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove noise peaks and intensities, normalise and return (mzs, intensities).

    Backward-compatible wrapper around :func:`select_peak_indices` +
    :func:`apply_peak_selection`.
    """
    idx = select_peak_indices(mzs, intensities, precursor_mz, precursor_charge, preprocessing)
    filtered_mzs, filtered_int, _ = apply_peak_selection(mzs, intensities, idx)
    return filtered_mzs, filtered_int


def load_fragments(
    file_handler: h5py.File,
    fragment_idx: int,
    fragment_data: dict[str, np.ndarray],
    fragment_columns: Sequence[str],
) -> int:
    """Copy fragment df columns from *file_handler* into *fragment_data* buffer.

    Returns the updated `fragment_idx`.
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
    optional_columns: set[str] | None = None,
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
    optional_columns
        Columns that may be absent from an entire file. Missing optional float
        columns are filled with NaN for the corresponding rows.

    Returns
    -------
    precursor_idx, fragment_idx, missing_columns
        The updated precursor and fragment indices, and a dictionary of missing columns.

    Notes
    -----
    ``source_file`` names the file a spectrum came from. Files converted without the
    column get their own file name, so every loaded spectrum carries its provenance and
    ``(source_file, spec_idx)`` identifies a spectrum across files whose ``spec_idx``
    values overlap.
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
    optional_columns = optional_columns or set()
    isolation_columns = set(ISOLATION_WINDOW_COLUMNS)
    isolation_columns_present = set(precursor_df_current) & isolation_columns
    partial_isolation_schema = bool(isolation_columns_present) and isolation_columns_present != isolation_columns

    for col in precursor_columns:
        treat_as_missing = col not in precursor_df_current or (partial_isolation_schema and col in isolation_columns)
        if col == "source_file" and treat_as_missing:
            precursor_data[col][precursor_idx : precursor_idx + n_precursors] = Path(file_handler.filename).name
            continue
        if treat_as_missing:
            if col in optional_columns:
                precursor_data[col][precursor_idx : precursor_idx + n_precursors] = np.nan
            else:
                missing_columns["missing_columns"].append(col)
            continue

        raw = precursor_df_current[col][:][valid_indices]
        data = _convert_column(col, raw)

        precursor_data[col][precursor_idx : precursor_idx + n_precursors] = data

    precursor_data["flat_frag_start_idx"][precursor_idx : precursor_idx + n_precursors] += fragment_idx
    precursor_data["flat_frag_stop_idx"][precursor_idx : precursor_idx + n_precursors] += fragment_idx

    return precursor_idx + n_precursors, fragment_idx, missing_columns


def load_speclibs(  # noqa: PLR0913 - model inputs select a source column per file in addition to the raw columns.
    paths: Sequence[str | Path],
    precursor_columns: Sequence[str],
    fragment_columns: Sequence[str],
    *,
    min_sequence_coverage: float = 0.0,
    optional_columns: set[str] | None = None,
    model_mz_columns: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and merge multiple flat spectral libraries.

    Parameters
    ----------
    paths
        Iterable of HDF5 library paths.
    precursor_columns, fragment_columns
        Columns to extract for the precursor and fragment tables.
    min_sequence_coverage
        Optional filtering threshold - precursors with sequence coverage below
        the given value are skipped.
    optional_columns
        Columns that may be absent from an entire file and should be filled
        with missing values when absent.
    model_mz_columns
        Selected precursor m/z column per input file when loading model inputs.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The merged precursor and fragment DataFrames.
    """
    optional_columns = optional_columns or set()
    total_precursor_rows, total_fragment_rows = scan_hdf_files(
        paths,
        set(precursor_columns) - {"source_file"},
        optional_columns=optional_columns,
    )

    precursor_data, fragment_data = preallocate_arrays(
        total_precursor_rows,
        total_fragment_rows,
        precursor_columns,
        fragment_columns,
    )
    if model_mz_columns is not None:
        precursor_data["model_precursor_mz"] = np.empty(total_precursor_rows, dtype=np.float64)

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
                first_precursor = precursor_idx
                precursor_idx, fragment_idx, missing_columns = load_precursors(
                    f,
                    precursor_idx,
                    fragment_idx,
                    precursor_columns,
                    precursor_data,
                    min_sequence_coverage=min_sequence_coverage,
                    optional_columns=optional_columns,
                )
                if model_mz_columns is not None:
                    rows = slice(first_precursor, precursor_idx)
                    precursor_data["model_precursor_mz"][rows] = precursor_data[model_mz_columns[str(p)]][rows]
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
        for col in precursor_data:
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


def available_precursor_columns(path: str | Path) -> set[str]:
    """Return the precursor-table column names stored in an HDF speclib.

    Parameters
    ----------
    path
        Path to a flat spectral-library HDF5 file.

    Returns
    -------
    set[str]
        Column names available under ``library/precursor_df``.
    """
    with h5py.File(path, "r") as f:
        return set(f["library"]["precursor_df"].keys())


def _decode_utf8(arr: np.ndarray) -> np.ndarray:
    return np.vectorize(lambda x: x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else x)(arr)


_COLUMN_CONVERTERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "sequence": _decode_utf8,
    "mods": _decode_utf8,
    "mod_sites": _decode_utf8,
    "raw_name": _decode_utf8,
    "source_file": _decode_utf8,
    "activation": _decode_utf8,
    "flat_frag_start_idx": lambda a: a.astype(int, copy=False),
    "flat_frag_stop_idx": lambda a: a.astype(int, copy=False),
    "precursor_mz": lambda a: a.astype(np.float32, copy=False),
}


def _convert_column(col: str, arr: np.ndarray) -> np.ndarray:
    """Apply the converter registered for *col* or return *arr* unchanged."""
    return _COLUMN_CONVERTERS.get(col, lambda x: x)(arr)
