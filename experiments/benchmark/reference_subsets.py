"""Subset flat reference libraries without rebuilding acquisition metadata or peaks."""

import os
import tempfile
from collections.abc import Iterator, Sequence
from itertools import pairwise
from numbers import Integral
from pathlib import Path

import h5py
import numpy as np

_COPY_ELEMENTS = 65_536
_REFERENCE_TABLES = {"/library/precursor_df", "/library/fragment_df"}


def _table(source: h5py.File, path: str, required: set[str]) -> h5py.Group:
    if path not in source or not isinstance(source[path], h5py.Group):
        raise ValueError(f"missing reference table {path}")
    group = source[path]
    if missing := required - group.keys():
        raise ValueError(f"{path}: missing required columns {sorted(missing)}")
    lengths = set()
    for name, column in group.items():
        if not isinstance(column, h5py.Dataset) or column.ndim != 1:
            raise ValueError(f"{path}/{name}: reference columns must be one-dimensional datasets")
        lengths.add(len(column))
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError(f"{path}: reference columns must have equal nonempty lengths")
    return group


def _source_rows(precursor: h5py.Group, source_rows: Sequence[int]) -> np.ndarray:
    count = len(precursor["spec_idx"])
    values = tuple(source_rows)
    if not values or any(not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) for value in values):
        raise ValueError("source_rows must contain nonempty integer spectrum positions")
    if values[0] < 0 or values[-1] >= count or any(left >= right for left, right in pairwise(values)):
        raise ValueError("source_rows must be strictly increasing unique spectrum positions within source bounds")
    if not np.issubdtype(precursor["spec_idx"].dtype, np.integer):
        raise ValueError("source spec_idx must have an integer dtype")
    if len(values) - 1 > np.iinfo(precursor["spec_idx"].dtype).max:
        raise ValueError("dense spectrum IDs do not fit source spec_idx dtype")
    return np.asarray(values, dtype=np.int64)


def _fragment_spans(
    precursor: h5py.Group, fragments: h5py.Group, source_rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    names = ("flat_frag_start_idx", "flat_frag_stop_idx")
    if any(not np.issubdtype(precursor[name].dtype, np.integer) for name in names):
        raise ValueError("source fragment offsets must have integer dtypes")
    starts, stops = (precursor[name][source_rows] for name in names)
    if np.any(starts < 0) or np.any(stops <= starts) or np.any(stops > len(fragments["mz"])):
        raise ValueError("selected spectra have empty or out-of-bounds fragment spans")
    count = sum(int(stop) - int(start) for start, stop in zip(starts, stops, strict=True))
    if any(count > np.iinfo(precursor[name].dtype).max for name in names):
        raise ValueError("subset fragment offsets do not fit the source dtypes")
    if any(fragments[name].dtype.kind not in "fiu" for name in ("mz", "intensity")):
        raise ValueError("source fragment m/z and intensity must have real numeric dtypes")
    return starts, stops


def _copy_attributes(source: h5py.Group | h5py.Dataset, destination: h5py.Group | h5py.Dataset) -> None:
    for name, value in source.attrs.items():
        destination.attrs.create(name, value, dtype=source.attrs.get_id(name).dtype)


def _copy_metadata(source: h5py.File, destination: h5py.File) -> None:
    _copy_attributes(source, destination)

    def copy_item(name: str, item: h5py.Group | h5py.Dataset) -> None:
        if any(item.name == table or item.name.startswith(table + "/") for table in _REFERENCE_TABLES):
            return
        if isinstance(item, h5py.Group):
            _copy_attributes(item, destination.create_group(name))
        elif item.shape == () or item.size == 0:
            source.copy(item, destination, name=name)
        else:
            raise ValueError(f"unsupported nonempty derived or auxiliary reference table: {item.name}")

    source.visititems(copy_item)


def _output_column(source: h5py.Dataset, destination: h5py.Group, size: int) -> h5py.Dataset:
    column = destination.create_dataset(
        source.name.rsplit("/", 1)[-1],
        shape=(size,),
        dtype=source.dtype,
        chunks=True if source.chunks else None,
        compression=source.compression,
        compression_opts=source.compression_opts,
        shuffle=source.shuffle,
        fletcher32=source.fletcher32,
    )
    _copy_attributes(source, column)
    return column


def _copy_precursors(
    source: h5py.Group, destination: h5py.Group, source_rows: np.ndarray, starts: np.ndarray, stops: np.ndarray
) -> None:
    _copy_attributes(source, destination)
    new_stops = np.cumsum(stops.astype(np.int64) - starts.astype(np.int64))
    replacements = {
        "spec_idx": np.arange(len(source_rows), dtype=source["spec_idx"].dtype),
        "flat_frag_start_idx": np.concatenate(([0], new_stops[:-1])),
        "flat_frag_stop_idx": new_stops,
    }
    for name, original in source.items():
        column = _output_column(original, destination, len(source_rows))
        for start in range(0, len(source_rows), _COPY_ELEMENTS):
            stop = min(start + _COPY_ELEMENTS, len(source_rows))
            if name in replacements:
                values = replacements[name][start:stop]
            else:
                indices = source_rows[start:stop]
                selection = (
                    slice(int(indices[0]), int(indices[-1]) + 1)
                    if indices[-1] - indices[0] == len(indices) - 1
                    else indices
                )
                values = original[selection]
            column[start:stop] = values
    assert len(destination["spec_idx"]) == len(source_rows)
    assert int(destination["flat_frag_stop_idx"][-1]) == int(new_stops[-1])


def _fragment_runs(starts: np.ndarray, stops: np.ndarray) -> Iterator[tuple[int, int]]:
    first, last = int(starts[0]), int(stops[0])
    for start, stop in zip(starts[1:], stops[1:], strict=True):
        if int(start) == last:
            last = int(stop)
        else:
            yield first, last
            first, last = int(start), int(stop)
    yield first, last


def _copy_fragments(source: h5py.Group, destination: h5py.Group, starts: np.ndarray, stops: np.ndarray) -> None:
    _copy_attributes(source, destination)
    count = sum(int(stop) - int(start) for start, stop in zip(starts, stops, strict=True))
    columns = {name: _output_column(column, destination, count) for name, column in source.items()}
    output_start = 0
    for first, last in _fragment_runs(starts, stops):
        for start in range(first, last, _COPY_ELEMENTS):
            stop = min(start + _COPY_ELEMENTS, last)
            values = {name: column[start:stop] for name, column in source.items()}
            if not np.all(np.isfinite(values["mz"]) & (values["mz"] > 0)):
                raise ValueError("selected spectra contain invalid fragment m/z")
            if not np.all(np.isfinite(values["intensity"]) & (values["intensity"] >= 0)):
                raise ValueError("selected spectra contain invalid fragment intensity")
            for name, column in columns.items():
                column[output_start : output_start + stop - start] = values[name]
            output_start += stop - start
    assert output_start == count


def subset_reference_hdf(source: Path, destination: Path, source_rows: Sequence[int]) -> Path:
    """Copy selected reference spectra while retaining their acquisition fields.

    Parameters
    ----------
    source : Path
        Immutable SpecLibFlat HDF with aligned precursor and flat-fragment tables.
    destination : Path
        Fresh HDF path, installed atomically without replacing an existing file.
    source_rows : Sequence[int]
        Nonempty, strictly increasing integer precursor positions to retain.

    Returns
    -------
    Path
        Destination containing dense spectrum IDs and rebased fragment offsets.
        Every other precursor and fragment value, dtype and attribute is retained.

    Raises
    ------
    ValueError
        Invalid selections, malformed spectra, aliases of the source, or nonempty
        auxiliary tables whose alignment cannot be preserved.
    FileExistsError
        The destination already exists, including a dangling symlink.
    """
    source = source.resolve(strict=True)
    if destination.resolve() == source or (destination.exists() and destination.samefile(source)):
        raise ValueError("reference subset destination must differ from the immutable source")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"reference subset destination already exists: {destination}")
    with h5py.File(source, "r") as original:
        precursor = _table(original, "library/precursor_df", {"spec_idx", "flat_frag_start_idx", "flat_frag_stop_idx"})
        fragments = _table(original, "library/fragment_df", {"mz", "intensity"})
        indices = _source_rows(precursor, source_rows)
        starts, stops = _fragment_spans(precursor, fragments, indices)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".hdf", dir=destination.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            with h5py.File(temporary, "w") as output:
                _copy_metadata(original, output)
                _copy_precursors(precursor, output.create_group("library/precursor_df"), indices, starts, stops)
                _copy_fragments(fragments, output.create_group("library/fragment_df"), starts, stops)
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination
