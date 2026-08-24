"""Shared Arrow filtering, split writing, and dataset finalization."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow as pa
from datasets import DatasetInfo
from pyarrow import compute as pc
from pyarrow import ipc


def _text(value: Any) -> str:
    if isinstance(value, np.generic):
        return _text(value.item())
    if isinstance(value, bytes):
        return value.decode()
    return str(value)


def load_validation_keys(directory: Path) -> set[str]:
    """Load validation raw-file names from alphabase HDF libraries."""
    paths = sorted(directory.rglob("*.hdf"))
    if not paths:
        raise FileNotFoundError(f"No validation HDF files under {directory}")
    keys: set[str] = set()
    for path in paths:
        with h5py.File(path, "r") as handle:
            if "library/precursor_df" in handle:
                precursor = handle["library/precursor_df"]
            elif "precursor" in handle:
                precursor = handle["precursor"]
            else:
                raise KeyError(f"{path} has no precursor table")
            if "metadata_raw_name" not in precursor:
                raise KeyError(f"{path} precursor table has no metadata_raw_name")
            keys.update(_text(value) for value in precursor["metadata_raw_name"][:])
    if not keys:
        raise ValueError(f"No validation keys found under {directory}")
    return keys


@dataclass(frozen=True)
class Filters:
    """Optional row filters applied before split routing."""

    exclude_etd: bool = False
    min_pif: float | None = None
    min_sequence_coverage: float | None = None

    def apply(self, table: pa.Table) -> tuple[pa.Table, dict[str, int]]:
        """Filter a table and return sequential per-filter drop counts."""
        keep = np.ones(table.num_rows, dtype=bool)
        drops: dict[str, int] = {}
        predicates = []
        if self.exclude_etd:
            is_etd = pc.fill_null(pc.match_substring(table["activation"], "etd", ignore_case=True), fill_value=False)
            predicates.append(("etd", pc.invert(is_etd).to_numpy(zero_copy_only=False)))
        if self.min_pif is not None:
            values = table["pif"].to_numpy(zero_copy_only=False)
            predicates.append(("pif", np.nan_to_num(values, nan=-1.0) >= self.min_pif))
        if self.min_sequence_coverage is not None:
            values = table["sequence_coverage"].to_numpy(zero_copy_only=False)
            predicates.append(("sequence_coverage", np.nan_to_num(values, nan=-1.0) >= self.min_sequence_coverage))
        for name, predicate in predicates:
            drops[name] = int((keep & ~predicate).sum())
            keep &= predicate
        return table.filter(pa.array(keep)), drops


class SplitWriter:
    """Stream tables into fixed-row worker part files."""

    def __init__(self, directory: Path, schema: pa.Schema, rows_per_shard: int, worker_id: int) -> None:
        self.directory = directory
        self.schema = schema
        self.rows_per_shard = rows_per_shard
        self.worker_id = worker_id
        self.paths: list[Path] = []
        self.rows_written = 0
        self._rows_open = 0
        self._handle = None
        self._writer = None
        directory.mkdir(parents=True, exist_ok=True)

    def add(self, table: pa.Table) -> None:
        """Append a table, splitting it across output shards as needed."""
        offset = 0
        while offset < table.num_rows:
            if self._writer is None:
                path = self.directory / f"part-{self.worker_id:04d}-{len(self.paths):05d}.arrow"
                self._handle = path.open("wb")
                self._writer = ipc.new_stream(self._handle, self.schema)
                self.paths.append(path)
            size = min(self.rows_per_shard - self._rows_open, table.num_rows - offset)
            self._writer.write_table(table.slice(offset, size))
            self._rows_open += size
            self.rows_written += size
            offset += size
            if self._rows_open == self.rows_per_shard:
                self._close_part()

    def close(self) -> None:
        """Close the current partial shard."""
        self._close_part()

    def _close_part(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._handle.close()
            self._writer = None
            self._handle = None
            self._rows_open = 0


def balanced_shard_sizes(total_rows: int, num_shards: int) -> list[int]:
    """Distribute rows across non-empty shards with sizes differing by at most one."""
    if num_shards < 1:
        raise ValueError("num_shards must be at least 1")
    if total_rows < num_shards:
        raise ValueError(f"Cannot write {num_shards} non-empty shards from {total_rows} rows")
    base, remainder = divmod(total_rows, num_shards)
    return [base + int(index < remainder) for index in range(num_shards)]


def balance_paths_by_size(paths: list[Path], workers: int) -> list[list[Path]]:
    """Distribute paths across workers using greedy file-size balancing."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    assignments: list[tuple[int, list[Path]]] = [(0, []) for _ in range(min(workers, len(paths)))]
    paths_and_sizes = sorted(((path, path.stat().st_size) for path in paths), key=lambda item: item[1], reverse=True)
    for path, path_size in paths_and_sizes:
        index = min(range(len(assignments)), key=lambda item: assignments[item][0])
        size, assigned = assignments[index]
        assigned.append(path)
        assignments[index] = size + path_size, assigned
    return [sorted(assigned) for _, assigned in assignments]


def prepare_output(root: Path, splits: tuple[str, ...], *, overwrite: bool) -> None:
    """Create split directories and remove old Arrow shards when allowed."""
    for split in splits:
        directory = root / split
        existing = list(directory.glob("*.arrow")) if directory.exists() else []
        if existing and not overwrite:
            raise FileExistsError(f"Arrow shards already exist in {directory}; use --overwrite.")
        for path in existing:
            path.unlink()
        directory.mkdir(parents=True, exist_ok=True)


def passthrough_split_names(root: Path, *, exclude: frozenset[str] = frozenset({"train"})) -> list[str]:
    """Return every non-training split present under ``root``, in stable order.

    Stages that rewrite only the training split must carry the rest through untouched, and the
    set of them is open-ended: alongside ``validation`` and ``test`` a dataset may hold named
    holdouts such as ``benchmark_holdout``. Hardcoding names silently drops the others.

    A directory counts as a split when it holds Arrow shards, or is a symlink to one. ``test``
    is always reported so callers keep emitting its zero row count.

    Parameters
    ----------
    root : Path
        Dataset root to inspect.
    exclude : frozenset[str]
        Split names to leave out, by default the training split.

    Returns
    -------
    list[str]
        Sorted split names.
    """
    names = {"test"}
    for entry in root.iterdir():
        if entry.name in exclude or entry.name.startswith("_"):
            continue
        if entry.is_symlink() or (entry.is_dir() and next(entry.glob("data-*.arrow"), None) is not None):
            names.add(entry.name)
    return sorted(names - exclude)


def write_dataset_metadata(root: Path, counts: dict[str, int]) -> None:
    """Write Hugging Face dataset split metadata."""
    split_metadata = {name: {"num_examples": int(count)} for name, count in counts.items()}
    (root / "dataset_dict.json").write_text(json.dumps({"splits": split_metadata}))
    DatasetInfo(
        splits={
            name: {
                "name": name,
                "num_examples": int(count),
                "num_bytes": sum(path.stat().st_size for path in (root / name).glob("*.arrow")),
            }
            for name, count in counts.items()
        }
    ).write_to_directory(str(root))


def row_from_table(table: pa.Table, row_index: int) -> dict[str, Any]:
    """Return one Arrow table row as a Python dictionary."""
    return {name: table.column(name)[row_index].as_py() for name in table.schema.names}


def table_from_rows(rows: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    """Build an Arrow table with a fixed schema from row dictionaries."""
    return pa.Table.from_pylist(rows, schema=schema)


def write_arrow_stream(path: Path, table: pa.Table) -> None:
    """Write a table as an Arrow IPC stream."""
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def finalize_dataset(root: Path, schema: pa.Schema, paths: dict[str, list[Path]], counts: dict[str, int]) -> None:
    """Finalize worker parts, materialize empty splits, and write HF metadata."""
    for split in counts:
        ordered = sorted(paths.get(split, []), key=lambda path: path.name)
        if ordered:
            for index, path in enumerate(ordered):
                path.rename(path.with_name(f"data-{index:05d}-of-{len(ordered):05d}.arrow"))
        else:
            path = root / split / "data-00000-of-00001.arrow"
            with path.open("wb") as handle, ipc.new_stream(handle, schema) as writer:
                writer.write_table(pa.Table.from_batches([], schema=schema))
    write_dataset_metadata(root, counts)
