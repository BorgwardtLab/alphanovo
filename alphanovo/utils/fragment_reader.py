"""Indexed reads from globally addressed Arrow shards."""

import bisect
import dataclasses
import json
import multiprocessing
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
from pyarrow import ipc


@dataclasses.dataclass(frozen=True)
class ShardIndexEntry:
    """Global row range occupied by one Arrow shard."""

    path: Path
    start: int
    num_rows: int

    @property
    def stop(self) -> int:
        """Return the exclusive global stop index."""
        return self.start + self.num_rows


def _read_num_rows(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(batch.num_rows for batch in ipc.open_stream(handle))


def _entries(paths: list[Path], counts: list[int]) -> list[ShardIndexEntry]:
    entries = []
    offset = 0
    for path, count in zip(paths, counts, strict=True):
        entries.append(ShardIndexEntry(path, offset, count))
        offset += count
    return entries


def build_fragment_index(fragment_dir: Path, cache_path: Path, *, workers: int) -> list[ShardIndexEntry]:
    """Build or load global fragment-shard row ranges."""
    paths = sorted(fragment_dir.glob("data-*.arrow"))
    if not paths:
        raise FileNotFoundError(f"No fragment shards found in {fragment_dir}")
    files = [{"name": path.name, "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns} for path in paths]
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached.get("files") == files:
            return _entries(paths, cached["num_rows"])
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            counts = pool.map(_read_num_rows, paths)
    else:
        counts = [_read_num_rows(path) for path in paths]
    cache_path.write_text(json.dumps({"files": files, "num_rows": counts}))
    return _entries(paths, counts)


class FragmentReader:
    """Read global row ranges while caching at most one source shard."""

    def __init__(self, index: Sequence[ShardIndexEntry]) -> None:
        if not index:
            raise ValueError("Fragment index cannot be empty.")
        self.index = index
        self.stops = [entry.stop for entry in index]
        self.cached_index = -1
        self.cached_table: pa.Table | None = None

    def take(self, start: int, stop: int, columns: Sequence[str]) -> dict[str, np.ndarray]:
        """Return selected columns for a half-open global row range."""
        if start < 0 or stop < start or stop > self.stops[-1]:
            raise RuntimeError(f"Invalid fragment range [{start}, {stop}) for {self.stops[-1]} rows.")
        chunks: dict[str, list[np.ndarray]] = {column: [] for column in columns}
        shard_index = bisect.bisect_right(self.stops, start)
        while shard_index < len(self.index) and self.index[shard_index].start < stop:
            entry = self.index[shard_index]
            table = self._load(shard_index)
            local_start = max(start, entry.start) - entry.start
            local_stop = min(stop, entry.stop) - entry.start
            for column, arrays in chunks.items():
                arrays.append(table[column].slice(local_start, local_stop - local_start).to_numpy(zero_copy_only=False))
            shard_index += 1
        return {
            column: values[0] if len(values) == 1 else np.concatenate(values) if values else np.empty(0)
            for column, values in chunks.items()
        }

    def _load(self, shard_index: int) -> pa.Table:
        if shard_index != self.cached_index:
            entry = self.index[shard_index]
            with entry.path.open("rb") as handle:
                table = ipc.open_stream(handle).read_all()
            if table.num_rows != entry.num_rows:
                raise RuntimeError(f"Fragment index is stale for {entry.path}.")
            self.cached_index = shard_index
            self.cached_table = table
        if self.cached_table is None:
            raise RuntimeError("Fragment shard was not loaded.")
        return self.cached_table
