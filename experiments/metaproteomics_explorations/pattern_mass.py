"""Closed integer mass-window lookups over sorted immutable native-hit files."""

from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import file_relations as files


class PatternMassIndex:
    """Index native pattern/mass keys without loading complete pattern hit groups.

    Parameters
    ----------
    relation : file_relations.Relation
        Single Parquet relation sorted by pattern ID and integer neutral mass.
    directory : pathlib.Path
        Private scratch parent for the memory-mapped composite keys.
    memory_bytes : int
        Resource budget; a fraction bounds the decoded row-group cache.
    payload_columns : tuple of str, optional
        Projected witness fields; defaults to every relation column.
    """

    def __init__(
        self,
        relation: files.Relation,
        directory: Path,
        memory_bytes: int,
        payload_columns: tuple[str, ...] | None = None,
    ):
        if relation.keys[:2] != ("pattern_id", "mass") or len(relation.paths) != 1:
            raise ValueError("Pattern mass lookups require one file sorted by pattern_id,mass")
        if memory_bytes < 1024:
            raise ValueError("Pattern mass lookup memory budget is too small")
        for name in ("pattern_id", "mass"):
            if relation.schema.field(name).type != pa.int64():
                raise ValueError("Native pattern and mass keys must be exact signed integers")
        self.reader = pq.ParquetFile(relation.paths[0])
        self.columns = list(relation.schema.names if payload_columns is None else payload_columns)
        self.scratch = TemporaryDirectory(prefix="pattern-mass-", dir=directory)
        self.offsets = np.zeros(self.reader.num_row_groups + 1, dtype=np.int64)
        for group in range(self.reader.num_row_groups):
            self.offsets[group + 1] = self.offsets[group] + self.reader.metadata.row_group(group).num_rows
        try:
            self.keys = self._keys(relation, Path(self.scratch.name) / "keys.npy")
        except BaseException:
            self.reader.close()
            self.scratch.cleanup()
            raise
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.budget = memory_bytes // 4

    def _keys(self, relation: files.Relation, path: Path) -> np.ndarray:
        dtype = np.dtype([("pattern_id", np.int64), ("mass", np.int64)])
        keys = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(relation.rows,))
        offset = 0
        previous = None
        for batch in files.scan_batches(relation, columns=["pattern_id", "mass"]):
            for name in ("pattern_id", "mass"):
                column = batch.column(name)
                if column.null_count:
                    raise ValueError("Native hit lookup keys cannot be missing")
                keys[name][offset : offset + len(batch)] = column.to_numpy(zero_copy_only=False)
            patterns = keys["pattern_id"][offset : offset + len(batch)]
            masses = keys["mass"][offset : offset + len(batch)]
            if len(batch):
                first = int(patterns[0]), int(masses[0])
                if (previous is not None and first < previous) or np.any(
                    (patterns[1:] < patterns[:-1]) | ((patterns[1:] == patterns[:-1]) & (masses[1:] < masses[:-1]))
                ):
                    raise ValueError("Native hit lookup relation is not globally sorted by pattern_id,mass")
                previous = int(patterns[-1]), int(masses[-1])
            offset += len(batch)
        if offset != relation.rows:
            raise ValueError("Native hit lookup lost rows during key construction")
        keys.flush()
        return keys

    def _group(self, group: int) -> pa.Table:
        if group in self.cache:
            table = self.cache.pop(group)
            self.cache[group] = table
            return table
        table = self.reader.read_row_group(group, columns=self.columns, use_threads=False)
        while self.cache and self.cache_bytes + table.nbytes > self.budget:
            _, previous = self.cache.popitem(last=False)
            self.cache_bytes -= previous.nbytes
        if table.nbytes > self.budget:
            raise MemoryError("A native hit row group exceeds the configured lookup cache budget")
        self.cache[group] = table
        self.cache_bytes += table.nbytes
        return table

    def batches(self, pattern_id: int, low: int, high: int) -> Iterator[pa.RecordBatch]:
        """Yield every witness within the closed integer interval for one pattern.

        Parameters
        ----------
        pattern_id, low, high : int
            Native pattern identity and inclusive neutral-mass bounds.

        Yields
        ------
        pyarrow.RecordBatch
            Bounded projected witnesses preserving the sorted native relation.
        """
        if low > high:
            raise ValueError("Native mass-window lower bound exceeds its upper bound")
        bounds = np.array([(pattern_id, low), (pattern_id, high)], dtype=self.keys.dtype)
        start = int(np.searchsorted(self.keys, bounds[0], side="left"))
        stop = int(np.searchsorted(self.keys, bounds[1], side="right"))
        if start == stop:
            return
        first = int(np.searchsorted(self.offsets, start, side="right") - 1)
        last = int(np.searchsorted(self.offsets, stop - 1, side="right") - 1)
        for group in range(first, last + 1):
            local_start = max(start, int(self.offsets[group])) - int(self.offsets[group])
            local_stop = min(stop, int(self.offsets[group + 1])) - int(self.offsets[group])
            yield from self._group(group).slice(local_start, local_stop - local_start).to_batches(max_chunksize=4096)

    def close(self) -> None:
        """Release the bounded payload cache, reader and private mmap storage."""
        self.reader.close()
        self.cache.clear()
        del self.keys
        self.scratch.cleanup()
