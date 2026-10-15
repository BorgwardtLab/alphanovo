"""Exact bounded Arrow shuffling with compact, restartable row references."""

import copy
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa


class CheckpointableArrowShuffle(Iterator[dict[str, Any]]):
    """Shuffle materialized Arrow rows without losing buffered samples on restart.

    The buffer stores original ``(shard, row)`` references packed as two unsigned
    32-bit indices in each uint64. Arrow tables are reopened through read-only
    memory maps, so restoring the source cursor does not replay earlier examples
    or augmentation. Shard ordering, epoch and worker RNG shifts, replacement
    draws, and the final buffer permutation match Hugging Face streaming shuffle.

    Parameters
    ----------
    shard_paths : tuple of Path
        Original, sorted, immutable materialized Arrow shard paths.
    buffer_size : int
        Maximum number of buffered rows.
    seed : int
        Shuffle seed.
    epoch : int
        Shuffle epoch.
    rank : int
        Distributed rank.
    world_size : int
        Number of distributed ranks.
    worker_id : int or None
        DataLoader worker ID, or None when loading in the main process.
    num_workers : int
        Number of DataLoader workers, using zero when loading inline.

    Notes
    -----
    Exact continuation requires unchanged data, seed, epoch, rank/world-size,
    and worker topology. State includes source cursor, ordered row references,
    RNG, unused random-index queue, and drain position. Divisible shard counts
    split whole shards between ranks before worker assignment. Other shard
    counts select each rank's positions after shuffling its worker's rows.
    """

    def __init__(  # noqa: PLR0913
        self,
        shard_paths: tuple[Path, ...],
        *,
        buffer_size: int,
        seed: int,
        epoch: int,
        rank: int,
        world_size: int,
        worker_id: int | None,
        num_workers: int,
    ) -> None:
        if buffer_size < 1:
            raise ValueError("Shuffle buffer size must be positive.")
        if len(shard_paths) >= 1 << 32:
            raise ValueError("Packed Arrow references require fewer than 2**32 shards.")
        self._paths = shard_paths
        self._buffer_size = buffer_size
        self._identity = {
            "version": 1,
            "paths": tuple(str(path.resolve()) for path in shard_paths),
            "files": tuple((path.stat().st_size, path.stat().st_mtime_ns) for path in shard_paths),
            "buffer_size": buffer_size,
            "seed": seed,
            "epoch": epoch,
            "rank": rank,
            "world_size": world_size,
            "worker_id": worker_id,
            "num_workers": num_workers,
        }
        order = list(range(len(shard_paths)))
        generator = np.random.default_rng(seed)
        # Shard permutation must leave the row-buffer generator unchanged.
        copy.deepcopy(generator).shuffle(order)
        if epoch:
            np.random.default_rng(epoch).shuffle(order)
            generator = np.random.default_rng(generator.integers(0, 1 << 63) - epoch)
        self._step = 1
        self._offset = 0
        if len(order) % world_size == 0:
            order = order[rank::world_size]
        else:
            self._step = world_size
            self._offset = rank
        if worker_id is not None:
            order = order[worker_id::num_workers]
            generator = np.random.default_rng(generator.integers(0, 1 << 63) - worker_id)
        self._order = order
        self._rng = generator
        self._source_shard = 0
        self._source_row = 0
        self._buffer = np.empty(buffer_size, dtype=np.uint64)
        self._buffer_count = 0
        self._indices = np.empty(0, dtype=np.int64)
        self._index_position = 0
        self._phase = "filling"
        self._drain_position = 0
        self._yield_position = 0
        self._tables: dict[int, pa.Table] = {}
        self._maps: dict[int, pa.MemoryMappedFile] = {}

    def __iter__(self) -> "CheckpointableArrowShuffle":
        return self

    def _table(self, shard: int) -> pa.Table:
        if shard not in self._tables:
            source = pa.memory_map(str(self._paths[shard]), "r")
            try:
                reader = pa.ipc.open_stream(source)
            except pa.ArrowInvalid:
                source.seek(0)
                reader = pa.ipc.open_file(source)
            self._maps[shard] = source
            self._tables[shard] = reader.read_all()
            if len(self._tables[shard]) >= 1 << 32:
                raise ValueError("Packed Arrow references require fewer than 2**32 rows per shard.")
        return self._tables[shard]

    def _source_reference(self) -> int:
        """Advance through assigned shards without decoding source rows."""
        while self._source_shard < len(self._order):
            shard = self._order[self._source_shard]
            if self._source_row < len(self._table(shard)):
                reference = (shard << 32) | self._source_row
                self._source_row += 1
                return reference
            self._source_shard += 1
            self._source_row = 0
        raise StopIteration

    def _fill(self) -> None:
        """Fill the buffer with packed references, including shard boundaries."""
        while self._buffer_count < self._buffer_size and self._source_shard < len(self._order):
            shard = self._order[self._source_shard]
            count = min(len(self._table(shard)) - self._source_row, self._buffer_size - self._buffer_count)
            end = self._buffer_count + count
            self._buffer[self._buffer_count : end] = (np.uint64(shard) << np.uint64(32)) | np.arange(
                self._source_row, self._source_row + count, dtype=np.uint64
            )
            self._buffer_count = end
            self._source_row += count
            if self._source_row == len(self._table(shard)):
                self._source_shard += 1
                self._source_row = 0
        self._phase = "replacing"

    def _next_reference(self) -> np.uint64:
        """Replace a random buffer slot until the source ends, then drain it."""
        if self._phase == "filling":
            self._fill()
        if self._phase == "replacing":
            try:
                incoming = self._source_reference()
            except StopIteration:
                self._rng.shuffle(self._buffer[: self._buffer_count])
                self._phase = "draining"
            else:
                if self._index_position == len(self._indices):
                    self._indices = self._rng.integers(0, self._buffer_size, size=1000)
                    self._index_position = 0
                index = int(self._indices[self._index_position])
                self._index_position += 1
                outgoing = self._buffer[index]
                self._buffer[index] = incoming
                return outgoing
        if self._phase == "draining" and self._drain_position < self._buffer_count:
            reference = self._buffer[self._drain_position]
            self._drain_position += 1
            return reference
        self._phase = "done"
        raise StopIteration

    def __next__(self) -> dict[str, Any]:
        while True:
            try:
                reference = self._next_reference()
            except StopIteration:
                self.close()
                raise
            position = self._yield_position
            self._yield_position += 1
            if position % self._step == self._offset:
                shard = int(reference) >> 32
                row = int(reference) & 0xFFFFFFFF
                return self._table(shard).slice(row, 1).to_pylist()[0]

    def state_dict(self) -> dict[str, Any]:
        """Return a detached exact cursor with compact references, not spectra.

        Returns
        -------
        dict[str, Any]
            Serializable worker-local state.
        """
        return {
            "identity": copy.deepcopy(self._identity),
            "source_shard": self._source_shard,
            "source_row": self._source_row,
            "buffer": self._buffer[: self._buffer_count].copy(),
            "rng": copy.deepcopy(self._rng.bit_generator.state),
            "indices": self._indices.copy(),
            "index_position": self._index_position,
            "phase": self._phase,
            "drain_position": self._drain_position,
            "yield_position": self._yield_position,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore an exact shuffle cursor with matching immutable input identity.

        Parameters
        ----------
        state : dict[str, Any]
            State returned by :meth:`state_dict`.
        """
        if state["identity"] != self._identity:
            raise ValueError("Arrow shuffle checkpoint identity differs from the current stream.")
        self.close()
        self._source_shard = state["source_shard"]
        self._source_row = state["source_row"]
        self._buffer_count = len(state["buffer"])
        self._buffer[: self._buffer_count] = state["buffer"]
        self._rng.bit_generator.state = copy.deepcopy(state["rng"])
        self._indices = state["indices"].copy()
        self._index_position = state["index_position"]
        self._phase = state["phase"]
        self._drain_position = state["drain_position"]
        self._yield_position = state["yield_position"]

    def close(self) -> None:
        """Release read-only mappings when a traversal ends or is abandoned."""
        self._tables.clear()
        for source in self._maps.values():
            source.close()
        self._maps.clear()
