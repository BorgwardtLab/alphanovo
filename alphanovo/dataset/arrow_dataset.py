"""Streaming HuggingFace Arrow dataset support for spectra data."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from loguru import logger
from pyarrow import ipc
from torch.distributed import (
    get_rank,  # type: ignore[attr-defined]
    get_world_size,  # type: ignore[attr-defined]
    is_initialized,  # type: ignore[attr-defined]
)
from torch.utils.data import IterableDataset, get_worker_info

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.context_lookup import ContextLookup
from alphanovo.dataset.dataset import BaseSpectraDataset
from alphanovo.dataset.spectra_utils import preprocess_spectrum


def _list_arrow_shards(root: Path, split: str) -> list[Path]:
    split_dir = root / split
    if not split_dir.exists():
        raise FileNotFoundError(f"HF split directory not found: {split_dir}")
    shards = sorted(split_dir.glob("*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No Arrow shards found in {split_dir}")
    return shards


def _read_arrow_schema(path: Path) -> list[str]:
    with path.open("rb") as handle:
        reader = ipc.open_stream(handle)
        return list(reader.schema.names)


def _maybe_decode(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return value.decode()
    return value


def _load_split_size(root: Path, split: str) -> int | None:
    for fname in ("dataset_dict.json", "dataset_info.json"):
        path = root / fname
        if not path.exists():
            continue
        with path.open() as handle:
            payload = json.load(handle)
        size = _extract_split_size(payload, split)
        if size is not None:
            return size
    return None


def _extract_entry_size(entry: dict[str, Any]) -> int | None:
    for key in ("num_examples", "num_rows", "num_examples_exact"):
        if key in entry:
            return int(entry[key])
    return None


def _extract_split_size(payload: dict[str, Any], split: str) -> int | None:
    splits = payload.get("splits")
    entries: list[dict[str, Any]] = []
    if isinstance(splits, dict):
        entry = splits.get(split)
        if isinstance(entry, dict):
            entries.append(entry)
    elif isinstance(splits, list):
        entries.extend(entry for entry in splits if isinstance(entry, dict) and entry.get("name") == split)
    for entry in entries:
        size = _extract_entry_size(entry)
        if size is not None:
            return size
    return None


def _count_rows_in_stream(paths: Sequence[Path]) -> int:
    total = 0
    for path in paths:
        with path.open("rb") as handle:
            reader = ipc.open_stream(handle)
            for batch in reader:
                total += batch.num_rows
    return total


class _ArrowStreamCursor:
    """Sequential cursor over Arrow IPC stream shards."""

    def __init__(self, paths: Sequence[Path], columns: Sequence[str]) -> None:
        self._paths = list(paths)
        self._columns = list(columns)
        self._batch_iter = self._iter_batches()
        self._batch: dict[str, np.ndarray] | None = None
        self._batch_len = 0
        self._batch_pos = 0
        self.position = 0

    def _iter_batches(self) -> Iterator[pa.RecordBatch]:
        for path in self._paths:
            with path.open("rb") as handle:
                reader = ipc.open_stream(handle)
                for batch in reader:
                    if batch.num_rows:
                        yield batch

    def _load_next_batch(self) -> None:
        while True:
            batch = next(self._batch_iter, None)
            if batch is None:
                self._batch = None
                self._batch_len = 0
                self._batch_pos = 0
                return
            arrays = {
                col: batch.column(batch.schema.get_field_index(col)).to_numpy(zero_copy_only=False)
                for col in self._columns
            }
            self._batch = arrays
            self._batch_len = batch.num_rows
            self._batch_pos = 0
            return

    def _ensure_batch(self) -> None:
        if self._batch is None or self._batch_pos >= self._batch_len:
            self._load_next_batch()
        if self._batch is None:
            raise RuntimeError("Arrow stream exhausted before requested range was read.")

    def advance_to(self, position: int) -> None:
        if position < self.position:
            raise ValueError(f"Cannot seek backwards in Arrow stream (current={self.position}, target={position}).")
        while self.position < position:
            self._ensure_batch()
            remaining = self._batch_len - self._batch_pos
            step = min(remaining, position - self.position)
            self._batch_pos += step
            self.position += step

    def read_range(self, start: int, stop: int) -> dict[str, np.ndarray]:
        if start > stop:
            raise ValueError(f"Invalid fragment range: start={start}, stop={stop}")
        if start == stop:
            return {col: np.array([], dtype=np.float32) for col in self._columns}
        self.advance_to(start)
        chunks: dict[str, list[np.ndarray]] = {col: [] for col in self._columns}
        while self.position < stop:
            self._ensure_batch()
            remaining = self._batch_len - self._batch_pos
            take = min(remaining, stop - self.position)
            for col in self._columns:
                chunks[col].append(self._batch[col][self._batch_pos : self._batch_pos + take])
            self._batch_pos += take
            self.position += take
        return {
            col: np.concatenate(col_chunks) if len(col_chunks) > 1 else col_chunks[0]
            for col, col_chunks in chunks.items()
        }


class HFSpectraStreamingDataset(BaseSpectraDataset, IterableDataset):
    """Stream spectra from a HF Arrow dataset with the SpectraDataset API.

    Parameters
    ----------
    root_dir : str | Path
        Dataset root containing split subfolders (precursor, fragment).
    columns : list[str] | None
        Precursor columns to include. Uses ColumnConfig defaults when None.
    n_peaks : int
        Number of peaks to retain after preprocessing.
    min_mz : float
        Minimum m/z to keep.
    max_mz : float
        Maximum m/z to keep.
    min_intensity : float
        Minimum relative intensity threshold.
    remove_precursor_tol : float
        Precursor peak removal tolerance in Da.
    random_state : int | None
        Optional RNG seed (currently unused; kept for API parity).
    context_path : str | None
        Optional path to JSON context vectors.
    context_dim : int
        Context vector dimensionality.
    is_preprocessed : bool
        If True, skip spectrum preprocessing.
    min_sequence_coverage : float
        Minimum sequence coverage threshold for filtering.
    """

    def __init__(  # noqa: PLR0913
        self,
        root_dir: str | Path,
        *,
        columns: list[str] | None = None,
        n_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        random_state: int | None = None,
        context_path: str | None = None,
        context_dim: int = 16,
        is_preprocessed: bool = False,
        min_sequence_coverage: float = 0.0,
        limit_loaded_files: int | None = None,
        transform: Any | None = None,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self._random_state = random_state
        self._transform = transform
        self._min_sequence_coverage = min_sequence_coverage
        self._context_lookup = ContextLookup(context_path, context_dim=context_dim) if context_path else None
        self._columns = ColumnConfig.build_precursor_columns(
            columns,
            include_sequence_coverage=min_sequence_coverage > 0,
            include_context_metadata=context_path is not None,
        )
        self._fragment_columns = ColumnConfig.build_fragment_columns()
        self._n_peaks = n_peaks
        self._min_mz = min_mz
        self._max_mz = max_mz
        self._min_intensity = min_intensity
        self._remove_precursor_tol = remove_precursor_tol
        self._is_preprocessed = is_preprocessed

        self._epoch = 0

        self._precursor_paths = _list_arrow_shards(self.root_dir, "precursor")
        self._fragment_paths = _list_arrow_shards(self.root_dir, "fragment")
        if limit_loaded_files is not None:
            logger.warning("limit_loaded_files is not supported for HF streaming datasets and is ignored.")

        precursor_schema = _read_arrow_schema(self._precursor_paths[0])
        fragment_schema = _read_arrow_schema(self._fragment_paths[0])
        self._validate_columns(precursor_schema)
        missing_frag = set(self._fragment_columns) - set(fragment_schema)
        if missing_frag:
            raise ValueError(f"Fragment columns {missing_frag} not found in HF fragment split.")

        self._num_rows = _load_split_size(self.root_dir, "precursor")
        if self._num_rows is None:
            logger.warning(
                "Could not determine precursor split size from dataset metadata. "
                "Scanning Arrow shards to determine length."
            )
            self._num_rows = _count_rows_in_stream(self._precursor_paths)

    def set_epoch(self, epoch: int) -> None:
        """Called by the training loop at the start of every epoch."""
        self._epoch = epoch

    @staticmethod
    def get_worker_info_and_rank() -> tuple[int, int]:
        """Get the overall worker count and worker ID for distributed training."""
        worker_info = get_worker_info()
        if worker_info is not None:
            num_workers, worker_id = worker_info.num_workers, worker_info.id
        else:
            num_workers, worker_id = 1, 0

        if is_initialized():
            world_size, rank_id = get_world_size(), get_rank()
        else:
            world_size, rank_id = 1, 0

        overall_workers = num_workers * world_size
        overall_worker_id = rank_id * num_workers + worker_id
        return overall_workers, overall_worker_id

    def __len__(self) -> int:
        if self._num_rows is None:
            raise TypeError(
                "Length unavailable for HF streaming dataset without dataset_dict.json or dataset_info.json."
            )
        return self._num_rows

    def _iter_precursor_rows(self, precursor_paths: list[Path]) -> Iterator[tuple[int, dict[str, Any]]]:
        global_idx = 0
        for path in precursor_paths:
            with path.open("rb") as handle:
                reader = ipc.open_stream(handle)
                for batch in reader:
                    if not batch.num_rows:
                        continue
                    arrays = {
                        col: batch.column(batch.schema.get_field_index(col)).to_numpy(zero_copy_only=False)
                        for col in self._columns
                    }
                    for idx in range(batch.num_rows):
                        row = {col: _maybe_decode(arrays[col][idx]) for col in self._columns}
                        yield global_idx, row
                        global_idx += 1

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        overall_workers, overall_worker_id = self.get_worker_info_and_rank()

        # Shuffle shard order per epoch for randomization
        precursor_paths = list(self._precursor_paths)
        fragment_paths = list(self._fragment_paths)
        if len(precursor_paths) > 1:
            rng = np.random.default_rng(self._epoch)
            perm = rng.permutation(len(precursor_paths))
            precursor_paths = [precursor_paths[i] for i in perm]
            fragment_paths = [fragment_paths[i] for i in perm]

        fragment_cursor = _ArrowStreamCursor(fragment_paths, self._fragment_columns)

        for global_idx, precursor in self._iter_precursor_rows(precursor_paths):
            start = int(precursor["flat_frag_start_idx"])
            stop = int(precursor["flat_frag_stop_idx"])
            if start < fragment_cursor.position:
                raise ValueError(
                    "HF dataset precursors are not ordered by fragment indices. "
                    f"Encountered start={start} after position={fragment_cursor.position}."
                )

            if (
                self._min_sequence_coverage > 0
                and "sequence_coverage" in precursor
                and float(precursor["sequence_coverage"]) < self._min_sequence_coverage
            ):
                fragment_cursor.advance_to(stop)
                continue

            if overall_workers > 1 and (global_idx % overall_workers) != overall_worker_id:
                fragment_cursor.advance_to(stop)
                continue

            fragments = fragment_cursor.read_range(start, stop)
            mzs = fragments["mz"]
            intensities = fragments["intensity"]

            if not self._is_preprocessed:
                mzs, intensities = preprocess_spectrum(
                    mzs,
                    intensities,
                    float(precursor["precursor_mz"]),
                    int(precursor["charge"]),
                    min_mz=self._min_mz,
                    max_mz=self._max_mz,
                    min_intensity=self._min_intensity,
                    remove_precursor_tol=self._remove_precursor_tol,
                    n_peaks=self._n_peaks,
                )

            item = {col: precursor[col] for col in self._columns}
            item["mzs"] = mzs
            item["intensities"] = intensities
            item["context"] = self._lookup_context(item)

            yield item
