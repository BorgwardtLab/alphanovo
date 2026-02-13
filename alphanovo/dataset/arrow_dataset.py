"""HF-native streaming dataset backed by path-specific Arrow shards."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import datasets as hf_datasets
import numpy as np
import torch
from datasets.distributed import split_dataset_by_node
from loguru import logger
from pyarrow import ipc
from torch.utils.data import IterableDataset

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.context_lookup import ContextLookup
from alphanovo.dataset.dataset import BaseSpectraDataset
from alphanovo.dataset.spectra_utils import preprocess_spectrum

DEFAULT_SHUFFLE_BUFFER_SIZE = 100_000
DEFAULT_SHUFFLE_SEED = 42


def _discover_shards(root: Path) -> list[str]:
    """Find Arrow shards directly under ``root``.

    Parameters
    ----------
    root : Path
        Directory containing ``data-*-of-*.arrow`` shards for one split.

    Returns
    -------
    list[str]
        Sorted shard paths as strings.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"Expected Arrow shard directory at {root}")

    shards = sorted(root.glob("data-*-of-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No Arrow shards found in {root}")
    return [str(path) for path in shards]


def _resolve_seed(seed: int | None, random_state: int | np.random.Generator | None) -> int:
    """Resolve deterministic shuffle seed from explicit or compatibility inputs."""
    if seed is not None:
        return int(seed)
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, np.iinfo(np.int32).max))
    if random_state is not None:
        return int(random_state)
    return DEFAULT_SHUFFLE_SEED


def _count_rows_in_shards(shard_paths: list[str]) -> int:
    """Count total rows in Arrow shards.

    Parameters
    ----------
    shard_paths : list[str]
        Arrow shard paths.

    Returns
    -------
    int
        Total number of rows across all shards.
    """
    total = 0
    for shard_path in shard_paths:
        shard = Path(shard_path)
        with shard.open("rb") as handle:
            is_file_format = handle.read(6) == b"ARROW1"
            handle.seek(0)
            if is_file_format:
                reader = ipc.open_file(handle)
                total += sum(reader.get_batch(i).num_rows for i in range(reader.num_record_batches))
            else:
                handle.seek(0)
                reader = ipc.open_stream(handle)
                total += sum(batch.num_rows for batch in reader)
    return total


def count_arrow_shard_rows(root_dir: str | Path) -> int:
    """Count rows for a path-specific HF split directory.

    Parameters
    ----------
    root_dir : str | Path
        Directory containing Arrow shards named ``data-*-of-*.arrow``.

    Returns
    -------
    int
        Total number of rows across all shards in ``root_dir``.
    """
    return _count_rows_in_shards(_discover_shards(Path(root_dir)))


class HFSpectraStreamingDataset(BaseSpectraDataset, IterableDataset):
    """HF-native iterable dataset over path-specific Arrow shards.

    Parameters
    ----------
    root_dir : str | Path
        Directory containing one dataset split as Arrow shards named
        ``data-*-of-*.arrow``.
    columns : list[str] | None
        Precursor columns to include. Uses ``ColumnConfig`` defaults when None.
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
    random_state : int | np.random.Generator | None
        Optional random state kept for constructor parity.
    context_path : str | None
        Optional path to JSON context vectors.
    context_dim : int
        Context vector dimensionality.
    is_preprocessed : bool
        If True, skip spectrum preprocessing.
    min_sequence_coverage : float
        Optional sequence coverage filter threshold.
    limit_loaded_files : int | None
        Accepted for compatibility; ignored in streaming mode.
    transform : Any | None
        Accepted for compatibility; not applied.
    shuffle : bool
        Whether to apply HF-native iterable shuffle.
    shuffle_buffer_size : int
        Buffer size passed to HF ``IterableDataset.shuffle``.
    seed : int | None
        Base shuffle seed. Falls back to ``random_state`` then default seed.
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
        random_state: int | np.random.Generator | None = None,
        context_path: str | None = None,
        context_dim: int = 16,
        is_preprocessed: bool = False,
        min_sequence_coverage: float = 0.0,
        limit_loaded_files: int | None = None,
        transform: Any | None = None,
        shuffle: bool = False,
        shuffle_buffer_size: int = DEFAULT_SHUFFLE_BUFFER_SIZE,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self._transform = transform
        self._context_lookup = ContextLookup(context_path, context_dim=context_dim) if context_path else None

        if limit_loaded_files is not None:
            logger.warning("limit_loaded_files is ignored for HFSpectraStreamingDataset.")

        self._columns = ColumnConfig.build_precursor_columns(
            columns,
            include_sequence_coverage=min_sequence_coverage > 0,
            include_context_metadata=context_path is not None,
            include_fragment_indices=False,
        )

        self._n_peaks = n_peaks
        self._min_mz = min_mz
        self._max_mz = max_mz
        self._min_intensity = min_intensity
        self._remove_precursor_tol = remove_precursor_tol
        self._is_preprocessed = is_preprocessed
        self._min_sequence_coverage = min_sequence_coverage
        self._shuffle = shuffle
        self._shuffle_buffer_size = int(shuffle_buffer_size)
        self._seed = _resolve_seed(seed, random_state)
        self._epoch = 0

        if self._shuffle_buffer_size <= 0:
            raise ValueError("shuffle_buffer_size must be a positive integer")

        shard_paths = _discover_shards(self.root_dir)
        self._num_examples = _count_rows_in_shards(shard_paths)
        self._base_iterable = hf_datasets.load_dataset(
            "arrow",
            data_files={"train": shard_paths},
            split="train",
            streaming=True,
        )
        self._validate_schema()

    def _validate_schema(self) -> None:
        required = set(self._columns) | {"mzs", "intensities"}
        available = set(self._base_iterable.column_names)
        missing = sorted(required - available)
        if missing:
            raise ValueError(f"Columns {missing} not found in materialized HF dataset.")

    def set_epoch(self, epoch: int) -> None:
        """Set epoch to drive deterministic HF-native reshuffling."""
        self._epoch = int(epoch)

    @property
    def global_num_examples(self) -> int:
        """Return global split size computed from Arrow shard row counts."""
        return self._num_examples

    def _build_epoch_iterable(self) -> hf_datasets.IterableDataset:
        iterable: hf_datasets.IterableDataset = self._base_iterable

        if self._shuffle:
            iterable = iterable.shuffle(
                seed=self._seed,
                buffer_size=self._shuffle_buffer_size,
            )
            iterable.set_epoch(self._epoch)

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            iterable = cast(
                "hf_datasets.IterableDataset",
                split_dataset_by_node(
                    iterable,
                    rank=torch.distributed.get_rank(),
                    world_size=torch.distributed.get_world_size(),
                ),
            )

        return iterable

    @staticmethod
    def _normalize_value(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, bytes):
            return value.decode()
        if isinstance(value, np.bytes_):
            return value.tobytes().decode()
        if isinstance(value, np.str_):
            return str(value)
        return value

    def _build_item(self, row: dict[str, Any]) -> dict[str, Any]:
        mzs = np.asarray(row["mzs"], dtype=np.float32)
        intensities = np.asarray(row["intensities"], dtype=np.float32)

        if not self._is_preprocessed:
            mzs, intensities = preprocess_spectrum(
                mzs,
                intensities,
                float(row["precursor_mz"]),
                int(row["charge"]),
                min_mz=self._min_mz,
                max_mz=self._max_mz,
                min_intensity=self._min_intensity,
                remove_precursor_tol=self._remove_precursor_tol,
                n_peaks=self._n_peaks,
            )

        item: dict[str, Any] = {}
        for col in self._columns:
            item[col] = self._normalize_value(row[col])

        item["mzs"] = mzs
        item["intensities"] = intensities
        item["context"] = self._lookup_context(item)
        return item

    def __iter__(self) -> Iterator[dict[str, Any]]:
        iterable = self._build_epoch_iterable()
        for row in iterable:
            if (
                self._min_sequence_coverage > 0
                and float(row[ColumnConfig.sequence_coverage_col]) < self._min_sequence_coverage
            ):
                continue
            yield self._build_item(row)
