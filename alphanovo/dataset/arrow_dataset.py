"""HF-native streaming dataset backed by path-specific Arrow shards."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import IterableDataset as HFIterableDataset
from datasets import load_dataset
from datasets.distributed import split_dataset_by_node
from loguru import logger
from torch.utils.data import IterableDataset

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.context_lookup import ContextLookup
from alphanovo.dataset.dataset import BaseSpectraDataset, decoder_position_count
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.dataset.transforms import SpectrumTransform
from alphanovo.errors import IsolationWindowMetadataError
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.isolation_windows import ISOLATION_WINDOW_COLUMNS, validate_isolation_window_completeness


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


def read_hf_split_num_examples(root_dir: str | Path) -> int:
    """Read HF split cardinality from ``dataset_info.json`` metadata.

    Parameters
    ----------
    root_dir : str | Path
        Directory containing Arrow shards for one split.

    Returns
    -------
    int
        Number of examples for the split.
    """
    split_dir = Path(root_dir)
    dataset_info = json.loads((split_dir.parent / "dataset_info.json").read_text())
    return int(dataset_info["splits"][split_dir.name]["num_examples"])


class StreamingDataset(BaseSpectraDataset, IterableDataset):
    """HF-native iterable dataset over path-specific Arrow shards.

    Parameters
    ----------
    root_dir : str | Path
        Directory containing one dataset split as Arrow shards named
        ``data-*-of-*.arrow``.
    columns : list[str] | None
        Precursor columns to include. Uses ``ColumnConfig`` defaults when None.
    preprocessing : PreprocessingConfig
        Shared preprocessing parameters used before collation.
    context_path : str | None
        Optional path to JSON context vectors.
    context_dim : int
        Context vector dimensionality.
    is_preprocessed : bool
        If True, skip spectrum preprocessing.
    min_sequence_coverage : float
        Optional sequence coverage filter threshold.
    shuffle : bool
        Whether to apply HF-native iterable shuffle.
    shuffle_buffer_size : int
        Buffer size passed to HF ``IterableDataset.shuffle``.
    seed : int
        Base shuffle seed.

    Notes
    -----
    Isolation window columns are inference-only, so loading is opt-in
    (``load_isolation_windows``, default off) and the datamodule enables it for the
    validation/test splits only in window mode. When loading is requested the schema
    must contain all of ``ISOLATION_WINDOW_COLUMNS`` or construction fails loudly; no
    window is ever fabricated.
    """

    def __init__(  # noqa: PLR0913
        self,
        root_dir: str | Path,
        *,
        columns: list[str] | None = None,
        preprocessing: PreprocessingConfig = PreprocessingConfig(),
        context_path: str | None = None,
        context_dim: int = 16,
        is_preprocessed: bool = False,
        min_sequence_coverage: float = 0.0,
        shuffle_buffer_size: int,
        seed: int,
        shuffle: bool = False,
        augmentation: SpectrumTransform | None = None,
        precursor_mz_noise_ppm: float = 0.0,
        peak_field_columns: tuple[str, ...] = (),
        enable_peak_features: bool = False,
        load_isolation_windows: bool = False,
        alphabet: Alphabet | None = None,
        max_length: int | None = None,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self._augmentation = augmentation
        self._precursor_mz_noise_ppm = precursor_mz_noise_ppm
        self._enable_peak_features = enable_peak_features
        self._load_isolation_windows = load_isolation_windows
        self._alphabet = alphabet
        self._max_length = max_length
        self._context_lookup = ContextLookup(context_path, context_dim=context_dim) if context_path else None
        self._peak_field_columns = peak_field_columns
        self._preprocessing = preprocessing
        self._is_preprocessed = is_preprocessed
        self._min_sequence_coverage = min_sequence_coverage
        self._shuffle = shuffle
        self._shuffle_buffer_size = int(shuffle_buffer_size)
        self._seed = int(seed)
        self._epoch = 0

        shard_paths = _discover_shards(self.root_dir)
        self._num_examples = read_hf_split_num_examples(self.root_dir)
        self._base_iterable = load_dataset(
            "arrow",
            data_files={"train": shard_paths},
            split="train",
            streaming=True,
        )

        self._precursor_mz_column = ColumnConfig.resolve_precursor_mz_column(self._base_iterable.column_names)
        self._columns = ColumnConfig.build_precursor_columns(
            columns,
            precursor_mz_column=self._precursor_mz_column,
            include_sequence_coverage=min_sequence_coverage > 0,
            include_context_metadata=context_path is not None,
            include_fragment_indices=False,
        )

        self._validate_schema()

    def _validate_schema(self) -> None:
        available = set(self._base_iterable.column_names)
        if self._load_isolation_windows:
            if not validate_isolation_window_completeness(available, where="materialized HF dataset"):
                raise IsolationWindowMetadataError(
                    "Isolation-window loading was requested but the materialized HF dataset has none of "
                    f"{list(ISOLATION_WINDOW_COLUMNS)}. Provide isolation windows or use precursor_match_mode='ppm'."
                )
            self._columns = list(dict.fromkeys([*self._columns, *ISOLATION_WINDOW_COLUMNS]))

        required = set(self._columns) | {"mzs", "intensities"} | set(self._peak_field_columns)
        missing = sorted(required - available)
        if missing:
            raise ValueError(f"Columns {missing} not found in materialized HF dataset.")

    def set_epoch(self, epoch: int) -> None:
        """Set epoch to drive deterministic HF-native reshuffling."""
        self._epoch = int(epoch)

    @property
    def global_num_examples(self) -> int:
        """Return global split size from ``dataset_info.json`` metadata."""
        return self._num_examples

    def _build_epoch_iterable(self) -> HFIterableDataset:
        iterable: HFIterableDataset = self._base_iterable

        if self._shuffle:
            iterable = iterable.shuffle(
                seed=self._seed,
                buffer_size=self._shuffle_buffer_size,
            )

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            iterable = split_dataset_by_node(
                iterable,
                rank=torch.distributed.get_rank(),
                world_size=torch.distributed.get_world_size(),
            )

        if self._shuffle:
            iterable.set_epoch(self._epoch)

        return iterable

    def __iter__(self) -> Iterator[dict[str, Any]]:
        iterable = self._build_epoch_iterable()
        seen = 0
        skipped_max_length = 0
        budget = self._max_length + 2 if self._max_length is not None else None
        try:
            for row in iterable:
                if (
                    self._min_sequence_coverage > 0
                    and row[ColumnConfig.sequence_coverage_col] < self._min_sequence_coverage
                ):
                    continue

                seen += 1

                if self._alphabet is not None and budget is not None:
                    positions = decoder_position_count(
                        self._alphabet,
                        self._normalize_value(row["sequence"]),
                        self._normalize_value(row["mods"]),
                        self._normalize_value(row["mod_sites"]),
                    )
                    if positions > budget:
                        skipped_max_length += 1
                        continue

                mzs = np.asarray(row["mzs"], dtype=np.float32)
                intensities = np.asarray(row["intensities"], dtype=np.float32)
                peak_fields = {col: np.asarray(row[col], dtype=np.int64) for col in self._peak_field_columns}
                mzs, intensities, peak_fields = self._preprocess_if_needed(
                    mzs,
                    intensities,
                    float(row[self._precursor_mz_column]),
                    int(row["charge"]),
                    peak_fields,
                )
                row = dict(row)  # noqa: PLW2901
                # Match the in-memory HDF path by quantizing raw precursor m/z fields
                # to float32 before building the per-item model precursor value.
                for precursor_col in ("precursor_mz", "precursor_mz_observed"):
                    if precursor_col in row:
                        row[precursor_col] = float(np.float32(row[precursor_col]))
                yield self._build_item(row, mzs, intensities, peak_fields)
        finally:
            if skipped_max_length:
                logger.info(
                    f"Filtered {skipped_max_length}/{seen} streamed peptides exceeding "
                    f"max_length={self._max_length} (more than {budget} decoder positions)."
                )
