"""HF-native streaming dataset backed by path-specific Arrow shards."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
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
from alphanovo.dataset.transforms import SpectrumTransform, get_worker_rng
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.converters.labels import LABEL_COLUMNS

PRECURSOR_INPUT_COLUMNS = {
    "observed": frozenset(),
    "ms1_peak": frozenset({"precursor_ms1_peak_mz"}),
    "instrument": frozenset({"precursor_ms1_peak_mz", "precursor_instrument_mono_mz", "precursor_selected"}),
}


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


def _require_precursor_mz_observed(path: str) -> None:
    """Check each shard's own schema, because the stream reports only the columns of its first shard."""
    with pa.memory_map(path) as handle:
        try:
            names = pa.ipc.open_stream(handle).schema.names
        except (OSError, pa.ArrowInvalid):
            handle.seek(0)
            names = pa.ipc.open_file(handle).schema.names
    ColumnConfig.require_precursor_mz_observed(names, source=path)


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
    skip_unavailable_charge : bool
        Skip spectra with missing or zero charge before preprocessing, preserving
        stored spectrum identities. Skip counts describe each worker's iteration.
    include_labels : bool
        Load peptide annotations and apply label-based filters. Disable for
        prediction so supplied labels cannot restrict the input spectra.
    precursor_input : {"observed", "ms1_peak", "instrument"}
        Which stored value becomes the observed precursor m/z. ``"observed"`` keeps
        ``precursor_mz_observed``. ``"ms1_peak"`` takes ``precursor_ms1_peak_mz``, the measured m/z of
        the lowest isotope peak of the label seen in MS1, and keeps ``precursor_mz_observed`` where it
        is NaN. ``"instrument"`` gives a row of the peptide the instrument selected
        (``precursor_selected``) what inference reads for its spectrum: the stored monoisotopic m/z
        (``precursor_instrument_mono_mz``), or ``precursor_mz_observed``, the isolation centre, where
        none is stored. A row of another peptide takes ``precursor_ms1_peak_mz`` as under
        ``"ms1_peak"``.
    isolation_centre_swap_prob : float
        Under ``"instrument"``, probability that a row with a stored monoisotopic m/z reads the
        isolation centre of its spectrum instead, the value an acquisition reports where it stores no
        monoisotopic m/z.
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
        load_isolation_windows: bool = False,  # only needed at inference
        alphabet: Alphabet | None = None,
        max_length: int | None = None,
        skip_unavailable_charge: bool = False,
        include_labels: bool = True,
        precursor_input: str = "observed",
        isolation_centre_swap_prob: float = 0.0,
    ) -> None:
        super().__init__()
        if precursor_input not in PRECURSOR_INPUT_COLUMNS:
            raise ValueError(
                f"precursor_input must be one of {sorted(PRECURSOR_INPUT_COLUMNS)}, got {precursor_input!r}"
            )
        if not 0.0 <= isolation_centre_swap_prob <= 1.0:
            raise ValueError(f"isolation_centre_swap_prob must be in [0, 1], got {isolation_centre_swap_prob}")
        if isolation_centre_swap_prob > 0.0 and precursor_input != "instrument":
            raise ValueError("isolation_centre_swap_prob needs precursor_input='instrument'")
        if not include_labels:
            min_sequence_coverage = 0.0
            max_length = None
        self.root_dir = Path(root_dir)
        self._augmentation = augmentation
        self._precursor_mz_noise_ppm = precursor_mz_noise_ppm
        self._enable_peak_features = enable_peak_features
        self._load_isolation_windows = load_isolation_windows
        self._alphabet = alphabet
        self._max_length = max_length
        self._skip_unavailable_charge = skip_unavailable_charge
        self._precursor_input = precursor_input
        self._isolation_centre_swap_prob = isolation_centre_swap_prob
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
        for shard_path in shard_paths:
            _require_precursor_mz_observed(shard_path)
        self._base_iterable = load_dataset(
            "arrow",
            data_files={"train": shard_paths},
            split="train",
            streaming=True,
        )
        self._columns = ColumnConfig.build_precursor_columns(
            columns,
            include_sequence_coverage=min_sequence_coverage > 0,
            include_context_metadata=context_path is not None,
            include_fragment_indices=False,
        )
        if ColumnConfig.precursor_mz_observed_col not in self._columns:
            self._columns.append(ColumnConfig.precursor_mz_observed_col)
        if not include_labels:
            self._columns = [column for column in self._columns if column not in LABEL_COLUMNS]

        self._validate_schema()
        self._base_iterable = self._base_iterable.select_columns(
            list(
                dict.fromkeys(
                    [
                        *self._columns,
                        *sorted(PRECURSOR_INPUT_COLUMNS[precursor_input]),
                        "mzs",
                        "intensities",
                        *self._peak_field_columns,
                    ]
                )
            )
        )

    def _validate_schema(self) -> None:
        available = set(self._base_iterable.column_names)
        if "source_file" in available and "source_file" not in self._columns:
            self._columns.append("source_file")
        self._append_isolation_window_columns(available, where="materialized HF dataset")

        required = set(self._columns) | {"mzs", "intensities"} | set(self._peak_field_columns)
        if self._precursor_input != "observed":
            required |= PRECURSOR_INPUT_COLUMNS[self._precursor_input] | {"precursor_mz_observed"}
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
        spectrum_count_skipped_charge = 0
        try:
            for row in iterable:
                if (
                    self._min_sequence_coverage > 0
                    and row[ColumnConfig.sequence_coverage_col] < self._min_sequence_coverage
                ):
                    continue
                seen += 1
                charge = row["charge"]
                if self._skip_unavailable_charge and (charge is None or np.isnan(charge) or charge == 0):
                    spectrum_count_skipped_charge += 1
                    continue
                if self._exceeds_length_budget(row):
                    skipped_max_length += 1
                    continue
                yield self._build_streamed_item(row)
        finally:
            if spectrum_count_skipped_charge:
                logger.warning(
                    "Skipped {}/{} spectra with missing or zero precursor charge from {} in this stream iteration.",
                    spectrum_count_skipped_charge,
                    seen,
                    self.root_dir,
                )
            if skipped_max_length:
                budget = self._max_length + 2 if self._max_length is not None else None
                logger.info(
                    f"Filtered {skipped_max_length}/{seen} streamed peptides exceeding "
                    f"max_length={self._max_length} (more than {budget} decoder positions)."
                )

    def _exceeds_length_budget(self, row: dict[str, Any]) -> bool:
        """Return ``True`` when a peptide needs more decoder positions than ``max_length`` allows."""
        if self._alphabet is None or self._max_length is None:
            return False
        positions = decoder_position_count(
            self._alphabet,
            self._normalize_value(row["sequence"]),
            self._normalize_value(row["mods"]),
            self._normalize_value(row["mod_sites"]),
        )
        return positions > self._max_length + 2

    def _precursor_input_mz(self, row: dict[str, Any]) -> float:
        """Return the observed precursor m/z of one row under ``precursor_input``."""
        observed = row["precursor_mz_observed"]
        if self._precursor_input == "instrument" and row["precursor_selected"]:
            stored = row["precursor_instrument_mono_mz"]
            if np.isnan(stored):
                return observed
            swap = (
                self._isolation_centre_swap_prob > 0.0 and get_worker_rng().random() < self._isolation_centre_swap_prob
            )
            return observed if swap else stored
        peak = row["precursor_ms1_peak_mz"]
        return observed if np.isnan(peak) else peak

    def _build_streamed_item(self, row: dict[str, Any]) -> dict[str, Any]:
        """Select peaks and quantize precursor m/z, returning a collatable item.

        Raw precursor m/z fields are rounded to float32 to match the in-memory HDF
        path before the per-item model precursor value is built.
        """
        if self._precursor_input != "observed":
            row = {**row, "precursor_mz_observed": self._precursor_input_mz(row)}
        mzs = np.asarray(row["mzs"], dtype=np.float32)
        intensities = np.asarray(row["intensities"], dtype=np.float32)
        peak_fields = {col: np.asarray(row[col], dtype=np.int64) for col in self._peak_field_columns}
        mzs, intensities, peak_fields = self._preprocess_if_needed(
            mzs,
            intensities,
            self._reported_precursor_mz(row),
            row["charge"],
            peak_fields,
        )
        row = dict(row)
        for precursor_col in ("precursor_mz", "precursor_mz_observed"):
            if precursor_col in row:
                row[precursor_col] = float(np.float32(row[precursor_col]))
        return self._build_item(row, mzs, intensities, peak_fields)
