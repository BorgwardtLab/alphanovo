"""Split materialized HF precursor Arrow data into train/validation/test.

This script consumes a materialized dataset with a single ``precursor`` split,
derives validation keys from v0.7 filtered-validation HDF files, and emits an
HF-native split layout:

- ``<output>/train``
- ``<output>/validation``
- ``<output>/test`` (explicit empty split shard)
"""

import argparse
import dataclasses
import json
import multiprocessing
import sys
from pathlib import Path
from typing import Any

import datasets as hf_datasets
import h5py
import numpy as np
import pyarrow as pa
from loguru import logger
from pyarrow import ipc
from tqdm import tqdm


def _configure_logging(log_path: Path) -> None:
    """Configure structured logging to stdout and file."""
    logger.remove()
    logger.add(
        sys.stdout,
        level="INFO",
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
        ),
    )
    logger.add(log_path, level="INFO", rotation="50 MB")


def _normalize_text(value: Any) -> str:
    """Convert HDF/Arrow string-like values to Python strings."""
    if isinstance(value, np.generic):
        return _normalize_text(value.item())
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.bytes_):
        return value.tobytes().decode()
    if isinstance(value, np.str_):
        return str(value)
    return str(value)


def _list_precursor_shards(input_dir: Path) -> list[Path]:
    """Discover input precursor shards.

    Parameters
    ----------
    input_dir : Path
        Root directory containing a ``precursor`` subdirectory.

    Returns
    -------
    list[Path]
        Sorted Arrow shard paths.
    """
    precursor_dir = input_dir / "precursor"
    if not precursor_dir.is_dir():
        raise FileNotFoundError(f"Missing precursor split directory: {precursor_dir}")
    shards = sorted(precursor_dir.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No precursor Arrow shards found in {precursor_dir}")
    return shards


def _load_validation_keys(validation_hdf_dir: Path) -> set[str]:
    """Load validation split keys from v0.7 HDF files.

    Parameters
    ----------
    validation_hdf_dir : Path
        Directory containing ``*.hdf`` files with
        ``library/precursor_df/metadata_raw_name`` (v0.7 layout).

    Returns
    -------
    set[str]
        Unique ``metadata_raw_name`` keys used for the validation split.
    """
    if not validation_hdf_dir.is_dir():
        raise FileNotFoundError(f"Validation HDF directory does not exist: {validation_hdf_dir}")

    hdf_paths = sorted(validation_hdf_dir.glob("*.hdf"))
    if not hdf_paths:
        raise FileNotFoundError(f"No .hdf files found in {validation_hdf_dir}")

    keys: set[str] = set()
    for path in hdf_paths:
        with h5py.File(path, "r") as handle:
            if "library" in handle and "precursor_df" in handle["library"]:
                precursor = handle["library"]["precursor_df"]
            elif "precursor" in handle:
                precursor = handle["precursor"]
            else:
                raise ValueError(f"File {path} is missing both 'library/precursor_df' and 'precursor'.")

            if "metadata_raw_name" not in precursor:
                raise ValueError(
                    f"File {path} is missing 'metadata_raw_name' in precursor table "
                    "(expected at 'library/precursor_df/metadata_raw_name' for v0.7 files)."
                )
            values = np.asarray(precursor["metadata_raw_name"])
            for value in values:
                keys.add(_normalize_text(value))

    if not keys:
        raise ValueError(f"No validation keys found in {validation_hdf_dir}")
    return keys


def _prepare_output_dirs(output_dir: Path, *, overwrite: bool) -> dict[str, Path]:
    """Create/clean output split directories."""
    split_dirs: dict[str, Path] = {}
    for split in ("train", "validation", "test"):
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(split_dir.glob("*.arrow"))
        if existing and not overwrite:
            raise FileExistsError(
                f"Output split directory already contains Arrow files: {split_dir}. Use --overwrite to replace them."
            )
        if existing and overwrite:
            for path in existing:
                path.unlink()
        split_dirs[split] = split_dir
    return split_dirs


def _empty_batch(schema: pa.Schema) -> pa.RecordBatch:
    """Create an empty record batch for a schema."""
    arrays = [pa.array([], type=field.type) for field in schema]
    return pa.RecordBatch.from_arrays(arrays, names=schema.names)


def _write_empty_shard(path: Path, schema: pa.Schema) -> None:
    """Write one empty Arrow shard with the provided schema."""
    with path.open("wb") as handle, ipc.new_stream(handle, schema) as writer:
        writer.write_batch(_empty_batch(schema))


def _write_split_metadata(output_dir: Path, split_num_examples: dict[str, int]) -> None:
    """Write split metadata in both legacy and HF-native formats.

    Parameters
    ----------
    output_dir : Path
        Output dataset root directory.
    split_num_examples : dict[str, int]
        Mapping from split name to row count.
    """
    dataset_dict = {
        "splits": {split: {"num_examples": int(num_examples)} for split, num_examples in split_num_examples.items()}
    }
    (output_dir / "dataset_dict.json").write_text(json.dumps(dataset_dict))
    logger.info("Wrote dataset_dict.json with train/validation/test counts")

    dataset_info = hf_datasets.DatasetInfo(
        splits={
            split: {
                "name": split,
                "num_examples": int(num_examples),
                "num_bytes": 0,
            }
            for split, num_examples in split_num_examples.items()
        }
    )
    dataset_info.write_to_directory(str(output_dir))
    logger.info("Wrote dataset_info.json with train/validation/test counts")


class SplitShardWriter:
    """Write one split into sharded Arrow streams.

    Parameters
    ----------
    split_dir : Path
        Target split directory.
    schema : pa.Schema
        Output schema for all shards.
    rows_per_shard : int
        Maximum number of rows per shard.
    """

    def __init__(self, split_dir: Path, schema: pa.Schema, rows_per_shard: int) -> None:
        if rows_per_shard <= 0:
            raise ValueError("rows_per_shard must be a positive integer.")
        self._split_dir = split_dir
        self._schema = schema
        self._rows_per_shard = rows_per_shard
        self._next_shard_idx = 0
        self._rows_in_open_shard = 0
        self._rows_total = 0
        self._temp_paths: list[Path] = []
        self._handle: Any | None = None
        self._writer: ipc.RecordBatchStreamWriter | None = None

    @property
    def total_rows(self) -> int:
        """Return rows written for this split."""
        return self._rows_total

    def _open_shard(self) -> None:
        path = self._split_dir / f"data-{self._next_shard_idx:05d}.arrow"
        self._handle = path.open("wb")
        self._writer = ipc.new_stream(self._handle, self._schema)
        self._temp_paths.append(path)
        self._next_shard_idx += 1
        self._rows_in_open_shard = 0

    def _close_shard(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        self._rows_in_open_shard = 0

    def write_batch(self, batch: pa.RecordBatch) -> None:
        """Append rows from a record batch."""
        if batch.num_rows == 0:
            return

        offset = 0
        while offset < batch.num_rows:
            if self._writer is None:
                self._open_shard()
            remaining = self._rows_per_shard - self._rows_in_open_shard
            take = min(remaining, batch.num_rows - offset)
            chunk = batch.slice(offset, take)
            self._writer.write_batch(chunk)
            self._rows_in_open_shard += take
            self._rows_total += take
            offset += take

            if self._rows_in_open_shard >= self._rows_per_shard:
                self._close_shard()

    def finalize(self) -> None:
        """Close streams and rename shards to HF convention."""
        self._close_shard()

        if self._rows_total == 0:
            _write_empty_shard(
                self._split_dir / "data-00000-of-00001.arrow",
                self._schema,
            )
            return

        total_shards = len(self._temp_paths)
        for idx, path in enumerate(self._temp_paths):
            final_name = f"data-{idx:05d}-of-{total_shards:05d}.arrow"
            path.rename(path.with_name(final_name))


def _filter_batch(
    batch: pa.RecordBatch,
    filters: list[tuple[str, int, Any]],
    drop_counts: dict[str, int],
) -> pa.RecordBatch | None:
    """Apply column filters sequentially to a record batch.

    Parameters
    ----------
    batch : pa.RecordBatch
        Input batch to filter.
    filters : list[tuple[str, int, Any]]
        Each entry is ``(name, column_index, predicate)`` where *predicate*
        maps a list of column values to a ``list[bool]`` keep mask.
    drop_counts : dict[str, int]
        Mutable mapping updated in-place with per-filter drop counts.

    Returns
    -------
    pa.RecordBatch or None
        Filtered batch, or ``None`` if all rows were dropped by any filter.
    """
    for name, col_idx, predicate in filters:
        values = batch.column(col_idx).to_pylist()
        keep = predicate(values)
        drop_counts[name] += len(keep) - sum(keep)
        if not any(keep):
            return None
        batch = batch.filter(pa.array(keep))
    return batch


_worker_validation_keys: set[str] = set()
_worker_schema: pa.Schema | None = None
_worker_filters_config: dict[str, Any] = {}


def _init_split_worker(
    validation_keys: set[str],
    schema: pa.Schema,
    filters_config: dict[str, Any],
) -> None:
    """Initializer for each pool worker — sets module globals."""
    global _worker_validation_keys, _worker_schema, _worker_filters_config  # noqa: PLW0603
    _worker_validation_keys = validation_keys
    _worker_schema = schema
    _worker_filters_config = filters_config


@dataclasses.dataclass
class ShardResult:
    """Result returned by ``_process_split_shard`` for one input shard."""

    train_batches: list[pa.RecordBatch]
    validation_batches: list[pa.RecordBatch]
    drop_counts: dict[str, int]
    matched_validation_keys: set[str]
    input_rows: int


def _build_filters_from_config(
    schema: pa.Schema,
    config: dict[str, Any],
) -> tuple[list[tuple[str, int, Any]], dict[str, int]]:
    """Rebuild filter list from a picklable config dict.

    Returns
    -------
    tuple[list[tuple[str, int, Any]], dict[str, int]]
        ``(filters, drop_counts)`` ready for ``_filter_batch``.
    """
    filters: list[tuple[str, int, Any]] = []
    if config.get("exclude_etd"):
        idx = schema.get_field_index("activation")
        filters.append(
            (
                "etd",
                idx,
                lambda vals: ["etd" not in _normalize_text(v).lower() for v in vals],
            )
        )
    if config.get("min_pif") is not None:
        idx = schema.get_field_index("pif")
        t = config["min_pif"]
        filters.append(
            (
                "pif",
                idx,
                lambda vals, t=t: [v >= t for v in vals],
            )
        )
    if config.get("min_sequence_coverage") is not None:
        idx = schema.get_field_index("sequence_coverage")
        t = config["min_sequence_coverage"]
        filters.append(
            (
                "sequence_coverage",
                idx,
                lambda vals, t=t: [v >= t for v in vals],
            )
        )
    drop_counts: dict[str, int] = {name: 0 for name, _, _ in filters}
    return filters, drop_counts


def _process_split_shard(shard_path: Path) -> ShardResult:
    """Process one shard: read, filter, split into train/validation batches.

    Uses module-level globals set by ``_init_split_worker``.
    """
    schema = _worker_schema
    validation_keys = _worker_validation_keys
    filters_config = _worker_filters_config

    metadata_idx = schema.get_field_index("metadata_raw_name")
    filters, drop_counts = _build_filters_from_config(schema, filters_config)

    train_batches: list[pa.RecordBatch] = []
    validation_batches: list[pa.RecordBatch] = []
    matched: set[str] = set()
    total_rows = 0

    with shard_path.open("rb") as handle:
        reader = ipc.open_stream(handle)
        for batch in reader:
            if batch.num_rows == 0:
                continue

            total_rows += batch.num_rows

            kept_batch = _filter_batch(batch, filters, drop_counts)
            if kept_batch is None:
                continue

            raw_values = [_normalize_text(v) for v in kept_batch.column(metadata_idx).to_pylist()]
            val_mask = [value in validation_keys for value in raw_values]
            for value, is_validation in zip(raw_values, val_mask, strict=False):
                if is_validation:
                    matched.add(value)

            if any(val_mask):
                validation_batches.append(kept_batch.filter(pa.array(val_mask)))
            if not all(val_mask):
                train_mask = [not flag for flag in val_mask]
                train_batches.append(kept_batch.filter(pa.array(train_mask)))

    return ShardResult(
        train_batches=train_batches,
        validation_batches=validation_batches,
        drop_counts=drop_counts,
        matched_validation_keys=matched,
        input_rows=total_rows,
    )


def _collect_shard_result(
    result: ShardResult,
    train_writer: "SplitShardWriter",
    validation_writer: "SplitShardWriter",
    drop_counts: dict[str, int],
    matched_validation_keys: set[str],
) -> int:
    """Merge one ``ShardResult`` into writers and accumulators.

    Returns
    -------
    int
        Number of input rows from this shard.
    """
    for batch in result.train_batches:
        train_writer.write_batch(batch)
    for batch in result.validation_batches:
        validation_writer.write_batch(batch)
    for name, count in result.drop_counts.items():
        drop_counts[name] = drop_counts.get(name, 0) + count
    matched_validation_keys.update(result.matched_validation_keys)
    return result.input_rows


def _validate_schema_columns(
    schema: pa.Schema,
    *,
    exclude_etd: bool,
    min_pif: float | None,
    min_sequence_coverage: float | None,
) -> None:
    """Validate that the schema contains required columns for the configured filters."""
    if schema.get_field_index("metadata_raw_name") < 0:
        raise ValueError("Input schema is missing required column: metadata_raw_name")
    if exclude_etd and schema.get_field_index("activation") < 0:
        raise ValueError("Input schema is missing required column for ETD filtering: activation")
    if min_pif is not None and schema.get_field_index("pif") < 0:
        raise ValueError("Input schema is missing required column for PIF filtering: pif")
    if min_sequence_coverage is not None and schema.get_field_index("sequence_coverage") < 0:
        raise ValueError("Input schema is missing required column for sequence coverage filtering: sequence_coverage")


def _process_all_shards(  # noqa: PLR0913
    precursor_paths: list[Path],
    validation_keys: set[str],
    schema: pa.Schema,
    filters_config: dict[str, Any],
    train_writer: "SplitShardWriter",
    validation_writer: "SplitShardWriter",
    workers: int,
) -> tuple[int, dict[str, int], set[str]]:
    """Process all shards, dispatching to parallel or sequential mode.

    Returns
    -------
    tuple[int, dict[str, int], set[str]]
        ``(total_input_rows, drop_counts, matched_validation_keys)``.
    """
    drop_counts: dict[str, int] = {}
    for key in ("etd", "pif", "sequence_coverage"):
        if filters_config.get(f"exclude_{key}" if key == "etd" else f"min_{key}") is not None:
            drop_counts[key] = 0
    if filters_config.get("exclude_etd"):
        drop_counts.setdefault("etd", 0)

    total_input_rows = 0
    matched_validation_keys: set[str] = set()

    if workers > 1:
        with multiprocessing.Pool(
            workers,
            initializer=_init_split_worker,
            initargs=(validation_keys, schema, filters_config),
        ) as pool:
            results = pool.imap(_process_split_shard, precursor_paths)
            for result in tqdm(results, total=len(precursor_paths), desc="Splitting precursor shards"):
                total_input_rows += _collect_shard_result(
                    result,
                    train_writer,
                    validation_writer,
                    drop_counts,
                    matched_validation_keys,
                )
    else:
        _init_split_worker(validation_keys, schema, filters_config)
        for path in tqdm(precursor_paths, desc="Splitting precursor shards"):
            result = _process_split_shard(path)
            total_input_rows += _collect_shard_result(
                result,
                train_writer,
                validation_writer,
                drop_counts,
                matched_validation_keys,
            )

    return total_input_rows, drop_counts, matched_validation_keys


def split_materialized_hf_dataset(  # noqa: PLR0913
    input_dir: Path,
    output_dir: Path,
    validation_hdf_dir: Path,
    *,
    rows_per_shard: int = 100_000,
    overwrite: bool = False,
    exclude_etd: bool = False,
    min_pif: float | None = None,
    min_sequence_coverage: float | None = None,
    workers: int = 1,
) -> None:
    """Split a materialized precursor dataset into train/validation/test.

    Parameters
    ----------
    input_dir : Path
        Materialized dataset root with ``precursor`` Arrow shards.
    output_dir : Path
        Output dataset root to write split-specific shards.
    validation_hdf_dir : Path
        Directory containing v0.7 validation HDF files. Validation keys are
        loaded from ``library/precursor_df/metadata_raw_name``.
    rows_per_shard : int
        Maximum rows per output shard.
    overwrite : bool
        Whether to overwrite existing split shards in ``output_dir``.
    exclude_etd : bool
        If True, drop rows where ``activation`` contains ``ETD``
        (case-insensitive) before assigning train/validation split.
    min_pif : float or None
        If set, drop rows where ``pif`` is below this threshold.
    min_sequence_coverage : float or None
        If set, drop rows where ``sequence_coverage`` is below this threshold.
    workers : int
        Number of parallel workers for shard processing (default: 1).
    """
    precursor_paths = _list_precursor_shards(input_dir)
    validation_keys = _load_validation_keys(validation_hdf_dir)
    split_dirs = _prepare_output_dirs(output_dir, overwrite=overwrite)

    _configure_logging(output_dir / "split_materialized_hf_dataset.log")
    logger.info(f"Input precursor shards: {len(precursor_paths)}")
    logger.info(f"Validation keys loaded: {len(validation_keys)}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"ETD exclusion enabled: {exclude_etd}")
    logger.info(f"Min PIF threshold: {min_pif}")
    logger.info(f"Min sequence coverage threshold: {min_sequence_coverage}")
    logger.info(f"Workers: {workers}")

    with precursor_paths[0].open("rb") as handle:
        schema = ipc.open_stream(handle).schema

    _validate_schema_columns(
        schema,
        exclude_etd=exclude_etd,
        min_pif=min_pif,
        min_sequence_coverage=min_sequence_coverage,
    )

    filters_config: dict[str, Any] = {
        "exclude_etd": exclude_etd,
        "min_pif": min_pif,
        "min_sequence_coverage": min_sequence_coverage,
    }

    train_writer = SplitShardWriter(split_dirs["train"], schema, rows_per_shard)
    validation_writer = SplitShardWriter(split_dirs["validation"], schema, rows_per_shard)

    total_input_rows, drop_counts, matched_validation_keys = _process_all_shards(
        precursor_paths,
        validation_keys,
        schema,
        filters_config,
        train_writer,
        validation_writer,
        workers,
    )

    train_writer.finalize()
    validation_writer.finalize()
    _write_empty_shard(split_dirs["test"] / "data-00000-of-00001.arrow", schema)

    train_rows = train_writer.total_rows
    validation_rows = validation_writer.total_rows
    kept_rows = train_rows + validation_rows
    total_dropped = sum(drop_counts.values())
    if kept_rows + total_dropped != total_input_rows:
        parts = [f"train({train_rows})", f"validation({validation_rows})"]
        parts.extend(f"{name}_dropped({count})" for name, count in drop_counts.items())
        raise RuntimeError(f"Row conservation check failed: {' + '.join(parts)} != input({total_input_rows})")

    missing_validation_keys = validation_keys - matched_validation_keys
    if missing_validation_keys:
        logger.warning(f"{len(missing_validation_keys)} validation keys were not found in input precursor rows.")

    _write_split_metadata(
        output_dir,
        {"train": train_rows, "validation": validation_rows, "test": 0},
    )
    parts = [f"input={total_input_rows}", f"train={train_rows}", f"validation={validation_rows}", "test=0"]
    parts.extend(f"{name}_dropped={count}" for name, count in drop_counts.items())
    logger.info(f"Split complete: {', '.join(parts)}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Split materialized HF precursor Arrow data by metadata_raw_name.")
    parser.add_argument("--input", type=Path, required=True, help="Input dataset root with a precursor split")
    parser.add_argument("--output", type=Path, required=True, help="Output dataset root")
    parser.add_argument(
        "--validation-hdf-dir",
        type=Path,
        required=True,
        help="Directory with v0.7 filtered_validation/individual *.hdf files",
    )
    parser.add_argument("--rows-per-shard", type=int, default=100_000, help="Maximum rows per output shard")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing Arrow shards in output splits")
    parser.add_argument(
        "--exclude-etd",
        action="store_true",
        help="Exclude rows where activation contains ETD (case-insensitive)",
    )
    parser.add_argument(
        "--min-pif",
        type=float,
        default=None,
        help="Drop rows with pif < this value (default: None, no filtering)",
    )
    parser.add_argument(
        "--min-sequence-coverage",
        type=float,
        default=None,
        help="Drop rows with sequence_coverage < this value (default: None, no filtering)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers for shard processing (default: 1)",
    )
    args = parser.parse_args()

    split_materialized_hf_dataset(
        input_dir=args.input,
        output_dir=args.output,
        validation_hdf_dir=args.validation_hdf_dir,
        rows_per_shard=args.rows_per_shard,
        overwrite=args.overwrite,
        exclude_etd=args.exclude_etd,
        min_pif=args.min_pif,
        min_sequence_coverage=args.min_sequence_coverage,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
