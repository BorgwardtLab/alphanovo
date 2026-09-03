"""Bidirectional converter between HDF SpeclibFlat and materialized Arrow formats.

Converts validation HDF files to Arrow for the HF streaming pipeline, and
converts Arrow datasets back to HDF for tools that require SpeclibFlat.
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
from alphabase.spectral_library.flat import SpecLibFlat
from datasets import DatasetInfo
from loguru import logger
from pyarrow import ipc
from tqdm import tqdm

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.window_metadata import (
    ISOLATION_WINDOW_COLUMNS,
    validate_hdf_precursor_group_isolation_windows,
    validate_isolation_window_completeness,
    validate_isolation_window_metadata,
)

_COLUMNS_EXCLUDED_FROM_ARROW = {
    "flat_frag_start_idx",
    "flat_frag_stop_idx",
    "frag_start_idx",
    "frag_stop_idx",
    "mod_seq_hash",
    "mod_seq_charge_hash",
}

_STRING_COLUMNS = {
    "sequence",
    "mods",
    "mod_sites",
    "raw_name",
    "activation",
    "metadata_project_name",
    "metadata_partition_name",
    "metadata_raw_name",
    "proteins",
}

_INTEGER_COLUMNS = {
    "spec_idx",
    "nAA",
    "charge",
}


def _pa_type_for_column(col_name: str, hdf_dtype: np.dtype) -> pa.DataType:
    """Map an HDF column to its Arrow type."""
    if col_name in _STRING_COLUMNS:
        return pa.string()
    if col_name in _INTEGER_COLUMNS:
        return pa.int64()
    if np.issubdtype(hdf_dtype, np.floating):
        if hdf_dtype.itemsize <= 4:
            return pa.float32()
        return pa.float64()
    if np.issubdtype(hdf_dtype, np.integer):
        return pa.int64()
    return pa.string()


def _decode_bytes(value: Any) -> Any:
    """Decode bytes/bytearray to str."""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8")
    return value


def _write_shard(
    shard_path: Path,
    buffers: dict[str, list[Any]],
    schema: pa.Schema,
) -> None:
    """Write a single Arrow IPC shard."""
    arrays = [pa.array(buffers[field.name], type=field.type) for field in schema]
    table = pa.Table.from_arrays(arrays, schema=schema)
    with shard_path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _write_split_metadata(output_dir: Path, split_num_examples: dict[str, int]) -> None:
    """Write HF dataset metadata files."""
    dataset_dict = {
        "splits": {split: {"num_examples": int(num_examples)} for split, num_examples in split_num_examples.items()}
    }
    (output_dir / "dataset_dict.json").write_text(json.dumps(dataset_dict))

    dataset_info = DatasetInfo(
        splits={
            split: {
                "name": split,
                "num_examples": int(num_examples),
                "num_bytes": sum(path.stat().st_size for path in (output_dir / split).glob("*.arrow")),
            }
            for split, num_examples in split_num_examples.items()
        }
    )
    dataset_info.write_to_directory(str(output_dir))
    logger.info("Wrote dataset_info.json and dataset_dict.json")


def _prepare_arrow_split_dir(split_dir: Path, *, overwrite: bool) -> None:
    """Ensure *split_dir* exists and is empty of Arrow files."""
    if split_dir.exists() and list(split_dir.glob("*.arrow")):
        if not overwrite:
            raise FileExistsError(
                f"Output directory already contains Arrow files: {split_dir}. Use --overwrite to proceed."
            )
        for p in split_dir.glob("*.arrow"):
            p.unlink()
    split_dir.mkdir(parents=True, exist_ok=True)


def hdf_to_arrow(
    hdf_path: Path,
    output_dir: Path,
    *,
    split_name: str = "validation",
    rows_per_shard: int = 100_000,
    overwrite: bool = False,
) -> None:
    """Convert an HDF SpeclibFlat file to a materialized Arrow dataset.

    Parameters
    ----------
    hdf_path : Path
        Input HDF file path.
    output_dir : Path
        Output dataset root directory. Shards go into ``output_dir / split_name``.
    split_name : str
        Name of the split (default ``"validation"``).
    rows_per_shard : int
        Maximum number of precursor rows per output shard.
    overwrite : bool
        Whether to overwrite existing output.
    """
    with h5py.File(hdf_path, "r") as f:
        precursor_grp = f["library"]["precursor_df"]
        fragment_grp = f["library"]["fragment_df"]

        all_cols = [k for k in precursor_grp if k not in _COLUMNS_EXCLUDED_FROM_ARROW]
        if not validate_hdf_precursor_group_isolation_windows(precursor_grp, where=str(hdf_path)):
            all_cols = [col for col in all_cols if col not in ISOLATION_WINDOW_COLUMNS]
        logger.info(f"Precursor columns to convert: {sorted(all_cols)}")

        split_dir = output_dir / split_name
        _prepare_arrow_split_dir(split_dir, overwrite=overwrite)

        start_idx = precursor_grp["flat_frag_start_idx"][:]
        stop_idx = precursor_grp["flat_frag_stop_idx"][:]
        frag_mz = fragment_grp["mz"][:]
        frag_intensity = fragment_grp["intensity"][:]
        n_precursors = len(start_idx)

        col_dtypes = {col: precursor_grp[col].dtype for col in all_cols}
        schema_fields = [pa.field(col, _pa_type_for_column(col, col_dtypes[col])) for col in all_cols]
        schema_fields.append(pa.field("mzs", pa.list_(pa.float32())))
        schema_fields.append(pa.field("intensities", pa.list_(pa.float32())))
        schema = pa.schema(schema_fields)

        precursor_data = {col: precursor_grp[col][:] for col in all_cols}
        shard_paths: list[Path] = []
        total_written = 0

        for shard_idx, chunk_start in enumerate(tqdm(range(0, n_precursors, rows_per_shard), desc="Writing shards")):
            chunk_end = min(chunk_start + rows_per_shard, n_precursors)
            buffers: dict[str, list[Any]] = {field.name: [] for field in schema}

            for col in all_cols:
                raw_values = precursor_data[col][chunk_start:chunk_end]
                if col in _STRING_COLUMNS:
                    buffers[col] = [_decode_bytes(v) for v in raw_values]
                else:
                    buffers[col] = raw_values.tolist()

            for i in range(chunk_start, chunk_end):
                s, e = int(start_idx[i]), int(stop_idx[i])
                buffers["mzs"].append(frag_mz[s:e].astype(np.float32).tolist())
                buffers["intensities"].append(frag_intensity[s:e].astype(np.float32).tolist())

            shard_path = split_dir / f"data-{shard_idx:05d}.arrow"
            shard_paths.append(shard_path)
            _write_shard(shard_path, buffers, schema)
            total_written += chunk_end - chunk_start
            logger.info(f"Wrote shard {shard_idx} with {chunk_end - chunk_start} rows")

    total_shards = len(shard_paths)
    for idx, sp in enumerate(shard_paths):
        new_name = f"data-{idx:05d}-of-{total_shards:05d}.arrow"
        sp.rename(sp.with_name(new_name))

    _write_split_metadata(output_dir, {split_name: total_written})
    logger.info(f"Conversion complete: {total_written} rows across {total_shards} shards")


def _drop_empty_non_isolation_columns(precursor_df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that are entirely null and absent from the source HDF.

    Isolation-window columns are exempt because complete windows are validated
    before this cleanup step.

    Parameters
    ----------
    precursor_df : pd.DataFrame
        Precursor frame to clean.

    Returns
    -------
    pd.DataFrame
        The frame without its all-null non-isolation columns.
    """
    all_null_cols = [
        c for c in precursor_df.columns if precursor_df[c].isna().all() and c not in ISOLATION_WINDOW_COLUMNS
    ]
    if all_null_cols:
        logger.warning(f"Dropping all-null columns (not in source HDF): {all_null_cols}")
        precursor_df = precursor_df.drop(columns=all_null_cols)
    return precursor_df


_FRAGMENT_COLUMN_RENAMES = {"mzs": "mz", "intensities": "intensity"}


def _arrow_fragment_columns(schema: pa.Schema) -> tuple[str, ...]:
    columns = tuple(
        field.name
        for field in schema
        if pa.types.is_list(field.type) or pa.types.is_large_list(field.type) or pa.types.is_fixed_size_list(field.type)
    )
    missing = sorted(set(_FRAGMENT_COLUMN_RENAMES) - set(columns))
    if missing:
        raise ValueError(f"Arrow spectrum rows are missing fragment columns: {missing}")
    output_names = tuple(_FRAGMENT_COLUMN_RENAMES.get(name, name) for name in columns)
    if len(set(output_names)) != len(output_names):
        raise ValueError(f"Arrow fragment column names collide after HDF conversion: {output_names}")
    return columns


@dataclass
class _ArrowHdfAccumulator:
    fragment_columns: tuple[str, ...]
    fragment_types: dict[str, pa.DataType]
    fragment_dtypes: dict[str, np.dtype] = field(init=False)
    precursor_rows: list[dict[str, Any]] = field(default_factory=list)
    flat_fragments: dict[str, list[np.ndarray]] = field(init=False)
    fragment_count: int = 0

    def __post_init__(self) -> None:
        self.fragment_dtypes = {
            name: np.dtype(self.fragment_types[name].value_type.to_pandas_dtype()) for name in self.fragment_columns
        }
        self.flat_fragments = {column: [] for column in self.fragment_columns}

    @classmethod
    def from_schema(cls, schema: pa.Schema) -> "_ArrowHdfAccumulator":
        columns = _arrow_fragment_columns(schema)
        fragment_types = {name: schema.field(name).type for name in columns}
        return cls(columns, fragment_types)

    def validate_schema(self, schema: pa.Schema, shard_path: Path) -> None:
        columns = _arrow_fragment_columns(schema)
        if columns != self.fragment_columns:
            raise ValueError(f"Arrow fragment columns differ in {shard_path}: {columns} != {self.fragment_columns}")
        for column in columns:
            expected_type = self.fragment_types[column]
            actual_type = schema.field(column).type
            if not actual_type.equals(expected_type):
                raise ValueError(
                    f"Arrow fragment type differs in {shard_path} for column {column!r}: "
                    f"{actual_type} != {expected_type} from first shard"
                )

    def append_batch(
        self,
        batch: pa.RecordBatch,
        schema: pa.Schema,
        precursor_columns: list[str],
        shard_path: Path,
    ) -> None:
        precursor_arrays = {
            column: batch.column(schema.get_field_index(column)).to_pylist() for column in precursor_columns
        }
        fragment_arrays = {column: batch.column(schema.get_field_index(column)) for column in self.fragment_columns}
        for row_index in range(batch.num_rows):
            row = {column: precursor_arrays[column][row_index] for column in precursor_columns}
            fragments = {
                column: np.asarray(
                    fragment_arrays[column][row_index].as_py(),
                    dtype=self.fragment_dtypes[column],
                )
                for column in self.fragment_columns
            }
            if any(values.ndim != 1 for values in fragments.values()):
                raise ValueError(f"fragment arrays must be one-dimensional in {shard_path} row {row_index}")
            peak_count = len(fragments["mzs"])
            invalid_lengths = {column: len(values) for column, values in fragments.items() if len(values) != peak_count}
            if invalid_lengths:
                raise ValueError(
                    f"fragment array lengths differ from mzs={peak_count} in "
                    f"{shard_path} row {row_index}: {invalid_lengths}"
                )

            row["flat_frag_start_idx"] = self.fragment_count
            self.fragment_count += peak_count
            row["flat_frag_stop_idx"] = self.fragment_count
            for column, values in fragments.items():
                self.flat_fragments[column].append(values)
            self.precursor_rows.append(row)

    def fragment_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                _FRAGMENT_COLUMN_RENAMES.get(column, column): (
                    np.concatenate(values) if values else np.empty(0, dtype=self.fragment_dtypes[column])
                )
                for column, values in self.flat_fragments.items()
            }
        )


def arrow_to_hdf(
    arrow_dir: Path,
    hdf_path: Path,
    *,
    overwrite: bool = False,
) -> None:
    """Convert a materialized Arrow dataset back to HDF SpeclibFlat.

    Parameters
    ----------
    arrow_dir : Path
        Directory containing ``data-*-of-*.arrow`` shards for one split.
    hdf_path : Path
        Output HDF file path.
    overwrite : bool
        Whether to overwrite an existing output file.
    """
    if hdf_path.exists() and not overwrite:
        raise FileExistsError(f"Output HDF file already exists: {hdf_path}. Use --overwrite to proceed.")

    shards = sorted(arrow_dir.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No Arrow shards found in {arrow_dir}")
    logger.info(f"Found {len(shards)} Arrow shards in {arrow_dir}")

    with shards[0].open("rb") as handle:
        accumulator = _ArrowHdfAccumulator.from_schema(ipc.open_stream(handle).schema)

    for shard_path in tqdm(shards, desc="Reading shards"):
        with shard_path.open("rb") as handle:
            reader = ipc.open_stream(handle)
            accumulator.validate_schema(reader.schema, shard_path)
            column_names = reader.schema.names
            has_isolation_windows = validate_isolation_window_completeness(
                set(column_names),
                where=str(shard_path),
            )
            precursor_columns = [
                column
                for column in column_names
                if column not in accumulator.fragment_columns
                and (has_isolation_windows or column not in ISOLATION_WINDOW_COLUMNS)
            ]
            for batch in reader:
                if batch.num_rows:
                    accumulator.append_batch(
                        batch,
                        reader.schema,
                        precursor_columns,
                        shard_path,
                    )

    logger.info(f"Read {len(accumulator.precursor_rows)} precursors, {accumulator.fragment_count} fragments total")
    precursor_df = pd.DataFrame(accumulator.precursor_rows)
    validate_isolation_window_metadata(precursor_df, where=str(arrow_dir))
    precursor_df = _drop_empty_non_isolation_columns(precursor_df)

    speclib = SpecLibFlat()
    speclib._precursor_df = precursor_df
    speclib._fragment_df = accumulator.fragment_frame()
    speclib._protein_df = pd.DataFrame()

    hdf_path.parent.mkdir(parents=True, exist_ok=True)
    speclib.save_hdf(str(hdf_path))
    logger.info(f"Saved HDF SpeclibFlat to {hdf_path}")


def main() -> None:
    """CLI entry point with hdf-to-arrow and arrow-to-hdf subcommands."""
    parser = argparse.ArgumentParser(description="Convert between HDF SpeclibFlat and materialized Arrow formats.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    hdf2arrow = subparsers.add_parser(
        "hdf-to-arrow",
        help="Convert HDF SpeclibFlat to materialized Arrow dataset.",
    )
    hdf2arrow.add_argument("--input", type=Path, required=True, help="Input HDF file path")
    hdf2arrow.add_argument("--output", type=Path, required=True, help="Output dataset root directory")
    hdf2arrow.add_argument("--split-name", type=str, default="validation", help="Split name (default: validation)")
    hdf2arrow.add_argument("--rows-per-shard", type=int, default=100_000, help="Rows per output shard")
    hdf2arrow.add_argument("--overwrite", action="store_true", help="Overwrite existing output")

    arrow2hdf = subparsers.add_parser(
        "arrow-to-hdf",
        help="Convert materialized Arrow dataset to HDF SpeclibFlat.",
    )
    arrow2hdf.add_argument("--input", type=Path, required=True, help="Arrow split directory")
    arrow2hdf.add_argument("--output", type=Path, required=True, help="Output HDF file path")
    arrow2hdf.add_argument("--overwrite", action="store_true", help="Overwrite existing output")

    args = parser.parse_args()

    if args.command == "hdf-to-arrow":
        configure_logging(args.output / "convert_hdf_to_arrow.log")
        hdf_to_arrow(
            args.input,
            args.output,
            split_name=args.split_name,
            rows_per_shard=args.rows_per_shard,
            overwrite=args.overwrite,
        )
    elif args.command == "arrow-to-hdf":
        configure_logging()
        arrow_to_hdf(
            args.input,
            args.output,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
