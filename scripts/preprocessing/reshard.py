"""Reshard Arrow IPC stream shards into equal-row-count shards.

Reads all input shards into a single concatenated ``pyarrow.Table``, then
slices the table into *num_shards* chunks with at most one row of difference
between the largest and smallest shard.  Output shards are written
sequentially in a single loop.

Validation and test splits are symlinked into the output directory as-is.

Usage
-----
python scripts/preprocessing/reshard.py \
    --input  /dais/fs/scratch/phih/alphanovo/metaptcm/v0.8/hf_split_v07_capped20 \
    --output /dais/fs/scratch/phih/alphanovo/metaptcm/v0.8/hf_split_v07_capped20_uniform \
    --num-shards 2048 \
    --workers 32
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc

from alphanovo.utils.isolation_window_validation import (
    validate_arrow_split_isolation_windows,
    validate_arrow_table_isolation_windows,
)


def _promote_list_columns(table: pa.Table) -> tuple[pa.Table, pa.Schema]:
    """Cast ``list<T>`` columns to ``large_list<T>`` to avoid 32-bit offset overflow.

    Returns the promoted table and the *original* schema so output shards
    can be cast back.
    """
    original_schema = table.schema
    new_fields: list[pa.Field] = []
    needs_cast = False
    for field in original_schema:
        if pa.types.is_list(field.type):
            new_fields.append(field.with_type(pa.large_list(field.type.value_type)))
            needs_cast = True
        else:
            new_fields.append(field)
    if not needs_cast:
        return table, original_schema
    new_schema = pa.schema(new_fields)
    return table.cast(new_schema), original_schema


def _demote_list_columns(table: pa.Table, target_schema: pa.Schema) -> pa.Table:
    """Cast ``large_list<T>`` columns back to ``list<T>``."""
    if table.schema.equals(target_schema):
        return table
    return table.cast(target_schema)


def read_all_shards(shard_dir: Path, *, promote_lists: bool = False) -> pa.Table:
    """Read all Arrow IPC stream shards and concatenate into one table.

    Parameters
    ----------
    shard_dir : Path
        Directory containing Arrow IPC stream shards.
    promote_lists : bool
        If True, cast ``list<T>`` columns to ``large_list<T>`` per-shard
        *before* concatenation, avoiding 32-bit offset overflow on large
        datasets.
    """
    shards = sorted(shard_dir.glob("data-*-of-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No Arrow shards found in {shard_dir}")
    tables = []
    for i, s in enumerate(shards):
        reader = pa.ipc.open_stream(s)
        t = reader.read_all()
        validate_arrow_table_isolation_windows(t, where=str(s))
        if promote_lists:
            t, _ = _promote_list_columns(t)
        tables.append(t)
        if (i + 1) % 256 == 0 or (i + 1) == len(shards):
            print(f"  read {i + 1}/{len(shards)} shards", flush=True)
    return pa.concat_tables(tables)


def write_shard(args: tuple[pa.Table, str]) -> int:
    """Write a single Arrow IPC stream shard.  Returns the number of rows."""
    table_slice, out_path = args
    with pa.ipc.new_stream(out_path, table_slice.schema) as writer:
        writer.write_table(table_slice)
    return len(table_slice)


def _symlink_splits(input_dir: Path, output_dir: Path) -> None:
    """Symlink validation and test splits from input to output."""
    for split in ("validation", "test"):
        src = input_dir / split
        dst = output_dir / split
        if src.exists() and not dst.exists():
            validate_arrow_split_isolation_windows(src)
            dst.symlink_to(src.resolve())
            print(f"Symlinked {split} -> {src.resolve()}")


def _write_reshard_metadata(input_dir: Path, output_dir: Path, num_train: int) -> None:
    """Write dataset_info.json and dataset_dict.json for the resharded dataset."""
    dataset_info = {
        "description": "",
        "citation": "",
        "homepage": "",
        "license": "",
        "splits": {
            "train": {
                "name": "train",
                "num_bytes": 0,
                "num_examples": num_train,
                "dataset_name": None,
            },
        },
    }

    orig_info_path = input_dir / "dataset_info.json"
    if orig_info_path.exists():
        with open(orig_info_path) as f:
            orig_info = json.load(f)
        for split in ("validation", "test"):
            if split in orig_info.get("splits", {}):
                dataset_info["splits"][split] = orig_info["splits"][split]

    with open(output_dir / "dataset_info.json", "w") as f:
        json.dump(dataset_info, f, indent=2)
    print(f"Wrote {output_dir / 'dataset_info.json'}")

    dataset_dict = {
        "splits": {split: {"num_examples": meta["num_examples"]} for split, meta in dataset_info["splits"].items()}
    }
    with open(output_dir / "dataset_dict.json", "w") as f:
        json.dump(dataset_dict, f, indent=2)
    print(f"Wrote {output_dir / 'dataset_dict.json'}")


def reshard(  # noqa: PLR0913
    input_dir: Path,
    output_dir: Path,
    num_shards: int,
    workers: int,
    *,
    shuffle: bool = False,
    seed: int = 42,
) -> None:
    """Reshard train split and symlink other splits."""
    train_in = input_dir / "train"
    train_out = output_dir / "train"
    train_out.mkdir(parents=True, exist_ok=True)

    print(f"Reading shards from {train_in} ...", flush=True)
    table = read_all_shards(train_in, promote_lists=shuffle)
    n = len(table)
    print(f"Total rows: {n:,}", flush=True)

    if shuffle:
        print(f"Shuffling rows with seed={seed} ...", flush=True)
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n)
        table = table.take(pa.array(indices))

    rows_per = n // num_shards
    remainder = n % num_shards
    print(
        f"Slicing into {num_shards} shards: "
        f"{remainder} shards of {rows_per + 1} rows, "
        f"{num_shards - remainder} shards of {rows_per} rows",
        flush=True,
    )

    print(f"Writing {num_shards} shards sequentially ...", flush=True)
    total_written = 0
    offset = 0
    for i in range(num_shards):
        length = rows_per + (1 if i < remainder else 0)
        shard_table = table.slice(offset, length)
        out_path = train_out / f"data-{i:05d}-of-{num_shards:05d}.arrow"
        with pa.ipc.new_stream(str(out_path), shard_table.schema) as writer:
            writer.write_table(shard_table)
        total_written += len(shard_table)
        offset += length
        if (i + 1) % 256 == 0 or (i + 1) == num_shards:
            print(f"  wrote {i + 1}/{num_shards} shards", flush=True)

    assert offset == n, f"offset {offset} != total rows {n}"
    assert total_written == n, f"Written rows {total_written} != total rows {n}"
    print(f"Wrote {total_written:,} rows across {num_shards} shards", flush=True)

    _symlink_splits(input_dir, output_dir)
    _write_reshard_metadata(input_dir, output_dir, n)
    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reshard Arrow IPC stream shards into equal-row-count shards.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Root directory of the input HF dataset (contains train/, validation/, test/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Root directory for the output resharded dataset.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=2048,
        help="Number of output shards (default: 2048).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="Number of parallel workers for writing shards (default: 32).",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Randomly permute rows before resharding.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling (default: 42).",
    )
    args = parser.parse_args()
    reshard(
        args.input,
        args.output,
        args.num_shards,
        args.workers,
        shuffle=args.shuffle,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
