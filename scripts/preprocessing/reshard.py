"""Reshard Arrow IPC stream shards into equal-row-count shards.

A global shuffle cannot be done by permuting one concatenated table once a split no longer
fits in memory, so it is done as a two-pass scatter instead:

Pass 1 — Scatter
    Stream every input shard and write each row to one of ``--buckets`` randomly chosen
    bucket files.

Pass 2 — Emit
    Read one bucket at a time, permute it in memory, and cut exact-size output shards,
    carrying the remainder into the next bucket. Peak memory is one bucket plus one shard.

Rows are conserved end to end and the check is explicit. Validation and test splits are
symlinked, and the input schema is preserved.

Usage
-----
uv run python scripts/preprocessing/reshard.py \
    --input  /dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3/capped20 \
    --output /dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3/capped20_uniform \
    --num-shards 2048 --workers 32
"""

import json
import multiprocessing
import shutil
import tempfile
from pathlib import Path
from typing import Annotated

import numpy as np
import pyarrow as pa
import typer
from loguru import logger
from pyarrow import ipc

from alphanovo.utils.arrow_splits import (
    balance_paths_by_size,
    balanced_shard_sizes,
    passthrough_split_names,
    write_arrow_stream,
    write_dataset_metadata,
)
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.windows import (
    validate_arrow_split_isolation_windows,
    validate_arrow_table_isolation_windows,
)

app = typer.Typer(add_completion=False)


def _list_shards(directory: Path) -> list[Path]:
    shards = sorted(directory.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No Arrow shards found in {directory}")
    return shards


def _read_table(path: Path) -> pa.Table:
    with path.open("rb") as handle:
        return ipc.open_stream(handle).read_all()


def _scatter_worker(args: tuple[int, list[Path], Path, int, int]) -> tuple[int, list[int]]:
    """Scatter one worker's input shards and return input and bucket row counts."""
    worker_id, paths, scratch_dir, buckets, seed = args
    rng = np.random.default_rng(seed + worker_id)
    writers: dict[int, ipc.RecordBatchStreamWriter] = {}
    handles: dict[int, object] = {}
    counts = [0] * buckets
    input_rows = 0

    for path in paths:
        table = _read_table(path)
        validate_arrow_table_isolation_windows(table, where=str(path))
        input_rows += table.num_rows
        if table.num_rows == 0:
            continue
        assignment = rng.integers(0, buckets, size=table.num_rows)
        for bucket in np.unique(assignment):
            subset = table.filter(pa.array(assignment == bucket))
            key = int(bucket)
            if key not in writers:
                handle = (scratch_dir / f"bucket-{key:04d}-w{worker_id:04d}.arrow").open("wb")
                handles[key] = handle
                writers[key] = ipc.new_stream(handle, subset.schema)
            writers[key].write_table(subset)
            counts[key] += subset.num_rows

    for key, writer in writers.items():
        writer.close()
        handles[key].close()
    return input_rows, counts


def _symlink_splits(input_dir: Path, output_dir: Path) -> None:
    """Symlink every non-training split from the input dataset.

    Resharding rewrites only the split it was pointed at; the others must be carried through,
    and which ones exist is open-ended (holdouts included), so they are discovered.
    """
    for split in passthrough_split_names(input_dir):
        source = input_dir / split
        if not source.exists():
            logger.warning("Input has no {} split; skipping symlink", split)
            continue
        validate_arrow_split_isolation_windows(source)
        target = output_dir / split
        if target.is_symlink():
            target.unlink()
        elif target.exists():
            raise FileExistsError(f"Refusing to replace real directory {target} with a symlink")
        target.symlink_to(source.resolve())
        logger.info("Symlinked {}/ -> {}", split, source.resolve())


def _split_counts(input_dir: Path, train_rows: int) -> dict[str, int]:
    """Return output split counts, carrying every non-training split through from the input."""
    counts = {"train": train_rows}
    meta_path = input_dir / "dataset_dict.json"
    source = json.loads(meta_path.read_text()).get("splits", {}) if meta_path.exists() else {}
    for split in passthrough_split_names(input_dir):
        if split in source:
            counts[split] = int(source[split]["num_examples"])
    return counts


def _emit_shards(
    *,
    scratch: Path,
    train_out: Path,
    buckets: int,
    sizes: list[int],
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Permute each bucket and cut exact-size shards, carrying remainders forward.

    Parameters
    ----------
    scratch : Path
        Directory holding the pass-1 bucket files.
    train_out : Path
        Destination for output shards.
    buckets : int
        Number of scatter buckets.
    sizes : list[int]
        Target row count per output shard.
    rng : np.random.Generator
        Source of the in-bucket permutation.

    Returns
    -------
    tuple[int, int]
        Rows written and shards written.
    """
    num_shards = len(sizes)
    carry: pa.Table | None = None
    shard_idx = 0
    written = 0
    for bucket in range(buckets):
        tables = [carry] if carry is not None and carry.num_rows else []
        tables.extend(_read_table(p) for p in sorted(scratch.glob(f"bucket-{bucket:04d}-w*.arrow")))
        if not tables:
            continue
        combined = pa.concat_tables(tables)
        combined = combined.take(pa.array(rng.permutation(combined.num_rows)))

        offset = 0
        while shard_idx < num_shards and combined.num_rows - offset >= sizes[shard_idx]:
            size = sizes[shard_idx]
            write_arrow_stream(
                train_out / f"data-{shard_idx:05d}-of-{num_shards:05d}.arrow", combined.slice(offset, size)
            )
            offset += size
            written += size
            shard_idx += 1
        carry = combined.slice(offset)
        if (bucket + 1) % 8 == 0 or bucket + 1 == buckets:
            logger.info("  bucket {}/{}: {} shards written", bucket + 1, buckets, shard_idx)

    if carry is not None and carry.num_rows:
        if shard_idx >= num_shards:
            raise RuntimeError(f"{carry.num_rows} rows left over after writing all {num_shards} shards.")
        write_arrow_stream(train_out / f"data-{shard_idx:05d}-of-{num_shards:05d}.arrow", carry)
        written += carry.num_rows
        shard_idx += 1
    return written, shard_idx


def _update_split_count(output_dir: Path, split_name: str, rows: int) -> None:
    """Record one split's row count without disturbing the others already registered."""
    for name in ("dataset_dict.json", "dataset_info.json"):
        path = output_dir / name
        payload = json.loads(path.read_text()) if path.exists() else {"splits": {}}
        splits = payload.setdefault("splits", {})
        entry = {"num_examples": int(rows)}
        if name == "dataset_info.json":
            entry = {"name": split_name, "num_examples": int(rows), "num_bytes": 0}
        splits[split_name] = entry
        path.write_text(json.dumps(payload, indent=2))
    logger.info("Recorded {} = {:,} rows in split metadata", split_name, rows)


@app.command()
def main(  # noqa: PLR0913, PLR0915
    input_dir: Annotated[Path, typer.Option("--input", help="Input dataset root with a train/ split.")],
    output_dir: Annotated[Path, typer.Option("--output", help="Output dataset root.")],
    num_shards: Annotated[int, typer.Option(min=1, help="Number of output train shards.")] = 2048,
    workers: Annotated[int, typer.Option(min=1, help="Parallel scatter workers.")] = 32,
    buckets: Annotated[int, typer.Option(min=1, help="Scatter buckets; one is held in memory during pass 2.")] = 64,
    seed: Annotated[int, typer.Option(help="Shuffle seed.")] = 42,
    scratch_dir: Annotated[Path | None, typer.Option(help="Bucket file location; defaults under --output.")] = None,
    keep_scratch: Annotated[bool, typer.Option(help="Keep bucket files for debugging.")] = False,  # noqa: FBT002
    split_name: Annotated[str, typer.Option(help="Split to reshard.")] = "train",
    output_split_name: Annotated[str | None, typer.Option(help="Output split name; defaults to --split-name.")] = None,
    overwrite: Annotated[bool, typer.Option(help="Replace existing output shards.")] = False,  # noqa: FBT002
) -> None:
    """Globally shuffle a split and rewrite it as equal-row-count shards."""
    out_split = output_split_name or split_name
    if input_dir == output_dir and out_split == split_name:
        raise ValueError("Resharding a split onto itself would read and write the same files.")
    train_in = input_dir / split_name
    train_out = output_dir / out_split
    existing = sorted(train_out.glob("*.arrow"))
    if existing and not overwrite:
        raise FileExistsError(f"Output shards already exist in {train_out}; use --overwrite.")
    train_out.mkdir(parents=True, exist_ok=True)
    for stale in existing:
        stale.unlink()

    configure_logging(output_dir / "reshard.log")
    scratch_root = scratch_dir or output_dir
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="_reshard_scratch-", dir=scratch_root))
    logger.info("Scratch workspace: {}", scratch)

    shard_paths = _list_shards(train_in)
    logger.info("Input {} shards from {}", len(shard_paths), train_in)
    logger.info("num_shards={} buckets={} workers={} seed={}", num_shards, buckets, workers, seed)

    chunks = balance_paths_by_size(shard_paths, workers)
    tasks = [(i, chunk, scratch, buckets, seed) for i, chunk in enumerate(chunks)]
    logger.info("Pass 1: scattering rows into {} buckets", buckets)
    if len(tasks) > 1:
        with multiprocessing.Pool(len(tasks)) as pool:
            per_worker = pool.map(_scatter_worker, tasks)
    else:
        per_worker = [_scatter_worker(tasks[0])]

    input_rows = sum(rows for rows, _ in per_worker)
    bucket_counts = np.sum(np.array([counts for _, counts in per_worker]), axis=0)
    scattered_rows = int(bucket_counts.sum())
    if input_rows != scattered_rows:
        raise RuntimeError(f"Scatter row conservation failed: scattered {scattered_rows} of {input_rows} input rows.")
    total_rows = input_rows
    logger.info(
        "Scattered {:,} rows; bucket sizes min={:,} max={:,}",
        total_rows,
        int(bucket_counts.min()),
        int(bucket_counts.max()),
    )

    sizes = balanced_shard_sizes(total_rows, num_shards)
    logger.info("Pass 2: emitting {} shards of ~{:,} rows", num_shards, sizes[0])
    written, shard_idx = _emit_shards(
        scratch=scratch,
        train_out=train_out,
        buckets=buckets,
        sizes=sizes,
        rng=np.random.default_rng(seed),
    )

    if written != total_rows:
        raise RuntimeError(f"Row conservation failed: wrote {written} of {total_rows} rows.")
    if shard_idx != num_shards:
        raise RuntimeError(f"Wrote {shard_idx} shards but {num_shards} were requested.")

    if not keep_scratch:
        shutil.rmtree(scratch)
    else:
        logger.info("Kept scratch workspace: {}", scratch)

    if out_split == "train":
        _symlink_splits(input_dir, output_dir)
        write_dataset_metadata(output_dir, _split_counts(input_dir, total_rows))
    else:
        _update_split_count(output_dir, out_split, total_rows)
    logger.info("Wrote {:,} rows across {} shards", written, shard_idx)
    logger.info("Done")


if __name__ == "__main__":
    app()
