"""Gather a long alphabase fragment table into a split per-PSM Arrow dataset.

A speclib stores fragments as one flat table, one row per peak, which each precursor addresses by
a start and stop offset. Training needs the opposite layout: one row per PSM with its peaks in
list columns. This script writes that layout, applying optional quality filters and routing each
row to train, validation, or the benchmark holdout.
"""

import dataclasses
import hashlib
import multiprocessing
from pathlib import Path
from typing import Annotated

import numpy as np
import pyarrow as pa
import typer
from loguru import logger
from pyarrow import ipc

from alphanovo.utils.arrow_splits import (
    Filters,
    SplitWriter,
    balance_paths_by_size,
    finalize_dataset,
    load_validation_keys,
    prepare_output,
)
from alphanovo.utils.fragment_reader import FragmentReader, ShardIndexEntry, build_fragment_index
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence

app = typer.Typer(add_completion=False)

_FRAGMENT_FIELDS = (
    ("mzs", "mz", pa.float32()),
    ("intensities", "intensity", pa.float32()),
    ("fragment_types", "type", pa.uint8()),
    ("fragment_charges", "charge", pa.uint8()),
    ("fragment_numbers", "number", pa.uint8()),
)
_MATERIALIZED_EXCLUSIONS = {
    *(name for name, _, _ in _FRAGMENT_FIELDS),
    "flat_frag_start_idx",
    "flat_frag_stop_idx",
    "frag_start_idx",
    "frag_stop_idx",
}
_HOLDOUT_SPLIT = "benchmark_holdout"
_PRECURSOR_CHUNK_ROWS = 10_000


def output_schema(precursor_schema: pa.Schema) -> pa.Schema:
    """Return the materialized per-PSM output schema."""
    fields = [field for field in precursor_schema if field.name not in _MATERIALIZED_EXCLUSIONS]
    fields.extend(pa.field(name, pa.list_(value_type)) for name, _, value_type in _FRAGMENT_FIELDS)
    return pa.schema(fields)


def _flat_indices(starts: np.ndarray, lengths: np.ndarray, window_start: int) -> np.ndarray:
    total = int(lengths.sum())
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    return np.repeat(starts - offsets - window_start, lengths) + np.arange(total, dtype=np.int64)


def gather_precursors(precursor: pa.Table, fragments: FragmentReader, schema: pa.Schema) -> pa.Table:
    """Attach per-PSM fragment lists to a non-empty precursor table."""
    starts = precursor["flat_frag_start_idx"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    stops = precursor["flat_frag_stop_idx"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    if np.any(stops < starts) or np.any(np.diff(starts) < 0):
        raise RuntimeError("Precursor fragment ranges are invalid or not ordered.")
    lengths = stops - starts
    window_start = int(starts[0])
    source_columns = tuple(source for _, source, _ in _FRAGMENT_FIELDS)
    source = fragments.take(window_start, int(stops.max()), source_columns)
    take = _flat_indices(starts, lengths, window_start)
    offsets = pa.array(np.concatenate(([0], np.cumsum(lengths))).astype(np.int32))
    arrays = [precursor[name] for name in schema.names[: -len(_FRAGMENT_FIELDS)]]
    for _, source_name, value_type in _FRAGMENT_FIELDS:
        arrays.append(pa.ListArray.from_arrays(offsets, pa.array(source[source_name][take], type=value_type)))
    return pa.Table.from_arrays(arrays, schema=schema)


def _holdout_mask(sequences: list[str], pool: frozenset[str], rate: int) -> np.ndarray:
    if not pool:
        return np.zeros(len(sequences), dtype=bool)
    keys = [normalize_peptide_sequence(sequence) for sequence in sequences]
    selected = {
        key
        for key in set(keys) & pool
        if int.from_bytes(hashlib.blake2b(key.encode(), digest_size=2).digest(), "big") % 1000 < rate * 10
    }
    return np.fromiter((key in selected for key in keys), dtype=bool, count=len(keys))


def _load_holdout_pool(path: Path | None, rate: int) -> frozenset[str]:
    if path is None:
        if rate:
            raise ValueError("--holdout-rate requires --holdout-sequences.")
        return frozenset()
    if not 0 < rate <= 100:
        raise ValueError("--holdout-rate must be in (0, 100] when a pool is given.")
    pool = frozenset(normalize_peptide_sequence(line) for line in path.read_text().splitlines() if line.strip())
    if not pool:
        raise ValueError(f"Holdout pool at {path} is empty.")
    return pool


@dataclasses.dataclass(frozen=True)
class _Task:
    worker_id: int
    precursor_paths: list[Path]
    fragment_index: list[ShardIndexEntry]
    schema: pa.Schema
    validation_keys: set[str]
    output_root: Path
    rows_per_shard: int
    filters: Filters
    holdout_pool: frozenset[str]
    holdout_rate: int


def _run_worker(task: _Task) -> dict:
    fragments = FragmentReader(task.fragment_index)
    split_names = ["train", "validation", *([_HOLDOUT_SPLIT] if task.holdout_pool else [])]
    writers = {
        name: SplitWriter(task.output_root / name, task.schema, task.rows_per_shard, task.worker_id)
        for name in split_names
    }
    result = {"rows_in": 0, "drops": {}, "matched": set()}
    for path in task.precursor_paths:
        previous_start = -1
        with path.open("rb") as handle:
            for record_batch in ipc.open_stream(handle):
                for offset in range(0, record_batch.num_rows, _PRECURSOR_CHUNK_ROWS):
                    precursor = pa.Table.from_batches([record_batch.slice(offset, _PRECURSOR_CHUNK_ROWS)])
                    first_start = int(precursor["flat_frag_start_idx"][0].as_py())
                    if first_start < previous_start:
                        raise RuntimeError(f"Precursor fragment ranges move backwards in {path}.")
                    previous_start = int(precursor["flat_frag_start_idx"][-1].as_py())
                    result["rows_in"] += precursor.num_rows
                    table, drops = task.filters.apply(gather_precursors(precursor, fragments, task.schema))
                    for name, count in drops.items():
                        result["drops"][name] = result["drops"].get(name, 0) + count
                    raw_names = table["metadata_raw_name"].to_pylist()
                    validation = np.fromiter(
                        (name in task.validation_keys for name in raw_names), dtype=bool, count=table.num_rows
                    )
                    result["matched"].update(
                        name for name, matched in zip(raw_names, validation, strict=True) if matched
                    )
                    holdout = (
                        _holdout_mask(table["sequence"].to_pylist(), task.holdout_pool, task.holdout_rate) & ~validation
                        if task.holdout_pool
                        else np.zeros(table.num_rows, dtype=bool)
                    )
                    writers["validation"].add(table.filter(pa.array(validation)))
                    if task.holdout_pool:
                        writers[_HOLDOUT_SPLIT].add(table.filter(pa.array(holdout)))
                    writers["train"].add(table.filter(pa.array(~validation & ~holdout)))
    for writer in writers.values():
        writer.close()
    result["counts"] = {name: writer.rows_written for name, writer in writers.items()}
    result["paths"] = {name: writer.paths for name, writer in writers.items()}
    return result


@app.command()
def main(  # noqa: PLR0913
    input_root: Annotated[Path, typer.Option(help="Speclib root containing precursor/ and fragment/.")],
    output_root: Annotated[Path, typer.Option(help="Destination dataset root.")],
    validation_hdf_dir: Annotated[Path, typer.Option(help="HDF dir defining validation raw names.")],
    workers: Annotated[int, typer.Option(min=1)] = 16,
    rows_per_shard: Annotated[int, typer.Option(min=1)] = 100_000,
    exclude_etd: Annotated[bool, typer.Option()] = False,  # noqa: FBT002
    min_pif: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.0,
    min_sequence_coverage: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.0,
    holdout_sequences: Annotated[Path | None, typer.Option()] = None,
    holdout_rate: Annotated[int, typer.Option(min=0, max=100)] = 0,
    overwrite: Annotated[bool, typer.Option()] = False,  # noqa: FBT002
) -> None:
    """Gather, filter, and split a speclib in one pass."""
    holdout_pool = _load_holdout_pool(holdout_sequences, holdout_rate)
    splits = ("train", "validation", "test", *([_HOLDOUT_SPLIT] if holdout_pool else []))
    prepare_output(output_root, splits, overwrite=overwrite)
    configure_logging(output_root / "filter_annotate_split.log")
    precursor_paths = sorted((input_root / "precursor").glob("data-*.arrow"))
    if not precursor_paths:
        raise FileNotFoundError(f"No precursor shards in {input_root / 'precursor'}")
    with precursor_paths[0].open("rb") as handle:
        schema = output_schema(ipc.open_stream(handle).schema)
    fragment_index = build_fragment_index(input_root / "fragment", output_root / "fragment_index.json", workers=workers)
    validation_keys = load_validation_keys(validation_hdf_dir)
    filters = Filters(exclude_etd, min_pif or None, min_sequence_coverage or None)
    tasks = [
        _Task(
            worker_id,
            paths,
            fragment_index,
            schema,
            validation_keys,
            output_root,
            rows_per_shard,
            filters,
            holdout_pool,
            holdout_rate,
        )
        for worker_id, paths in enumerate(balance_paths_by_size(precursor_paths, workers))
    ]
    if len(tasks) > 1:
        with multiprocessing.Pool(len(tasks)) as pool:
            results = pool.map(_run_worker, tasks)
    else:
        results = [_run_worker(tasks[0])]
    counts = {name: sum(result["counts"].get(name, 0) for result in results) for name in splits if name != "test"}
    counts["test"] = 0
    drops = {
        name: sum(result["drops"].get(name, 0) for result in results) for name in ("etd", "pif", "sequence_coverage")
    }
    drops = {name: count for name, count in drops.items() if count}
    rows_in = sum(result["rows_in"] for result in results)
    if rows_in != sum(counts.values()) + sum(drops.values()):
        raise RuntimeError("Row conservation failed.")
    matched = set().union(*(result["matched"] for result in results))
    if missing := validation_keys - matched:
        logger.warning("{} validation keys were not found in precursor rows", len(missing))
    paths = {name: [path for result in results for path in result["paths"].get(name, [])] for name in counts}
    finalize_dataset(output_root, schema, paths, counts)
    logger.info("input={:,} splits={} dropped={}", rows_in, counts, drops or "none")


if __name__ == "__main__":
    app()
