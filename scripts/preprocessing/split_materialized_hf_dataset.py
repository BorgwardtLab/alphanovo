"""Filter and split an already materialized precursor Arrow dataset."""

import dataclasses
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
    finalize_dataset,
    load_validation_keys,
    prepare_output,
)
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.window_metadata import (
    validate_arrow_table_isolation_windows,
    validate_isolation_window_completeness,
)

app = typer.Typer(add_completion=False)


@dataclasses.dataclass(frozen=True)
class _Task:
    worker_id: int
    paths: list[Path]
    output_root: Path
    schema: pa.Schema
    validation_keys: set[str]
    filters: Filters
    rows_per_shard: int


def _run_worker(task: _Task) -> dict:
    writers = {
        name: SplitWriter(task.output_root / name, task.schema, task.rows_per_shard, task.worker_id)
        for name in ("train", "validation")
    }
    result = {"rows_in": 0, "drops": {}, "matched": set()}
    for path in task.paths:
        with path.open("rb") as handle:
            reader = ipc.open_stream(handle)
            validate_isolation_window_completeness(set(reader.schema.names), where=str(path))
            for batch in reader:
                validate_arrow_table_isolation_windows(batch, where=str(path))
                table = pa.Table.from_batches([batch])
                result["rows_in"] += table.num_rows
                table, drops = task.filters.apply(table)
                for name, count in drops.items():
                    result["drops"][name] = result["drops"].get(name, 0) + count
                raw_names = table["metadata_raw_name"].to_pylist()
                validation = np.fromiter(
                    (name in task.validation_keys for name in raw_names), dtype=bool, count=table.num_rows
                )
                result["matched"].update(name for name, matched in zip(raw_names, validation, strict=True) if matched)
                writers["validation"].add(table.filter(pa.array(validation)))
                writers["train"].add(table.filter(pa.array(~validation)))
    for writer in writers.values():
        writer.close()
    result["counts"] = {name: writer.rows_written for name, writer in writers.items()}
    result["paths"] = {name: writer.paths for name, writer in writers.items()}
    return result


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
    """Filter materialized shards and route rows by validation raw-file name."""
    if rows_per_shard < 1 or workers < 1:
        raise ValueError("rows_per_shard and workers must be positive.")
    paths = sorted((input_dir / "precursor").glob("data-*.arrow"))
    if not paths:
        raise FileNotFoundError(f"No precursor Arrow shards in {input_dir / 'precursor'}")
    prepare_output(output_dir, ("train", "validation", "test"), overwrite=overwrite)
    configure_logging(output_dir / "split_materialized_hf_dataset.log")
    validation_keys = load_validation_keys(validation_hdf_dir)
    with paths[0].open("rb") as handle:
        schema = ipc.open_stream(handle).schema
    filters = Filters(exclude_etd, min_pif, min_sequence_coverage)
    task_count = min(workers, len(paths))
    tasks = [
        _Task(worker_id, paths[worker_id::task_count], output_dir, schema, validation_keys, filters, rows_per_shard)
        for worker_id in range(task_count)
    ]
    if len(tasks) > 1:
        with multiprocessing.Pool(len(tasks)) as pool:
            results = pool.map(_run_worker, tasks)
    else:
        results = [_run_worker(tasks[0])]

    counts = {name: sum(result["counts"][name] for result in results) for name in ("train", "validation")}
    counts["test"] = 0
    drops = {
        name: sum(result["drops"].get(name, 0) for result in results) for name in ("etd", "pif", "sequence_coverage")
    }
    rows_in = sum(result["rows_in"] for result in results)
    if rows_in != sum(counts.values()) + sum(drops.values()):
        raise RuntimeError("Row conservation failed.")
    matched = set().union(*(result["matched"] for result in results))
    if missing := validation_keys - matched:
        logger.warning("{} validation keys were not found in precursor rows", len(missing))
    part_paths = {name: [path for result in results for path in result["paths"].get(name, [])] for name in counts}
    finalize_dataset(output_dir, schema, part_paths, counts)
    logger.info("input={:,} splits={} dropped={}", rows_in, counts, {k: v for k, v in drops.items() if v} or "none")


@app.command()
def main(  # noqa: PLR0913
    input_dir: Annotated[Path, typer.Option("--input")],
    output_dir: Annotated[Path, typer.Option("--output")],
    validation_hdf_dir: Annotated[Path, typer.Option()],
    rows_per_shard: Annotated[int, typer.Option(min=1)] = 100_000,
    overwrite: Annotated[bool, typer.Option()] = False,  # noqa: FBT002
    exclude_etd: Annotated[bool, typer.Option()] = False,  # noqa: FBT002
    min_pif: Annotated[float | None, typer.Option(min=0.0, max=1.0)] = None,
    min_sequence_coverage: Annotated[float | None, typer.Option(min=0.0, max=1.0)] = None,
    workers: Annotated[int, typer.Option(min=1)] = 1,
) -> None:
    """Filter and split a materialized precursor dataset."""
    split_materialized_hf_dataset(
        input_dir,
        output_dir,
        validation_hdf_dir,
        rows_per_shard=rows_per_shard,
        overwrite=overwrite,
        exclude_etd=exclude_etd,
        min_pif=min_pif,
        min_sequence_coverage=min_sequence_coverage,
        workers=workers,
    )


if __name__ == "__main__":
    app()
