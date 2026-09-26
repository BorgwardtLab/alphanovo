"""Resume a frozen isobaric mapping grid with one fresh process per CPU-bound cell."""

import json
import multiprocessing
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations.cli import _json_digest, _validate_file_identity
from experiments.metaproteomics_explorations.species_contribution import (
    DIRECTORY,
    SCHEMA,
    _check_grid,
    _check_reference_stats,
    _identity,
    _load_plan,
    _query_population,
    _validate_identity,
    map_shard,
)

app = typer.Typer(add_completion=False, help=__doc__)


def _pending_cells(destination: Path, record: dict, queries: pd.DataFrame, cache: dict) -> list[int]:
    digest = _json_digest(record)
    cells = {
        f"{q}_{r}.json": (q, r) for q in range(record["query_shards"]) for r in range(record["reference_partitions"])
    }
    unexpected = {path.name for path in destination.glob("*.json")} - cells.keys()
    if unexpected:
        raise ValueError(f"mapping grid has unexpected cells: {sorted(unexpected)}")
    expected_queries = {
        q: set(queries.iloc[q :: record["query_shards"]]["norm"]) for q in range(record["query_shards"])
    }
    pending = []
    for name, (q, r) in cells.items():
        path = destination / name
        if not path.exists():
            pending.append(q * record["reference_partitions"] + r)
            continue
        manifest = json.loads(path.read_text())
        if (
            manifest["schema"] != SCHEMA
            or manifest["plan_digest"] != digest
            or manifest["query_shard"] != q
            or manifest["reference_partition"] != r
        ):
            raise ValueError(f"{path}: stale or mixed mapping grid cell")
        _validate_identity(manifest["output"], "mapping grid output", cache, path=destination / f"{q}_{r}.parquet")
        table = pd.read_parquet(manifest["output"]["path"], columns=["norm"])
        if table["norm"].duplicated().any() or set(table["norm"]) != expected_queries[q]:
            raise ValueError(f"{path}: mapping grid cell changed the query population")
    return pending


def _map_cell(output_root: Path, shard: int, cpu: int, plan_identity: dict) -> int:
    os.sched_setaffinity(0, {cpu})
    _validate_file_identity(plan_identity, "mapping plan")
    configure_logging()
    logger.info(
        f"Starting grid shard {shard} in process {os.getpid()} "
        f"with logical CPU affinity {sorted(os.sched_getaffinity(0))}"
    )
    map_shard(shard=shard, output_root=output_root)
    return os.getpid()


@app.command()
def run(
    output_root: Path = typer.Option(...),
    workers: int = typer.Option(..., min=1),
) -> None:
    """Resume a mapping grid with one fresh process per allowed logical CPU.

    Parameters
    ----------
    output_root : pathlib.Path
        Experiment root containing a validated frozen mapping plan. No other
        mapping launcher may write to that plan while this command runs.
    workers : int
        Maximum concurrent processes, bounded by the allocation's CPU affinity.
        Valid committed cells are retained; corrupt commits stop execution.
    """
    cpus = sorted(os.sched_getaffinity(0))
    if type(workers) is not int or workers < 1 or workers > len(cpus):
        raise typer.BadParameter(f"workers must be between 1 and {len(cpus)} allowed logical CPUs")
    directory = output_root / DIRECTORY
    cache: dict = {}
    record, inputs = _load_plan(directory, cache)
    plan_identity = _identity(directory / "PLAN.json", cache)
    destination = directory / "partitions" / _json_digest(record)
    configure_logging(destination / "workers.log")
    _validate_identity(inputs["queries"], "query population", cache)
    _validate_identity(inputs["evidence"], "query evidence", cache)
    _check_reference_stats(inputs)
    queries = _query_population(inputs)
    _check_grid(record, len(queries))
    pending = _pending_cells(destination, record, queries, cache)
    total = record["query_shards"] * record["reference_partitions"]
    logger.info(f"Retaining {total - len(pending)}/{total} committed grid cells; {len(pending)} remain")
    if not pending:
        return
    active_cpus = cpus[: min(workers, len(pending))]
    logger.info(f"Mapping with {len(active_cpus)} fresh processes on logical CPUs {active_cpus}")
    cells = iter(pending)
    try:
        with ProcessPoolExecutor(
            max_workers=len(active_cpus),
            mp_context=multiprocessing.get_context("spawn"),
            max_tasks_per_child=1,
        ) as executor:
            active = {}
            for cpu in active_cpus:
                shard = next(cells)
                active[executor.submit(_map_cell, output_root, shard, cpu, plan_identity)] = (shard, cpu)
            while active:
                completed, _ = wait(active, return_when=FIRST_COMPLETED)
                available = []
                for future in completed:
                    shard, cpu = active.pop(future)
                    pid = future.result()
                    q, r = divmod(shard, record["reference_partitions"])
                    logger.info(f"Completed grid cell {q}/{r} on logical CPU {cpu} in process {pid}")
                    available.append(cpu)
                for cpu in available:
                    shard = next(cells, None)
                    if shard is not None:
                        active[executor.submit(_map_cell, output_root, shard, cpu, plan_identity)] = (shard, cpu)
    except BaseException:
        logger.exception("Mapping stopped; committed grid cells are retained for resumption")
        raise
    _validate_file_identity(plan_identity, "mapping plan")
    logger.info(f"Completed all {total} grid cells")


if __name__ == "__main__":
    app()
