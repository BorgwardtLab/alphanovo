"""Reuse exact package-query coverage and scan only a new cohort's uncovered queries."""

import hashlib
import os
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce as reduction
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from experiments.metaproteomics_explorations import package_mapping_shared as shared
from outputs import anchor_mapping_runner as runner

app = typer.Typer(add_completion=False, no_args_is_help=True)
ENGINE = "incremental_shared_package_indices/v1"


def _history(prepared: Path, scan_output: Path, current: dict) -> tuple[dict, dict, dict]:  # noqa: C901 -- independent frozen coverage checks
    preparation_path = prepared / "PREPARATION.json"
    scan_path = scan_output / "SCAN.json"
    work_path = scan_output / "WORK.json"
    previous = runner.read_json(preparation_path)
    scan = runner.read_json(scan_path)
    work = runner.read_json(work_path)
    if any(
        record["scientific_model"] != queries.MODEL or record["policy"] != queries.POLICY
        for record in (previous, scan, work)
    ):
        raise ValueError("Historical scientific model or query policy differs")
    if not previous["complete"] or not all(scan[key] for key in ("complete", "execution_complete", "queries_consumed")):
        raise ValueError("Historical coverage is incomplete")
    preparation_identity = runner.identity(preparation_path)
    # Relocation leaves historical manifests unchanged; authenticate the consumed bytes and metadata.
    if (
        any(scan["preparation"][key] != preparation_identity[key] for key in ("sha256", "size", "mtime_ns"))
        or work["preparation"] != scan["preparation"]
    ):
        raise ValueError("Historical preparation identity differs")
    if hashlib.sha256(runner.compact(work).encode()).hexdigest() != scan["work_sha256"]:
        raise ValueError("Historical scan work identity differs")
    if any(record["references"] != current["references"] for record in (previous, scan, work)):
        raise ValueError("Historical references differ from the new cohort")
    if work["queries"] != previous["files"]["queries.parquet"] or scan["query_coverage"] != work["query_coverage"]:
        raise ValueError("Historical query binding differs")
    runner.check_identity(previous["files"]["queries.parquet"], digest=True)
    if scan_io.query_coverage(Path(previous["files"]["queries.parquet"]["path"])) != scan["query_coverage"]:
        raise ValueError("Historical query census differs")
    if previous["query_counts"] != scan["queries"]:
        raise ValueError("Historical query counts differ")
    if work["producers"] != scan["producers"]:
        raise ValueError("Historical scan producer binding differs")
    expected_producers = scan_io._producers()
    for name, record in expected_producers.items():
        historical = work["producers"][name]
        if (record["sha256"], record["size"]) != (historical["sha256"], historical["size"]):
            raise ValueError(f"Historical matcher/scanner source changed: {name}")
    # Query-generation source may change: reuse is over the frozen explicit query
    # strings, never inferred from peptide identity or a former owner's constraints.
    reduction._check_scan_shards(previous, scan, reduction._scan_grid(previous, scan))
    runner.check_identity(preparation_identity)
    return (
        previous,
        scan,
        {
            "preparation": preparation_identity,
            "scan": runner.identity(scan_path),
            "work": runner.identity(work_path),
            "matching_producers": expected_producers,
        },
    )


def _route_queries(current: dict, previous: dict, output: Path, progress: queries._Progress) -> tuple[dict, dict]:  # noqa: C901 -- explicit bounded scientific stages
    destination = output
    with TemporaryDirectory(prefix="package-query-routing-") as directory:
        output = Path(directory)
        with progress.blocking("partitioning exact query coverage"):
            schema = queries.QUERY_SCHEMA
            paths = []
            for name, preparation in (("current", current), ("previous", previous)):
                path = Path(preparation["files"]["queries.parquet"]["path"])
                selected = output / f".{name}.searchable.parquet"
                files.write_batches(
                    selected,
                    schema,
                    (
                        pa.Table.from_batches([batch]).filter(batch.column("searchable"))
                        for batch in files.scan_batches(path)
                    ),
                )
                ordered = output / f".{name}.ordered.parquet"
                files.external_sort(selected, ordered, ("kind", "value"), memory_bytes=1024**3)
                if name == "previous":
                    ordered = queries.project(
                        ordered,
                        output / ".previous.keys.parquet",
                        {"query_id": "old_id", "kind": "old_kind", "value": "old_value"},
                    )
                paths.append(ordered)
            joined_schema = pa.schema([*schema, ("old_id", pa.int64())])
            joined = files.merge_join(
                queries.relation(paths[0], ("kind", "value")),
                queries.relation(paths[1], ("old_kind", "old_value")),
                ("kind", "value"),
                ("old_kind", "old_value"),
                joined_schema,
                how="left",
                memory_bytes=1024**3,
            )
            files.write_batches(output / ".routed.parquet", joined_schema, joined)

            def delta_batches() -> Iterator[pa.RecordBatch | pa.Table]:
                for batch in files.scan_batches(output / ".routed.parquet"):
                    yield pa.Table.from_batches([batch]).filter(pc.is_null(batch.column("old_id"))).select(schema.names)

            files.sort_relation(
                delta_batches(), schema, ("query_id",), output / "queries.parquet", memory_bytes=1024**3
            )
            route_schema = pa.schema([("old_id", pa.int64()), ("new_id", pa.int64())])

            def route_batches() -> Iterator[pa.RecordBatch | pa.Table]:
                for batch in files.scan_batches(output / ".routed.parquet"):
                    yield (
                        pa.Table.from_batches([batch])
                        .filter(pc.is_valid(batch.column("old_id")))
                        .select(["old_id", "query_id"])
                        .rename_columns(route_schema.names)
                    )

            files.sort_relation(
                route_batches(), route_schema, ("old_id",), output / "routes.parquet", memory_bytes=1024**3
            )
            cached = queries.relation(output / "routes.parquet", ()).rows
            delta = queries.relation(output / "queries.parquet", ()).rows
            if cached + delta != current["query_counts"]["searchable"]:
                raise ValueError("Cached and uncovered domains do not cover all searchable queries")
            maximum = 0
            for batch in files.scan_batches(Path(previous["files"]["queries.parquet"]["path"]), columns=["query_id"]):
                maximum = max(maximum, pc.max(batch.column("query_id")).as_py() or 0)
            route_path = output / "old_to_new.npy"
            routes = np.lib.format.open_memmap(route_path, mode="w+", dtype=np.int64, shape=(maximum + 1,))
            routes[:] = 0
            for batch in files.scan_batches(output / "routes.parquet"):
                routes[batch.column("old_id").to_numpy()] = batch.column("new_id").to_numpy()
            routes.flush()
            del routes
        coverage = scan_io.query_coverage(output / "queries.parquet")
        if coverage["counts"]["searchable"] != delta or coverage["counts"]["unsearchable"]:
            raise ValueError("Uncovered query file has an invalid census")
        for path in output.glob(".*.parquet"):
            path.unlink()
        for name in ("queries.parquet", "routes.parquet", "old_to_new.npy"):
            files._publish(output / name, destination / name)
    output = destination
    route_path = output / "old_to_new.npy"
    return {"queries": runner.identity(output / "queries.parquet"), "query_coverage": coverage}, {
        "cached_queries": cached,
        "uncovered_queries": delta,
        "unsearchable_queries": current["query_counts"]["unsearchable"],
        "all_searchable_queries": current["query_counts"]["searchable"],
        "route": runner.identity(route_path),
        "disjoint_and_complete": True,
        "identity": "Exact kind, value and searchable state under identical reference bytes and matcher producers.",
    }


def _pin_thread(cpus: list[int], counter: count) -> None:
    os.sched_setaffinity(0, {cpus[next(counter)]})


def _assemble_shard(old: dict, delta: dict | None, route_path: Path, output: Path, searchable: int) -> dict:
    old_path = runner.check_identity(old["output"], digest=True)
    routes = np.load(route_path, mmap_mode="r", allow_pickle=False)
    path, marker = scan_io._paths(output, old["reference"], old["partition"])
    path.parent.mkdir(parents=True, exist_ok=True)
    sources = [(old_path, True, old["hit_count"])]
    if delta is not None:
        for field in ("reference", "partition", "bytes", "records", "residues", "chunks"):
            if old[field] != delta[field]:
                raise ValueError(f"Reference partition changed between cached and new scans: {field}")
        sources.append((runner.check_identity(delta["output"], digest=True), False, delta["hit_count"]))
    hits = 0
    reused_hits = 0
    with TemporaryDirectory(prefix="package-composite-hits-") as directory:
        temporary = Path(directory) / path.name
        with pq.ParquetWriter(temporary, scan_io.HIT_SCHEMA, compression="zstd") as writer:
            for source, rebase, expected_count in sources:
                with pq.ParquetFile(source) as parquet:
                    if (
                        not parquet.schema_arrow.equals(scan_io.HIT_SCHEMA)
                        or parquet.metadata.num_rows != expected_count
                    ):
                        raise ValueError(f"Historical or delta shard schema/count changed: {source}")
                    for batch in parquet.iter_batches(batch_size=65536):
                        table = pa.Table.from_batches([batch])
                        if rebase:
                            ids = table["query_id"].to_numpy()
                            if len(ids) and (ids.min() < 1 or ids.max() >= len(routes)):
                                raise ValueError("Historical shard contains an out-of-range query ID")
                            new_ids = routes[ids]
                            keep = new_ids > 0
                            table = table.filter(pa.array(keep))
                            table = table.set_column(
                                table.schema.get_field_index("query_id"),
                                scan_io.HIT_SCHEMA.field("query_id"),
                                pa.array(new_ids[keep], type=pa.int64()),
                            )
                            reused_hits += len(table)
                        writer.write_table(table)
                        hits += len(table)
        files._publish(temporary, path)
    result = {
        **{key: old[key] for key in ("reference", "partition", "bytes", "records", "residues", "chunks")},
        "stage": "complete",
        "scan_mode": "composite",
        "queries_consumed": True,
        "query_visits": old["chunks"] * searchable,
        "hit_count": hits,
        "cached_hit_count": reused_hits,
        "delta_hit_count": hits - reused_hits,
        "output": runner.identity(path),
        "sources": {"cached": old["output"], "delta": delta["output"] if delta else None},
    }
    runner.write_json(marker, {"schema": "package_mapping_composite_partition/v1", "complete": True, "shard": result})
    return result


def _assemble(  # noqa: PLR0913 -- explicit coverage and worker resources
    old: dict, delta: dict, routes: dict, output: Path, topology: dict, searchable: int, progress: queries._Progress
) -> list[dict]:
    work = iter(old["shards"])
    completed = []
    with ThreadPoolExecutor(
        max_workers=topology["workers"], initializer=_pin_thread, initargs=(topology["worker_cpus"], count())
    ) as pool:
        pending = set()

        def submit() -> bool:
            shard = next(work, None)
            if shard is None:
                return False
            key = (shard["reference"], shard["partition"])
            pending.add(
                pool.submit(_assemble_shard, shard, delta.get(key), Path(routes["route"]["path"]), output, searchable)
            )
            return True

        for _ in range(2 * topology["workers"]):
            if not submit():
                break
        while pending:
            ready, pending = wait(pending, timeout=progress.seconds, return_when=FIRST_COMPLETED)
            for future in ready:
                completed.append(future.result())
                submit()
            progress.emit("Assembled {:,}/{:,} reference partitions", len(completed), len(old["shards"]))
    return sorted(completed, key=lambda item: (item["reference"], item["partition"]))


@app.command()
def run(  # noqa: PLR0913 -- explicit cohort inputs and allocated resources
    prepared: Path = typer.Option(...),
    previous_prepared: Path = typer.Option(...),
    previous_scan: Path = typer.Option(...),
    output: Path = typer.Option(...),
    workers: int = typer.Option(..., min=1),
    progress_seconds: float = typer.Option(60.0, min=1.0),
) -> None:
    """Map every new owner through certified cached or newly scanned query coverage.

    Parameters
    ----------
    prepared, previous_prepared : Path
        New and historical complete package query-preparation directories.
    previous_scan : Path
        Complete historical scan whose matcher sources and references are unchanged.
    output : Path
        Fresh composite scan directory. Historical inputs are never modified.
    workers : int
        Allocated CPU-pinned workers for shared-index scanning and shard assembly.
    progress_seconds : float
        Minimum interval between aggregate stage progress reports.
    """
    started = time.monotonic()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    configure_logging(output / "incremental.log")
    progress = queries._Progress(progress_seconds)
    topology = scan_io._topology(workers)
    topology.update(
        start_method="isolated-forkserver",
        query_sharing="read-only native indices inherited from one clean forkserver",
        matcher_indices="compiled once for uncovered queries; exact cached witnesses rebased separately",
    )
    current = runner.read_json(prepared / "PREPARATION.json")
    with progress.blocking("validating historical exact-query coverage"):
        previous, old_scan, history = _history(previous_prepared, previous_scan, current)
        full_work, _ = shared._work(prepared, old_scan["partitions"], old_scan["chunk_residues"], progress_seconds)
        delta_inputs, route = _route_queries(current, previous, output, progress)
    certificate = {
        "schema": "package_mapping_query_reuse/v1",
        "complete": True,
        "scientific_model": queries.MODEL,
        "policy": queries.POLICY,
        "preparation": full_work["preparation"],
        "history": history,
        "references": current["references"],
        "coverage": route,
        "delta": delta_inputs,
        "producer": runner.identity(__file__),
    }
    runner.write_json(output / "COVERAGE.json", certificate)
    logger.info(
        "Certified {:,} reusable and {:,} uncovered searchable queries",
        route["cached_queries"],
        route["uncovered_queries"],
    )
    delta_completed = {}
    execution = None
    if route["uncovered_queries"]:
        delta_output = output / "delta"
        delta_output.mkdir()
        work = {**full_work, **delta_inputs, "query_scope": "uncovered exact queries; not a complete owner preparation"}
        scan_io._bind_plan(delta_output, work)
        digest = hashlib.sha256(runner.compact(work).encode()).hexdigest()
        pending = [
            (reference, partition)
            for reference in scan_io.REFERENCES
            for partition in range(work["partition_counts"][reference])
        ]
        execution = shared._execute(
            delta_output,
            {**work, "work_sha256": digest, "output": str(delta_output), "progress_seconds": progress_seconds},
            topology,
            pending,
        )
        delta_completed = shared._completed(delta_output, digest, work["partition_counts"], route["uncovered_queries"])
        if set(delta_completed) != set(pending):
            raise ValueError("Uncovered queries did not complete every reference partition")
    with progress.blocking("rebasing historical witnesses and assembling disjoint coverage"):
        shards = _assemble(
            old_scan, delta_completed, route, output, topology, current["query_counts"]["searchable"], progress
        )
    record = {
        "schema": "package_mapping_scan/v1",
        "engine": ENGINE,
        "scan_mode": "composite",
        "scientific_model": queries.MODEL,
        "policy": queries.POLICY,
        "preparation": full_work["preparation"],
        "references": current["references"],
        "scanned_references": list(scan_io.REFERENCES),
        "producers": {**full_work["producers"], "incremental": runner.identity(__file__)},
        "complete": True,
        "execution_complete": True,
        "queries_consumed": True,
        "query_coverage": full_work["query_coverage"],
        "queries": current["query_counts"],
        "partitions": old_scan["partitions"],
        "selected_partitions": list(range(old_scan["partitions"])),
        "partition_counts": full_work["partition_counts"],
        "chunk_residues": old_scan["chunk_residues"],
        "shards": shards,
        "coverage_certificate": runner.identity(output / "COVERAGE.json"),
        "delta_execution": execution,
        "cpu": topology,
        "elapsed_seconds": time.monotonic() - started,
        "query_visits_scope": "Logical full-query coverage assembled from disjoint certified cached and delta domains; not a new full-query execution.",
    }
    reduction._check_scan_shards(current, record, reduction._scan_grid(current, record))
    for identity in (
        full_work["preparation"],
        current["files"]["queries.parquet"],
        route["route"],
        delta_inputs["queries"],
        history["preparation"],
        history["scan"],
        history["work"],
        *history["matching_producers"].values(),
        *current["references"].values(),
    ):
        runner.check_identity(identity)
    runner.write_json(output / "SCAN.json", record)
    logger.info(
        "Published complete composite coverage for {:,} queries across {:,} partitions",
        current["query_counts"]["searchable"],
        len(shards),
    )


if __name__ == "__main__":
    app()
