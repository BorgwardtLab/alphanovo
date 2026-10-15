"""Map complete query populations with one immutable index shared by bounded workers."""

import fcntl
import hashlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import ahocorasick
from loguru import logger

from alphanovo.utils import prepared_bag_mapping, prepared_sequence_mapping
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from outputs import anchor_mapping_runner as runner

ENGINE = "shared_package_indices/v1"
_CONFIG_ENV = "ALPHANOVO_SHARED_MAPPING_CONFIG"


def _work(prepared: Path, partitions: int, chunk_residues: int, progress_seconds: float) -> tuple[dict, float]:
    work, query_seconds = scan_io._bound_work(prepared, partitions, chunk_residues, 250000, progress_seconds)
    del work["query_batch_size"]
    work["engine"] = ENGINE
    paths = {
        "shared_scanner": Path(__file__),
        "prepared_sequences": Path(prepared_sequence_mapping.__file__),
        "prepared_bags": Path(prepared_bag_mapping.__file__),
        "native_automaton": Path(ahocorasick.__file__),
    }
    for name in ("state", "preload", "worker"):
        paths[f"shared_{name}"] = Path(__file__).with_name(f"package_mapping_shared_{name}.py")
    work["producers"].update({name: runner.identity(path) for name, path in paths.items()})
    return work, query_seconds


def _execute(output: Path, work: dict, topology: dict, pending: list[tuple[str, int]]) -> dict:
    execution = output / "executions" / str(time.time_ns())
    execution.mkdir(parents=True)
    config = execution / "CONFIG.json"
    runner.write_json(config, {"work": work, "topology": topology, "pending": pending})
    environment = os.environ.copy()
    environment.update(
        {
            _CONFIG_ENV: str(config),
            "PYTHONDONTWRITEBYTECODE": "1",
            "JE_ARROW_MALLOC_CONF": "background_thread:false",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "POLARS_MAX_THREADS": "1",
        }
    )
    command = [
        sys.executable,
        "-m",
        "experiments.metaproteomics_explorations.package_mapping_shared_worker",
        str(config),
    ]
    logger.info("Building shared query indices and starting {} pinned workers", topology["workers"])
    process = subprocess.Popen(command, env=environment, start_new_session=True)  # noqa: S603
    try:
        returncode = process.wait()
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
    result = runner.read_json(execution / "RESULT.json")
    index = runner.read_json(execution / "INDEX.json")
    if not result["complete"] or result["completed_partitions"] != len(pending):
        raise ValueError("Shared worker execution did not complete its declared partitions")
    owners = {value["index_owner_pid"] for value in result["workers"].values()}
    if owners != {index["owner_pid"]}:
        raise ValueError("Workers did not all use the one declared shared index")
    return {"result": runner.identity(execution / "RESULT.json"), "index": runner.identity(execution / "INDEX.json")}


def _completed(output: Path, digest: str, counts: dict[str, int], searchable: int) -> dict:
    completed = scan_io._completed(output, digest, counts, searchable)
    checked = {}
    for shard in completed.values():
        identity = shard["shared_index"]
        path = identity["path"]
        if path not in checked:
            runner.check_identity(identity, digest=True)
            index = runner.read_json(path)
            if (
                index["complete"] is not True
                or index["work_sha256"] != digest
                or index["sequence_queries"] + index["bag_queries"] != searchable
            ):
                raise ValueError("Shared index does not certify this scan's complete query population")
            checked[path] = (identity, index)
        previous, index = checked[path]
        if identity != previous or shard["index_owner_pid"] != index["owner_pid"]:
            raise ValueError("Partition belongs to a different shared index")
    return completed


def scan(  # noqa: PLR0913 -- explicit input and resource controls
    prepared: Path,
    output: Path,
    workers: int,
    partitions: int = 2560,
    chunk_residues: int = 67108864,
    progress_seconds: float = 60.0,
    selected_partitions: list[int] | None = None,
) -> dict:
    """Scan all reference records with query indices compiled once per allocation.

    Parameters
    ----------
    prepared : Path
        Complete preparation directory or its PREPARATION.json.
    output : Path
        Dedicated scan directory. Compatible completed partitions are reusable.
    workers : int
        CPU-pinned worker processes within the current logical CPU allocation.
    partitions : int, default 2560
        Maximum byte partitions per reference, preserving whole protein records.
    chunk_residues : int, default 67108864
        Per-worker reference residue budget; oversized proteins remain indivisible.
    progress_seconds : float, default 60
        Minimum interval for aggregate progress reports.
    selected_partitions : list[int] or None, optional
        A subset creates an explicitly incomplete probe, never a complete mapping.

    Returns
    -------
    dict
        Published SCAN.json, using the existing all-hit reduction contract.

    Notes
    -----
    A fresh coordinator owns a clean single-threaded forkserver. Only that server
    builds indices; workers inherit native automata and immutable numeric buffers
    through copy-on-write mappings, not pickle or per-worker reconstruction. The
    caller can already have native threads. Source identities distinguish this
    execution engine from earlier batched scans without altering historical files.
    ``query_visits`` records logical query/chunk coverage, not index traversal work.
    """
    started = time.monotonic()
    if min(workers, partitions, chunk_residues, progress_seconds) <= 0:
        raise ValueError("Workers, partitions, chunk size and progress interval must be positive")
    selected = list(range(partitions)) if selected_partitions is None else sorted(selected_partitions)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(type(value) is not int or not 0 <= value < partitions for value in selected)
    ):
        raise ValueError("Selected partitions must be nonempty, unique indices in the full partition grid")
    topology = scan_io._topology(workers)
    topology.update(
        {
            "start_method": "isolated-forkserver",
            "query_sharing": "read-only native indices inherited from one clean forkserver",
            "matcher_indices": "compiled once per allocation; never reconstructed by workers",
        }
    )
    work, query_seconds = _work(prepared, partitions, chunk_residues, progress_seconds)
    coverage, counts = work["query_coverage"], work["partition_counts"]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".scan.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another scan owns {output}") from error
        scan_io._bind_plan(output, work)
        digest = hashlib.sha256(runner.compact(work).encode()).hexdigest()
        completed = _completed(output, digest, counts, coverage["counts"]["searchable"])
        full_grid = {
            (reference, partition) for reference in scan_io.REFERENCES for partition in range(counts[reference])
        }
        requested = {key for key in full_grid if key[1] in selected}
        if not requested:
            raise ValueError("Selected partitions do not intersect any reference partition grid")
        pending = sorted(requested - completed.keys(), key=lambda key: (scan_io.REFERENCES.index(key[0]), key[1]))
        resumed = len(completed)
        execution = None

        def publish(*, finished: bool) -> dict:
            shards = [completed[key] for key in sorted(completed)]
            result = {
                "schema": "package_mapping_scan/v1",
                "engine": ENGINE,
                "scientific_model": work["scientific_model"],
                "policy": work["policy"],
                "preparation": work["preparation"],
                "references": work["references"],
                "scanned_references": list(scan_io.REFERENCES),
                "producers": work["producers"],
                "work_sha256": digest,
                "complete": finished and requested == full_grid and set(completed) == full_grid,
                "execution_complete": finished and requested <= completed.keys(),
                "queries_consumed": finished and requested <= completed.keys(),
                "query_coverage": coverage,
                "queries": coverage["counts"],
                "partitions": partitions,
                "selected_partitions": selected,
                "probe": requested != full_grid,
                "partition_counts": counts,
                "chunk_residues": chunk_residues,
                "workers": workers,
                "cpu": topology,
                "resumed_partitions": resumed,
                "shards": shards,
                "elapsed_seconds": time.monotonic() - started,
                "query_load_seconds": query_seconds,
                "shared_execution": execution,
                "shared_indices": list(
                    {shard["shared_index"]["path"]: shard["shared_index"] for shard in shards}.values()
                ),
                "query_visits_scope": "Logical query/reference-chunk coverage; not individual query traversals.",
                "peak_rss_kib": max((shard["peak_rss_kib"] for shard in shards), default=0),
                "peak_rss_scope": "Largest worker lifetime RSS, including shared pages; not an allocation peak.",
            }
            runner.write_json(output / "SCAN.json", result)
            return result

        publish(finished=False)
        try:
            if pending:
                execution = _execute(
                    output,
                    {**work, "work_sha256": digest, "output": str(output), "progress_seconds": progress_seconds},
                    topology,
                    pending,
                )
                completed = _completed(output, digest, counts, coverage["counts"]["searchable"])
            for record in (
                work["preparation"],
                work["queries"],
                *work["references"].values(),
                *work["producers"].values(),
            ):
                runner.check_identity(record)
            return publish(finished=True)
        except BaseException:
            publish(finished=False)
            raise
