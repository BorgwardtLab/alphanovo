"""Bounded, resumable all-hit scans using the public package matchers."""

import fcntl
import hashlib
import json
import multiprocessing
import os
import queue
import resource
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import suppress
from itertools import islice
from multiprocessing.queues import Queue
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from loguru import logger

from alphanovo.utils import anchor_bag_matcher, fasta_mapping, peptides
from alphanovo.utils.anchor_bag_matcher import anchor_bag_search
from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import isobaric_taxonomy
from experiments.metaproteomics_explorations.isobaric_taxonomy import _read_fasta_partition, _uniref_taxid
from experiments.metaproteomics_explorations.package_mapping_queries import MODEL, POLICY, QUERY_SCHEMA
from outputs import anchor_mapping_runner as runner

REFERENCES = ("uniref100", "uhgp90", "human", "crap")
HIT_SCHEMA = pa.schema(
    [
        pa.field("query_id", pa.int64(), nullable=False),
        pa.field("protein_id", pa.string(), nullable=False),
        pa.field("record_id", pa.string(), nullable=False),
        pa.field("header", pa.string(), nullable=False),
        pa.field("taxid", pa.int64()),
    ]
)
_ROW_BATCH = 65_536
_QUERIES: Path
_WORK: dict
_PROGRESS: Queue


def _query_batches(path: Path, *, kind: str | None = None, searchable_only: bool = False) -> Iterator[pa.RecordBatch]:
    previous = 0
    with pq.ParquetFile(path) as parquet:
        if not parquet.schema_arrow.equals(QUERY_SCHEMA):
            raise ValueError("Prepared queries must use the typed query schema")
        for batch in parquet.iter_batches(batch_size=_ROW_BATCH, use_threads=False):
            ids, kinds, values, searchable = (batch.column(name) for name in QUERY_SCHEMA.names)
            if not len(batch):
                continue
            if (
                ids.null_count
                or ids[0].as_py() <= previous
                or pc.any(pc.less_equal(ids.slice(1), ids.slice(0, len(ids) - 1))).as_py()
            ):
                raise ValueError("Prepared query IDs must be positive, unique and increasing")
            previous = ids[-1].as_py()
            invalid = pc.invert(pc.is_in(kinds, value_set=pa.array(["sequence", "bag"])))
            invalid = pc.or_(invalid, pc.equal(values, ""))
            invalid = pc.or_(invalid, pc.and_(pc.equal(kinds, "sequence"), pc.invert(searchable)))
            invalid = pc.or_(invalid, pc.or_(pc.is_null(values), pc.is_null(searchable)))
            invalid = pc.fill_null(invalid, True)  # noqa: FBT003 -- NULL fields are invalid
            if pc.any(invalid).as_py():
                invalid_id = ids[pc.indices_nonzero(invalid)[0].as_py()].as_py()
                raise ValueError(f"Invalid prepared query {invalid_id}")
            selected = batch
            if kind is not None:
                selected = selected.filter(pc.equal(kinds, kind))
            if searchable_only:
                selected = selected.filter(selected.column("searchable"))
            yield selected


def query_rows(path: Path, *, kind: str | None = None, searchable_only: bool = False) -> Iterator[tuple]:
    """Read canonical prepared query rows in their declared identifier order."""
    for batch in _query_batches(path, kind=kind, searchable_only=searchable_only):
        yield from zip(*(batch.column(name).to_pylist() for name in QUERY_SCHEMA.names), strict=True)


def _query_rows(path: Path, *, progress_seconds: float = 60.0) -> dict:
    counts = dict.fromkeys(("total", "searchable", "unsearchable", "sequence", "bag"), 0)
    digest = hashlib.sha256()
    started = last_progress = time.monotonic()
    for batch in _query_batches(path):
        ids, kinds, values, searchable = (batch.column(name) for name in QUERY_SCHEMA.names)
        escaping = pc.match_substring_regex(values, pattern=r"[^\x20-\x21\x23-\x5b\x5d-\x7e]")
        if pc.any(escaping).as_py():
            for query_id, kind, value, flag in zip(
                *(batch.column(name).to_pylist() for name in QUERY_SCHEMA.names), strict=True
            ):
                digest.update(
                    json.dumps([query_id, kind, value, int(flag)], ensure_ascii=True, separators=(",", ":")).encode()
                )
                digest.update(b"\n")
        else:
            encoded = pc.binary_join_element_wise(
                "[",
                pc.cast(ids, pa.string()),
                ',"',
                kinds,
                '","',
                values,
                '",',
                pc.cast(pc.cast(searchable, pa.int8()), pa.string()),
                "]\n",
                "",
            )
            digest.update(encoded.buffers()[2])
        counts["total"] += len(batch)
        searchable_count = pc.sum(pc.cast(searchable, pa.int64())).as_py()
        counts["searchable"] += searchable_count
        counts["unsearchable"] += len(batch) - searchable_count
        for kind in ("sequence", "bag"):
            counts[kind] += pc.sum(pc.cast(pc.equal(kinds, kind), pa.int64())).as_py()
        now = time.monotonic()
        if now - last_progress >= progress_seconds:
            logger.info(
                "package scan stage=checking_queries queries={} elapsed={:.1f}s rate={:.0f}queries/s",
                counts["total"],
                now - started,
                counts["total"] / max(now - started, 1e-9),
            )
            last_progress = now
    return {"sha256": digest.hexdigest(), "counts": counts}


def query_coverage(path: Path) -> dict:
    """Fingerprint every row of a typed, identifier-ordered query Parquet file."""
    return _query_rows(path)


def _batches(kind: str, size: int) -> Iterator[dict[str, int]]:
    rows = query_rows(_QUERIES, kind=kind, searchable_only=True)
    while batch := {value: query_id for query_id, _, value, _ in islice(rows, size)}:
        yield batch


def _chunks(path: Path, reference: str, partition: int, partitions: int, limit: int) -> Iterator:
    fasta = {}
    headers = {}
    residues = 0
    for ordinal, (header, sequence) in enumerate(_read_fasta_partition(path, partition, partitions)):
        if not header.split():
            raise ValueError(f"Empty FASTA identifier in {path}, partition {partition}, record {ordinal}")
        if fasta and residues + len(sequence) > limit:
            yield fasta, headers, residues
            fasta, headers, residues = {}, {}, 0
        record_id = f"{reference}/{partition}/{ordinal}"
        fasta[record_id] = sequence
        headers[record_id] = header
        residues += len(sequence)
        # One oversized protein is kept intact; splitting it would lose boundary hits.
        if residues >= limit:
            yield fasta, headers, residues
            fasta, headers, residues = {}, {}, 0
    if fasta:
        yield fasta, headers, residues


def _producers() -> dict:
    return {
        name: runner.identity(path)
        for name, path in {
            "scanner": __file__,
            "fasta_mapping": fasta_mapping.__file__,
            "anchor_bag_matcher": anchor_bag_matcher.__file__,
            "peptides": peptides.__file__,
            "isobaric_taxonomy": isobaric_taxonomy.__file__,
            "anchor_mapping_runner": runner.__file__,
            "file_relations": files.__file__,
        }.items()
    }


def _topology(workers: int) -> dict:
    allowed = sorted(os.sched_getaffinity(0))
    if workers > len(allowed):
        raise ValueError(f"Requested {workers} workers but affinity allows only {len(allowed)} logical CPUs")
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation and workers > int(allocation):
        raise ValueError(f"Requested {workers} workers exceeds SLURM_CPUS_PER_TASK={allocation}")
    topology = []
    for cpu in allowed:
        entry: dict[str, int | str | None] = {"cpu": cpu}
        for label, filename in (
            ("package", "physical_package_id"),
            ("core", "core_id"),
            ("thread_siblings", "thread_siblings_list"),
        ):
            path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/{filename}")
            entry[label] = path.read_text().strip() if path.exists() else None
        topology.append(entry)
    cores = {}
    for entry in topology:
        key = (entry["package"], entry["core"]) if entry["core"] is not None else (None, entry["cpu"])
        entry["smt_rank_in_allocation"] = cores.get(key, 0)
        cores[key] = entry["smt_rank_in_allocation"] + 1
    placement = sorted(topology, key=lambda entry: (entry["smt_rank_in_allocation"], entry["cpu"]))[:workers]
    return {
        "allowed_logical_cpus": allowed,
        "topology": topology,
        "worker_cpus": [entry["cpu"] for entry in placement],
        "workers": workers,
        "start_method": "spawn",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus_per_task": allocation,
        "query_sharing": "immutable typed Parquet batches; bounded worker dictionaries",
        "matcher_indices": "public matchers rebuild per-call indices for every chunk/query batch",
    }


def _initialize_worker(cpus: tuple[int, ...], counter: Synchronized, progress: Queue, work: dict) -> None:
    global _QUERIES, _PROGRESS, _WORK  # noqa: PLW0603 -- process-local worker state
    with counter.get_lock():
        cpu = cpus[counter.value]
        counter.value += 1
    for task in Path("/proc/self/task").iterdir():
        with suppress(ProcessLookupError):
            os.sched_setaffinity(int(task.name), {cpu})
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    # Progress is advisory. A worker must never wait for its queue feeder at exit.
    progress.cancel_join_thread()
    _PROGRESS, _WORK = progress, work
    _QUERIES = runner.check_identity(work["queries"])
    _WORK["query_mmap_bytes"] = 0


def _paths(output: Path, reference: str, partition: int) -> tuple[Path, Path]:
    directory = output / "parts" / reference
    return directory / f"{partition:06d}.parquet", directory / f"{partition:06d}.complete.json"


def _match_chunk(
    reference: str,
    fasta: dict[str, str],
    headers: dict[str, str],
    state: dict,
    progress: Callable[[str], None],
) -> Iterator[dict]:
    taxids = {}
    consumed = 0
    for kind in ("sequence", "bag"):
        for batch in _batches(kind, _WORK["query_batch_size"]):
            progress(kind)
            if kind == "sequence":
                matches = peptide_search(batch.keys(), fasta, normalizer=normalize_peptide_sequence)
            else:
                matches = anchor_bag_search(
                    batch.keys(),
                    fasta,
                    normalizer=normalize_peptide_sequence,
                    find_any=False,
                    expand_mass_equivalents=False,
                )
            hits = matches[1]
            del matches
            for value, record_ids in hits.items():
                for record_id in record_ids:
                    header = headers[record_id]
                    if reference == "uniref100" and record_id not in taxids:
                        taxids[record_id] = _uniref_taxid(header)
                    state["hit_count"] += 1
                    yield {
                        "query_id": batch[value],
                        "protein_id": header.split(maxsplit=1)[0],
                        "record_id": record_id,
                        "header": header,
                        "taxid": taxids.get(record_id),
                    }
            del hits
            consumed += len(batch)
            state["query_calls"] += 1
            state["query_visits"] += len(batch)
            progress(kind)
    if consumed != _WORK["query_coverage"]["counts"]["searchable"]:
        raise RuntimeError(f"Incomplete query coverage in {reference}/{state['partition']}")


def _scan_partition(task: tuple[str, int]) -> dict:
    reference, partition = task
    started = time.monotonic()
    cpu_started = time.process_time()
    source = _WORK["references"][reference]
    path = runner.check_identity(source)
    partition_count = _WORK["partition_counts"][reference]
    destination, marker = _paths(Path(_WORK["output"]), reference, partition)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = TemporaryDirectory(prefix="package-hit-partition-")
    temporary = Path(temporary_root.name) / destination.name
    state = {
        "reference": reference,
        "partition": partition,
        "stage": "reading",
        "records": 0,
        "residues": 0,
        "chunks": 0,
        "hit_count": 0,
        "query_calls": 0,
        "query_visits": 0,
        "pid": os.getpid(),
        "cpu": next(iter(os.sched_getaffinity(0))),
        "query_mmap_bytes": _WORK["query_mmap_bytes"],
    }
    last_progress = -float("inf")

    def progress(stage: str) -> None:
        nonlocal last_progress
        state["stage"] = stage
        now = time.monotonic()
        if now - last_progress >= _WORK["progress_seconds"]:
            with suppress(queue.Full):
                _PROGRESS.put_nowait(dict(state))
            last_progress = now

    progress("reading")
    try:
        with pq.ParquetWriter(temporary, HIT_SCHEMA, compression="zstd") as writer:
            rows = []
            for fasta, headers, residues in _chunks(
                path, reference, partition, partition_count, _WORK["chunk_residues"]
            ):
                for row in _match_chunk(reference, fasta, headers, state, progress):
                    rows.append(row)
                    if len(rows) >= _ROW_BATCH:
                        writer.write_table(pa.Table.from_pylist(rows, schema=HIT_SCHEMA))
                        rows.clear()
                state["records"] += len(fasta)
                state["residues"] += residues
                state["chunks"] += 1
                progress("reading")
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=HIT_SCHEMA))
        runner.check_identity(source)
        files._publish(temporary, destination)
    finally:
        temporary_root.cleanup()
    shard = {
        **state,
        "stage": "complete",
        "output": runner.identity(destination),
        "bytes": source["size"] * (partition + 1) // partition_count - source["size"] * partition // partition_count,
        "queries_consumed": True,
        "elapsed_seconds": time.monotonic() - started,
        "cpu_seconds": time.process_time() - cpu_started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    runner.write_json(
        marker,
        {
            "schema": "package_mapping_partition/v1",
            "complete": True,
            "work_sha256": _WORK["work_sha256"],
            "queries_consumed": True,
            "shard": shard,
        },
    )
    return shard


def _completed(output: Path, work_sha256: str, partition_counts: dict[str, int], searchable: int) -> dict:
    completed = {}
    for path in sorted((output / "parts").glob("**/*.complete.json")):
        record = runner.read_json(path)
        if (
            record.get("schema") != "package_mapping_partition/v1"
            or record.get("complete") is not True
            or record.get("queries_consumed") is not True
            or record.get("work_sha256") != work_sha256
        ):
            raise ValueError(f"Incompatible or incomplete partition completion: {path}")
        shard = record["shard"]
        key = (shard["reference"], shard["partition"])
        if key[0] not in REFERENCES or not isinstance(key[1], int) or not 0 <= key[1] < partition_counts[key[0]]:
            raise ValueError(f"Completion outside the reference partition grid: {path}")
        expected, expected_marker = _paths(output, *key)
        if path != expected_marker or key in completed or shard.get("queries_consumed") is not True:
            raise ValueError(f"Invalid duplicate or misplaced partition completion: {path}")
        if shard["query_visits"] != shard["chunks"] * searchable:
            raise ValueError(f"Partition completion did not consume every searchable query: {path}")
        if Path(shard["output"]["path"]) != expected.resolve():
            raise ValueError(f"Partition output path changed: {path}")
        runner.check_identity(shard["output"], digest=True)
        with pq.ParquetFile(expected) as parquet:
            if not parquet.schema_arrow.equals(HIT_SCHEMA) or parquet.metadata.num_rows != shard["hit_count"]:
                raise ValueError(f"Partition Parquet schema or row count changed: {expected}")
        completed[key] = shard
    return completed


def _log_progress(started: float, completed: dict, active: dict, expected: int, initial_residues: int) -> None:
    elapsed = time.monotonic() - started
    snapshots = [*completed.values(), *(value for key, value in active.items() if key not in completed)]
    residues = sum(value["residues"] for value in snapshots)
    hits = sum(value["hit_count"] for value in snapshots)
    references = ",".join(sorted({value["reference"] for value in active.values()})) or "none"
    idle_stage = "complete" if len(completed) == expected else "initializing"
    stages = ",".join(sorted({value["stage"] for value in active.values()})) or idle_stage
    logger.info(
        "package scan stage={} references={} partitions={}/{} records={} residues={} hits={} "
        "elapsed={:.1f}s rate={:.0f}residues/s",
        stages,
        references,
        len(completed),
        expected,
        sum(value["records"] for value in snapshots),
        residues,
        hits,
        elapsed,
        max(0, residues - initial_residues) / max(elapsed, 1e-9),
    )


def _read_progress(progress: Queue, completed: dict, active: dict) -> None:
    while True:
        try:
            event = progress.get_nowait()
        except queue.Empty:
            return
        key = (event["reference"], event["partition"])
        if key not in completed:
            active[key] = event


def _execute(pending: list[tuple[str, int]], work: dict, topology: dict, completed: dict) -> None:
    context = multiprocessing.get_context("spawn")
    counter = context.Value("i", 0)
    progress = context.Queue(maxsize=max(16, 4 * topology["workers"]))
    cpus = tuple(topology["worker_cpus"])
    active = {}
    initial_residues = sum(shard["residues"] for shard in completed.values())
    started = time.monotonic()
    next_log = started + work["progress_seconds"]
    iterator = iter(pending)
    try:
        with ProcessPoolExecutor(
            max_workers=topology["workers"],
            mp_context=context,
            initializer=_initialize_worker,
            initargs=(cpus, counter, progress, work),
        ) as executor:
            futures = {}

            def submit() -> None:
                for task in islice(iterator, max(0, 2 * topology["workers"] - len(futures))):
                    futures[executor.submit(_scan_partition, task)] = task

            submit()
            while futures:
                done, _ = wait(
                    futures, timeout=max(0, min(1.0, next_log - time.monotonic())), return_when=FIRST_COMPLETED
                )
                _read_progress(progress, completed, active)
                for future in done:
                    key = futures.pop(future)
                    completed[key] = future.result()
                    active.pop(key, None)
                submit()
                if time.monotonic() >= next_log:
                    _log_progress(
                        started,
                        completed,
                        active,
                        len(pending) + work["resumed_partitions"],
                        initial_residues,
                    )
                    next_log = time.monotonic() + work["progress_seconds"]
            _log_progress(started, completed, active, len(pending) + work["resumed_partitions"], initial_residues)
    finally:
        progress.close()
        progress.join_thread()


def _bound_work(
    prepared: Path, partitions: int, chunk_residues: int, query_batch_size: int, progress_seconds: float
) -> tuple[dict, float]:
    prepared = Path(prepared).resolve()
    prepared = prepared / "PREPARATION.json" if prepared.is_dir() else prepared
    preparation = runner.read_json(prepared)
    if (
        preparation.get("schema") != "package_mapping_preparation/v1"
        or preparation.get("complete") is not True
        or preparation.get("scientific_model") != MODEL
        or preparation.get("policy") != POLICY
    ):
        raise ValueError("Scan requires a complete preparation with the package scientific model and policy")
    query_path = runner.check_identity(preparation["files"]["queries.parquet"], digest=True)
    references = preparation["references"]
    for reference in REFERENCES:
        path = runner.check_identity(references[reference])
        if path.suffix.lower() in {".gz", ".bz2", ".xz", ".zst"}:
            raise ValueError(f"Byte partition scanning requires an uncompressed FASTA: {path}")
    query_load_started = time.monotonic()
    coverage = _query_rows(query_path, progress_seconds=progress_seconds)
    query_load_seconds = time.monotonic() - query_load_started
    if coverage["counts"] != preparation["query_counts"]:
        raise ValueError("Prepared query population counts changed")
    partition_counts = {
        reference: min(partitions, max(1, (references[reference]["size"] + chunk_residues - 1) // chunk_residues))
        for reference in REFERENCES
    }
    return {
        "schema": "package_mapping_work/v1",
        "scientific_model": MODEL,
        "policy": POLICY,
        "preparation": runner.identity(prepared),
        "queries": preparation["files"]["queries.parquet"],
        "references": references,
        "producers": _producers(),
        "partitions": partitions,
        "chunk_residues": chunk_residues,
        "query_batch_size": query_batch_size,
        "query_coverage": coverage,
        "partition_counts": partition_counts,
    }, query_load_seconds


def _bind_plan(output: Path, work: dict) -> None:
    plan = output / "WORK.json"
    if plan.exists():
        if runner.read_json(plan) != work:
            raise ValueError("Existing scan work has incompatible preparation/reference/query/policy/producer identity")
    else:
        if any(path.name != ".scan.lock" for path in output.iterdir()):
            raise ValueError("Refusing to reuse scan outputs without a bound WORK.json")
        runner.write_json(plan, work)


def scan(  # noqa: PLR0913
    prepared: Path,
    output: Path,
    workers: int,
    partitions: int = 2560,
    chunk_residues: int = 16777216,
    query_batch_size: int = 250000,
    progress_seconds: float = 60.0,
    selected_partitions: list[int] | None = None,
) -> dict:
    """Scan every prepared searchable query against complete reference records.

    Parameters
    ----------
    prepared : pathlib.Path
        Preparation directory or PREPARATION.json path.
    output : pathlib.Path
        Dedicated scan directory, also used for identity-checked resume.
    workers : int
        Bounded process count, each pinned to one allowed logical CPU.
    partitions : int, default 2560
        Maximum byte partitions per reference. Small references use only
        ceil(reference bytes / chunk_residues), with at least one partition.
    chunk_residues : int, default 16777216
        Residue limit per dictionary, except for an indivisible larger record.
    query_batch_size : int, default 250000
        Maximum queries materialized per worker and public matcher call.
    progress_seconds : float, default 60
        Parent log and worker progress interval in seconds.
    selected_partitions : list[int] or None, optional
        Selected indices intersect each reference grid. A proper subset is a probe
        and cannot publish complete coverage, even when older shards also exist.

    Returns
    -------
    dict
        Published SCAN.json. Complete coverage requires every reference partition
        and all searchable queries, plus explicit classification of unsearchable
        prepared queries. A standalone Parquet file never proves completion.

    Notes
    -----
    Spawn avoids forking imported native-library threads. Workers read bounded
    query batches from the same immutable Parquet file. Public APIs
    build their own per-call indices. Matcher results retain every protein hit.
    Only logs are periodic; partition records and the final manifest certify work.
    """
    started = time.monotonic()
    cpu_started = time.process_time()
    if min(workers, partitions, chunk_residues, query_batch_size, progress_seconds) <= 0:
        raise ValueError("Workers, partitions, chunk size, query batch size and progress interval must be positive")
    selected = list(range(partitions)) if selected_partitions is None else sorted(selected_partitions)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(not isinstance(partition, int) or not 0 <= partition < partitions for partition in selected)
    ):
        raise ValueError("Selected partitions must be nonempty, unique indices in the full partition grid")
    topology = _topology(workers)
    work, query_load_seconds = _bound_work(prepared, partitions, chunk_residues, query_batch_size, progress_seconds)
    coverage, partition_counts = work["query_coverage"], work["partition_counts"]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".scan.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another scan owns {output}") from error
        _bind_plan(output, work)
        work_sha256 = hashlib.sha256(runner.compact(work).encode()).hexdigest()
        completed = _completed(output, work_sha256, partition_counts, coverage["counts"]["searchable"])
        full_grid = {
            (reference, partition) for reference in REFERENCES for partition in range(partition_counts[reference])
        }
        requested = {key for key in full_grid if key[1] in selected}
        if not requested:
            raise ValueError("Selected partitions do not intersect any reference partition grid")
        pending = sorted(requested - completed.keys(), key=lambda key: (REFERENCES.index(key[0]), key[1]))
        resumed = len(completed)
        manifest = {}

        def publish(*, finished: bool) -> dict:
            shards = [completed[key] for key in sorted(completed)]
            complete = finished and requested == full_grid and set(completed) == full_grid
            manifest.update(
                {
                    "schema": "package_mapping_scan/v1",
                    "scientific_model": MODEL,
                    "policy": POLICY,
                    "preparation": work["preparation"],
                    "references": work["references"],
                    "scanned_references": list(REFERENCES),
                    "producers": work["producers"],
                    "work_sha256": work_sha256,
                    "complete": complete,
                    "execution_complete": finished and requested <= completed.keys(),
                    "queries_consumed": finished and requested <= completed.keys(),
                    "query_coverage": coverage,
                    "queries": coverage["counts"],
                    "partitions": partitions,
                    "selected_partitions": selected,
                    "probe": requested != full_grid,
                    "partition_counts": partition_counts,
                    "chunk_residues": chunk_residues,
                    "query_batch_size": query_batch_size,
                    "workers": workers,
                    "cpu": topology,
                    "resumed_partitions": resumed,
                    "shards": shards,
                    "elapsed_seconds": time.monotonic() - started,
                    "query_load_seconds": query_load_seconds,
                    "cpu_seconds": time.process_time() - cpu_started + sum(shard["cpu_seconds"] for shard in shards),
                    "cpu_seconds_scope": "persisted partition CPU plus this invocation's parent CPU",
                    "peak_rss_kib": max(
                        [
                            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            *(shard["peak_rss_kib"] for shard in shards),
                        ]
                    ),
                    "peak_rss_scope": "maximum single-process lifetime RSS, not simultaneous allocation RSS",
                }
            )
            runner.write_json(output / "SCAN.json", manifest)
            return manifest

        publish(finished=False)
        try:
            if pending:
                _execute(
                    pending,
                    {
                        **work,
                        "work_sha256": work_sha256,
                        "output": str(output),
                        "progress_seconds": progress_seconds,
                        "resumed_partitions": resumed,
                    },
                    topology,
                    completed,
                )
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
