"""Prepare resumable, grouped depth-three aliases from an immutable package scan."""

import fcntl
import hashlib
import json
import multiprocessing
import os
import sqlite3
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing, suppress
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from alphanovo.utils import anchor_bag_matcher, mass_equivalent, peptides
from experiments.metaproteomics_explorations import package_mapping_expanded_rules as rules
from experiments.metaproteomics_explorations import package_mapping_incremental as incremental
from experiments.metaproteomics_explorations import package_mapping_queries as original_queries
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from outputs import anchor_mapping_runner as runner

SOURCE_SCHEMA = pa.schema(
    [("source_id", pa.int64()), ("kind", pa.string()), ("value", pa.string()), ("original_bag_query_id", pa.int64())]
)
QUERY_SCHEMA = pa.schema(
    [("query_id", pa.int64()), ("kind", pa.string()), ("value", pa.string()), ("searchable", pa.int32())]
)
COMPLETENESS_SCHEMA = pa.schema([("source_id", pa.int64()), ("first_unsearchable_depth", pa.int32())])
BATCH_SIZE = 32768
PART_SIZES = {"sequence": 128, "bag": 512}
COUNT_KEYS = ("total", "sequence", "bag", "searchable", "unsearchable")
_SWAP_TABLE: dict[str, tuple[str, ...]] | None = None


def _counts() -> dict:
    return {
        **dict.fromkeys(COUNT_KEYS, 0),
        "by_depth": {str(depth): dict.fromkeys(COUNT_KEYS, 0) for depth in (1, 2, 3)},
    }


def _add_count(counts: dict, kind: str, depth: int, searchable: bool, count: int = 1) -> None:  # noqa: FBT001 -- census tuple field
    for target in (counts, counts["by_depth"][str(depth)]):
        target["total"] += count
        target[kind] += count
        target["searchable" if searchable else "unsearchable"] += count


def _sum_counts(records: list[dict]) -> dict:
    result = _counts()
    for record in records:
        for key in COUNT_KEYS:
            result[key] += record[key]
        for depth in ("1", "2", "3"):
            for key in COUNT_KEYS:
                result["by_depth"][depth][key] += record["by_depth"][depth][key]
    return result


def _fingerprint(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _producers() -> dict:
    return {
        name: runner.identity(path)
        for name, path in {
            "expanded_preparation": __file__,
            "expanded_rules": rules.__file__,
            "mass_equivalent": mass_equivalent.__file__,
            "anchor_bag_matcher": anchor_bag_matcher.__file__,
            "peptides": peptides.__file__,
            "baseline_validation": serial.__file__,
            "query_coverage": scan_io.__file__,
            "anchor_mapping_runner": runner.__file__,
            "baseline_composite_validation": incremental.__file__,
        }.items()
    }


def _same_producers(expected: dict, observed: dict) -> None:
    for name, record in expected.items():
        previous = observed.get(name, {})
        if (record["sha256"], record["size"]) != (previous.get("sha256"), previous.get("size")):
            raise ValueError(f"Frozen package producer differs from this expansion: {name}")


def _validate_source_ancestry(
    preparation: dict,
    scan: dict,
    prepared_identity: dict,
    checks: serial._Identities,
) -> None:
    generation = {
        name: runner.identity(module.__file__)
        for name, module in (
            ("mass_equivalent", mass_equivalent),
            ("anchor_bag_matcher", anchor_bag_matcher),
            ("peptides", peptides),
        )
    }
    _same_producers(generation, preparation["producers"])
    _same_producers(scan_io._producers(), scan["producers"])
    if scan.get("scan_mode") != "composite":
        return
    certificate = runner.read_json(checks.check(scan["coverage_certificate"], digest=True))
    if (
        certificate.get("schema") != "package_mapping_query_reuse/v1"
        or certificate.get("complete") is not True
        or certificate.get("scientific_model") != original_queries.MODEL
        or certificate.get("policy") != original_queries.POLICY
        or certificate.get("preparation") != prepared_identity
        or certificate.get("references") != preparation["references"]
    ):
        raise ValueError("Baseline composite coverage certificate is incompatible")
    checks.check(certificate["producer"], digest=True)
    history = certificate["history"]
    for name in ("preparation", "scan", "work"):
        checks.check(history[name], digest=True)
    previous, old_scan, validated_history = incremental._history(
        Path(history["preparation"]["path"]).parent,
        Path(history["scan"]["path"]).parent,
        preparation,
    )
    if validated_history != history:
        raise ValueError("Composite scan ancestry differs from its coverage certificate")
    checks.check(previous["database"])
    route, delta = certificate["coverage"], certificate["delta"]
    checks.check(route["route"], digest=True)
    checks.check(delta["database"], digest=True)
    if (
        route.get("disjoint_and_complete") is not True
        or route["cached_queries"] + route["uncovered_queries"] != preparation["query_counts"]["searchable"]
        or route["all_searchable_queries"] != preparation["query_counts"]["searchable"]
        or route["unsearchable_queries"] != preparation["query_counts"]["unsearchable"]
        or delta["query_coverage"]["counts"]["searchable"] != route["uncovered_queries"]
        or scan_io.query_coverage(Path(delta["database"]["path"])) != delta["query_coverage"]
    ):
        raise ValueError("Composite cached/delta coverage is not complete")
    old_shards = {(shard["reference"], shard["partition"]): shard for shard in old_scan["shards"]}
    for shard in scan["shards"]:
        old = old_shards[shard["reference"], shard["partition"]]
        if shard.get("sources", {}).get("cached") != old["output"]:
            raise ValueError("Composite shard is not bound to its certified cached ancestor")
        checks.check(old["output"])
        new = shard["sources"].get("delta")
        if bool(new) != bool(route["uncovered_queries"]):
            raise ValueError("Composite shard lacks its required delta observations")
        if new is not None:
            checks.check(new)


def _checked_outputs(record: dict, names: tuple[str, ...]) -> None:
    for name in names:
        runner.check_identity(record[name])


def _read_stage(path: Path, request_sha256: str, names: tuple[str, ...]) -> dict | None:
    if not path.exists():
        return None
    record = runner.read_json(path)
    if record.get("complete") is not True or record.get("request_sha256") != request_sha256:
        raise ValueError(f"Committed preparation stage is incompatible: {path}")
    _checked_outputs(record, names)
    return record


def _table(rows: list[tuple], schema: pa.Schema) -> pa.Table:
    return pa.Table.from_arrays(
        [pa.array(values, type=field.type) for values, field in zip(zip(*rows, strict=True), schema, strict=True)],
        schema=schema,
    )


def _write_cursor(cursor: sqlite3.Cursor, destination: Path, schema: pa.Schema) -> int:
    partial = destination.with_suffix(destination.suffix + ".partial")
    count = 0
    with pq.ParquetWriter(partial, schema, compression="zstd") as writer:
        while rows := cursor.fetchmany(BATCH_SIZE):
            writer.write_table(_table(rows, schema))
            count += len(rows)
    partial.replace(destination)
    return count


def _baseline_export(  # noqa: C901, PLR0913 -- independently validated frozen input relations
    output: Path,
    preparation: dict,
    scan: dict,
    checks: serial._Identities,
    request_sha256: str,
    progress: original_queries._Progress,
) -> dict:
    marker = output / "BASELINE.json"
    saved = _read_stage(marker, request_sha256, ("sources", "baseline_queries"))
    if saved is not None:
        if saved["query_coverage"] != scan["query_coverage"] or saved["population"] != preparation["population"]:
            raise ValueError("Committed baseline census differs from the frozen source")
        return saved
    database = Path(preparation["database"]["path"])
    with (
        progress.blocking("validating frozen ownership and query census"),
        closing(sqlite3.connect(":memory:", uri=True)) as db,
    ):
        db.execute("ATTACH DATABASE ? AS prepared", (database.as_uri() + "?mode=ro&immutable=1",))
        population = serial._validate_prepared_database(db, preparation, checks)
        coverage = scan_io._query_rows(database, progress_seconds=progress.seconds)
        if coverage != scan.get("query_coverage") or coverage["counts"] != preparation["query_counts"]:
            raise ValueError("Frozen scan and prepared query identities differ")
        query_path, source_path = output / "baseline_queries.parquet", output / "sources.parquet"
        exported = _write_cursor(
            db.execute("SELECT query_id,kind,value,searchable FROM prepared.queries ORDER BY query_id"),
            query_path,
            QUERY_SCHEMA,
        )
        if exported != coverage["counts"]["total"]:
            raise ValueError("Baseline query export lost rows")
        partial = source_path.with_suffix(".parquet.partial")
        source_id = 0
        with pq.ParquetWriter(partial, SOURCE_SCHEMA, compression="zstd") as writer:
            cursor = db.execute("SELECT DISTINCT norm FROM prepared.owners ORDER BY norm")
            while rows := cursor.fetchmany(BATCH_SIZE):
                records = []
                for (norm,) in rows:
                    source_id += 1
                    records.append((source_id, "sequence", norm, None))
                writer.write_table(_table(records, SOURCE_SCHEMA))
            if source_id != population["norms"]:
                raise ValueError("Source normalization census differs from original owners")
            cursor = db.execute("SELECT query_id,value FROM prepared.queries WHERE kind='bag' ORDER BY query_id")
            while rows := cursor.fetchmany(BATCH_SIZE):
                records = []
                for old_query_id, value in rows:
                    source_id += 1
                    records.append((source_id, "bag", value, old_query_id))
                writer.write_table(_table(records, SOURCE_SCHEMA))
        expected_sources = population["norms"] + preparation["query_counts"]["bag"]
        if source_id != expected_sources or source_id > rules.MAX_SOURCE_ID:
            raise ValueError("Expanded source census is invalid or exceeds its signed64 ID allocation")
        partial.replace(source_path)
    saved = {
        "schema": "expanded_package_baseline_export/v1",
        "complete": True,
        "request_sha256": request_sha256,
        "population": population,
        "query_coverage": coverage,
        "sources": runner.identity(source_path),
        "baseline_queries": runner.identity(query_path),
        "source_counts": {
            "sequence": population["norms"],
            "bag": preparation["query_counts"]["bag"],
            "total": source_id,
        },
    }
    runner.write_json(marker, saved)
    return saved


def _initialize(counter: Synchronized, cpu_groups: tuple[tuple[int, ...], ...]) -> None:
    global _SWAP_TABLE  # noqa: PLW0603 -- one immutable swap table per generation process
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    cpus = set(cpu_groups[index])
    for task in Path("/proc/self/task").iterdir():
        with suppress(ProcessLookupError):
            os.sched_setaffinity(int(task.name), cpus)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    _SWAP_TABLE = mass_equivalent.build_swap_table()


def _generation_jobs(output: Path, sources: dict, query_groups: int, request_sha256: str) -> Iterator[dict]:
    buffers = {(group, kind): [] for group in range(query_groups) for kind in PART_SIZES}
    numbers = dict.fromkeys(buffers, 0)

    def job(group: int, kind: str) -> dict:
        key = group, kind
        rows = buffers[key]
        buffers[key] = []
        number = numbers[key]
        numbers[key] += 1
        return {
            "output": str(output),
            "group": group,
            "kind": kind,
            "part": number,
            "rows": rows,
            "request_sha256": request_sha256,
        }

    for batch in pq.ParquetFile(sources["path"]).iter_batches(batch_size=BATCH_SIZE):
        for source_id, kind, value in zip(
            batch.column("source_id").to_pylist(),
            batch.column("kind").to_pylist(),
            batch.column("value").to_pylist(),
            strict=True,
        ):
            group = (source_id - 1) % query_groups
            buffers[group, kind].append((source_id, value))
            if len(buffers[group, kind]) == PART_SIZES[kind]:
                yield job(group, kind)
    for (group, kind), values in buffers.items():
        if values:
            yield job(group, kind)


def _generate_part(job: dict) -> dict:
    root = Path(job["output"]) / "generation" / f"{job['group']:04d}"
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{job['kind']}-{job['part']:06d}"
    marker, query_path, bag_path = root / f"{stem}.json", root / f"{stem}.parquet", root / f"{stem}.bags.parquet"
    signature = {key: job[key] for key in ("group", "kind", "part", "rows", "request_sha256")}
    part_sha256 = _fingerprint(signature)
    saved = _read_stage(marker, part_sha256, ("queries", "bag_completeness"))
    if saved is not None:
        return saved
    counts, bag_rows, buffer = _counts(), [], []
    query_partial = query_path.with_suffix(".parquet.partial")
    started = time.monotonic()
    with pq.ParquetWriter(query_partial, QUERY_SCHEMA, compression="zstd") as writer:
        for source_id, value in job["rows"]:
            if job["kind"] == "sequence":
                variants = ((depth, variant, True) for depth, variant in rules.sequence_variants(value, _SWAP_TABLE))
            else:
                variants = rules.bag_variants(value)
            first_unsearchable, previous_depth, ordinal = 0, 0, 0
            for depth, variant, searchable in variants:
                if depth != previous_depth:
                    previous_depth, ordinal = depth, 0
                query_id = rules.encode_query_id(source_id, depth, ordinal)
                ordinal += 1
                buffer.append((query_id, job["kind"], variant, int(searchable)))
                _add_count(counts, job["kind"], depth, searchable)
                if not searchable and not first_unsearchable:
                    first_unsearchable = depth
                if len(buffer) >= BATCH_SIZE:
                    writer.write_table(_table(buffer, QUERY_SCHEMA))
                    buffer.clear()
            if job["kind"] == "bag":
                bag_rows.append((source_id, first_unsearchable))
        if buffer:
            writer.write_table(_table(buffer, QUERY_SCHEMA))
    query_partial.replace(query_path)
    bag_partial = bag_path.with_suffix(".parquet.partial")
    pq.write_table(
        _table(bag_rows, COMPLETENESS_SCHEMA) if bag_rows else pa.Table.from_batches([], schema=COMPLETENESS_SCHEMA),
        bag_partial,
        compression="zstd",
    )
    bag_partial.replace(bag_path)
    saved = {
        "schema": "expanded_package_generation_part/v1",
        "complete": True,
        "request_sha256": part_sha256,
        "preparation_request_sha256": job["request_sha256"],
        "group": job["group"],
        "kind": job["kind"],
        "part": job["part"],
        "source_first": job["rows"][0][0],
        "source_last": job["rows"][-1][0],
        "source_count": len(job["rows"]),
        "queries": runner.identity(query_path),
        "bag_completeness": runner.identity(bag_path),
        "generated_counts": counts,
        "elapsed_seconds": time.monotonic() - started,
    }
    runner.write_json(marker, saved)
    return saved


def _generate(  # noqa: PLR0913 -- bounded generation resource and provenance inputs
    output: Path,
    baseline: dict,
    query_groups: int,
    cpus: list[int],
    request_sha256: str,
    progress: original_queries._Progress,
) -> list[dict]:
    jobs = iter(_generation_jobs(output, baseline["sources"], query_groups, request_sha256))
    context = multiprocessing.get_context("spawn")
    results, pending = [], set()
    exhausted = False
    with ProcessPoolExecutor(
        max_workers=len(cpus),
        mp_context=context,
        initializer=_initialize,
        initargs=(context.Value("i", 0), tuple((cpu,) for cpu in cpus)),
    ) as pool:
        while pending or not exhausted:
            while len(pending) < 2 * len(cpus) and not exhausted:
                try:
                    pending.add(pool.submit(_generate_part, next(jobs)))
                except StopIteration:
                    exhausted = True
            if not pending:
                break
            completed, pending = wait(pending, timeout=progress.seconds, return_when=FIRST_COMPLETED)
            results.extend(future.result() for future in completed)
            progress.emit("Expanded generation: {} parts committed; {} in flight", len(results), len(pending))
    results.sort(key=lambda record: (record["group"], record["kind"], record["part"]))
    expected = baseline["source_counts"]["total"]
    if sum(record["source_count"] for record in results) != expected:
        raise ValueError("Generation did not cover every source")
    return results


def _connect(root: Path, memory_gb: int, threads: int | None = None) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(
        config={
            "threads": len(os.sched_getaffinity(0)) if threads is None else threads,
            "memory_limit": f"{memory_gb}GB",
            "temp_directory": str(root / "spill"),
            "preserve_insertion_order": False,
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
        }
    )


def _copy(db: duckdb.DuckDBPyConnection, query: str, destination: Path) -> None:
    partial = destination.with_suffix(destination.suffix + ".partial")
    db.execute(f"COPY ({query}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(partial)])
    partial.replace(destination)


def _route_group(root: Path, job: dict, progress: original_queries._Progress) -> dict:
    runner.check_identity(job["baseline_queries"])
    for part in job["parts"]:
        _checked_outputs(part, ("queries", "bag_completeness"))
    signature = _fingerprint(
        {
            "request_sha256": job["request_sha256"],
            "group": job["group"],
            "parts": [record["queries"] for record in job["parts"]],
            "baseline_queries": job["baseline_queries"],
        }
    )
    saved = _read_stage(root / "ROUTING.json", signature, ("cached", "delta"))
    if saved is not None:
        return saved
    routed, cached, delta = root / "routed.parquet", root / "cached.parquet", root / "delta.parquet"
    with _connect(root, job["memory_gb"]) as db, progress.blocking(f"routing query group {job['group']}"):
        if job["parts"]:
            db.read_parquet([record["queries"]["path"] for record in job["parts"]]).create_view("aliases")
        else:
            db.register("aliases", pa.Table.from_batches([], schema=QUERY_SCHEMA))
        db.read_parquet(job["baseline_queries"]["path"]).create_view("baseline")
        _copy(
            db,
            "SELECT a.*,b.query_id AS old_query_id FROM aliases a LEFT JOIN "
            "(SELECT * FROM baseline WHERE searchable=1) b "
            "ON a.searchable=b.searchable AND a.kind=b.kind AND a.value=b.value",
            routed,
        )
        db.read_parquet(str(routed)).create_view("routed")
        generated, delta_counts, cached_rows = _counts(), _counts(), 0
        for kind, depth, searchable, is_cached, count in db.execute(
            "SELECT kind,((query_id >> 30) & 3)::INTEGER,searchable,old_query_id IS NOT NULL,count(*) "
            "FROM routed GROUP BY ALL"
        ).fetchall():
            _add_count(generated, kind, depth, bool(searchable), count)
            if is_cached:
                cached_rows += count
            else:
                _add_count(delta_counts, kind, depth, bool(searchable), count)
        if generated != _sum_counts([record["generated_counts"] for record in job["parts"]]):
            raise ValueError("Native exact-query routing duplicated or lost generated aliases")
        _copy(
            db,
            "SELECT query_id AS expanded_query_id,old_query_id FROM routed "
            "WHERE old_query_id IS NOT NULL ORDER BY query_id",
            cached,
        )
        _copy(
            db, "SELECT query_id,kind,value,searchable FROM routed WHERE old_query_id IS NULL ORDER BY query_id", delta
        )
    saved = {
        "schema": "expanded_package_group_routing/v1",
        "complete": True,
        "request_sha256": signature,
        "cached": runner.identity(cached),
        "cached_rows": cached_rows,
        "delta": runner.identity(delta),
        "generated_counts": generated,
        "delta_counts": delta_counts,
    }
    runner.write_json(root / "ROUTING.json", saved)
    routed.unlink()
    return saved


def _build_group(job: dict) -> dict:
    root = Path(job["output"]) / "groups" / f"{job['group']:04d}"
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "GROUP.json"
    saved = _read_stage(marker, job["request_sha256"], ("database", "cached"))
    if saved is not None:
        if saved["group"] != job["group"]:
            raise ValueError("Committed group number differs")
        return saved
    progress = original_queries._Progress(job["progress_seconds"])
    routed = _route_group(root, job, progress)
    database = root / "queries.sqlite"
    partial = root / "queries.sqlite.partial"
    partial.unlink(missing_ok=True)
    with progress.blocking(f"bulk importing query group {job['group']}"), closing(sqlite3.connect(partial)) as db:
        db.executescript(
            "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA temp_store=FILE; "
            "PRAGMA cache_size=-65536; CREATE TABLE queries(query_id INTEGER PRIMARY KEY, "
            "kind TEXT NOT NULL CHECK(kind IN ('sequence','bag')),value TEXT NOT NULL, "
            "searchable INTEGER NOT NULL CHECK(searchable IN (0,1)));"
        )
        inserted = 0
        with db:
            for batch in pq.ParquetFile(routed["delta"]["path"]).iter_batches(batch_size=BATCH_SIZE):
                rows = zip(*(batch.column(name).to_pylist() for name in QUERY_SCHEMA.names), strict=True)
                db.executemany("INSERT INTO queries VALUES(?,?,?,?)", rows)
                inserted += batch.num_rows
            db.execute("CREATE INDEX queries_searchable_kind ON queries(kind,query_id) WHERE searchable=1")
        if inserted != routed["delta_counts"]["total"]:
            raise ValueError("Grouped SQLite ingestion did not consume every delta alias")
    partial.replace(database)
    coverage = scan_io._query_rows(database, progress_seconds=job["progress_seconds"])
    if coverage["counts"] != {key: routed["delta_counts"][key] for key in COUNT_KEYS}:
        raise ValueError("Published grouped query census differs from routed aliases")
    saved = {
        "schema": "expanded_package_query_group/v1",
        "complete": True,
        "request_sha256": job["request_sha256"],
        "group": job["group"],
        "database": runner.identity(database),
        "query_coverage": coverage,
        "cached": routed["cached"],
        "cached_rows": routed["cached_rows"],
        "generated_counts": routed["generated_counts"],
        "delta_counts": routed["delta_counts"],
    }
    runner.write_json(marker, saved)
    return saved


def _groups(  # noqa: PLR0913 -- independently bound routing and resource inputs
    output: Path,
    baseline: dict,
    parts: list[dict],
    parameters: dict,
    cpus: list[int],
    request_sha256: str,
    progress: original_queries._Progress,
) -> list[dict]:
    count = parameters["query_groups"]
    concurrent = min(count, len(cpus), parameters["memory_gb"])
    cpu_groups = tuple(tuple(cpus[index::concurrent]) for index in range(concurrent))
    context = multiprocessing.get_context("spawn")
    results = []
    with ProcessPoolExecutor(
        max_workers=concurrent,
        mp_context=context,
        initializer=_initialize,
        initargs=(context.Value("i", 0), cpu_groups),
    ) as pool:
        pending = {
            pool.submit(
                _build_group,
                {
                    "output": str(output),
                    "group": group,
                    "request_sha256": request_sha256,
                    "parts": [record for record in parts if record["group"] == group],
                    "baseline_queries": baseline["baseline_queries"],
                    "memory_gb": parameters["memory_gb"] // concurrent,
                    "progress_seconds": parameters["progress_seconds"],
                },
            )
            for group in range(count)
        }
        while pending:
            completed, pending = wait(pending, timeout=progress.seconds, return_when=FIRST_COMPLETED)
            results.extend(future.result() for future in completed)
            progress.emit("Expanded routing/import: {}/{} query groups committed", len(results), count)
    return sorted(results, key=lambda record: record["group"])


def _bag_completeness(  # noqa: PLR0913 -- complete census and execution binding
    output: Path,
    parts: list[dict],
    baseline: dict,
    memory_gb: int,
    request_sha256: str,
    workers: int,
) -> dict:
    marker = output / "BAG_COMPLETENESS.json"
    saved = _read_stage(marker, request_sha256, ("bag_completeness",))
    if saved is not None:
        return saved["bag_completeness"]
    path = output / "bag_completeness.parquet"
    files = [record["bag_completeness"]["path"] for record in parts if record["kind"] == "bag"]
    with _connect(output, memory_gb, workers) as db:
        if files:
            db.read_parquet(files).create_view("completeness")
        else:
            db.register("completeness", pa.Table.from_batches([], schema=COMPLETENESS_SCHEMA))
        count, distinct = db.execute("SELECT count(*),count(DISTINCT source_id) FROM completeness").fetchone()
        if count != baseline["source_counts"]["bag"] or distinct != count:
            raise ValueError("Bag-completeness census differs from the original bag population")
        _copy(db, "SELECT * FROM completeness ORDER BY source_id", path)
    record = runner.identity(path)
    runner.write_json(
        marker,
        {
            "schema": "expanded_package_bag_completeness/v1",
            "complete": True,
            "request_sha256": request_sha256,
            "bag_completeness": record,
            "rows": count,
        },
    )
    return record


def prepare(  # noqa: C901, PLR0912, PLR0913, PLR0915 -- resumable staged preparation
    source: Path,
    output: Path,
    workers: int,
    query_groups: int,
    memory_gb: int,
    progress_seconds: float = 60,
) -> dict:
    """Prepare the complete frozen cohort's minimal-depth expansion aliases.

    Parameters
    ----------
    source : pathlib.Path
        Completed baseline run root containing ``preparation/PREPARATION.json``
        and ``scan/SCAN.json``. Raw evidence is never reread or rewritten.
    output : pathlib.Path
        Dedicated new preparation directory outside the baseline root, or the
        same directory for an identity-checked restart of this exact request.
    workers : int
        Number of physical-CPU-pinned generation workers within a Slurm
        allocation. Grouped native joins and SQLite imports share these CPUs.
    query_groups : int
        Number of bounded scanner inputs. Source ``s`` belongs to group
        ``(s - 1) % query_groups``; aliases are never globally deduplicated.
    memory_gb : int
        Total DuckDB memory budget, divided across concurrent group imports.
        Generation retains only one source's breadth-first state per worker.
    progress_seconds : float, default=60
        Interval for progress and blocking-stage heartbeat messages.

    Returns
    -------
    dict
        Complete ``expanded_package_preparation/v1`` manifest, published last
        as ``PREPARATION.json``. It binds baseline inputs, source census,
        all group scan databases, exact cached aliases, and bag completeness.

    Raises
    ------
    ValueError
        Inputs, resources, source census, provenance, or committed resume
        parameters disagree. Invalid frozen query IDs are never remapped.
    RuntimeError
        Execution is outside a Slurm allocation or another preparer owns the
        output directory lock.

    Notes
    -----
    Sequence aliases have minimal depth two or three; bag aliases have minimal
    depth one through three. Existing CAM variants and baseline ownership are
    unchanged. Exact-string reuse requires matching kind and searchability.
    Unsearchable bag aliases remain explicit rows, not negative observations.
    """
    started = time.monotonic()
    progress = original_queries._Progress(progress_seconds)
    if any(type(value) is not int or value < 1 for value in (workers, query_groups, memory_gb)):
        raise ValueError("workers, query_groups, and memory_gb must be positive integers")
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Expanded preparation must run inside a Slurm compute allocation")
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Expanded outputs must not overlap the immutable baseline root")
    topology = scan_io._topology(workers)
    physical = [entry["cpu"] for entry in topology["topology"] if entry["smt_rank_in_allocation"] == 0]
    if workers > len(physical):
        raise ValueError("Generation workers exceed allocated physical CPUs")
    cpus = topology["worker_cpus"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another expanded preparer owns this output directory") from error
        checks = serial._Identities()
        with progress.blocking("validating complete baseline manifests and database identity"):
            preparation, scan, prepared_id, scan_id = serial._validate_manifests(
                source / "preparation", source / "scan", checks
            )
            checks.check(preparation["database"], digest=True)
            _validate_source_ancestry(preparation, scan, prepared_id, checks)
            for shard in scan["shards"]:
                checks.check(shard["output"])
        reduction_path = source / "reduction" / "REDUCTION.json"
        reduction_id = runner.identity(reduction_path) if reduction_path.exists() else None
        if reduction_id is not None:
            checks.check(reduction_id)
        parameters = {
            "workers": workers,
            "query_groups": query_groups,
            "memory_gb": memory_gb,
            "progress_seconds": progress_seconds,
            "part_sizes": PART_SIZES,
        }
        request = {
            "schema": "expanded_package_preparation_request/v1",
            "scientific_model": rules.MODEL,
            "policy": rules.POLICY,
            "source_preparation": prepared_id,
            "source_scan": scan_id,
            "source_reduction": reduction_id,
            "source_database": preparation["database"],
            "parameters": parameters,
            "producers": _producers(),
            "libraries": {"duckdb": duckdb.__version__, "pyarrow": pa.__version__},
        }
        request_path = output / "REQUEST.json"
        if request_path.exists():
            if runner.read_json(request_path) != request:
                raise ValueError("Expanded preparation source, producer, or parameter drift on resume")
        else:
            unexpected = [path.name for path in output.iterdir() if path.name != ".prepare.lock"]
            if unexpected:
                raise ValueError(f"New preparation output is not empty: {unexpected[:8]}")
            runner.write_json(request_path, request)
        request_sha256 = _fingerprint(request)
        manifest_path = output / "PREPARATION.json"
        if manifest_path.exists():
            manifest = _read_stage(manifest_path, request_sha256, ("sources", "baseline_queries", "bag_completeness"))
            for group in manifest["groups"]:
                _checked_outputs(group, ("database", "cached"))
            checks.recheck()
            return manifest
        baseline = _baseline_export(output, preparation, scan, checks, request_sha256, progress)
        parts = _generate(output, baseline, query_groups, cpus, request_sha256, progress)
        groups = _groups(output, baseline, parts, parameters, cpus, request_sha256, progress)
        with progress.blocking("publishing complete bag rewrite searchability"):
            completeness = _bag_completeness(output, parts, baseline, memory_gb, request_sha256, workers)
        generated = _sum_counts([record["generated_counts"] for record in groups])
        delta_counts = _sum_counts([record["delta_counts"] for record in groups])
        cached_rows = sum(record["cached_rows"] for record in groups)
        if generated["total"] != delta_counts["total"] + cached_rows:
            raise ValueError("Expanded cached/delta alias census is not exhaustive")
        checks.recheck()
        for record in request["producers"].values():
            runner.check_identity(record)
        manifest = {
            "schema": "expanded_package_preparation/v1",
            "complete": True,
            "scientific_model": rules.MODEL,
            "policy": rules.POLICY,
            "request_sha256": request_sha256,
            "request": runner.identity(request_path),
            "source_preparation": prepared_id,
            "source_scan": scan_id,
            "source_reduction": reduction_id,
            "source_database": preparation["database"],
            "references": preparation["references"],
            "auxiliary_taxonomy": preparation["auxiliary_taxonomy"],
            "population": preparation["population"],
            "parameters": parameters,
            "query_groups": query_groups,
            "producers": request["producers"],
            "sources": baseline["sources"],
            "source_counts": baseline["source_counts"],
            "baseline_queries": baseline["baseline_queries"],
            "original_query_coverage": baseline["query_coverage"],
            "bag_completeness": completeness,
            "groups": groups,
            "generated_counts": generated,
            "delta_counts": delta_counts,
            "cached_rows": cached_rows,
            "generation_parts": len(parts),
            "execution": {"topology": topology, "libraries": request["libraries"]},
            "elapsed_seconds": time.monotonic() - started,
        }
        runner.write_json(manifest_path, manifest)
        progress.emit(
            "Expanded preparation complete: {:,} aliases, {:,} cached, {:,} scan rows across {} groups",
            generated["total"],
            cached_rows,
            delta_counts["total"],
            query_groups,
            stage=True,
        )
        return manifest
