"""Prepare bounded aliases without changing frozen source IDs or sequence groups."""

import fcntl
import multiprocessing
import os
import sqlite3
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
from itertools import zip_longest
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import package_mapping_bounded_rules as rules
from experiments.metaproteomics_explorations import package_mapping_expanded_prepare as legacy
from experiments.metaproteomics_explorations import package_mapping_expanded_rules as legacy_rules
from experiments.metaproteomics_explorations import package_mapping_queries as original
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from outputs import anchor_mapping_runner as runner

BAG_GROUPS = 8
BAG_PART_SIZE = 512


def _producers() -> dict:
    return {
        **legacy._producers(),
        "bounded_preparation": runner.identity(__file__),
        "bounded_rules": runner.identity(rules.__file__),
    }


def _parquet_rows(path: Path, schema: pa.Schema) -> Iterator[tuple]:
    parquet = pq.ParquetFile(path)
    if parquet.schema_arrow != schema:
        raise ValueError(f"Unexpected preparation export schema: {path}")
    for batch in parquet.iter_batches(batch_size=legacy.BATCH_SIZE, use_threads=False):
        yield from zip(*(batch.column(name).to_pylist() for name in schema.names), strict=True)


def _load_inputs(  # noqa: C901, PLR0912 -- exhaustive frozen ancestry and population validation
    source: Path,
    expanded: Path,
    checks: serial._Identities,
) -> dict:
    preparation, scan, prepared_id, scan_id = serial._validate_manifests(
        source / "preparation", source / "scan", checks
    )
    checks.check(preparation["database"], digest=True)
    legacy._validate_source_ancestry(preparation, scan, prepared_id, checks)
    for shard in scan["shards"]:
        checks.check(shard["output"])
    reduction_id = runner.identity(source / "reduction" / "REDUCTION.json")
    reduction = runner.read_json(checks.check(reduction_id))
    if (
        reduction.get("schema") != "package_mapping_reduction/v1"
        or reduction.get("complete") is not True
        or reduction.get("scientific_model") != original.MODEL
        or reduction.get("policy") != original.POLICY
        or reduction.get("preparation") != prepared_id
        or reduction.get("scan") != scan_id
        or reduction.get("population") != preparation["population"]
    ):
        raise ValueError("Baseline reduction does not bind the complete source population")
    old_path = expanded / "preparation" / "PREPARATION.json"
    old_id = runner.identity(old_path)
    old = runner.read_json(checks.check(old_id))
    if (
        old.get("schema") != "expanded_package_preparation/v1"
        or old.get("complete") is not True
        or old.get("scientific_model") != legacy_rules.MODEL
        or old.get("policy") != legacy_rules.POLICY
        or old.get("source_preparation") != prepared_id
        or old.get("source_scan") != scan_id
        or old.get("source_database") != preparation["database"]
        or old.get("references") != preparation["references"]
        or old.get("auxiliary_taxonomy") != preparation["auxiliary_taxonomy"]
        or old.get("population") != preparation["population"]
        or old.get("original_query_coverage") != scan.get("query_coverage")
    ):
        raise ValueError("Legacy preparation does not bind this frozen baseline")
    if old["source_reduction"] != reduction_id:
        raise ValueError("Legacy preparation binds a different baseline reduction")
    legacy._same_producers(legacy._producers(), old.get("producers", {}))
    for record in old["producers"].values():
        checks.check(record, digest=True)
    sequence_groups = old.get("query_groups")
    if type(sequence_groups) is not int or sequence_groups < 1:
        raise ValueError("Legacy preparation has an invalid group count")
    groups = old.get("groups", [])
    if [group.get("group") for group in groups] != list(range(sequence_groups)):
        raise ValueError("Legacy sequence group IDs must remain contiguous and unchanged")
    if legacy._sum_counts([group["generated_counts"] for group in groups]) != old["generated_counts"]:
        raise ValueError("Legacy group generated census differs from its manifest")
    if legacy._sum_counts([group["delta_counts"] for group in groups]) != old["delta_counts"]:
        raise ValueError("Legacy group delta census differs from its manifest")
    for group in groups:
        if group.get("complete") is not True:
            raise ValueError("Legacy preparation contains an incomplete query group")
        if group["generated_counts"]["total"] != group["delta_counts"]["total"] + group["cached_rows"]:
            raise ValueError("Legacy cached/delta group census is not exhaustive")
        if group["query_coverage"]["counts"] != {key: group["delta_counts"][key] for key in legacy.COUNT_KEYS}:
            raise ValueError("Legacy query coverage differs from its delta census")
        checks.check(group["database"])
        checks.check(group["cached"])
    for name in ("sources", "baseline_queries"):
        checks.check(old[name], digest=True)
    expected_counts = {
        "sequence": preparation["population"]["norms"],
        "bag": preparation["query_counts"]["bag"],
        "total": preparation["population"]["norms"] + preparation["query_counts"]["bag"],
    }
    if old["source_counts"] != expected_counts or expected_counts["total"] > legacy_rules.MAX_SOURCE_ID:
        raise ValueError("Legacy source census differs from the complete baseline population")
    return {
        "preparation": preparation,
        "scan": scan,
        "source_preparation": prepared_id,
        "source_scan": scan_id,
        "source_reduction": reduction_id,
        "legacy": old,
        "legacy_preparation": old_id,
        "legacy_scan_root": str(expanded / "scan"),
    }


def _validate_exports(output: Path, inputs: dict, checks: serial._Identities, signature: str) -> None:
    marker = output / "SOURCE_VALIDATION.json"
    if legacy._read_stage(marker, signature, ()) is not None:
        return
    preparation, old = inputs["preparation"], inputs["legacy"]
    database = Path(preparation["database"]["path"])
    with closing(sqlite3.connect(":memory:", uri=True)) as db:
        db.execute("ATTACH DATABASE ? AS prepared", (database.as_uri() + "?mode=ro&immutable=1",))
        serial._validate_prepared_database(db, preparation, checks)
        maximum_query_id = db.execute("SELECT max(query_id) FROM prepared.queries").fetchone()[0]
        if maximum_query_id is not None and maximum_query_id >= 1 << 32:
            raise ValueError("Baseline query IDs overlap the encoded alias domain")

        def expected_sources() -> Iterator[tuple]:
            source_id = 0
            for (norm,) in db.execute("SELECT DISTINCT norm FROM prepared.owners ORDER BY norm"):
                source_id += 1
                yield source_id, "sequence", norm, None
            for query_id, value in db.execute(
                "SELECT query_id,value FROM prepared.queries WHERE kind='bag' ORDER BY query_id"
            ):
                source_id += 1
                yield source_id, "bag", value, query_id

        observed = _parquet_rows(Path(old["sources"]["path"]), legacy.SOURCE_SCHEMA)
        if any(left != right for left, right in zip_longest(expected_sources(), observed)):
            raise ValueError("Legacy sources renumber, omit, or alter baseline owners or bags")
        expected = db.execute("SELECT query_id,kind,value,searchable FROM prepared.queries ORDER BY query_id")
        observed = _parquet_rows(Path(old["baseline_queries"]["path"]), legacy.QUERY_SCHEMA)
        if any(left != right for left, right in zip_longest(expected, observed)):
            raise ValueError("Legacy baseline query export differs from the immutable query database")
    coverage = scan_io._query_rows(database)
    if coverage != inputs["scan"]["query_coverage"]:
        raise ValueError("Baseline database query coverage differs from the completed scan")
    runner.write_json(
        marker,
        {
            "schema": "bounded_package_source_validation/v1",
            "complete": True,
            "request_sha256": signature,
            "population": preparation["population"],
            "source_counts": old["source_counts"],
            "original_query_coverage": coverage,
            "baseline_max_query_id": maximum_query_id,
        },
    )


def _generation_jobs(output: Path, old: dict, signature: str, memory_gb: int, seconds: float) -> Iterator[dict]:
    common = {"output": str(output), "request_sha256": signature, "progress_seconds": seconds}
    for group in old["groups"]:
        yield {
            **common,
            "group": group["group"],
            "kind": "sequence",
            "part": 0,
            "legacy_group": group,
            "sequence_groups": old["query_groups"],
            "source_count": old["source_counts"]["sequence"],
            "baseline_queries": old["baseline_queries"],
            "memory_gb": memory_gb,
        }
    buffers = [[] for _ in range(BAG_GROUPS)]
    numbers = [0] * BAG_GROUPS

    def job(index: int) -> dict:
        rows, buffers[index] = buffers[index], []
        number = numbers[index]
        numbers[index] += 1
        return {
            **common,
            "group": old["query_groups"] + index,
            "kind": "bag",
            "part": number,
            "rows": rows,
        }

    for source_id, kind, value, _ in _parquet_rows(Path(old["sources"]["path"]), legacy.SOURCE_SCHEMA):
        if kind == "bag":
            index = (source_id - old["source_counts"]["sequence"] - 1) % BAG_GROUPS
            buffers[index].append((source_id, value))
            if len(buffers[index]) == BAG_PART_SIZE:
                yield job(index)
    for index, rows in enumerate(buffers):
        if rows:
            yield job(index)


def _sequence_aliases(job: dict, writer: pq.ParquetWriter, root: Path) -> tuple[dict, list[tuple], int]:
    old = job["legacy_group"]
    progress = original._Progress(job["progress_seconds"])
    with progress.blocking(f"validating legacy sequence group {job['group']}"):
        database = runner.check_identity(old["database"], digest=True)
        runner.check_identity(old["cached"], digest=True)
    count = 0
    sources = range(job["group"] + 1, job["source_count"] + 1, job["sequence_groups"])
    # Primary-key intervals skip all depth-three and bag rows without scanning
    # the multi-billion-row legacy population or regenerating sequence aliases.
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA cache_size=-16384")
        for source_id in sources:
            lower = legacy_rules.encode_query_id(source_id, 2, 0)
            upper = legacy_rules.encode_query_id(source_id, 3, 0)
            cursor = db.execute(
                "SELECT query_id,kind,value,searchable FROM queries WHERE query_id>=? AND query_id<? ORDER BY query_id",
                (lower, upper),
            )
            while rows := cursor.fetchmany(legacy.BATCH_SIZE):
                if any(kind != "sequence" or searchable != 1 for _, kind, _, searchable in rows):
                    raise ValueError("Legacy depth-two source interval contains a non-sequence query")
                writer.write_table(legacy._table(rows, legacy.QUERY_SCHEMA))
                count += len(rows)
            progress.emit("Reused sequence group {}: {:,} delta aliases", job["group"], count)
    if count != old["delta_counts"]["by_depth"]["2"]["sequence"]:
        raise ValueError("Legacy depth-two sequence delta census is not exhaustive")
    with (
        legacy._connect(root, job["memory_gb"], 1) as db,
        progress.blocking(f"projecting cached sequence group {job['group']}"),
    ):
        db.read_parquet(old["cached"]["path"]).create_view("cached")
        db.read_parquet(job["baseline_queries"]["path"]).create_view("baseline")
        db.execute(
            "CREATE TEMP TABLE selected AS SELECT * FROM cached "
            "WHERE ((expanded_query_id >> 30)&3)=2 AND (expanded_query_id >> 32)<=?",
            [job["source_count"]],
        )
        if db.execute(
            "SELECT 1 FROM selected c LEFT JOIN baseline b ON c.old_query_id=b.query_id "
            "WHERE b.query_id IS NULL OR b.kind<>'sequence' OR b.searchable<>1 "
            "OR (c.expanded_query_id >> 32)<1 OR ((c.expanded_query_id >> 32)-1)%?<>? LIMIT 1",
            [job["sequence_groups"], job["group"]],
        ).fetchone():
            raise ValueError("Legacy cached sequence aliases have invalid sources or baseline targets")
        cursor = db.execute(
            "SELECT c.expanded_query_id AS query_id,b.kind,b.value,b.searchable::INTEGER AS searchable "
            "FROM selected c JOIN baseline b ON c.old_query_id=b.query_id"
        )
        while rows := cursor.fetchmany(legacy.BATCH_SIZE):
            writer.write_table(legacy._table(rows, legacy.QUERY_SCHEMA))
            count += len(rows)
    if count != old["generated_counts"]["by_depth"]["2"]["sequence"]:
        raise ValueError("Legacy depth-two cached plus delta alias census is not exhaustive")
    counts = legacy._counts()
    legacy._add_count(counts, "sequence", 2, searchable=True, count=count)
    return counts, [], len(sources)


def _bag_aliases(job: dict, writer: pq.ParquetWriter) -> tuple[dict, list[tuple], int]:
    counts, bag_rows, buffer = legacy._counts(), [], []
    for source_id, value in job["rows"]:
        first_unsearchable, previous_depth, ordinal = 0, 0, 0
        for depth, variant, searchable in rules.bag_variants(value):
            if depth != previous_depth:
                previous_depth, ordinal = depth, 0
            query_id = legacy_rules.encode_query_id(source_id, depth, ordinal)
            ordinal += 1
            buffer.append((query_id, "bag", variant, int(searchable)))
            legacy._add_count(counts, "bag", depth, searchable)
            if not searchable and not first_unsearchable:
                first_unsearchable = depth
            if len(buffer) >= legacy.BATCH_SIZE:
                writer.write_table(legacy._table(buffer, legacy.QUERY_SCHEMA))
                buffer.clear()
        bag_rows.append((source_id, first_unsearchable))
    if buffer:
        writer.write_table(legacy._table(buffer, legacy.QUERY_SCHEMA))
    return counts, bag_rows, len(job["rows"])


def _generate_part(job: dict) -> dict:
    root = Path(job["output"]) / "generation" / f"{job['group']:04d}"
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{job['kind']}-{job['part']:06d}"
    marker = root / f"{stem}.json"
    signature = legacy._fingerprint(job)
    saved = legacy._read_stage(marker, signature, ("queries", "bag_completeness"))
    if saved is not None:
        return saved
    query_path, bag_path = root / f"{stem}.parquet", root / f"{stem}.bags.parquet"
    partial = query_path.with_suffix(".parquet.partial")
    with pq.ParquetWriter(partial, legacy.QUERY_SCHEMA, compression="zstd") as writer:
        if job["kind"] == "sequence":
            counts, bag_rows, source_count = _sequence_aliases(job, writer, root)
        else:
            counts, bag_rows, source_count = _bag_aliases(job, writer)
    partial.replace(query_path)
    if job["kind"] == "sequence":
        with legacy._connect(root, job["memory_gb"], 1) as db:
            db.read_parquet(str(query_path)).create_view("aliases")
            if db.execute(
                "SELECT 1 FROM aliases GROUP BY (query_id >> 32) "
                "HAVING min(query_id & 1073741823)<>0 "
                "OR max(query_id & 1073741823)+1<>count(*) OR count(DISTINCT query_id)<>count(*) LIMIT 1"
            ).fetchone():
                raise ValueError("Legacy cached/delta sequence aliases overlap or have ordinal gaps")
    partial = bag_path.with_suffix(".parquet.partial")
    pq.write_table(
        legacy._table(bag_rows, legacy.COMPLETENESS_SCHEMA)
        if bag_rows
        else pa.Table.from_batches([], schema=legacy.COMPLETENESS_SCHEMA),
        partial,
        compression="zstd",
    )
    partial.replace(bag_path)
    saved = {
        "schema": "bounded_package_generation_part/v1",
        "complete": True,
        "request_sha256": signature,
        "preparation_request_sha256": job["request_sha256"],
        "group": job["group"],
        "kind": job["kind"],
        "part": job["part"],
        "source_count": source_count,
        "queries": runner.identity(query_path),
        "bag_completeness": runner.identity(bag_path),
        "generated_counts": counts,
    }
    runner.write_json(marker, saved)
    return saved


def _generate(  # noqa: PLR0913 -- independent immutable inputs and allocation controls
    output: Path, old: dict, parameters: dict, cpus: list[int], signature: str, progress: original._Progress
) -> list[dict]:
    concurrent = min(len(cpus), parameters["memory_gb"])
    jobs = iter(_generation_jobs(output, old, signature, parameters["memory_gb"] // concurrent, progress.seconds))
    context = multiprocessing.get_context("spawn")
    results, pending, exhausted = [], set(), False
    with ProcessPoolExecutor(
        max_workers=concurrent,
        mp_context=context,
        initializer=legacy._initialize,
        initargs=(context.Value("i", 0), tuple((cpu,) for cpu in cpus[:concurrent])),
    ) as pool:
        while pending or not exhausted:
            while len(pending) < 2 * concurrent and not exhausted:
                try:
                    pending.add(pool.submit(_generate_part, next(jobs)))
                except StopIteration:
                    exhausted = True
            if pending:
                completed, pending = wait(pending, timeout=progress.seconds, return_when=FIRST_COMPLETED)
                results.extend(future.result() for future in completed)
                progress.emit(
                    "Bounded preparation: {} generation parts committed; {} active", len(results), len(pending)
                )
    if sum(record["source_count"] for record in results) != old["source_counts"]["total"]:
        raise ValueError("Bounded generation did not cover the complete original source population")
    return sorted(results, key=lambda record: (record["group"], record["part"]))


def _bind_groups(groups: list[dict], old: dict) -> list[dict]:
    for group in groups:
        number = group["group"]
        sequence = number < old["query_groups"]
        group.update({"kind": "sequence" if sequence else "bag", "legacy_group": number if sequence else None})
        if sequence:
            previous = old["groups"][number]
            group["legacy_database"] = previous["database"]
            expected = previous["generated_counts"]["by_depth"]["2"]["sequence"]
            delta = previous["delta_counts"]["by_depth"]["2"]["sequence"]
            if (group["generated_counts"]["total"], group["delta_counts"]["total"], group["cached_rows"]) != (
                expected,
                delta,
                expected - delta,
            ):
                raise ValueError("Bounded routing changed the legacy depth-two sequence delta/cached domain")
    return groups


def prepare(  # noqa: C901, PLR0912, PLR0913, PLR0915 -- staged resumable preparation contract
    source: Path, expanded: Path, output: Path, workers: int, memory_gb: int, progress_seconds: float = 60
) -> dict:
    """Prepare all original owners' depth-two sequences and bounded bag aliases.

    Parameters
    ----------
    source : pathlib.Path
        Immutable baseline run root with complete preparation, scan and reduction.
    expanded : pathlib.Path
        Immutable old expanded run root. Its prepared sequence aliases, source
        IDs and exact baseline export are reused; its old bag rewrites are not.
    output : pathlib.Path
        New preparation directory, or the same directory to resume this request.
    workers : int
        Logical CPUs within the current Slurm allocation. Pending tasks and
        DuckDB concurrency are bounded by this number and the memory budget.
    memory_gb : int
        Total DuckDB memory budget, divided between concurrent workers. SQLite
        cursors and Arrow writers stream fixed-size batches; owners are not copied.
    progress_seconds : float, default=60
        Progress and blocking-operation heartbeat interval.

    Returns
    -------
    dict
        Complete ``bounded_package_preparation/v1`` manifest. Production retains
        32 legacy sequence groups and adds eight bag groups. Tiny immutable
        fixtures retain their own legacy group count, also plus eight bag groups.

    Notes
    -----
    The source census is checked against the bound ownership database, never a
    hard-coded cohort size. Query aliases are never capped or globally deduplicated.
    Cached aliases route to baseline query IDs, not legacy taxonomic assignments.
    All heavyweight operations require a compute allocation. Committed parts and
    routing/import groups are identity-checked on restart; incomplete files are
    atomically replaced without changing frozen inputs.
    """
    started = time.monotonic()
    progress = original._Progress(progress_seconds)
    if any(type(value) is not int or value < 1 for value in (workers, memory_gb)):
        raise ValueError("workers and memory_gb must be positive integers")
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Bounded preparation must run inside a Slurm compute allocation")
    source, expanded, output = (Path(path).resolve() for path in (source, expanded, output))
    for frozen in (source, expanded):
        if output == frozen or output.is_relative_to(frozen) or frozen.is_relative_to(output):
            raise ValueError("Bounded output must not overlap either immutable source root")
    topology = scan_io._topology(workers)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another bounded preparer owns this output directory") from error
        checks = serial._Identities()
        with progress.blocking("validating immutable bounded preparation inputs"):
            inputs = _load_inputs(source, expanded, checks)
        preparation, old = inputs["preparation"], inputs["legacy"]
        parameters = {
            "workers": workers,
            "memory_gb": memory_gb,
            "progress_seconds": progress_seconds,
            "sequence_groups": old["query_groups"],
            "bag_groups": BAG_GROUPS,
            "query_groups": old["query_groups"] + BAG_GROUPS,
            "bag_part_size": BAG_PART_SIZE,
        }
        bindings = {
            name: inputs[name]
            for name in (
                "source_preparation",
                "source_scan",
                "source_reduction",
                "legacy_preparation",
                "legacy_scan_root",
            )
        }
        request = {
            "schema": "bounded_package_preparation_request/v1",
            "scientific_model": rules.MODEL,
            "policy": rules.POLICY,
            **bindings,
            "source_database": preparation["database"],
            "parameters": parameters,
            "producers": _producers(),
            "libraries": {"duckdb": duckdb.__version__, "pyarrow": pa.__version__},
        }
        request_path = output / "REQUEST.json"
        if request_path.exists():
            if runner.read_json(request_path) != request:
                raise ValueError("Bounded preparation input, producer, or parameter drift on resume")
        else:
            if any(path.name != ".prepare.lock" for path in output.iterdir()):
                raise ValueError("New bounded preparation output must be empty")
            runner.write_json(request_path, request)
        signature = legacy._fingerprint(request)
        manifest_path = output / "PREPARATION.json"
        saved = legacy._read_stage(manifest_path, signature, ("sources", "baseline_queries", "bag_completeness"))
        if saved is not None:
            for group in saved["groups"]:
                legacy._checked_outputs(group, ("database", "cached"))
            checks.recheck()
            return saved
        with progress.blocking("checking original owners, deterministic source IDs and exact baseline queries"):
            _validate_exports(output, inputs, checks, signature)
        parts = _generate(output, old, parameters, topology["worker_cpus"], signature, progress)
        groups = _bind_groups(
            legacy._groups(output, old, parts, parameters, topology["worker_cpus"], signature, progress), old
        )
        with progress.blocking("publishing bounded bag completeness"):
            completeness = legacy._bag_completeness(output, parts, old, memory_gb, signature, workers)
        generated = legacy._sum_counts([group["generated_counts"] for group in groups])
        delta = legacy._sum_counts([group["delta_counts"] for group in groups])
        cached = sum(group["cached_rows"] for group in groups)
        if generated["total"] != delta["total"] + cached:
            raise ValueError("Bounded cached/delta aliases are not exhaustive")
        if generated["by_depth"]["3"]["total"]:
            raise ValueError("Bounded generation contains forbidden depth-three aliases")
        checks.recheck()
        for record in request["producers"].values():
            runner.check_identity(record)
        manifest = {
            "schema": "bounded_package_preparation/v1",
            "complete": True,
            "scientific_model": rules.MODEL,
            "policy": rules.POLICY,
            **bindings,
            "source_database": preparation["database"],
            "request_sha256": signature,
            "request": runner.identity(request_path),
            "references": preparation["references"],
            "auxiliary_taxonomy": preparation["auxiliary_taxonomy"],
            "population": preparation["population"],
            "sources": old["sources"],
            "baseline_queries": old["baseline_queries"],
            "source_counts": old["source_counts"],
            "original_query_coverage": old["original_query_coverage"],
            "query_groups": parameters["query_groups"],
            "sequence_groups": old["query_groups"],
            "bag_groups": BAG_GROUPS,
            "parameters": parameters,
            "producers": request["producers"],
            "groups": groups,
            "bag_completeness": completeness,
            "generated_counts": generated,
            "delta_counts": delta,
            "cached_rows": cached,
            "generation_parts": len(parts),
            "count_proof": {
                "all_sources_retained": sum(part["source_count"] for part in parts),
                "all_owners_retained": preparation["population"]["owners"],
                "all_norms_retained": preparation["population"]["norms"],
                "legacy_sequence_depth2_generated": old["generated_counts"]["by_depth"]["2"]["sequence"],
                "legacy_sequence_depth2_delta": old["delta_counts"]["by_depth"]["2"]["sequence"],
                "cached_plus_delta_equals_generated": True,
                "baseline_query_ids_below_2pow32": True,
            },
            "execution": {"topology": topology, "libraries": request["libraries"]},
            "elapsed_seconds": time.monotonic() - started,
        }
        runner.write_json(manifest_path, manifest)
        progress.emit(
            "Bounded preparation complete: {:,} aliases, {:,} cached, {:,} delta in {} groups",
            generated["total"],
            cached,
            delta["total"],
            len(groups),
            stage=True,
        )
        return manifest
