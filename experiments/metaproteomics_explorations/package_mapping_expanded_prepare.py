"""Prepare resumable, grouped depth-three aliases from an immutable package scan."""

import fcntl
import hashlib
import json
import multiprocessing
import os
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import suppress
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from alphanovo.utils import anchor_bag_matcher, mass_equivalent, peptides
from experiments.metaproteomics_explorations import file_relations as relations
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
    [("query_id", pa.int64()), ("kind", pa.string()), ("value", pa.string()), ("searchable", pa.bool_())]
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
            "file_relations": relations.__file__,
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
    [checks.check(record) for record in previous["files"].values()]
    route, delta = certificate["coverage"], certificate["delta"]
    checks.check(route["route"], digest=True)
    checks.check(delta["queries"], digest=True)
    if (
        route.get("disjoint_and_complete") is not True
        or route["cached_queries"] + route["uncovered_queries"] != preparation["query_counts"]["searchable"]
        or route["all_searchable_queries"] != preparation["query_counts"]["searchable"]
        or route["unsearchable_queries"] != preparation["query_counts"]["unsearchable"]
        or delta["query_coverage"]["counts"]["searchable"] != route["uncovered_queries"]
        or scan_io.query_coverage(Path(delta["queries"]["path"])) != delta["query_coverage"]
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


def _source_rows(preparation: dict, work: Path, memory_gb: int) -> Iterator[tuple]:
    source_id = 0
    with TemporaryDirectory(prefix="expanded-source-norms-") as scratch:
        schema = pa.schema([("norm", pa.string())])
        norms = relations.external_sort(
            Path(preparation["files"]["owners.parquet"]["path"]),
            Path(scratch) / "norms.parquet",
            ("norm",),
            schema=schema,
            memory_bytes=memory_gb * 1024**3 // 2,
            unique=True,
        )
        for row in relations.scan_rows(norms):
            source_id += 1
            yield source_id, "sequence", row["norm"], None
    queries = Path(preparation["files"]["queries.parquet"]["path"])
    for batch in relations.scan_batches(queries, schema=QUERY_SCHEMA):
        if pc.any(pc.greater_equal(batch.column("query_id"), 1 << 32)).as_py():
            raise ValueError("Baseline query IDs overlap the encoded alias domain")
        for row in batch.filter(pc.equal(batch.column("kind"), "bag")).to_pylist():
            source_id += 1
            yield source_id, "bag", row["value"], row["query_id"]


def _baseline_export(  # noqa: PLR0913 -- independently validated frozen input relations
    output: Path,
    preparation: dict,
    scan: dict,
    checks: serial._Identities,
    request_sha256: str,
    progress: original_queries._Progress,
    memory_gb: int,
) -> dict:
    marker = output / "BASELINE.json"
    saved = _read_stage(marker, request_sha256, ("sources", "baseline_queries", "baseline_keys"))
    if saved is not None:
        if (
            saved["query_coverage"] != scan["query_coverage"]
            or saved["population"] != preparation["population"]
            or saved["source_files"] != preparation["files"]
        ):
            raise ValueError("Committed baseline census differs from the frozen source")
        return saved
    with progress.blocking("validating frozen ownership and query census"):
        population = serial._validate_prepared_files(preparation, checks, memory_gb)
        query_path = checks.check(preparation["files"]["queries.parquet"], digest=True)
        coverage = scan_io.query_coverage(query_path)
        if coverage != scan["query_coverage"] or coverage["counts"] != preparation["query_counts"]:
            raise ValueError("Frozen scan and prepared query identities differ")
        source_path = output / "sources.parquet"
        rows = (
            dict(zip(SOURCE_SCHEMA.names, row, strict=True)) for row in _source_rows(preparation, output, memory_gb)
        )
        count = relations.write_rows(source_path, SOURCE_SCHEMA, rows)
        if count != population["norms"] + preparation["query_counts"]["bag"] or count > rules.MAX_SOURCE_ID:
            raise ValueError("Expanded source census is invalid or exceeds its signed64 ID allocation")
        key_schema = pa.schema([("kind", pa.string()), ("value", pa.string()), ("old_query_id", pa.int64())])

        def keys() -> Iterator[pa.RecordBatch]:
            for batch in relations.scan_batches(query_path, schema=QUERY_SCHEMA):
                selected = batch.filter(batch.column("searchable"))
                yield pa.RecordBatch.from_arrays(
                    [selected.column("kind"), selected.column("value"), selected.column("query_id")], schema=key_schema
                )

        key_path = output / "baseline_keys.parquet"
        relations.sort_relation(keys(), key_schema, ("kind", "value"), key_path, memory_bytes=memory_gb * 1024**3 // 2)
    saved = {
        "schema": "expanded_package_baseline_export/v1",
        "complete": True,
        "request_sha256": request_sha256,
        "population": population,
        "query_coverage": coverage,
        "sources": runner.identity(source_path),
        "baseline_queries": runner.identity(query_path),
        "baseline_keys": runner.identity(key_path),
        "source_files": preparation["files"],
        "source_counts": {"sequence": population["norms"], "bag": preparation["query_counts"]["bag"], "total": count},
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
    started = time.monotonic()
    with TemporaryDirectory(prefix="expanded-generation-") as directory:
        private = Path(directory)
        private_queries = private / "queries.parquet"
        with pq.ParquetWriter(private_queries, QUERY_SCHEMA, compression="zstd") as writer:
            for source_id, value in job["rows"]:
                if job["kind"] == "sequence":
                    variants = (
                        (depth, variant, True) for depth, variant in rules.sequence_variants(value, _SWAP_TABLE)
                    )
                else:
                    variants = rules.bag_variants(value)
                first_unsearchable, previous_depth, ordinal = 0, 0, 0
                for depth, variant, searchable in variants:
                    if depth != previous_depth:
                        previous_depth, ordinal = depth, 0
                    query_id = rules.encode_query_id(source_id, depth, ordinal)
                    ordinal += 1
                    buffer.append((query_id, job["kind"], variant, bool(searchable)))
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
        private_bags = private / "bags.parquet"
        pq.write_table(
            _table(bag_rows, COMPLETENESS_SCHEMA)
            if bag_rows
            else pa.Table.from_batches([], schema=COMPLETENESS_SCHEMA),
            private_bags,
            compression="zstd",
        )
        relations._publish(private_queries, query_path)
        relations._publish(private_bags, bag_path)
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


def _batch_counts(counts: dict, batch: pa.RecordBatch) -> None:
    ids = batch.column("query_id").to_numpy(zero_copy_only=False)
    table = pa.Table.from_arrays(
        [
            batch.column("kind"),
            pa.array((ids >> 30) & 3, type=pa.int32()),
            batch.column("searchable"),
            pa.repeat(1, batch.num_rows),
        ],
        names=["kind", "depth", "searchable", "weight"],
    )
    for row in table.group_by(["kind", "depth", "searchable"]).aggregate([("weight", "sum")]).to_pylist():
        _add_count(counts, row["kind"], row["depth"], row["searchable"], row["weight_sum"])


def _route_group(root: Path, job: dict, progress: original_queries._Progress) -> dict:
    runner.check_identity(job["baseline_queries"])
    runner.check_identity(job["baseline_keys"])
    for part in job["parts"]:
        _checked_outputs(part, ("queries", "bag_completeness"))
    signature = _fingerprint(
        {
            "request_sha256": job["request_sha256"],
            "group": job["group"],
            "parts": [record["queries"] for record in job["parts"]],
            "baseline_keys": job["baseline_keys"],
        }
    )
    saved = _read_stage(root / "ROUTING.json", signature, ("cached", "delta"))
    if saved is not None:
        return saved
    cached, delta = root / "cached.parquet", root / "delta.parquet"
    budget = job["memory_gb"] * 1024**3 // 2
    generated, delta_counts, cached_rows = _counts(), _counts(), 0
    key_schema = pa.schema([("kind", pa.string()), ("value", pa.string()), ("old_query_id", pa.int64())])
    with (
        TemporaryDirectory(prefix="expanded-routing-") as scratch,
        progress.blocking(f"routing query group {job['group']}"),
    ):
        private = Path(scratch)
        aliases = relations.external_sort(
            [Path(record["queries"]["path"]) for record in job["parts"]],
            private / "aliases_by_value.parquet",
            ("kind", "value"),
            schema=QUERY_SCHEMA,
            memory_bytes=budget,
        )
        baseline = relations.Relation(
            (Path(job["baseline_keys"]["path"]),),
            key_schema,
            ("kind", "value"),
            pq.ParquetFile(job["baseline_keys"]["path"]).metadata.num_rows,
        )
        joined_schema = pa.schema([*QUERY_SCHEMA, pa.field("old_query_id", pa.int64())])
        routed = relations.merge_join(
            aliases, baseline, ("kind", "value"), ("kind", "value"), joined_schema, how="left", memory_bytes=budget
        )
        unsorted_cached, unsorted_delta = private / "cached_unsorted.parquet", private / "delta_unsorted.parquet"
        cache_schema = pa.schema([("expanded_query_id", pa.int64()), ("old_query_id", pa.int64())])
        with (
            pq.ParquetWriter(unsorted_cached, cache_schema, compression="zstd") as cache_writer,
            pq.ParquetWriter(unsorted_delta, QUERY_SCHEMA, compression="zstd") as delta_writer,
        ):
            for batch in routed:
                _batch_counts(generated, batch.select(QUERY_SCHEMA.names))
                selected = pc.and_(pc.is_valid(batch.column("old_query_id")), batch.column("searchable"))
                hit = batch.filter(selected)
                cached_rows += hit.num_rows
                cache_writer.write_batch(
                    pa.RecordBatch.from_arrays(
                        [hit.column("query_id"), hit.column("old_query_id")], schema=cache_schema
                    )
                )
                fresh = batch.filter(pc.invert(selected)).select(QUERY_SCHEMA.names)
                _batch_counts(delta_counts, fresh)
                delta_writer.write_batch(fresh)
        if generated != _sum_counts([record["generated_counts"] for record in job["parts"]]):
            raise ValueError("Exact-query routing duplicated or lost generated aliases")
        relations.external_sort(unsorted_cached, cached, ("expanded_query_id",), memory_bytes=budget)
        relations.external_sort(unsorted_delta, delta, ("query_id",), memory_bytes=budget)
        for path in (unsorted_cached, unsorted_delta, private / "aliases_by_value.parquet"):
            path.unlink()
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
    return saved


def _build_group(job: dict) -> dict:
    root = Path(job["output"]) / "groups" / f"{job['group']:04d}"
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "GROUP.json"
    saved = _read_stage(marker, job["request_sha256"], ("queries", "cached"))
    if saved is not None:
        if saved["group"] != job["group"]:
            raise ValueError("Committed group number differs")
        return saved
    routed = _route_group(root, job, original_queries._Progress(job["progress_seconds"]))
    queries = Path(routed["delta"]["path"])
    coverage = scan_io.query_coverage(queries)
    if coverage["counts"] != {key: routed["delta_counts"][key] for key in COUNT_KEYS}:
        raise ValueError("Published grouped query census differs from routed aliases")
    saved = {
        "schema": "expanded_package_query_group/v1",
        "complete": True,
        "request_sha256": job["request_sha256"],
        "group": job["group"],
        "queries": runner.identity(queries),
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
                    "baseline_keys": baseline["baseline_keys"],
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
    result = relations.external_sort(
        [Path(value) for value in files],
        path,
        ("source_id",),
        schema=COMPLETENESS_SCHEMA,
        memory_bytes=memory_gb * 1024**3 // 2,
    )
    count = result.rows
    previous = 0
    for row in relations.scan_rows(result):
        if row["source_id"] <= previous:
            raise ValueError("Duplicate bag-completeness source")
        previous = row["source_id"]
    if count != baseline["source_counts"]["bag"]:
        raise ValueError("Bag-completeness census differs from the original bag population")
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
        allocation. Grouped native joins and file routing share these CPUs.
    query_groups : int
        Number of bounded scanner inputs. Source ``s`` belongs to group
        ``(s - 1) % query_groups``; aliases are never globally deduplicated.
    memory_gb : int
        Total bounded Arrow working memory, divided across concurrent group imports.
        Generation retains only one source's breadth-first state per worker.
    progress_seconds : float, default=60
        Interval for progress and blocking-stage heartbeat messages.

    Returns
    -------
    dict
        Complete ``expanded_package_preparation/v1`` manifest, published last
        as ``PREPARATION.json``. It binds baseline inputs, source census,
        all group query files, exact cached aliases, and bag completeness.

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
        with progress.blocking("validating complete baseline manifests and file identities"):
            preparation, scan, prepared_id, scan_id = serial._validate_manifests(
                source / "preparation", source / "scan", checks
            )
            [checks.check(record, digest=True) for record in preparation["files"].values()]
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
            "source_files": preparation["files"],
            "parameters": parameters,
            "producers": _producers(),
            "libraries": {"pyarrow": pa.__version__},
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
                _checked_outputs(group, ("queries", "cached"))
            checks.recheck()
            return manifest
        baseline = _baseline_export(output, preparation, scan, checks, request_sha256, progress, memory_gb)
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
            "source_files": preparation["files"],
            "references": preparation["references"],
            "auxiliary_taxonomy": preparation["auxiliary_taxonomy"],
            "population": preparation["population"],
            "parameters": parameters,
            "query_groups": query_groups,
            "producers": request["producers"],
            "sources": baseline["sources"],
            "source_counts": baseline["source_counts"],
            "baseline_queries": baseline["baseline_queries"],
            "baseline_keys": baseline["baseline_keys"],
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
