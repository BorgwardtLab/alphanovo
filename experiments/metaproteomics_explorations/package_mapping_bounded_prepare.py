"""Prepare bounded aliases without changing frozen source IDs or sequence groups."""

import fcntl
import multiprocessing
import os
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import file_relations as relations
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


def _load_inputs(source: Path, checks: serial._Identities) -> dict:
    preparation, scan, prepared_id, scan_id = serial._validate_manifests(
        source / "preparation", source / "scan", checks
    )
    for record in preparation["files"].values():
        checks.check(record, digest=True)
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
    return {
        "preparation": preparation,
        "scan": scan,
        "source_preparation": prepared_id,
        "source_scan": scan_id,
        "source_reduction": reduction_id,
    }


def _validate_exports(output: Path, inputs: dict, checks: serial._Identities, signature: str) -> None:
    marker = output / "SOURCE_VALIDATION.json"
    if legacy._read_stage(marker, signature, ()) is not None:
        return
    preparation, old = inputs["preparation"], inputs["baseline"]
    serial._validate_prepared_files(preparation, checks)
    queries = Path(preparation["files"]["queries.parquet"]["path"])
    maximum_query_id = max((row[0] for row in scan_io.query_rows(queries)), default=0)
    if maximum_query_id >= 1 << 32:
        raise ValueError("Baseline query IDs overlap the encoded alias domain")
    observed = _parquet_rows(Path(old["sources"]["path"]), legacy.SOURCE_SCHEMA)
    expected = legacy._source_rows(preparation, output, 1)
    if any(left != right for left, right in zip_longest(expected, observed)):
        raise ValueError("Expanded sources renumber, omit, or alter baseline owners or bags")
    observed_queries = _parquet_rows(Path(old["baseline_queries"]["path"]), legacy.QUERY_SCHEMA)
    for left, right in zip_longest(scan_io.query_rows(queries), observed_queries):
        if left != right:
            raise ValueError("Expanded baseline query export differs from the immutable query files")
        maximum_query_id = left[0]
    if maximum_query_id >= 1 << 32:
        raise ValueError("Baseline query IDs overlap the encoded alias domain")
    coverage = scan_io.query_coverage(queries)
    if coverage != inputs["scan"]["query_coverage"]:
        raise ValueError("Baseline query coverage differs from the completed scan")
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
    sequence_groups = old["query_groups"]
    buffers = [[] for _ in range(sequence_groups + BAG_GROUPS)]
    numbers = [0] * len(buffers)

    def job(index: int, kind: str) -> dict:
        rows, buffers[index] = buffers[index], []
        number = numbers[index]
        numbers[index] += 1
        return {**common, "group": index, "kind": kind, "part": number, "rows": rows}

    for source_id, kind, value, _ in _parquet_rows(Path(old["sources"]["path"]), legacy.SOURCE_SCHEMA):
        index = (
            (source_id - 1) % sequence_groups
            if kind == "sequence"
            else sequence_groups + (source_id - old["source_counts"]["sequence"] - 1) % BAG_GROUPS
        )
        buffers[index].append((source_id, value))
        if len(buffers[index]) == (legacy.PART_SIZES["sequence"] if kind == "sequence" else BAG_PART_SIZE):
            yield job(index, kind)
    for index, rows in enumerate(buffers):
        if rows:
            yield job(index, "sequence" if index < sequence_groups else "bag")


def _sequence_aliases(job: dict, writer: pq.ParquetWriter) -> tuple[dict, list[tuple], int]:
    counts, buffer = legacy._counts(), []
    for source_id, value in job["rows"]:
        for ordinal, (depth, variant) in enumerate(
            legacy_rules.sequence_variants(value, legacy._SWAP_TABLE, max_depth=2)
        ):
            query_id = legacy_rules.encode_query_id(source_id, depth, ordinal)
            buffer.append((query_id, "sequence", variant, True))
            legacy._add_count(counts, "sequence", depth, searchable=True)
            if len(buffer) >= legacy.BATCH_SIZE:
                writer.write_table(legacy._table(buffer, legacy.QUERY_SCHEMA))
                buffer.clear()
    if buffer:
        writer.write_table(legacy._table(buffer, legacy.QUERY_SCHEMA))
    return counts, [], len(job["rows"])


def _bag_aliases(job: dict, writer: pq.ParquetWriter) -> tuple[dict, list[tuple], int]:
    counts, bag_rows, buffer = legacy._counts(), [], []
    for source_id, value in job["rows"]:
        first_unsearchable, previous_depth, ordinal = 0, 0, 0
        for depth, variant, searchable in rules.bag_variants(value):
            if depth != previous_depth:
                previous_depth, ordinal = depth, 0
            query_id = legacy_rules.encode_query_id(source_id, depth, ordinal)
            ordinal += 1
            buffer.append((query_id, "bag", variant, bool(searchable)))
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
    with TemporaryDirectory(prefix="bounded-generation-") as directory:
        private = Path(directory)
        temporary = private / "queries.parquet"
        with pq.ParquetWriter(temporary, legacy.QUERY_SCHEMA, compression="zstd") as writer:
            if job["kind"] == "sequence":
                counts, bag_rows, source_count = _sequence_aliases(job, writer)
            else:
                counts, bag_rows, source_count = _bag_aliases(job, writer)
        complete = private / "bags.parquet"
        pq.write_table(
            legacy._table(bag_rows, legacy.COMPLETENESS_SCHEMA)
            if bag_rows
            else pa.Table.from_batches([], schema=legacy.COMPLETENESS_SCHEMA),
            complete,
            compression="zstd",
        )
        relations._publish(temporary, query_path)
        relations._publish(complete, bag_path)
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


def _bind_groups(groups: list[dict], baseline: dict) -> list[dict]:
    for group in groups:
        group["kind"] = "sequence" if group["group"] < baseline["query_groups"] else "bag"
    return groups


def prepare(  # noqa: C901, PLR0913, PLR0915 -- input-bound stage publication
    source: Path, output: Path, workers: int, memory_gb: int, progress_seconds: float = 60, sequence_groups: int = 32
) -> dict:
    """Prepare complete depth-two and finite bag aliases directly from the baseline.

    The baseline owner/form/bag graph supplies deterministic source IDs. Exact
    searchable aliases reuse baseline query evidence; every other alias remains
    explicit in typed scanner files. Completed parts are checked on resume.
    """
    started = time.monotonic()
    progress = original._Progress(progress_seconds)
    if any(type(value) is not int or value < 1 for value in (workers, memory_gb, sequence_groups)):
        raise ValueError("workers, memory_gb and sequence_groups must be positive integers")
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Bounded preparation must run inside a Slurm compute allocation")
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Bounded output must not overlap its immutable source root")
    topology = scan_io._topology(workers)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another bounded preparer owns this output directory") from error
        checks = serial._Identities()
        inputs = _load_inputs(source, checks)
        preparation = inputs["preparation"]
        parameters = {
            "workers": workers,
            "memory_gb": memory_gb,
            "progress_seconds": progress_seconds,
            "sequence_groups": sequence_groups,
            "bag_groups": BAG_GROUPS,
            "query_groups": sequence_groups + BAG_GROUPS,
            "bag_part_size": BAG_PART_SIZE,
        }
        bindings = {name: inputs[name] for name in ("source_preparation", "source_scan", "source_reduction")}
        request = {
            "schema": "bounded_package_preparation_request/v1",
            "scientific_model": rules.MODEL,
            "policy": rules.POLICY,
            **bindings,
            "source_files": preparation["files"],
            "parameters": parameters,
            "producers": _producers(),
            "libraries": {"pyarrow": pa.__version__},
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
        saved = legacy._read_stage(
            manifest_path, signature, ("sources", "baseline_queries", "baseline_keys", "bag_completeness")
        )
        if saved is not None:
            for group in saved["groups"]:
                legacy._checked_outputs(group, ("queries", "cached"))
            checks.recheck()
            return saved
        baseline = legacy._baseline_export(output, preparation, inputs["scan"], checks, signature, progress, memory_gb)
        baseline = {**baseline, "query_groups": sequence_groups}
        parts = _generate(output, baseline, parameters, topology["worker_cpus"], signature, progress)
        groups = _bind_groups(
            legacy._groups(output, baseline, parts, parameters, topology["worker_cpus"], signature, progress), baseline
        )
        completeness = legacy._bag_completeness(output, parts, baseline, memory_gb, signature, workers)
        generated = legacy._sum_counts([group["generated_counts"] for group in groups])
        delta = legacy._sum_counts([group["delta_counts"] for group in groups])
        cached = sum(group["cached_rows"] for group in groups)
        if generated["total"] != delta["total"] + cached or generated["by_depth"]["3"]["total"]:
            raise ValueError("Bounded cached/delta aliases are not exhaustive or contain depth-three aliases")
        checks.recheck()
        for record in request["producers"].values():
            runner.check_identity(record)
        manifest = {
            "schema": "bounded_package_preparation/v1",
            "complete": True,
            "scientific_model": rules.MODEL,
            "policy": rules.POLICY,
            **bindings,
            "source_files": preparation["files"],
            "request_sha256": signature,
            "request": runner.identity(request_path),
            "references": preparation["references"],
            "auxiliary_taxonomy": preparation["auxiliary_taxonomy"],
            "population": preparation["population"],
            "sources": baseline["sources"],
            "baseline_queries": baseline["baseline_queries"],
            "baseline_keys": baseline["baseline_keys"],
            "source_counts": baseline["source_counts"],
            "original_query_coverage": baseline["query_coverage"],
            "query_groups": parameters["query_groups"],
            "sequence_groups": sequence_groups,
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
