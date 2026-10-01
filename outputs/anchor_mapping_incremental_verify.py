"""Bounded, full-reference native gold check of an immutable composite mapping."""

import csv
import hashlib
import multiprocessing
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Collection, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing.queues import Queue
from pathlib import Path

import numpy as np
import typer

from experiments.metaproteomics_explorations.artifact_paths import OUTPUT_ROOT
from outputs import anchor_mapping_incremental as incremental
from outputs import anchor_mapping_runner as runner

app = typer.Typer(no_args_is_help=True)
KINDS = ("uniref100", "uhgp90")
STRATA = ("fully_cached", "partial", "delta_only")
SELECTED = frozenset()


@dataclass(frozen=True)
class _VerificationContext:
    report: dict
    preparation: dict
    scan: dict
    output: Path
    engine: Path


@dataclass(frozen=True)
class _Selection:
    query_path: Path
    selected: dict[int, str]
    dense_to_new: list[int]


def initialize_worker(selected: tuple[int, ...], cpu_queue: Queue) -> None:
    """Share only the tiny selection, never the full query table, with workers."""
    global SELECTED  # noqa: PLW0603 -- initialized once per spawned worker, never shared between processes.
    SELECTED = frozenset(selected)
    os.sched_setaffinity(0, {cpu_queue.get()})


def collect_shard(record: dict, selected: Collection[int], rebase: Sequence[int] | None = None) -> tuple[Counter, int]:
    """Hash every source byte and count complete selected witness rows, not sets."""
    path = runner.check_identity(record)
    digest = hashlib.sha256()
    counts = Counter()
    rows = 0
    with path.open("rb") as stream:
        header = stream.readline()
        digest.update(header)
        if header.rstrip(b"\r\n").decode().split("\t") != runner.HIT_HEADER:
            raise ValueError(f"Invalid witness header: {path}")
        for line in stream:
            digest.update(line)
            rows += 1
            identifier = int(line.partition(b"\t")[0])
            if identifier not in selected:
                continue
            fields = line.rstrip(b"\r\n").decode().split("\t")
            if len(fields) != len(runner.HIT_HEADER):
                raise ValueError(f"Malformed selected witness: {path}:{rows + 1}")
            if rebase is not None:
                fields[0] = str(rebase[identifier])
            counts[tuple(fields)] += 1
    if digest.hexdigest() != record["sha256"]:
        raise ValueError(f"Witness SHA256 mismatch: {path}")
    runner.check_identity(record)
    return counts, rows


def collect_composite_shard(record: dict) -> tuple[Counter, int]:
    return collect_shard(record, SELECTED)


def _query_strata(plan: dict) -> dict[str, np.ndarray]:
    total = plan["counts"]["new_searchable_patterns"]
    cached = np.zeros(total, dtype=np.bool_)
    delta = np.zeros(total, dtype=np.bool_)
    routes = np.load(runner.check_identity(plan["files"]["routes.npy"], digest=True), mmap_mode="r")
    delta_ids = np.load(runner.check_identity(plan["files"]["delta_to_new.npy"], digest=True), mmap_mode="r")
    if routes.ndim != 2 or routes.shape[1] != 3 or delta_ids.ndim != 1:
        raise ValueError("Invalid routing array shapes")
    for ids in (routes[:, 0], delta_ids):
        if ids.size and (ids.min() < 0 or ids.max() >= total):
            raise ValueError("Routing identifiers exceed the prepared native population")
    cached[routes[:, 0]] = True
    delta[delta_ids] = True
    if not np.all(cached | delta):
        raise ValueError("Plan leaves native queries without cached or delta coverage")
    return {
        "fully_cached": np.flatnonzero(cached & ~delta),
        "partial": np.flatnonzero(cached & delta),
        "delta_only": np.flatnonzero(~cached & delta),
    }


def select_queries(plan: dict, count: int, seed: int) -> tuple[dict[int, str], dict, dict]:
    """Round-robin quotas ensure every present coverage stratum is sampled."""
    total = plan["counts"]["new_searchable_patterns"]
    groups = _query_strata(plan)
    available = {name: len(ids) for name, ids in groups.items()}
    if count < sum(bool(size) for size in available.values()):
        raise ValueError("Selection size must cover every present stratum")
    quotas = dict.fromkeys(STRATA, 0)
    remaining = min(count, total)
    while remaining:
        for name in STRATA:
            if remaining and quotas[name] < available[name]:
                quotas[name] += 1
                remaining -= 1
    generator = random.Random(seed)  # noqa: S311 -- seeded scientific sampling must be reproducible.
    selected = {}
    for name in STRATA:
        for offset in generator.sample(range(available[name]), quotas[name]):
            selected[int(groups[name][offset])] = name
    if not selected:
        raise ValueError("No searchable native queries to verify")
    return dict(sorted(selected.items())), available, quotas


def write_selection(source: Path, destination: Path, selected: dict[int, str]) -> list[int]:
    dense_to_new = []
    with destination.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(runner.QUERY_HEADER)
        for row in incremental.query_rows(source):
            original = int(row[0])
            if original in selected:
                writer.writerow([len(dense_to_new), *row[1:]])
                dense_to_new.append(original)
    if set(dense_to_new) != set(selected):
        raise ValueError("Selected IDs are absent from original prepared queries")
    return dense_to_new


def write_multiset(path: Path, counts: Counter) -> dict:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow([*runner.HIT_HEADER, "multiplicity"])
        for row, multiplicity in sorted(counts.items()):
            writer.writerow([*row, multiplicity])
    return runner.identity(path)


def compare_witnesses(directory: Path, composite: Counter, native: Counter, selected: dict[int, str]) -> dict:
    missing = native - composite
    excess = composite - native
    evidence = directory / "discrepancies.tsv"
    examples = []
    with evidence.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow([*runner.HIT_HEADER, "composite_multiplicity", "native_multiplicity"])
        for row in sorted(missing.keys() | excess.keys()):
            writer.writerow([*row, composite[row], native[row]])
            if len(examples) < 20:
                examples.append(
                    {
                        "witness": dict(zip(runner.HIT_HEADER, row, strict=True)),
                        "composite_multiplicity": composite[row],
                        "native_multiplicity": native[row],
                    }
                )
    by_query = Counter()
    by_stratum = Counter()
    for row, multiplicity in native.items():
        identifier = int(row[0])
        by_query[identifier] += multiplicity
        by_stratum[selected[identifier]] += multiplicity
    return {
        "equal": not missing and not excess,
        "nonvacuous": bool(native),
        "composite_rows": sum(composite.values()),
        "native_rows": sum(native.values()),
        "composite_distinct_witnesses": len(composite),
        "native_distinct_witnesses": len(native),
        "missing_rows": sum(missing.values()),
        "excess_rows": sum(excess.values()),
        "query_native_rows": {str(identifier): by_query[identifier] for identifier in selected},
        "stratum_native_rows": {name: by_stratum[name] for name in STRATA},
        "discrepancies": runner.identity(evidence),
        "discrepancy_examples": examples,
        "composite_multiset": write_multiset(directory / "composite_multiset.tsv", composite),
        "native_multiset": write_multiset(directory / "native_multiset.tsv", native),
    }


def _check_scan_completion(scan: dict) -> None:
    if (
        scan.get("schema") != "anchor_mapping_scan/v1"
        or scan.get("scan_mode") != "composite"
        or not scan.get("complete")
        or not scan.get("execution_complete")
        or scan.get("sample_fraction") != 1.0
        or scan.get("shards", 0) < 1
    ):
        raise ValueError("Expected a completed full-coverage composite scan")


def _check_population(scan: dict, plan: dict, preparation: dict, preparation_identity: dict) -> None:
    if (
        scan.get("scientific_model") != runner.MODEL
        or plan.get("scientific_model") != runner.MODEL
        or scan.get("population") != preparation["population"]
        or plan.get("population") != preparation["population"]
    ):
        raise ValueError("Composite, plan and preparation disagree on scientific population/model")
    if scan.get("preparation_sha256") != preparation_identity["sha256"]:
        raise ValueError("Composite scan does not bind its unchanged preparation")


def _check_reference(kind: str, entry: dict, reference: dict, shards: int) -> None:
    if (
        entry["identity"] != reference
        or not entry.get("complete")
        or not entry.get("execution_complete")
        or len(entry["shard_files"]) != shards
    ):
        raise ValueError(f"Composite reference is incomplete: {kind}")
    paths = [Path(record["path"]).resolve() for record in entry["shard_files"]]
    expected = {Path(entry["directory"]).resolve() / f"shard_{index}.tsv" for index in range(shards)}
    if len(set(paths)) != len(paths) or set(paths) != expected:
        raise ValueError(f"Composite reference shard set differs: {kind}")
    stats_path = runner.check_identity(entry["stats_identity"], digest=True)
    if runner.read_json(stats_path) != entry["stats"]:
        raise ValueError(f"Composite reference statistics differ: {kind}")
    runner.check_identity(reference, digest=True)


def _check_build(scan: dict, plan: dict, engine: Path, build_path: Path) -> tuple[dict, dict, dict]:
    build = runner.read_json(build_path)
    source = runner.identity(runner.HERE / "anchor_mapping_engine.cpp")
    binary = runner.identity(engine)
    if (
        not os.access(engine, os.X_OK)
        or build.get("source_sha256") != source["sha256"]
        or build.get("binary_sha256") != binary["sha256"]
        or plan["engine"]["sha256"] != source["sha256"]
    ):
        raise ValueError("Existing native engine/build/source does not match the plan")
    for key in ("source_sha256", "binary_sha256", "flags"):
        if scan["build"][key] != build[key]:
            raise ValueError(f"Native gold-check build differs from composite build: {key}")
    return build, source, binary


def validate_inputs(
    composite: Path, plan_path: Path, engine: Path, build_path: Path
) -> tuple[dict, dict, dict, dict, dict]:
    plan = runner.read_json(plan_path)
    scan = runner.read_json(composite / "scan.json")
    preparation = runner.checked_preparation(composite)
    if plan.get("schema") != incremental.PLAN_SCHEMA or not plan.get("complete"):
        raise ValueError("Expected a complete incremental PLAN.json")
    _check_scan_completion(scan)
    plan_identity = runner.identity(plan_path)
    if scan.get("provenance", {}).get("plan") != plan_identity:
        raise ValueError("Composite provenance does not bind this PLAN.json identity")
    preparation_identity = runner.identity(composite / "preparation.json")
    _check_population(scan, plan, preparation, preparation_identity)
    for record in plan["inputs"].values():
        runner.check_identity(record, digest=True)
    if plan["inputs"]["new_preparation"]["sha256"] != preparation_identity["sha256"]:
        raise ValueError("Plan is for another new preparation")
    if plan["counts"]["new_searchable_patterns"] != preparation["searchable_patterns"]:
        raise ValueError("Plan changed searchable query population")
    for record in plan["files"].values():
        runner.check_identity(record, digest=True)
    references = {kind: preparation["references"][kind] for kind in KINDS}
    if set(scan["references"]) != set(KINDS) or plan["references"] != references:
        raise ValueError("Both original full references must be preserved")
    for kind in KINDS:
        _check_reference(kind, scan["references"][kind], preparation["references"][kind], scan["shards"])
    build, source, binary = _check_build(scan, plan, engine, build_path)
    return (
        plan,
        scan,
        preparation,
        build,
        {
            "plan": plan_identity,
            "composite_scan": runner.identity(composite / "scan.json"),
            "preparation": preparation_identity,
            "queries": preparation["files"]["queries.tsv"],
            "mass_profile": preparation["files"]["mass_profile.tsv"],
            "engine": binary,
            "engine_source": source,
            "engine_build": runner.identity(build_path),
            "verifier": runner.identity(__file__),
            "runner": runner.identity(runner.__file__),
            "planner_module": runner.identity(incremental.__file__),
        },
    )


def _native_command(
    context: _VerificationContext, selection: _Selection, kind: str, native_directory: Path
) -> list[str]:
    engine, preparation = context.engine, context.preparation
    query_path = selection.query_path
    reference = preparation["references"][kind]
    threads, shards = context.report["execution"]["threads"], context.report["execution"]["native_shards"]
    return [
        str(engine),
        "--queries",
        str(query_path),
        "--mass-profile",
        preparation["files"]["mass_profile.tsv"]["path"],
        "--reference",
        reference["path"],
        "--reference-kind",
        kind,
        "--output",
        str(native_directory),
        "--threads",
        str(threads),
        "--shards",
        str(shards),
        "--sample-fraction",
        "1",
    ]


def _native_statistics(kind: str, native_directory: Path, reference: dict, execution: dict, selected: dict) -> dict:
    threads, shards = execution["threads"], execution["native_shards"]
    stats = runner.read_json(native_directory / "stats.json")
    expected = {
        "reference_kind": kind,
        "size": reference["size"],
        "query_count": len(selected),
        "threads": threads,
        "shards": shards,
        "sample_fraction": 1.0,
        "scan_mode": "full",
        "complete": True,
    }
    for key, value in expected.items():
        if stats.get(key) != value:
            raise ValueError(f"Native completion mismatch {kind}/{key}: {stats.get(key)!r} != {value!r}")
    if Path(stats["path"]).resolve() != Path(reference["path"]).resolve() or stats["records"] <= 0:
        raise ValueError(f"Native scan did not cover the original nonempty reference: {kind}")
    return stats


def _verify_reference(
    kind: str, context: _VerificationContext, selection: _Selection, pool: ProcessPoolExecutor
) -> dict:
    report, preparation, scan, output = context.report, context.preparation, context.scan, context.output
    report_path = output / "verification.json"
    selected, dense_to_new = selection.selected, selection.dense_to_new
    shards = report["execution"]["native_shards"]
    reference = preparation["references"][kind]
    directory = output / kind
    directory.mkdir()
    native_directory = directory / "native"
    command = _native_command(context, selection, kind, native_directory)
    entry = {"identity": reference, "command": command, "execution_complete": False}
    report["references"][kind] = entry
    runner.write_json(report_path, report)
    runner.check_identity(reference)
    with (directory / "native.log").open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)  # noqa: S603 -- engine/build and input identities are validated before execution.
    entry["returncode"] = result.returncode
    entry["log"] = runner.identity(directory / "native.log")
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, command)
    stats = _native_statistics(kind, native_directory, reference, report["execution"], selected)
    runner.check_identity(reference)
    native_records = [runner.identity(native_directory / f"shard_{index}.tsv") for index in range(shards)]
    native_counts = Counter()
    native_rows = 0
    for record in native_records:
        counts, rows = collect_shard(record, range(len(dense_to_new)), dense_to_new)
        native_counts.update(counts)
        native_rows += rows
    if native_rows != sum(native_counts.values()) or native_rows != stats["deduplicated_hits"]:
        raise ValueError(f"Native witnesses contain unexpected IDs or disagree with completion counts: {kind}")
    composite_counts = Counter()
    composite_rows = 0
    for counts, rows in pool.map(collect_composite_shard, scan["references"][kind]["shard_files"]):
        composite_counts.update(counts)
        composite_rows += rows
    comparison = compare_witnesses(directory, composite_counts, native_counts, selected)
    entry.update(
        execution_complete=True,
        stats=stats,
        stats_identity=runner.identity(native_directory / "stats.json"),
        shard_files=native_records,
        comparison=comparison,
        composite_source_shards_checked=len(scan["references"][kind]["shard_files"]),
        composite_source_rows_checked=composite_rows,
    )
    runner.write_json(report_path, report)
    return comparison["stratum_native_rows"]


def _run_verification(context: _VerificationContext, plan_state: dict, queries: int, seed: int) -> None:
    report, preparation, output = context.report, context.preparation, context.output
    report_path = output / "verification.json"
    affinity = report["execution"]["cpu_affinity"]
    bindings = report["inputs"]
    selected, available, quotas = select_queries(plan_state, queries, seed)
    query_path = output / "selected_queries.tsv"
    dense_to_new = write_selection(Path(preparation["files"]["queries.tsv"]["path"]), query_path, selected)
    report["selection"] = {
        "method": "round-robin stratum quotas; seeded Python Random.sample; ascending original IDs",
        "seed": seed,
        "requested": queries,
        "selected": len(selected),
        "available_by_stratum": available,
        "selected_by_stratum": quotas,
        "queries": runner.identity(query_path),
        "dense_to_new": dense_to_new,
        "stratum_by_new_id": {str(identifier): name for identifier, name in selected.items()},
    }
    runner.write_json(report_path, report)
    total_stratum_hits = Counter()
    multiprocessing_context = multiprocessing.get_context("spawn")
    cpu_queue = multiprocessing_context.Queue()
    for cpu in affinity[: report["execution"]["workers"]]:
        cpu_queue.put(cpu)
    with ProcessPoolExecutor(
        max_workers=report["execution"]["workers"],
        mp_context=multiprocessing_context,
        initializer=initialize_worker,
        initargs=(tuple(selected), cpu_queue),
    ) as pool:
        selection = _Selection(query_path, selected, dense_to_new)
        for kind in KINDS:
            total_stratum_hits.update(_verify_reference(kind, context, selection, pool))
    cpu_queue.close()
    for record in bindings.values():
        runner.check_identity(record, digest=True)
    runner.check_identity(report["selection"]["queries"], digest=True)
    report["nonvacuous_by_stratum"] = {name: total_stratum_hits[name] > 0 for name in STRATA if quotas[name]}
    report["passed"] = all(
        entry["comparison"]["equal"] and entry["comparison"]["nonvacuous"] for entry in report["references"].values()
    )
    report["complete"] = True
    report["status"] = "passed" if report["passed"] else "failed"
    if not report["passed"]:
        report["error"] = "Exact witness discrepancy or vacuous reference; inspect per-reference evidence"


@app.command()
def verify(  # noqa: PLR0913 -- retain explicit input and native runtime options for reproducible verification.
    composite: Path = typer.Option(..., help="Completed immutable composite mapping directory."),
    plan: Path = typer.Option(..., help="The composite's bound PLAN.json."),
    output: Path = typer.Option(
        OUTPUT_ROOT / "anchor_mapping_incremental_verification", help="Fresh verification directory; must not exist."
    ),
    queries: int = typer.Option(64, min=1, max=256, help="Maximum selected native queries across all present strata."),
    seed: int = typer.Option(1729, help="Deterministic stratified selection seed."),
    threads: int = typer.Option(8, min=1, help="Native threads, bounded by the allocation's CPU affinity."),
    workers: int = typer.Option(8, min=1, help="Composite shard worker processes, capped to CPU affinity."),
    shards: int = typer.Option(64, min=1, help="Full-reference native byte partitions, not reference sampling."),
    engine: Path = typer.Option(
        runner.BUILD_ROOT / "anchor_mapping_engine", help="Existing unchanged native binary; never rebuilt here."
    ),
    build_metadata: Path = typer.Option(
        runner.BUILD_ROOT / "anchor_mapping_engine.build.json", help="Existing engine build metadata."
    ),
) -> None:
    """On a compute node, compare selected queries over BOTH FULL original references.

    No cohort scan or input mutation is performed. Each selected full witness row,
    including multiplicity, must match; both references must produce real hits.
    A failed comparison exits nonzero and retains evidence.
    """
    composite, plan, output, engine, build_metadata = (
        path.resolve() for path in (composite, plan, output, engine, build_metadata)
    )
    affinity = sorted(os.sched_getaffinity(0))
    if threads > len(affinity):
        raise ValueError("Native threads exceed the allocation's allowed CPU affinity")
    if output.exists() or output.is_relative_to(composite) or output.is_relative_to(plan.parent):
        raise ValueError("Verification output must be fresh and outside the composite and plan directories")
    started = time.perf_counter()
    plan_state, scan, preparation, build, bindings = validate_inputs(composite, plan, engine, build_metadata)
    for record in plan_state["inputs"].values():
        if output.is_relative_to(Path(record["path"]).resolve().parent):
            raise ValueError("Verification output must not be inside an original mapping directory")
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "verification.json"
    report = {
        "schema": "anchor_mapping_incremental_verification/v1",
        "status": "running",
        "complete": False,
        "passed": False,
        "comparison": "Counter of every full witness field after dense-to-new ID rebasing; duplicate rows retained",
        "scope": "deterministic bounded query subset; both complete original references, not full-cohort equivalence proof",
        "inputs": bindings,
        "build": build,
        "references": {},
        "execution": {
            "hostname": platform.node(),
            "python": sys.version,
            "argv": sys.argv,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "cpu_affinity": affinity,
            "threads": threads,
            "requested_workers": workers,
            "workers": min(workers, len(affinity)),
            "native_shards": shards,
        },
    }
    runner.write_json(report_path, report)
    context = _VerificationContext(report, preparation, scan, output, engine)
    try:
        _run_verification(context, plan_state, queries, seed)
    except BaseException as error:
        report.update(status="error", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        runner.write_json(report_path, report)
    typer.echo(f"{report['status']}: {report_path}")
    if not report["passed"]:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
