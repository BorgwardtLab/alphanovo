"""Reuse identical native query coverage without changing the full AN+ population."""

import csv
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import time
import uuid
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing.queues import Queue
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import typer

from experiments.metaproteomics_explorations import file_relations as files
from outputs import anchor_mapping_runner as runner

app = typer.Typer(no_args_is_help=True)
PLAN_SCHEMA = "anchor_mapping_incremental_plan/v1"


@dataclass(frozen=True)
class _NativeSettings:
    threads: int
    shards: int
    fraction: float
    compiler: Path


@dataclass(frozen=True)
class _AssemblyContext:
    output: Path
    threads: int
    pool: ProcessPoolExecutor


def parse_windows(text: str) -> list[tuple[int, int]]:
    """Parse sorted, disjoint closed integer precursor-mass windows.

    Parameters
    ----------
    text : str
        Semicolon-separated ``low:high`` integer pairs.

    Returns
    -------
    list of tuple of int
        Validated closed windows in ascending order.
    """
    windows = [tuple(map(int, item.split(":"))) for item in text.split(";")]
    previous = -1
    for window in windows:
        if len(window) != 2 or window[0] <= previous or window[0] <= 0 or window[1] < window[0]:
            raise ValueError("Mass windows must be positive, sorted and disjoint")
        previous = window[1]
    return windows


def split_coverage(
    wanted: list[tuple[int, int]], covered: list[tuple[int, int]]
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Partition requested closed integer windows into covered and missing masses.

    Parameters
    ----------
    wanted, covered : list of tuple of int
        Sorted, disjoint closed integer windows.

    Returns
    -------
    tuple of list of tuple of int
        Intersection and difference, with no duplicated boundary masses.
    """
    reused, missing = [], []
    start_index = 0
    for low, high in wanted:
        cursor = low
        while start_index < len(covered) and covered[start_index][1] < low:
            start_index += 1
        for cover_low, cover_high in covered[start_index:]:
            if cover_low > high:
                break
            left, right = max(cursor, cover_low), min(high, cover_high)
            if left > right:
                continue
            if cursor < left:
                missing.append((cursor, left - 1))
            reused.append((left, right))
            cursor = right + 1
            if cursor > high:
                break
        if cursor <= high:
            missing.append((cursor, high))
    return reused, missing


def query_rows(path: Path) -> Iterator[list[str]]:
    """Yield native query rows after checking their dense identifier contract.

    Parameters
    ----------
    path : Path
        Prepared native query TSV.

    Yields
    ------
    list of str
        A native query row, including its dense identifier.
    """
    with path.open(newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader) != runner.QUERY_HEADER:
            raise ValueError(f"Invalid native query header: {path}")
        for expected_id, row in enumerate(reader):
            if len(row) != len(runner.QUERY_HEADER) or int(row[0]) != expected_id:
                raise ValueError(f"Invalid native query identifier: {path}")
            yield row


def build_query_plan(old_queries: Path, new_queries: Path, destination: Path) -> dict:
    """Partition every new query between cached coverage and genuinely new masses.

    Parameters
    ----------
    old_queries, new_queries : Path
        Native query files. Engine, mass-profile and reference equivalence must be
        established by the caller before cached hits can be used.
    destination : Path
        Fresh directory for delta queries and read-only routing arrays.

    Returns
    -------
    dict
        Query counts and output identities. This alone is not a scan certificate.
    """
    destination.mkdir(parents=True, exist_ok=False)
    old_index = {}
    old_count = 0
    for row in query_rows(old_queries):
        old_index.setdefault(tuple(row[1:4]), {}).setdefault(row[4], int(row[0]))
        old_count += 1
    counts = Counter(
        dict.fromkeys(
            (
                "new_searchable_patterns",
                "identical_query_patterns",
                "new_kernel_patterns",
                "routing_windows",
                "cached_patterns",
                "delta_patterns",
                "partially_cached_patterns",
                "uncached_patterns",
                "fully_cached_patterns",
            ),
            0,
        ),
        old_searchable_patterns=old_count,
    )
    routes_path = destination / "routes.unsorted.tsv"
    delta_ids = []
    with (
        routes_path.open("w") as route_stream,
        (destination / "delta_queries.tsv").open("w", newline="") as delta_stream,
    ):
        route_writer = csv.writer(route_stream, delimiter="\t", lineterminator="\n")
        delta_writer = csv.writer(delta_stream, delimiter="\t", lineterminator="\n")
        delta_writer.writerow(runner.QUERY_HEADER)
        for row in query_rows(new_queries):
            new_id = int(row[0])
            wanted = parse_windows(row[4])
            remaining = wanted
            candidates = old_index.get(tuple(row[1:4]), {})
            if row[4] in candidates:
                candidates = {row[4]: candidates[row[4]]}
                counts["identical_query_patterns"] += 1
            counts["new_kernel_patterns"] += int(not candidates)
            reused_any = False
            for text, old_id in candidates.items():
                reused, remaining = split_coverage(remaining, parse_windows(text))
                for low, high in reused:
                    route_writer.writerow((old_id, new_id, low, high))
                    counts["routing_windows"] += 1
                reused_any |= bool(reused)
                if not remaining:
                    break
            counts["new_searchable_patterns"] += 1
            if reused_any:
                counts["cached_patterns"] += 1
            if remaining:
                delta_writer.writerow([len(delta_ids), *row[1:4], runner.encode_windows(remaining)])
                delta_ids.append(new_id)
                counts["delta_patterns"] += 1
                counts["partially_cached_patterns" if reused_any else "uncached_patterns"] += 1
            else:
                counts["fully_cached_patterns"] += 1
    del old_index
    _persist_routes(routes_path, destination, old_count, delta_ids, counts["routing_windows"])
    return {
        "counts": dict(counts),
        "files": {
            name: runner.identity(destination / name)
            for name in ("delta_queries.tsv", "routes.npy", "route_offsets.npy", "delta_to_new.npy")
        },
        "routing_columns": ["new_pattern_id", "low", "high"],
        "semantics": "For each new kernel-equivalent query, cached old-query windows and delta windows are disjoint and cover exactly the requested closed integer masses. Different old IDs never supply the same new query/mass twice.",
    }


def _persist_routes(
    routes_path: Path, destination: Path, old_count: int, delta_ids: list[int], routing_windows: int
) -> None:
    if routing_windows:
        routes = np.loadtxt(routes_path, dtype=np.int64, delimiter="\t", ndmin=2)
        routes = routes[np.argsort(routes[:, 0], kind="stable")]
        sizes = np.bincount(routes[:, 0], minlength=old_count)
    else:
        routes = np.empty((0, 4), dtype=np.int64)
        sizes = np.zeros(old_count, dtype=np.int64)
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(sizes)))
    np.save(destination / "routes.npy", routes[:, 1:])
    np.save(destination / "route_offsets.npy", offsets)
    np.save(destination / "delta_to_new.npy", np.asarray(delta_ids, dtype=np.int64))
    routes_path.unlink()


def _coalesced(windows: Iterable) -> list[tuple[int, int]]:
    merged = []
    for lower, upper in windows:
        low, high = int(lower), int(upper)
        if merged and low <= merged[-1][1]:
            raise ValueError("Coverage partitions overlap")
        if merged and low == merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], high)
        else:
            merged.append((low, high))
    if not all(low > 0 and high >= low for low, high in merged):
        raise ValueError("Coverage contains an invalid closed mass interval")
    return merged


def _validate_cached_routes(old_queries: Path, new_keys: list[tuple], routes: np.ndarray, offsets: np.ndarray) -> None:
    for row in query_rows(old_queries):
        old_id, key = int(row[0]), tuple(row[1:4])
        windows = parse_windows(row[4])
        for new_id, low, high in routes[offsets[old_id] : offsets[old_id + 1]]:
            if not 0 <= new_id < len(new_keys) or new_keys[new_id] != key:
                raise ValueError("Cache routing changed the native matching constraints")
            if not any(a <= low <= high <= b for a, b in windows):
                raise ValueError("Cache routing claims an uncomputed mass domain")


def _validate_query_plan(old_queries: Path, new_queries: Path, directory: Path) -> dict:
    new_keys, wanted = [], []
    for row in query_rows(new_queries):
        new_keys.append(tuple(row[1:4]))
        wanted.append(row[4])
    routes = np.load(directory / "routes.npy", mmap_mode="r")
    offsets = np.load(directory / "route_offsets.npy", mmap_mode="r")
    delta_ids = np.load(directory / "delta_to_new.npy", mmap_mode="r")
    _validate_cached_routes(old_queries, new_keys, routes, offsets)
    delta_ranges = []
    delta_count = 0
    for row in query_rows(directory / "delta_queries.tsv"):
        delta_id = int(row[0])
        new_id = int(delta_ids[delta_id])
        if not 0 <= new_id < len(new_keys) or new_keys[new_id] != tuple(row[1:4]):
            raise ValueError("Delta routing changed the native matching constraints")
        delta_ranges.extend((new_id, low, high) for low, high in parse_windows(row[4]))
        delta_count += 1
    if delta_count != len(delta_ids) or len(np.unique(delta_ids)) != len(delta_ids):
        raise ValueError("Delta query identities are not one-to-one")
    covered = np.concatenate((routes, np.asarray(delta_ranges, dtype=np.int64).reshape(-1, 3)))
    covered = covered[np.lexsort((covered[:, 2], covered[:, 1], covered[:, 0]))]
    starts = np.searchsorted(covered[:, 0], np.arange(len(new_keys) + 1))
    for new_id, text in enumerate(wanted):
        actual = _coalesced(covered[starts[new_id] : starts[new_id + 1], 1:])
        if actual != _coalesced(parse_windows(text)):
            raise ValueError(f"Cached plus delta coverage differs from full new query {new_id}")
    return {
        "matching_kernel_identity_checked": True,
        "cached_domains_within_completed_old_queries": True,
        "disjoint_exact_new_window_coverage": True,
        "validated_new_queries": len(new_keys),
        "validated_delta_queries": delta_count,
    }


def _validate_history(old_mapping: Path, old: dict, scan: dict, previous: dict) -> None:
    if (
        not previous["execution_complete"]
        or previous["scan_sha256"] != runner.sha256(old_mapping / "scan.json")
        or previous["preparation_sha256"] != runner.sha256(old_mapping / "preparation.json")
        or not all(previous["reference_search_completeness"].values())
    ):
        raise ValueError("The historical completed reduction does not certify its scan")
    if (
        old["scientific_model"] != runner.MODEL
        or scan["scientific_model"] != runner.MODEL
        or not old["complete"]
        or not scan["complete"]
        or not scan["execution_complete"]
        or scan["sample_fraction"] != 1.0
        or scan["preparation_sha256"] != runner.sha256(old_mapping / "preparation.json")
    ):
        raise ValueError("Reuse requires a complete reference scan bound to the old preparation")


def _validate_profile(preparation: dict) -> None:
    for name in ("queries.tsv", "mass_profile.tsv"):
        runner.check_identity(preparation["files"][name], digest=True)
    with Path(preparation["files"]["mass_profile.tsv"]["path"]).open(newline="") as stream:
        pairs = list(csv.reader(stream, delimiter="\t"))
    parsed = {key: int(value) for key, value in pairs}
    if len(parsed) != len(pairs) or parsed != preparation["profile"]:
        raise ValueError("Recorded profile differs from the native integer key/value input")


def _validate_historical_reference(kind: str, reference: dict, entry: dict, *, shards: int, query_count: int) -> None:
    runner.check_identity(reference, digest=True)
    if not entry["complete"] or not entry["execution_complete"] or entry["identity"] != reference:
        raise ValueError(f"Old reference scan is not complete and identical: {kind}")
    if len(entry["shard_files"]) != shards:
        raise ValueError(f"Old reference scan is missing shards: {kind}")
    runner.check_identity(entry["stats_identity"], digest=True)
    stats = runner.read_json(entry["stats_identity"]["path"])
    if stats != entry["stats"]:
        raise ValueError("Historical native statistics changed")
    for key, value in {
        "complete": True,
        "scan_mode": "full",
        "sample_fraction": 1.0,
        "query_count": query_count,
        "reference_kind": kind,
        "shards": shards,
        "size": reference["size"],
    }.items():
        if stats[key] != value:
            raise ValueError(f"Historical native coverage differs: {kind}/{key}")


@app.command()
def plan(old_mapping: Path, new_mapping: Path, output: Path) -> None:
    """Bind exact reuse eligibility and partition the complete new prepared query set."""
    old_mapping, new_mapping, output = (path.resolve() for path in (old_mapping, new_mapping, output))
    old = runner.read_json(old_mapping / "preparation.json")
    new = runner.checked_preparation(new_mapping)
    scan = runner.read_json(old_mapping / "scan.json")
    previous = runner.read_json(old_mapping / "reduction.json")
    _validate_history(old_mapping, old, scan, previous)
    if old["profile"] != new["profile"] or old["references"] != new["references"]:
        raise ValueError("Reuse requires identical mass profiles and reference identities")
    engine = runner.HERE / "anchor_mapping_engine.cpp"
    if scan["build"]["source_sha256"] != runner.sha256(engine):
        raise ValueError("The native matching implementation changed")
    for preparation in (old, new):
        _validate_profile(preparation)
    references = {kind: new["references"][kind] for kind in ("uniref100", "uhgp90")}
    if set(scan["references"]) != set(references):
        raise ValueError("Historical scan must cover both native protein references")
    for kind, reference in references.items():
        _validate_historical_reference(
            kind, reference, scan["references"][kind], shards=scan["shards"], query_count=old["searchable_patterns"]
        )
    result = build_query_plan(
        Path(old["files"]["queries.tsv"]["path"]), Path(new["files"]["queries.tsv"]["path"]), output
    )
    if result["counts"]["new_searchable_patterns"] != new["searchable_patterns"]:
        raise ValueError("Incremental planning changed the new searchable query population")
    if result["counts"]["old_searchable_patterns"] != old["searchable_patterns"]:
        raise ValueError("Historical native query population differs")
    result["coverage_certificate"] = _validate_query_plan(
        Path(old["files"]["queries.tsv"]["path"]), Path(new["files"]["queries.tsv"]["path"]), output
    )
    result.update(
        schema=PLAN_SCHEMA,
        complete=True,
        population=new["population"],
        scientific_model=runner.MODEL,
        producer=runner.identity(__file__),
        engine=runner.identity(engine),
        inputs={
            "old_preparation": runner.identity(old_mapping / "preparation.json"),
            "old_scan": runner.identity(old_mapping / "scan.json"),
            "old_reduction": runner.identity(old_mapping / "reduction.json"),
            "new_preparation": runner.identity(new_mapping / "preparation.json"),
        },
        references=references,
        reference_shards=scan["shards"],
    )
    runner.write_json(output / "PLAN.json", result)
    print(json.dumps(result["counts"]), flush=True)


def _checked_plan(directory: Path) -> dict:
    record = runner.read_json(directory / "PLAN.json")
    if record["schema"] != PLAN_SCHEMA or not record["complete"]:
        raise ValueError("A completed full-AN+ incremental plan is required")
    certificate = record["coverage_certificate"]
    if (
        not certificate["matching_kernel_identity_checked"]
        or not certificate["cached_domains_within_completed_old_queries"]
        or not certificate["disjoint_exact_new_window_coverage"]
        or certificate["validated_new_queries"] != record["counts"]["new_searchable_patterns"]
        or certificate["validated_delta_queries"] != record["counts"]["delta_patterns"]
    ):
        raise ValueError("The full new query population lacks an exact coverage certificate")
    for identity in (*record["inputs"].values(), *record["files"].values(), record["producer"], record["engine"]):
        runner.check_identity(identity, digest=True)
    for key in ("old_preparation", "new_preparation"):
        preparation = runner.read_json(record["inputs"][key]["path"])
        for name in ("queries.tsv", "mass_profile.tsv"):
            runner.check_identity(preparation["files"][name], digest=True)
    new_preparation = runner.read_json(record["inputs"]["new_preparation"]["path"])
    if record["population"] != new_preparation["population"]:
        raise ValueError("Incremental plan population differs from its new preparation")
    for identity in record["references"].values():
        runner.check_identity(identity)
    return record


def _verified_lines(record: dict) -> Iterator[bytes]:
    path = runner.check_identity(record)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        header = stream.readline()
        digest.update(header)
        if header.rstrip(b"\r\n") != "\t".join(runner.HIT_HEADER).encode():
            raise ValueError(f"Invalid native hit header: {path}")
        for line in stream:
            digest.update(line)
            yield line
    runner.check_identity(record)
    if digest.hexdigest() != record["sha256"]:
        raise ValueError(f"Native hit bytes changed: {path}")


def compose_shard(old_record: dict, delta_record: dict | None, plan_directory: Path, destination: Path) -> dict:
    """Materialize one exact new-query witness shard from disjoint cached and delta coverage.

    Parameters
    ----------
    old_record : dict
        Identity of one completed old native hit shard.
    delta_record : dict or None
        Identity of the corresponding completed delta shard, or no delta execution.
    plan_directory : Path
        Directory containing read-only routing arrays.
    destination : Path
        New TSV file; published atomically only after input byte verification.

    Returns
    -------
    dict
        Output identity and preserved cached/delta witness-row counts.
    """
    routes = np.load(plan_directory / "routes.npy", mmap_mode="r")
    offsets = np.load(plan_directory / "route_offsets.npy", mmap_mode="r")
    delta_ids = np.load(plan_directory / "delta_to_new.npy", mmap_mode="r")
    destination.parent.mkdir(parents=True, exist_ok=True)
    cached_rows, delta_rows = 0, 0
    digest = hashlib.sha256()
    with TemporaryDirectory(prefix="native-composite-hits-") as directory:
        temporary = Path(directory) / destination.name
        with temporary.open("wb") as stream:
            header = ("\t".join(runner.HIT_HEADER) + "\n").encode()
            stream.write(header)
            digest.update(header)
            for line in _verified_lines(old_record):
                pattern, taxid, mass_text, witness = line.split(b"\t", 3)
                old_id, mass = int(pattern), int(mass_text)
                if not 0 <= old_id < len(offsets) - 1:
                    raise ValueError("Cached hit has an unknown query identifier")
                for new_id, low, high in routes[offsets[old_id] : offsets[old_id + 1]]:
                    if low <= mass <= high:
                        remapped = str(int(new_id)).encode() + b"\t" + taxid + b"\t" + mass_text + b"\t" + witness
                        stream.write(remapped)
                        digest.update(remapped)
                        cached_rows += 1
            if delta_record is not None:
                for line in _verified_lines(delta_record):
                    pattern, witness = line.split(b"\t", 1)
                    delta_id = int(pattern)
                    if not 0 <= delta_id < len(delta_ids):
                        raise ValueError("Delta hit has an unknown query identifier")
                    remapped = str(int(delta_ids[delta_id])).encode() + b"\t" + witness
                    stream.write(remapped)
                    digest.update(remapped)
                    delta_rows += 1
        files._publish(temporary, destination)
    identity = runner.identity(destination, digest=False)
    identity["sha256"] = digest.hexdigest()
    return {"output": identity, "cached_rows": cached_rows, "delta_rows": delta_rows}


def _native_delta(record: dict, destination: Path, settings: _NativeSettings) -> dict:
    threads, shards, fraction, compiler = settings.threads, settings.shards, settings.fraction, settings.compiler
    binary, build = runner.compile_engine(compiler)
    old_scan = runner.read_json(record["inputs"]["old_scan"]["path"])
    for key in ("source_sha256", "binary_sha256", "flags"):
        if build[key] != old_scan["build"][key]:
            raise ValueError(f"Native delta build differs from the completed cache: {key}")
    count = record["counts"]["delta_patterns"]
    result = {
        "schema": "anchor_mapping_delta/v1",
        "complete": False,
        "execution_complete": False,
        "query_count": count,
        "sample_fraction": fraction,
        "threads": threads,
        "shards": shards,
        "build": build,
        "references": {},
        "native_execution_required": bool(count),
    }
    destination.mkdir(parents=True, exist_ok=False)
    runner.write_json(destination / "DELTA.json", result)
    preparation = runner.read_json(record["inputs"]["new_preparation"]["path"])
    for kind, reference in record["references"].items():
        runner.check_identity(reference)
        if not count:
            continue
        directory = destination / kind
        directory.mkdir()
        command = [
            str(binary),
            "--queries",
            record["files"]["delta_queries.tsv"]["path"],
            "--mass-profile",
            preparation["files"]["mass_profile.tsv"]["path"],
            "--reference",
            reference["path"],
            "--reference-kind",
            kind,
            "--output",
            str(directory),
            "--threads",
            str(threads),
            "--shards",
            str(shards),
            "--sample-fraction",
            str(fraction),
        ]
        subprocess.run(command, check=True)  # noqa: S603 -- native binary and references are provenance-verified above.
        stats = runner.read_json(directory / "stats.json")
        expected = {
            "reference_kind": kind,
            "query_count": count,
            "sample_fraction": fraction,
            "threads": threads,
            "shards": shards,
            "size": reference["size"],
            "complete": fraction == 1.0,
        }
        if any(stats[key] != value for key, value in expected.items()):
            raise ValueError(f"Delta native completion differs from its query/reference contract: {kind}")
        if Path(stats["path"]).resolve() != Path(reference["path"]).resolve():
            raise ValueError("Delta reference path differs")
        result["references"][kind] = {
            "command": command,
            "identity": reference,
            "stats": stats,
            "stats_identity": runner.identity(directory / "stats.json"),
            "shard_files": [runner.identity(directory / f"shard_{index}.tsv") for index in range(shards)],
        }
        runner.check_identity(reference)
        runner.write_json(destination / "DELTA.json", result)
    result.update(execution_complete=True, complete=fraction == 1.0)
    runner.write_json(destination / "DELTA.json", result)
    return result


@app.command()
def probe(
    plan_directory: Path,
    threads: int = typer.Option(..., min=1),
    compiler: Path = typer.Option(..., exists=True),
    fraction: float = typer.Option(0.001, min=0.000001, max=0.1),
    shards: int = typer.Option(256, min=1),
) -> None:
    """Measure only the missing query domains on the allocated logical CPUs."""
    plan_directory = plan_directory.resolve()
    record = _checked_plan(plan_directory)
    allocated = sorted(os.sched_getaffinity(0))
    if threads != len(allocated):
        raise ValueError("Allocate exactly the requested probe CPUs")
    cores = {}
    for cpu in allocated:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = ((topology / "physical_package_id").read_text(), (topology / "core_id").read_text())
        cores.setdefault(key, cpu)
    measurements = []
    try:
        for name, cpus in (("physical", sorted(cores.values())), ("logical", allocated)):
            os.sched_setaffinity(0, cpus)
            result = _native_delta(
                record, plan_directory / f"probe_{name}", _NativeSettings(len(cpus), shards, fraction, compiler)
            )
            measurements.append(result)
    finally:
        os.sched_setaffinity(0, allocated)
    for kind in record["references"]:
        if not record["counts"]["delta_patterns"]:
            break
        first, second = (item["references"][kind]["shard_files"] for item in measurements)
        if [item["sha256"] for item in first] != [item["sha256"] for item in second]:
            raise ValueError("SMT changed delta witness shards")
    seconds = [sum(entry["stats"]["scan_seconds"] for entry in item["references"].values()) for item in measurements]
    result = {
        "schema": "anchor_mapping_delta_probe/v1",
        "complete": True,
        "plan": runner.identity(plan_directory / "PLAN.json"),
        "logical_cpus": allocated,
        "physical_cpus": sorted(cores.values()),
        "identical_shard_hits": True,
        "smt_speedup": seconds[0] / seconds[1] if seconds[1] else None,
        "projected_delta_hours": seconds[1] / fraction / 3600,
        "measurements": measurements,
        "caveat": "Reference-window fraction extrapolation, not a measured full scan; assembly and reduction are separate.",
    }
    runner.write_json(plan_directory / "PROBE.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "measurements"}), flush=True)


def _bind_assembly_worker(queue: Queue) -> None:
    os.sched_setaffinity(0, {queue.get()})


def _compose_task(arguments: tuple[dict, dict | None, Path, Path]) -> dict:
    return compose_shard(*arguments)


def _assemble_reference(kind: str, record: dict, old_scan: dict, delta: dict, context: _AssemblyContext) -> dict:
    output, threads, pool = context.output, context.threads, context.pool
    directory = output / "combined" / kind
    directory.mkdir(parents=True)
    old_shards = old_scan["references"][kind]["shard_files"]
    delta_shards = (
        delta["references"][kind]["shard_files"] if delta["native_execution_required"] else [None] * len(old_shards)
    )
    tasks = [
        (old_record, delta_record, Path(record["files"]["routes.npy"]["path"]).parent, directory / f"shard_{index}.tsv")
        for index, (old_record, delta_record) in enumerate(zip(old_shards, delta_shards, strict=True))
    ]
    outputs = list(pool.map(_compose_task, tasks, chunksize=1))
    reference = record["references"][kind]
    stats = {
        "scan_mode": "composite",
        "complete": True,
        "native_full_new_query_scan_executed": False,
        "reference_kind": kind,
        "path": reference["path"],
        "size": reference["size"],
        "query_count": record["counts"]["new_searchable_patterns"],
        "threads": threads,
        "shards": len(outputs),
        "sample_fraction": 1.0,
        "cached_rows": sum(item["cached_rows"] for item in outputs),
        "delta_rows": sum(item["delta_rows"] for item in outputs),
        "semantics": "Query count is fully covered target patterns, not queries natively executed in this run. Cached and delta mass domains are disjoint; reference coverage is complete.",
    }
    runner.write_json(directory / "stats.json", stats)
    return {
        "directory": str(directory),
        "identity": reference,
        "complete": True,
        "execution_complete": True,
        "shard_files": [item["output"] for item in outputs],
        "stats": stats,
        "stats_identity": runner.identity(directory / "stats.json"),
    }


@app.command()
def run(
    plan_directory: Path,
    output: Path,
    threads: int = typer.Option(..., min=1),
    compiler: Path = typer.Option(..., exists=True),
    max_projected_hours: float = typer.Option(..., min=0.01),
) -> None:
    """Scan only missing coverage, then materialize a full-cohort composite scan."""
    plan_directory, output = plan_directory.resolve(), output.resolve()
    record = _checked_plan(plan_directory)
    probe_record = runner.read_json(plan_directory / "PROBE.json")
    if (
        not probe_record["complete"]
        or not probe_record["identical_shard_hits"]
        or probe_record["plan"] != runner.identity(plan_directory / "PLAN.json")
        or probe_record["projected_delta_hours"] > max_projected_hours
        or len(probe_record["logical_cpus"]) != threads
        or len(os.sched_getaffinity(0)) != threads
    ):
        raise ValueError("Completed same-plan probe, feasible projection and exact CPU allocation are required")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    old_scan = runner.read_json(record["inputs"]["old_scan"]["path"])
    new = runner.read_json(record["inputs"]["new_preparation"]["path"])
    shutil.copy2(record["inputs"]["new_preparation"]["path"], output / "preparation.json")
    for name, identity in new["files"].items():
        (output / name).symlink_to(identity["path"])
    delta = _native_delta(record, output / "delta", _NativeSettings(threads, record["reference_shards"], 1.0, compiler))
    state = {
        "schema": "anchor_mapping_scan/v1",
        "scan_mode": "composite",
        "scientific_model": runner.MODEL,
        "population": record["population"],
        "scan_id": uuid.uuid4().hex,
        "preparation_sha256": record["inputs"]["new_preparation"]["sha256"],
        "build": delta["build"],
        "threads": threads,
        "shards": record["reference_shards"],
        "sample_fraction": 1.0,
        "complete": False,
        "execution_complete": False,
        "references": {},
        "provenance": {
            "plan": runner.identity(plan_directory / "PLAN.json"),
            "probe": runner.identity(plan_directory / "PROBE.json"),
            "delta": runner.identity(output / "delta/DELTA.json"),
            "producer": runner.identity(__file__),
            "old_scan": record["inputs"]["old_scan"],
        },
        "native_full_new_query_scan_executed": False,
    }
    runner.write_json(output / "scan.json", state)
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    for cpu in sorted(os.sched_getaffinity(0)):
        queue.put(cpu)
    with ProcessPoolExecutor(threads, mp_context=context, initializer=_bind_assembly_worker, initargs=(queue,)) as pool:
        assembly = _AssemblyContext(output, threads, pool)
        for kind in record["references"]:
            state["references"][kind] = _assemble_reference(kind, record, old_scan, delta, assembly)
            runner.write_json(output / "scan.json", state)
    queue.close()
    _checked_plan(plan_directory)
    state.update(complete=True, execution_complete=True, elapsed_seconds=time.perf_counter() - started)
    runner.write_json(output / "scan.json", state)
    print(json.dumps({"complete": True, "population": state["population"], "counts": record["counts"]}), flush=True)


if __name__ == "__main__":
    app()
