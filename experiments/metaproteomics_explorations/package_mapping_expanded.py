"""Run the complete cohort through composed package substitutions and bag rules."""

import fcntl
import hashlib
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from experiments.metaproteomics_explorations import package_mapping_shared as shared
from experiments.metaproteomics_explorations import package_mapping_shared_state as shared_state
from experiments.metaproteomics_explorations import package_mapping_shared_worker as shared_worker
from experiments.metaproteomics_explorations.package_mapping_expanded_prepare import prepare
from experiments.metaproteomics_explorations.package_mapping_expanded_reduce import reduce
from experiments.metaproteomics_explorations.package_mapping_expanded_rules import MODEL, POLICY
from outputs import anchor_mapping_runner as runner

app = typer.Typer(add_completion=False, no_args_is_help=True)
ENGINE = "grouped_shared_expanded_package_indices/v1"


def _producer_identities() -> dict:
    producers = scan_io._producers()
    producers.update(
        {
            name: runner.identity(path)
            for name, path in {
                "expanded_scanner": Path(__file__),
                "shared_scanner": Path(shared.__file__),
                "shared_state": Path(shared_state.__file__),
                "shared_worker": Path(shared_worker.__file__),
                "prepared_sequences": Path(shared.prepared_sequence_mapping.__file__),
                "prepared_bags": Path(shared.prepared_bag_mapping.__file__),
                "native_automaton": Path(shared.ahocorasick.__file__),
                "shared_preload": Path(shared.__file__).with_name("package_mapping_shared_preload.py"),
            }.items()
        }
    )
    return producers


def _scan_group(  # noqa: PLR0913 -- explicit immutable scan bindings
    preparation: dict,
    preparation_identity: dict,
    original_scan: dict,
    group: dict,
    output: Path,
    topology: dict,
    producers: dict,
    progress_seconds: float,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    work = {
        "schema": "expanded_package_group_work/v1",
        "engine": ENGINE,
        "scientific_model": MODEL,
        "policy": POLICY,
        "group": group["group"],
        "preparation": preparation_identity,
        "database": group["database"],
        "query_coverage": group["query_coverage"],
        "references": preparation["references"],
        "producers": producers,
        "partitions": original_scan["partitions"],
        "partition_counts": original_scan["partition_counts"],
        "chunk_residues": original_scan["chunk_residues"],
    }
    for identity in (group["database"], group["cached"]):
        runner.check_identity(identity, digest=True)
    with (output / ".scan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scan_io._bind_plan(output, work)
        digest = hashlib.sha256(runner.compact(work).encode()).hexdigest()
        counts = work["partition_counts"]
        searchable = group["query_coverage"]["counts"]["searchable"]
        completed = shared._completed(output, digest, counts, searchable)
        expected = {(reference, i) for reference in scan_io.REFERENCES for i in range(counts[reference])}
        pending = sorted(expected - completed.keys())
        started = time.monotonic()
        execution = None

        def publish(*, finished: bool) -> dict:
            shards = [completed[key] for key in sorted(completed)]
            report = {
                **work,
                "schema": "expanded_package_group_scan/v1",
                "work_sha256": digest,
                "complete": finished and set(completed) == expected,
                "execution_complete": finished and set(completed) == expected,
                "queries_consumed": finished and set(completed) == expected,
                "queries": work["query_coverage"]["counts"],
                "scanned_references": list(scan_io.REFERENCES),
                "selected_partitions": list(range(work["partitions"])),
                "workers": topology["workers"],
                "cpu": topology,
                "shards": shards,
                "shared_execution": execution,
                "shared_indices": list({s["shared_index"]["path"]: s["shared_index"] for s in shards}.values()),
                "elapsed_seconds": time.monotonic() - started,
            }
            runner.write_json(output / "SCAN.json", report)
            return report

        publish(finished=False)
        try:
            if pending:
                execution = shared._execute(
                    output,
                    {**work, "work_sha256": digest, "output": str(output), "progress_seconds": progress_seconds},
                    topology,
                    pending,
                )
                completed = shared._completed(output, digest, counts, searchable)
            for identity in (preparation_identity, group["database"], *producers.values()):
                runner.check_identity(identity)
            result = publish(finished=True)
        except BaseException:
            publish(finished=False)
            raise
        if not result["complete"]:
            raise ValueError("Expanded query group lacks complete reference coverage")
    return {
        "group": group["group"],
        "scan": runner.identity(output / "SCAN.json"),
        "work": runner.identity(output / "WORK.json"),
    }


def scan(  # noqa: C901, PLR0915 -- bounded group scheduling and atomic completion
    prepared: Path,
    output: Path,
    workers: int,
    concurrent_groups: int = 8,
    progress_seconds: float = 60,
) -> dict:
    """Scan bounded query groups with shared indices and disjoint CPU assignments.

    Parameters
    ----------
    prepared : pathlib.Path
        Completed expanded preparation directory.
    output : pathlib.Path
        Dedicated, resumable expanded scan directory.
    workers : int
        Total allocated CPU workers across concurrent query groups.
    concurrent_groups : int, default 8
        Number of independently compiled query indices resident concurrently.
    progress_seconds : float, default 60
        Aggregate progress interval.

    Returns
    -------
    dict
        Complete scan manifest binding every query group and reference partition.
    """
    preparation_path = prepared.resolve() / "PREPARATION.json"
    preparation_identity = runner.identity(preparation_path)
    preparation = runner.read_json(preparation_path)
    if (
        preparation["schema"] != "expanded_package_preparation/v1"
        or not preparation["complete"]
        or preparation["policy"] != POLICY
        or preparation["scientific_model"] != MODEL
    ):
        raise ValueError("Expanded preparation is incomplete or has a different policy")
    if concurrent_groups < 1 or workers < concurrent_groups or progress_seconds <= 0:
        raise ValueError("Invalid worker, group, or progress settings")
    groups = preparation["groups"]
    if [g["group"] for g in groups] != list(range(len(groups))):
        raise ValueError("Preparation query groups are not complete and contiguous")
    concurrent_groups = min(concurrent_groups, len(groups))
    topology = scan_io._topology(workers)
    cpus = topology["worker_cpus"]
    slots = []
    for i in range(concurrent_groups):
        assigned = cpus[i::concurrent_groups]
        slots.append(
            {
                **topology,
                "workers": len(assigned),
                "worker_cpus": assigned,
                "start_method": "isolated-forkserver",
                "query_sharing": "one immutable index per disjoint query group, inherited by its reference workers",
                "matcher_indices": "package indices compiled once per group execution",
            }
        )
    for identity in (*preparation["references"].values(), *preparation["producers"].values()):
        runner.check_identity(identity, digest=True)
    original_scan = runner.read_json(runner.check_identity(preparation["source_scan"], digest=True))
    if not original_scan["complete"] or original_scan["references"] != preparation["references"]:
        raise ValueError("Historical reference coverage changed")
    producers = _producer_identities()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (output / ".scan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = {"preparation": preparation_identity, "producers": producers, "policy": POLICY}
        bound_path = output / "BINDING.json"
        if bound_path.exists() and runner.read_json(bound_path) != binding:
            raise ValueError("Expanded scan source or preparation changed; use a fresh output")
        runner.write_json(bound_path, binding)
        results = {}

        def publish(*, complete: bool) -> dict:
            report = {
                "schema": "expanded_package_scan/v1",
                "scientific_model": MODEL,
                "engine": ENGINE,
                "policy": POLICY,
                "preparation": preparation_identity,
                "source_scan": preparation["source_scan"],
                "references": preparation["references"],
                "producers": producers,
                "complete": complete,
                "execution_complete": complete,
                "queries_consumed": complete,
                "groups": [results[k] for k in sorted(results)],
                "expected_groups": len(groups),
                "workers": workers,
                "concurrent_groups": concurrent_groups,
                "cpu": topology,
                "elapsed_seconds": time.monotonic() - started,
            }
            runner.write_json(output / "SCAN.json", report)
            return report

        publish(complete=False)
        iterator = iter(groups)
        with ThreadPoolExecutor(max_workers=concurrent_groups) as pool:
            futures = {}

            def submit(slot: dict) -> None:
                group = next(iterator, None)
                if group is not None:
                    future = pool.submit(
                        _scan_group,
                        preparation,
                        preparation_identity,
                        original_scan,
                        group,
                        output / "groups" / f"{group['group']:04d}",
                        slot,
                        producers,
                        progress_seconds,
                    )
                    futures[future] = slot

            for slot in slots:
                submit(slot)
            next_log = time.monotonic() + progress_seconds
            while futures:
                done, _ = wait(futures, timeout=max(0, next_log - time.monotonic()), return_when=FIRST_COMPLETED)
                for future in done:
                    slot = futures.pop(future)
                    result = future.result()
                    results[result["group"]] = result
                    logger.info("Completed expanded query group {} ({}/{})", result["group"], len(results), len(groups))
                    submit(slot)
                if time.monotonic() >= next_log:
                    logger.info(
                        "Expanded scan: complete groups={}/{} active={} elapsed={:.1f}s",
                        len(results),
                        len(groups),
                        len(futures),
                        time.monotonic() - started,
                    )
                    next_log = time.monotonic() + progress_seconds
        if set(results) != set(range(len(groups))):
            raise ValueError("Expanded scan omitted query groups")
        runner.check_identity(preparation_identity)
        return publish(complete=True)


@app.command("prepare")
def prepare_command(
    source: Path = typer.Option(...),
    output: Path = typer.Option(...),
    workers: int = typer.Option(..., min=1),
    query_groups: int = typer.Option(32, min=1),
    memory_gb: int = typer.Option(..., min=1),
) -> None:
    """Prepare depth-three sequence queries and composed package bag resolutions."""
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(output.parent / f"{output.name}.prepare.log")
    prepare(source, output, workers, query_groups, memory_gb)


@app.command("scan")
def scan_command(
    prepared: Path = typer.Option(...),
    output: Path = typer.Option(...),
    workers: int = typer.Option(..., min=1),
    concurrent_groups: int = typer.Option(8, min=1),
) -> None:
    """Scan every reference using all allocated workers and bounded shared indices."""
    output.mkdir(parents=True, exist_ok=True)
    configure_logging(output / "scan.log")
    scan(prepared, output, workers, concurrent_groups)


@app.command("reduce")
def reduce_command(  # noqa: PLR0913 -- explicit analysis paths and resource limits
    prepared: Path = typer.Option(...),
    scan_output: Path = typer.Option(...),
    output: Path = typer.Option(...),
    scratch_root: Path = typer.Option(...),
    threads: int = typer.Option(..., min=1),
    memory_gb: int = typer.Option(..., min=1),
) -> None:
    """Resolve all-hit taxonomy at depths two and three and compare assignments."""
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(output.parent / f"{output.name}.reduce.log")
    reduce(prepared, scan_output, output, scratch_root, threads, memory_gb)


if __name__ == "__main__":
    app()
