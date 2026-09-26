"""Run finite short-bag mapping with exact native precursor-aware attribution."""

import fcntl
import hashlib
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import package_mapping_bounded_rules as rules
from experiments.metaproteomics_explorations import package_mapping_expanded as legacy
from experiments.metaproteomics_explorations import package_mapping_expanded_rules as legacy_rules
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from experiments.metaproteomics_explorations import package_mapping_shared as shared
from experiments.metaproteomics_explorations.package_mapping_bounded_prepare import prepare
from experiments.metaproteomics_explorations.package_mapping_bounded_reduce import reduce
from outputs import anchor_mapping_runner as runner

app = typer.Typer(add_completion=False, no_args_is_help=True)
ENGINE = "bounded_shared_package_candidates/v1"


def _producers() -> dict:
    return {
        **legacy._producer_identities(),
        "bounded_scanner": runner.identity(__file__),
        "bounded_rules": runner.identity(rules.__file__),
    }


def _legacy_parts(preparation: dict, group: dict, original_scan: dict) -> tuple[dict, dict | None]:
    if group["kind"] != "sequence" or group["query_coverage"]["counts"]["searchable"] == 0:
        return {}, None
    root = Path(preparation["legacy_scan_root"]) / "groups" / f"{group['legacy_group']:04d}"
    path = root / "WORK.json"
    if not path.exists():
        return {}, None
    identity = runner.identity(path)
    work = runner.read_json(path)
    expected = {
        "engine": legacy.ENGINE,
        "scientific_model": legacy_rules.MODEL,
        "policy": legacy_rules.POLICY,
        "preparation": preparation["legacy_preparation"],
        "database": group["legacy_database"],
        "references": preparation["references"],
        "group": group["legacy_group"],
        "partitions": original_scan["partitions"],
        "partition_counts": original_scan["partition_counts"],
        "chunk_residues": original_scan["chunk_residues"],
        "producers": legacy._producer_identities(),
    }
    if any(work[key] != value for key, value in expected.items()):
        raise ValueError(f"Legacy group {group['group']} native candidate bindings differ")
    prior = runner.read_json(runner.check_identity(preparation["legacy_preparation"]))
    prior_group = prior["groups"][group["legacy_group"]]
    if (
        prior_group["database"] != group["legacy_database"]
        or prior_group["query_coverage"] != work["query_coverage"]
        or group["delta_counts"]["sequence"] != prior_group["delta_counts"]["by_depth"]["2"]["sequence"]
        or group["query_coverage"]["counts"]["bag"] != 0
    ):
        raise ValueError("Bounded sequence population is not the declared complete legacy depth-two subset")
    digest = hashlib.sha256(runner.compact(work).encode()).hexdigest()
    found = shared._completed(root, digest, work["partition_counts"], work["query_coverage"]["counts"]["searchable"])
    selector = {"depth": 2, "max_source_id": preparation["source_counts"]["sequence"]}
    certificate = {
        "work": identity,
        "work_sha256": digest,
        "legacy_query_coverage": work["query_coverage"],
        "bounded_query_coverage": group["query_coverage"],
        "query_filter": selector,
        "meaning": "Complete unrestricted structural candidate superset; native owner windows and terminal eligibility are reapplied during reduction",
    }
    return {
        key: {**shard, "query_filter": selector, "candidate_reuse": certificate} for key, shard in found.items()
    }, certificate


def _scan_group(  # noqa: PLR0913 -- explicit frozen scan bindings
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
        "schema": "bounded_package_group_work/v1",
        "engine": ENGINE,
        "scientific_model": rules.MODEL,
        "policy": rules.POLICY,
        "group": group["group"],
        "kind": group["kind"],
        "preparation": preparation_identity,
        "database": group["database"],
        "query_coverage": group["query_coverage"],
        "references": preparation["references"],
        "producers": producers,
        "partitions": original_scan["partitions"],
        "partition_counts": original_scan["partition_counts"],
        "chunk_residues": original_scan["chunk_residues"],
    }
    for record in (group["database"], group["cached"]):
        runner.check_identity(record, digest=True)
    with (output / ".scan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scan_io._bind_plan(output, work)
        digest = hashlib.sha256(runner.compact(work).encode()).hexdigest()
        counts = work["partition_counts"]
        searchable = group["query_coverage"]["counts"]["searchable"]
        completed = shared._completed(output, digest, counts, searchable)
        reuse_path = output / "REUSE.json"
        reused, certificate = _legacy_parts(preparation, group, original_scan)
        reuse = {"work_sha256": digest, "certificate": certificate, "shards": [reused[key] for key in sorted(reused)]}
        if reuse_path.exists():
            if runner.read_json(reuse_path) != reuse:
                raise ValueError("Committed candidate reuse coverage changed")
        else:
            runner.write_json(reuse_path, reuse)
        if completed.keys() & reused.keys():
            raise ValueError("Fresh and reused query-partition coverage must be disjoint")
        expected = {(reference, part) for reference in scan_io.REFERENCES for part in range(counts[reference])}
        pending = sorted(expected - completed.keys() - reused.keys()) if searchable else []
        started = time.monotonic()
        execution = None

        def publish(*, finished: bool) -> dict:
            shards = {**reused, **completed}
            complete = finished and (not searchable or shards.keys() == expected)
            record = {
                **work,
                "schema": "bounded_package_group_scan/v1",
                "work_sha256": digest,
                "complete": complete,
                "execution_complete": complete,
                "queries_consumed": complete,
                "queries": group["query_coverage"]["counts"],
                "zero_searchable_queries": searchable == 0,
                "shards": [shards[key] for key in sorted(shards)],
                "cpu": topology,
                "reused_partitions": len(reused),
                "fresh_partitions": len(completed),
                "expected_partitions": len(expected),
                "shared_execution": execution,
                "reuse": runner.identity(reuse_path),
                "elapsed_seconds": time.monotonic() - started,
            }
            runner.write_json(output / "SCAN.json", record)
            return record

        publish(finished=False)
        logger.info(
            "bounded group={} kind={} cached_partitions={} pending_partitions={} searchable_queries={}",
            group["group"],
            group["kind"],
            len(reused),
            len(pending),
            searchable,
        )
        try:
            if pending:
                execution = shared._execute(
                    output,
                    {**work, "work_sha256": digest, "output": str(output), "progress_seconds": progress_seconds},
                    topology,
                    pending,
                )
                completed = shared._completed(output, digest, counts, searchable)
            result = publish(finished=True)
        except BaseException:
            publish(finished=False)
            raise
        if not result["complete"]:
            raise ValueError("Bounded group lacks complete candidate coverage")
    return {
        "group": group["group"],
        "scan": runner.identity(output / "SCAN.json"),
        "work": runner.identity(output / "WORK.json"),
    }


def scan(  # noqa: C901, PLR0915 -- bounded group scheduling and immutable coverage bookkeeping
    prepared: Path,
    output: Path,
    workers: int,
    concurrent_groups: int = 8,
    progress_seconds: float = 60,
) -> dict:
    """Scan only uncovered native query/reference regions with shared indices.

    Parameters
    ----------
    prepared, output : pathlib.Path
        Completed bounded preparation and dedicated resumable scan directories.
    workers : int
        Logical CPUs allocated to native reference workers.
    concurrent_groups : int, default 8
        Independent query indices resident concurrently; each is inherited once.
    progress_seconds : float, default 60
        Aggregate progress interval.

    Returns
    -------
    dict
        Complete candidate-coverage manifest. Precursor attribution follows in
        the reducer and is not implied by a structural candidate hit.
    """
    preparation_path = prepared.resolve() / "PREPARATION.json"
    identity = runner.identity(preparation_path)
    preparation = runner.read_json(preparation_path)
    if (
        preparation["schema"] != "bounded_package_preparation/v1"
        or not preparation["complete"]
        or preparation["scientific_model"] != rules.MODEL
        or preparation["policy"] != rules.POLICY
    ):
        raise ValueError("Incomplete or incompatible bounded preparation")
    if concurrent_groups < 1 or workers < concurrent_groups or progress_seconds <= 0:
        raise ValueError("Invalid bounded scan resources")
    groups = preparation["groups"]
    if [group["group"] for group in groups] != list(range(len(groups))):
        raise ValueError("Bounded query groups are not complete and contiguous")
    for record in (*preparation["references"].values(), *preparation["producers"].values()):
        runner.check_identity(record, digest=True)
    original_scan = runner.read_json(runner.check_identity(preparation["source_scan"], digest=True))
    if not original_scan["complete"] or original_scan["references"] != preparation["references"]:
        raise ValueError("Baseline reference coverage changed")
    topology = scan_io._topology(workers)
    cpus = topology["worker_cpus"]
    count = min(concurrent_groups, len(groups))
    slots = [
        {
            **topology,
            "workers": len(cpus[index::count]),
            "worker_cpus": cpus[index::count],
            "start_method": "isolated-forkserver",
            "query_sharing": "one inherited immutable index per concurrent query group",
        }
        for index in range(count)
    ]
    producers = _producers()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    started = time.monotonic()
    with (output / ".scan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = {"preparation": identity, "producers": producers, "policy": rules.POLICY}
        bound = output / "BINDING.json"
        if bound.exists() and runner.read_json(bound) != binding:
            raise ValueError("Bounded scan bindings changed; use a fresh output")
        runner.write_json(bound, binding)

        def publish(*, complete: bool) -> dict:
            record = {
                "schema": "bounded_package_scan/v1",
                "scientific_model": rules.MODEL,
                "policy": rules.POLICY,
                "engine": ENGINE,
                "preparation": identity,
                "source_scan": preparation["source_scan"],
                "references": preparation["references"],
                "producers": producers,
                "complete": complete,
                "execution_complete": complete,
                "queries_consumed": complete,
                "groups": [results[key] for key in sorted(results)],
                "expected_groups": len(groups),
                "cpu": topology,
                "concurrent_groups": count,
                "elapsed_seconds": time.monotonic() - started,
            }
            runner.write_json(output / "SCAN.json", record)
            return record

        publish(complete=False)
        # Run the new bag groups first; shorter uncovered sequence work fills released slots.
        waiting = iter(sorted(groups, key=lambda group: (group["kind"] != "bag", group["group"])))
        with ThreadPoolExecutor(max_workers=count) as pool:
            pending = {}

            def submit(slot: dict) -> None:
                group = next(waiting, None)
                if group is not None:
                    future = pool.submit(
                        _scan_group,
                        preparation,
                        identity,
                        original_scan,
                        group,
                        output / "groups" / f"{group['group']:04d}",
                        slot,
                        producers,
                        progress_seconds,
                    )
                    pending[future] = slot

            for slot in slots:
                submit(slot)
            last = time.monotonic()
            while pending:
                done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    slot = pending.pop(future)
                    result = future.result()
                    results[result["group"]] = result
                    publish(complete=False)
                    submit(slot)
                if time.monotonic() - last >= progress_seconds:
                    logger.info(
                        "bounded scan groups_complete={}/{} active_groups={} elapsed={:.1f}s",
                        len(results),
                        len(groups),
                        len(pending),
                        time.monotonic() - started,
                    )
                    last = time.monotonic()
        return publish(complete=True)


@app.command("prepare")
def prepare_command(  # noqa: PLR0913 -- explicit CLI controls
    source: Path = typer.Option(...),
    expanded: Path = typer.Option(...),
    output: Path = typer.Option(...),
    workers: int = typer.Option(...),
    memory_gb: int = typer.Option(...),
    progress_seconds: float = 60,
) -> None:
    """Prepare all bounded aliases and immutable source routing."""
    configure_logging(output.parent / "logs" / "prepare.log")
    prepare(source, expanded, output, workers, memory_gb, progress_seconds)


@app.command("scan")
def scan_command(
    prepared: Path = typer.Option(...),
    output: Path = typer.Option(...),
    workers: int = typer.Option(...),
    concurrent_groups: int = 8,
    progress_seconds: float = 60,
) -> None:
    """Scan missing candidate coverage without changing existing artifacts."""
    configure_logging(output / "scan.log")
    scan(prepared, output, workers, concurrent_groups, progress_seconds)


@app.command("reduce")
def reduce_command(  # noqa: PLR0913 -- explicit CLI controls
    prepared: Path = typer.Option(...),
    scan_output: Path = typer.Option(...),
    output: Path = typer.Option(...),
    workers: int = typer.Option(...),
    memory_gb: int = typer.Option(...),
    progress_seconds: float = 60,
) -> None:
    """Apply exact owner precursor/PTM eligibility and existing attribution."""
    configure_logging(output.parent / "logs" / "reduce.log")
    reduce(prepared, scan_output, output, workers, memory_gb, progress_seconds)


if __name__ == "__main__":
    app()
