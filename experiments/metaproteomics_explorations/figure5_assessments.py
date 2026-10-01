"""Bounded parallel assessment batches with unchanged per-owner scientific outputs."""

import json
import math
import os
import resource
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Self

import pandas as pd
import psutil
import typer
from loguru import logger

from experiments.metaproteomics_explorations import reinjection_provenance, reinjection_results
from scripts.dda_search import peptide_inputs

app = typer.Typer(no_args_is_help=True, add_completion=False)
PREFIX = "experiments.metaproteomics_explorations."


def cpu_topology() -> dict:
    """Measure the logical and physical CPUs available to this allocation."""
    affinity = os.sched_getaffinity(0)
    physical = Counter()
    for cpu in affinity:
        directory = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        physical[
            (directory.joinpath("physical_package_id").read_text(), directory.joinpath("core_id").read_text())
        ] += 1
    counts = set(physical.values())
    if not physical or len(counts) != 1:
        raise ValueError("Assessment profiling requires a uniform allocated CPU topology")
    return {"logical_cpus": len(affinity), "physical_cpus": len(physical), "threads_per_core": counts.pop()}


def batch_resources(profile: dict, workers: int, blocks: int, *, measured_batch: bool) -> dict:
    """Size an allocation from a complete block or a complete parallel batch.

    Parameters
    ----------
    profile : dict
        Complete execution measurements, including actual CPU topology.
    workers : int
        Maximum simultaneous isolated assessment processes.
    blocks : int
        Number of whole owner blocks assigned to this job.
    measured_batch : bool
        Whether measurements cover a full parallel batch rather than one block.

    Returns
    -------
    dict
        Physical CPU, GiB and hour requests with explicit resource margins.
    """
    if not 1 <= workers <= 64 or not 1 <= blocks <= 256:
        raise ValueError("Assessment worker and batch bounds are invalid")
    active = min(workers, blocks)
    topology = profile["cpu_topology"]
    threads = topology["threads_per_core"]
    elapsed = profile["elapsed_seconds"]
    if (
        threads < 1
        or topology["physical_cpus"] < 1
        or topology["logical_cpus"] != topology["physical_cpus"] * threads
        or (not math.isfinite(elapsed) or elapsed <= 0)
    ):
        raise ValueError("Assessment profile lacks positive topology or timing measurements")
    if measured_batch:
        if profile["fresh_blocks"] != profile["blocks"]:
            raise ValueError("Parallel sizing requires a complete fresh batch, without cached blocks")
        if workers > profile["workers"]:
            raise ValueError("Worker concurrency must not exceed the measured complete batch")
        peak_gib = profile["sampled_peak_pss_bytes"] / 1024**3 * active / profile["workers"]
        elapsed *= math.ceil(blocks / active) / math.ceil(profile["blocks"] / profile["workers"])
    else:
        peak_gib = profile["peak_rss_kib"] / 1024**2 * active
        elapsed *= math.ceil(blocks / active)
    if not math.isfinite(peak_gib) or peak_gib <= 0:
        raise ValueError("Assessment profile lacks positive memory measurements")
    memory = max(16, math.ceil((peak_gib * 1.5 + 8) / 8) * 8)
    hours = max(1, math.ceil(elapsed * 1.8 / 3600))
    if not measured_batch:
        memory = max(memory, 12 * active)
        hours = max(hours, 6)
    return {
        "cpus": math.ceil(active / threads),
        "memory_gb": memory,
        "hours": hours,
    }


def group_blocks(names: list[str], blocks_per_job: int) -> list[list[str]]:
    """Group every distinct owner block once, without changing block ownership."""
    if not 1 <= blocks_per_job <= 256 or len(names) != len(set(names)):
        raise ValueError("Assessment batches require bounded size and distinct owner blocks")
    return [names[offset : offset + blocks_per_job] for offset in range(0, len(names), blocks_per_job)]


def _bound_record(identity: dict, label: str) -> dict:
    peptide_inputs.validate_file_identity(identity, label)
    return json.loads(Path(identity["path"]).read_text())


def _unit_artifacts(identities: dict, expected: set[Path]) -> dict:
    paths = {str(path.resolve()) for path in expected}
    if set(identities) != paths:
        raise ValueError("Assessment output identities do not cover the exact native artifacts")
    for path, identity in identities.items():
        if str(Path(identity["path"]).resolve()) != path:
            raise ValueError("Assessment output identity names another artifact")
        peptide_inputs.validate_file_identity(identity, "completed assessment output")
    return identities


def _reference_coverage(record: dict, reference_identity: dict, counters: dict) -> None:
    reference = _bound_record(reference_identity, "completed assessment reference")
    partitions = reference["partitions"]
    indexes = {str(Path(part["index"]["path"]).resolve()) for part in partitions}
    if reference["status"] != "complete" or not partitions or len(indexes) != len(partitions):
        raise ValueError("Assessment reference has incomplete or duplicate partition coverage")
    if reference["settings"] != record["settings"]:
        raise ValueError("Assessment reference scientific settings changed")
    if counters["domain_exhausted"] is not True:
        raise ValueError("Assessment reference domain is incomplete")
    if any(
        type(counters[key]) is not int or counters[key] != len(partitions)
        for key in ("partitions_exhausted", "reference_partitions")
    ):
        raise ValueError("Assessment did not exhaust every actual bound reference partition")
    if (
        type(counters["owners"]) is not int
        or type(counters["active_owners"]) is not int
        or not (0 <= counters["active_owners"] <= counters["owners"])
    ):
        raise ValueError("Assessment active owner census is invalid")


def _reject_interruption(row: dict, proof: dict) -> None:
    interrupted = (
        "cohort_domain_interrupted:",
        "chemical_domain_interrupted:",
        "resource_or_input_failure:",
        "reference_index_unavailable:",
        "rewrite_deadline",
        "screen_deadline",
    )
    if str(row["reason"]).startswith(interrupted) or proof.get("failure_reason"):
        raise ValueError("Assessment has a technical domain interruption")


def _scientific_state(row: dict, *, state: str, coverage: str, witnesses: str) -> None:
    status, proof, hits = row[state], row[coverage], row[witnesses]
    if status not in reinjection_results.STATES:
        raise ValueError("Assessment has an unknown scientific state")
    if status in {"complete_hit", "complete_no_hit"} and (
        proof["domain_exhausted"] is not True or bool(hits) != (status == "complete_hit")
    ):
        raise ValueError("Complete assessment contradicts its domain coverage or witnesses")
    _reject_interruption(row, proof)


def _owned_witness(row: dict, source: dict, invalid: dict) -> None:
    if any(row[key] != source[key] for key in ("fold", "run", "scan")):
        raise ValueError("Assessment witness changed its physical observation owner")
    if row["status"] != source[f"{row['purpose']}_state"]:
        raise ValueError("Assessment witness and table states differ")
    _scientific_state(row, state="status", coverage="coverage", witnesses="witnesses")
    owner = row["observation_id"]
    if owner in invalid and row != {"purpose": row["purpose"], **invalid[owner]}:
        raise ValueError("Assessment changed an explicitly invalid raw owner")


def _reinjection_witnesses(path: Path, table: pd.DataFrame, invalid: dict) -> Counter:
    owners = table.set_index("observation_id").to_dict("index")
    seen = dict.fromkeys(owners, 0)
    purposes = {"reference": 1, "comparison": 2, "recovery": 4}
    support = Counter()
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            owner, purpose = row["observation_id"], row["purpose"]
            if owner not in owners:
                raise ValueError("Witness belongs to another assessment owner block")
            if purpose == "comparison_ownership":
                if not row["accepted_an_minus_owners"]:
                    raise ValueError("Comparison witness has no accepted alternative owner")
                continue
            if purpose not in purposes or seen[owner] & purposes[purpose]:
                raise ValueError("Unknown or duplicate assessment owner/purpose witness")
            seen[owner] |= purposes[purpose]
            _owned_witness(row, owners[owner], invalid)
            if purpose == "recovery":
                support.update(
                    (
                        row["fold"],
                        hit["reference_id"],
                        owner,
                        row["status"],
                        True,
                        json.dumps(hit, sort_keys=True),
                    )
                    for hit in row["witnesses"]
                )
    if any(mask != 7 for mask in seen.values()):
        raise ValueError("Assessment lacks a reference/comparison/recovery owner witness")
    return support


def _reinjection_unit(action: dict, record: dict, native_path: Path) -> dict:
    argv = action["argv"]
    root, index, validation = (Path(value).resolve() for value in argv[3:6])
    shard = int(argv[argv.index("--shard") + 1])
    if native_path.resolve() != root / f"results/assessment_parts/{shard}/COMPLETE.json" or record["shard"] != shard:
        raise ValueError("Reinjection scientific certificate belongs to another owner block")
    if Path(record["index"]["path"]).resolve() != index or Path(record["validation"]["path"]).resolve() != validation:
        raise ValueError("Reinjection scientific certificate uses other assessment inputs")
    prepared_identity = record["prepared"]
    if Path(prepared_identity["path"]).resolve() != root / "results/assessment_inputs/COMPLETE.json":
        raise ValueError("Reinjection prepared owners belong to another population")
    prepared = _bound_record(prepared_identity, "completed assessment owners")
    common = prepared["binding"]
    if record["binding"] != common | {"shard": shard, "prepared": prepared_identity} or any(
        record[key] != value for key, value in common.items()
    ):
        raise ValueError("Reinjection scientific or prepared-owner binding changed")
    if common["block_size"] != int(argv[argv.index("--block-size") + 1]):
        raise ValueError("Reinjection native owner block size changed")
    for identity in [common["accepted"], common["validation"], common["producer"], *common["translation_producers"]]:
        peptide_inputs.validate_file_identity(identity, "reinjection assessment scientific input")
    if not 0 <= shard < prepared["blocks"]:
        raise ValueError("Reinjection owner block is outside the prepared population")
    reinjection_results._guard_prepared(prepared)
    connection = sqlite3.connect(
        Path(prepared["outputs"]["queries"]["path"]).as_uri() + "?mode=ro&immutable=1", uri=True
    )
    try:
        records = connection.execute(
            "SELECT original, invalid FROM queries WHERE owner_block = ? ORDER BY neutral_mass, observation_id",
            (shard,),
        ).fetchall()
    finally:
        connection.close()
    original = pd.DataFrame([json.loads(row[0]) for row in records], columns=prepared["columns"])
    counters = record["resources"]
    _reference_coverage(record, record["index"], counters)
    if record["observations"] != len(original) or counters["owners"] != sum(row[1] is None for row in records):
        raise ValueError("Reinjection assessment lost prepared physical owners")
    expected = {
        root / f"results/assessment_parts/{shard}/{name}"
        for name in ("observations.parquet", "recovery_support.parquet", "witnesses.jsonl")
    }
    artifacts = _unit_artifacts({value["path"]: value for value in record["outputs"].values()}, expected)
    table = pd.read_parquet(record["outputs"]["observations"]["path"])
    reinjection_results.merge_assessment_rows(original, [(0, table)], dict.fromkeys(original.observation_id, 0), 1)
    invalid = {json.loads(row[0])["observation_id"]: json.loads(row[1]) for row in records if row[1] is not None}
    support = _reinjection_witnesses(Path(record["outputs"]["witnesses"]["path"]), table, invalid)
    emitted = pd.read_parquet(record["outputs"]["recovery_support"]["path"])
    if (
        list(emitted.columns) != list(reinjection_results.SUPPORT_COLUMNS)
        or Counter(emitted.itertuples(index=False, name=None)) != support
    ):
        raise ValueError("Reinjection recovery support differs from its owned witnesses")
    reinjection_results._guard_prepared(prepared)
    return artifacts


def _pooled_states(table: pd.DataFrame, original: pd.DataFrame) -> None:
    source = original.set_index("observation_id").to_dict("index")
    for row in table.to_dict("records"):
        owner = source[row["observation_id"]]
        for status, coverage, witnesses in (
            ("status", "coverage", "witnesses"),
            ("chemical_status", "chemical_coverage", "chemical_witnesses"),
        ):
            proof = json.loads(row[coverage])
            hits = json.loads(row[witnesses])
            _scientific_state(
                row | {coverage: proof, witnesses: hits}, state=status, coverage=coverage, witnesses=witnesses
            )
            if owner["status"] != "ready" and (
                row[status] != owner["status"]
                or row["reason"] != owner["reason"]
                or hits
                or proof["domain_exhausted"] is not False
            ):
                raise ValueError("Pooled assessment changed an explicitly invalid raw owner")
        if row["chemical_domain_exhausted"] != json.loads(row["chemical_coverage"])["domain_exhausted"] or (
            row["chemical_reference_compatible"] != bool(json.loads(row["chemical_witnesses"]))
        ):
            raise ValueError("Pooled chemical state flags contradict their owned witnesses")


def _unit_producers(record: dict) -> None:
    for prefix in ("scientific_producers", "runner"):
        before, after = record[f"{prefix}_at_start"], record[f"{prefix}_at_finish"]
        if before != after:
            raise ValueError("Pooled assessment scientific producers changed during execution")
        if prefix == "scientific_producers" and (
            not before
            or any(Path(path).resolve() != Path(identity["path"]).resolve() for path, identity in before.items())
        ):
            raise ValueError("Pooled scientific producer identities are incomplete or name other sources")
        for identity in before.values() if prefix == "scientific_producers" else [before]:
            peptide_inputs.validate_file_identity(identity, "pooled assessment producer")


def _pooled_local_outputs(directory: Path, shard: int, record: dict, table: pd.DataFrame) -> None:
    local = pd.read_parquet(directory / f"{shard:03d}_local.parquet")
    keys = ["norm", "observation_id", "run", "scan"]
    owned = set(map(tuple, table[keys].to_numpy()))
    if len(local) != record["local_assessments"] or not set(map(tuple, local[keys].to_numpy())).issubset(owned):
        raise ValueError("Pooled local assessment contains another owner or lost local results")
    for row in local.to_dict("records"):
        _reject_interruption(row, {})
    examples = json.loads((directory / f"{shard:03d}_examples.json").read_text())["examples"]
    if any(tuple(example[key] for key in keys) not in owned for example in examples):
        raise ValueError("Pooled selected example belongs to another physical owner")


def _pooled_unit(action: dict, record: dict, native_path: Path, value: dict) -> dict:
    argv = action["argv"]
    root = Path(argv[argv.index("--root") + 1]).resolve()
    shard = int(argv[argv.index("--shard") + 1])
    stage = root / "spectra"
    if native_path.resolve() != stage / f"catalog_assess/{shard:03d}.json" or record["complete"] is not True:
        raise ValueError("Pooled scientific certificate belongs to another owner block")
    if Path(record["reference"]["path"]).resolve() != stage / "catalog_reference.json":
        raise ValueError("Pooled assessment uses another bound reference")
    if Path(record["owner_partition"]["path"]).resolve() != stage / "MASS_OWNER_INPUTS.json":
        raise ValueError("Pooled assessment uses another prepared owner population")
    prepared = _bound_record(record["owner_partition"], "pooled assessment owners")
    if prepared["complete"] is not True or not 0 <= shard < prepared["shards"]:
        raise ValueError("Pooled prepared owner coverage is incomplete")
    expected_input = prepared["blocks"][shard]
    if expected_input["shard"] != shard or record["owner_input"] != expected_input["input"]:
        raise ValueError("Pooled assessment uses another physical owner block")
    if Path(record["owner_input"]["path"]).resolve() != stage / f"mass_owners/{shard:03d}.parquet":
        raise ValueError("Pooled physical owners belong to another population")
    peptide_inputs.validate_file_identity(record["owner_input"], "pooled owner block")
    original = pd.read_parquet(record["owner_input"]["path"])
    counters = record["resource_counters"]
    _reference_coverage(record, record["reference"], counters)
    if (
        record["observations"] != prepared["owner_counts"][shard]
        or record["observations"] != len(original)
        or (counters["owners"] != int(original.status.eq("ready").sum()))
    ):
        raise ValueError("Pooled assessment lost prepared physical owners")
    expected = {
        stage / f"catalog_assess/{shard:03d}{suffix}" for suffix in (".parquet", "_local.parquet", "_examples.json")
    }
    artifacts = _unit_artifacts(value["validated_outputs"], expected)
    table = pd.read_parquet(stage / f"catalog_assess/{shard:03d}.parquet")
    keys = ["observation_id", "norm", "run", "scan"]
    if (
        table.observation_id.duplicated().any()
        or original.observation_id.duplicated().any()
        or not (
            table[keys]
            .sort_values("observation_id")
            .reset_index(drop=True)
            .equals(original[keys].sort_values("observation_id").reset_index(drop=True))
        )
    ):
        raise ValueError("Pooled assessment changed or lost its physical observation owners")
    _pooled_states(table, original)
    _pooled_local_outputs(stage / "catalog_assess", shard, record, table)
    _unit_producers(record)
    return artifacts


def validate_unit(plan: dict, identity: dict, name: str, *, receipt: dict | None = None) -> dict:
    """Validate exact block ownership and exhausted reference coverage.

    Invalid raw owners and observations without source fragments retain their
    scientific states. Technical interruptions cannot pass the resource gate.

    Parameters
    ----------
    plan : dict
        Reviewed native action definitions and wrapper certificate paths.
    identity : dict
        Immutable identity of the consuming plan.
    name : str
        Original native owner-block action name.
    receipt : dict | None
        Candidate wrapper record to validate before publication. Otherwise read
        the previously published wrapper certificate.

    Returns
    -------
    dict
        Validated wrapper with exact native output identities.
    """
    action = plan["actions"][name]
    value = json.loads(Path(action["certificate"]).read_text()) if receipt is None else receipt
    if value["status"] != "complete" or value["plan"] != identity or value["stage"] != name:
        raise ValueError(f"Completed assessment belongs to another plan or block: {name}")
    if value["command"] != action["argv"]:
        raise ValueError(f"Completed assessment used a different command: {name}")
    expected = action["native_certificates"]
    if len(expected) != 1 or set(value["native"]) != set(expected):
        raise ValueError("Assessment must bind exactly its reviewed native certificate")
    native_path = Path(expected[0])
    bound = value["native"][expected[0]]["identity"]
    if Path(bound["path"]).resolve() != native_path.resolve():
        raise ValueError("Assessment native identity belongs to another certificate")
    record = _bound_record(bound, "completed batch scientific certificate")
    command = action["argv"][:3]
    if command == ["-m", PREFIX + "reinjection_results", "assess"]:
        outputs = _reinjection_unit(action, record, native_path)
    elif command == ["-m", PREFIX + "uhgp_clustering_spectra", "assess"]:
        outputs = _pooled_unit(action, record, native_path, value)
    else:
        raise ValueError("Assessment gate accepts only reviewed native owner-block commands")
    if value["validated_outputs"] != outputs:
        raise ValueError("Assessment wrapper output binding differs from native outputs")
    return value


class _MemorySampler:
    def __init__(self) -> None:
        self.peak = 0
        self.samples = 0
        self.error: Exception | None = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, name="assessment-memory")

    def _sample(self) -> None:
        process = psutil.Process()
        try:
            while not self.stop.is_set():
                total = 0
                for child in [process, *process.children(recursive=True)]:
                    try:
                        total += child.memory_full_info().pss
                    except psutil.NoSuchProcess:
                        continue
                self.peak = max(self.peak, total)
                self.samples += 1
                self.stop.wait(1)
        except Exception as error:  # noqa: BLE001 -- relay sampling failures to the execution thread
            self.error = error

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, kind: object, value: object, traceback: object) -> None:
        self.stop.set()
        self.thread.join()
        if self.error is not None:
            raise RuntimeError("Assessment process-tree memory measurement failed") from self.error


def _run_unit(path: Path, plan: dict, identity: dict, name: str) -> dict:
    certificate = Path(plan["actions"][name]["certificate"])
    reused = certificate.exists()
    logger.info("{} owner block {}", "Reusing completed" if reused else "Assessing", name)
    if not reused:
        scratch = Path(os.environ["FIGURE5_ASSESSMENT_SCRATCH"])
        with TemporaryDirectory(prefix=name + "-", dir=scratch) as temporary:
            environment = os.environ | {"TMPDIR": temporary}
            subprocess.run(  # noqa: S603 -- explicit frozen module and reviewed plan; no shell
                [
                    sys.executable,
                    "-m",
                    PREFIX + "figure5_artwork",
                    "execute",
                    "--plan",
                    str(path),
                    "--stage",
                    name,
                    "--resume",
                ],
                check=True,
                env=environment,
            )
    value = validate_unit(plan, identity, name)
    logger.info("Verified owner block {}", name)
    return {
        "stage": name,
        "certificate": peptide_inputs.file_identity(certificate),
        "reused": reused or value["native_reused"],
        "profile": value["execution_profile"],
        "validated_outputs": value["validated_outputs"],
    }


def run_blocks(path: Path, plan: dict, identity: dict, names: list[str], workers: int) -> list[dict]:
    """Run a bounded queue of isolated blocks, retaining completed work on failure."""
    if not names or len(names) > 256 or len(names) != len(set(names)):
        raise ValueError("Assessment execution requires a nonempty bounded distinct block list")
    if not 1 <= workers <= min(64, len(os.sched_getaffinity(0))):
        raise ValueError("Assessment workers exceed the allocated logical CPU affinity")
    remaining = iter(names)
    results = []
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="assessment") as executor:
        running = {executor.submit(_run_unit, path, plan, identity, name) for name in names[:workers]}
        for _ in range(min(workers, len(names))):
            next(remaining)
        while running:
            done, running = wait(running, return_when=FIRST_COMPLETED)
            results.extend(future.result() for future in done)
            for _ in done:
                name = next(remaining, None)
                if name is not None:
                    running.add(executor.submit(_run_unit, path, plan, identity, name))
    by_name = {value["stage"]: value for value in results}
    if len(results) != len(names) or set(by_name) != set(names):
        raise ValueError("Assessment workers did not return every assigned block exactly once")
    return [by_name[name] for name in names]


def validate_batch(plan: dict, identity: dict, name: str) -> dict:
    """Require every assigned unit's bound native outputs before using a batch."""
    specification = plan["batches"][name]
    value = json.loads(Path(specification["certificate"]).read_text())
    if value["status"] != "complete" or value["plan"] != identity or value["batch"] != name:
        raise ValueError("Completed assessment batch belongs to another plan")
    if [unit["stage"] for unit in value["blocks"]] != specification["blocks"]:
        raise ValueError("Completed batch changed its whole owner-block coverage")
    for unit in value["blocks"]:
        expected = Path(plan["actions"][unit["stage"]]["certificate"])
        if unit["certificate"]["path"] != str(expected.resolve()):
            raise ValueError("Batch certificate substituted a different block output")
        peptide_inputs.validate_file_identity(unit["certificate"], "completed batch block certificate")
        completed = validate_unit(plan, identity, unit["stage"])
        if unit["validated_outputs"] != completed["validated_outputs"]:
            raise ValueError("Completed batch scientific outputs changed")
    profile = value["execution_profile"]
    if profile["blocks"] != len(value["blocks"]) or profile["workers"] != min(
        specification["workers"], len(value["blocks"])
    ):
        raise ValueError("Batch measurements changed their assigned workload")
    if profile["fresh_blocks"] != sum(not unit["reused"] for unit in value["blocks"]):
        raise ValueError("Batch profile substituted cached work for fresh execution")
    return value


@app.command()
def execute(
    plan: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    batch: Annotated[str, typer.Option()],
    scratch: Annotated[Path, typer.Option()],
) -> None:
    """Execute a reviewed batch and publish measured technical completion."""
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Assessment batches require a Submitit/sbatch allocation")
    if os.environ["FIGURE5_STAGE"] != batch:
        raise ValueError("Assessment batch differs from its submitted allocation stage")
    identity = peptide_inputs.file_identity(plan)
    value = json.loads(plan.read_text())
    specification = value["batches"][batch]
    destination = Path(specification["certificate"])
    if destination.exists():
        raise FileExistsError("Completed assessment batches must not be overwritten")
    reinjection_provenance.start_workspace(
        destination.parent,
        destination.parent.parent.parent,
        {"plan": identity, "batch": batch, "specification": specification},
        resume=True,
    )
    logger.remove()
    logger.add(sys.stdout)
    logger.add(destination.parent / "batch.log")
    scratch.mkdir(parents=True, exist_ok=True)
    if not os.access(scratch, os.W_OK | os.X_OK):
        raise ValueError("Assessment scratch directory is not writable")
    os.environ["FIGURE5_ASSESSMENT_SCRATCH"] = str(scratch)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[variable] = "1"
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with _MemorySampler() as sampled:
        results = run_blocks(plan, value, identity, specification["blocks"], specification["workers"])
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    peptide_inputs.validate_file_identity(identity, "consumed assessment batch plan")
    profile = {
        "elapsed_seconds": time.monotonic() - started,
        "cpu_user_seconds": after.ru_utime - before.ru_utime,
        "cpu_system_seconds": after.ru_stime - before.ru_stime,
        "sampled_peak_pss_bytes": sampled.peak,
        "memory_samples": sampled.samples,
        "memory_sample_interval_seconds": 1,
        "memory_measurement": "sampled aggregate proportional memory of coordinator and concurrent descendants",
        "workers": min(specification["workers"], len(results)),
        "blocks": len(results),
        "fresh_blocks": sum(not result["reused"] for result in results),
        "cpu_topology": cpu_topology(),
    }
    with destination.open("x") as handle:
        json.dump(
            {
                "status": "complete",
                "completion_scope": "complete block execution; scientific states retained upstream",
                "plan": identity,
                "batch": batch,
                "blocks": results,
                "execution_profile": profile,
            },
            handle,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        handle.write("\n")


if __name__ == "__main__":
    app()
