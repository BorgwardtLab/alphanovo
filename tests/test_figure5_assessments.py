"""Complete owner batches retain scientific coverage and bounded execution."""

import copy
import json
import os
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import figure5_assessments as assessments
from experiments.metaproteomics_explorations import reinjection_results
from scripts.dda_search import peptide_inputs


@pytest.fixture
def measured_profile():
    return {
        "elapsed_seconds": 3600,
        "peak_rss_kib": 4 * 1024**2,
        "sampled_peak_pss_bytes": 32 * 1024**3,
        "cpu_topology": {"logical_cpus": 8, "physical_cpus": 4, "threads_per_core": 2},
        "workers": 8,
        "blocks": 16,
        "fresh_blocks": 16,
    }


@pytest.mark.parametrize("size", [1, 8, 16, 256])
def test_grouping_preserves_all_whole_owners_and_order(size):
    names = [f"reinjection-assess-{number:04d}" for number in range(511)]
    groups = assessments.group_blocks(names, size)
    assert [name for group in groups for name in group] == names
    assert all(1 <= len(group) <= size for group in groups)
    assert groups[-1] == names[(len(groups) - 1) * size :]


@pytest.mark.parametrize(("names", "size"), [(["owner", "owner"], 8), (["owner"], 0), (["owner"], 257)])
def test_grouping_rejects_duplicate_owners_and_unbounded_batches(names, size):
    with pytest.raises(ValueError, match="bounded size and distinct"):
        assessments.group_blocks(names, size)


def test_grouping_empty_domain_does_not_invent_a_job():
    assert assessments.group_blocks([], 16) == []


def test_measured_batch_sizes_physical_cores_and_rightsizes_tail_with_headroom(measured_profile):
    whole = assessments.batch_resources(measured_profile, 8, 16, measured_batch=True)
    tail = assessments.batch_resources(measured_profile, 8, 3, measured_batch=True)
    assert whole["cpus"] == 4
    assert tail["cpus"] == 2
    assert tail["memory_gb"] < whole["memory_gb"]
    assert tail["memory_gb"] >= 1.5 * 32 * 3 / 8 + 8
    assert tail["hours"] <= whole["hours"]
    assert tail["hours"] >= 1


def test_single_thread_topology_and_batch_waves_change_allocation(measured_profile):
    measured_profile["cpu_topology"].update(physical_cpus=8, threads_per_core=1)
    first = assessments.batch_resources(measured_profile, 8, 16, measured_batch=True)
    more = assessments.batch_resources(measured_profile, 8, 32, measured_batch=True)
    assert first["cpus"] == more["cpus"] == 8
    assert first["memory_gb"] == more["memory_gb"]
    assert more["hours"] > first["hours"]


@pytest.mark.parametrize(("workers", "blocks"), [(0, 16), (65, 16), (8, 0), (8, 257)])
def test_sizing_rejects_unbounded_workers_or_owner_batches(measured_profile, workers, blocks):
    with pytest.raises(ValueError, match="bounds"):
        assessments.batch_resources(measured_profile, workers, blocks, measured_batch=True)


def test_sizing_rejects_cached_full_batch_and_unmeasured_higher_concurrency(measured_profile):
    measured_profile["fresh_blocks"] = 15
    with pytest.raises(ValueError, match="fresh batch"):
        assessments.batch_resources(measured_profile, 8, 16, measured_batch=True)
    measured_profile["fresh_blocks"] = 16
    with pytest.raises(ValueError, match="concurrency"):
        assessments.batch_resources(measured_profile, 9, 16, measured_batch=True)


@pytest.mark.parametrize("field", ["elapsed_seconds", "sampled_peak_pss_bytes"])
def test_sizing_requires_positive_measured_resources(measured_profile, field):
    measured_profile[field] = 0
    with pytest.raises(ValueError, match="positive"):
        assessments.batch_resources(measured_profile, 8, 16, measured_batch=True)


def test_sizing_requires_positive_smt_measurement(measured_profile):
    measured_profile["cpu_topology"]["threads_per_core"] = 0
    with pytest.raises(ValueError, match="positive"):
        assessments.batch_resources(measured_profile, 8, 16, measured_batch=True)


def test_single_block_profile_cannot_remove_full_batch_initial_reserves(measured_profile):
    resources = assessments.batch_resources(measured_profile, 8, 16, measured_batch=False)
    assert resources["cpus"] == 4
    assert resources["memory_gb"] >= 96
    assert resources["hours"] >= 6


def test_run_blocks_bounds_actual_children_and_restores_requested_order(tmp_path, monkeypatch):
    names = [f"block-{number}" for number in range(7)]
    active = peak = 0
    started, pids = [], []
    lock = threading.Lock()
    first_wave = threading.Barrier(2)

    def child(_path, _plan, _identity, name):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            started.append(name)
        try:
            if name in names[:2]:
                first_wave.wait(timeout=10)
            result = subprocess.run(  # noqa: S603 -- fixed tiny Python child; no shell or external inputs
                [sys.executable, "-c", "import os; print(os.getpid())"], check=True, capture_output=True, text=True
            )
            with lock:
                pids.append(int(result.stdout))
            return {"stage": name, "certificate": {"path": name}}
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(assessments.os, "sched_getaffinity", lambda _pid: {0, 1})
    monkeypatch.setattr(assessments, "_run_unit", child)
    results = assessments.run_blocks(tmp_path / "plan.json", {}, {}, names, 2)
    assert [value["stage"] for value in results] == names
    assert set(started) == set(names)
    assert len(pids) == len(set(pids)) == len(names)
    assert peak == 2
    assert active == 0


@pytest.mark.parametrize(("names", "workers"), [([], 1), (["a", "a"], 1), (["a"], 0), (["a"], 3)])
def test_invalid_execution_bounds_start_no_children(tmp_path, monkeypatch, names, workers):
    monkeypatch.setattr(assessments.os, "sched_getaffinity", lambda _pid: {0, 1})

    def forbidden(*_args):
        pytest.fail("Invalid batch started an assessment")

    monkeypatch.setattr(assessments, "_run_unit", forbidden)
    with pytest.raises(ValueError):
        assessments.run_blocks(tmp_path / "plan.json", {}, {}, names, workers)


def test_child_failure_stops_new_work_and_preserves_completed_units(tmp_path, monkeypatch):
    names = ["completed", "failed", "unstarted"]
    started = []
    completed = tmp_path / "completed.json"

    def child(_path, _plan, _identity, name):
        started.append(name)
        if name == "failed":
            raise subprocess.CalledProcessError(17, [name])
        completed.write_text(json.dumps({"stage": name}))
        return {"stage": name}

    monkeypatch.setattr(assessments, "_run_unit", child)
    with pytest.raises(subprocess.CalledProcessError) as failure:
        assessments.run_blocks(tmp_path / "plan.json", {}, {}, names, 1)
    assert failure.value.returncode == 17
    assert started == names[:2]
    assert json.loads(completed.read_text()) == {"stage": "completed"}


def _record(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return peptide_inputs.file_identity(path)


@pytest.fixture
def unit_files(tmp_path):
    producer = tmp_path / "producer.py"
    producer.write_text("SCIENTIFIC_DEFINITION = 'unchanged'\n")
    reference = _record(
        tmp_path / "reference.json",
        {
            "status": "complete",
            "settings": {},
            "partitions": [{"index": {"path": str(tmp_path / f"partition-{number}.sqlite")}} for number in range(2)],
        },
    )
    return {"producer": peptide_inputs.file_identity(producer), "reference": reference}


@pytest.fixture
def owner_states():
    return ["complete_hit", "complete_no_hit", "invalid", "incomplete"]


@pytest.fixture
def scientific_results(owner_states):
    results = []
    for number, state in enumerate(owner_states):
        results.append(
            {
                "observation_id": f"owner-{number}",
                "fold": "A",
                "run": "run",
                "scan": number,
                "status": state,
                "reason": "invalid_raw"
                if state == "invalid"
                else "no_observed_source_fragments"
                if state == "incomplete"
                else "",
                "coverage": {"domain_exhausted": state.startswith("complete")},
                "witnesses": [{"reference_id": "candidate", "mods": "", "mod_sites": ""}]
                if state == "complete_hit"
                else [],
            }
        )
    return results


@pytest.fixture
def counters():
    return {
        "domain_exhausted": True,
        "reference_partitions": 2,
        "partitions_exhausted": 2,
        "owners": 3,
        "active_owners": 2,
    }


def _wrapper(root, name, action, native, outputs):
    plan = {"actions": {name: action}}
    path = root / "PLAN.json"
    identity = _record(path, plan)
    wrapper = {
        "status": "complete",
        "plan": identity,
        "stage": name,
        "command": action["argv"],
        "native": {action["native_certificates"][0]: {"identity": native}},
        "validated_outputs": outputs,
        "native_reused": False,
        "execution_profile": {"elapsed_seconds": 1, "peak_rss_kib": 1024},
    }
    _record(Path(action["certificate"]), wrapper)
    return {"plan": plan, "path": path, "identity": identity, "name": name, "wrapper": wrapper, "action": action}


@pytest.fixture
def reinjection_unit(tmp_path, unit_files, scientific_results, counters):
    root = tmp_path / "reinjection"
    reference_path = root / "screen/index/reference.json"
    reference = _record(reference_path, json.loads(Path(unit_files["reference"]["path"]).read_text()))
    validation = _record(root / "provenance/SCREEN_VALIDATION.json", {"status": "complete"})
    accepted = _record(root / "results/accepted/COMPLETE.json", {"complete": True})
    common = {
        "index": reference,
        "validation": validation,
        "accepted": accepted,
        "settings": {},
        "producer": unit_files["producer"],
        "block_size": 2048,
        "translation_producers": [],
    }
    original = pd.DataFrame(
        [
            {key: row[key] for key in ("observation_id", "fold", "run", "scan")}
            | {"accepted": True, "arm": "augmented"}
            for row in scientific_results
        ]
    )
    queries = root / "results/assessment_inputs/queries.sqlite"
    queries.parent.mkdir(parents=True)
    connection = sqlite3.connect(queries)
    try:
        connection.execute("CREATE TABLE queries(observation_id, neutral_mass, owner_block, original, invalid)")
        connection.executemany(
            "INSERT INTO queries VALUES(?,?,?,?,?)",
            [
                (
                    row["observation_id"],
                    number,
                    0,
                    json.dumps(row),
                    json.dumps(scientific_results[number]) if number == 2 else None,
                )
                for number, row in enumerate(original.to_dict("records"))
            ],
        )
        connection.execute("CREATE INDEX owner_blocks ON queries(owner_block,neutral_mass,observation_id)")
        connection.commit()
    finally:
        connection.close()
    prepared = _record(
        root / "results/assessment_inputs/COMPLETE.json",
        {
            "binding": common,
            "blocks": 1,
            "observations": 4,
            "columns": list(original.columns),
            "outputs": {"queries": peptide_inputs.file_identity(queries)},
            "physical_states": {"queries": reinjection_results._physical_state(queries)},
            "source_states": {},
        },
    )
    directory = root / "results/assessment_parts/0"
    directory.mkdir(parents=True)
    table = original.copy()
    for purpose in ("reference", "comparison", "recovery"):
        table[f"{purpose}_state"] = [row["status"] for row in scientific_results]
    table["same_spectrum_alternative"] = False
    table["elsewhere_alternative"] = False
    table.to_parquet(directory / "observations.parquet", index=False)
    with (directory / "witnesses.jsonl").open("w") as handle:
        for row in scientific_results:
            for purpose in ("reference", "comparison", "recovery"):
                handle.write(json.dumps({"purpose": purpose, **row}) + "\n")
    pd.DataFrame(
        [
            {
                "fold": "A",
                "candidate_id": "candidate",
                "observation_id": "owner-0",
                "state": "complete_hit",
                "full_length": True,
                "witness": json.dumps(scientific_results[0]["witnesses"][0], sort_keys=True),
            }
        ],
        columns=reinjection_results.SUPPORT_COLUMNS,
    ).to_parquet(directory / "recovery_support.parquet", index=False)
    outputs = {
        name: peptide_inputs.file_identity(directory / suffix)
        for name, suffix in (
            ("observations", "observations.parquet"),
            ("recovery_support", "recovery_support.parquet"),
            ("witnesses", "witnesses.jsonl"),
        )
    }
    native = _record(
        directory / "COMPLETE.json",
        {
            **common,
            "binding": common | {"shard": 0, "prepared": prepared},
            "shard": 0,
            "prepared": prepared,
            "observations": 4,
            "resources": counters,
            "outputs": outputs,
        },
    )
    name = "reinjection-assess-0000"
    action = {
        "argv": [
            "-m",
            assessments.PREFIX + "reinjection_results",
            "assess",
            str(root),
            str(reference_path),
            str(Path(validation["path"])),
            "--shard",
            "0",
            "--block-size",
            "2048",
        ],
        "native_certificates": [native["path"]],
        "certificate": str(root / "execution" / name / "COMPLETE.json"),
    }
    return _wrapper(root, name, action, native, {value["path"]: value for value in outputs.values()})


@pytest.fixture
def pooled_unit(tmp_path, unit_files, scientific_results, counters):
    root = tmp_path / "pooled"
    stage = root / "spectra"
    reference = _record(stage / "catalog_reference.json", json.loads(Path(unit_files["reference"]["path"]).read_text()))
    sources = pd.DataFrame(
        [
            {key: row[key] for key in ("observation_id", "run", "scan")}
            | {
                "norm": "PEPTIDEK",
                "status": "invalid" if row["status"] == "invalid" else "ready",
                "reason": "invalid_raw" if row["status"] == "invalid" else "",
            }
            for row in scientific_results
        ]
    )
    owners = stage / "mass_owners/000.parquet"
    owners.parent.mkdir(parents=True)
    sources.to_parquet(owners, index=False)
    source = peptide_inputs.file_identity(owners)
    prepared = _record(
        stage / "MASS_OWNER_INPUTS.json",
        {"complete": True, "shards": 1, "owner_counts": [4], "blocks": [{"shard": 0, "input": source}]},
    )
    directory = stage / "catalog_assess"
    directory.mkdir()
    rows = [
        {key: result[key] for key in ("observation_id", "run", "scan", "status", "reason")}
        | {
            "norm": "PEPTIDEK",
            "coverage": json.dumps(result["coverage"]),
            "witnesses": json.dumps(result["witnesses"]),
            "chemical_status": result["status"],
            "chemical_coverage": json.dumps(result["coverage"]),
            "chemical_witnesses": json.dumps(result["witnesses"]),
            "chemical_domain_exhausted": result["coverage"]["domain_exhausted"],
            "chemical_reference_compatible": bool(result["witnesses"]),
        }
        for result in scientific_results
    ]
    pd.DataFrame(rows).to_parquet(directory / "000.parquet", index=False)
    pd.DataFrame(columns=["observation_id", "norm", "run", "scan", "status", "reason"]).to_parquet(
        directory / "000_local.parquet", index=False
    )
    _record(directory / "000_examples.json", {"examples": []})
    native = _record(
        directory / "000.json",
        {
            "complete": True,
            "reference": reference,
            "settings": {},
            "owner_partition": prepared,
            "owner_input": source,
            "observations": 4,
            "local_assessments": 0,
            "resource_counters": counters,
            "scientific_producers_at_start": {unit_files["producer"]["path"]: unit_files["producer"]},
            "scientific_producers_at_finish": {unit_files["producer"]["path"]: unit_files["producer"]},
            "runner_at_start": unit_files["producer"],
            "runner_at_finish": unit_files["producer"],
        },
    )
    name = "clustering-assess-0000"
    action = {
        "argv": ["-m", assessments.PREFIX + "uhgp_clustering_spectra", "assess", "--root", str(root), "--shard", "0"],
        "native_certificates": [native["path"]],
        "certificate": str(root / "execution" / name / "COMPLETE.json"),
    }
    outputs = {
        str(path.resolve()): peptide_inputs.file_identity(path)
        for path in (directory / "000.parquet", directory / "000_local.parquet", directory / "000_examples.json")
    }
    return _wrapper(root, name, action, native, outputs)


@pytest.fixture(params=["reinjection_unit", "pooled_unit"])
def unit(request):
    return request.getfixturevalue(request.param)


def _refresh_native(unit, record):
    native_path = Path(unit["action"]["native_certificates"][0])
    identity = _record(native_path, record)
    unit["wrapper"]["native"][str(native_path)]["identity"] = identity
    _record(Path(unit["action"]["certificate"]), unit["wrapper"])


def _native(unit):
    return json.loads(Path(unit["action"]["native_certificates"][0]).read_text())


def test_unit_preserves_invalid_raw_and_no_fragment_owners(unit):
    completed = assessments.validate_unit(unit["plan"], unit["identity"], unit["name"])
    assert completed["validated_outputs"] == unit["wrapper"]["validated_outputs"]
    assert completed["native_reused"] is False
    counters_ = _native(unit).get("resources", _native(unit).get("resource_counters"))
    assert counters_["owners"] == 3
    assert counters_["active_owners"] == 2


def test_unit_requires_durable_output_bindings(unit):
    unit["wrapper"].pop("validated_outputs")
    with pytest.raises(KeyError, match="validated_outputs"):
        assessments.validate_unit(unit["plan"], unit["identity"], unit["name"], receipt=unit["wrapper"])


@pytest.fixture
def batch_unit(reinjection_unit, tmp_path, monkeypatch):
    unit = reinjection_unit
    name = "reinjection-assess-batch-test"
    certificate = tmp_path / "reinjection" / "execution" / name / "COMPLETE.json"
    unit["plan"]["batches"] = {name: {"blocks": [unit["name"]], "workers": 1, "certificate": str(certificate)}}
    unit["identity"] = _record(unit["path"], unit["plan"])
    unit["wrapper"]["plan"] = unit["identity"]
    _record(Path(unit["action"]["certificate"]), unit["wrapper"])
    monkeypatch.setenv("SLURM_JOB_ID", "11001")
    monkeypatch.setenv("FIGURE5_STAGE", name)
    monkeypatch.setattr(
        assessments, "cpu_topology", lambda: {"logical_cpus": 2, "physical_cpus": 1, "threads_per_core": 2}
    )
    yield unit, name, certificate, tmp_path / "scratch"
    assessments.logger.remove()


def test_batch_profiles_all_processes_and_never_qualifies_cached_work(batch_unit):
    unit, name, certificate, scratch = batch_unit
    assessments.execute(unit["path"], name, scratch)
    value = assessments.validate_batch(unit["plan"], unit["identity"], name)
    profile = value["execution_profile"]
    assert profile["memory_samples"] > 0
    assert profile["sampled_peak_pss_bytes"] > 0
    assert profile["elapsed_seconds"] > 0
    assert profile["blocks"] == profile["workers"] == 1
    assert profile["fresh_blocks"] == 0
    assert value["blocks"][0]["reused"]
    assert value["blocks"][0]["validated_outputs"] == unit["wrapper"]["validated_outputs"]
    with pytest.raises(ValueError, match="fresh batch"):
        assessments.batch_resources(profile, 1, 1, measured_batch=True)
    identity = peptide_inputs.file_identity(certificate)
    with pytest.raises(FileExistsError, match="must not be overwritten"):
        assessments.execute(unit["path"], name, scratch)
    assert peptide_inputs.file_identity(certificate) == identity


def test_batch_failure_preserves_units_and_requires_terminal_retry(batch_unit, monkeypatch):
    unit, name, certificate, scratch = batch_unit
    identity = peptide_inputs.file_identity(Path(unit["action"]["certificate"]))
    run = assessments.run_blocks

    def failure(*_args):
        raise subprocess.CalledProcessError(17, ["assessment"])

    monkeypatch.setattr(assessments, "run_blocks", failure)
    with pytest.raises(subprocess.CalledProcessError):
        assessments.execute(unit["path"], name, scratch)
    assert not certificate.exists()
    assert peptide_inputs.file_identity(Path(unit["action"]["certificate"])) == identity
    started = (certificate.parent / "STARTED.json").read_bytes()

    def state(command, **_kwargs):
        assert command[:5] == ["sacct", "-X", "-n", "-j", "11001"]
        return subprocess.CompletedProcess(command, 0, stdout="RUNNING|\n")

    monkeypatch.setattr(assessments.reinjection_provenance.subprocess, "run", state)
    with pytest.raises(ValueError, match="live or unknown"):
        assessments.execute(unit["path"], name, scratch)
    assert (certificate.parent / "STARTED.json").read_bytes() == started

    def terminal(command, **_kwargs):
        assert command[:5] == ["sacct", "-X", "-n", "-j", "11001"]
        return subprocess.CompletedProcess(command, 0, stdout="FAILED|\n")

    monkeypatch.setattr(assessments.reinjection_provenance.subprocess, "run", terminal)
    monkeypatch.setattr(assessments, "run_blocks", run)
    assessments.execute(unit["path"], name, scratch)
    archives = list(certificate.parent.parent.parent.glob(f"interrupted/execution/{name}/*/STARTED.json"))
    assert len(archives) == 1
    assert archives[0].read_bytes() == started
    assert assessments.validate_batch(unit["plan"], unit["identity"], name)["blocks"][0]["reused"]


def test_batches_cannot_start_on_the_headnode(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="allocation"):
        assessments.execute(tmp_path / "missing.json", "batch", tmp_path / "scratch")
    assert not (tmp_path / "scratch").exists()


@pytest.mark.parametrize("field", ["stage", "plan", "command"])
def test_unit_rejects_other_plan_block_or_command(unit, field):
    unit["wrapper"][field] = "other"
    _record(Path(unit["action"]["certificate"]), unit["wrapper"])
    with pytest.raises(ValueError, match=r"another plan|different command"):
        assessments.validate_unit(unit["plan"], unit["identity"], unit["name"])


@pytest.mark.parametrize("failure", ["missing", "extra", "wrong_identity"])
def test_unit_requires_exact_native_certificate_set(unit, failure):
    native = unit["wrapper"]["native"]
    if failure == "missing":
        native.clear()
    elif failure == "extra":
        native["extra"] = copy.deepcopy(next(iter(native.values())))
    else:
        next(iter(native.values()))["identity"] = unit["wrapper"]["plan"]
    _record(Path(unit["action"]["certificate"]), unit["wrapper"])
    with pytest.raises(ValueError, match=r"native certificate|another certificate"):
        assessments.validate_unit(unit["plan"], unit["identity"], unit["name"])


def test_unit_rejects_changed_native_certificate_before_reading_outputs(unit):
    Path(unit["action"]["native_certificates"][0]).write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        assessments.validate_unit(unit["plan"], unit["identity"], unit["name"])


@pytest.mark.parametrize("failure", ["incomplete", "zero", "lower", "false_positive"])
def test_unit_rejects_incomplete_or_forged_partition_coverage(unit, failure):
    record = _native(unit)
    counters_ = record["resources"] if "resources" in record else record["resource_counters"]
    if failure == "incomplete":
        counters_["domain_exhausted"] = False
    elif failure == "false_positive":
        counters_["partitions_exhausted"] = 1
    else:
        counters_.update(
            partitions_exhausted=0 if failure == "zero" else 1, reference_partitions=0 if failure == "zero" else 1
        )
    _refresh_native(unit, record)
    with pytest.raises(ValueError, match=r"reference domain|reference partition"):
        assessments.validate_unit(unit["plan"], unit["identity"], unit["name"])


def test_unit_rejects_changed_reference_descriptor(unit):
    record = _native(unit)
    reference = record["index"] if "index" in record else record["reference"]
    Path(reference["path"]).write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        assessments.validate_unit(unit["plan"], unit["identity"], unit["name"])


def test_unit_rejects_mutated_output_content(unit):
    path = Path(next(iter(unit["wrapper"]["validated_outputs"])))
    path.write_bytes(b"changed output")
    with pytest.raises(ValueError, match="changed"):
        assessments.validate_unit(unit["plan"], unit["identity"], unit["name"])


@pytest.mark.parametrize("failure", ["missing", "extra", "identity_path"])
def test_pooled_requires_complete_output_bindings(pooled_unit, failure):
    outputs = pooled_unit["wrapper"]["validated_outputs"]
    if failure == "missing":
        outputs.pop(next(iter(outputs)))
    elif failure == "extra":
        outputs["extra"] = copy.deepcopy(next(iter(outputs.values())))
    else:
        next(iter(outputs.values()))["path"] = pooled_unit["identity"]["path"]
    _record(Path(pooled_unit["action"]["certificate"]), pooled_unit["wrapper"])
    with pytest.raises(ValueError, match=r"native artifacts|another artifact"):
        assessments.validate_unit(pooled_unit["plan"], pooled_unit["identity"], pooled_unit["name"])


def test_reuse_validates_completed_unit_without_launching(reinjection_unit, tmp_path, monkeypatch):
    monkeypatch.setenv("FIGURE5_ASSESSMENT_SCRATCH", str(tmp_path))

    def forbidden(*_args, **_kwargs):
        pytest.fail("Completed owner block was rerun")

    monkeypatch.setattr(assessments.subprocess, "run", forbidden)
    reinjection_unit["wrapper"]["native_reused"] = True
    _record(Path(reinjection_unit["action"]["certificate"]), reinjection_unit["wrapper"])
    result = assessments._run_unit(
        reinjection_unit["path"], reinjection_unit["plan"], reinjection_unit["identity"], reinjection_unit["name"]
    )
    assert result["reused"]
    assert result["validated_outputs"] == reinjection_unit["wrapper"]["validated_outputs"]


def test_stale_reuse_fails_without_rerunning_native(unit, tmp_path, monkeypatch):
    monkeypatch.setenv("FIGURE5_ASSESSMENT_SCRATCH", str(tmp_path))
    Path(unit["action"]["native_certificates"][0]).write_text("{}")

    def forbidden(*_args, **_kwargs):
        pytest.fail("Stale completed block was silently rerun")

    monkeypatch.setattr(assessments.subprocess, "run", forbidden)
    with pytest.raises(ValueError, match="changed"):
        assessments._run_unit(unit["path"], unit["plan"], unit["identity"], unit["name"])


def _refresh_outputs(unit):
    outputs = unit["wrapper"]["validated_outputs"]
    unit["wrapper"]["validated_outputs"] = {path: peptide_inputs.file_identity(Path(path)) for path in outputs}
    record = _native(unit)
    if "outputs" in record:
        record["outputs"] = {
            name: peptide_inputs.file_identity(Path(value["path"])) for name, value in record["outputs"].items()
        }
    _refresh_native(unit, record)


def _main_table(unit):
    return next(
        Path(path)
        for path in unit["wrapper"]["validated_outputs"]
        if path.endswith(("observations.parquet", "/000.parquet"))
    )


@pytest.mark.parametrize("failure", ["missing", "duplicate", "physical_owner"])
def test_native_outputs_must_cover_exact_original_physical_owners(unit, failure):
    path = _main_table(unit)
    frame = pd.read_parquet(path)
    if failure == "missing":
        frame = frame.iloc[:-1]
    elif failure == "duplicate":
        frame.loc[3, "observation_id"] = frame.loc[2, "observation_id"]
    else:
        frame.loc[0, "scan"] += 1
    frame.to_parquet(path, index=False)
    _refresh_outputs(unit)
    with pytest.raises(ValueError, match=r"physical observation|query owners|immutable accepted"):
        assessments.validate_unit(unit["plan"], unit["identity"], unit["name"])


@pytest.mark.parametrize(
    "reason",
    [
        "cohort_domain_interrupted: disk failure",
        "chemical_domain_interrupted: out of memory",
        "resource_or_input_failure: broken read",
    ],
)
def test_technical_interruption_fails_gate_despite_complete_execution(unit, reason):
    if unit["name"].startswith("reinjection"):
        path = next(Path(path) for path in unit["wrapper"]["validated_outputs"] if path.endswith("witnesses.jsonl"))
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if row["observation_id"] == "owner-3":
                row["reason"] = reason
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        path = _main_table(unit)
        frame = pd.read_parquet(path)
        frame.loc[3, "reason"] = reason
        frame.to_parquet(path, index=False)
    _refresh_outputs(unit)
    with pytest.raises(ValueError, match="technical domain interruption"):
        assessments.validate_unit(unit["plan"], unit["identity"], unit["name"])


@pytest.mark.parametrize("failure", ["missing", "duplicate", "state", "physical_owner", "coverage"])
def test_reinjection_witnesses_bind_each_owner_and_every_purpose(reinjection_unit, failure):
    path = next(
        Path(path) for path in reinjection_unit["wrapper"]["validated_outputs"] if path.endswith("witnesses.jsonl")
    )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if failure == "missing":
        rows.pop()
    elif failure == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif failure == "state":
        rows[0]["status"] = "complete_no_hit"
    elif failure == "physical_owner":
        rows[0]["fold"] = "B"
    else:
        rows[0]["coverage"]["domain_exhausted"] = False
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    _refresh_outputs(reinjection_unit)
    with pytest.raises(
        ValueError, match=r"owner witness|owner/purpose|states differ|physical observation|domain coverage"
    ):
        assessments.validate_unit(reinjection_unit["plan"], reinjection_unit["identity"], reinjection_unit["name"])


def test_reinjection_recovery_support_matches_exact_recovery_witnesses(reinjection_unit):
    path = next(
        Path(path)
        for path in reinjection_unit["wrapper"]["validated_outputs"]
        if path.endswith("recovery_support.parquet")
    )
    frame = pd.read_parquet(path)
    frame.loc[0, "candidate_id"] = "another candidate"
    frame.to_parquet(path, index=False)
    _refresh_outputs(reinjection_unit)
    with pytest.raises(ValueError, match="support differs"):
        assessments.validate_unit(reinjection_unit["plan"], reinjection_unit["identity"], reinjection_unit["name"])


def test_reinjection_prepared_query_database_is_guarded_without_a_full_rehash(reinjection_unit, monkeypatch):
    native = _native(reinjection_unit)
    prepared = json.loads(Path(native["prepared"]["path"]).read_text())
    query = Path(prepared["outputs"]["queries"]["path"])
    validate = assessments.peptide_inputs.validate_file_identity

    def forbid_full_query_hash(identity, label):
        assert Path(identity["path"]) != query
        return validate(identity, label)

    monkeypatch.setattr(assessments.peptide_inputs, "validate_file_identity", forbid_full_query_hash)
    assessments.validate_unit(reinjection_unit["plan"], reinjection_unit["identity"], reinjection_unit["name"])
    query.write_bytes(b"changed prepared database")
    with pytest.raises(ValueError, match="physical state"):
        assessments.validate_unit(reinjection_unit["plan"], reinjection_unit["identity"], reinjection_unit["name"])


def test_candidate_receipt_validates_before_complete_marker_exists(unit):
    Path(unit["action"]["certificate"]).unlink()
    value = assessments.validate_unit(unit["plan"], unit["identity"], unit["name"], receipt=unit["wrapper"])
    assert value["status"] == "complete"
    assert not Path(unit["action"]["certificate"]).exists()


def test_fresh_unit_uses_an_isolated_child_scratch_directory(reinjection_unit, tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("FIGURE5_ASSESSMENT_SCRATCH", str(scratch))
    target = Path(reinjection_unit["action"]["certificate"])
    target.unlink()
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps(reinjection_unit["wrapper"]))
    proof = tmp_path / "child.json"
    real_run = subprocess.run
    code = (
        "import json, os, pathlib, sys; "
        "temporary = pathlib.Path(os.environ['TMPDIR']); "
        "assert temporary.is_dir(); "
        "pathlib.Path(sys.argv[2]).write_text(pathlib.Path(sys.argv[1]).read_text()); "
        "pathlib.Path(sys.argv[3]).write_text(json.dumps({'pid': os.getpid(), 'temporary': str(temporary)}))"
    )

    def tiny_child(command, **kwargs):
        assert command[:3] == [sys.executable, "-m", assessments.PREFIX + "figure5_artwork"]
        assert command[command.index("--stage") + 1] == reinjection_unit["name"]
        return real_run([sys.executable, "-c", code, str(candidate), str(target), str(proof)], **kwargs)

    monkeypatch.setattr(assessments.subprocess, "run", tiny_child)
    result = assessments._run_unit(
        reinjection_unit["path"], reinjection_unit["plan"], reinjection_unit["identity"], reinjection_unit["name"]
    )
    child = json.loads(proof.read_text())
    assert child["pid"] != os.getpid()
    assert Path(child["temporary"]).parent == scratch
    assert not Path(child["temporary"]).exists()
    assert not result["reused"]
    assert result["validated_outputs"] == reinjection_unit["wrapper"]["validated_outputs"]


@pytest.mark.parametrize("failure", ["foreign_owner", "technical_failure", "foreign_example"])
def test_pooled_local_and_example_outputs_keep_ownership_and_technical_coverage(pooled_unit, failure):
    path = _main_table(pooled_unit).with_name("000_local.parquet")
    if failure == "foreign_example":
        examples = path.with_name("000_examples.json")
        _record(
            examples, {"examples": [{"norm": "PEPTIDEK", "observation_id": "owner-0", "run": "other run", "scan": 0}]}
        )
    else:
        pd.DataFrame(
            [
                {
                    "norm": "PEPTIDEK",
                    "observation_id": "owner-0",
                    "run": "other run" if failure == "foreign_owner" else "run",
                    "scan": 0,
                    "status": "incomplete",
                    "reason": "resource_or_input_failure: broken read"
                    if failure == "technical_failure"
                    else "no_observed_source_fragments",
                }
            ]
        ).to_parquet(path, index=False)
        native = _native(pooled_unit)
        native["local_assessments"] = 1
        _refresh_native(pooled_unit, native)
    _refresh_outputs(pooled_unit)
    with pytest.raises(ValueError, match=r"another owner|another physical owner|technical domain interruption"):
        assessments.validate_unit(pooled_unit["plan"], pooled_unit["identity"], pooled_unit["name"])


@pytest.mark.parametrize("failure", ["changed_during_execution", "empty", "wrong_source_key", "mutated_file"])
def test_pooled_producer_dictionary_binds_exact_unchanged_scientific_sources(pooled_unit, failure):
    record = _native(pooled_unit)
    before = record["scientific_producers_at_start"]
    if failure == "changed_during_execution":
        record["scientific_producers_at_finish"] = {}
    elif failure == "empty":
        record["scientific_producers_at_start"] = {}
        record["scientific_producers_at_finish"] = {}
    elif failure == "wrong_source_key":
        changed = {"another.py": next(iter(before.values()))}
        record["scientific_producers_at_start"] = changed
        record["scientific_producers_at_finish"] = changed
    else:
        Path(next(iter(before.values()))["path"]).write_text("scientific source changed")
    _refresh_native(pooled_unit, record)
    with pytest.raises(ValueError, match=r"producers changed|producer identities|producer identity changed"):
        assessments.validate_unit(pooled_unit["plan"], pooled_unit["identity"], pooled_unit["name"])
