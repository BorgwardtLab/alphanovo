"""Full-population native-hit reuse, source isolation and correction barriers."""

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from scripts.dda_search import fragpipe, native_hits, peptide_inputs


def _installed_tools(installed, monkeypatch):
    fragpipe = installed / "fragpipe"
    fragpipe.write_text("#!/bin/sh\nexit 0\n")
    fragpipe.chmod(0o700)
    tools = installed / "tools"
    tools.mkdir()
    engine = tools / "MSFragger-4.1.jar"
    engine.write_bytes(b"pinned fixture engine")
    (tools / "philosopher").write_bytes(b"frozen confidence tool")
    java_home = installed / "jdk"
    (java_home / "bin").mkdir(parents=True)
    for name in ("java", "javac", "jar"):
        (java_home / "bin" / name).write_text("#!/bin/sh\nexit 0\n")
        (java_home / "bin" / name).chmod(0o700)
    monkeypatch.setattr(peptide_inputs, "ENGINE_SHA256", hashlib.sha256(engine.read_bytes()).hexdigest())
    return {
        "fragpipe": str(fragpipe),
        "tools_folder": str(tools),
        "java_home": str(java_home),
        "msfragger": str(engine),
        "ram_gb": 4,
    }


@pytest.fixture
def reuse_case(tmp_path, monkeypatch):
    inputs, installed, acquisitions, original = [
        tmp_path / name for name in ("inputs", "installed", "acquisitions", "original")
    ]
    for directory in (inputs, installed, acquisitions, original):
        directory.mkdir()
    fasta = inputs / "target_decoy.faa"
    fasta.write_text(
        ">reference\nFEEEHLR\n>rev_reference\nRLHEEEF\n>a|alphanovo_1\nDQGRFEEEHIR\n>rev_a|alphanovo_1\nRIHEEEFRGQD\n"
    )
    workflow = inputs / "frozen.workflow"
    workflow.write_bytes(
        (
            "# original scientific workflow\r\n"
            f"database.db-path={fasta}\r\n"
            "database.decoy-tag=rev_\r\n"
            "msfragger.run-msfragger=true\r\n"
            "msfragger.calibrate_mass=0\r\n"
            "msfragger.num_threads=64\r\n"
            "msfragger.misc.slice-db=2\r\n"
            "msfragger.table.var-mods=15.9949,M,true,3; 42.0106,[^,true,1\r\n"
            "msbooster.run-msbooster=true\r\n"
            "percolator.run-percolator=true\r\n"
            "protein-prophet.run-protein-prophet=true\r\n"
            "phi-report.run-report=true\r\n"
            "phi-report.filter=--psm 0.01 --ion 0.01 --pep 0.01\r\n"
        ).encode()
    )
    raws = [acquisitions / f"sample_{number}.mzML" for number in range(2)]
    for number, raw in enumerate(raws):
        raw.write_text(f"<mzML>complete acquisition {number}</mzML>")
    manifest = inputs / "frozen.fp-manifest"
    manifest.write_bytes("".join(f"{raw}\tcohort\t{number}\tDDA\r\n" for number, raw in enumerate(raws)).encode())
    installed_tools = _installed_tools(installed, monkeypatch)
    config = OmegaConf.create(
        {
            "paths": {
                "target_decoy_fasta": str(fasta),
                "fragpipe_workflow": str(workflow),
                "fragpipe_manifest": str(manifest),
                "output_dir": str(tmp_path / "outputs/corrected"),
            },
            "tools": installed_tools,
            "resources": {"cpus_per_task": 2, "mem_gb": 8, "timeout_min": 30},
            "native_inventory": {"workers": 1, "heap_gb": 4, "native_threads": 1},
        }
    )
    _original_scoring_files(config, original, raws)
    _raw_native_files(original, raws)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    return SimpleNamespace(
        config=config, original=original, raws=raws, stage=Path(config.paths.output_dir), tmp=tmp_path
    )


def _original_scoring_files(config, original, raws):
    fasta, workflow = Path(config.paths.target_decoy_fasta), Path(config.paths.fragpipe_workflow)
    java_home = Path(config.tools.java_home)
    old_database = original / "database/target_decoy.faa"
    old_database.parent.mkdir()
    old_database.write_text(fasta.read_text().replace("\nDQGR", "\nXKDQGR").replace("\nRIHEEEF", "\nXKRIHEEEF"))
    parameters = original / "fragger.params"
    parameters.write_bytes(
        (
            f"database_name = {old_database}\t\t# encoded original database\r\n"
            "num_threads = 64\t\t# original allocation\r\n"
            "calibrate_mass = 0\t\t# frozen calibration\r\n"
            "allowed_missed_cleavage_1 = 2\r\n"
            "max_variable_mods_per_peptide = 3\r\n"
        ).encode()
    )
    old_workflow = original / "search.workflow"
    old_workflow.write_bytes(workflow.read_bytes().replace(str(fasta).encode(), str(old_database).encode()))
    old_manifest = original / "search.fp-manifest"
    old_manifest.write_text("retired private acquisition paths, now absent\n")
    old_adapter = original / "intact_adapter/MSFragger-4.1-intact.jar"
    old_adapter.parent.mkdir()
    old_adapter.write_bytes(b"original scoring adapter")
    proof_path = _native_index_certificate(config, original, old_database, parameters, old_adapter)
    bindings = {name: peptide_inputs.file_identity(Path(config.paths[name])) for name in native_hits.INPUT_PATHS}
    bindings.update({f"acquisition_{number}": peptide_inputs.file_identity(raw) for number, raw in enumerate(raws)})
    bindings.update(
        {name: peptide_inputs.file_identity(Path(config.tools[name])) for name in ("fragpipe", "msfragger")}
    )
    bindings.update({name: peptide_inputs.file_identity(java_home / "bin" / name) for name in ("java", "javac", "jar")})
    outputs = {
        name: peptide_inputs.file_identity(path)
        for name, path in {
            "parameters": parameters,
            "workflow": old_workflow,
            "search_manifest": old_manifest,
            "search_database": old_database,
            "adapter": old_adapter,
            "intact_index_proofs": proof_path,
        }.items()
    }
    command = [
        config.tools.fragpipe,
        "--config-tools-folder",
        str(original / "tools"),
        "--workflow",
        str(old_workflow),
        "--manifest",
        str(old_manifest),
        "--workdir",
        str(original),
    ]
    old_config = OmegaConf.to_container(config, resolve=True)
    old_config["paths"]["output_dir"] = str(original)
    launch = {"inputs": bindings, "command": command, "config": old_config}
    complete = {"status": "complete", "inputs": bindings, "outputs": outputs, "command": command}
    (original / "LAUNCH.json").write_text(json.dumps(launch))
    (original / "COMPLETE.json").write_text(json.dumps(complete))


def _native_index_certificate(config, original, database, parameters, adapter):
    cache = database.with_name(database.name + ".1.pepindex")
    cache.write_bytes(b"actually loaded original native peptide index")
    sidecar = cache.with_name(cache.name + ".json")
    sidecar.write_text(
        json.dumps(
            {
                "engine": peptide_inputs.file_identity(Path(config.tools.msfragger)),
                "producer": peptide_inputs.file_identity(adapter),
                "parameters": peptide_inputs.file_identity(parameters),
                "database": peptide_inputs.file_identity(database),
                "cache": peptide_inputs.file_identity(cache),
            }
        )
    )
    path = original / "intact_index_proofs.json"
    path.write_text(
        json.dumps(
            {"adapter": peptide_inputs.file_identity(adapter), "proofs": [peptide_inputs.file_identity(sidecar)]}
        )
    )
    return path


def _raw_native_files(original, raws):
    cohort = original / "cohort"
    cohort.mkdir()
    for raw in raws:
        raw_pin = cohort / f"{raw.stem}.pin"
        raw_pin.write_text(
            "SpecId\tLabel\tScore\tPeptide\tProteins\nscan_1\t1\t25.5\tK.FEEEHLR.A\trev_reference;a|alphanovo_1\nscan_2\t1\t12.7\tK.DQGRFEEEHIR.A\ta|alphanovo_1\n"
        )
        (cohort / f"{raw.stem}.pepXML").write_text(
            f'<msms_pipeline_analysis run="{raw.stem}" primary="rev_reference" alternative="a|alphanovo_1"/>\n'
        )
        (cohort / f"{raw.stem}_edited.pin").write_text("OLD EDITED PIN MUST NOT BE REUSED\n")
        (cohort / f"{raw.stem}.percolator.pep.xml").write_text("OLD CONFIDENCE MUST NOT BE REUSED\n")
    for name in ("psm.tsv", "ion.tsv", "peptide.tsv"):
        (cohort / name).write_text("OLD FINAL REPORT MUST NOT BE REUSED\n")


def _normalizer(calls):
    def normalize(
        parameters,
        adapter,
        java_home,
        workdir,
        *,
        raw_files,
        temporary_root,
        inventory_workers,
        inventory_heap_gb,
        inventory_native_threads,
    ):
        calls["normalizer"].append((parameters, adapter, java_home, workdir, raw_files))
        assert temporary_root.is_dir()
        assert (inventory_workers, inventory_heap_gb, inventory_native_threads) == (1, 4, 1)
        offered = workdir / "native_assignment_inventory.jsonl"
        offered.write_text('{"protein":"a|alphanovo_1","form":"DQGRFEEEHIR"}\n')
        files = []
        for raw in raw_files:
            assert raw.is_file()
            item = {"run": raw.stem}
            for kind, suffix in (("pin", ".pin"), ("pepxml", ".pepXML")):
                path = workdir / "cohort" / (raw.stem + suffix)
                before = peptide_inputs.file_identity(path)
                text = path.read_text()
                if kind == "pin":
                    text = text.replace("scan_1\t1\t", "scan_1\t-1\t").replace(
                        "rev_reference;a|alphanovo_1", "rev_reference"
                    )
                else:
                    text = text.replace(' alternative="a|alphanovo_1"', "")
                path.write_text(text)
                item[kind] = {
                    "input": before,
                    "output": peptide_inputs.file_identity(path),
                    "counts": {"rows": 2 if kind == "pin" else 1},
                    "score_fingerprint": "unchanged-native-score-and-row-fingerprint",
                }
            files.append(item)
        audit = {
            "schema": "dda_native_assignments/v1",
            "status": "complete",
            "rows_dropped": 0,
            "files": files,
            "label_counts": {"before": {"target": 4, "decoy": 0}, "after": {"target": 2, "decoy": 2}},
            "rejected_owners": {"a|alphanovo_1": 2},
            "inventory": {"offered_forms": peptide_inputs.file_identity(offered)},
        }
        (workdir / "NATIVE_ASSIGNMENTS.json").write_text(json.dumps(audit))
        return audit

    return normalize


@pytest.fixture
def fake_pipeline(reuse_case, monkeypatch):
    calls = {"proofs": [], "normalizer": [], "fragpipe": []}

    def verify(stage, command, parameters, database, parts):
        calls["proofs"].append((stage, command, parameters, database, parts))
        assert stage == reuse_case.original
        assert parameters == reuse_case.original / "fragger.params"
        assert database == peptide_inputs.file_identity(reuse_case.original / "database/target_decoy.faa")
        assert parts == 2

    def build(java_home, engine, output):
        assert java_home == Path(reuse_case.config.tools.java_home)
        assert engine == Path(reuse_case.config.tools.msfragger)
        output.mkdir()
        adapter = output / "MSFragger-4.1-intact.jar"
        adapter.write_bytes(b"fresh verified assignment exporter")
        return adapter

    def execute(command, **kwargs):
        stage = kwargs["cwd"]
        calls["fragpipe"].append((command, kwargs))
        assert json.loads((stage / "REUSED_NATIVE_SEARCH.json").read_text())["scoring_recomputed"] is False
        workflow = Path(command[command.index("--workflow") + 1])
        assert native_hits._fields(workflow)[1]["msfragger.run-msfragger"] == "false"
        assert not list(stage.rglob("*_edited.pin"))
        assert not list(stage.rglob("*.percolator.pep.xml"))
        for raw in native_hits.read_fragpipe_manifest(Path(command[command.index("--manifest") + 1])):
            assert "scan_1\t-1\t25.5" in (stage / "cohort" / f"{raw.stem}.pin").read_text()
        for name in ("psm.tsv", "ion.tsv", "peptide.tsv"):
            (stage / "cohort" / name).write_text("new independent confidence report\n")
        kwargs["stdout"].write("fresh MSBooster, Percolator and Philosopher finished\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(peptide_inputs, "validate_index_proof_manifest", verify)
    monkeypatch.setattr(peptide_inputs, "build_adapter", build)
    monkeypatch.setattr(native_hits.protein_assignments, "normalize_native_outputs", _normalizer(calls))
    monkeypatch.setattr(native_hits.subprocess, "run", execute)
    return calls


def _identities(directory):
    return {
        str(path.relative_to(directory)): peptide_inputs.file_identity(path)
        for path in directory.rglob("*")
        if path.is_file()
    }


def _phased_original(case):
    path = case.original / "COMPLETE.json"
    complete = json.loads(path.read_text())
    phases = fragpipe.execution_phases(
        complete["command"], Path(complete["outputs"]["workflow"]["path"]), case.original
    )
    complete["command"] = phases[0]["command"]
    complete["phases"] = phases
    complete["outputs"].update(search_workflow=phases[0]["workflow"], confidence_workflow=phases[1]["workflow"])
    _write_original_phase_records(case, complete)
    return complete


def _write_original_phase_records(case, complete):
    (case.original / "COMPLETE.json").write_text(json.dumps(complete))
    launch_path = case.original / "LAUNCH.json"
    launch = json.loads(launch_path.read_text())
    launch.update(command=complete["command"], phases=complete["phases"])
    launch_path.write_text(json.dumps(launch))


def test_phased_native_search_reuses_the_full_population_with_new_confidence(reuse_case, fake_pipeline):
    original = _phased_original(reuse_case)
    before = _identities(reuse_case.original)
    completed = native_hits.run_native_hit_reuse(reuse_case.config, reuse_case.original)
    assert _identities(reuse_case.original) == before
    assert completed["status"] == "complete"
    assert len(completed["native_hit_population"]) == len(reuse_case.raws)
    assert len(fake_pipeline["normalizer"]) == len(fake_pipeline["fragpipe"]) == 1
    assert fake_pipeline["proofs"][0][1] == original["command"]
    assert original["phases"][0]["phase"] == "native_search"
    assert original["phases"][1]["phase"] == "confidence"
    assert native_hits._fields(reuse_case.stage / "search.workflow")[1]["msfragger.run-msfragger"] == "false"


@pytest.mark.parametrize(
    "problem",
    [
        "phase_order",
        "omitted_confidence",
        "native_flags",
        "confidence_science",
        "phase_bytes",
        "command",
        "binding",
        "launch",
    ],
)
def test_changed_native_phase_proofs_reject_reuse_before_staging(reuse_case, fake_pipeline, problem):
    complete = _phased_original(reuse_case)
    if problem in {"native_flags", "confidence_science", "phase_bytes"}:
        index = 0 if problem == "native_flags" else 1
        phase = complete["phases"][index]
        path = Path(phase["workflow"]["path"])
        before = "msbooster.run-msbooster=false" if index == 0 else "msfragger.calibrate_mass=0"
        after = "msbooster.run-msbooster=true" if index == 0 else "msfragger.calibrate_mass=1"
        path.write_text(path.read_text().replace(before, after))
        if problem != "phase_bytes":
            identity = peptide_inputs.file_identity(path)
            phase["workflow"] = identity
            complete["outputs"]["search_workflow" if index == 0 else "confidence_workflow"] = identity
    elif problem == "phase_order":
        complete["phases"].reverse()
    elif problem == "omitted_confidence":
        complete["phases"].pop()
    elif problem == "command":
        complete["phases"][1]["command"] += ["--threads", "999"]
    elif problem == "binding":
        complete["phases"][1]["workflow"] = complete["outputs"]["workflow"]
    _write_original_phase_records(reuse_case, complete)
    if problem == "launch":
        path = reuse_case.original / "LAUNCH.json"
        launch = json.loads(path.read_text())
        launch["phases"][0]["command"] += ["--threads", "999"]
        path.write_text(json.dumps(launch))
    with pytest.raises(ValueError):
        native_hits.run_native_hit_reuse(reuse_case.config, reuse_case.original)
    assert not reuse_case.stage.exists()
    assert not fake_pipeline["normalizer"]
    assert not fake_pipeline["fragpipe"]


@pytest.mark.parametrize("scratch", [False, True])
def test_reuses_all_raw_scores_in_an_isolated_complete_population(reuse_case, fake_pipeline, scratch):
    before = _identities(reuse_case.original)
    original_raws = [peptide_inputs.file_identity(raw) for raw in reuse_case.raws]
    scratch_root = reuse_case.tmp / "scratch" if scratch else None
    if scratch_root is not None:
        scratch_root.mkdir()
    completed = native_hits.run_native_hit_reuse(reuse_case.config, reuse_case.original, scratch_root=scratch_root)
    assert _identities(reuse_case.original) == before
    assert [peptide_inputs.file_identity(raw) for raw in reuse_case.raws] == original_raws
    assert completed["schema"] == "dda_native_hit_reuse/v1"
    assert completed["status"] == "complete"
    assert completed["execution"] == "native_hits_reused_msfragger_disabled"
    assert completed["scoring_recomputed"] is False
    assert len(fake_pipeline["proofs"]) == 1
    assert len(fake_pipeline["normalizer"]) == len(fake_pipeline["fragpipe"]) == 1
    assert [item["run"] for item in completed["native_hit_population"]] == [raw.stem for raw in reuse_case.raws]
    assert len(completed["reports"]) == 3
    assert not (reuse_case.stage / "intact_index_proofs.json").exists()
    assert (reuse_case.stage / "database/target_decoy.faa").is_symlink()
    assert completed["outputs"]["assignment_proof"] == peptide_inputs.file_identity(
        reuse_case.stage / "NATIVE_ASSIGNMENTS.json"
    )
    for item in completed["native_hit_population"]:
        old, new = Path(item["pin"]["original"]["path"]), Path(item["pin"]["corrected"]["path"])
        assert old.stat().st_ino != new.stat().st_ino
        assert old.read_text().count("\n") == new.read_text().count("\n") == 3
        assert "scan_2\t1\t12.7" in new.read_text()
    assert completed["execution_inputs_retained"] is (not scratch)
    assert all(Path(identity["path"]).exists() is (not scratch) for identity in completed["execution_inputs"].values())
    if scratch:
        assert not list(scratch_root.iterdir())
    manifest_rows = (reuse_case.stage / "search.fp-manifest").read_bytes().splitlines()
    source_rows = Path(reuse_case.config.paths.fragpipe_manifest).read_bytes().splitlines()
    assert [row.split(b"\t")[1:] for row in manifest_rows] == [row.split(b"\t")[1:] for row in source_rows]
    assert completed == json.loads((reuse_case.stage / "COMPLETE.json").read_text())


def test_parameter_and_workflow_rewrites_preserve_frozen_science_and_comments(reuse_case, fake_pipeline):
    completed = native_hits.run_native_hit_reuse(reuse_case.config, reuse_case.original)
    original_text, original_fields = native_hits._fields(reuse_case.original / "fragger.params")
    new_text, new_fields = native_hits._fields(reuse_case.stage / "fragger.params")
    assert original_text.split("\r\n")[2:] == new_text.split("\r\n")[2:]
    assert "\t\t# encoded original database\r\n" in new_text
    assert "num_threads = 2\t\t# original allocation\r\n" in new_text
    assert {key: value for key, value in original_fields.items() if key not in {"database_name", "num_threads"}} == {
        key: value for key, value in new_fields.items() if key not in {"database_name", "num_threads"}
    }
    assert completed["execution_changes"]["workflow"]["msfragger.run-msfragger"] == {"before": "true", "after": "false"}
    for key in (
        "msbooster.run-msbooster",
        "percolator.run-percolator",
        "protein-prophet.run-protein-prophet",
        "phi-report.filter",
    ):
        assert (
            native_hits._fields(reuse_case.stage / "search.workflow")[1][key]
            == native_hits._fields(Path(reuse_case.config.paths.fragpipe_workflow))[1][key]
        )


@pytest.mark.parametrize("problem", ["missing", "duplicate", "edited_only"])
def test_missing_or_ambiguous_native_raw_population_never_reaches_confidence(reuse_case, fake_pipeline, problem):
    original_pin = reuse_case.original / "cohort/sample_1.pin"
    if problem in {"missing", "edited_only"}:
        original_pin.unlink()
    else:
        duplicate = reuse_case.original / "other/sample_1.pin"
        duplicate.parent.mkdir()
        duplicate.write_bytes(original_pin.read_bytes())
    with pytest.raises(ValueError, match="Missing or ambiguous original raw native pin"):
        native_hits.run_native_hit_reuse(reuse_case.config, reuse_case.original)
    assert not fake_pipeline["normalizer"]
    assert not fake_pipeline["fragpipe"]
    assert not (reuse_case.stage / "COMPLETE.json").exists()


@pytest.mark.parametrize(
    "problem", ["changed_workflow", "changed_proof", "not_complete", "native_proof_rejected", "population_order"]
)
def test_changed_or_uncertified_original_inputs_fail_before_staging(reuse_case, fake_pipeline, monkeypatch, problem):
    if problem == "changed_workflow":
        Path(reuse_case.config.paths.fragpipe_workflow).write_text("different scientific settings\n")
    elif problem == "changed_proof":
        (reuse_case.original / "intact_index_proofs.json").write_text("{}\n")
    elif problem == "not_complete":
        path = reuse_case.original / "COMPLETE.json"
        value = json.loads(path.read_text())
        value["status"] = "prepared"
        path.write_text(json.dumps(value))
    elif problem == "population_order":
        path = Path(reuse_case.config.paths.fragpipe_manifest)
        path.write_bytes(b"\r\n".join(reversed(path.read_bytes().splitlines())) + b"\r\n")
    else:

        def reject(*args):
            raise ValueError("Original native cache proof changed")

        monkeypatch.setattr(peptide_inputs, "validate_index_proof_manifest", reject)
    with pytest.raises(ValueError):
        native_hits.run_native_hit_reuse(reuse_case.config, reuse_case.original)
    assert not reuse_case.stage.exists()
    assert not fake_pipeline["fragpipe"]


@pytest.mark.parametrize("problem", ["rows_dropped", "missing_run", "changed_input", "changed_scores"])
def test_incomplete_assignment_proof_blocks_all_downstream_processing(reuse_case, fake_pipeline, monkeypatch, problem):
    real_fake = native_hits.protein_assignments.normalize_native_outputs

    def broken(*args, **kwargs):
        audit = real_fake(*args, **kwargs)
        if problem == "rows_dropped":
            audit["rows_dropped"] = 1
        elif problem == "missing_run":
            audit["files"].pop()
        elif problem == "changed_input":
            audit["files"][0]["pin"]["input"]["sha256"] = "different"
        else:
            audit["files"][0]["pin"]["score_fingerprint"] = ""
        (args[3] / "NATIVE_ASSIGNMENTS.json").write_text(json.dumps(audit))
        return audit

    monkeypatch.setattr(native_hits.protein_assignments, "normalize_native_outputs", broken)
    with pytest.raises(ValueError):
        native_hits.run_native_hit_reuse(reuse_case.config, reuse_case.original)
    assert not fake_pipeline["fragpipe"]
    assert not (reuse_case.stage / "COMPLETE.json").exists()


@pytest.mark.parametrize("problem", ["subprocess_failure", "missing_reports", "new_index", "changed_private_pin"])
def test_failed_or_mutating_confidence_pipeline_cannot_publish_completion(
    reuse_case, fake_pipeline, monkeypatch, problem
):
    execute = native_hits.subprocess.run
    before = _identities(reuse_case.original)
    scratch_root = reuse_case.tmp / "scratch"
    scratch_root.mkdir()

    def broken(command, **kwargs):
        if problem == "subprocess_failure":
            raise subprocess.CalledProcessError(2, command)
        result = execute(command, **kwargs)
        stage = kwargs["cwd"]
        if problem == "missing_reports":
            (stage / "cohort/peptide.tsv").unlink()
        elif problem == "new_index":
            (stage / "unexpected.pepindex").write_bytes(b"unexpected newly scored native index")
        else:
            (stage / "cohort/sample_0.pin").write_text("confidence pipeline rewrote native score rows\n")
        return result

    monkeypatch.setattr(native_hits.subprocess, "run", broken)
    with pytest.raises((ValueError, FileNotFoundError, subprocess.CalledProcessError)):
        native_hits.run_native_hit_reuse(reuse_case.config, reuse_case.original, scratch_root=scratch_root)
    assert _identities(reuse_case.original) == before
    assert not (reuse_case.stage / "COMPLETE.json").exists()
    assert not list(scratch_root.iterdir())


@pytest.mark.parametrize("location", ["original", "input", "acquisition", "tools", "existing"])
def test_workspace_isolation_prevents_writes_to_original_inputs(reuse_case, fake_pipeline, location):
    directories = {
        "original": reuse_case.original,
        "input": Path(reuse_case.config.paths.fragpipe_manifest).parent,
        "acquisition": reuse_case.raws[0].parent,
        "tools": Path(reuse_case.config.tools.tools_folder),
    }
    stage = directories[location] / "correction" if location != "existing" else reuse_case.stage
    if location == "existing":
        stage.mkdir(parents=True)
    reuse_case.config.paths.output_dir = str(stage)
    with pytest.raises((ValueError, FileExistsError)):
        native_hits.run_native_hit_reuse(reuse_case.config, reuse_case.original)
    assert not fake_pipeline["proofs"]
    assert not fake_pipeline["normalizer"]
    assert not fake_pipeline["fragpipe"]


def test_original_native_index_change_prevents_reuse_completion(reuse_case, fake_pipeline, monkeypatch):
    execute = native_hits.subprocess.run
    cache = reuse_case.original / "database/target_decoy.faa.1.pepindex"

    def changed(command, **kwargs):
        result = execute(command, **kwargs)
        cache.write_bytes(b"external change to certified original native index")
        return result

    monkeypatch.setattr(native_hits.subprocess, "run", changed)
    with pytest.raises(ValueError, match="Original native search changed during confidence rerun"):
        native_hits.run_native_hit_reuse(reuse_case.config, reuse_case.original)
    assert not (reuse_case.stage / "COMPLETE.json").exists()
