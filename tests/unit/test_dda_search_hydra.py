"""Prepared DDA stage configuration, isolation and native-proof barriers."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationToMissingValueError, MissingMandatoryValue
from typer.testing import CliRunner

from alphanovo.cli import dda_search
from scripts.dda_search import peptide_inputs, protein_assignments

WORKFLOW = (
    "# frozen caller workflow\r\n"
    "database.db-path=/original/target_decoy.faa\r\n"
    "database.decoy-tag=rev_\r\n"
    "msfragger.run-msfragger=true\r\n"
    "msbooster.run-msbooster=true\r\n"
    "peptideprophet.run-peptideprophet=false\r\n"
    "msfragger.calibrate_mass=0\r\n"
    "msfragger.num_enzyme_termini=2\r\n"
    "msfragger.search_enzyme_name_1=stricttrypsin\r\n"
    "msfragger.search_enzyme_cut_1=KR\r\n"
    "msfragger.search_enzyme_nocut_1=\r\n"
    "msfragger.search_enzyme_sense_1=C\r\n"
    "msfragger.search_enzyme_name_2=null\r\n"
    "msfragger.labile_search_mode=off\r\n"
    "msfragger.misc.slice-db=2\r\n"
    "msfragger.table.fix-mods=0.0,X,true,-1; 0.0,C-Term Protein,true,-1; 57.02146,C (cysteine),true,-1\r\n"
    "msfragger.table.var-mods=15.9949,M,true,3; 42.0106,[^,true,1\r\n"
    "phi-report.filter=--psm 0.01 --ion 0.01 --pep 0.01\r\n"
)


@pytest.fixture
def dda_config(hydra_config, tmp_path, monkeypatch):
    inputs, installed, acquisitions = (tmp_path / name for name in ("inputs", "installed", "acquisitions"))
    for directory in (inputs, installed, acquisitions):
        directory.mkdir()
    fasta = inputs / "target_decoy.faa"
    fasta.write_bytes(
        b">reference description\r\nMPEPTIDEK\r\n>rev_reference\r\nKEDITPEPM\r\n"
        b">a|alphanovo_1 samples=discovery\nMPEPKPEPKPEPKTIDE\n"
        b">rev_a|alphanovo_1\nEDITKPEPKPEPKPEPM\n"
    )
    workflow = inputs / "frozen.workflow"
    workflow.write_bytes(WORKFLOW.encode())
    raw = acquisitions / "sample.mzML"
    raw.write_text("<mzML>fixture acquisition</mzML>")
    manifest = inputs / "heldout.fp-manifest"
    manifest.write_text(f"{raw}\texperiment\t\tDDA\n")
    fragpipe = installed / "fragpipe"
    fragpipe.write_text("#!/bin/sh\nexit 0\n")
    fragpipe.chmod(0o700)
    tools = installed / "tools"
    tools.mkdir()
    engine = tools / "MSFragger-4.1.jar"
    engine.write_bytes(b"fixture pinned MSFragger engine")
    (tools / "MSFragger-3.8.jar").write_bytes(b"another installed engine")
    (tools / "philosopher").write_bytes(b"fixture installed downstream tool")
    (tools / "vendor_tools").mkdir()
    monkeypatch.setattr(peptide_inputs, "ENGINE_SHA256", hashlib.sha256(engine.read_bytes()).hexdigest())
    adapter_source = installed / "IntactPeptideMSFragger.java"
    adapter_source.write_text("class FixtureAdapter {}\n")
    monkeypatch.setattr(peptide_inputs, "ADAPTER_SOURCE", adapter_source)
    adapter_entrypoint = installed / "MSFragger.java"
    adapter_entrypoint.write_text("class MSFragger {}\n")
    monkeypatch.setattr(peptide_inputs, "FRAGPIPE_ENTRYPOINT", adapter_entrypoint)
    java_home = installed / "jdk"
    (java_home / "bin").mkdir(parents=True)
    for name in ("java", "javac", "jar"):
        executable = java_home / "bin" / name
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o700)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    return hydra_config(
        config_name="dda_search",
        overrides=[
            f"paths.target_decoy_fasta={fasta}",
            f"paths.fragpipe_workflow={workflow}",
            f"paths.fragpipe_manifest={manifest}",
            f"paths.output_dir={tmp_path / 'outputs/search'}",
            f"tools.fragpipe={fragpipe}",
            f"tools.tools_folder={tools}",
            f"tools.java_home={java_home}",
            f"tools.msfragger={engine}",
            "tools.ram_gb=12",
            "resources.cpus_per_task=4",
            "resources.mem_gb=16",
            "resources.timeout_min=60",
        ],
    )


def _fake_native_search(stage, fields, calls, log):
    assert {name: value for name, value in fields.items() if ".run-" in name} == {
        "msfragger.run-msfragger": "true",
        "msbooster.run-msbooster": "false",
        "peptideprophet.run-peptideprophet": "false",
    }
    assert calls["events"] == []
    calls["events"].append("native_search")
    database = stage / "database/target_decoy.faa"
    (stage / "fragger.params").write_text(f"database_name = {database}\ncalibrate_mass = 0\n")
    reports = stage / "stool"
    reports.mkdir()
    pin = reports / "sample.pin"
    pin.write_text(
        "SpecId\tLabel\tScanNr\trank\tPeptide\tProteins\tntt\tnmc\thyperscore\n"
        "sample.1.1.2_1\t1\t1\t1\tK.MPEPKPEPKPEPKTIDE2.-\ta|alphanovo_1;\t2\t3\t42.5\n"
    )
    pepxml = reports / "sample.pepXML"
    pepxml.write_text(
        '<msms_pipeline_analysis><msms_run_summary><spectrum_query spectrum="sample.1.1.2" '
        'start_scan="1" assumed_charge="2"><search_result><search_hit hit_rank="1" '
        'peptide="MPEPKPEPKPEPKTIDE" protein="a|alphanovo_1" peptide_prev_aa="K" '
        'peptide_next_aa="-" num_tol_term="2" num_missed_cleavages="3">'
        '<search_score name="hyperscore" value="42.5"/></search_hit></search_result>'
        "</spectrum_query></msms_run_summary></msms_pipeline_analysis>\n"
    )
    calls["native_outputs"] = {
        name: peptide_inputs.file_identity(path)
        for name, path in {"parameters": stage / "fragger.params", "pin": pin, "pepxml": pepxml}.items()
    }
    assert not (stage / "NATIVE_ASSIGNMENTS.json").exists()
    assert not (reports / "psm.tsv").exists()
    log.write("fixture FragPipe search completed\n")
    return SimpleNamespace(returncode=0)


def _fake_confidence(stage, fields, calls, private_raw, log):
    assert fields["msfragger.run-msfragger"] == "false"
    assert fields["msbooster.run-msbooster"] == "true"
    assert fields["peptideprophet.run-peptideprophet"] == "false"
    protein_assignments.validate_assignment_certificate(
        stage,
        stage / "fragger.params",
        stage / "intact_adapter/MSFragger-4.1-intact.jar",
        [private_raw],
    )
    assert calls["events"] == ["native_search", "assignments"]
    for name, identity in calls["native_outputs"].items():
        assert peptide_inputs.file_identity(Path(identity["path"])) == identity, name
    calls["events"].append("confidence")
    (stage / "stool/psm.tsv").write_text("fixture accepted PSM report\n")
    log.write("fixture FragPipe confidence completed\n")
    return SimpleNamespace(returncode=0)


@pytest.fixture
def fake_search(dda_config, monkeypatch):
    calls = {"commands": [], "proofs": [], "execution_inputs": [], "normalizations": [], "events": []}

    def build_adapter(java_home, engine, output):
        assert java_home == Path(dda_config.tools.java_home)
        assert engine == Path(dda_config.tools.msfragger)
        output.mkdir(parents=True, exist_ok=False)
        adapter = output / "MSFragger-4.1-intact.jar"
        adapter.write_bytes(b"fixture compiled wrapper")
        return adapter

    def run(command, **kwargs):
        calls["commands"].append((command, kwargs))
        stage = kwargs["cwd"]
        workflow = Path(command[command.index("--workflow") + 1])
        fields = dict(
            line.split("=", 1) for line in workflow.read_text().splitlines() if line and not line.startswith("#")
        )
        private_manifest = Path(command[command.index("--manifest") + 1])
        private_raw = dda_search.read_fragpipe_manifest(private_manifest)[0]
        calls["execution_inputs"].append(peptide_inputs.file_identity(private_raw))
        if "ALPHANOVO_DDA_SEARCH_PHASE_ONLY" not in kwargs["env"]:
            return _fake_confidence(stage, fields, calls, private_raw, kwargs["stdout"])
        assert kwargs["env"]["ALPHANOVO_DDA_SEARCH_PHASE_ONLY"] == "1"
        return _fake_native_search(stage, fields, calls, kwargs["stdout"])

    def normalize(
        parameters,
        adapter,
        java_home,
        stage,
        *,
        raw_files,
        temporary_root,
        inventory_workers,
        inventory_heap_gb,
        inventory_native_threads,
    ):
        assert (inventory_workers, inventory_heap_gb, inventory_native_threads) == (1, 8, 1)
        calls["normalizations"].append(
            {
                "parameters": parameters,
                "adapter": adapter,
                "java_home": java_home,
                "stage": stage,
                "raw_files": raw_files,
                "temporary_root": temporary_root,
            }
        )
        assert calls["events"] == ["native_search"]
        assert parameters == stage / "fragger.params"
        assert adapter == stage / "intact_adapter/MSFragger-4.1-intact.jar"
        assert java_home == Path(dda_config.tools.java_home)
        assert raw_files == [Path(calls["execution_inputs"][0]["path"])]
        assert temporary_root == raw_files[0].parent.parent
        assert not (stage / "stool/psm.tsv").exists()
        pin, pepxml = stage / "stool/sample.pin", stage / "stool/sample.pepXML"
        inventory = stage / "native_assignment_inventory.jsonl"
        inventory.write_text(
            json.dumps(
                {
                    "form": ["MPEPKPEPKPEPKTLDE", False, []],
                    "protein": "a|alphanovo_1",
                    "occurrence": {
                        "start0": 2,
                        "end0": 19,
                        "previous": "K",
                        "following": "-",
                        "ntt": 2,
                        "nmc": 3,
                        "protein_nterm": False,
                    },
                }
            )
            + "\n"
        )
        certificate = {
            "schema": "dda_native_assignments/v1",
            "status": "complete",
            "rows_dropped": 0,
            "inputs": {
                name: peptide_inputs.file_identity(path)
                for name, path in {
                    "parameters": parameters,
                    "adapter": adapter,
                    "database": stage / "database/target_decoy.faa",
                    "producer": Path(protein_assignments.__file__),
                    "peptide_inputs_producer": Path(peptide_inputs.__file__),
                    "assignment_files_producer": Path(protein_assignments.assignment_files.__file__),
                    "file_relations_producer": Path(protein_assignments.relations.__file__),
                    "java": java_home / "bin/java",
                }.items()
            },
            "inventory": {
                "offered_forms": peptide_inputs.file_identity(inventory),
                "execution_inputs_retained": False,
            },
            "files": [
                {
                    "run": raw_files[0].stem,
                    "pin": {
                        "input": peptide_inputs.file_identity(pin),
                        "output": peptide_inputs.file_identity(pin),
                        "counts": {"rows": 1, "pepxml_joined_rows": 1, "pepxml_unjoined_rows": 0},
                        "score_fingerprint": hashlib.sha256(b"fixture PIN scores").hexdigest(),
                    },
                    "pepxml": {
                        "input": peptide_inputs.file_identity(pepxml),
                        "output": peptide_inputs.file_identity(pepxml),
                        "counts": {"hits": 1, "pin_joined_hits": 1, "pin_unjoined_hits": 0},
                        "score_fingerprint": hashlib.sha256(b"fixture pepXML scores").hexdigest(),
                    },
                }
            ],
            "label_counts": {"before": {"1": 1}, "after": {"1": 1}},
            "rejected_owners": {},
        }
        (stage / "NATIVE_ASSIGNMENTS.json").write_text(json.dumps(certificate) + "\n")
        calls["events"].append("assignments")
        return certificate

    def collect(stage, **kwargs):
        calls["proofs"].append((stage, kwargs))
        assert kwargs["adapter"] == peptide_inputs.file_identity(stage / "intact_adapter/MSFragger-4.1-intact.jar")
        assert kwargs["database"] == peptide_inputs.file_identity(stage / "database/target_decoy.faa")
        assert kwargs["parameters"] == stage / "fragger.params"
        assert kwargs["parameters"].is_file()
        assert kwargs["parts"] == 2
        proof = stage / "intact_indices/verified-index.json"
        proof.parent.mkdir()
        proof.write_text('{"engine_index_reused": true}\n')
        return [peptide_inputs.file_identity(proof)]

    monkeypatch.setattr(peptide_inputs, "build_adapter", build_adapter)
    monkeypatch.setattr(dda_search.subprocess, "run", run)
    monkeypatch.setattr(protein_assignments, "normalize_native_outputs", normalize)
    monkeypatch.setattr(peptide_inputs, "collect_index_proofs", collect)
    return calls


@pytest.fixture
def scratch_root(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return scratch


@pytest.fixture
def submit_spy(monkeypatch):
    executor = Mock()
    executor.submit.return_value = SimpleNamespace(job_id="701")
    factory = Mock(return_value=executor)
    monkeypatch.setattr(dda_search, "submitit_executor", factory)
    return factory, executor


def test_dda_config_requires_inputs_tools_and_explicit_cpu_budget(hydra_config):
    config = hydra_config(config_name="dda_search")
    for section, keys in {
        "paths": ("target_decoy_fasta", "fragpipe_workflow", "fragpipe_manifest", "output_dir"),
        "tools": ("fragpipe", "tools_folder", "java_home", "msfragger", "ram_gb"),
        "resources": ("cpus_per_task", "mem_gb", "timeout_min"),
    }.items():
        assert all(OmegaConf.is_missing(config[section], key) for key in keys)
    assert config.workflow.launcher.partition == "p.hpcl94c"
    assert config.workflow.launcher.gpus_per_node == 0
    assert config.workflow.launcher.setup == ["export SLURM_CPU_BIND=none"]
    with pytest.raises((MissingMandatoryValue, InterpolationToMissingValueError)):
        dda_search.validate_dda_search_inputs(config)


@pytest.mark.parametrize("invalid", ["relative", "missing", "directory", "dia", "empty", "wrong_columns"])
def test_bad_acquisition_manifest_never_submits(dda_config, submit_spy, invalid):
    manifest = Path(dda_config.paths.fragpipe_manifest)
    raw = dda_search.read_fragpipe_manifest(manifest)[0]
    rows = {
        "relative": "sample.mzML\texperiment\t\tDDA\n",
        "missing": f"{raw.parent / 'missing.mzML'}\texperiment\t\tDDA\n",
        "directory": f"{raw.parent}\texperiment\t\tDDA\n",
        "dia": f"{raw}\texperiment\t\tDIA\n",
        "empty": "",
        "wrong_columns": f"{raw}\tDDA\n",
    }
    manifest.write_text(rows[invalid])
    with pytest.raises((ValueError, FileNotFoundError)):
        dda_search.submit_dda_search(dda_config)
    submit_spy[0].assert_not_called()
    assert not Path(dda_config.paths.output_dir).exists()


@pytest.mark.parametrize(
    ("workers", "heap_gb", "native_threads"),
    [(0, 4, 1), (True, 4, 1), (1, 0, 1), (1, 4, 0), (3, 4, 2), (2, 8, 1)],
)
def test_inventory_exceeding_resources_never_submits(dda_config, submit_spy, workers, heap_gb, native_threads):
    dda_config.native_inventory = {"workers": workers, "heap_gb": heap_gb, "native_threads": native_threads}
    with pytest.raises(ValueError):
        dda_search.submit_dda_search(dda_config)
    submit_spy[0].assert_not_called()
    assert not Path(dda_config.paths.output_dir).exists()


@pytest.mark.parametrize("collision", ["repeated_path", "same_name", "same_stem"])
def test_colliding_acquisitions_never_submits(dda_config, submit_spy, collision):
    manifest = Path(dda_config.paths.fragpipe_manifest)
    raw = dda_search.read_fragpipe_manifest(manifest)[0]
    if collision == "repeated_path":
        other = raw
    else:
        directory = raw.parent / "other"
        directory.mkdir()
        other = directory / (raw.name if collision == "same_name" else raw.stem + ".raw")
        other.write_text("another fixture acquisition")
    manifest.write_text(f"{raw}\tfirst\t\tDDA\n{other}\tsecond\t\tDDA\n")
    with pytest.raises(ValueError, match="basenames must be unique"):
        dda_search.submit_dda_search(dda_config)
    submit_spy[0].assert_not_called()
    assert not Path(dda_config.paths.output_dir).exists()


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("msfragger.calibrate_mass=0", "msfragger.calibrate_mass=2"),
        ("msfragger.search_enzyme_name_1=stricttrypsin", "msfragger.search_enzyme_name_1=trypsin"),
        ("msfragger.search_enzyme_nocut_1=", "msfragger.search_enzyme_nocut_1=P"),
        ("0.0,C-Term Protein,true,-1", "42.0,C-Term Protein,true,-1"),
        ("0.0,X,true,-1", "57.0,X,true,-1"),
        ("42.0106,[^,true,1", "42.0106,]^,true,1"),
        ("database.decoy-tag=rev_", "database.decoy-tag=decoy_"),
    ],
)
def test_unsupported_frozen_chemistry_never_submits(dda_config, submit_spy, old, new):
    Path(dda_config.paths.fragpipe_workflow).write_bytes(WORKFLOW.replace(old, new).encode())
    with pytest.raises(ValueError):
        dda_search.submit_dda_search(dda_config)
    submit_spy[0].assert_not_called()
    assert not Path(dda_config.paths.output_dir).exists()


@pytest.mark.parametrize(
    "invalid", ["source_parent", "tool_parent", "raw_parent", "read_only_pool", "existing_output", "logs_inside_output"]
)
def test_output_isolation_rejects_input_tool_and_existing_directories(dda_config, submit_spy, invalid):
    paths = {
        "source_parent": Path(dda_config.paths.target_decoy_fasta).parent / "search",
        "tool_parent": Path(dda_config.tools.tools_folder) / "search",
        "raw_parent": dda_search.read_fragpipe_manifest(Path(dda_config.paths.fragpipe_manifest))[0].parent / "search",
        "read_only_pool": Path(dda_config.paths.output_dir).parent / "pool-mann-projects/search",
    }
    if invalid in paths:
        dda_config.paths.output_dir = str(paths[invalid])
    elif invalid == "existing_output":
        Path(dda_config.paths.output_dir).mkdir(parents=True)
    else:
        dda_config.workflow.launcher.submitit_folder = str(Path(dda_config.paths.output_dir) / "submitit/%j")
    with pytest.raises((ValueError, FileExistsError)):
        dda_search.submit_dda_search(dda_config)
    submit_spy[0].assert_not_called()


def test_engine_pin_and_heap_headroom_fail_before_submission(dda_config, submit_spy):
    dda_config.tools.ram_gb = 16
    with pytest.raises(ValueError, match="below"):
        dda_search.submit_dda_search(dda_config)
    dda_config.tools.ram_gb = 12
    Path(dda_config.tools.msfragger).write_bytes(b"unexpected engine version")
    with pytest.raises(ValueError, match=r"validated MSFragger 4\.1"):
        dda_search.submit_dda_search(dda_config)
    submit_spy[0].assert_not_called()


def test_full_search_preserves_inputs_and_orders_native_guard_before_confidence(dda_config, fake_search):
    sources = {name: peptide_inputs.file_identity(Path(dda_config.paths[name])) for name in dda_search.INPUT_PATHS}
    raw = dda_search.read_fragpipe_manifest(Path(dda_config.paths.fragpipe_manifest))[0]
    raw_identity, raw_stat = peptide_inputs.file_identity(raw), raw.stat()
    installed = Path(dda_config.tools.tools_folder)
    installed_identities = {path: peptide_inputs.file_identity(path) for path in installed.iterdir() if path.is_file()}

    completed = dda_search.run_dda_search(dda_config)

    stage = Path(dda_config.paths.output_dir)
    assert fake_search["events"] == ["native_search", "assignments", "confidence"]
    assert len(fake_search["normalizations"]) == 1
    assert len(fake_search["commands"]) == 2
    native_command, native_execution = fake_search["commands"][0]
    confidence_command, confidence_execution = fake_search["commands"][1]
    assert native_execution["env"]["ALPHANOVO_DDA_SEARCH_PHASE_ONLY"] == "1"
    assert "ALPHANOVO_DDA_SEARCH_PHASE_ONLY" not in confidence_execution["env"]
    assert native_command[-4:] == ["--ram", "12", "--threads", "4"]
    private_tools = Path(native_command[native_command.index("--config-tools-folder") + 1])
    assert {path.name for path in private_tools.glob("MSFragger*.jar")} == {"MSFragger-4.1.jar"}
    assert (private_tools / "MSFragger-4.1.jar").resolve() == stage / "intact_adapter/MSFragger-4.1-intact.jar"
    assert {path: peptide_inputs.file_identity(path) for path in installed_identities} == installed_identities
    expected_workflow = WORKFLOW.replace("/original/target_decoy.faa", str(stage / "database/target_decoy.faa"))
    assert (stage / "search.workflow").read_bytes() == expected_workflow.encode()
    assert (stage / "native-search.workflow").read_bytes() == expected_workflow.replace(
        "msbooster.run-msbooster=true", "msbooster.run-msbooster=false"
    ).encode()
    assert (stage / "confidence.workflow").read_bytes() == expected_workflow.replace(
        "msfragger.run-msfragger=true", "msfragger.run-msfragger=false"
    ).encode()
    assert (stage / "database/target_decoy.faa").read_bytes() == Path(
        dda_config.paths.target_decoy_fasta
    ).read_bytes().replace(b"\nMPEPKPEPKPEPKTIDE\n", b"\nXKMPEPKPEPKPEPKTIDE\n").replace(
        b"\nEDITKPEPKPEPKPEPM\n", b"\nXKEDITKPEPKPEPKPEPM\n"
    )
    assert completed["status"] == "complete"
    assert completed["inputs"]["acquisition_0"] == raw_identity
    assert completed["execution_inputs"]["acquisition_0"] == peptide_inputs.file_identity(stage / "inputs" / raw.name)
    assert (stage / "inputs" / raw.name).read_bytes() == raw.read_bytes()
    assert (stage / "inputs" / raw.name).stat().st_ino != raw_stat.st_ino
    assert completed["command"] == native_command
    assert [item["command"] for item in completed["phases"]] == [native_command, confidence_command]
    assert completed["outputs"]["search_workflow"] == completed["phases"][0]["workflow"]
    assert completed["outputs"]["confidence_workflow"] == completed["phases"][1]["workflow"]
    certificate = json.loads((stage / "NATIVE_ASSIGNMENTS.json").read_text())
    assert completed["outputs"]["assignment_proof"] == peptide_inputs.file_identity(stage / "NATIVE_ASSIGNMENTS.json")
    assert certificate["inventory"]["offered_forms"] == completed["outputs"]["assignment_inventory"]
    assert certificate["files"][0]["pin"]["counts"] == {
        "rows": 1,
        "pepxml_joined_rows": 1,
        "pepxml_unjoined_rows": 0,
    }
    assert certificate["files"][0]["pepxml"]["counts"] == {
        "hits": 1,
        "pin_joined_hits": 1,
        "pin_unjoined_hits": 0,
    }
    for name, identity in sources.items():
        assert peptide_inputs.file_identity(Path(dda_config.paths[name])) == identity
    assert peptide_inputs.file_identity(raw) == raw_identity
    assert (raw.stat().st_ino, raw.stat().st_ctime_ns) == (raw_stat.st_ino, raw_stat.st_ctime_ns)


def test_scratch_execution_preserves_sources_reports_and_proofs_after_cleanup(dda_config, fake_search, scratch_root):
    raw = dda_search.read_fragpipe_manifest(Path(dda_config.paths.fragpipe_manifest))[0]
    original = peptide_inputs.file_identity(raw)
    original_stat = raw.stat()

    completed = dda_search.run_dda_search(dda_config, scratch_root=scratch_root)

    stage = Path(dda_config.paths.output_dir)
    execution = completed["execution_inputs"]["acquisition_0"]
    private_raw = Path(execution["path"])
    workspace = private_raw.parent.parent
    environment = fake_search["commands"][0][1]["env"]
    assert private_raw.is_relative_to(scratch_root)
    assert execution == fake_search["execution_inputs"][0]
    assert (execution["size"], execution["sha256"]) == (original["size"], original["sha256"])
    assert completed["inputs"]["acquisition_0"] == original
    assert completed["execution_inputs_retained"] is False
    assert environment["TMPDIR"] == str(workspace / "tmp")
    assert f'-Djava.io.tmpdir="{workspace / "tmp"}"' in environment["JDK_JAVA_OPTIONS"]
    assert environment["ALPHANOVO_INTACT_PROOF_ROOT"] == str(stage / "intact_indices")
    assert f"-Duser.home={stage / 'fragpipe_home'}" in environment["JAVA_OPTS"]
    assert (stage / "search.fp-manifest").read_text() == f"{private_raw}\texperiment\t\tDDA\n"
    assert not workspace.exists()
    assert not (stage / "inputs").exists()
    assert list(scratch_root.iterdir()) == []
    assert (stage / "stool/psm.tsv").read_text() == "fixture accepted PSM report\n"
    assert (stage / "fragpipe.log").read_text() == (
        "fixture FragPipe search completed\nfixture FragPipe confidence completed\n"
    )
    assert (stage / "COMPLETE.json").is_file()
    for name, identity in completed["outputs"].items():
        assert Path(identity["path"]).is_relative_to(stage), name
        assert peptide_inputs.file_identity(Path(identity["path"])) == identity
    assert peptide_inputs.file_identity(raw) == original
    assert (raw.stat().st_ino, raw.stat().st_ctime_ns) == (original_stat.st_ino, original_stat.st_ctime_ns)
    assert not raw.with_suffix(".pepXML").exists()


def test_search_uses_every_thread_in_slurm_affinity(dda_config, fake_search, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "current-allocation")
    monkeypatch.setattr(dda_search.os, "sched_getaffinity", lambda _: set(range(8)))
    dda_search.run_dda_search(dda_config)
    assert fake_search["commands"][0][0][-2:] == ["--threads", "8"]


@pytest.mark.parametrize("use_scratch", [False, True])
def test_missing_native_index_proof_prevents_completion(
    dda_config, fake_search, scratch_root, monkeypatch, use_scratch
):
    def reject(*args, **kwargs):
        raise ValueError("native index was not reused")

    monkeypatch.setattr(peptide_inputs, "collect_index_proofs", reject)
    with pytest.raises(ValueError, match="not reused"):
        dda_search.run_dda_search(dda_config, scratch_root=scratch_root if use_scratch else None)
    stage = Path(dda_config.paths.output_dir)
    assert len(fake_search["commands"]) == 2
    assert (stage / "LAUNCH.json").is_file()
    assert not (stage / "COMPLETE.json").exists()
    assert (stage / "stool/psm.tsv").is_file()
    assert "not reused" in (stage / "dda_search.log").read_text()
    assert (stage / "fragpipe.log").read_text() == (
        "fixture FragPipe search completed\nfixture FragPipe confidence completed\n"
    )
    if use_scratch:
        assert list(scratch_root.iterdir()) == []


def test_missing_native_assignment_certificate_prevents_completion(dda_config, fake_search, monkeypatch):
    normalize = protein_assignments.normalize_native_outputs

    def omit_assignment_certificate(parameters, adapter, java_home, stage, **kwargs):
        result = normalize(parameters, adapter, java_home, stage, **kwargs)
        (stage / "NATIVE_ASSIGNMENTS.json").unlink()
        return result

    monkeypatch.setattr(protein_assignments, "normalize_native_outputs", omit_assignment_certificate)
    with pytest.raises(FileNotFoundError, match=r"NATIVE_ASSIGNMENTS\.json"):
        dda_search.run_dda_search(dda_config)

    stage = Path(dda_config.paths.output_dir)
    assert len(fake_search["commands"]) == 1
    assert fake_search["events"] == ["native_search", "assignments"]
    assert (stage / "LAUNCH.json").is_file()
    assert (stage / "native_assignment_inventory.jsonl").is_file()
    assert (stage / "stool/sample.pin").is_file()
    assert not (stage / "stool/psm.tsv").exists()
    assert not (stage / "COMPLETE.json").exists()
    assert "NATIVE_ASSIGNMENTS.json" in (stage / "dda_search.log").read_text()
    assert (stage / "fragpipe.log").read_text() == "fixture FragPipe search completed\n"


@pytest.mark.parametrize(("kind", "field"), [("pin", "pepxml_unjoined_rows"), ("pepxml", "pin_unjoined_hits")])
def test_changed_independent_native_census_prevents_confidence(dda_config, fake_search, monkeypatch, kind, field):
    normalize = protein_assignments.normalize_native_outputs

    def change_assignment_census(parameters, adapter, java_home, stage, **kwargs):
        result = normalize(parameters, adapter, java_home, stage, **kwargs)
        certificate_path = stage / "NATIVE_ASSIGNMENTS.json"
        certificate = json.loads(certificate_path.read_text())
        certificate["files"][0][kind]["counts"][field] = 1
        certificate_path.write_text(json.dumps(certificate) + "\n")
        return result

    monkeypatch.setattr(protein_assignments, "normalize_native_outputs", change_assignment_census)
    with pytest.raises(ValueError, match="preserve both independent populations"):
        dda_search.run_dda_search(dda_config)

    stage = Path(dda_config.paths.output_dir)
    assert len(fake_search["commands"]) == 1
    assert fake_search["events"] == ["native_search", "assignments"]
    assert not (stage / "stool/psm.tsv").exists()
    assert not (stage / "COMPLETE.json").exists()
    assert (stage / "fragpipe.log").read_text() == "fixture FragPipe search completed\n"


@pytest.mark.parametrize("use_scratch", [False, True])
def test_changed_private_acquisition_prevents_completion(
    dda_config, fake_search, scratch_root, monkeypatch, use_scratch
):
    raw = dda_search.read_fragpipe_manifest(Path(dda_config.paths.fragpipe_manifest))[0]
    original = peptide_inputs.file_identity(raw)
    search = dda_search.subprocess.run

    def mutate_after_search(command, **kwargs):
        result = search(command, **kwargs)
        manifest = Path(command[command.index("--manifest") + 1])
        dda_search.read_fragpipe_manifest(manifest)[0].write_text("changed private acquisition")
        return result

    monkeypatch.setattr(dda_search.subprocess, "run", mutate_after_search)
    with pytest.raises(ValueError, match="acquisition_0"):
        dda_search.run_dda_search(dda_config, scratch_root=scratch_root if use_scratch else None)
    assert len(fake_search["commands"]) == 2
    assert not (Path(dda_config.paths.output_dir) / "COMPLETE.json").exists()
    assert peptide_inputs.file_identity(raw) == original
    if use_scratch:
        assert list(scratch_root.iterdir()) == []


@pytest.mark.parametrize("protected", ["input", "raw", "tools", "input_symlink"])
def test_scratch_root_cannot_enter_source_or_tool_directories(dda_config, submit_spy, tmp_path, protected):
    raw = dda_search.read_fragpipe_manifest(Path(dda_config.paths.fragpipe_manifest))[0]
    roots = {
        "input": Path(dda_config.paths.target_decoy_fasta).parent,
        "raw": raw.parent,
        "tools": Path(dda_config.tools.tools_folder),
    }
    if protected == "input_symlink":
        scratch = tmp_path / "linked_input"
        scratch.symlink_to(roots["input"], target_is_directory=True)
    else:
        scratch = roots[protected] / "scratch"
    with pytest.raises(ValueError, match="outside input and installed-tool directories"):
        dda_search.submit_dda_search(dda_config, scratch_root=scratch)
    submit_spy[0].assert_not_called()
    assert not Path(dda_config.paths.output_dir).exists()


def test_unavailable_scratch_root_fails_before_creating_stage(dda_config, tmp_path):
    with pytest.raises(NotADirectoryError, match="scratch root is unavailable"):
        dda_search.run_dda_search(dda_config, scratch_root=tmp_path / "missing_scratch")
    assert not Path(dda_config.paths.output_dir).exists()


def test_submission_freezes_acquisitions_and_refuses_repeated_output(dda_config, submit_spy):
    factory, executor = submit_spy
    assert dda_search.submit_dda_search(dda_config) == "701"
    factory.assert_called_once()
    function, config, bindings = executor.submit.call_args.args
    assert function is dda_search._run_submitted_search
    raw = dda_search.read_fragpipe_manifest(Path(dda_config.paths.fragpipe_manifest))[0]
    assert bindings["acquisition_0"] == peptide_inputs.file_identity(raw)
    record = json.loads(Path(str(dda_config.paths.output_dir) + ".submission.json").read_text())
    assert (record["status"], record["job_id"]) == ("submitted", "701")
    assert not Path(dda_config.paths.output_dir).exists()
    with pytest.raises(FileExistsError, match="submission record"):
        dda_search.submit_dda_search(dda_config)
    assert executor.submit.call_count == 1
    raw.write_text("changed acquisition after submission")
    with pytest.raises(ValueError, match="acquisition_0"):
        function(config, bindings)
    assert not Path(dda_config.paths.output_dir).exists()


def test_submission_checks_scratch_on_worker_and_cleans_execution_inputs(dda_config, fake_search, submit_spy, tmp_path):
    scratch = tmp_path / "compute_scratch"
    assert dda_search.submit_dda_search(dda_config, scratch_root=scratch) == "701"
    executor = submit_spy[1]
    function, config, bindings = executor.submit.call_args.args
    assert executor.submit.call_args.kwargs == {"scratch_root": scratch}
    assert not scratch.exists()
    scratch.mkdir()
    completed = function(config, bindings, **executor.submit.call_args.kwargs)
    assert Path(completed["execution_inputs"]["acquisition_0"]["path"]).is_relative_to(scratch)
    assert completed["execution_inputs_retained"] is False
    assert list(scratch.iterdir()) == []
    record = json.loads(Path(str(dda_config.paths.output_dir) + ".submission.json").read_text())
    assert record["scratch_root"] == str(scratch)


@pytest.mark.parametrize("use_scratch", [False, True])
def test_typer_run_loads_explicit_yaml(dda_config, fake_search, scratch_root, use_scratch):
    config_path = Path(dda_config.paths.fragpipe_workflow).parent / "search.yaml"
    OmegaConf.save(dda_config, config_path, resolve=True)
    arguments = ["run", "--config", str(config_path)]
    if use_scratch:
        arguments += ["--scratch-root", str(scratch_root)]
    result = CliRunner().invoke(dda_search.app, arguments)
    assert result.exit_code == 0, result.output
    assert len(fake_search["commands"]) == 2
    assert (Path(dda_config.paths.output_dir) / "COMPLETE.json").is_file()
    completed = json.loads((Path(dda_config.paths.output_dir) / "COMPLETE.json").read_text())
    assert completed["execution_inputs_retained"] is not use_scratch
    if use_scratch:
        assert list(scratch_root.iterdir()) == []


@pytest.mark.parametrize("entry", [["scripts/dda_search.py"], ["-m", "scripts.dda_search"]])
def test_hydra_entrypoints_render_required_configuration_without_submitting(entry):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(  # noqa: S603
        [sys.executable, *entry, "--cfg", "job"], cwd=root, check=True, capture_output=True, text=True
    )
    config = OmegaConf.create(result.stdout)
    assert OmegaConf.is_missing(config.resources, "cpus_per_task")
    assert OmegaConf.is_missing(config.resources, "mem_gb")
    assert OmegaConf.is_missing(config.resources, "timeout_min")
    assert (
        OmegaConf.to_container(config, resolve=False)["workflow"]["launcher"]["submitit_folder"]
        == "${paths.output_dir}_submitit/%j"
    )
