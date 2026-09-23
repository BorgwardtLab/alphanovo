"""Scientific artifact associations and publication input contracts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.benchmark import repair_campaign
from experiments.benchmark.artifacts import file_identity, source_identity, temporary_path_alias
from experiments.benchmark.registry import DatasetCell, ModelSpec
from experiments.benchmark.validate_cells import validate_publication_cell


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="Linux procfs temporary alias")
def test_deep_private_temporary_directory_supports_child_unix_sockets(tmp_path):
    directory = tmp_path / ("long-campaign-" * 15)
    directory.mkdir()
    program = (
        "import json\n"
        "from multiprocessing.connection import Listener\n"
        "from pathlib import Path\n"
        "with Listener(family='AF_UNIX') as listener:\n"
        "    path = Path(listener.address)\n"
        "    print(json.dumps({'path': str(path.resolve()), 'socket': path.is_socket()}))\n"
    )
    with temporary_path_alias(directory) as alias:
        result = subprocess.run(  # noqa: S603 - exercise actual multiprocessing IPC in an isolated interpreter
            [sys.executable, "-c", program],
            env=os.environ | dict.fromkeys(("TMPDIR", "TMP", "TEMP"), alias),
            cwd=tmp_path,
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        )
    socket = json.loads(result.stdout)
    assert socket["socket"]
    assert Path(socket["path"]).is_relative_to(directory)


@pytest.fixture
def run_spec(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "decoder.py").write_text("VERSION = 1\n")
    subprocess.run(["git", "init", "-q", str(source)], check=True)  # noqa: S603, S607 - isolated Git fixture
    subprocess.run(["git", "-C", str(source), "add", "decoder.py"], check=True)  # noqa: S603, S607 - isolated Git fixture
    subprocess.run(  # noqa: S603 - fixed commit of fixture bytes
        [  # noqa: S607 - use the selected Git installation
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Artifact Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "source fixture",
        ],
        check=True,
    )
    input_path = tmp_path / "species.mgf"
    input_path.write_text("BEGIN IONS\nTITLE=scan=1\nEND IONS\n")
    checkpoint = tmp_path / "weights.ckpt"
    checkpoint.write_bytes(b"weights-1")
    prediction = tmp_path / "species.csv"
    return {
        "model": "Rival",
        "inputs": [input_path],
        "checkpoints": [checkpoint],
        "source_root": source,
        "config": {"beam": 1},
        "outputs": [prediction],
        "command": [sys.executable, "-c", "pass"],
    }


def test_freeze_source_does_not_traverse_readonly_native_override(run_spec, tmp_path):
    source = run_spec["source_root"]
    native_relative = Path("experiments/benchmark/envs/rnova/RNovA")
    original_cache = source / native_relative / "__pycache__"
    original_cache.mkdir(parents=True)
    (original_cache / "original.pyc").write_bytes(b"original runtime cache")
    (source / ".gitignore").write_text(f"{native_relative}/\n")
    prepared = tmp_path / "prepared"
    author = prepared / "RNovA"
    author.mkdir(parents=True)
    (author / "workflow.py").write_text("NATIVE_VERSION = 1\n")
    for name in ("runtime_manifest.json", "source_preparation.json"):
        (prepared / name).write_text("{}\n")
    author.chmod(0o555)
    campaign = tmp_path / "frozen"

    repair_campaign.freeze_source(campaign=campaign, source=source, rnova_runtime=prepared)

    frozen = campaign / "source"
    assert (frozen / native_relative).is_symlink()
    assert (frozen / native_relative).resolve() == author
    assert not (author / "__pycache__").exists()
    assert (author / "workflow.py").read_text() == "NATIVE_VERSION = 1\n"
    assert source_identity(frozen) == json.loads((campaign / "source.json").read_text())["snapshot"]


def test_publication_requires_complete_input_coverage_without_asserting_independence(run_spec, tmp_path):
    run_spec["outputs"][0].write_text("peptide,score\nPEPTIDE,0.9\n")
    model = ModelSpec(
        "Rival",
        "competitor",
        1,
        "csv",
        "instanovo",
        "native",
        str(run_spec["checkpoints"][0]),
        run_cmd="native {mgf} {out}",
    )
    cell = DatasetCell("cell", "species", None, tmp_path)
    result = validate_publication_cell(model, cell, tmp_path)
    assert result["training_independence"] == "unverified"
    with pytest.raises(ValueError, match="held-out independence is unverified"):
        validate_publication_cell(model, cell, tmp_path, require_held_out=True)
    (tmp_path / "unsupplied.mgf").write_text("BEGIN IONS\nTITLE=scan=2\nEND IONS\n")
    with pytest.raises(ValueError, match="was not supplied"):
        validate_publication_cell(model, cell, tmp_path)


def test_publication_requires_scientific_native_method_limitation_observations(run_spec, tmp_path):
    run_spec["outputs"][0].write_text("peptide,score\nPEPTIDE,0.9\n")
    limited_input = tmp_path / "limited.mgf"
    limited_input.write_text("BEGIN IONS\nTITLE=scan=2\nEND IONS\n")
    wave = tmp_path / "wave"
    task = {
        "index": 0,
        "group": "benchmark",
        "model": "RNoVA",
        "cell": "ptm_holdout",
        "run": "limited",
        "inputs": [file_identity(limited_input)],
        "output": str(wave / "predictions/RNoVA/ptm_holdout/limited.csv"),
        "native_output": str(wave / "predictions/RNoVA/ptm_holdout/limited.csv"),
    }
    plan = wave / "plan.json"
    plan.parent.mkdir()
    plan.write_text(json.dumps({"tasks": [task]}))
    status = wave / "task_status/0.json"
    status.parent.mkdir()
    error = (
        "ValueError: Native discovery has no empirical n-grams in [6, 15]: "
        "maximum mass-tag length is 2; no fallback evidence is permitted"
    )
    status.write_text(json.dumps({"state": "unavailable", "error": f"CalledProcessError: {task['native_output']}"}))
    stdout = wave / "native.out"
    stdout.write_text(
        "path-level fdr 0.00000000 cutoff 3.3535 retained 1\npin step 4/4: clustering + top-k PTM vocabulary\n"
    )
    stderr = wave / "native.err"
    stderr.write_text(error + "\nFATAL: stage 4 (workflow.py) failed (rc=1)\n")
    limitation = {
        "cell": "ptm_holdout",
        "disposition": "native_method_limitation",
        "explanation": "The native empirical null cannot be fitted for this exact spectrum population.",
        "failed_stage": "ptm_discovery",
        "input": file_identity(limited_input),
        "model": "RNoVA",
        "native_stderr": file_identity(stderr),
        "native_stdout": file_identity(stdout),
        "observed": {
            "maximum_observed_mass_tag_length": 2,
            "maximum_requested_ngram_length": 15,
            "minimum_ngram_length": 6,
            "n_spectra": 1,
            "retained_path_count": 1,
        },
        "plan": file_identity(plan),
        "reason_code": "rnova_insufficient_empirical_ngram_support",
        "run": "limited",
        "task_index": 0,
        "task_status": file_identity(status),
    }
    model = ModelSpec(
        "RNoVA",
        "competitor",
        1,
        "csv",
        "rnova",
        "rnova",
        str(run_spec["checkpoints"][0]),
        run_cmd="native {mgf} {out}",
    )
    cell = DatasetCell("ptm_holdout", "ptm", None, tmp_path)
    result = validate_publication_cell(model, cell, tmp_path, method_limitations=[limitation])
    assert result["native_method_limitations"] == [limitation]
    with pytest.raises(ValueError, match="was not supplied"):
        validate_publication_cell(model, cell, tmp_path)
    inconsistent = {
        **limitation,
        "observed": {**limitation["observed"], "maximum_observed_mass_tag_length": 3},
    }
    with pytest.raises(ValueError, match="observations do not match"):
        validate_publication_cell(model, cell, tmp_path, method_limitations=[inconsistent])


def test_publication_distinguishes_declared_capability_from_unsupplied_input(run_spec, tmp_path):
    supplied = run_spec["inputs"][0]
    spectrum = supplied.read_text()
    supplied.write_text(spectrum + spectrum.replace("scan=1", "scan=2"))
    run_spec["outputs"][0].write_text("peptide,score\nPEPTIDE,0.9\n")
    excluded = tmp_path / "too_small.mgf"
    excluded.write_text(spectrum)
    model = ModelSpec(
        "Rival",
        "competitor",
        1,
        "csv",
        "instanovo",
        "native",
        str(run_spec["checkpoints"][0]),
        run_cmd="native {mgf} {out}",
        min_spectra=2,
    )
    cell = DatasetCell("cell", "species", None, tmp_path)
    result = validate_publication_cell(model, cell, tmp_path)
    assert [(row["path"], row["n_spectra"]) for row in result["capability_excluded_inputs"]] == [(str(excluded), 1)]
    excluded.write_text(spectrum + spectrum.replace("scan=1", "scan=2"))
    with pytest.raises(ValueError, match="was not supplied"):
        validate_publication_cell(model, cell, tmp_path)
