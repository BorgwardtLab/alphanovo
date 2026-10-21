"""Scientific artifact associations and publication input contracts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.benchmark.artifacts import temporary_path_alias
from experiments.benchmark.registry import DatasetCell, ModelSpec
from experiments.benchmark.validate_cells import validate_prediction_coverage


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
    input_path = tmp_path / "species.mgf"
    input_path.write_text("BEGIN IONS\nTITLE=scan=1\nEND IONS\n")
    checkpoint = tmp_path / "weights.ckpt"
    checkpoint.write_bytes(b"weights-1")
    prediction = tmp_path / "species.csv"
    return {
        "inputs": [input_path],
        "checkpoints": [checkpoint],
        "outputs": [prediction],
    }


def test_prediction_coverage_requires_every_reference_input(run_spec, tmp_path):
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
    result = validate_prediction_coverage(model, cell, tmp_path)
    assert result["n_reference_inputs"] == result["n_prediction_files"] == 1
    (tmp_path / "unsupplied.mgf").write_text("BEGIN IONS\nTITLE=scan=2\nEND IONS\n")
    with pytest.raises(ValueError, match="was not supplied"):
        validate_prediction_coverage(model, cell, tmp_path)


def test_prediction_coverage_distinguishes_declared_capability_from_unsupplied_input(run_spec, tmp_path):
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
    result = validate_prediction_coverage(model, cell, tmp_path)
    assert [(row["path"], row["n_spectra"]) for row in result["capability_excluded_inputs"]] == [(str(excluded), 1)]
    excluded.write_text(spectrum + spectrum.replace("scan=1", "scan=2"))
    with pytest.raises(ValueError, match="was not supplied"):
        validate_prediction_coverage(model, cell, tmp_path)
