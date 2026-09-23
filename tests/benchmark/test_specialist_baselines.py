"""Specialist acquisition stays private and preserves native mass-token output."""

import csv
import json
import sys
from pathlib import Path

import pytest

from experiments.benchmark.specialist_baselines import (
    PRIME_COMMIT,
    RELEASES,
    _normalise_prime_output,
    _receipt_path,
    fetch,
    run_prime,
)


def test_acquisition_never_writes_outside_repository_outputs(tmp_path):
    destination = tmp_path / "external"
    with pytest.raises(ValueError, match="repository outputs"):
        fetch("InstaNovo-P", destination)
    assert not destination.exists()


@pytest.fixture
def specialist_native_release(tmp_path):
    checkpoint = tmp_path / "PTM_Phosphorylation.ckpt"
    checkpoint.write_bytes(b"fixture checkpoint")
    source = tmp_path / "pi-PrimeNovo"
    package = source / "pi-PrimeNovo-PTM/PrimeNovo"
    (package / "denovo").mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "denovo/__init__.py").touch()
    (package / "denovo/mass_con.py").write_text(
        "class Kernel:\n    def compile(self):\n        pass\ninference_kernel = Kernel()\n"
    )
    (package / "config.yaml").write_text("residues:\n  B: 79.9663\n")
    (package / "PrimeNovo.py").write_text(
        "from multiprocessing.connection import Listener\n"
        "from pathlib import Path\n"
        "with Listener(family='AF_UNIX') as listener:\n"
        "    socket = Path(listener.address).resolve()\n"
        "    assert socket.is_socket()\n"
        "    Path('denovo.tsv').write_text("
        "'label\\tprediction\\tcharge\\tscore\\n' + str(socket) + '\\tPEPTIDE\\t2\\t0.8\\n')\n"
    )
    receipt = {
        "schema_version": 1,
        "model": "PrimeNovo-PTM",
        "url": RELEASES["PrimeNovo-PTM"]["url"],
        "checkpoint_bytes": checkpoint.stat().st_size,
        "source_revision": PRIME_COMMIT,
    }
    _receipt_path(checkpoint).write_text(json.dumps(receipt))
    return checkpoint


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="Linux procfs private temporary alias")
def test_specialist_native_workers_keep_private_sockets_under_deep_output_paths(specialist_native_release, tmp_path):
    mgf = tmp_path / "input.mgf"
    mgf.write_text("BEGIN IONS\nEND IONS\n")
    output = tmp_path / ("nested-campaign-" * 12) / "predictions.tsv"
    run_prime(mgf, output, specialist_native_release, Path(sys.executable))
    with output.open() as handle:
        row = next(csv.DictReader(handle, delimiter="\t"))
    socket = Path(row["label"])
    assert socket.is_relative_to(output.parent)
    assert not socket.exists()
    assert row["prediction"] == "PEPTIDE"


def test_prime_native_mass_token_is_not_dropped_or_treated_as_asx(tmp_path):
    native = tmp_path / "native.tsv"
    output = tmp_path / "normalised.tsv"
    native.write_text("label\tprediction\tcharge\tscore\nscan1\tASBTM[+15.995]YB\t2\t0.75\n")
    _normalise_prime_output(native, output)
    with output.open() as handle:
        row = next(csv.DictReader(handle, delimiter="\t"))
    assert row["prediction"] == "AS[+79.9663]TM[+15.995]Y[+79.9663]"
    assert row["prediction_native"] == "ASBTM[+15.995]YB"
    assert row["score"] == "0.75"


def test_malformed_native_output_is_not_published_as_shorter_valid_sequence(tmp_path):
    native = tmp_path / "native.tsv"
    native.write_text("label\tprediction\tcharge\tscore\nscan1\tPEPTIDE\t2\n")
    with pytest.raises(ValueError, match="Malformed"):
        _normalise_prime_output(native, tmp_path / "partial.tsv")
