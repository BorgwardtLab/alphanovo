import json
from pathlib import Path

import pytest

from experiments.benchmark import rnova_cache
from experiments.benchmark.rnova_cache import (
    _output_value,
    _pin_value,
    _validate,
    _write_json_atomic,
)


def _mgf(path: Path, count: int = 2) -> Path:
    path.write_text(
        "".join(f"BEGIN IONS\nTITLE=scan={index}\nPEPMASS=500\n100 10\nEND IONS\n" for index in range(count))
    )
    return path


@pytest.fixture
def runtime(tmp_path: Path) -> Path:
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"runtime": "exact"}))
    return path


@pytest.fixture(autouse=True)
def discovery_evidence(tmp_path: Path):
    (tmp_path / "filled_peptides.csv").write_text("filled_sequence\nAM|UniMod:35K\n")
    (tmp_path / "candidate_evidence.json").write_text('{"added_candidates": ["M|UniMod:35"]}\n')


@pytest.mark.parametrize("artifact", ["filled_peptides.csv", "candidate_evidence.json"])
def test_pin_manifest_rejects_changed_discovery_evidence(tmp_path, runtime, runner, artifact):
    source = _mgf(tmp_path / "source.mgf")
    staged = _mgf(tmp_path / "staged.mgf")
    candidate = tmp_path / "candidate.txt"
    candidate.write_text("A;M|UniMod:35\n")
    manifest = tmp_path / "pin.json"
    expected = _pin_value(source, staged, candidate, runtime, runner)
    _write_json_atomic(manifest, expected)
    (tmp_path / artifact).write_text("changed discovery evidence\n")
    assert not _validate(_pin_value(source, staged, candidate, runtime, runner), manifest)[0]


@pytest.fixture
def runner(tmp_path: Path) -> Path:
    path = tmp_path / "runner.sh"
    path.write_text("topk=3\nbatch_size=1\n")
    return path


def test_pin_manifest_rejects_changed_candidate(tmp_path: Path, runtime: Path, runner: Path):
    source = _mgf(tmp_path / "source.mgf")
    staged = _mgf(tmp_path / "staged.mgf")
    candidate = tmp_path / "candidate.txt"
    candidate.write_text("A;C;M[+16]\n")
    manifest = tmp_path / "pin.json"
    expected = _pin_value(source, staged, candidate, runtime, runner)
    _write_json_atomic(manifest, expected)

    assert _validate(expected, manifest) == (True, "valid")

    candidate.write_text("A;C;N[+1]\n")
    changed = _pin_value(source, staged, candidate, runtime, runner)
    valid, detail = _validate(changed, manifest)
    assert not valid
    assert "does not match" in detail


def test_output_manifest_rejects_same_row_count_with_changed_bytes(
    tmp_path: Path,
    runtime: Path,
    runner: Path,
):
    source = _mgf(tmp_path / "source.mgf")
    output = tmp_path / "predictions.csv"
    output.write_text("title,sequence,score\n0,PEP,0.9\n1,TIDE,0.8\n")
    manifest = tmp_path / "predictions.manifest.json"
    expected = _output_value(source, output, runtime, runner, None, None)
    _write_json_atomic(manifest, expected)

    output.write_text("title,sequence,score\n0,WRONG,0.9\n1,TIDE,0.8\n")
    changed = _output_value(source, output, runtime, runner, None, None)
    valid, _ = _validate(changed, manifest)
    assert not valid


def test_pin_and_output_manifests_reject_changed_chunk_implementation(
    tmp_path: Path,
    runtime: Path,
    runner: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    implementation = tmp_path / "implementation"
    implementation.mkdir()
    artifacts = tuple(
        implementation / name
        for name in ("rnova_resumable.sbatch", "rnova_finalize.sbatch", "rnova_chunk.py", "rnova_cache.py")
    )
    for artifact in artifacts:
        artifact.write_text(f"implementation:{artifact.name}:v1\n")
    monkeypatch.setattr(rnova_cache, "IMPLEMENTATION_ARTIFACTS", artifacts)

    source = _mgf(tmp_path / "source.mgf")
    output = tmp_path / "predictions.csv"
    output.write_text("title,sequence,score\n0,PEP,0.9\n1,TIDE,0.8\n")
    manifest = tmp_path / "predictions.manifest.json"
    expected = _output_value(source, output, runtime, runner, None, None)
    _write_json_atomic(manifest, expected)
    staged = _mgf(tmp_path / "staged.mgf")
    candidate = tmp_path / "candidate.txt"
    candidate.write_text("A;C;M[+16]\n")
    pin_manifest = tmp_path / "pin.json"
    expected_pin = _pin_value(source, staged, candidate, runtime, runner)
    _write_json_atomic(pin_manifest, expected_pin)

    (implementation / "rnova_chunk.py").write_text("implementation:rnova_chunk.py:v2\n")
    changed = _output_value(source, output, runtime, runner, None, None)
    changed_pin = _pin_value(source, staged, candidate, runtime, runner)

    assert changed["cache_key"] != expected["cache_key"]
    assert changed["identity"]["implementation_sha256"] != expected["identity"]["implementation_sha256"]
    assert _validate(changed, manifest)[0] is False
    assert changed_pin["cache_key"] != expected_pin["cache_key"]
    assert _validate(changed_pin, pin_manifest)[0] is False


def test_output_manifest_refuses_row_count_only_completion(tmp_path: Path, runtime: Path, runner: Path):
    source = _mgf(tmp_path / "source.mgf", count=2)
    output = tmp_path / "predictions.csv"
    output.write_text("title,sequence,score\n0,PEP,0.9\n")

    with pytest.raises(ValueError, match="row mismatch"):
        _output_value(source, output, runtime, runner, None, None)
