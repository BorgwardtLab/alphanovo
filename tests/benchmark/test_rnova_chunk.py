import base64
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from experiments.benchmark.rnova_chunk import (
    _require_finalization_marker,
    _write_finalization_marker,
    concat_csvs,
    count_spectra,
    select_chunk_shard,
    split_mgf,
)


def _mgf(n: int) -> str:
    """A minimal MGF with n spectra, each carrying a distinct SEQ and SCANS."""
    return "".join(
        f"BEGIN IONS\nTITLE=Index={i},SourceFile=test\nSCANS={i}\nSEQ=PEP{i}K\nPEPMASS=500.{i}\n100.0 200.0\nEND IONS\n"
        for i in range(n)
    )


@pytest.fixture
def mgf_file(tmp_path):
    p = tmp_path / "Species.mgf"
    p.write_text(_mgf(25))
    return p


@pytest.fixture
def isolated_uv_project(tmp_path):
    project = tmp_path / "uv-project"
    project.mkdir()
    dist_info = "runtime_sync_probe-0.0.0.dist-info"
    wheel = tmp_path / "runtime_sync_probe-0.0.0-py3-none-any.whl"
    members = {
        "runtime_sync_probe.py": b"VALUE = 'runtime mutation probe'\n",
        f"{dist_info}/METADATA": b"Metadata-Version: 2.3\nName: runtime-sync-probe\nVersion: 0.0.0\n",
        f"{dist_info}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    records = []
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in members.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
            records.append(f"{name},sha256={digest},{len(content)}\n")
            archive.writestr(name, content)
        archive.writestr(f"{dist_info}/RECORD", "".join(records) + f"{dist_info}/RECORD,,\n")
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    (project / "pyproject.toml").write_text(
        '[project]\nname = "runtime-sync-probe-project"\nversion = "0.0.0"\n'
        f'requires-python = "=={python_version}.*"\n'
        f'dependencies = ["runtime-sync-probe @ {wheel.as_uri()}"]\n'
        "\n[tool.uv]\npackage = false\n"
    )
    environment = {key: value for key, value in os.environ.items() if not key.startswith("UV_")}
    environment.update(
        UV_CACHE_DIR=str(tmp_path / "uv-cache"),
        UV_PROJECT_ENVIRONMENT=str(project / ".venv"),
        UV_PYTHON=sys.executable,
        UV_PYTHON_DOWNLOADS="never",
        PYTHONPATH=str(Path.cwd()),
        PYTHONDONTWRITEBYTECODE="1",
    )
    for command in (
        ["uv", "lock", "--offline", "--directory", str(project)],
        ["uv", "venv", "--python", sys.executable, str(project / ".venv")],
    ):
        subprocess.run(command, env=environment, check=True, capture_output=True)  # noqa: S603
    probe = project / ".venv" / "lib" / f"python{python_version}" / "site-packages" / dist_info
    return project, environment, probe


def test_count_spectra(mgf_file):
    assert count_spectra(mgf_file) == 25


def test_split_preserves_every_spectrum_in_order(mgf_file, tmp_path):
    chunks = split_mgf(mgf_file, tmp_path / "chunks", chunk_size=10)

    assert [c.name for c in chunks] == ["Species.chunk_000.mgf", "Species.chunk_001.mgf", "Species.chunk_002.mgf"]
    assert [count_spectra(c) for c in chunks] == [10, 10, 5]

    # Concatenating the chunk bodies must reproduce the original spectra in order.
    seqs = []
    for c in chunks:
        seqs += [ln[4:].strip() for ln in c.read_text().splitlines() if ln.startswith("SEQ=")]
    assert seqs == [f"PEP{i}K" for i in range(25)]


def test_chunk_size_at_or_above_count_yields_one_chunk(mgf_file, tmp_path):
    chunks = split_mgf(mgf_file, tmp_path / "chunks", chunk_size=100)

    assert len(chunks) == 1
    assert count_spectra(chunks[0]) == 25


def test_empty_mgf_fails_loudly(tmp_path):
    empty = tmp_path / "empty.mgf"
    empty.write_text("")

    with pytest.raises(ValueError, match="no spectra"):
        split_mgf(empty, tmp_path / "chunks", chunk_size=10)


def test_non_positive_chunk_size_rejected(mgf_file, tmp_path):
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        split_mgf(mgf_file, tmp_path / "chunks", chunk_size=0)


def test_chunk_shards_are_disjoint_complete_and_ordered():
    chunks = [f"chunk-{index}" for index in range(11)]

    shards = [select_chunk_shard(chunks, shard_index=index, shard_count=3) for index in range(3)]

    assert shards == [
        ["chunk-0", "chunk-3", "chunk-6", "chunk-9"],
        ["chunk-1", "chunk-4", "chunk-7", "chunk-10"],
        ["chunk-2", "chunk-5", "chunk-8"],
    ]
    assert sorted(chunk for shard in shards for chunk in shard) == sorted(chunks)


@pytest.mark.parametrize(
    ("shard_index", "shard_count"),
    [
        (0, 0),
        (-1, 2),
        (2, 2),
    ],
)
def test_invalid_chunk_shard_rejected(shard_index, shard_count):
    with pytest.raises(ValueError, match="shard"):
        select_chunk_shard(["chunk"], shard_index=shard_index, shard_count=shard_count)


def test_concat_reassembles_rows_in_chunk_order(tmp_path):
    c0 = tmp_path / "c0.csv"
    c1 = tmp_path / "c1.csv"
    c0.write_text("title,sequence,score\n0,AAK,0.9\n1,BBK,0.8\n")
    c1.write_text("title,sequence,score\n2,CCK,0.7\n")
    out = tmp_path / "out.csv"

    n = concat_csvs([c0, c1], out)

    assert n == 3
    lines = out.read_text().splitlines()
    assert lines[0] == "title,sequence,score"  # single header
    assert lines[1:] == ["0,AAK,0.9", "1,BBK,0.8", "2,CCK,0.7"]  # order preserved


def test_concat_missing_chunk_fails_loudly(tmp_path):
    c0 = tmp_path / "c0.csv"
    c0.write_text("title,sequence,score\n0,AAK,0.9\n")
    missing = tmp_path / "gone.csv"

    with pytest.raises(FileNotFoundError, match="chunk CSV"):
        concat_csvs([c0, missing], tmp_path / "out.csv")


def test_finalizer_wrapper_requires_and_clears_machine_readable_state(tmp_path):
    cell = "five_deleaked"
    species = "bacillus"
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(f"{cell}|{species}\n")
    bench = tmp_path / "benchmark"
    marker = bench / "predictions" / "RNoVA" / ".chunks" / cell / species / ".needs-finalize"
    _write_finalization_marker(marker, cell, species, shard_count=4)

    state = json.loads(marker.read_text())
    assert state == {
        "cell": cell,
        "schema_version": 1,
        "shard_count": 4,
        "species": species,
        "state": "needs_finalization",
    }
    assert _require_finalization_marker(marker, cell, species) == state

    invocation = tmp_path / "invocation.txt"
    fake_runner = tmp_path / "fake_resumable.sh"
    fake_runner.write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        'printf "%s|%s|%s|%s|%s\\n" "$RNOVA_CHUNK_SHARD_COUNT" '
        '"$RNOVA_CHUNK_SHARD_INDEX" "$RNOVA_SEQFILL_PROCS" "$1" "$2" > "$RNOVA_TEST_LOG"\n'
        f'mkdir -p "{bench}/predictions/RNoVA/{cell}"\n'
        f'printf "title,sequence,score\\n0,PEP,0.9\\n" > "{bench}/predictions/RNoVA/{cell}/{species}.csv"\n'
        f'printf "{{}}\\n" > "{bench}/predictions/RNoVA/{cell}/{species}.csv.manifest.json"\n'
    )
    wrapper = Path("experiments/benchmark/rnova_finalize.sbatch").resolve()
    env = {
        **os.environ,
        "SLURM_ARRAY_TASK_ID": "0",
        "RNOVA_REPO": str(Path.cwd()),
        "RNOVA_BENCH": str(bench),
        "RNOVA_RESUME_RUNNER": str(fake_runner),
        "RNOVA_TEST_LOG": str(invocation),
    }

    subprocess.run(  # noqa: S603 - the test executes a repository-owned wrapper
        ["/bin/bash", str(wrapper), str(manifest), "2"],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )

    assert invocation.read_text().strip() == f"1|0|1|{manifest}|2"
    assert not marker.exists()


def test_finalizer_wrapper_rejects_missing_state_before_resume(tmp_path):
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("cell|species\n")
    invocation = tmp_path / "invocation.txt"
    fake_runner = tmp_path / "fake_resumable.sh"
    fake_runner.write_text(f'#!/bin/bash\nprintf called > "{invocation}"\n')
    wrapper = Path("experiments/benchmark/rnova_finalize.sbatch").resolve()
    env = {
        **os.environ,
        "SLURM_ARRAY_TASK_ID": "0",
        "RNOVA_REPO": str(Path.cwd()),
        "RNOVA_BENCH": str(tmp_path / "benchmark"),
        "RNOVA_RESUME_RUNNER": str(fake_runner),
    }

    result = subprocess.run(  # noqa: S603 - the test executes a repository-owned wrapper
        ["/bin/bash", str(wrapper), str(manifest), "2"],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "no valid needs-finalization state" in result.stderr
    assert not invocation.exists()


def test_finalizer_does_not_install_missing_runtime_dependencies(isolated_uv_project):
    project, environment, probe = isolated_uv_project
    manifest = project / "manifest.txt"
    manifest.write_text("cell|species\n")
    environment.update(
        SLURM_ARRAY_TASK_ID="0",
        RNOVA_REPO=str(project),
        RNOVA_BENCH=str(project / "benchmark"),
    )

    result = subprocess.run(  # noqa: S603 - the wrapper can only address the fixture's isolated environment
        ["/bin/bash", str(Path("experiments/benchmark/rnova_finalize.sbatch").resolve()), str(manifest)],
        env=environment,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert not probe.exists()
