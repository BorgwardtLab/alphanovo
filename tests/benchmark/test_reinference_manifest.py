"""Which species land in the re-inference manifest."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from experiments.benchmark import build_reinference_manifest, run_helixnovo2
from experiments.benchmark.build_reinference_manifest import app
from experiments.benchmark.registry import DatasetCell, ModelSpec


@pytest.fixture
def suite(tmp_path: Path, monkeypatch) -> Path:
    """A three-model, one-cell suite with complete exports."""
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    for species in ("Alpha", "Beta"):
        (mgf_dir / f"{species}.mgf").write_text("BEGIN IONS\nEND IONS\n")

    models = {
        "ModaNovo": ModelSpec(
            name="ModaNovo",
            kind="competitor",
            tier=3,
            output_format="mztab",
            score_sub="casanovo",
            env="modanovo",
            checkpoint="ckpt",
            run_cmd="modanovo sequence -o {out} --model {ckpt} {mgf}",
        ),
        "Casanovo": ModelSpec(
            name="Casanovo",
            kind="competitor",
            tier=1,
            output_format="mztab",
            score_sub="casanovo",
            env="casanovo",
            checkpoint="ckpt",
            run_cmd="casanovo sequence -o {out} --model {ckpt} {mgf}",
        ),
        "PiHelixNovo2": ModelSpec(
            name="PiHelixNovo2",
            kind="competitor",
            tier=2,
            output_format="csv",
            score_sub="pihelixnovo",
            env="helixnovo",
            checkpoint="safe.ckpt",
            run_cmd="pihelixnovo2-run --mgf {mgf} --out {out} --ckpt {ckpt}",
            pixi_as_is=True,
        ),
    }
    cells = {"cell": DatasetCell(key="cell", species_set="two", hdf_dir=tmp_path, mgf_dir=mgf_dir)}

    root = tmp_path / "bench"
    for model in models:
        pred = root / "predictions" / model / "cell"
        pred.mkdir(parents=True)
        extension = "csv" if model == "PiHelixNovo2" else "mztab"
        (pred / f"Alpha.{extension}").write_text("title,prediction,score\nold,OLD,0.1\n")
        (pred / f"Beta.{extension}").write_text("title,prediction,score\nold,OLD,0.1\n")

    monkeypatch.setattr(build_reinference_manifest, "load_models", lambda _: models)
    monkeypatch.setattr(build_reinference_manifest, "load_datasets", lambda _: cells)
    monkeypatch.setattr(build_reinference_manifest, "bench_root", lambda _runtag: root)
    return root


def _manifest(tmp_path: Path, *args: str) -> list[list[str]]:
    out = tmp_path / "reinference.tsv"
    result = CliRunner().invoke(app, ["--out", str(out), *args])
    assert result.exit_code == 0, result.output
    return [line.split("\t") for line in out.read_text().splitlines() if line]


def test_wholesale_stale_model_is_rerun_even_when_every_export_is_present(tmp_path: Path, suite: Path):
    """A stale model's exports are invalid however complete they look.

    ModaNovo was repinned to v1.0.0, which changes which beams are emitted;
    PiHelixNovo's runs came off a GPU its torch build has no kernels for. In
    both cases the file on disk is not the run we intend to report, and the
    manifest records which reason applies.
    """
    rows = _manifest(tmp_path, "--model", "ModaNovo")

    assert {row[2] for row in rows} == {"alpha", "beta"}
    assert {row[5] for row in rows} == {build_reinference_manifest.STALE_MODELS["ModaNovo"]}


def test_short_index_addressed_export_is_not_rerun(tmp_path: Path, suite: Path):
    """Casanovo carries spectra_ref index=, so a shortfall right-pads into scored misses.

    Re-running it would burn GPU hours to reproduce a file the scorer already
    handles correctly, so only genuinely absent species qualify.
    """
    rows = _manifest(tmp_path, "--model", "Casanovo")

    assert rows == []


def test_absent_species_is_rerun(tmp_path: Path, suite: Path):
    (suite / "predictions" / "Casanovo" / "cell" / "Beta.mztab").unlink()

    rows = _manifest(tmp_path, "--model", "Casanovo")

    assert [(row[2], row[5]) for row in rows] == [("beta", "missing")]


def test_rows_are_ordered_largest_input_first(tmp_path: Path, suite: Path):
    """Longest jobs start earliest so they do not become the tail of the array."""
    mgf_dir = next(iter({Path(row[3]).parent for row in _manifest(tmp_path, "--model", "ModaNovo")}))
    (mgf_dir / "Alpha.mgf").write_text("BEGIN IONS\n" + "PEAK\n" * 500 + "END IONS\n")

    rows = _manifest(tmp_path, "--model", "ModaNovo")

    sizes = [int(row[6]) for row in rows]
    assert sizes == sorted(sizes, reverse=True)
    assert rows[0][2] == "alpha"


def test_stale_pihelixnovo2_manifest_row_is_atomically_published(
    tmp_path: Path,
    suite: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = _manifest(tmp_path, "--model", "PiHelixNovo2")[0]
    model_name, _cell, _species, mgf_text, output_text, reason, _size = row
    mgf = Path(mgf_text)
    output = Path(output_text)
    model = build_reinference_manifest.load_models(Path("unused"))[model_name]
    old_output = output.read_text()
    published: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def fake_run(command, **kwargs):
        assert kwargs["check"] is True
        assert output.read_text() == old_output
        inner = shlex.split(command[-1])
        temporary_output = Path(inner[inner.index("--out") + 1])
        assert temporary_output.parent.parent == output.parent
        assert temporary_output != output
        temporary_output.write_text("title,prediction,score\nnew,NEW,0.9\n")
        return subprocess.CompletedProcess(command, 0)

    def checked_replace(source, destination):
        assert output.read_text() == old_output
        published.append((Path(source), Path(destination)))
        real_replace(source, destination)

    monkeypatch.setattr(run_helixnovo2.subprocess, "run", fake_run)
    monkeypatch.setattr(run_helixnovo2.os, "replace", checked_replace)

    assert reason == build_reinference_manifest.STALE_MODELS["PiHelixNovo2"]
    assert run_helixnovo2.rerun_and_replace(model, mgf, output, 1) == 1
    assert published
    assert published[0][1] == output
    assert output.read_text() == "title,prediction,score\nnew,NEW,0.9\n"
    assert not list(output.parent.glob(f".{output.stem}.reinference-*"))


def test_pihelix_reinference_fails_closed_without_l40s_placement():
    script = Path("experiments/benchmark/reinference.sbatch").read_text()

    assert "PiHelixNovo|PiHelixNovo2)" in script
    assert '"${SLURM_JOB_PARTITION:-}" != "p.hpcl93"' in script
    assert "nvidia-smi --query-gpu=name" in script
    assert '"$GPU_NAME" != *L40S*' in script
    assert "requires p.hpcl93 with an L40S GPU" in script
    assert "exit 75" in script


def test_pihelixnovo2_reinference_uses_absolute_job_private_tempdir():
    script = Path("experiments/benchmark/reinference.sbatch").read_text()

    assert 'if [[ "$MODEL" == "PiHelixNovo2" ]]' in script
    assert 'export PIHELIXNOVO2_TMPDIR="$TMPDIR/pihelixnovo2/$SLURM_ARRAY_TASK_ID"' in script
    assert 'python - "$MODEL" "$MGF" "$OUT" "$N_SPECTRA"' in script
    assert "rows = rerun_and_replace(model, mgf, out, expected_rows)" in script
