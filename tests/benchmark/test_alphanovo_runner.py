import os
import subprocess
from pathlib import Path

import pytest

from experiments.benchmark.models.alphanovo_runner import _build_alphanovo_cmd, run_alphanovo_cell, species_hdf_paths
from experiments.benchmark.registry import DatasetCell, load_models


def test_species_hdf_paths_lists_hdfs(tmp_path):
    d = tmp_path / "hdf"
    d.mkdir()
    (d / "Homo_sapiens.hdf").touch()
    (d / "Mus_musculus.hdf").touch()
    cell = DatasetCell("c", "nine", d, tmp_path / "mgf")
    paths = species_hdf_paths(cell)
    assert set(paths) == {"Homo_sapiens", "Mus_musculus"}
    assert paths["Homo_sapiens"].suffix == ".hdf"


def test_species_hdf_paths_requires_hdf_dir():
    cell = DatasetCell("c", "nine", None, Path("/x"))
    with pytest.raises(ValueError, match="no hdf_dir"):
        species_hdf_paths(cell)


def test_run_alphanovo_cell_command_uses_canonical_runner(tmp_path):
    d = tmp_path / "hdf"
    d.mkdir()
    cell = DatasetCell("c", "nine", d, tmp_path / "mgf")

    model = load_models(Path("experiments/benchmark/config/models.yaml"))["AlphaNovo"]
    assert model.n_beams is not None
    assert model.prediction_method is not None
    assert model.num_return_sequences is not None
    assert model.batch_size is not None
    cmd = _build_alphanovo_cmd(
        cell,
        "/fake/checkpoint.ckpt",
        tmp_path / "out",
        n_beams=model.n_beams,
        prediction_method=model.prediction_method,
        num_return_sequences=model.num_return_sequences,
        batch_size=model.batch_size,
        source_root=None,
        source_revision=None,
        multi_objective=False,
    )

    assert cmd == [
        "experiments/benchmark/model_runners/alphanovo/run.sh",
        str(d),
        str(tmp_path / "out"),
        "c",
        "/fake/checkpoint.ckpt",
        "10",
        "1",
        "constrained",
        "32",
        "false",
        "-",
        "-",
        "ppm",
    ]


def _fake_uv(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_uv = bin_dir / "uv"
    fake_uv.write_text('#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$ARGS_LOG"\n')
    fake_uv.chmod(0o755)
    fake_git = bin_dir / "git"
    fake_git.write_text(
        '#!/usr/bin/env bash\nif [[ "$3" == "rev-parse" ]]; then printf \'%s\\n\' "$SOURCE_REVISION"; fi\n'
    )
    fake_git.chmod(0o755)
    return bin_dir, tmp_path / "args.txt"


def test_alphanovo_runner_forwards_legacy_hydra_overrides(tmp_path):
    bin_dir, args_log = _fake_uv(tmp_path)
    runner = Path("experiments/benchmark/model_runners/alphanovo/run.sh").resolve()

    subprocess.run(  # noqa: S603
        [str(runner), "/hdf", "/out", "cell", "/model.ckpt", "10", "1", "constrained", "32", "false", "-", "-", "ppm"],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "ARGS_LOG": str(args_log)},
        check=True,
    )

    assert args_log.read_text().splitlines() == [
        "run",
        "python",
        "-m",
        "experiments.benchmark.run_alphanovo",
        "inference=benchmark_suite",
        "hydra.run.dir=/out.hydra/cell",
        "inference.model.checkpoint=/model.ckpt",
        "inference.species_data_root=/hdf",
        "inference.results.path=/out",
        "inference.results.filename=cell_alphanovo.csv",
        "inference.precursor_match_mode=ppm",
        "model.n_beams=10",
        "model.num_return_sequences=1",
        "model.prediction_method=constrained",
        "logs.wandb.enable=false",
        "logs.comet.enable=false",
        "data.dataset_type=in_memory",
        "training.multi_objective.enabled=false",
        "training.multi_objective.fragment_annotation.enabled=false",
        "training.multi_objective.composition.enabled=false",
        "loaders.val_batch_size=32",
    ]


def test_alphanovo_runner_places_legacy_hydra_metadata_beside_prediction_cell(tmp_path):
    bin_dir, args_log = _fake_uv(tmp_path)
    output_dir = tmp_path / "out"
    runner = Path("experiments/benchmark/model_runners/alphanovo/run.sh").resolve()

    subprocess.run(  # noqa: S603
        [
            str(runner),
            "/hdf",
            f"{output_dir}/",
            "cell",
            "/model.ckpt",
            "10",
            "1",
            "constrained",
            "32",
            "false",
            "-",
            "-",
            "ppm",
        ],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "ARGS_LOG": str(args_log)},
        check=True,
    )

    args = args_log.read_text().splitlines()
    assert f"hydra.run.dir={output_dir}.hydra/cell" in args
    assert not any(arg.startswith(f"hydra.run.dir={output_dir}/") for arg in args)


def test_alphanovo_runner_places_source_hydra_metadata_beside_prediction_cell(tmp_path):
    bin_dir, args_log = _fake_uv(tmp_path)
    source_root = tmp_path / "data_bootstrapping"
    (source_root / "scripts").mkdir(parents=True)
    (source_root / "scripts" / "inference.py").touch()
    hdf_path = tmp_path / "Homo_sapiens.hdf"
    hdf_path.touch()
    output_dir = tmp_path / "out"
    runner = Path("experiments/benchmark/model_runners/alphanovo/run.sh").resolve()

    subprocess.run(  # noqa: S603
        [
            str(runner),
            str(hdf_path),
            str(output_dir),
            "cell",
            "/model.ckpt",
            "10",
            "1",
            "constrained",
            "32",
            "true",
            str(source_root),
            "a" * 40,
            "window",
        ],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ARGS_LOG": str(args_log),
            "SOURCE_REVISION": "a" * 40,
        },
        check=True,
    )

    args = args_log.read_text().splitlines()
    assert f"hydra.run.dir={output_dir}.hydra/Homo_sapiens" in args
    assert not any(arg.startswith(f"hydra.run.dir={output_dir}/") for arg in args)


def test_build_alphanovo_cmd_uses_passed_decoding(tmp_path):
    """The AlphaNovo-at-default row (greedy, beam=1) is emitted verbatim (H4)."""
    d = tmp_path / "hdf"
    d.mkdir()
    cell = DatasetCell("c", "nine", d, tmp_path / "mgf")
    cmd = _build_alphanovo_cmd(
        cell,
        "/ck.ckpt",
        tmp_path / "out",
        n_beams=1,
        prediction_method="greedy",
        num_return_sequences=1,
        batch_size=32,
        source_root=None,
        source_revision=None,
        multi_objective=False,
    )
    assert cmd[5:8] == ["1", "1", "greedy"]


def test_build_alphanovo_cmd_rejects_unknown_prediction_method(tmp_path):
    """An unknown/missing decoding method fails loudly rather than silently defaulting (M1)."""
    d = tmp_path / "hdf"
    d.mkdir()
    cell = DatasetCell("c", "nine", d, tmp_path / "mgf")
    with pytest.raises(ValueError, match="prediction_method"):
        _build_alphanovo_cmd(
            cell,
            "/ck.ckpt",
            tmp_path / "out",
            n_beams=10,
            prediction_method="bogus",
            num_return_sequences=1,
            batch_size=32,
            source_root=None,
            source_revision=None,
            multi_objective=False,
        )


def _make_aligned_cell(tmp_path: Path, hdf_stems: list[str], mgf_stems: list[str]) -> DatasetCell:
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    for stem in hdf_stems:
        (hdf_dir / f"{stem}.hdf").touch()
    for stem in mgf_stems:
        (mgf_dir / f"{stem}.mgf").write_text("BEGIN IONS\nEND IONS\n")
    return DatasetCell("c", "nine", hdf_dir, mgf_dir)


def test_run_alphanovo_cell_raises_on_species_mismatch(tmp_path):
    """run_alphanovo_cell raises ValueError on HDF/MGF species mismatch before inference."""
    cell = _make_aligned_cell(
        tmp_path,
        hdf_stems=["Homo_sapiens", "Saccharomyces_cerevisiae"],
        mgf_stems=["Homo_sapiens", "Mus_musculus"],
    )
    with pytest.raises(ValueError, match="species mismatch"):
        run_alphanovo_cell(
            cell,
            "/fake/checkpoint.ckpt",
            tmp_path / "out",
            submit=False,
            n_beams=10,
            prediction_method="constrained",
            num_return_sequences=1,
            batch_size=32,
            source_root=None,
            source_revision=None,
            multi_objective=False,
        )


def test_run_alphanovo_cell_no_raise_on_matching_species(tmp_path):
    """run_alphanovo_cell does not raise when HDF and MGF species sets match."""
    cell = _make_aligned_cell(
        tmp_path,
        hdf_stems=["Homo_sapiens", "Mus_musculus"],
        mgf_stems=["Homo_sapiens", "Mus_musculus"],
    )
    result = run_alphanovo_cell(
        cell,
        "/fake/checkpoint.ckpt",
        tmp_path / "out",
        submit=False,
        n_beams=10,
        prediction_method="constrained",
        num_return_sequences=1,
        batch_size=32,
        source_root=None,
        source_revision=None,
        multi_objective=False,
    )
    assert result == tmp_path / "out" / "c_alphanovo.csv"


@pytest.mark.parametrize("outcome", ["complete", "failed", "missing", "empty"])
def test_run_alphanovo_cell_requires_native_success_and_predictions(tmp_path, monkeypatch, outcome):
    cell = _make_aligned_cell(tmp_path, hdf_stems=["human"], mgf_stems=["human"])
    output_dir = tmp_path / "out"
    prediction = output_dir / "human" / "human_predictions.csv"
    runner = tmp_path / "native-runner"
    bodies = {
        "complete": 'mkdir -p "$2/human"\nprintf "prediction\\nPEPTIDE\\n" > "$2/human/human_predictions.csv"\n',
        "failed": "exit 7\n",
        "missing": "exit 0\n",
        "empty": 'mkdir -p "$2/human"\ntouch "$2/human/human_predictions.csv"\n',
    }
    runner.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + bodies[outcome])
    runner.chmod(0o755)
    monkeypatch.setattr("experiments.benchmark.models.alphanovo_runner.ALPHANOVO_RUNNER", runner)
    if outcome == "failed":
        prediction.parent.mkdir(parents=True)
        prediction.write_text("prediction\nOLD\n")
    kwargs = {
        "submit": True,
        "n_beams": 1,
        "prediction_method": "greedy",
        "num_return_sequences": 1,
        "batch_size": 32,
        "source_root": None,
        "source_revision": None,
        "multi_objective": False,
    }

    if outcome == "failed":
        with pytest.raises(subprocess.CalledProcessError) as failure:
            run_alphanovo_cell(cell, "/model.ckpt", output_dir, **kwargs)
        assert failure.value.returncode == 7
        assert prediction.read_text() == "prediction\nOLD\n"
    elif outcome in {"missing", "empty"}:
        with pytest.raises(ValueError, match="nonempty prediction file"):
            run_alphanovo_cell(cell, "/model.ckpt", output_dir, **kwargs)
    else:
        run_alphanovo_cell(cell, "/model.ckpt", output_dir, **kwargs)
        assert prediction.read_text() == "prediction\nPEPTIDE\n"
        assert sorted(path.relative_to(output_dir) for path in output_dir.rglob("*")) == [
            Path("human"),
            Path("human/human_predictions.csv"),
        ]
