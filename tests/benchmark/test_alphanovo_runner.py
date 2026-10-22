import os
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import pandas as pd
import pytest
from omegaconf import OmegaConf

from alphanovo.utils.data import Results
from experiments.benchmark.models.alphanovo_runner import (
    _build_alphanovo_cmd,
    _run_native,
    run_alphanovo_cell,
    species_hdf_paths,
)
from experiments.benchmark.registry import DatasetCell, load_datasets, load_models
from experiments.benchmark.run_alphanovo import main


def test_benchmark_entrypoint_saves_predictions_without_native_metrics(tmp_path, monkeypatch):
    input_hdf = _acquisition_hdf(tmp_path / "human.hdf")
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.touch()
    output = tmp_path / "predictions"
    config = OmegaConf.create(
        {
            "inference": {
                "model": {"checkpoint": str(checkpoint)},
                "species_data_root": str(input_hdf),
                "compute_metrics": False,
                "results": {"path": str(output), "filename": "cell_alphanovo.csv"},
            }
        }
    )

    def evaluate(paths, *, name):
        assert paths == [input_hdf]
        return Results(metrics=None, predictions=pd.DataFrame({"spec_idx": [17], "prediction": ["PEPTIDE"]}), name=name)

    monkeypatch.setattr(
        "experiments.benchmark.run_alphanovo.ModelController", lambda _config: SimpleNamespace(evaluate=evaluate)
    )
    main.__wrapped__(config)

    predictions = pd.read_csv(output / "human" / "human_predictions.csv")
    assert predictions["spec_idx"].tolist() == [17]
    assert not (output / "human" / "human_metrics.csv").exists()
    assert pd.read_csv(output / "cell_alphanovo.csv")["name"].tolist() == ["human"]


def test_species_hdf_paths_lists_hdfs(tmp_path):
    d = tmp_path / "hdf"
    d.mkdir()
    (d / "Homo_sapiens.hdf").touch()
    (d / "Mus_musculus.hdf").touch()
    cell = DatasetCell("c", "nine", d, tmp_path / "mgf", inference_hdf_dir=d)
    paths = species_hdf_paths(cell)
    assert set(paths) == {"Homo_sapiens", "Mus_musculus"}
    assert paths["Homo_sapiens"].suffix == ".hdf"


def test_species_hdf_paths_requires_hdf_dir():
    cell = DatasetCell("c", "nine", None, Path("/x"))
    with pytest.raises(ValueError, match="no hdf_dir"):
        species_hdf_paths(cell)


@pytest.mark.parametrize(
    ("cell_key", "expected_mode"),
    [("five_deleaked", "window"), ("ptm_holdout", "window"), ("nine_species", "window")],
)
def test_run_alphanovo_cell_command_uses_canonical_runner(tmp_path, cell_key, expected_mode):
    cell = load_datasets(Path("experiments/benchmark/config/datasets.yaml"))[cell_key]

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
        multi_objective=False,
    )

    assert cmd == [
        "experiments/benchmark/model_runners/alphanovo/run.sh",
        str(cell.inference_hdf_dir),
        str(tmp_path / "out"),
        cell_key,
        "/fake/checkpoint.ckpt",
        "10",
        "1",
        "constrained",
        "32",
        "false",
        "-",
        expected_mode,
    ]


def _fake_uv(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'if [[ "${5:-}" == "experiments.benchmark.curated_inputs" ]]; then\n'
        '  printf \'%s\\n\' "$@" > "$ARGS_LOG.validate"\n'
        "  shift 3\n"
        f'  exec {shlex.quote(sys.executable)} "$@"\n'
        "fi\n"
        'printf \'%s\\n\' "$@" > "$ARGS_LOG"\n'
    )
    fake_uv.chmod(0o755)
    fake_git = bin_dir / "git"
    fake_git.write_text("#!/usr/bin/env bash\necho 'Git must not be required for inference' >&2\nexit 99\n")
    fake_git.chmod(0o755)
    return bin_dir, tmp_path / "args.txt"


def _acquisition_hdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for name, values in {
            "precursor_mz": [500.2],
            "precursor_mz_observed": [500.2],
            "charge": [2],
            "charge_observed": [2],
            "isolation_window_target_mz": [500.2],
            "isolation_window_lower_offset": [0.5],
            "isolation_window_upper_offset": [0.75],
            "rt": [10.0],
            "rt_norm": [1.0],
            "spec_idx": [17],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [1],
            "nAA": [0],
            "sequence": [b""],
            "mods": [b""],
            "mod_sites": [b""],
        }.items():
            group[name] = values
        fragments = handle.create_group("library/fragment_df")
        fragments["mz"] = [150.0]
        fragments["intensity"] = [10.0]
    return path


def test_alphanovo_runner_forwards_legacy_hydra_overrides(tmp_path):
    bin_dir, args_log = _fake_uv(tmp_path)
    runner = Path("experiments/benchmark/model_runners/alphanovo/run.sh").resolve()
    input_hdf = _acquisition_hdf(tmp_path / "hdf" / "human.hdf")
    output = tmp_path / "out"

    subprocess.run(  # noqa: S603
        [
            str(runner),
            str(input_hdf.parent),
            str(output),
            "cell",
            "/model.ckpt",
            "10",
            "1",
            "constrained",
            "32",
            "false",
            "-",
            "ppm",
        ],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "ARGS_LOG": str(args_log)},
        check=True,
    )

    assert args_log.read_text().splitlines() == [
        "run",
        "--no-sync",
        "python",
        "-m",
        "experiments.benchmark.run_alphanovo",
        "inference=benchmark_suite",
        f"hydra.run.dir={output}.hydra/cell",
        "inference.model.checkpoint=/model.ckpt",
        f"inference.species_data_root={input_hdf.parent}",
        f"inference.results.path={output}",
        "inference.results.filename=cell_alphanovo.csv",
        "inference.precursor_match_mode=ppm",
        "inference.compute_metrics=false",
        "model.n_beams=10",
        "model.num_return_sequences=1",
        "model.prediction_method=constrained",
        "logs.wandb.enable=false",
        "logs.comet.enable=false",
        "data.dataset_type=in_memory",
        "preprocessing.min_sequence_coverage=0",
        "training.multi_objective.enabled=false",
        "training.multi_objective.fragment_annotation.enabled=false",
        "training.multi_objective.composition.enabled=false",
        "loaders.val_batch_size=32",
    ]
    validation_args = Path(f"{args_log}.validate").read_text().splitlines()
    assert validation_args[-3:] == [str(input_hdf.parent), "--precursor-match-mode", "ppm"]
    assert not Path(f"{output}.inputs").exists()
    with h5py.File(input_hdf, "r") as original:
        assert original["library/precursor_df/sequence"].asstr()[:].tolist() == [""]


def test_alphanovo_runner_places_legacy_hydra_metadata_beside_prediction_cell(tmp_path):
    bin_dir, args_log = _fake_uv(tmp_path)
    output_dir = tmp_path / "out"
    input_hdf = _acquisition_hdf(tmp_path / "human.hdf")
    runner = Path("experiments/benchmark/model_runners/alphanovo/run.sh").resolve()

    subprocess.run(  # noqa: S603
        [
            str(runner),
            str(input_hdf),
            f"{output_dir}/",
            "cell",
            "/model.ckpt",
            "10",
            "1",
            "constrained",
            "32",
            "false",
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
    _acquisition_hdf(hdf_path)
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
            "window",
        ],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ARGS_LOG": str(args_log),
        },
        check=True,
    )

    args = args_log.read_text().splitlines()
    assert f"hydra.run.dir={output_dir}.hydra/Homo_sapiens" in args
    assert not any(arg.startswith(f"hydra.run.dir={output_dir}/") for arg in args)
    assert f"inference.peak_path={hdf_path}" in args
    assert not Path(f"{output_dir}.inputs").exists()
    assert "inference.compute_metrics=false" in args
    assert "preprocessing.min_sequence_coverage=0" in args


def test_build_alphanovo_cmd_uses_passed_decoding(tmp_path):
    """The AlphaNovo-at-default row (greedy, beam=1) is emitted verbatim (H4)."""
    d = tmp_path / "hdf"
    d.mkdir()
    cell = DatasetCell("c", "nine", d, tmp_path / "mgf", inference_hdf_dir=d)
    cmd = _build_alphanovo_cmd(
        cell,
        "/ck.ckpt",
        tmp_path / "out",
        n_beams=1,
        prediction_method="greedy",
        num_return_sequences=1,
        batch_size=32,
        source_root=None,
        multi_objective=False,
    )
    assert cmd[5:8] == ["1", "1", "greedy"]


def test_build_alphanovo_cmd_rejects_unknown_prediction_method(tmp_path):
    """An unknown/missing decoding method fails loudly rather than silently defaulting (M1)."""
    d = tmp_path / "hdf"
    d.mkdir()
    cell = DatasetCell("c", "nine", d, tmp_path / "mgf", inference_hdf_dir=d)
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
            multi_objective=False,
        )


def _make_aligned_cell(tmp_path: Path, hdf_stems: list[str], mgf_stems: list[str]) -> DatasetCell:
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    for stem in hdf_stems:
        _acquisition_hdf(hdf_dir / f"{stem}.hdf")
    for stem in mgf_stems:
        (mgf_dir / f"{stem}.mgf").write_text("BEGIN IONS\nEND IONS\n")
    return DatasetCell("c", "nine", hdf_dir, mgf_dir, inference_hdf_dir=hdf_dir)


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
    kwargs = {
        "submit": True,
        "n_beams": 1,
        "prediction_method": "greedy",
        "num_return_sequences": 1,
        "batch_size": 32,
        "source_root": None,
        "multi_objective": False,
    }

    if outcome == "failed":
        with pytest.raises(subprocess.CalledProcessError) as failure:
            run_alphanovo_cell(cell, "/model.ckpt", output_dir, **kwargs)
        assert failure.value.returncode == 7
        assert not prediction.exists()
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


def test_existing_alphanovo_predictions_cannot_satisfy_new_completion(tmp_path, monkeypatch):
    cell = _make_aligned_cell(tmp_path, hdf_stems=["human"], mgf_stems=["human"])
    output = tmp_path / "out"
    prediction = output / "human" / "human_predictions.csv"
    prediction.parent.mkdir(parents=True)
    prediction.write_text("prediction\nOLD\n")
    executed = tmp_path / "executed"
    runner = tmp_path / "native-runner"
    runner.write_text(f"#!/usr/bin/env bash\ntouch '{executed}'\n")
    runner.chmod(0o755)
    monkeypatch.setattr("experiments.benchmark.models.alphanovo_runner.ALPHANOVO_RUNNER", runner)

    with pytest.raises(FileExistsError, match="fresh AlphaNovo prediction path"):
        run_alphanovo_cell(
            cell,
            "/model.ckpt",
            output,
            submit=True,
            n_beams=1,
            prediction_method="greedy",
            num_return_sequences=1,
            batch_size=32,
            source_root=None,
            multi_objective=False,
        )

    assert not executed.exists()
    assert prediction.read_text() == "prediction\nOLD\n"


def test_window_inference_refuses_missing_metadata_before_running_native_code(tmp_path, monkeypatch):
    cell = _make_aligned_cell(tmp_path, hdf_stems=["human"], mgf_stems=["human"])
    cell = DatasetCell(
        cell.key,
        cell.species_set,
        cell.hdf_dir,
        cell.mgf_dir,
        precursor_match_mode="window",
        inference_hdf_dir=cell.inference_hdf_dir,
    )
    with h5py.File(cell.hdf_dir / "human.hdf", "r+") as handle:
        del handle["library/precursor_df/isolation_window_target_mz"]
    monkeypatch.setattr(
        "experiments.benchmark.models.alphanovo_runner.subprocess.run",
        lambda *args, **kwargs: pytest.fail("native inference ran before acquisition metadata validation"),
    )

    with pytest.raises(ValueError, match="missing acquisition isolation-window fields"):
        run_alphanovo_cell(
            cell,
            "/model.ckpt",
            tmp_path / "output",
            submit=True,
            n_beams=10,
            prediction_method="constrained",
            num_return_sequences=1,
            batch_size=32,
            source_root=None,
            multi_objective=False,
        )


def test_direct_alphanovo_shell_refuses_historical_output_before_inference(tmp_path):
    bin_dir, args_log = _fake_uv(tmp_path)
    hdf = _acquisition_hdf(tmp_path / "human.hdf")
    output = tmp_path / "out"
    prediction = output / "human" / "human_predictions.csv"
    prediction.parent.mkdir(parents=True)
    prediction.write_text("prediction\nOLD\n")
    runner = Path("experiments/benchmark/model_runners/alphanovo/run.sh").resolve()

    result = subprocess.run(  # noqa: S603 - fixed repository runner with temporary test inputs
        [str(runner), str(hdf), str(output), "cell", "/model.ckpt", "1", "1", "greedy", "32", "false", "-", "ppm"],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "ARGS_LOG": str(args_log)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 73
    assert "fresh AlphaNovo prediction path" in result.stderr
    assert not Path(f"{output}.inputs").exists()
    assert not args_log.exists()
    assert prediction.read_text() == "prediction\nOLD\n"


@pytest.mark.parametrize("native_stems", [["human"], ["human", "mouse", "yeast"]])
def test_native_input_files_cover_exact_reference_population_before_execution(tmp_path, monkeypatch, native_stems):
    cell = _make_aligned_cell(tmp_path, hdf_stems=["human", "mouse"], mgf_stems=["human", "mouse"])
    native_root = tmp_path / "native"
    for stem in native_stems:
        _acquisition_hdf(native_root / f"{stem}.hdf")
    cell = replace(cell, inference_hdf_dir=native_root)
    monkeypatch.setattr(
        "experiments.benchmark.models.alphanovo_runner.subprocess.run",
        lambda *args, **kwargs: pytest.fail("native inference ran with a different spectrum population"),
    )
    with pytest.raises(ValueError, match="reference HDF filenames differ"):
        _run_native(cell, tmp_path / "predictions", ["unused"])
