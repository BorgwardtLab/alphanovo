import json
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
import typer
from omegaconf import OmegaConf
from typer.testing import CliRunner

from experiments.benchmark import job_steps, jobs, submit
from experiments.benchmark.registry import DEFAULT_RUNTAG, DatasetCell, ModelSpec
from experiments.benchmark.submit import (
    DATASETS_YAML,
    DEFAULT_CONCURRENCY,
    DEFAULT_CPUS,
    DEFAULT_GRES,
    DEFAULT_MEMORY_GB,
    DEFAULT_MINUTES,
    MODELS_YAML,
    _build_matrix,
    app,
)

runner = CliRunner()


def test_unknown_model_raises():
    """Test that an unknown model name raises typer.BadParameter."""
    with pytest.raises(typer.BadParameter, match="Unknown model"):
        _build_matrix(
            MODELS_YAML,
            DATASETS_YAML,
            tier=None,
            model_filter=["NonexistentModel"],
            cell_filter=None,
        )


def test_unknown_cell_raises():
    """Test that an unknown cell key raises typer.BadParameter."""
    with pytest.raises(typer.BadParameter, match="Unknown cell"):
        _build_matrix(
            MODELS_YAML,
            DATASETS_YAML,
            tier=None,
            model_filter=None,
            cell_filter=["nonexistent_cell"],
        )


def test_matrix_omits_unregistered_cells():
    with pytest.raises(typer.BadParameter, match="Unknown cell"):
        _build_matrix(
            MODELS_YAML,
            DATASETS_YAML,
            tier=None,
            model_filter=["AlphaNovo"],
            cell_filter=["nine_species", "nine_v2_maximal_deleaked"],
        )


def test_nine_species_subsets_reuse_source_inference():
    jobs = _build_matrix(
        MODELS_YAML,
        DATASETS_YAML,
        tier=None,
        model_filter=["AlphaNovo"],
        cell_filter=["nine_species", "nine_species_deleaked"],
    )

    assert jobs == ["AlphaNovo:nine_species"]


@pytest.mark.parametrize(("model", "expected_count"), [("AlphaNovo", 1), ("AdaNovo", 1), ("RNoVA", 0)])
def test_derived_workflow_runs_only_applicable_prediction_subsets(tmp_path, monkeypatch, model, expected_count):
    manifest_path = tmp_path / "manifests/nine_species_deleaked/manifest.csv"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text("species,retained\nhuman,true\n")
    subset = mock.Mock(return_value=pd.DataFrame({"species": ["human"], "status": ["complete"]}))
    monkeypatch.setattr(job_steps, "subset_prediction_cell", subset)
    command = jobs._record_command(
        "derive_subsets", [model], OmegaConf.create({"suite": str(tmp_path)}), ["python", "-m"]
    )
    result = runner.invoke(job_steps.app, command[3:])
    assert result.exit_code == 0, result.exception
    assert subset.call_count == expected_count
    if expected_count:
        arguments = subset.call_args.args
        assert arguments[0].name == model
        assert arguments[1:3] == (
            tmp_path / "predictions" / model / "nine_species",
            tmp_path / "predictions" / model / "nine_species_deleaked",
        )
        assert arguments[3]["species"].tolist() == ["human"]
        coverage = pd.read_csv(manifest_path.parent / "audits" / f"{model}.csv")
        assert coverage["status"].tolist() == ["complete"]


def test_dry_run_reports_exact_argv_and_resource_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(submit, "bench_root", lambda runtag: tmp_path)
    monkeypatch.setattr(submit, "_build_matrix", lambda *args, **kwargs: ["AlphaNovo:cell"])
    executor = mock.Mock()
    monkeypatch.setattr(submit, "submitit_executor", executor)
    result = runner.invoke(app, ["run", "--dry-run"])
    assert result.exit_code == 0, result.exception
    executor.assert_not_called()
    payload = json.loads(result.output)
    assert payload["parameters"]["cpus_per_task"] == DEFAULT_CPUS
    assert payload["parameters"]["mem_gb"] == DEFAULT_MEMORY_GB
    assert payload["parameters"]["gres"] == DEFAULT_GRES
    assert payload["parameters"]["timeout_min"] == DEFAULT_MINUTES
    assert payload["parameters"]["array_parallelism"] == DEFAULT_CONCURRENCY
    assert payload["commands"][0][-4:] == ["dispatch", "AlphaNovo:cell", "--runtag", DEFAULT_RUNTAG]


def test_submitit_array_uses_exact_resources_dependencies_and_frozen_python(tmp_path, monkeypatch, submitit_scheduler):
    monkeypatch.setattr(submit, "bench_root", lambda runtag: tmp_path)
    monkeypatch.setattr(submit, "_build_matrix", lambda *args, **kwargs: ["AlphaNovo:cell", "AlphaNovo:cell:species"])
    result = runner.invoke(
        app,
        [
            "run",
            "--cpus",
            "6",
            "--memory-gb",
            "120",
            "--gres",
            "gpu:a100:1",
            "--minutes",
            "47",
            "--concurrency",
            "2",
            "--partition",
            "gpu",
            "--job-name",
            "bench-species-a100",
            "--dependency",
            "456",
            "--dependency",
            "789",
            "--hold",
        ],
    )
    assert result.exit_code == 0, result.exception
    (script,) = submitit_scheduler.scripts
    assert "#SBATCH --array=0-1%2" in script
    assert "#SBATCH --cpus-per-task=6" in script
    assert "#SBATCH --mem=120GB" in script
    assert "#SBATCH --gres=gpu:a100:1" in script
    assert "#SBATCH --time=47" in script
    assert "#SBATCH --dependency=afterok:456:789" in script
    assert "#SBATCH --job-name=bench-species-a100" in script
    assert "#SBATCH --hold" in script
    assert "#SBATCH --no-requeue" in script
    assert str(submit.REPO_ROOT / ".venv/bin/python") in script
    assert "export PYTHONPATH=" in script


def _model(
    name: str,
    kind: str,
    *,
    checkpoint_overrides: tuple[tuple[str, str], ...] = (),
    source_root_overrides: tuple[tuple[str, str], ...] = (),
    multi_objective_cells: tuple[str, ...] = (),
) -> ModelSpec:
    return ModelSpec(
        name=name,
        kind=kind,
        tier=1,
        output_format="csv",
        score_sub=None,
        checkpoint="/model.ckpt",
        n_beams=10 if kind == "alphanovo" else None,
        prediction_method="constrained" if kind == "alphanovo" else None,
        num_return_sequences=1 if kind == "alphanovo" else None,
        batch_size=32 if kind == "alphanovo" else None,
        checkpoint_overrides=checkpoint_overrides,
        source_root_overrides=source_root_overrides,
        multi_objective_cells=multi_objective_cells,
    )


def _cell(tmp_path: Path, *, execution: str = "direct") -> DatasetCell:
    hdf = tmp_path / "hdf"
    mgf = tmp_path / "mgf"
    hdf.mkdir(exist_ok=True)
    mgf.mkdir(exist_ok=True)
    return DatasetCell(
        "cell",
        "species",
        hdf,
        mgf,
        execution=execution,
        source_cell="source" if execution == "derived" else None,
    )


def test_matrix_defaults_to_alphanovo_direct_cells(tmp_path, monkeypatch):
    direct = _cell(tmp_path)
    derived = replace(direct, key="derived", execution="derived", source_cell=direct.key)
    alpha = _model("AlphaNovo", "alphanovo")
    rival = _model("Rival", "competitor")
    monkeypatch.setattr(submit, "load_models", lambda _path: {model.name: model for model in (alpha, rival)})
    monkeypatch.setattr(submit, "load_datasets", lambda _path: {cell.key: cell for cell in (direct, derived)})
    jobs = _build_matrix(
        MODELS_YAML,
        DATASETS_YAML,
        tier=None,
        model_filter=None,
        cell_filter=None,
    )
    assert jobs == ["AlphaNovo:cell"]


@pytest.mark.parametrize("command", [["matrix"], ["run", "--dry-run"]])
def test_explicit_competitor_selection_requires_shared_runtime(tmp_path, monkeypatch, command):
    model = replace(_model("Rival", "competitor"), tier=2)
    cell = _cell(tmp_path)
    monkeypatch.setattr(submit, "load_models", lambda _path: {model.name: model})
    monkeypatch.setattr(submit, "load_datasets", lambda _path: {cell.key: cell})
    monkeypatch.setattr(submit, "bench_root", lambda _runtag: tmp_path)
    with mock.patch("experiments.benchmark.submit.submitit_executor") as executor:
        result = runner.invoke(app, [*command, "--models", "Rival", "--tier", "1"])

    assert result.exit_code != 0
    assert "shared benchmark runtime" in result.output
    executor.assert_not_called()
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize("job", ["Rival:cell", "Rival:cell:Homo_sapiens"])
def test_dispatch_rejects_competitor_before_creating_outputs(tmp_path, monkeypatch, job):
    cell = _cell(tmp_path)
    model = _model("Rival", "competitor")
    monkeypatch.setattr(submit, "load_models", lambda _path: {model.name: model})
    monkeypatch.setattr(submit, "load_datasets", lambda _path: {cell.key: cell})
    monkeypatch.setattr(submit, "bench_root", lambda _runtag: tmp_path)
    with (
        mock.patch("experiments.benchmark.submit.run_alphanovo_cell") as run_cell,
        mock.patch("experiments.benchmark.submit.run_alphanovo_species") as run_species,
    ):
        result = runner.invoke(app, ["dispatch", job])

    assert result.exit_code != 0
    assert "shared benchmark runtime" in result.output
    run_cell.assert_not_called()
    run_species.assert_not_called()
    assert not (tmp_path / "predictions").exists()


def test_dispatch_rejects_non_exact_identifier():
    result = runner.invoke(app, ["dispatch", "AlphaNovo:cell:Homo_sapiens:extra"])

    assert result.exit_code != 0
    assert "Expected model:cell or model:cell:species" in result.output


def test_dispatch_rejects_derived_cell(tmp_path):
    cell = _cell(tmp_path, execution="derived")
    model = _model("AlphaNovo", "alphanovo")
    with (
        mock.patch("experiments.benchmark.submit.load_models", return_value={model.name: model}),
        mock.patch("experiments.benchmark.submit.load_datasets", return_value={cell.key: cell}),
        mock.patch("experiments.benchmark.submit.run_alphanovo_cell") as run_alphanovo,
    ):
        result = runner.invoke(app, ["dispatch", "AlphaNovo:cell"])

    assert result.exit_code != 0
    assert "derived from" in result.output
    run_alphanovo.assert_not_called()


def test_dispatch_forwards_tracked_alphanovo_settings(tmp_path):
    cell = _cell(tmp_path)
    model = _model(
        "AlphaNovo",
        "alphanovo",
        checkpoint_overrides=(("cell", "/cell.ckpt"),),
        source_root_overrides=(("cell", "/source"),),
        multi_objective_cells=("cell",),
    )
    with (
        mock.patch("experiments.benchmark.submit.load_models", return_value={model.name: model}),
        mock.patch("experiments.benchmark.submit.load_datasets", return_value={cell.key: cell}),
        mock.patch("experiments.benchmark.submit.bench_root", return_value=tmp_path),
        mock.patch("experiments.benchmark.submit.run_alphanovo_cell") as run_alphanovo,
    ):
        result = runner.invoke(app, ["dispatch", "AlphaNovo:cell"])

    assert result.exit_code == 0
    run_alphanovo.assert_called_once_with(
        cell,
        "/cell.ckpt",
        tmp_path / "predictions" / "AlphaNovo" / "cell",
        submit=True,
        n_beams=10,
        prediction_method="constrained",
        num_return_sequences=1,
        batch_size=32,
        source_root="/source",
        multi_objective=True,
    )


def test_dispatch_forwards_tracked_alphanovo_settings_to_exact_species(tmp_path):
    cell = _cell(tmp_path)
    assert cell.hdf_dir is not None
    (cell.hdf_dir / "Homo_sapiens.hdf").touch()
    (cell.mgf_dir / "Homo_sapiens.mgf").touch()
    model = _model(
        "AlphaNovo",
        "alphanovo",
        checkpoint_overrides=(("cell", "/cell.ckpt"),),
        source_root_overrides=(("cell", "/source"),),
        multi_objective_cells=("cell",),
    )
    with (
        mock.patch("experiments.benchmark.submit.load_models", return_value={model.name: model}),
        mock.patch("experiments.benchmark.submit.load_datasets", return_value={cell.key: cell}),
        mock.patch("experiments.benchmark.submit.bench_root", return_value=tmp_path),
        mock.patch("experiments.benchmark.submit.run_alphanovo_species") as run_alphanovo,
    ):
        result = runner.invoke(app, ["dispatch", "AlphaNovo:cell:Homo_sapiens"])

    assert result.exit_code == 0
    run_alphanovo.assert_called_once_with(
        cell,
        "Homo_sapiens",
        "/cell.ckpt",
        tmp_path / "predictions" / "AlphaNovo" / "cell",
        n_beams=10,
        prediction_method="constrained",
        num_return_sequences=1,
        batch_size=32,
        source_root="/source",
        multi_objective=True,
    )
