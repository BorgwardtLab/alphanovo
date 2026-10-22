import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from alphanovo.cli.submit import load_recipe, workflow_tasks
from experiments.benchmark import job_steps
from experiments.benchmark.registry import DatasetCell

runner = CliRunner()


@pytest.mark.parametrize(
    ("workflow", "manifest_text"),
    [
        ("rescore", "ModelA benchmark\nModelB benchmark\n"),
        ("bootstrap_cache", "ModelA benchmark speciesA\nModelB benchmark speciesB\n"),
        ("bootstrap_cache_group", 'dataset,species,models\nbenchmark,"species\nA",ModelA\nbenchmark,speciesB,ModelB\n'),
    ],
)
def test_manifests_preserve_task_identity_and_selected_run(tmp_path, workflow, manifest_text):
    manifest = tmp_path / "tasks.txt"
    manifest.write_text(manifest_text)
    recipe = load_recipe(f"benchmark/{workflow}")
    recipe.options.runtag = "selected_run"
    tasks = workflow_tasks(recipe, [str(manifest)], tmp_path)
    assert [task.index for task in tasks] == [0, 1]
    for index, task in enumerate(tasks):
        if workflow == "bootstrap_cache_group":
            assert task.argv[task.argv.index(str(manifest)) + 1] == str(index)
        else:
            assert ("ModelA", "ModelB")[index] in task.argv
        assert task.argv[task.argv.index("--runtag") + 1] == "selected_run"


@pytest.mark.parametrize("fail_first", [False, True])
def test_sequential_workflows_stop_on_failure_and_forward_arguments(tmp_path, monkeypatch, fail_first):
    run = Mock(side_effect=subprocess.CalledProcessError(1, "workflow") if fail_first else None)
    monkeypatch.setattr(job_steps, "_run", run)
    monkeypatch.setattr(job_steps, "configure_logging", lambda path: None)
    result = runner.invoke(job_steps.app, ["render", str(tmp_path / "suite_test"), "--workers", "4"])
    assert (result.exit_code == 0) is not fail_first, result.exception
    calls = run.call_args_list
    assert len(calls) == (1 if fail_first else 2)
    assert calls[0].args[0] == "experiments.benchmark.figures"
    if not fail_first:
        assert calls[1].args == ("experiments.benchmark.compositing_bundle", "--runtag", "test")


@pytest.mark.parametrize(("kind", "fail_scoring"), [("alphanovo", False), ("competitor", True)])
def test_rescore_uses_native_scoring_policy_before_export(tmp_path, monkeypatch, kind, fail_scoring):
    model = SimpleNamespace(name="Model", kind=kind, alphabet_contract_for=lambda key: tmp_path / "alphabet.json")
    dataset = DatasetCell("benchmark", "test", tmp_path / "hdf", tmp_path / "mgf")
    monkeypatch.setattr(job_steps, "load_models", lambda path: {model.name: model})
    monkeypatch.setattr(job_steps, "load_datasets", lambda path: {dataset.key: dataset})
    monkeypatch.setattr(job_steps, "bench_root", lambda runtag: tmp_path)
    alphabet = object()
    monkeypatch.setattr(job_steps, "load_alphabet_contract", lambda path: alphabet)
    events = Mock()
    events.score.return_value = {"species": 2}
    if fail_scoring:
        events.score.side_effect = ValueError("scoring failed")
    scoring_function = "score_prediction_directory" if kind == "alphanovo" else "score_competitor"
    monkeypatch.setattr(job_steps, scoring_function, events.score)
    monkeypatch.setattr(job_steps.export_psm, "main", events.export)
    if fail_scoring:
        with pytest.raises(ValueError, match="scoring failed"):
            job_steps.score(model.name, dataset.key, "test", force=True, export=True)
        events.export.assert_not_called()
    else:
        job_steps.score(model.name, dataset.key, "test", force=True, export=True)
        assert [call[0] for call in events.mock_calls] == ["score", "export"]
        events.export.assert_called_once_with(model.name, dataset.key, "test")
    args, kwargs = events.score.call_args
    if kind == "alphanovo":
        assert args[1:] == (dataset.hdf_dir, alphabet)
        assert kwargs == {"reference_repair": dataset.reference_repair}
    else:
        assert args[:2] == (model, dataset)
        assert kwargs == {"force": True}


def test_precursor_ablation_consumes_configured_curated_input(tmp_path, monkeypatch):
    input_dir = tmp_path / "native"
    input_dir.mkdir()
    hdf = input_dir / "human.hdf"
    hdf.touch()
    checkpoint = tmp_path / "checkpoint.ckpt"
    checkpoint.touch()
    validate = Mock()
    execute = Mock()
    monkeypatch.setattr(job_steps, "validate_hdf", validate)
    monkeypatch.setattr(job_steps.subprocess, "run", execute)
    source = tmp_path / "source"

    job_steps.ablate("window", "human", tmp_path / "suite", source, checkpoint, input_dir)

    validate.assert_called_once_with(hdf, precursor_match_mode="window")
    assert f"inference.peak_path={hdf}" in execute.call_args.args[0]
    assert "inference.precursor_match_mode=window" in execute.call_args.args[0]
    assert execute.call_args.kwargs["cwd"] == source
    assert list(input_dir.iterdir()) == [hdf]
