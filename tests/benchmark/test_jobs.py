import os
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from typer.testing import CliRunner

from alphanovo.cli.submit import load_recipe, workflow_tasks
from experiments.benchmark import job_steps, jobs
from experiments.benchmark.registry import DatasetCell

runner = CliRunner()


@pytest.fixture
def audit_sources(tmp_path):
    roots = []
    for version, counts in (("before", (1, 1, 1)), ("after", (2, 1, 2))):
        root = tmp_path / version
        config = root / "experiments/benchmark/config"
        config.mkdir(parents=True)
        datasets = {}
        for benchmark, count in zip(jobs.CELLS, counts, strict=True):
            mgfs = root / benchmark
            mgfs.mkdir()
            for index in range(count):
                (mgfs / f"species_{index}.mgf").touch()
            datasets[benchmark] = {"species_set": "test", "hdf_dir": None, "mgf_dir": str(mgfs)}
        (config / "datasets.yaml").write_text(yaml.safe_dump({"root": str(root), "cells": datasets}))
        roots.append(root)
    return roots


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


@pytest.mark.parametrize(("workflow", "count"), [("audit_scoring", 3), ("audit_tokenization", 5)])
def test_audit_tasks_use_worker_source_inventory(tmp_path, audit_sources, workflow, count):
    args = [*map(str, audit_sources), str(tmp_path / "results")]
    tasks = workflow_tasks(load_recipe(f"benchmark/{workflow}"), args, tmp_path)
    assert [task.index for task in tasks] == list(range(count))
    subcommand = "evaluate-species" if workflow == "audit_scoring" else "run-species"
    assert [task.argv[task.argv.index(subcommand) + 1] for task in tasks] == list(map(str, range(count)))


def test_scoring_audit_imports_requested_frozen_source_before_current_checkout(tmp_path, audit_sources):
    frozen = audit_sources[0]
    (frozen / "source_probe.py").write_text("SOURCE = 'frozen'\n")
    (tmp_path / "source_probe.py").write_text("raise RuntimeError('current checkout must not win')\n")
    script = tmp_path / "experiments/benchmark/audit_scoring.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        "from pathlib import Path\nfrom source_probe import SOURCE\nPath('received.txt').write_text(SOURCE)\n"
    )
    args = [*map(str, audit_sources), str(tmp_path / "output")]
    task = workflow_tasks(load_recipe("benchmark/audit_scoring"), args, tmp_path)[0]
    subprocess.run(  # noqa: S603 - Executes the generated command against local test fixtures.
        task.argv, cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path)}, check=True
    )
    assert (tmp_path / "received.txt").read_text() == "frozen"


@pytest.mark.parametrize(("workflow", "fail_first"), [("build-ptm", False), ("render", False), ("render", True)])
def test_sequential_workflows_stop_on_failure_and_forward_arguments(tmp_path, monkeypatch, workflow, fail_first):
    run = Mock(side_effect=subprocess.CalledProcessError(1, "workflow") if fail_first else None)
    monkeypatch.setattr(job_steps, "_run", run)
    monkeypatch.setattr(job_steps, "configure_logging", lambda path: None)
    if workflow == "build-ptm":
        arguments = [workflow, str(tmp_path / "source"), str(tmp_path / "output"), "--cap", "17", "--seed", "23"]
    else:
        arguments = [workflow, str(tmp_path / "suite_test"), "--workers", "4"]
    result = runner.invoke(job_steps.app, arguments)
    assert (result.exit_code == 0) is not fail_first, result.exception
    calls = run.call_args_list
    assert len(calls) == (1 if fail_first else 2)
    if workflow == "build-ptm":
        assert calls[0].args[-4:] == ("--cap", "17", "--seed", "23")
        assert calls[1].args[1:] == ("verify", str(tmp_path / "output"))
    else:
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
