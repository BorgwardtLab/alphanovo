"""Verify workflow preparation, literal commands and CLI validation."""

import json
import sys

import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from alphanovo.cli import submit
from alphanovo.cli.submit import SlurmCommand


@pytest.fixture
def workflow_config(tmp_path, monkeypatch):
    config = tmp_path / "config"
    experiments = tmp_path / "experiments"
    launchers = config / "submitit"
    experiments.mkdir()
    launchers.mkdir(parents=True)
    (launchers / "test.yaml").write_text(
        "slurm_partition: cpu\ncpus_per_task: 2\nmem_gb: 8\nnodes: 1\ntasks_per_node: 1\n"
        "slurm_array_parallelism: 4\nslurm_additional_parameters:\n  requeue: true\n  nice: 10000\n"
    )
    monkeypatch.setattr(submit, "CONFIG", config)
    monkeypatch.setattr(submit, "EXPERIMENTS", experiments)
    monkeypatch.setattr(submit, "ROOT", tmp_path)

    def write(name, recipe):
        path = experiments / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(recipe), path)

    return write


@pytest.mark.parametrize("name", ["../outside", "family/../../outside"])
def test_recipe_rejects_paths_outside_experiments(workflow_config, tmp_path, name):
    (tmp_path / "outside.yaml").write_text("launcher: test\ncommand: [python, script.py]\n")

    with pytest.raises(ValueError, match="experiments"):
        submit.load_recipe(name)


def test_conflicting_gpu_requests_fail_before_submission(workflow_config, tmp_path):
    recipe = OmegaConf.create(
        {
            "launcher": "test",
            "resources": {
                "gpus_per_node": 1,
                "slurm_additional_parameters": {"gres": "gpu:h200:2"},
            },
        }
    )
    with pytest.raises(ValueError, match="conflicting GPU counts"):
        submit.workflow_resources(recipe, "gpu-job", tmp_path)


def test_cli_dry_run_does_not_construct_an_executor(workflow_config, monkeypatch):
    workflow_config("job", {"launcher": "test", "command": ["python", "script.py"]})
    monkeypatch.setattr(submit.submitit, "AutoExecutor", lambda *args, **kwargs: pytest.fail("dry run submitted a job"))

    result = CliRunner().invoke(
        submit.app,
        [
            "job",
            "--override",
            "resources.mem_gb=32",
            "--dependency",
            "789_2",
            "--dependency-type",
            "afterany",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.exception
    payload = json.loads(result.output)
    assert payload["resources"]["mem_gb"] == 32
    assert payload["resources"]["slurm_dependency"] == "afterany:789_2"
    assert payload["resources"]["slurm_additional_parameters"]["no-requeue"] is True
    assert "requeue" not in payload["resources"]["slurm_additional_parameters"]
    assert payload["tasks"][0]["argv"] == [sys.executable, "script.py"]


@pytest.mark.parametrize(("array", "argument"), [(False, ""), (True, "literal argument with spaces and $(text)")])
def test_literal_command_runs_in_selected_source_with_explicit_task_mapping(tmp_path, monkeypatch, array, argument):
    monkeypatch.setenv("SLURM_JOB_ID", "456")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/wrong/environment")
    index = 3 if array else 0
    if array:
        monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "123")
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    else:
        monkeypatch.delenv("SLURM_ARRAY_JOB_ID", raising=False)
        monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    code = "import json,os,sys; from pathlib import Path; Path('result.json').write_text(json.dumps({'cwd':os.getcwd(),'environment':dict(os.environ),'argument':sys.argv[1]}))"

    SlurmCommand([sys.executable, "-c", code, argument], tmp_path, index)()

    result = json.loads((tmp_path / "result.json").read_text())
    assert result["cwd"] == str(tmp_path)
    assert result["environment"]["SLURM_ARRAY_JOB_ID"] == ("123" if array else "456")
    assert result["environment"]["SLURM_ARRAY_TASK_ID"] == str(index)
    assert result["environment"]["PYTHONPATH"] == str(tmp_path)
    assert "UV_PROJECT_ENVIRONMENT" not in result["environment"]
    assert result["argument"] == argument


def test_wrong_array_index_never_runs_command(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "5")
    with pytest.raises(ValueError, match="index"):
        SlurmCommand([sys.executable, "-c", "raise RuntimeError('must not execute')"], tmp_path, 0)()


@pytest.mark.parametrize("arguments", [["--dependency", "12;3"], ["--dependency-type", "afterfail"]])
def test_cli_rejects_invalid_dependencies_before_submission(workflow_config, arguments):
    workflow_config("job", {"launcher": "test", "command": ["python", "script.py"]})

    result = CliRunner().invoke(submit.app, ["job", *arguments, "--dry-run"])

    assert result.exit_code == 2
