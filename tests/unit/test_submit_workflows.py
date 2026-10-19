"""Verify workflow recipes through real Submitit scripts without scheduling jobs."""

import json
import sys

import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from alphanovo.cli import submit
from alphanovo.utils.submitit import SlurmCommand


@pytest.fixture
def workflow_config(tmp_path, monkeypatch):
    config = tmp_path / "config"
    jobs = config / "jobs"
    launchers = config / "hydra/launcher"
    jobs.mkdir(parents=True)
    launchers.mkdir(parents=True)
    (launchers / "test.yaml").write_text(
        "# @package hydra.launcher\n"
        "_target_: hydra_plugins.hydra_submitit_launcher.submitit_launcher.SlurmLauncher\n"
        "partition: cpu\ncpus_per_task: 2\nmem_gb: 8\nnodes: 1\ntasks_per_node: 1\n"
        "max_num_timeout: 3\nadditional_parameters:\n  requeue: true\n  nice: 10000\n"
    )
    monkeypatch.setattr(submit, "CONFIG", config)
    monkeypatch.setattr(submit, "ROOT", tmp_path)

    def write(name, recipe):
        path = jobs / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(recipe), path)

    return write


def test_recipe_inheritance_combines_shared_settings_and_task_overrides(workflow_config):
    workflow_config(
        "base",
        {
            "launcher": "test",
            "command": ["python", "base.py"],
            "resources": {"mem_gb": 16},
            "environment": {"SHARED": "yes", "SELECTED": "base"},
        },
    )
    workflow_config(
        "family/task",
        {
            "extends": "base",
            "command": ["python", "task.py"],
            "resources": {"cpus_per_task": 6},
            "environment": {"SELECTED": "task"},
        },
    )

    recipe = submit.load_recipe("family/task")

    assert recipe.resources == {"mem_gb": 16, "cpus_per_task": 6}
    assert recipe.environment == {"SHARED": "yes", "SELECTED": "task"}
    assert recipe.command == ["python", "task.py"]


def test_recipe_inheritance_rejects_a_cycle(workflow_config):
    workflow_config("first", {"extends": "second"})
    workflow_config("second", {"extends": "first"})

    with pytest.raises(ValueError, match="Cyclic"):
        submit.load_recipe("first")


def test_conflicting_gpu_requests_fail_before_submission(workflow_config, tmp_path):
    recipe = OmegaConf.create(
        {
            "launcher": "test",
            "resources": {
                "gpus_per_node": 1,
                "additional_parameters": {"gres": "gpu:h200:2"},
            },
        }
    )
    with pytest.raises(ValueError, match="conflicting GPU counts"):
        submit.workflow_launcher(recipe, "gpu-job", tmp_path)


@pytest.mark.parametrize(("count", "condition"), [(1, "afterok"), (3, "afterany")])
def test_submitit_singletons_and_arrays(workflow_config, tmp_path, monkeypatch, submitit_scheduler, count, condition):
    recipe = {
        "launcher": "test",
        "resources": {
            "array_parallelism": 2,
            "cpus_per_task": 6,
            "mem_gb": 24,
            "timeout_min": 17,
            "additional_parameters": {"nice": None, "hold": True},
        },
    }
    if count == 1:
        recipe["command"] = ["python", "script.py"]
    else:
        recipe.update(factory="task.factory", options={"count": count})
        monkeypatch.setattr(
            submit,
            "get_method",
            lambda name: (
                lambda options, args, cwd: [
                    SlurmCommand([sys.executable, "-c", "pass"], cwd, index) for index in range(options.count)
                ]
            ),
        )
    workflow_config("job", recipe)

    result = CliRunner().invoke(
        submit.app,
        ["job", "--dependency", "789_2", "--dependency-type", condition],
    )

    assert result.exit_code == 0, result.exception
    (script,) = submitit_scheduler.scripts
    for flag in (
        "--cpus-per-task=6",
        "--mem=24GB",
        "--time=17",
        f"--dependency={condition}:789_2",
        f"--chdir={tmp_path}",
        "--no-requeue",
        "--hold",
    ):
        assert f"#SBATCH {flag}" in script
    assert "#SBATCH --requeue" not in script
    assert "#SBATCH --nice" not in script
    assert ("#SBATCH --array=0-2%2" in script) is (count == 3)
    assert sys.executable in script


def test_cli_dry_run_does_not_construct_an_executor(workflow_config, monkeypatch):
    workflow_config("job", {"launcher": "test", "command": ["python", "script.py"]})
    monkeypatch.setattr(submit, "submitit_executor", lambda *args, **kwargs: pytest.fail("dry run submitted a job"))

    result = CliRunner().invoke(submit.app, ["job", "--override", "resources.mem_gb=32", "--dry-run"])

    assert result.exit_code == 0, result.exception
    payload = json.loads(result.output)
    assert payload["launcher"]["mem_gb"] == 32
