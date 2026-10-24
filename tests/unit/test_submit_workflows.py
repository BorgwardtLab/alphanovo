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
    experiments = tmp_path / "experiments"
    launchers = config / "hydra/launcher"
    experiments.mkdir()
    launchers.mkdir(parents=True)
    (launchers / "test.yaml").write_text(
        "# @package hydra.launcher\n"
        "_target_: hydra_plugins.hydra_submitit_launcher.submitit_launcher.SlurmLauncher\n"
        "partition: cpu\ncpus_per_task: 2\nmem_gb: 8\nnodes: 1\ntasks_per_node: 1\n"
        "max_num_timeout: 3\nadditional_parameters:\n  requeue: true\n  nice: 10000\n"
    )
    monkeypatch.setattr(submit, "CONFIG", config)
    monkeypatch.setattr(submit, "EXPERIMENTS", experiments)
    monkeypatch.setattr(submit, "ROOT", tmp_path)

    def write(name, recipe):
        path = experiments / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(recipe), path)

    return write


def test_recipe_loads_workload_settings_from_experiment(workflow_config):
    workflow_config(
        "family/task",
        {
            "launcher": "test",
            "command": ["python", "task.py"],
            "resources": {"mem_gb": 16, "cpus_per_task": 6},
            "environment": {"SELECTED": "task"},
        },
    )

    recipe = submit.load_recipe("family/task")

    assert recipe.launcher == "test"
    assert recipe.resources == {"mem_gb": 16, "cpus_per_task": 6}
    assert recipe.environment == {"SELECTED": "task"}
    assert recipe.command == ["python", "task.py"]


@pytest.mark.parametrize("name", ["../outside", "family/../../outside"])
def test_recipe_rejects_paths_outside_experiments(workflow_config, tmp_path, name):
    (tmp_path / "outside.yaml").write_text("launcher: test\ncommand: [python, script.py]\n")

    with pytest.raises(ValueError, match="experiments"):
        submit.load_recipe(name)


@pytest.mark.parametrize(
    ("launcher_name", "gpu_type"),
    [
        ("slurm_mpib_h100_single", "h100"),
        ("slurm_dais_h200_gpu1", "h200"),
        ("slurm_raven_a100_gpu1", "a100"),
    ],
)
@pytest.mark.parametrize(
    ("workflow", "cpus_task", "memory_gb", "timeout_min"),
    [
        ("immunopeptidomics/hla_1/inference", 8, 32, 180),
        ("immunopeptidomics/hla_2/inference", 10, 40, 480),
    ],
)
def test_hla_recipes_preserve_inference_resources(
    monkeypatch, workflow, cpus_task, memory_gb, timeout_min, launcher_name, gpu_type
):
    monkeypatch.setattr(submit, "submission_executor", lambda *args, **kwargs: pytest.fail("dry run submitted a job"))

    result = CliRunner().invoke(
        submit.app, [workflow, "--launcher", launcher_name, "--override", "options.run=acquisition", "--dry-run"]
    )

    assert result.exit_code == 0, result.exception
    payload = json.loads(result.output)
    launcher = payload["launcher"]
    assert launcher["cpus_per_task"] == cpus_task
    assert launcher["mem_gb"] == memory_gb
    assert launcher["timeout_min"] == timeout_min
    assert launcher["nodes"] == launcher["tasks_per_node"] == 1
    assert launcher["gpus_per_node"] == launcher["gpus_per_task"] == 1
    assert (launcher["gres"] or launcher["additional_parameters"]["gres"]) == f"gpu:{gpu_type}:1"
    assert launcher["array_parallelism"] == 4
    (task,) = payload["tasks"]
    assert task["environment"]["TQDM_DISABLE"] == "1"
    assert task["argv"][:2] == [sys.executable, "scripts/inference.py"]
    assert "inference.compute_metrics=false" in task["argv"]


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
    monkeypatch.setattr(submit, "submission_executor", lambda *args, **kwargs: pytest.fail("dry run submitted a job"))

    result = CliRunner().invoke(submit.app, ["job", "--override", "resources.mem_gb=32", "--dry-run"])

    assert result.exit_code == 0, result.exception
    payload = json.loads(result.output)
    assert payload["launcher"]["mem_gb"] == 32
