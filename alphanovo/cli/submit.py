"""Submit named Python workflows using native Submitit resource presets."""

import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import submitit
import typer
from hydra import compose, initialize_config_dir
from hydra.utils import get_method
from omegaconf import DictConfig, OmegaConf

from alphanovo.utils.slurm_fallback import apply_submission_fallback, fallback_preview

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
EXPERIMENTS = ROOT / "experiments"
app = typer.Typer(add_completion=False, context_settings={"allow_extra_args": True})


@dataclass
class SlurmCommand:
    """Execute literal argv from its source root without automatic resubmission.

    Parameters
    ----------
    argv : list[str]
        Command tokens, including an explicit interpreter when running Python.
    cwd : Path
        Selected source root and Python import path.
    index : int
        Zero-based task index exported as ``SLURM_ARRAY_TASK_ID``.
    environment : dict[str, str]
        Additional runtime environment values.
    """

    argv: list[str]
    cwd: Path
    index: int
    environment: dict[str, str] = field(default_factory=dict)

    def __call__(self) -> None:
        """Run the command, giving singleton jobs explicit local index zero."""
        assert self.argv
        assert self.argv[0]
        assert all(isinstance(token, str) for token in self.argv)
        assert self.cwd.is_dir()
        assert self.index >= 0
        environment = dict(os.environ)
        observed = environment.get("SLURM_ARRAY_TASK_ID")
        if observed is not None and observed != str(self.index):
            raise ValueError("submitted command index differs from its Slurm array task")
        if "SLURM_ARRAY_JOB_ID" not in environment:
            if self.index != 0:
                raise ValueError("a singleton Slurm submission requires local index zero")
            environment["SLURM_ARRAY_JOB_ID"] = environment["SLURM_JOB_ID"]
        environment.update(
            SLURM_ARRAY_TASK_ID=str(self.index),
            PYTHONPATH=str(self.cwd),
            PYTHONDONTWRITEBYTECODE="1",
            UV_NO_SYNC="1",
        )
        environment.pop("UV_PROJECT_ENVIRONMENT", None)
        environment.update(self.environment)
        subprocess.run(self.argv, cwd=self.cwd, env=environment, check=True)  # noqa: S603 - literal argv, no shell

    def checkpoint(self) -> None:
        """Decline Submitit's timeout and early-preemption resubmission paths."""


def load_recipe(name: str) -> DictConfig:
    """Load workload settings stored beside an experiment.

    Parameters
    ----------
    name : str
        YAML path relative to ``experiments/``, without the extension.

    Returns
    -------
    DictConfig
        Workflow command or task factory, shared launcher selection and
        experiment-specific options and resource overrides.
    """
    path = (EXPERIMENTS / f"{name}.yaml").resolve()
    if not path.is_relative_to(EXPERIMENTS.resolve()):
        raise ValueError("workflow must name an experiments/ recipe")
    recipe = OmegaConf.load(path)
    if not isinstance(recipe, DictConfig):
        raise TypeError("a workflow recipe must be a mapping")
    return recipe


def workflow_tasks(recipe: DictConfig, args: list[str], cwd: Path) -> list[SlurmCommand]:
    """Build literal command tasks or delegate dynamic inventories to a workflow factory."""
    assert cwd.is_dir()
    if ("command" in recipe) == ("factory" in recipe):
        raise ValueError("a workflow requires exactly one command or factory")
    if "factory" in recipe:
        commands = get_method(recipe.factory)(recipe.options, args, cwd)
    else:
        if not OmegaConf.is_list(recipe.command):
            raise ValueError("a workflow command must be a literal argv list")
        argv = list(recipe.command)
        if not argv or not all(isinstance(token, str) for token in argv) or not argv[0]:
            raise ValueError("a workflow command requires a nonempty executable and string arguments")
        if argv[0] == "python":
            argv[0] = sys.executable
        commands = [SlurmCommand([*argv, *args], cwd, 0)]
    if not isinstance(commands, list) or not commands:
        raise ValueError("workflow selected no tasks")
    environment = dict(recipe.get("environment", {}))
    for index, command in enumerate(commands):
        assert isinstance(command, SlurmCommand)
        assert command.index == index
        assert command.argv
        assert command.argv[0]
        assert all(isinstance(token, str) for token in command.argv)
        command.environment = {**environment, **command.environment}
        if not all(isinstance(key, str) and isinstance(value, str) for key, value in command.environment.items()):
            raise ValueError("workflow environment names and values must be strings")
    return commands


def workflow_resources(recipe: DictConfig, name: str, cwd: Path) -> DictConfig:
    """Apply workload resources to a shared hardware preset without automatic retries."""
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG)):
        preset = compose(overrides=[f"+submitit={recipe.launcher}"]).submitit
    launcher = OmegaConf.merge(
        OmegaConf.to_container(preset, resolve=True),
        {"name": name.replace("/", "-")},
        recipe.get("resources", {}),
    )
    assert isinstance(launcher, DictConfig)
    additional = {
        key: value for key, value in launcher.get("slurm_additional_parameters", {}).items() if value is not None
    }
    additional.pop("requeue", None)
    additional.update({"no-requeue": True, "chdir": str(cwd)})
    launcher.slurm_additional_parameters = additional
    assert launcher.nodes > 0
    assert launcher.tasks_per_node > 0
    assert launcher.cpus_per_task > 0
    assert launcher.slurm_array_parallelism > 0
    _validate_gpu_counts(launcher)
    return launcher


def _validate_gpu_counts(launcher: DictConfig) -> None:
    counts = []
    if launcher.get("gpus_per_node") is not None:
        counts.append(launcher.gpus_per_node)
    if launcher.get("slurm_gpus_per_task") is not None:
        counts.append(launcher.slurm_gpus_per_task * launcher.tasks_per_node)
    for gres in (launcher.get("slurm_gres"), launcher.slurm_additional_parameters.get("gres")):
        if gres is None:
            continue
        matches = [re.fullmatch(r"gpu(?::[^:,]+)?:(\d+)", item) for item in gres.split(",")]
        gpu_counts = [int(match.group(1)) for match in matches if match is not None]
        if gpu_counts:
            counts.append(sum(gpu_counts))
    if counts and (any(count <= 0 for count in counts) or len(set(counts)) != 1):
        raise ValueError("conflicting GPU counts: set gpus_per_node, slurm_gpus_per_task and slurm_gres consistently")


@app.command()
def main(  # noqa: PLR0913
    ctx: typer.Context,
    workflow: str = typer.Argument(help="Workflow YAML under experiments/, such as benchmark/run_alphanovo."),
    launcher: str | None = typer.Option(None, help="Native config/submitit resource preset."),
    override: list[str] | None = typer.Option(None, help="Recipe KEY=VALUE override; repeat as needed."),
    dependency: list[str] | None = typer.Option(None, help="Upstream Slurm job ID; repeat as needed."),
    dependency_type: str = typer.Option("afterok", help="afterok or afterany."),
    *,
    dry_run: bool = typer.Option(
        default=False, help="Print exact resources, environments and argv without submitting."
    ),
) -> None:
    """Submit a named workflow; arguments after -- are passed literally to its tasks."""
    recipe = OmegaConf.merge(load_recipe(workflow), OmegaConf.from_dotlist(override or []))
    if launcher is not None:
        recipe.launcher = launcher
    cwd = Path(recipe.get("cwd", str(ROOT))).expanduser().resolve()
    commands = workflow_tasks(recipe, ctx.args, cwd)
    parameters = workflow_resources(recipe, workflow, cwd)
    if dependency_type not in {"afterok", "afterany"}:
        raise typer.BadParameter("dependency type must be afterok or afterany")
    if any(re.fullmatch(r"\d+(?:_\d+)?", job_id) is None for job_id in dependency or []):
        raise typer.BadParameter("dependencies must be Slurm job IDs")
    options = {
        "cluster": "slurm",
        "folder": str(cwd / "logs/submitit" / workflow / "%j"),
        "slurm_max_num_timeout": 0,
        "slurm_python": shlex.quote(sys.executable),
    }
    if dependency:
        parameters.slurm_dependency = f"{dependency_type}:{':'.join(dependency)}"
    if dry_run:
        typer.echo(
            json.dumps(
                {
                    "executor": options,
                    "resources": OmegaConf.to_container(parameters, resolve=True),
                    "dependencies": dependency or [],
                    "dependency_type": dependency_type,
                    "submission_fallback": fallback_preview(parameters),
                    "tasks": [
                        {"argv": task.argv, "cwd": str(task.cwd), "environment": task.environment} for task in commands
                    ],
                },
                indent=2,
            )
        )
        return
    executor = submitit.AutoExecutor(**options)
    executor.update_parameters(**OmegaConf.to_container(parameters, resolve=True))
    apply_submission_fallback(executor, parameters)
    with executor.batch():
        jobs = [executor.submit(command) for command in commands]
    typer.echo("Submitted " + ", ".join(job.job_id for job in jobs))


if __name__ == "__main__":
    app()
