"""Submit named Python workflows using shared Hydra hardware launchers."""

import json
import re
import sys
from pathlib import Path

import typer
from hydra import compose, initialize_config_dir
from hydra.utils import get_method
from hydra_plugins.hydra_submitit_launcher.config import SlurmQueueConf
from omegaconf import DictConfig, OmegaConf

from alphanovo.utils.slurm_fallback import fallback_preview
from alphanovo.utils.submitit import SlurmCommand, submitit_executor

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
app = typer.Typer(add_completion=False, context_settings={"allow_extra_args": True})


def load_recipe(name: str, ancestors: tuple[str, ...] = ()) -> DictConfig:
    """Load a workflow recipe and its bounded chain of shared defaults."""
    if name in ancestors or len(ancestors) >= 8:
        raise ValueError(f"Cyclic or excessive workflow inheritance: {(*ancestors, name)}")
    path = (CONFIG / "jobs" / f"{name}.yaml").resolve()
    if not path.is_relative_to((CONFIG / "jobs").resolve()):
        raise ValueError("workflow must name a config/jobs recipe")
    recipe = OmegaConf.load(path)
    if not isinstance(recipe, DictConfig):
        raise TypeError("a workflow recipe must be a mapping")
    if "extends" in recipe:
        parent = load_recipe(str(recipe.pop("extends")), (*ancestors, name))
        recipe = OmegaConf.merge(parent, recipe)
    assert isinstance(recipe, DictConfig)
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


def workflow_launcher(recipe: DictConfig, name: str, cwd: Path) -> DictConfig:
    """Apply workload resources to a shared hardware preset without automatic retries."""
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG)):
        preset = compose(overrides=[f"hydra/launcher={recipe.launcher}"], return_hydra_config=True).hydra.launcher
    launcher = OmegaConf.merge(
        OmegaConf.structured(SlurmQueueConf),
        preset,
        {"name": name.replace("/", "-"), "submitit_folder": str(cwd / "logs/submitit" / name / "%j")},
        recipe.get("resources", {}),
    )
    assert isinstance(launcher, DictConfig)
    launcher.max_num_timeout = 0
    additional = {key: value for key, value in launcher.additional_parameters.items() if value is not None}
    additional.pop("requeue", None)
    additional.update({"no-requeue": True, "chdir": str(cwd)})
    launcher.additional_parameters = additional
    assert launcher.nodes > 0
    assert launcher.tasks_per_node > 0
    assert launcher.cpus_per_task > 0
    assert launcher.array_parallelism > 0
    _validate_gpu_counts(launcher)
    return launcher


def _validate_gpu_counts(launcher: DictConfig) -> None:
    counts = []
    if launcher.gpus_per_node is not None:
        counts.append(launcher.gpus_per_node)
    if launcher.gpus_per_task is not None:
        counts.append(launcher.gpus_per_task * launcher.tasks_per_node)
    for gres in (launcher.gres, launcher.additional_parameters.get("gres")):
        if gres is None:
            continue
        matches = [re.fullmatch(r"gpu(?::[^:,]+)?:(\d+)", item) for item in gres.split(",")]
        gpu_counts = [int(match.group(1)) for match in matches if match is not None]
        if gpu_counts:
            counts.append(sum(gpu_counts))
    if counts and (any(count <= 0 for count in counts) or len(set(counts)) != 1):
        raise ValueError("conflicting GPU counts: set gpus_per_node, gpus_per_task and gres consistently")


@app.command()
def main(  # noqa: PLR0913
    ctx: typer.Context,
    workflow: str = typer.Argument(help="Named config/jobs workflow, such as benchmark/extract_massivekb."),
    launcher: str | None = typer.Option(None, help="Shared config/hydra/launcher hardware preset."),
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
    parameters = workflow_launcher(recipe, workflow, cwd)
    if dependency_type not in {"afterok", "afterany"}:
        raise typer.BadParameter("dependency type must be afterok or afterany")
    if dry_run:
        typer.echo(
            json.dumps(
                {
                    "launcher": OmegaConf.to_container(parameters, resolve=True),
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
    executor = submitit_executor(
        parameters, tuple(dependency or []), python=Path(sys.executable), dependency_type=dependency_type
    )
    with executor.batch():
        jobs = [executor.submit(command) for command in commands]
    typer.echo("Submitted " + ", ".join(job.job_id for job in jobs))


if __name__ == "__main__":
    app()
