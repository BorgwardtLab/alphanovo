"""Submit AlphaNovo benchmark models, cells, and species."""

import json
import shlex
from pathlib import Path

import typer
import yaml
from omegaconf import OmegaConf

from alphanovo.utils.submitit import SlurmCommand, submitit_executor
from experiments.benchmark.models.alphanovo_runner import run_alphanovo_cell, run_alphanovo_species
from experiments.benchmark.registry import CFG, DEFAULT_RUNTAG, DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.staging import bench_root, prediction_dir

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

MODELS_YAML = CFG / "models.yaml"
DATASETS_YAML = CFG / "datasets.yaml"
INFERENCE_YAML = REPO_ROOT / "config/inference/benchmark_suite.yaml"


_RESOURCE_DEFAULTS = yaml.safe_load(INFERENCE_YAML.read_text())["compute"]["submitit"]
DEFAULT_PARTITION = str(_RESOURCE_DEFAULTS["partition"])
DEFAULT_CPUS = int(_RESOURCE_DEFAULTS["cpus_per_task"])
DEFAULT_MEMORY_GB = int(_RESOURCE_DEFAULTS["mem_gb"])
DEFAULT_GRES = str(_RESOURCE_DEFAULTS["gres"])
DEFAULT_MINUTES = int(_RESOURCE_DEFAULTS["timeout_min"])
DEFAULT_CONCURRENCY = int(_RESOURCE_DEFAULTS["array_parallelism"])

app = typer.Typer(add_completion=False)


def _select_registry_entries[T](
    entries: dict[str, T],
    selected: list[str] | None,
    label: str,
) -> dict[str, T]:
    if not selected:
        return dict(entries)
    unknown = set(selected) - set(entries)
    if unknown:
        raise typer.BadParameter(f"Unknown {label}(s): {sorted(unknown)}")
    return {key: value for key, value in entries.items() if key in selected}


def _require_alphanovo(model: ModelSpec) -> None:
    if model.kind != "alphanovo":
        raise typer.BadParameter(
            f"Use the shared benchmark runtime for {model.name!r}; this entry point runs AlphaNovo models."
        )


def _direct_jobs(model: ModelSpec, cells: dict[str, DatasetCell]) -> list[str]:
    return [
        f"{model.name}:{cell.key}"
        for cell in cells.values()
        if cell.allows_direct_inference and model.applies_to(cell.key)
    ]


def _build_matrix(
    models_yaml: Path,
    datasets_yaml: Path,
    *,
    tier: int | None,
    model_filter: list[str] | None,
    cell_filter: list[str] | None,
) -> list[str]:
    """Build sorted executable job identifiers, applying optional filters.

    Parameters
    ----------
    models_yaml : Path
        Path to the models YAML configuration file.
    datasets_yaml : Path
        Path to the datasets YAML configuration file.
    tier : int | None
        If given, include only models whose tier is <= this value.
    model_filter : list[str] | None
        If given, restrict to exactly these model names.
    cell_filter : list[str] | None
        If given, restrict to exactly these cell keys.

    Returns
    -------
    list[str]
        Sorted structured job identifiers.

    Raises
    ------
    typer.BadParameter
        If a requested model name or cell key is absent, or a baseline is selected.
    """
    models = _select_registry_entries(load_models(models_yaml), model_filter, "model")
    if model_filter:
        for model in models.values():
            _require_alphanovo(model)
    models = {key: model for key, model in models.items() if model.kind == "alphanovo"}
    cells = _select_registry_entries(load_datasets(datasets_yaml), cell_filter, "cell")
    if tier is not None:
        models = {key: model for key, model in models.items() if model.tier <= tier}
    return sorted(job for model in models.values() for job in _direct_jobs(model, cells))


@app.command()
def matrix(
    tier: int | None = typer.Option(None, help="Include only models with tier <= this value."),
    models: list[str] | None = typer.Option(None, help="Restrict to these model names (repeat for multiple)."),
    cells: list[str] | None = typer.Option(None, help="Restrict to these cell keys (repeat for multiple)."),
) -> None:
    """List directly executable AlphaNovo array items without submitting."""
    jobs = _build_matrix(MODELS_YAML, DATASETS_YAML, tier=tier, model_filter=models, cell_filter=cells)
    for j in jobs:
        typer.echo(j)


@app.command()
def run(  # noqa: PLR0913
    dry_run: bool = typer.Option(False, "--dry-run", help="Print Submitit parameters and argv; do not submit."),  # noqa: FBT001, FBT003
    tier: int | None = typer.Option(None, help="Include only models with tier <= this value."),
    models: list[str] | None = typer.Option(None, help="Restrict to these model names (repeat for multiple)."),
    cells: list[str] | None = typer.Option(None, help="Restrict to these cell keys (repeat for multiple)."),
    nice: int = typer.Option(0, help="SLURM nice value (higher = lower priority)."),
    partition: str = typer.Option(DEFAULT_PARTITION, help="SLURM partition."),
    concurrency: int = typer.Option(
        DEFAULT_CONCURRENCY,
        min=1,
        help="Max simultaneous array tasks (CoC: >4 GPUs needs a Slack request).",
    ),
    runtag: str = typer.Option(DEFAULT_RUNTAG, help="Tag for this suite run; sets the output bench root."),
    cpus: int = typer.Option(DEFAULT_CPUS, min=1, help="CPUs per array task."),
    memory_gb: int = typer.Option(DEFAULT_MEMORY_GB, min=1, help="Host memory per task in GiB."),
    gres: str = typer.Option(DEFAULT_GRES, help="Generic resource request."),
    minutes: int = typer.Option(DEFAULT_MINUTES, min=1, help="SLURM wall-clock limit in minutes."),
    job_name: str = typer.Option("bench-native", help="Descriptive Slurm job name."),
    dependency: list[str] | None = typer.Option(None, help="Successful upstream job IDs (repeat for multiple)."),
    *,
    hold: bool = typer.Option(default=False, help="Keep the submitted job held for resource review."),
) -> None:
    """Submit a capped AlphaNovo inference array through Submitit."""
    jobs = _build_matrix(MODELS_YAML, DATASETS_YAML, tier=tier, model_filter=models, cell_filter=cells)
    if not jobs:
        typer.echo("No jobs to submit.", err=True)
        raise typer.Exit(1)

    root = bench_root(runtag)
    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    python = REPO_ROOT / ".venv/bin/python"
    commands = [
        SlurmCommand(
            [str(python), "-m", "experiments.benchmark.submit", "dispatch", job, "--runtag", runtag], REPO_ROOT, index
        )
        for index, job in enumerate(jobs)
    ]
    parameters = {
        "submitit_folder": str(log_dir / "submitit/%j"),
        "max_num_timeout": 0,
        "name": job_name,
        "partition": partition,
        "array_parallelism": concurrency,
        "cpus_per_task": cpus,
        "mem_gb": memory_gb,
        "gres": gres,
        "timeout_min": minutes,
        "nodes": 1,
        "tasks_per_node": 1,
        "setup": [
            f"export PYTHONPATH={shlex.quote(str(REPO_ROOT))}",
            "export PYTHONDONTWRITEBYTECODE=1 UV_NO_SYNC=1",
            "unset UV_PROJECT_ENVIRONMENT",
        ],
        "additional_parameters": {"nice": nice, "no-requeue": True, **({"hold": True} if hold else {})},
    }
    if dry_run:
        typer.echo(
            json.dumps(
                {
                    "parameters": parameters,
                    "dependencies": dependency or [],
                    "commands": [command.argv for command in commands],
                },
                indent=2,
            )
        )
        return
    executor = submitit_executor(OmegaConf.create(parameters), tuple(dependency or []), python=python)
    with executor.batch():
        submitted = [executor.submit(command) for command in commands]
    typer.echo("Submitted " + ", ".join(job.job_id for job in submitted))


def _parse_job(job: str) -> tuple[str, str, str | None]:
    """Parse an exact structured array identifier."""
    parts = job.split(":")
    if len(parts) not in (2, 3) or any(not part for part in parts):
        raise typer.BadParameter(f"Expected model:cell or model:cell:species, got {job!r}")
    model_name, cell_key = parts[:2]
    species = parts[2] if len(parts) == 3 else None
    return model_name, cell_key, species


def _run_alphanovo_dispatch(
    model: ModelSpec,
    cell: DatasetCell,
    out_dir: Path,
    species: str | None = None,
) -> None:
    checkpoint = model.checkpoint_for(cell.key)
    if not checkpoint:
        raise ValueError(f"AlphaNovo model {model.name!r} has no checkpoint configured for {cell.key!r}")
    if (
        model.n_beams is None
        or model.prediction_method is None
        or model.num_return_sequences is None
        or model.batch_size is None
    ):
        raise ValueError(
            f"AlphaNovo model {model.name!r} must set n_beams, prediction_method, "
            "num_return_sequences, and batch_size in models.yaml (no silent decoding defaults)"
        )
    source_root = model.source_root_for(cell.key)
    source_revision = model.source_revision_for(cell.key)
    multi_objective = model.uses_multi_objective_for(cell.key)
    if species is not None:
        run_alphanovo_species(
            cell,
            species,
            checkpoint,
            out_dir,
            n_beams=model.n_beams,
            prediction_method=model.prediction_method,
            num_return_sequences=model.num_return_sequences,
            batch_size=model.batch_size,
            source_root=source_root,
            source_revision=source_revision,
            multi_objective=multi_objective,
        )
        return
    run_alphanovo_cell(
        cell,
        checkpoint,
        out_dir,
        submit=True,
        n_beams=model.n_beams,
        prediction_method=model.prediction_method,
        num_return_sequences=model.num_return_sequences,
        batch_size=model.batch_size,
        source_root=source_root,
        source_revision=source_revision,
        multi_objective=multi_objective,
    )


@app.command()
def dispatch(
    job: str = typer.Argument(help="Exact model:cell or model:cell:species identifier."),
    runtag: str = typer.Option(DEFAULT_RUNTAG, help="Suite run tag that determines the bench root output path."),
) -> None:
    """Run one exact AlphaNovo array item."""
    model_name, cell_key, species = _parse_job(job)

    all_models = load_models(MODELS_YAML)
    all_cells = load_datasets(DATASETS_YAML)

    if model_name not in all_models:
        raise typer.BadParameter(f"Unknown model {model_name!r}")
    if cell_key not in all_cells:
        raise typer.BadParameter(f"Unknown cell {cell_key!r}")

    model = all_models[model_name]
    _require_alphanovo(model)
    cell = all_cells[cell_key]
    if not cell.allows_direct_inference:
        raise typer.BadParameter(
            f"Cell {cell.key!r} is derived from {cell.source_cell!r}; dispatch its sole source cell instead"
        )
    if not model.applies_to(cell.key):
        raise typer.BadParameter(f"{model.name} is not applicable to {cell.key}")
    root = bench_root(runtag)

    pred = prediction_dir(root, model_name, cell_key)
    _run_alphanovo_dispatch(model, cell, pred, species)


if __name__ == "__main__":
    app()
