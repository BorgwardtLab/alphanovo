"""Typer submit driver for benchmark model, cell, and species fan-out."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import NamedTuple

import typer
import yaml

from experiments.benchmark.models.alphanovo_runner import run_alphanovo_cell, run_alphanovo_species
from experiments.benchmark.models.competitor_runner import build_run_command, build_run_commands, output_ext
from experiments.benchmark.registry import DEFAULT_RUNTAG, DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.staging import bench_root, count_mgf_spectra, prediction_dir

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CFG_DIR = Path("experiments/benchmark/config")
MODELS_YAML = CFG_DIR / "models.yaml"
DATASETS_YAML = CFG_DIR / "datasets.yaml"
INFERENCE_YAML = REPO_ROOT / "config/inference/benchmark_suite.yaml"


class _ResourceDefaults(NamedTuple):
    partition: str
    cpus: int
    mem: str
    gres: str
    timeout: str
    concurrency: int


def _load_resource_defaults(path: Path) -> _ResourceDefaults:
    submitit = yaml.safe_load(path.read_text())["compute"]["submitit"]
    timeout_min = int(submitit["timeout_min"])
    return _ResourceDefaults(
        partition=str(submitit["partition"]),
        cpus=int(submitit["cpus_per_task"]),
        mem=f"{int(submitit['mem_gb'])}G",
        gres=str(submitit["gres"]),
        timeout=f"{timeout_min // 60:02d}:{timeout_min % 60:02d}:00",
        concurrency=int(submitit["array_parallelism"]),
    )


_RESOURCE_DEFAULTS = _load_resource_defaults(INFERENCE_YAML)
DEFAULT_PARTITION = _RESOURCE_DEFAULTS.partition
DEFAULT_CPUS = _RESOURCE_DEFAULTS.cpus
DEFAULT_MEM = _RESOURCE_DEFAULTS.mem
DEFAULT_GRES = _RESOURCE_DEFAULTS.gres
DEFAULT_TIMEOUT = _RESOURCE_DEFAULTS.timeout
DEFAULT_CONCURRENCY = _RESOURCE_DEFAULTS.concurrency

app = typer.Typer(add_completion=False)


def build_sbatch(  # noqa: PLR0913 # sbatch knobs are explicit, not bundled
    jobs: list[str],
    nice: int,
    partition: str,
    concurrency: int,
    *,
    runtag: str = DEFAULT_RUNTAG,
    cpus: int = DEFAULT_CPUS,
    mem: str = DEFAULT_MEM,
    gres: str = DEFAULT_GRES,
    timeout: str = DEFAULT_TIMEOUT,
    log_dir: str | None = None,
) -> str:
    """Build an sbatch array script for structured benchmark job identifiers.

    The script sets REPO_ROOT and cds into it before any uv/pixi invocation,
    because runners resolve paths (e.g. pixi.toml) relative to the repo root.

    Parameters
    ----------
    jobs : list[str]
        ``model:cell`` AlphaNovo or ``model:cell:species`` competitor identifiers.
    nice : int
        SLURM nice value (higher = lower priority).
    partition : str
        SLURM partition to submit to.
    concurrency : int
        Maximum number of simultaneously running array tasks.
    runtag : str, optional
        Tag identifying this suite run.
    cpus : int, optional
        CPUs per array task.
    mem : str, optional
        Memory per array task, as an sbatch memory value.
    gres : str, optional
        Generic resource request.
    timeout : str, optional
        SLURM wall-clock limit.
    log_dir : str or None, optional
        If given, route SLURM stdout/stderr to ``{log_dir}/wave_%A_%a.{out,err}``
        instead of the submit CWD (keeps ``slurm-*.out`` out of the repo root).

    Returns
    -------
    str
        Bash sbatch script text ready to pass to ``sbatch``.
    """
    n = len(jobs)
    log_lines = (
        [f"#SBATCH --output={log_dir}/wave_%A_%a.out", f"#SBATCH --error={log_dir}/wave_%A_%a.err"] if log_dir else []
    )
    lines = [
        "#!/bin/bash",
        f"#SBATCH --array=0-{n - 1}%{concurrency}",
        f"#SBATCH --nice={nice}",
        f"#SBATCH --partition={partition}",
        "#SBATCH --qos=normal",
        f"#SBATCH --gres={gres}",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --mem={mem}",
        f"#SBATCH --time={timeout}",
        *log_lines,
        "",
        f"REPO_ROOT={shlex.quote(str(REPO_ROOT))}",
        f"RUNTAG={shlex.quote(runtag)}",
        'cd "$REPO_ROOT"',
        "",
        "case $SLURM_ARRAY_TASK_ID in",
    ]
    for i, job in enumerate(jobs):
        lines.append(f"  {i}) JOB={shlex.quote(job)} ;;")
    lines.extend(
        [
            '  *) echo "Unknown task ID $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;',
            "esac",
            "",
            # Invoke as a module (not a file path) so the repo root stays on sys.path
            # and ``from experiments...`` imports resolve inside the dispatched process.
            'uv run python -m experiments.benchmark.submit dispatch "$JOB" --runtag "$RUNTAG"',
        ]
    )
    return "\n".join(lines) + "\n"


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


def _direct_jobs(model: ModelSpec, cells: dict[str, DatasetCell]) -> list[str]:
    if model.kind not in {"alphanovo", "competitor"}:
        raise ValueError(f"model {model.name!r} has unsupported kind {model.kind!r}")

    jobs = []
    for cell in cells.values():
        if not cell.allows_direct_inference or not model.applies_to(cell.key):
            continue
        if model.kind == "alphanovo":
            jobs.append(f"{model.name}:{cell.key}")
            continue
        mgfs = sorted(cell.mgf_dir.glob("*.mgf"))
        if not mgfs:
            raise ValueError(f"direct cell {cell.key!r} has no MGF inputs in {cell.mgf_dir}")
        for mgf in mgfs:
            # Counting is a full byte scan of a possibly multi-gigabyte MGF, so only a
            # model that declares a floor pays for it.
            if model.min_spectra is not None and not model.accepts_spectra(count_mgf_spectra(mgf)):
                continue
            jobs.append(f"{model.name}:{cell.key}:{mgf.stem}")
    return jobs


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
        If a requested model name or cell key is absent from the registry.
    """
    models = _select_registry_entries(load_models(models_yaml), model_filter, "model")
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
    """List directly executable array items without submitting."""
    jobs = _build_matrix(MODELS_YAML, DATASETS_YAML, tier=tier, model_filter=models, cell_filter=cells)
    for j in jobs:
        typer.echo(j)


@app.command()
def run(  # noqa: PLR0913
    dry_run: bool = typer.Option(False, "--dry-run", help="Print script and planned job count; do not submit."),  # noqa: FBT001, FBT003
    tier: int | None = typer.Option(None, help="Include only models with tier <= this value."),
    models: list[str] | None = typer.Option(None, help="Restrict to these model names (repeat for multiple)."),
    cells: list[str] | None = typer.Option(None, help="Restrict to these cell keys (repeat for multiple)."),
    nice: int = typer.Option(10000, help="SLURM nice value (higher = lower priority)."),
    partition: str = typer.Option(DEFAULT_PARTITION, help="SLURM partition."),
    concurrency: int = typer.Option(
        DEFAULT_CONCURRENCY,
        min=1,
        help="Max simultaneous array tasks (CoC: >4 GPUs needs a Slack request).",
    ),
    runtag: str = typer.Option(DEFAULT_RUNTAG, help="Tag for this suite run; sets the output bench root."),
    cpus: int = typer.Option(DEFAULT_CPUS, min=1, help="CPUs per array task."),
    mem: str = typer.Option(DEFAULT_MEM, help="Memory per array task (sbatch format, e.g. 250G)."),
    gres: str = typer.Option(DEFAULT_GRES, help="Generic resource request."),
    timeout: str = typer.Option(DEFAULT_TIMEOUT, help="SLURM wall-clock limit."),
) -> None:
    """Build and submit an sbatch array for directly executable items."""
    jobs = _build_matrix(MODELS_YAML, DATASETS_YAML, tier=tier, model_filter=models, cell_filter=cells)
    if not jobs:
        typer.echo("No jobs to submit.", err=True)
        raise typer.Exit(1)

    root = bench_root(runtag)
    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    script = build_sbatch(
        jobs,
        nice=nice,
        partition=partition,
        concurrency=concurrency,
        runtag=runtag,
        cpus=cpus,
        mem=mem,
        gres=gres,
        timeout=timeout,
        log_dir=str(log_dir),
    )
    script_path = root / "submit.sh"
    script_path.write_text(script)

    if dry_run:
        typer.echo(script)
        typer.echo(f"# {len(jobs)} jobs; script written to {script_path} (not submitted)")
        return

    result = subprocess.run(["sbatch", str(script_path)], check=True, capture_output=True, text=True)  # noqa: S603, S607
    typer.echo(result.stdout.strip())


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


def _competitor_commands(
    model: ModelSpec,
    cell: DatasetCell,
    pred_dir: Path,
    species: str | None,
) -> list[list[str]]:
    if species is None:
        # Legacy submitters still dispatch whole competitor cells. New matrices
        # always emit one species per array item, so normal work is parallel.
        return build_run_commands(model, cell, pred_dir)
    mgf = cell.mgf_dir / f"{species}.mgf"
    if not mgf.is_file():
        raise typer.BadParameter(f"No exact MGF for species {species!r} in {cell.mgf_dir}")
    return [build_run_command(model, mgf, pred_dir / f"{species}.{output_ext(model)}")]


def _reject_below_min_spectra(model: ModelSpec, cell: DatasetCell, species: str) -> None:
    """Refuse one species whose spectrum count is under the model's declared floor.

    Parameters
    ----------
    model : ModelSpec
        Model carrying a non-``None`` ``min_spectra``.
    cell : DatasetCell
        Cell holding the species MGF.
    species : str
        Exact species (or stratum) key.

    Raises
    ------
    typer.BadParameter
        If the MGF is absent or holds fewer spectra than the floor.
    """
    mgf = cell.mgf_dir / f"{species}.mgf"
    if not mgf.is_file():
        raise typer.BadParameter(f"No exact MGF for species {species!r} in {cell.mgf_dir}")
    spectra = count_mgf_spectra(mgf)
    if not model.accepts_spectra(spectra):
        raise typer.BadParameter(
            f"{model.name} needs at least {model.min_spectra} spectra to produce a result; "
            f"{cell.key}:{species} has {spectra}"
        )


@app.command()
def dispatch(
    job: str = typer.Argument(help="Exact model:cell or model:cell:species identifier."),
    runtag: str = typer.Option(DEFAULT_RUNTAG, help="Suite run tag that determines the bench root output path."),
) -> None:
    """Run one exact structured array item."""
    model_name, cell_key, species = _parse_job(job)

    all_models = load_models(MODELS_YAML)
    all_cells = load_datasets(DATASETS_YAML)

    if model_name not in all_models:
        raise typer.BadParameter(f"Unknown model {model_name!r}")
    if cell_key not in all_cells:
        raise typer.BadParameter(f"Unknown cell {cell_key!r}")

    model = all_models[model_name]
    cell = all_cells[cell_key]
    if not cell.allows_direct_inference:
        raise typer.BadParameter(
            f"Cell {cell.key!r} is derived from {cell.source_cell!r}; dispatch its sole source cell instead"
        )
    if not model.applies_to(cell.key):
        raise typer.BadParameter(f"{model.name} is not applicable to {cell.key}")
    if species is not None and model.min_spectra is not None:
        _reject_below_min_spectra(model, cell, species)
    root = bench_root(runtag)

    pred = prediction_dir(root, model_name, cell_key)
    if model.kind == "alphanovo":
        _run_alphanovo_dispatch(model, cell, pred, species)
        return
    if model.kind != "competitor":
        raise typer.BadParameter(f"Model {model.name!r} has unsupported kind {model.kind!r}")

    pred.mkdir(parents=True, exist_ok=True)
    for cmd in _competitor_commands(model, cell, pred, species):
        subprocess.run(cmd, check=True)  # noqa: S603


if __name__ == "__main__":
    app()
