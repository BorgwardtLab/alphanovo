#!/usr/bin/env python3
"""Unified SLURM submission for calibration: predictor x classifier.

Submits a single job running ``calibrate.py calibrate`` for a given predictor,
classifier, and de novo model combination.

Usage
-----
::

    uv run python experiments/calibration/03_calibration/submit_calibration.py \
        submit --predictor prosit --classifier mlp --model alphanovo

    uv run python experiments/calibration/03_calibration/submit_calibration.py \
        submit --predictor ptcm --classifier tabpfn --model instanovo --dependency 12345

    uv run python experiments/calibration/03_calibration/submit_calibration.py \
        submit-all --model alphanovo
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from rich.console import Console

_CALIBRATION_DIR = Path(__file__).resolve().parent
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))
from common import (
    PARTITION_CPU,
    PARTITION_GPU,
    SCRIPT_DIR,
    VALID_CLASSIFIERS,
    VALID_MODELS,
    VALID_PREDICTORS,
    WORKTREE,
    dataset_paths,
    submit_job,
)

console = Console()
app = typer.Typer()

_CALIBRATE_SCRIPT = SCRIPT_DIR / "03_calibration" / "calibrate.py"


def _submit_one(
    predictor: str,
    classifier: str,
    model: str,
    dataset: str,
    dependency: str | None,
    dry_run: bool,
    suffix: str = "",
) -> str | None:
    """Submit a single calibration job.

    Parameters
    ----------
    predictor : str
        ``"prosit"`` or ``"ptcm"``.
    classifier : str
        ``"mlp"`` or ``"tabpfn"``.
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    dataset : str
        Dataset name.
    dependency : str | None
        SLURM job ID to depend on.
    dry_run : bool
        Print script without submitting.
    suffix : str
        Suffix for directory names (e.g. ``"_noconstraint"``).

    Returns
    -------
    str | None
        Submitted job ID, or None if dry run / failure.
    """
    paths = dataset_paths(dataset)

    # TabPFN needs GPU; MLP is CPU-only
    partition = PARTITION_CPU  # Use p.hpcl8 for both (RTX 5000 sufficient for TabPFN)
    gpu_line = "#SBATCH --gres=gpu:rtx5000:1" if classifier == "tabpfn" else ""
    mem = "32G"
    time_limit = "04:00:00" if classifier == "tabpfn" else "02:00:00"

    tag = f"{classifier}_{predictor}_{model}{suffix}"
    output_dir = paths.root / tag
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = paths.root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    job_script = f"""#!/bin/bash
#SBATCH --job-name=cal_{tag}
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem={mem}
#SBATCH --time={time_limit}
{gpu_line}
#SBATCH --output={logs_dir}/cal_{tag}_%j.out
#SBATCH --error={logs_dir}/cal_{tag}_%j.err

set -e
cd {SCRIPT_DIR}
uv sync --extra calibration --quiet
uv run --extra calibration python {_CALIBRATE_SCRIPT} calibrate \\
    --predictor {predictor} \\
    --classifier {classifier} \\
    --model {model} \\
    --dataset {dataset} \\
    --suffix "{suffix}"
"""

    if dry_run:
        console.print(f"\n[bold]{tag}:[/bold]")
        console.print(job_script)
        return None

    return submit_job(job_script, tag, after=dependency)


@app.command()
def submit(
    predictor: Annotated[
        str,
        typer.Option("--predictor", "-p", help="Spectrum predictor: prosit or ptcm"),
    ],
    classifier: Annotated[
        str,
        typer.Option("--classifier", "-c", help="Classifier: mlp or tabpfn"),
    ],
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="De novo model: alphanovo or instanovo"),
    ],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    dependency: Annotated[
        str | None,
        typer.Option("--dependency", "-d", help="SLURM job ID to depend on"),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print script without submitting")] = False,
    suffix: Annotated[str, typer.Option("--suffix", help="Suffix for directory names")] = "",
) -> None:
    """Submit a single calibration job."""
    if predictor not in VALID_PREDICTORS:
        console.print(f"[red]Unknown predictor: {predictor}[/red]")
        raise typer.Exit(1)
    if classifier not in VALID_CLASSIFIERS:
        console.print(f"[red]Unknown classifier: {classifier}[/red]")
        raise typer.Exit(1)
    if model not in VALID_MODELS:
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    console.print(f"\n[bold cyan]Calibration: {classifier} + {predictor} for {model}{suffix}[/bold cyan]")
    if dependency:
        console.print(f"  Dependency: afterok:{dependency}")
    if dry_run:
        console.print("[yellow]DRY RUN — scripts not submitted[/yellow]")

    _submit_one(predictor, classifier, model, dataset, dependency, dry_run, suffix=suffix)


@app.command()
def submit_all(
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="De novo model: alphanovo or instanovo"),
    ],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    prosit_dependency: Annotated[
        str | None,
        typer.Option("--prosit-dep", help="SLURM job ID for Prosit scoring completion"),
    ] = None,
    ptcm_dependency: Annotated[
        str | None,
        typer.Option("--ptcm-dep", help="SLURM job ID for PTCM scoring completion"),
    ] = None,
    extra_dep: Annotated[
        str | None,
        typer.Option("--extra-dep", help="Additional SLURM job ID all calibrations depend on"),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print scripts without submitting")] = False,
    suffix: Annotated[str, typer.Option("--suffix", help="Suffix for directory names")] = "",
) -> None:
    """Submit all 4 calibration jobs for a given model."""
    if model not in VALID_MODELS:
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    console.print(f"\n[bold cyan]Submitting all calibrations for {model}{suffix}[/bold cyan]")
    if dry_run:
        console.print("[yellow]DRY RUN — scripts not submitted[/yellow]")

    dep_map: dict[str, str | None] = {"prosit": prosit_dependency, "ptcm": ptcm_dependency}

    # Combine predictor dep with extra dep (e.g. FASTA mapping)
    def _combine_dep(predictor_dep: str | None) -> str | None:
        deps = [d for d in [predictor_dep, extra_dep] if d]
        return ":".join(deps) if deps else None

    for predictor in VALID_PREDICTORS:
        for classifier in VALID_CLASSIFIERS:
            _submit_one(
                predictor,
                classifier,
                model,
                dataset,
                dependency=_combine_dep(dep_map[predictor]),
                dry_run=dry_run,
                suffix=suffix,
            )


if __name__ == "__main__":
    app()
