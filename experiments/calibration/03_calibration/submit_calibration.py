#!/usr/bin/env python3
"""SLURM submission for calibration: Prosit + MLP.

Submits a single job running ``calibrate.py calibrate`` for a given
de novo model.

Usage
-----
::

    uv run python experiments/calibration/03_calibration/submit_calibration.py \
        submit --model alphanovo

    uv run python experiments/calibration/03_calibration/submit_calibration.py \
        submit --model instanovo --dependency 12345
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

_CALIBRATION_DIR = Path(__file__).resolve().parent
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))
from common import (
    PARTITION_CPU,
    SCRIPT_DIR,
    VALID_MODELS,
    WORKTREE,
    dataset_paths,
    submit_job,
)

console = Console()
app = typer.Typer()

_CALIBRATE_SCRIPT = SCRIPT_DIR / "03_calibration" / "calibrate.py"


def _submit_one(
    model: str,
    dataset: str,
    dependency: str | None,
    dry_run: bool,
    suffix: str = "",
) -> str | None:
    """Submit a single calibration job (Prosit + MLP).

    Parameters
    ----------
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

    tag = f"mlp_prosit_{model}{suffix}"
    output_dir = paths.root / f"winnow_prosit_{model}{suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = paths.root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    job_script = f"""#!/bin/bash
#SBATCH --job-name=cal_{tag}
#SBATCH --partition={PARTITION_CPU}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output={logs_dir}/cal_{tag}_%j.out
#SBATCH --error={logs_dir}/cal_{tag}_%j.err

set -e
cd {SCRIPT_DIR}
uv sync --extra calibration --quiet
uv run --extra calibration python {_CALIBRATE_SCRIPT} calibrate \\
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
    """Submit a calibration job (Prosit + MLP)."""
    if model not in VALID_MODELS:
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    console.print(f"\n[bold cyan]Calibration: MLP + Prosit for {model}{suffix}[/bold cyan]")
    if dependency:
        console.print(f"  Dependency: afterok:{dependency}")
    if dry_run:
        console.print("[yellow]DRY RUN — scripts not submitted[/yellow]")

    _submit_one(model, dataset, dependency, dry_run, suffix=suffix)


if __name__ == "__main__":
    app()
