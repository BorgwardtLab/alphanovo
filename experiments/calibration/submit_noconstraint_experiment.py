#!/usr/bin/env python3
"""Submit the unconstrained AlphaNovo experiment pipeline.

Orchestrates:
1. AlphaNovo inference WITHOUT mass constraints -> predictions_noconstraint/
2. FASTA mapping for unconstrained predictions
3. Prosit scoring (with suffix _noconstraint)
4. Calibration (Prosit + MLP, with suffix _noconstraint)
5. Analysis -> analysis_noconstraint/

Usage
-----
::

    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark

    # Dry run
    uv run python experiments/calibration/submit_noconstraint_experiment.py submit --dry-run

    # Submit everything
    uv run python experiments/calibration/submit_noconstraint_experiment.py submit
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

_CALIBRATION_DIR = Path(__file__).resolve().parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import (
    PARTITION_CPU,
    SCRIPT_DIR,
    WORKTREE,
    dataset_paths,
    submit_job,
)

console = Console()
app = typer.Typer(help="Submit unconstrained AlphaNovo experiment pipeline.")

SUFFIX = "_noconstraint"


@app.command()
def submit(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print plan without submitting")] = False,
    skip_inference: Annotated[bool, typer.Option("--skip-inference", help="Skip inference (already done)")] = False,
) -> None:
    """Submit the full unconstrained experiment pipeline."""
    paths = dataset_paths(dataset)

    console.print("\n[bold cyan]Unconstrained AlphaNovo Experiment[/bold cyan]")
    console.print(f"  Dataset: {dataset}")
    console.print(f"  Suffix: {SUFFIX}")
    console.print(f"  Predictions dir: {paths.root / f'predictions{SUFFIX}'}")
    console.print()

    # ---- Step 1: Inference ----
    inference_dep: str | None = None
    if skip_inference:
        console.print("[bold]Step 1: Inference — SKIPPED[/bold]")
    else:
        console.print("[bold]Step 1: AlphaNovo inference (--no-constraints)[/bold]")
        if dry_run:
            console.print("  [dim]Would run: submit_alphanovo_parallel_winnow.py submit --no-constraints[/dim]")
        else:
            result = subprocess.run(
                [
                    "uv",
                    "run",
                    "python",
                    str(SCRIPT_DIR / "02_model_inference" / "submit_alphanovo_parallel_winnow.py"),
                    "submit",
                    "--no-constraints",
                    "--dataset",
                    dataset,
                ],
                cwd=WORKTREE,
                capture_output=True,
                text=True,
                check=False,
            )
            console.print(result.stdout)
            if result.returncode != 0:
                console.print(f"[red]Inference submission failed: {result.stderr}[/red]")
                raise typer.Exit(1)

            job_ids = []
            for line in result.stdout.split("\n"):
                if "Submitted" in line and ":" in line:
                    parts = line.split()
                    for p in parts:
                        stripped = p.rstrip(":")
                        if stripped.isdigit():
                            job_ids.append(stripped)
                            break
            if job_ids:
                inference_dep = ":".join(job_ids)
                console.print(f"  [green]Inference jobs: {len(job_ids)} submitted[/green]")

    # ---- Step 2: FASTA mapping ----
    console.print("\n[bold]Step 2: FASTA mapping for unconstrained predictions[/bold]")
    fasta_script = f"""#!/bin/bash
#SBATCH --job-name=fasta_noconst
#SBATCH --partition={PARTITION_CPU}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output={paths.logs}/fasta_noconst_%j.out
#SBATCH --error={paths.logs}/fasta_noconst_%j.err

set -e
cd {WORKTREE}
uv sync --quiet
uv run python {SCRIPT_DIR}/04_fasta_mapping/run_fasta_mapping.py run \\
    --dataset {dataset} \\
    --model alphanovo \\
    --predictions-dir {paths.root / f"predictions{SUFFIX}"} \\
    --cache-name alphanovo{SUFFIX}_raw
"""

    fasta_dep: str | None = None
    if dry_run:
        console.print("  [dim]Would submit FASTA mapping job[/dim]")
    else:
        fasta_dep = submit_job(fasta_script, "FASTA mapping", after=inference_dep)

    # ---- Step 3: Prosit scoring ----
    console.print(f"\n[bold]Step 3: Prosit scoring (suffix={SUFFIX})[/bold]")
    if dry_run:
        console.print(f"  [dim]Would run: submit_scoring.py submit --model alphanovo --suffix {SUFFIX}[/dim]")
        prosit_last_dep = None
    else:
        result = subprocess.run(
            [
                "uv",
                "run",
                "python",
                str(SCRIPT_DIR / "03_calibration" / "winnow_prosit" / "submit_scoring.py"),
                "submit",
                "--model",
                "alphanovo",
                "--dataset",
                dataset,
                "--suffix",
                SUFFIX,
                *(["--dependency", inference_dep] if inference_dep else []),
            ],
            cwd=WORKTREE,
            capture_output=True,
            text=True,
            check=False,
        )
        console.print(result.stdout)
        if result.returncode != 0:
            console.print(f"[yellow]Prosit scoring submission issue: {result.stderr}[/yellow]")

        prosit_last_job_file = paths.root / f"prosit_scored_alphanovo{SUFFIX}" / ".last_job_id"
        prosit_last_dep = prosit_last_job_file.read_text().strip() if prosit_last_job_file.exists() else None

    # ---- Step 4: Calibration (Prosit + MLP) ----
    console.print(f"\n[bold]Step 4: Calibration (Prosit + MLP, suffix={SUFFIX})[/bold]")
    if dry_run:
        console.print(f"  [dim]Would run: submit_calibration.py submit --model alphanovo --suffix {SUFFIX}[/dim]")
        cal_last_deps = []
    else:
        cal_deps = [d for d in [prosit_last_dep, fasta_dep] if d]
        result = subprocess.run(
            [
                "uv",
                "run",
                "python",
                str(SCRIPT_DIR / "03_calibration" / "submit_calibration.py"),
                "submit",
                "--model",
                "alphanovo",
                "--dataset",
                dataset,
                "--suffix",
                SUFFIX,
                *(["--dependency", ":".join(cal_deps)] if cal_deps else []),
            ],
            cwd=WORKTREE,
            capture_output=True,
            text=True,
            check=False,
        )
        console.print(result.stdout)
        if result.returncode != 0:
            console.print(f"[yellow]Calibration submission issue: {result.stderr}[/yellow]")

        cal_last_deps = []
        for line in result.stdout.split("\n"):
            parts = line.strip().split(":")
            if len(parts) == 2 and parts[1].strip().isdigit():
                cal_last_deps.append(parts[1].strip())

    # ---- Step 5: Analysis ----
    console.print(f"\n[bold]Step 5: Analysis (output_dir=analysis{SUFFIX})[/bold]")
    analysis_script = f"""#!/bin/bash
#SBATCH --job-name=analysis_noconst
#SBATCH --partition={PARTITION_CPU}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output={paths.logs}/analysis_noconst_%j.out
#SBATCH --error={paths.logs}/analysis_noconst_%j.err

set -e
cd {WORKTREE}
uv sync --quiet
uv run python {SCRIPT_DIR}/05_analysis/run_all.py \\
    --dataset {dataset} \\
    --output-dir analysis{SUFFIX} \\
    --alphanovo-key alphanovo{SUFFIX}
"""

    if dry_run:
        console.print(f"  [dim]Would submit analysis job[/dim]")
    else:
        all_deps = cal_last_deps.copy()
        if fasta_dep:
            all_deps.append(fasta_dep)
        submit_job(analysis_script, "Analysis", after=all_deps or None)

    console.print(f"\n[bold green]Pipeline {'planned' if dry_run else 'submitted'}![/bold green]")


if __name__ == "__main__":
    app()
