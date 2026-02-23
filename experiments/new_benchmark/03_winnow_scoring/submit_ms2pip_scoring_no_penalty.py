#!/usr/bin/env python3
"""Submit MS2PIP scoring jobs to SLURM cluster.

This script submits parallel jobs to score predictions with MS2PIP Immuno-HCD,
one job per HDF file, and a final merge job.

Usage:
    uv run python 03_winnow_scoring/submit_ms2pip_scoring.py submit
    uv run python 03_winnow_scoring/submit_ms2pip_scoring.py status
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from rich.console import Console

console = Console()
app = typer.Typer()

# Default paths
DATA_DIR = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis")
EXPERIMENT_DIR = Path(
    "/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/experiments/new_benchmark"
)
JOBS_DIR = EXPERIMENT_DIR / "jobs" / "ms2pip"


def get_num_hdf_files(hdf_dir: Path) -> int:
    """Count HDF files."""
    return len(list(hdf_dir.glob("*.hdf")))


def create_process_job_script(
    file_idx: int,
    predictions_dir: Path,
    hdf_dir: Path,
    output_dir: Path,
    model: str = "Immuno-HCD",
) -> str:
    """Create SLURM job script for processing a single file."""
    return f"""#!/bin/bash
#SBATCH --job-name=ms2pip_{file_idx}
#SBATCH --partition=p.hpcl8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output={JOBS_DIR}/logs/ms2pip_{file_idx}_%j.out
#SBATCH --error={JOBS_DIR}/logs/ms2pip_{file_idx}_%j.err

set -e

echo "Starting MS2PIP scoring for file {file_idx}"
echo "Hostname: $(hostname)"
echo "Date: $(date)"

cd {EXPERIMENT_DIR}

# Ensure dependencies are installed
uv sync --quiet

uv run python 03_winnow_scoring/run_ms2pip_scoring.py process \\
    --predictions-dir {predictions_dir} \\
    --hdf-dir {hdf_dir} \\
    --output-dir {output_dir} \\
    --file-idx {file_idx} \\
    --model {model}

echo "Completed file {file_idx}"
echo "Date: $(date)"
"""


def create_merge_job_script(
    output_dir: Path,
    n_files: int,
    dependency_job_ids: list[str],
) -> str:
    """Create SLURM job script for merging all files."""
    dependency_str = ":".join(dependency_job_ids) if dependency_job_ids else ""

    return f"""#!/bin/bash
#SBATCH --job-name=ms2pip_merge
#SBATCH --partition=p.hpcl8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output={JOBS_DIR}/logs/ms2pip_merge_%j.out
#SBATCH --error={JOBS_DIR}/logs/ms2pip_merge_%j.err
{f"#SBATCH --dependency=afterok:{dependency_str}" if dependency_str else ""}

set -e

echo "Starting MS2PIP merge"
echo "Hostname: $(hostname)"
echo "Date: $(date)"
echo "Merging {n_files} files..."

cd {EXPERIMENT_DIR}

# Ensure dependencies are installed
uv sync --quiet

uv run python 03_winnow_scoring/run_ms2pip_scoring.py merge \\
    --output-dir {output_dir}

echo "Merge completed"
echo "Date: $(date)"
"""


@app.command()
def submit(
    predictions_dir: Annotated[Path, typer.Option("--predictions-dir", "-p", help="Predictions directory")] = DATA_DIR
    / "predictions_beam",
    hdf_dir: Annotated[Path, typer.Option("--hdf-dir", "-h", help="HDF files directory")] = DATA_DIR / "hdf",
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory")] = DATA_DIR
    / "ms2pip_scored",
    model: Annotated[str, typer.Option("--model", "-m", help="MS2PIP model")] = "Immuno-HCD",
    dry_run: Annotated[bool, typer.Option("--dry-run", "-n", help="Print jobs without submitting")] = False,
):
    """Submit MS2PIP scoring jobs to SLURM."""
    console.print("\n[bold cyan]MS2PIP Scoring - SLURM Submission[/bold cyan]")
    console.print(f"  Model: {model}")
    console.print(f"  Predictions: {predictions_dir}")
    console.print(f"  HDF dir: {hdf_dir}")
    console.print(f"  Output: {output_dir}")
    console.print()

    # Count files
    n_files = get_num_hdf_files(hdf_dir)
    console.print(f"[yellow]Found {n_files} HDF files to process[/yellow]")

    if n_files == 0:
        logger.error("No HDF files found!")
        sys.exit(1)

    # Create directories
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    (JOBS_DIR / "logs").mkdir(exist_ok=True)
    (JOBS_DIR / "scripts").mkdir(exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Submit processing jobs
    job_ids = []

    for file_idx in range(n_files):
        script_content = create_process_job_script(
            file_idx=file_idx,
            predictions_dir=predictions_dir,
            hdf_dir=hdf_dir,
            output_dir=output_dir,
            model=model,
        )

        script_path = JOBS_DIR / "scripts" / f"process_{file_idx}.sh"
        script_path.write_text(script_content)

        if dry_run:
            console.print(f"  [dim]Would submit: {script_path}[/dim]")
            job_ids.append(f"DRY_{file_idx}")
        else:
            result = subprocess.run(
                ["sbatch", str(script_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                # Extract job ID from "Submitted batch job 12345"
                job_id = result.stdout.strip().split()[-1]
                job_ids.append(job_id)
                console.print(f"  Submitted file {file_idx}: job {job_id}")
            else:
                logger.error(f"Failed to submit job for file {file_idx}: {result.stderr}")

    # Submit merge job
    merge_script = create_merge_job_script(
        output_dir=output_dir,
        n_files=n_files,
        dependency_job_ids=job_ids if not dry_run else [],
    )

    merge_script_path = JOBS_DIR / "scripts" / "merge.sh"
    merge_script_path.write_text(merge_script)

    if dry_run:
        console.print(f"\n  [dim]Would submit merge job: {merge_script_path}[/dim]")
    else:
        result = subprocess.run(
            ["sbatch", str(merge_script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            merge_job_id = result.stdout.strip().split()[-1]
            console.print(f"\n[green]Submitted merge job: {merge_job_id}[/green]")
            console.print(f"  Will run after all {n_files} processing jobs complete")
        else:
            logger.error(f"Failed to submit merge job: {result.stderr}")

    # Summary
    console.print(f"\n[bold green]Submitted {len(job_ids)} processing jobs + 1 merge job[/bold green]")
    console.print("  Monitor with: squeue -u $USER")
    console.print(f"  Logs in: {JOBS_DIR / 'logs'}")
    console.print(f"  Output will be in: {output_dir / 'all_scored.csv'}")


@app.command()
def status():
    """Check status of submitted jobs."""
    console.print("\n[bold cyan]MS2PIP Scoring Job Status[/bold cyan]\n")

    # Check queue
    result = subprocess.run(
        ["squeue", "-u", subprocess.getoutput("whoami"), "--name=ms2pip", "-o", "%.10i %.20j %.8T %.10M %.9l %.6D %R"],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode == 0 and result.stdout.strip():
        console.print("[yellow]Jobs in queue:[/yellow]")
        console.print(result.stdout)
    else:
        console.print("[green]No jobs currently in queue[/green]")

    # Check output
    output_dir = DATA_DIR / "ms2pip_scored"
    if output_dir.exists():
        scored_files = list(output_dir.glob("scored_file_*.csv"))
        merged_file = output_dir / "all_scored.csv"

        console.print("\n[yellow]Output status:[/yellow]")
        console.print(f"  Scored files: {len(scored_files)}")
        console.print(f"  Merged file exists: {merged_file.exists()}")

        if merged_file.exists():
            import pandas as pd

            df = pd.read_csv(merged_file)
            valid_sa = (df["ms2pip_spectral_angle"] > 0).sum()
            console.print(f"  Total predictions: {len(df):,}")
            console.print(f"  Valid spectral angles: {valid_sa:,} ({100 * valid_sa / len(df):.1f}%)")
            console.print(f"  Mean spectral angle: {df['ms2pip_spectral_angle'].mean():.4f}")


@app.command()
def cancel():
    """Cancel all MS2PIP scoring jobs."""
    result = subprocess.run(
        ["scancel", "--name=ms2pip"],
        capture_output=True,
        text=True,
        check=False,
    )
    result = subprocess.run(
        ["scancel", "--name=ms2pip_merge"],
        capture_output=True,
        text=True,
        check=False,
    )
    console.print("[yellow]Cancelled all MS2PIP jobs[/yellow]")


if __name__ == "__main__":
    app()
