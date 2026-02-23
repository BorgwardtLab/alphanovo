#!/usr/bin/env python3
"""Submit parallel MS2PIP Winnow jobs for AlphaNovo predictions.

Uses MS2PIP Immuno-HCD model for non-tryptic peptides.

Usage:
    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark
    uv run python experiments/new_benchmark/03_winnow_scoring/submit_ms2pip_alphanovo.py submit
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from textwrap import dedent

import typer
from rich.console import Console

console = Console()
app = typer.Typer()

# Paths
WORKTREE = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark")
DATA_DIR = WORKTREE / "data" / "monodelphis"
SCRIPT_DIR = WORKTREE / "experiments" / "new_benchmark"
HDF_DIR = DATA_DIR / "hdf"
PREDICTIONS_DIR = DATA_DIR / "predictions_winnow"
OUTPUT_DIR = DATA_DIR / "ms2pip_alphanovo"
LOG_DIR = DATA_DIR / "logs"

# MS2PIP settings
MODEL = "Immuno-HCD"
PARTITION = "p.hpcl8"


def get_num_hdf_files() -> int:
    """Count number of HDF files."""
    return len(list(HDF_DIR.glob("*.hdf")))


def create_job_script(file_idx: int) -> str:
    """Create SLURM job script for MS2PIP scoring."""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ms2pip_an_{file_idx}
        #SBATCH --output={LOG_DIR}/ms2pip_an_{file_idx}_%j.out
        #SBATCH --error={LOG_DIR}/ms2pip_an_{file_idx}_%j.err
        #SBATCH --time=02:00:00
        #SBATCH --partition={PARTITION}
        #SBATCH --cpus-per-task=8
        #SBATCH --mem=32G

        echo "Processing AlphaNovo file {file_idx} with MS2PIP {MODEL}"
        echo "Time: $(date)"
        echo "Node: $(hostname)"

        cd {SCRIPT_DIR}

        uv run python 03_winnow_scoring/run_ms2pip_scoring.py process \\
            --predictions-dir {PREDICTIONS_DIR} \\
            --hdf-dir {HDF_DIR} \\
            --output-dir {OUTPUT_DIR} \\
            --file-idx {file_idx} \\
            --model {MODEL} \\
            --processes 8

        echo "File {file_idx} complete"
        echo "End time: $(date)"
    """)


def create_merge_script() -> str:
    """Create merge job script."""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ms2pip_merge
        #SBATCH --output={LOG_DIR}/ms2pip_an_merge_%j.out
        #SBATCH --error={LOG_DIR}/ms2pip_an_merge_%j.err
        #SBATCH --time=00:30:00
        #SBATCH --partition={PARTITION}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=32G

        echo "Merging MS2PIP scored files"
        echo "Time: $(date)"

        cd {SCRIPT_DIR}

        uv run python 03_winnow_scoring/run_ms2pip_scoring.py merge \\
            --output-dir {OUTPUT_DIR}

        echo "Merge complete"
        echo "End time: $(date)"
    """)


@app.command()
def submit(
    dependency: str | None = typer.Option(None, "--dependency", "-d", help="SLURM job dependency (afterok:JOBID)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print scripts without submitting"),
):
    """Submit parallel MS2PIP scoring jobs for AlphaNovo predictions."""
    num_files = get_num_hdf_files()

    console.print("\n[bold cyan]MS2PIP Winnow Scoring - AlphaNovo[/bold cyan]")
    console.print(f"  Model: {MODEL}")
    console.print(f"  Predictions: {PREDICTIONS_DIR}")
    console.print(f"  HDF files: {num_files}")
    console.print(f"  Output: {OUTPUT_DIR}")
    if dependency:
        console.print(f"  Dependency: afterok:{dependency}")
    console.print()

    # Ensure directories exist
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Submit per-file jobs
    job_ids = []
    for i in range(num_files):
        script = create_job_script(i)

        if dry_run:
            console.print(f"[dim]Would submit file {i}[/dim]")
            continue

        cmd = ["sbatch"]
        if dependency:
            cmd.append(f"--dependency=afterok:{dependency}")

        result = subprocess.run(
            cmd,
            input=script,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode == 0:
            job_id = result.stdout.strip().split()[-1]
            job_ids.append(job_id)
            console.print(f"  Submitted file {i}: {job_id}")
        else:
            console.print(f"  [red]Failed file {i}: {result.stderr}[/red]")

    if dry_run:
        return

    console.print(f"\nSubmitted {len(job_ids)} jobs")

    # Submit merge job with dependency on all scoring jobs
    if job_ids:
        merge_script = create_merge_script()
        dep_str = ":".join(job_ids)

        result = subprocess.run(
            ["sbatch", f"--dependency=afterok:{dep_str}"],
            input=merge_script,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode == 0:
            merge_job_id = result.stdout.strip().split()[-1]
            console.print(f"Submitted merge job: {merge_job_id}")
        else:
            console.print(f"[red]Failed merge job: {result.stderr}[/red]")

    console.print(f"\n[green]Output will be in: {OUTPUT_DIR}[/green]")


@app.command()
def status():
    """Check status of MS2PIP jobs."""
    import getpass

    console.print("\n[bold cyan]MS2PIP AlphaNovo Job Status[/bold cyan]\n")

    # Check running jobs
    result = subprocess.run(
        ["squeue", "-u", getpass.getuser(), "-n", "ms2pip_an,ms2pip_merge"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stdout.strip():
        console.print("[bold]Running Jobs:[/bold]")
        console.print(result.stdout)
    else:
        console.print("No MS2PIP jobs running")

    # Check output files
    console.print("\n[bold]Output Files:[/bold]")
    scored_files = list(OUTPUT_DIR.glob("scored_file_*.csv"))
    console.print(f"  Completed: {len(scored_files)} / {get_num_hdf_files()}")

    if (OUTPUT_DIR / "all_scored.csv").exists():
        console.print("  [green]Merged file exists[/green]")


if __name__ == "__main__":
    app()
