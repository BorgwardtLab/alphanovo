#!/usr/bin/env python3
"""Submit parallel MS2PIP Winnow jobs for InstaNovo predictions.

Uses MS2PIP Immuno-HCD model for non-tryptic peptides.

Usage:
    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark
    uv run python experiments/new_benchmark/03_winnow_scoring/submit_ms2pip_instanovo.py submit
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
INPUT_FILE = DATA_DIR / "winnow_results" / "instanovo" / "preprocessed_predictions.csv"
OUTPUT_DIR = DATA_DIR / "ms2pip_instanovo"
LOG_DIR = DATA_DIR / "logs"

# MS2PIP settings
MODEL = "Immuno-HCD"
PARTITION = "p.hpcl8"
CHUNK_SIZE = 20000


def count_rows(path: Path) -> int:
    """Count rows in CSV file."""
    with open(path) as f:
        return sum(1 for _ in f) - 1  # Subtract header


def create_job_script(chunk_idx: int, chunk_start: int) -> str:
    """Create SLURM job script."""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ms2pip_in_{chunk_idx}
        #SBATCH --output={LOG_DIR}/ms2pip_in_{chunk_idx}_%j.out
        #SBATCH --error={LOG_DIR}/ms2pip_in_{chunk_idx}_%j.err
        #SBATCH --time=02:00:00
        #SBATCH --partition={PARTITION}
        #SBATCH --cpus-per-task=8
        #SBATCH --mem=32G

        echo "Processing InstaNovo chunk {chunk_idx} (rows {chunk_start}-{chunk_start + CHUNK_SIZE}) with MS2PIP {MODEL}"
        echo "Time: $(date)"
        echo "Node: $(hostname)"

        cd {SCRIPT_DIR}

        uv run python 03_winnow_scoring/run_ms2pip_instanovo.py process \\
            --input {INPUT_FILE} \\
            --output {OUTPUT_DIR}/chunk_{chunk_idx:04d}.csv \\
            --chunk-start {chunk_start} \\
            --chunk-size {CHUNK_SIZE} \\
            --model {MODEL} \\
            --processes 8

        echo "Chunk {chunk_idx} complete"
        echo "End time: $(date)"
    """)


def create_merge_script() -> str:
    """Create merge job script."""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ms2pip_in_merge
        #SBATCH --output={LOG_DIR}/ms2pip_in_merge_%j.out
        #SBATCH --error={LOG_DIR}/ms2pip_in_merge_%j.err
        #SBATCH --time=00:30:00
        #SBATCH --partition={PARTITION}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=32G

        echo "Merging InstaNovo MS2PIP scored files"
        echo "Time: $(date)"

        cd {SCRIPT_DIR}

        uv run python 03_winnow_scoring/run_ms2pip_instanovo.py merge \\
            --output-dir {OUTPUT_DIR}

        echo "Merge complete"
        echo "End time: $(date)"
    """)


@app.command()
def submit(
    dry_run: bool = typer.Option(False, "--dry-run", help="Print scripts without submitting"),
):
    """Submit parallel MS2PIP scoring jobs for InstaNovo predictions."""
    if not INPUT_FILE.exists():
        console.print(f"[red]Input file not found: {INPUT_FILE}[/red]")
        raise typer.Exit(1)

    total_rows = count_rows(INPUT_FILE)
    n_chunks = (total_rows + CHUNK_SIZE - 1) // CHUNK_SIZE

    console.print("\n[bold cyan]MS2PIP Winnow Scoring - InstaNovo[/bold cyan]")
    console.print(f"  Model: {MODEL}")
    console.print(f"  Input: {INPUT_FILE}")
    console.print(f"  Total rows: {total_rows:,}")
    console.print(f"  Chunk size: {CHUNK_SIZE:,}")
    console.print(f"  Jobs: {n_chunks}")
    console.print(f"  Output: {OUTPUT_DIR}")
    console.print()

    # Ensure directories exist
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Submit chunk jobs
    job_ids = []
    for i in range(n_chunks):
        chunk_start = i * CHUNK_SIZE
        script = create_job_script(i, chunk_start)

        if dry_run:
            console.print(f"[dim]Would submit chunk {i}[/dim]")
            continue

        result = subprocess.run(
            ["sbatch"],
            input=script,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode == 0:
            job_id = result.stdout.strip().split()[-1]
            job_ids.append(job_id)
            console.print(f"  Submitted chunk {i}: {job_id}")
        else:
            console.print(f"  [red]Failed chunk {i}: {result.stderr}[/red]")

    if dry_run:
        return

    console.print(f"\nSubmitted {len(job_ids)} jobs")

    # Submit merge job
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
            merge_id = result.stdout.strip().split()[-1]
            console.print(f"Submitted merge job: {merge_id}")
        else:
            console.print(f"[red]Failed merge job: {result.stderr}[/red]")

    console.print(f"\n[green]Output will be in: {OUTPUT_DIR}[/green]")


@app.command()
def status():
    """Check status of MS2PIP InstaNovo jobs."""
    import getpass

    console.print("\n[bold cyan]MS2PIP InstaNovo Job Status[/bold cyan]\n")

    result = subprocess.run(
        ["squeue", "-u", getpass.getuser(), "-n", "ms2pip_in,ms2pip_in_merge"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stdout.strip():
        console.print("[bold]Running Jobs:[/bold]")
        console.print(result.stdout)
    else:
        console.print("No MS2PIP InstaNovo jobs running")

    console.print("\n[bold]Output Files:[/bold]")
    chunk_files = list(OUTPUT_DIR.glob("chunk_*.csv"))
    console.print(f"  Chunk files: {len(chunk_files)}")

    if (OUTPUT_DIR / "all_calibrated.csv").exists():
        console.print("  [green]Merged file exists[/green]")


if __name__ == "__main__":
    app()
