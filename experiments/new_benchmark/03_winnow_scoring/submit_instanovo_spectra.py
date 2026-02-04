#!/usr/bin/env python3
"""Submit parallel jobs to compute spectral angles for InstaNovo."""

from __future__ import annotations

import subprocess
from pathlib import Path

from rich.console import Console

console = Console()

WORKTREE = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark")
DATA_DIR = WORKTREE / "data" / "monodelphis"
SCRIPT_DIR = WORKTREE / "experiments" / "new_benchmark"
LOG_DIR = DATA_DIR / "logs"
JOB_DIR = SCRIPT_DIR / "jobs" / "generated"

INPUT_FILE = DATA_DIR / "winnow_results" / "instanovo" / "preprocessed_predictions.csv"
OUTPUT_DIR = DATA_DIR / "instanovo_with_spectra"
CHUNK_SIZE = 20000


def count_rows(path: Path) -> int:
    """Count rows in CSV file."""
    with open(path) as f:
        return sum(1 for _ in f) - 1  # Subtract header


def create_job_script(chunk_idx: int, chunk_start: int) -> str:
    """Create SLURM job script."""
    return f"""#!/bin/bash
#SBATCH --job-name=in_spec_{chunk_idx}
#SBATCH --output={LOG_DIR}/instanovo_spec_{chunk_idx}_%j.out
#SBATCH --error={LOG_DIR}/instanovo_spec_{chunk_idx}_%j.err
#SBATCH --time=2:00:00
#SBATCH --partition=p.hpcl8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

echo "Processing InstaNovo chunk {chunk_idx} (rows {chunk_start}-{chunk_start + CHUNK_SIZE})"
echo "Time: $(date)"
echo "Node: $(hostname)"

cd {SCRIPT_DIR}

uv run python 03_winnow_scoring/run_instanovo_with_spectra.py process \\
    --input {INPUT_FILE} \\
    --output {OUTPUT_DIR}/chunk_{chunk_idx:04d}.csv \\
    --chunk-start {chunk_start} \\
    --chunk-size {CHUNK_SIZE} \\
    --batch-size 50 \\
    --nce 30.0

echo "Chunk {chunk_idx} complete"
echo "End time: $(date)"
"""


def create_merge_script() -> str:
    """Create merge job script."""
    return f"""#!/bin/bash
#SBATCH --job-name=in_merge
#SBATCH --output={LOG_DIR}/instanovo_merge_%j.out
#SBATCH --error={LOG_DIR}/instanovo_merge_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=p.hpcl8
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

echo "Merging InstaNovo spectral results"
echo "Time: $(date)"

cd {SCRIPT_DIR}

uv run python 03_winnow_scoring/run_instanovo_with_spectra.py merge \\
    --output-dir {OUTPUT_DIR}

echo "Merge complete"
echo "End time: $(date)"
"""


def main():
    console.print("\n[bold cyan]Submit InstaNovo Spectral Angle Jobs[/bold cyan]\n")

    # Count total rows
    total_rows = count_rows(INPUT_FILE)
    n_chunks = (total_rows + CHUNK_SIZE - 1) // CHUNK_SIZE

    console.print(f"  Input: {INPUT_FILE}")
    console.print(f"  Total rows: {total_rows:,}")
    console.print(f"  Chunk size: {CHUNK_SIZE:,}")
    console.print(f"  Jobs to submit: {n_chunks}")
    console.print()

    # Ensure directories
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Submit chunk jobs
    job_ids = []
    for i in range(n_chunks):
        chunk_start = i * CHUNK_SIZE
        script = create_job_script(i, chunk_start)
        script_path = JOB_DIR / f"instanovo_spec_{i:04d}.sh"
        script_path.write_text(script)

        result = subprocess.run(
            ["sbatch", str(script_path)],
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

    console.print(f"\nSubmitted {len(job_ids)} jobs")

    # Submit merge job
    if job_ids:
        merge_script = create_merge_script()
        merge_path = JOB_DIR / "instanovo_spec_merge.sh"
        merge_path.write_text(merge_script)

        dep_str = ":".join(job_ids)
        result = subprocess.run(
            ["sbatch", f"--dependency=afterok:{dep_str}", str(merge_path)],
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


if __name__ == "__main__":
    main()
