#!/usr/bin/env python3
"""Submit parallel Winnow jobs that use original spectra for spectral matching."""

from __future__ import annotations

import subprocess
from pathlib import Path

import typer
from rich.console import Console

console = Console()
app = typer.Typer()

# Paths
WORKTREE = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark")
DATA_DIR = WORKTREE / "data" / "monodelphis"
SCRIPT_DIR = WORKTREE / "experiments" / "new_benchmark"
LOG_DIR = DATA_DIR / "logs"
JOB_DIR = SCRIPT_DIR / "jobs" / "generated"


def get_num_hdf_files() -> int:
    """Count number of HDF files."""
    hdf_dir = DATA_DIR / "hdf"
    return len(list(hdf_dir.glob("*.hdf")))


def create_job_script(
    file_idx: int,
    predictions_dir: Path,
    hdf_dir: Path,
    output_dir: Path,
) -> str:
    """Create SLURM job script content."""
    return f"""#!/bin/bash
#SBATCH --job-name=winnow_spec_{file_idx}
#SBATCH --output={LOG_DIR}/winnow_spec_{file_idx}_%j.out
#SBATCH --error={LOG_DIR}/winnow_spec_{file_idx}_%j.err
#SBATCH --time=2:00:00
#SBATCH --partition=p.hpcl8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

echo "Processing file {file_idx}"
echo "Time: $(date)"
echo "Node: $(hostname)"

cd {SCRIPT_DIR}

uv run python 03_winnow_scoring/run_winnow_with_spectra.py process-file \\
    --predictions-dir {predictions_dir} \\
    --hdf-dir {hdf_dir} \\
    --output-dir {output_dir} \\
    --file-idx {file_idx} \\
    --batch-size 50 \\
    --nce 30.0

echo "File {file_idx} complete"
echo "End time: $(date)"
"""


def create_merge_script(output_dir: Path) -> str:
    """Create merge job script."""
    return f"""#!/bin/bash
#SBATCH --job-name=winnow_merge
#SBATCH --output={LOG_DIR}/winnow_merge_%j.out
#SBATCH --error={LOG_DIR}/winnow_merge_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=p.hpcl8
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

echo "Merging calibrated files"
echo "Time: $(date)"

cd {SCRIPT_DIR}

uv run python 03_winnow_scoring/run_winnow_with_spectra.py merge \\
    --output-dir {output_dir}

echo "Merge complete"
echo "End time: $(date)"
"""


@app.command()
def submit():
    """Submit parallel Winnow jobs with spectral matching."""
    num_files = get_num_hdf_files()
    predictions_dir = DATA_DIR / "predictions_beam"
    hdf_dir = DATA_DIR / "hdf"
    output_dir = DATA_DIR / "winnow_beam_with_spectra"

    console.print("\n[bold cyan]Submitting Winnow Jobs with Spectra[/bold cyan]")
    console.print(f"  HDF files: {num_files}")
    console.print(f"  Predictions: {predictions_dir}")
    console.print(f"  Output: {output_dir}")
    console.print()

    # Ensure directories exist
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Submit per-file jobs
    job_ids = []
    for i in range(num_files):
        script_content = create_job_script(i, predictions_dir, hdf_dir, output_dir)
        script_path = JOB_DIR / f"winnow_spec_{i:04d}.sh"
        script_path.write_text(script_content)

        result = subprocess.run(
            ["sbatch", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode == 0:
            job_id = result.stdout.strip().split()[-1]
            job_ids.append(job_id)
            console.print(f"  Submitted file {i}: {job_id}")
        else:
            console.print(f"  [red]Failed to submit file {i}: {result.stderr}[/red]")

    console.print(f"\nSubmitted {len(job_ids)} jobs")

    # Submit merge job with dependency
    if job_ids:
        merge_script = create_merge_script(output_dir)
        merge_path = JOB_DIR / "winnow_spec_merge.sh"
        merge_path.write_text(merge_script)

        dep_str = ":".join(job_ids)
        result = subprocess.run(
            ["sbatch", f"--dependency=afterok:{dep_str}", str(merge_path)],
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode == 0:
            merge_job_id = result.stdout.strip().split()[-1]
            console.print(f"Submitted merge job: {merge_job_id}")
        else:
            console.print(f"[red]Failed to submit merge job: {result.stderr}[/red]")

    console.print(f"\n[green]Output will be in: {output_dir}[/green]")


if __name__ == "__main__":
    submit()
