#!/usr/bin/env python3
"""Submit parallel SLURM jobs for Koina MS2 scoring using local server."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

console = Console()
app = typer.Typer()

BASE_DIR = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark")
DATA_DIR = BASE_DIR / "data" / "monodelphis"
EXPERIMENT_DIR = BASE_DIR / "experiments" / "new_benchmark"
HDF_DIR = DATA_DIR / "hdf"
PREDICTIONS_DIR = DATA_DIR / "predictions_beam"
KOINA_DIR = DATA_DIR / "koina_server"
SERVER_INFO_FILE = KOINA_DIR / "server_info.txt"


def get_koina_url() -> str:
    if not SERVER_INFO_FILE.exists():
        raise FileNotFoundError("Server info not found. Start server first.")
    with open(SERVER_INFO_FILE) as f:
        for line in f:
            if line.startswith("KOINA_URL="):
                return line.strip().split("=", 1)[1]
    raise ValueError("KOINA_URL not found")


@app.command()
def submit(
    model: Annotated[str, typer.Option("--model", "-m")] = "Prosit_2020_intensity_HCD",
    collision_energy: Annotated[float, typer.Option("--ce")] = 30.0,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b")] = 500,
):
    """Submit parallel scoring jobs using local Koina server."""
    console.print("\n[bold cyan]Koina Scoring - Local Server[/bold cyan]")
    console.print(f"  Model: {model}")

    try:
        koina_url = get_koina_url()
        console.print(f"  Koina URL: {koina_url}")
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    hdf_files = sorted(HDF_DIR.glob("*.hdf"))
    n_files = len(hdf_files)
    console.print(f"  Found {n_files} HDF files")

    output_dir = DATA_DIR / f"koina_{model.lower()}"
    output_dir.mkdir(exist_ok=True)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    job_script = f"""#!/bin/bash
#SBATCH --job-name=koina_score
#SBATCH --partition=p.hpcl8
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-{n_files - 1}
#SBATCH --output={logs_dir}/score_%a_%j.out
#SBATCH --error={logs_dir}/score_%a_%j.err

set -e
cd {EXPERIMENT_DIR}
uv sync --quiet
uv run python 03_winnow_scoring/run_koina_scoring.py process \\
    --predictions-dir {PREDICTIONS_DIR} \\
    --hdf-dir {HDF_DIR} \\
    --output-dir {output_dir} \\
    --file-idx ${{SLURM_ARRAY_TASK_ID}} \\
    --model {model} \\
    --ce {collision_energy} \\
    --batch-size {batch_size} \\
    --koina-url "{koina_url}"
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False) as f:
        f.write(job_script)
        job_path = f.name

    try:
        result = subprocess.run(["sbatch", job_path], capture_output=True, text=True, check=False)
        if result.returncode == 0:
            console.print(f"[green]Submitted![/green] {result.stdout.strip()}")
        else:
            console.print(f"[red]Failed:[/red] {result.stderr}")
            sys.exit(1)
    finally:
        os.unlink(job_path)


@app.command()
def status():
    """Check status of Koina server and jobs."""
    console.print("\n[bold cyan]Koina Status[/bold cyan]\n")
    if SERVER_INFO_FILE.exists():
        console.print("[bold]Server Info:[/bold]")
        console.print(SERVER_INFO_FILE.read_text())
    result = subprocess.run(
        ["squeue", "-u", os.environ.get("USER", "hartout"), "-n", "koina_server,koina_score"],
        capture_output=True,
        text=True,
        check=False,
    )
    console.print("[bold]Jobs:[/bold]")
    console.print(result.stdout if result.stdout.strip() else "  No Koina jobs running")


if __name__ == "__main__":
    app()
