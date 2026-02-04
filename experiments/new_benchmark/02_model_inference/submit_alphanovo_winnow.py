#!/usr/bin/env python3
"""Submit AlphaNovo inference with Winnow-compatible output.

This script runs AlphaNovo inference with beam search enabled and exports
predictions in a format compatible with Winnow calibration.

Usage:
    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark
    uv run experiments/new_benchmark/02_model_inference/submit_alphanovo_winnow.py submit
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from textwrap import dedent
from typing import Annotated

import typer
from rich.console import Console

console = Console()
app = typer.Typer()

# Paths
ALPHANOVO_DIR = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark")
MONODELPHIS_DIR = ALPHANOVO_DIR / "data" / "monodelphis"
HDF_DIR = MONODELPHIS_DIR / "hdf"
PREDICTIONS_DIR = MONODELPHIS_DIR / "predictions_winnow"
LOGS_DIR = MONODELPHIS_DIR / "logs"
CHECKPOINT_PATH = Path("/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/last.ckpt")

# Slurm partition
GPU_PARTITION = "p.hpcl8"


def submit_job(
    job_script: str,
    job_name: str,
    log_dir: Path,
    partition: str,
    time: str,
    memory: str,
    cpus: int,
    gpus: int = 0,
) -> str:
    """Submit a job to Slurm and return the job ID."""
    log_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "sbatch",
        f"--job-name={job_name}",
        f"--partition={partition}",
        f"--time={time}",
        f"--mem={memory}",
        f"--cpus-per-task={cpus}",
        f"--output={log_dir / f'{job_name}_%j.out'}",
        f"--error={log_dir / f'{job_name}_%j.err'}",
    ]

    if gpus > 0:
        cmd.append(f"--gres=gpu:{gpus}")

    result = subprocess.run(  # noqa: S603
        cmd,
        input=job_script,
        capture_output=True,
        text=True,
        check=True,
    )

    return result.stdout.strip().split()[-1]


def create_inference_script(
    hdf_dir: Path,
    output_dir: Path,
    checkpoint_path: Path,
    num_beams: int = 5,
    num_return_sequences: int = 5,
) -> str:
    """Create job script for AlphaNovo inference with Winnow export.

    Parameters
    ----------
    hdf_dir : Path
        Directory containing HDF input files.
    output_dir : Path
        Directory for output predictions.
    checkpoint_path : Path
        Path to the model checkpoint.
    num_beams : int
        Number of beams for beam search (default: 5).
    num_return_sequences : int
        Number of sequences to return per spectrum (default: 5).
        This determines the number of beam columns in Winnow output.
    """
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Running AlphaNovo inference with Winnow export"
        echo "Start time: $(date)"
        echo "Node: $(hostname)"
        echo "GPU info:"
        nvidia-smi

        cd {ALPHANOVO_DIR}

        HDF_DIR="{hdf_dir}"
        OUTPUT_DIR="{output_dir}"
        CHECKPOINT="{checkpoint_path}"

        mkdir -p "$OUTPUT_DIR"

        echo "HDF directory: $HDF_DIR"
        echo "Output directory: $OUTPUT_DIR"
        echo "Checkpoint: $CHECKPOINT"
        echo "Beam search config: num_beams={num_beams}, num_return_sequences={num_return_sequences}"

        # List input files
        echo "Input HDF files:"
        ls -la "$HDF_DIR"/*.hdf 2>/dev/null | wc -l
        echo "files found"

        # Run AlphaNovo inference with beam search and Winnow export
        # - num_return_sequences=5: Return top 5 beam candidates
        # - save_winnow=true: Export in Winnow-compatible format
        uv run python scripts/inference.py \\
            inference.model.checkpoint="$CHECKPOINT" \\
            inference.peak_path="$HDF_DIR" \\
            inference.output_path="$OUTPUT_DIR" \\
            inference.save_speclib=true \\
            inference.save_winnow=true \\
            model.dim_model=512 \\
            model.n_beams={num_beams} \\
            model.num_return_sequences={num_return_sequences} \\
            model.prediction_method=constrained \\
            logs.wandb.enable=false

        echo ""
        echo "AlphaNovo inference complete"
        echo "Output files:"
        ls -la "$OUTPUT_DIR"

        # Show sample of Winnow output
        echo ""
        echo "Sample of Winnow-compatible output:"
        head -3 "$OUTPUT_DIR"/*_winnow.csv 2>/dev/null || echo "No Winnow output found"

        echo ""
        echo "End time: $(date)"
    """)


@app.command()
def submit(
    partition: Annotated[
        str,
        typer.Option("--partition", "-p", help="Slurm partition for GPU jobs"),
    ] = GPU_PARTITION,
    num_beams: Annotated[
        int,
        typer.Option("--num-beams", "-b", help="Number of beams for beam search"),
    ] = 5,
    num_return_sequences: Annotated[
        int,
        typer.Option("--num-return-sequences", "-n", help="Number of sequences to return"),
    ] = 5,
    time: Annotated[
        str,
        typer.Option("--time", "-t", help="Job time limit (HH:MM:SS)"),
    ] = "24:00:00",
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print job script without submitting"),
    ] = False,
) -> str | None:
    """Submit AlphaNovo inference job with Winnow-compatible output."""
    console.print("[bold cyan]AlphaNovo Winnow-Compatible Inference[/bold cyan]")
    console.print(f"  HDF input: {HDF_DIR}")
    console.print(f"  Output: {PREDICTIONS_DIR}")
    console.print(f"  Checkpoint: {CHECKPOINT_PATH}")
    console.print(f"  Partition: {partition}")
    console.print(f"  Beam config: num_beams={num_beams}, num_return_sequences={num_return_sequences}")
    console.print()

    # Check inputs exist
    if not CHECKPOINT_PATH.exists():
        console.print(f"[red]Checkpoint not found: {CHECKPOINT_PATH}[/red]")
        raise typer.Exit(1)

    hdf_files = list(HDF_DIR.glob("*.hdf"))
    if not hdf_files:
        console.print(f"[red]No HDF files found in {HDF_DIR}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Found {len(hdf_files)} HDF files to process[/cyan]")

    # Create output directory
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    script = create_inference_script(
        HDF_DIR,
        PREDICTIONS_DIR,
        CHECKPOINT_PATH,
        num_beams=num_beams,
        num_return_sequences=num_return_sequences,
    )
    job_name = "alphanovo_winnow"

    if dry_run:
        console.print(f"\n[bold]Job: {job_name}[/bold]")
        console.print(script)
        return None

    job_id = submit_job(
        script,
        job_name,
        LOGS_DIR,
        partition=partition,
        time=time,
        memory="64G",
        cpus=8,
        gpus=1,
    )
    console.print(f"\n[green]Submitted {job_name}: {job_id}[/green]")
    console.print(f"[dim]Monitor with: squeue -j {job_id}[/dim]")
    console.print(f"[dim]Logs: {LOGS_DIR}/{job_name}_{job_id}.out[/dim]")
    return job_id


@app.command()
def status() -> None:
    """Check status of submitted jobs."""
    import getpass

    result = subprocess.run(  # noqa: S603
        ["squeue", "-u", getpass.getuser(), "--format=%.10i %.30j %.10P %.8T %.10M %.10l %.6D %R"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    console.print(result.stdout)


def main() -> None:
    """Run the CLI application."""
    app()


if __name__ == "__main__":
    main()
