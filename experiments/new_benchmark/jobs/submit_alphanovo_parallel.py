#!/usr/bin/env python3
"""Submit AlphaNovo inference jobs in parallel - one job per HDF file.

This script:
1. Submits one job per HDF file, distributed round-robin across partitions
2. Runs inference with small batch sizes
3. Combines results at the end

Usage:
    uv run experiments/new_benchmark/submit_alphanovo_parallel.py submit-all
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
HDF_DIR = ALPHANOVO_DIR / "monodelphis" / "hdf"
PREDICTIONS_DIR = ALPHANOVO_DIR / "monodelphis" / "predictions"
LOGS_DIR = ALPHANOVO_DIR / "monodelphis" / "logs"
CHECKPOINT_PATH = Path("/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/last.ckpt")

# GPU partitions to use
GPU_PARTITIONS = ["p.hpcl8", "p.hpcl93", "p.hpcl91"]

# Inference settings
BATCH_SIZE = 32  # Small batch size to avoid GPU memory issues


def submit_job(  # noqa: PLR0913
    job_script: str,
    job_name: str,
    log_dir: Path,
    partition: str,
    time: str,
    memory: str,
    cpus: int,
    gpus: int = 0,
    dependency: str | None = None,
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

    if dependency:
        cmd.append(f"--dependency={dependency}")

    result = subprocess.run(  # noqa: S603
        cmd,
        input=job_script,
        capture_output=True,
        text=True,
        check=True,
    )

    return result.stdout.strip().split()[-1]


def create_single_file_inference_script(
    hdf_file: Path,
    output_dir: Path,
    checkpoint_path: Path,
    batch_size: int,
    file_index: int,
) -> str:
    """Create job script for AlphaNovo inference on a single HDF file."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Running AlphaNovo inference (file {file_index}: {hdf_file.name})"
        echo "Start time: $(date)"
        echo "Node: $(hostname)"
        echo "GPU info:"
        nvidia-smi

        cd {ALPHANOVO_DIR}

        OUTPUT_DIR="{output_dir}"
        CHECKPOINT="{checkpoint_path}"
        HDF_FILE="{hdf_file}"

        mkdir -p "$OUTPUT_DIR"

        echo "Processing: $HDF_FILE"

        # Run AlphaNovo inference with small batch size
        uv run python scripts/inference.py \\
            inference.model.checkpoint="$CHECKPOINT" \\
            inference.peak_path="$HDF_FILE" \\
            inference.output_path="$OUTPUT_DIR" \\
            inference.save_speclib=false \\
            model.dim_model=512 \\
            loaders.val.batch_size={batch_size} \\
            logs.wandb.enable=false

        # Rename output to include file index
        BASENAME=$(basename "$HDF_FILE" .hdf)
        if [ -f "$OUTPUT_DIR/${{BASENAME}}_predictions.csv" ]; then
            mv "$OUTPUT_DIR/${{BASENAME}}_predictions.csv" "$OUTPUT_DIR/predictions_file_{file_index}.csv"
            echo "Created: $OUTPUT_DIR/predictions_file_{file_index}.csv"
        fi

        echo "File {file_index} complete"
        echo "End time: $(date)"
    """)


def create_combine_results_script(
    output_dir: Path,
    num_files: int,
) -> str:
    """Create job script to combine all prediction results."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Combining AlphaNovo predictions"
        echo "Start time: $(date)"

        OUTPUT_DIR="{output_dir}"
        FINAL_OUTPUT="$OUTPUT_DIR/alphanovo_predictions.csv"

        cd "$OUTPUT_DIR"

        # Check all files exist
        MISSING=0
        for i in $(seq 0 {num_files - 1}); do
            if [ ! -f "predictions_file_$i.csv" ]; then
                echo "WARNING: Missing predictions_file_$i.csv"
                MISSING=$((MISSING + 1))
            fi
        done

        if [ $MISSING -gt 0 ]; then
            echo "WARNING: $MISSING files missing, combining available files"
        fi

        # Combine: take header from first available file, then data from all files
        FIRST_FILE=$(ls predictions_file_*.csv 2>/dev/null | head -1)
        if [ -z "$FIRST_FILE" ]; then
            echo "ERROR: No prediction files found"
            exit 1
        fi

        head -1 "$FIRST_FILE" > "$FINAL_OUTPUT"
        for f in predictions_file_*.csv; do
            tail -n +2 "$f" >> "$FINAL_OUTPUT"
        done

        echo "Combined predictions saved to: $FINAL_OUTPUT"
        wc -l "$FINAL_OUTPUT"
        head -3 "$FINAL_OUTPUT"

        echo "End time: $(date)"
    """)


@app.command()
def submit_all(
    partitions: Annotated[
        str,
        typer.Option("--partitions", "-p", help="Comma-separated GPU partitions"),
    ] = ",".join(GPU_PARTITIONS),
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", "-b", help="Batch size for inference"),
    ] = BATCH_SIZE,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job scripts without submitting"),
    ] = False,
) -> None:
    """Submit parallel AlphaNovo inference - one job per HDF file."""
    partition_list = [p.strip() for p in partitions.split(",")]

    console.print("[bold cyan]AlphaNovo Parallel Pipeline (1 job per file)[/bold cyan]")
    console.print(f"  HDF directory: {HDF_DIR}")
    console.print(f"  Predictions: {PREDICTIONS_DIR}")
    console.print(f"  Checkpoint: {CHECKPOINT_PATH}")
    console.print(f"  Partitions: {partition_list}")
    console.print(f"  Batch size: {batch_size}")
    console.print()

    # Check checkpoint exists
    if not CHECKPOINT_PATH.exists():
        console.print(f"[red]Checkpoint not found: {CHECKPOINT_PATH}[/red]")
        raise typer.Exit(1)

    # Get all HDF files
    hdf_files = sorted(HDF_DIR.glob("*.hdf"))
    if not hdf_files:
        console.print(f"[red]No HDF files found in {HDF_DIR}[/red]")
        raise typer.Exit(1)

    console.print(f"Found {len(hdf_files)} HDF files - submitting one job per file")

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    # Submit one job per HDF file, round-robin across partitions
    console.print("\n[bold]Submitting inference jobs[/bold]")
    job_ids = []

    for i, hdf_file in enumerate(hdf_files):
        partition = partition_list[i % len(partition_list)]

        script = create_single_file_inference_script(hdf_file, PREDICTIONS_DIR, CHECKPOINT_PATH, batch_size, i)
        job_name = f"alphanovo_f{i}"

        if dry_run:
            console.print(f"  [{partition}] {hdf_file.name} -> [dim]Would submit: {job_name}[/dim]")
        else:
            job_id = submit_job(
                script,
                job_name,
                LOGS_DIR,
                partition=partition,
                time="02:00:00",  # 2 hours per file should be plenty
                memory="32G",
                cpus=4,
                gpus=1,
            )
            job_ids.append(job_id)
            console.print(f"  [{partition}] {hdf_file.name} -> [green]{job_name}: {job_id}[/green]")

    # Submit combine job (depends on all inference jobs)
    console.print("\n[bold]Submitting combine job[/bold]")

    script = create_combine_results_script(PREDICTIONS_DIR, len(hdf_files))
    job_name = "alphanovo_combine"

    if dry_run:
        console.print(f"  [dim]Would submit: {job_name}[/dim]")
    else:
        # Use a CPU partition for combining
        cpu_partition = partition_list[0].replace("g", "c") if "g" in partition_list[0] else partition_list[0]
        dependency = "afterok:" + ":".join(job_ids) if job_ids else None
        job_id = submit_job(
            script,
            job_name,
            LOGS_DIR,
            partition=cpu_partition,
            time="01:00:00",
            memory="16G",
            cpus=2,
            gpus=0,
            dependency=dependency,
        )
        console.print(f"  [green]Submitted {job_name}: {job_id}[/green]")

    console.print(f"\n[bold green]Submitted {len(job_ids)} inference jobs + 1 combine job![/bold green]")


@app.command()
def status() -> None:
    """Check status of submitted jobs."""
    import getpass

    result = subprocess.run(  # noqa: S603
        ["squeue", "-u", getpass.getuser(), "--format=%.10i %.20j %.10P %.8T %.10M %.10l"],  # noqa: S607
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
