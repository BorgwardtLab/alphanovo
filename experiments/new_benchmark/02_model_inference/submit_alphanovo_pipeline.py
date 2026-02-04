#!/usr/bin/env python3
"""Submit AlphaNovo pipeline jobs to Slurm.

This script orchestrates:
1. mzML to HDF conversion job (on CPU partition)
2. AlphaNovo inference job (on GPU partition with H100)

Usage:
    uv run experiments/new_benchmark/submit_alphanovo_pipeline.py submit-all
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
MZML_DIR = Path("/fs/pool/pool-hartout/Documents/Git/Instanovo/monodelphis/mzml")
MONODELPHIS_DIR = ALPHANOVO_DIR / "data" / "monodelphis"
HDF_DIR = MONODELPHIS_DIR / "hdf"
PREDICTIONS_DIR = MONODELPHIS_DIR / "predictions"
LOGS_DIR = MONODELPHIS_DIR / "logs"
CHECKPOINT_PATH = Path("/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/last.ckpt")

# Slurm partitions
CPU_PARTITION = "p.hpcl94c"
GPU_PARTITION = "p.hpcl94g"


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


def create_mzml_to_hdf_script(mzml_dir: Path, output_dir: Path) -> str:
    """Create job script for mzML to HDF conversion."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Converting mzML files to HDF format"
        echo "Start time: $(date)"
        echo "Node: $(hostname)"

        cd {ALPHANOVO_DIR}

        OUTPUT_DIR="{output_dir}"
        INPUT_DIR="{mzml_dir}"

        mkdir -p "$OUTPUT_DIR"

        echo "Input directory: $INPUT_DIR"
        echo "Output directory: $OUTPUT_DIR"
        echo "Input files:"
        ls -la "$INPUT_DIR"/*.mzML | head -20

        # Run the mzML to HDF converter
        uv run python -m alphanovo.utils.converters.mzml_to_speclib \\
            "$INPUT_DIR"/*.mzML \\
            --output "$OUTPUT_DIR" \\
            --jobs 4

        echo "Conversion complete"
        echo "Output files:"
        ls -la "$OUTPUT_DIR"/*.hdf 2>/dev/null || echo "No HDF files found"

        echo "End time: $(date)"
    """)


def create_alphanovo_inference_script(
    hdf_dir: Path,
    output_dir: Path,
    checkpoint_path: Path,
    num_beams: int = 5,
    num_return_sequences: int = 2,
) -> str:
    """Create job script for AlphaNovo inference.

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
        Number of sequences to return per spectrum (default: 2).
        Set >= 2 to enable beam features (margin, entropy).
    """
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Running AlphaNovo inference with beam features"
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
        ls -la "$HDF_DIR"/*.hdf 2>/dev/null || echo "No HDF files found"

        # Run AlphaNovo inference with beam search enabled
        # num_return_sequences >= 2 enables beam features (margin, entropy)
        uv run python scripts/inference.py \\
            inference.model.checkpoint="$CHECKPOINT" \\
            inference.peak_path="$HDF_DIR" \\
            inference.output_path="$OUTPUT_DIR" \\
            inference.save_speclib=true \\
            model.dim_model=512 \\
            model.n_beams={num_beams} \\
            model.num_return_sequences={num_return_sequences} \\
            model.prediction_method=constrained \\
            logs.wandb.enable=false

        echo "AlphaNovo inference complete"
        echo "Output files:"
        ls -la "$OUTPUT_DIR"

        echo "End time: $(date)"
    """)


@app.command()
def submit_mzml_conversion(
    partition: Annotated[
        str,
        typer.Option("--partition", "-p", help="Slurm partition for CPU jobs"),
    ] = CPU_PARTITION,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job scripts without submitting"),
    ] = False,
) -> str | None:
    """Submit mzML to HDF conversion job."""
    mzml_files = sorted(MZML_DIR.glob("*.mzML"))

    if not mzml_files:
        console.print(f"[red]No mzML files found in {MZML_DIR}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Found {len(mzml_files)} mzML files[/cyan]")

    # Check if HDF files already exist
    HDF_DIR.mkdir(parents=True, exist_ok=True)
    existing_hdf = {f.stem for f in HDF_DIR.glob("*.hdf")}
    needed_conversions = [f for f in mzml_files if f.stem not in existing_hdf]

    if not needed_conversions:
        console.print("[yellow]All mzML files already converted to HDF[/yellow]")
        return None

    console.print(f"[cyan]Need to convert {len(needed_conversions)} files[/cyan]")

    script = create_mzml_to_hdf_script(MZML_DIR, HDF_DIR)
    job_name = "mzml2hdf_alphanovo"

    if dry_run:
        console.print(f"\n[bold]Job: {job_name}[/bold]")
        console.print(script)
        return None

    job_id = submit_job(
        script,
        job_name,
        LOGS_DIR,
        partition=partition,
        time="04:00:00",
        memory="32G",
        cpus=4,
    )
    console.print(f"[green]Submitted {job_name}: {job_id}[/green]")
    return job_id


@app.command()
def submit_alphanovo(
    partition: Annotated[
        str,
        typer.Option("--partition", "-p", help="Slurm partition for GPU jobs"),
    ] = GPU_PARTITION,
    dependency: Annotated[
        str | None,
        typer.Option("--dependency", "-d", help="Job dependency (e.g., afterok:123)"),
    ] = None,
    num_beams: Annotated[
        int,
        typer.Option("--num-beams", "-b", help="Number of beams for beam search"),
    ] = 5,
    num_return_sequences: Annotated[
        int,
        typer.Option("--num-return-sequences", "-n", help="Number of sequences to return (>=2 for beam features)"),
    ] = 2,
    output_suffix: Annotated[
        str,
        typer.Option("--output-suffix", "-s", help="Suffix for output directory"),
    ] = "_beam",
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job script without submitting"),
    ] = False,
) -> str | None:
    """Submit AlphaNovo inference job with beam search features."""
    output_dir = MONODELPHIS_DIR / f"predictions{output_suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT_PATH.exists():
        console.print(f"[red]Checkpoint not found: {CHECKPOINT_PATH}[/red]")
        raise typer.Exit(1)

    console.print(
        f"[cyan]Beam search config: num_beams={num_beams}, num_return_sequences={num_return_sequences}[/cyan]"
    )
    console.print(f"[cyan]Output directory: {output_dir}[/cyan]")

    script = create_alphanovo_inference_script(
        HDF_DIR,
        output_dir,
        CHECKPOINT_PATH,
        num_beams=num_beams,
        num_return_sequences=num_return_sequences,
    )
    job_name = "alphanovo_beam"

    if dry_run:
        console.print(f"\n[bold]Job: {job_name}[/bold]")
        console.print(script)
        return None

    job_id = submit_job(
        script,
        job_name,
        LOGS_DIR,
        partition=partition,
        time="24:00:00",  # Longer time for beam search
        memory="64G",
        cpus=8,
        gpus=1,
        dependency=dependency,
    )
    console.print(f"[green]Submitted {job_name}: {job_id}[/green]")
    return job_id


@app.command()
def submit_all(
    cpu_partition: Annotated[
        str,
        typer.Option("--cpu-partition", help="Slurm partition for CPU jobs"),
    ] = CPU_PARTITION,
    gpu_partition: Annotated[
        str,
        typer.Option("--gpu-partition", help="Slurm partition for GPU jobs"),
    ] = GPU_PARTITION,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job scripts without submitting"),
    ] = False,
) -> None:
    """Submit the full AlphaNovo pipeline.

    1. Submit mzML to HDF conversion job (CPU)
    2. Submit AlphaNovo inference job (GPU, dependent on conversion)
    """
    console.print("[bold cyan]AlphaNovo Pipeline Submission[/bold cyan]")
    console.print(f"  mzML directory: {MZML_DIR}")
    console.print(f"  HDF output: {HDF_DIR}")
    console.print(f"  Predictions: {PREDICTIONS_DIR}")
    console.print(f"  Checkpoint: {CHECKPOINT_PATH}")
    console.print(f"  CPU partition: {cpu_partition}")
    console.print(f"  GPU partition: {gpu_partition}")
    console.print()

    # Check checkpoint exists
    if not CHECKPOINT_PATH.exists():
        console.print(f"[red]Checkpoint not found: {CHECKPOINT_PATH}[/red]")
        raise typer.Exit(1)

    # Step 1: mzML to HDF conversion
    console.print("\n[bold]Step 1: mzML to HDF conversion[/bold]")
    mzml_files = sorted(MZML_DIR.glob("*.mzML"))
    console.print(f"Found {len(mzml_files)} mzML files")

    HDF_DIR.mkdir(parents=True, exist_ok=True)
    existing_hdf = {f.stem for f in HDF_DIR.glob("*.hdf")}
    needed_conversions = [f for f in mzml_files if f.stem not in existing_hdf]

    conversion_job_id = None
    if not needed_conversions:
        console.print("  [yellow]All files already converted[/yellow]")
    else:
        console.print(f"  Need to convert {len(needed_conversions)} files")

        script = create_mzml_to_hdf_script(MZML_DIR, HDF_DIR)
        job_name = "mzml2hdf_alphanovo"

        if dry_run:
            console.print(f"  [dim]Would submit: {job_name}[/dim]")
        else:
            conversion_job_id = submit_job(
                script,
                job_name,
                LOGS_DIR,
                partition=cpu_partition,
                time="04:00:00",
                memory="32G",
                cpus=4,
            )
            console.print(f"  [green]Submitted {job_name}: {conversion_job_id}[/green]")

    # Step 2: AlphaNovo inference (depends on conversion)
    console.print("\n[bold]Step 2: AlphaNovo inference (GPU)[/bold]")

    dependency = None
    if conversion_job_id:
        dependency = f"afterok:{conversion_job_id}"
        console.print(f"  Dependency: {dependency}")

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    script = create_alphanovo_inference_script(HDF_DIR, PREDICTIONS_DIR, CHECKPOINT_PATH)
    job_name = "alphanovo_predict"

    if dry_run:
        console.print(f"  [dim]Would submit: {job_name} (depends on conversion)[/dim]")
    else:
        job_id = submit_job(
            script,
            job_name,
            LOGS_DIR,
            partition=gpu_partition,
            time="12:00:00",
            memory="64G",
            cpus=8,
            gpus=1,
            dependency=dependency,
        )
        console.print(f"  [green]Submitted {job_name}: {job_id}[/green]")

    console.print("\n[bold green]Pipeline submitted![/bold green]")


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
