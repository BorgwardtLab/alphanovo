#!/usr/bin/env python3
"""Submit InstaNovo pipeline jobs to Slurm.

This script orchestrates:
1. RAW to mzML conversion jobs (on CPU partition)
2. InstaNovo inference job (on GPU partition with H100)

Usage:
    uv run experiments/new_benchmark/submit_instanovo_pipeline.py submit-all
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
RAW_DIR = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/data/monodelphis_benchmark/raw_data")
INSTANOVO_DIR = Path("/fs/pool/pool-hartout/Documents/Git/Instanovo")
MONODELPHIS_DIR = INSTANOVO_DIR / "monodelphis"
MZML_DIR = MONODELPHIS_DIR / "mzml"
PREDICTIONS_DIR = MONODELPHIS_DIR / "predictions"
LOGS_DIR = MONODELPHIS_DIR / "logs"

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


def create_raw_to_mzml_script(raw_file: Path, output_dir: Path) -> str:
    """Create job script for RAW to mzML conversion using ThermoRawFileParser."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Converting {raw_file.name} to mzML"
        echo "Start time: $(date)"
        echo "Node: $(hostname)"

        # Use ThermoRawFileParser via mono (commonly available on HPC)
        # Or use the apptainer/singularity approach

        OUTPUT_DIR="{output_dir}"
        INPUT_FILE="{raw_file}"

        mkdir -p "$OUTPUT_DIR"

        # Try ThermoRawFileParser first (if available via module or path)
        if command -v ThermoRawFileParser &> /dev/null; then
            ThermoRawFileParser -i "$INPUT_FILE" -o "$OUTPUT_DIR" -f 2
        # Try with mono
        elif command -v mono &> /dev/null && [ -f "/fs/home/wallmann/bin/ThermoRawFileParser.exe" ]; then
            mono /fs/home/wallmann/bin/ThermoRawFileParser.exe -i "$INPUT_FILE" -o "$OUTPUT_DIR" -f 2
        # Fallback to apptainer with proteowizard
        elif command -v apptainer &> /dev/null; then
            INPUT_DIR=$(dirname "$INPUT_FILE")
            FILENAME=$(basename "$INPUT_FILE")

            apptainer exec \\
                --bind "$INPUT_DIR:/input:ro" \\
                --bind "$OUTPUT_DIR:/output" \\
                docker://chambm/pwiz-skyline-i-agree-to-the-vendor-licenses:latest \\
                wine msconvert \\
                --mzML \\
                --filter "peakPicking vendor msLevel=1-2" \\
                --filter "zeroSamples removeExtra" \\
                -o /output \\
                "/input/$FILENAME"
        else
            echo "ERROR: No RAW file converter found!"
            exit 1
        fi

        # Check output
        EXPECTED_OUTPUT="$OUTPUT_DIR/{raw_file.stem}.mzML"
        if [ -f "$EXPECTED_OUTPUT" ]; then
            echo "SUCCESS: Created $EXPECTED_OUTPUT"
            ls -lh "$EXPECTED_OUTPUT"
        else
            echo "ERROR: Output file not found: $EXPECTED_OUTPUT"
            exit 1
        fi

        echo "End time: $(date)"
    """)


def create_instanovo_inference_script(
    mzml_dir: Path,
    output_path: Path,
    instanovo_dir: Path,
) -> str:
    """Create job script for InstaNovo inference."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Running InstaNovo inference"
        echo "Start time: $(date)"
        echo "Node: $(hostname)"
        echo "GPU info:"
        nvidia-smi

        cd {instanovo_dir}

        # Install InstaNovo if not already installed
        if ! uv run python -c "import instanovo" 2>/dev/null; then
            echo "Installing InstaNovo..."
            uv sync
        fi

        # Check available models
        echo "Available InstaNovo models:"
        uv run instanovo version || true

        # Run prediction on all mzML files
        # Using glob pattern for input
        MZML_PATTERN="{mzml_dir}/*.mzML"
        OUTPUT_FILE="{output_path}"

        echo "Input pattern: $MZML_PATTERN"
        echo "Output file: $OUTPUT_FILE"

        # List input files
        echo "Input files:"
        ls -la {mzml_dir}/*.mzML 2>/dev/null || echo "No mzML files found yet"

        # Run InstaNovo prediction
        # Using the default pretrained model
        uv run instanovo predict \\
            --data-path "$MZML_PATTERN" \\
            --output-path "$OUTPUT_FILE" \\
            --denovo \\
            --with-refinement

        echo "InstaNovo prediction complete"
        echo "Output saved to: $OUTPUT_FILE"

        if [ -f "$OUTPUT_FILE" ]; then
            echo "Output file stats:"
            wc -l "$OUTPUT_FILE"
            head -5 "$OUTPUT_FILE"
        fi

        echo "End time: $(date)"
    """)


@app.command()
def submit_raw_conversion(
    partition: Annotated[
        str,
        typer.Option("--partition", "-p", help="Slurm partition for CPU jobs"),
    ] = CPU_PARTITION,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job scripts without submitting"),
    ] = False,
) -> list[str]:
    """Submit RAW to mzML conversion jobs."""
    raw_files = sorted(RAW_DIR.glob("*.raw"))

    if not raw_files:
        console.print(f"[red]No RAW files found in {RAW_DIR}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Found {len(raw_files)} RAW files[/cyan]")

    MZML_DIR.mkdir(parents=True, exist_ok=True)

    job_ids = []
    for raw_file in raw_files:
        expected_output = MZML_DIR / f"{raw_file.stem}.mzML"
        if expected_output.exists():
            console.print(f"[yellow]Skip {raw_file.name} (exists)[/yellow]")
            continue

        script = create_raw_to_mzml_script(raw_file, MZML_DIR)
        job_name = f"raw2mzml_{raw_file.stem[:15]}"

        if dry_run:
            console.print(f"[dim]Would submit: {job_name}[/dim]")
        else:
            job_id = submit_job(
                script,
                job_name,
                LOGS_DIR,
                partition=partition,
                time="02:00:00",
                memory="16G",
                cpus=2,
            )
            job_ids.append(job_id)
            console.print(f"[green]Submitted {job_name}: {job_id}[/green]")

    if job_ids:
        console.print(f"\n[bold green]Submitted {len(job_ids)} conversion jobs[/bold green]")

    return job_ids


@app.command()
def submit_instanovo(
    partition: Annotated[
        str,
        typer.Option("--partition", "-p", help="Slurm partition for GPU jobs"),
    ] = GPU_PARTITION,
    dependency: Annotated[
        str | None,
        typer.Option("--dependency", "-d", help="Job dependency (e.g., afterok:123:456)"),
    ] = None,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job script without submitting"),
    ] = False,
) -> str | None:
    """Submit InstaNovo inference job."""
    output_path = PREDICTIONS_DIR / "instanovo_predictions.csv"
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    script = create_instanovo_inference_script(MZML_DIR, output_path, INSTANOVO_DIR)
    job_name = "instanovo_predict"

    if dry_run:
        console.print(f"\n[bold]Job: {job_name}[/bold]")
        console.print(script)
        return None

    job_id = submit_job(
        script,
        job_name,
        LOGS_DIR,
        partition=partition,
        time="12:00:00",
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
    """Submit the full InstaNovo pipeline.

    1. Submit RAW to mzML conversion jobs (CPU)
    2. Submit InstaNovo inference job (GPU, dependent on conversions)
    """
    console.print("[bold cyan]InstaNovo Pipeline Submission[/bold cyan]")
    console.print(f"  RAW directory: {RAW_DIR}")
    console.print(f"  mzML output: {MZML_DIR}")
    console.print(f"  Predictions: {PREDICTIONS_DIR}")
    console.print(f"  CPU partition: {cpu_partition}")
    console.print(f"  GPU partition: {gpu_partition}")
    console.print()

    # Step 1: RAW to mzML conversion
    console.print("\n[bold]Step 1: RAW to mzML conversion[/bold]")
    raw_files = sorted(RAW_DIR.glob("*.raw"))
    console.print(f"Found {len(raw_files)} RAW files")

    conversion_job_ids = []
    MZML_DIR.mkdir(parents=True, exist_ok=True)

    for raw_file in raw_files:
        expected_output = MZML_DIR / f"{raw_file.stem}.mzML"
        if expected_output.exists():
            console.print(f"  [yellow]Skip {raw_file.name} (exists)[/yellow]")
            continue

        script = create_raw_to_mzml_script(raw_file, MZML_DIR)
        job_name = f"raw2mzml_{raw_file.stem[:15]}"

        if dry_run:
            console.print(f"  [dim]Would submit: {job_name}[/dim]")
        else:
            job_id = submit_job(
                script,
                job_name,
                LOGS_DIR,
                partition=cpu_partition,
                time="02:00:00",
                memory="16G",
                cpus=2,
            )
            conversion_job_ids.append(job_id)
            console.print(f"  [green]Submitted {job_name}: {job_id}[/green]")

    # Step 2: InstaNovo inference (depends on conversions)
    console.print("\n[bold]Step 2: InstaNovo inference (GPU)[/bold]")

    dependency = None
    if conversion_job_ids:
        dependency = "afterok:" + ":".join(conversion_job_ids)
        console.print(f"  Dependency: {dependency}")

    output_path = PREDICTIONS_DIR / "instanovo_predictions.csv"
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    script = create_instanovo_inference_script(MZML_DIR, output_path, INSTANOVO_DIR)
    job_name = "instanovo_predict"

    if dry_run:
        console.print(f"  [dim]Would submit: {job_name} (depends on conversions)[/dim]")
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
