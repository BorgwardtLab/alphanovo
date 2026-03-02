#!/usr/bin/env python3
"""Submit parallel AlphaNovo inference jobs (one per HDF file) with Winnow output.

This script submits one SLURM job per HDF file for maximum parallelism.

Usage:
    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark
    uv run experiments/new_benchmark/02_model_inference/submit_alphanovo_parallel_winnow.py submit
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

# Import dataset_paths from calibration common
_CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import WORKTREE, dataset_paths  # noqa: E402

console = Console()
app = typer.Typer()

# Paths
CHECKPOINT_PATH = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/rope_best_1_3_26/model-epoch09-step036770-peprecall0.3287.ckpt"
)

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
    nice: int = 0,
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
    if nice > 0:
        cmd.append(f"--nice={nice}")

    result = subprocess.run(  # noqa: S603
        cmd,
        input=job_script,
        capture_output=True,
        text=True,
        check=True,
    )

    return result.stdout.strip().split()[-1]


def create_inference_script(
    hdf_file: Path,
    output_dir: Path,
    checkpoint_path: Path,
    num_beams: int = 5,
    num_return_sequences: int = 5,
    use_constraints: bool = True,
) -> str:
    """Create job script for AlphaNovo inference on a single HDF file."""
    constraints_flag = "true" if use_constraints else "false"
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Running AlphaNovo inference: {hdf_file.name}"
        echo "Start time: $(date)"
        echo "Node: $(hostname)"
        echo "Constraints: {constraints_flag}"

        cd {WORKTREE}

        HDF_FILE="{hdf_file}"
        OUTPUT_DIR="{output_dir}"
        CHECKPOINT="{checkpoint_path}"

        mkdir -p "$OUTPUT_DIR"

        # Run AlphaNovo inference with beam search and Winnow export
        uv run python scripts/inference.py \\
            inference.model.checkpoint="$CHECKPOINT" \\
            inference.peak_path="$HDF_FILE" \\
            inference.output_path="$OUTPUT_DIR" \\
            inference.save_speclib=false \\
            inference.save_winnow=true \\
            data.dataset_type=in_memory \\
            model.dim_model=512 \\
            model.n_beams={num_beams} \\
            model.num_return_sequences={num_return_sequences} \\
            model.prediction_method=constrained \\
            model.use_constraints={constraints_flag} \\
            logs.wandb.enable=false \\
            logs.tb.enable=false \\
            logs.comet.enable=false \\
            logs.csv.enable=false

        echo ""
        echo "Inference complete for {hdf_file.name}"
        echo "End time: $(date)"
    """)


@app.command()
def submit(
    dataset: Annotated[
        str,
        typer.Option("--dataset", help="Dataset name"),
    ] = "monodelphis",
    checkpoint: Annotated[
        str,
        typer.Option("--checkpoint", "-c", help="Path to model checkpoint"),
    ] = str(CHECKPOINT_PATH),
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
        typer.Option("--time", "-t", help="Job time limit per file (HH:MM:SS)"),
    ] = "02:00:00",
    no_constraints: Annotated[
        bool,
        typer.Option("--no-constraints", help="Disable mass constraints during beam search"),
    ] = False,
    output_suffix: Annotated[
        str,
        typer.Option("--output-suffix", help="Suffix for output directory name (e.g. _rope)"),
    ] = "",
    skip_existing: Annotated[
        bool,
        typer.Option("--skip-existing/--no-skip-existing", "-s", help="Skip files with existing output"),
    ] = True,
    nice: Annotated[
        int,
        typer.Option("--nice", help="SLURM nice value (higher = lower priority)"),
    ] = 0,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print job scripts without submitting"),
    ] = False,
) -> None:
    """Submit parallel AlphaNovo inference jobs (one per HDF file)."""
    checkpoint_path = Path(checkpoint)
    paths = dataset_paths(dataset)
    hdf_dir = paths.hdf
    if no_constraints:
        predictions_dir = paths.root / "predictions_noconstraint"
    elif output_suffix:
        predictions_dir = paths.root / f"predictions{output_suffix}"
    else:
        predictions_dir = paths.predictions
    logs_dir = paths.logs

    console.print(f"[bold cyan]AlphaNovo Parallel Winnow Inference ({dataset})[/bold cyan]")
    console.print(f"  HDF input: {hdf_dir}")
    console.print(f"  Output: {predictions_dir}")
    console.print(f"  Checkpoint: {checkpoint_path}")
    console.print(f"  Partition: {partition}")
    console.print(f"  Beam config: num_beams={num_beams}, num_return_sequences={num_return_sequences}")
    console.print(f"  Mass constraints: {'OFF' if no_constraints else 'ON'}")
    console.print()

    # Check inputs exist
    if not checkpoint_path.exists():
        console.print(f"[red]Checkpoint not found: {checkpoint_path}[/red]")
        raise typer.Exit(1)

    hdf_files = sorted(hdf_dir.glob("*.hdf"))
    if not hdf_files:
        console.print(f"[red]No HDF files found in {hdf_dir}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Found {len(hdf_files)} HDF files[/cyan]")

    # Create output directory
    predictions_dir.mkdir(parents=True, exist_ok=True)

    # Filter out files with existing output
    files_to_process = []
    for hdf_file in hdf_files:
        output_csv = predictions_dir / f"{hdf_file.stem}_winnow.csv"
        if skip_existing and output_csv.exists():
            continue
        files_to_process.append(hdf_file)

    if skip_existing:
        skipped = len(hdf_files) - len(files_to_process)
        if skipped > 0:
            console.print(f"[yellow]Skipping {skipped} files with existing output[/yellow]")

    if not files_to_process:
        console.print("[green]All files already processed![/green]")
        return

    console.print(f"[cyan]Submitting {len(files_to_process)} jobs...[/cyan]\n")

    # Submit jobs
    job_ids = []
    for hdf_file in files_to_process:
        script = create_inference_script(
            hdf_file,
            predictions_dir,
            checkpoint_path,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
            use_constraints=not no_constraints,
        )
        prefix = "anuc_" if no_constraints else "an_"
        job_name = f"{prefix}{hdf_file.stem[:20]}"

        if dry_run:
            console.print(f"[dim]Would submit: {job_name} ({hdf_file.name})[/dim]")
        else:
            job_id = submit_job(
                script,
                job_name,
                logs_dir,
                partition=partition,
                time=time,
                memory="32G",
                cpus=4,
                gpus=1,
                nice=nice,
            )
            job_ids.append((job_id, hdf_file.name))
            console.print(f"[green]Submitted {job_id}: {hdf_file.name}[/green]")

    if not dry_run and job_ids:
        console.print(f"\n[bold green]Submitted {len(job_ids)} jobs![/bold green]")
        console.print("[dim]Monitor with: squeue -u $USER | grep an_[/dim]")


@app.command()
def status(
    dataset: Annotated[
        str,
        typer.Option("--dataset", help="Dataset name"),
    ] = "monodelphis",
) -> None:
    """Check status of submitted jobs and output files."""
    import getpass

    paths = dataset_paths(dataset)
    hdf_dir = paths.hdf
    predictions_dir = paths.predictions

    # Show running jobs
    console.print(f"[bold cyan]Running Jobs ({dataset})[/bold cyan]")
    result = subprocess.run(  # noqa: S603
        ["squeue", "-u", getpass.getuser(), "--format=%.10i %.25j %.10P %.8T %.10M %.6D %R"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    alphanovo_jobs = [line for line in result.stdout.split("\n") if "an_" in line or "JOBID" in line]
    for line in alphanovo_jobs[:20]:
        console.print(line)

    # Show output files
    console.print("\n[bold cyan]Output Files[/bold cyan]")
    hdf_files = sorted(hdf_dir.glob("*.hdf"))
    winnow_files = {f.stem.replace("_winnow", ""): f for f in predictions_dir.glob("*_winnow.csv")}

    table = Table(show_header=True)
    table.add_column("HDF File")
    table.add_column("Status")
    table.add_column("Winnow Output")

    for hdf_file in hdf_files:
        if hdf_file.stem in winnow_files:
            status = "[green]Done[/green]"
            winnow = winnow_files[hdf_file.stem].name
        else:
            status = "[yellow]Pending[/yellow]"
            winnow = "-"
        table.add_row(hdf_file.name[:40], status, winnow[:30] if winnow != "-" else winnow)

    console.print(table)

    done = len(winnow_files)
    total = len(hdf_files)
    console.print(f"\n[cyan]Progress: {done}/{total} ({100 * done / total:.0f}%)[/cyan]")


@app.command()
def cancel_all() -> None:
    """Cancel all running AlphaNovo jobs."""
    import getpass

    result = subprocess.run(  # noqa: S603
        ["squeue", "-u", getpass.getuser(), "-h", "-o", "%i %j"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )

    job_ids = []
    for line in result.stdout.strip().split("\n"):
        if line and "an_" in line:
            job_id = line.split()[0]
            job_ids.append(job_id)

    if not job_ids:
        console.print("[yellow]No AlphaNovo jobs to cancel[/yellow]")
        return

    console.print(f"[cyan]Cancelling {len(job_ids)} jobs...[/cyan]")
    for job_id in job_ids:
        subprocess.run(["scancel", job_id], check=False)  # noqa: S603, S607
        console.print(f"  Cancelled {job_id}")

    console.print("[green]Done![/green]")


def main() -> None:
    """Run the CLI application."""
    app()


if __name__ == "__main__":
    main()
