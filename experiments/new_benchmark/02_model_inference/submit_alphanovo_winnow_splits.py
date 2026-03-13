"""Submit parallel AlphaNovo inference jobs for Winnow HF splits.

One SLURM job per HDF file, H100 GPU partition, 50-beam constrained decoding.

Usage
-----
    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat_new_benchmark

    # Dry run (list jobs without submitting):
    uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_winnow_splits.py \\
        submit --dry-run

    # Submit all splits:
    uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_winnow_splits.py submit

    # Submit a single split:
    uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_winnow_splits.py \\
        submit --split general_train

    # Check progress:
    uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_winnow_splits.py status

    # Merge per-HDF outputs into per-split CSVs:
    uv run python experiments/new_benchmark/02_model_inference/submit_alphanovo_winnow_splits.py merge
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import Annotated

import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import DATA_ROOT, WORKTREE  # noqa: E402

console = Console()
app = typer.Typer(help="Submit AlphaNovo inference jobs for Winnow HF splits.")

SPLITS_DIR = DATA_ROOT / "winnow_splits"
HDF_ROOT = SPLITS_DIR / "hdf"
PREDICTIONS_ROOT = SPLITS_DIR / "predictions"
LOGS_DIR = SPLITS_DIR / "logs"

CHECKPOINT_PATH = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/rope_best_1_3_26/model-epoch09-step036770-peprecall0.3287.ckpt"
)

ALL_SPLITS = [
    "general_train",
    "general_val",
    "general_test",
    "helaqc_labelled",
    "helaqc_raw_less_train",
    "celegans_labelled",
    "celegans_raw",
    "immuno2_labelled",
    "immuno2_raw",
]

GPU_PARTITION = "p.hpcl94g"


def submit_job(
    job_script: str,
    job_name: str,
    log_dir: Path,
    partition: str,
    time: str,
    memory: str,
    cpus: int,
    gpus: int = 1,
    nice: int = 0,
) -> str:
    """Submit a SLURM batch job and return the job ID."""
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
    num_beams: int,
    num_return_sequences: int,
    batch_size: int,
) -> str:
    """Create a SLURM job script for AlphaNovo inference on one HDF file."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "AlphaNovo Winnow inference: {hdf_file.name}"
        echo "Start: $(date), Node: $(hostname)"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

        cd {WORKTREE}

        uv run python scripts/inference.py \\
            inference.model.checkpoint="{checkpoint_path}" \\
            inference.peak_path="{hdf_file}" \\
            inference.output_path="{output_dir}" \\
            inference.save_speclib=false \\
            inference.save_winnow=true \\
            data.dataset_type=in_memory \\
            loaders.val_batch_size={batch_size} \\
            model.dim_model=512 \\
            model.n_beams={num_beams} \\
            model.num_return_sequences={num_return_sequences} \\
            model.prediction_method=constrained \\
            model.use_constraints=true \\
            logs.wandb.enable=false \\
            logs.tb.enable=false \\
            logs.comet.enable=false \\
            logs.csv.enable=false

        echo "Done: $(date)"
    """)


@app.command()
def submit(
    split: Annotated[
        str | None,
        typer.Option("--split", "-s", help="Single split to process (default: all)"),
    ] = None,
    partition: Annotated[
        str,
        typer.Option("--partition", "-p", help="GPU partition"),
    ] = GPU_PARTITION,
    num_beams: Annotated[
        int,
        typer.Option("--num-beams", "-b", help="Number of beams"),
    ] = 50,
    num_return_sequences: Annotated[
        int,
        typer.Option("--num-return-sequences", "-n", help="Sequences to return per spectrum"),
    ] = 50,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", help="Inference batch size (tune for GPU VRAM)"),
    ] = 128,
    time: Annotated[
        str,
        typer.Option("--time", "-t", help="Job time limit per HDF file"),
    ] = "08:00:00",
    memory: Annotated[
        str,
        typer.Option("--mem", help="Memory per job"),
    ] = "64G",
    cpus: Annotated[
        int,
        typer.Option("--cpus", help="CPUs per job"),
    ] = 8,
    skip_existing: Annotated[
        bool,
        typer.Option("--skip-existing/--no-skip-existing", help="Skip completed files"),
    ] = True,
    nice: Annotated[
        int,
        typer.Option("--nice", help="SLURM nice value"),
    ] = 0,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print jobs without submitting"),
    ] = False,
) -> None:
    """Submit AlphaNovo inference jobs for Winnow HF splits (one job per HDF)."""
    splits = [split] if split else ALL_SPLITS
    checkpoint = CHECKPOINT_PATH

    console.print("[bold cyan]AlphaNovo Winnow Splits Inference[/bold cyan]")
    console.print(f"  Partition: {partition}")
    console.print(f"  Beams: {num_beams}, return: {num_return_sequences}")
    console.print(f"  Batch size: {batch_size}")
    console.print(f"  Time limit: {time}")
    console.print()

    if not checkpoint.exists():
        console.print(f"[red]Checkpoint not found: {checkpoint}[/red]")
        raise typer.Exit(1)

    total_submitted = 0
    total_skipped = 0

    for split_name in splits:
        hdf_dir = HDF_ROOT / split_name
        pred_dir = PREDICTIONS_ROOT / split_name

        if not hdf_dir.exists():
            console.print(f"[yellow]No HDF dir for {split_name}: {hdf_dir}[/yellow]")
            continue

        hdf_files = sorted(hdf_dir.glob("*.hdf"))
        if not hdf_files:
            console.print(f"[yellow]No HDF files in {hdf_dir}[/yellow]")
            continue

        pred_dir.mkdir(parents=True, exist_ok=True)

        files_to_process = []
        for hdf_file in hdf_files:
            output_csv = pred_dir / f"{hdf_file.stem}_winnow.csv"
            if skip_existing and output_csv.exists():
                total_skipped += 1
                continue
            files_to_process.append(hdf_file)

        if not files_to_process:
            console.print(f"[green]{split_name}: all {len(hdf_files)} files done[/green]")
            continue

        console.print(f"[cyan]{split_name}: {len(files_to_process)}/{len(hdf_files)} to process[/cyan]")

        for hdf_file in files_to_process:
            script = create_inference_script(
                hdf_file,
                pred_dir,
                checkpoint,
                num_beams=num_beams,
                num_return_sequences=num_return_sequences,
                batch_size=batch_size,
            )
            job_name = f"anw_{split_name[:8]}_{hdf_file.stem[:15]}"

            if dry_run:
                console.print(f"  [dim]Would submit: {job_name}[/dim]")
            else:
                job_id = submit_job(
                    script,
                    job_name,
                    LOGS_DIR / split_name,
                    partition=partition,
                    time=time,
                    memory=memory,
                    cpus=cpus,
                    gpus=1,
                    nice=nice,
                )
                console.print(f"  [green]{job_id}: {hdf_file.name}[/green]")
            total_submitted += 1

    console.print()
    if dry_run:
        console.print(f"[bold]Would submit {total_submitted} jobs (skipped {total_skipped})[/bold]")
    else:
        console.print(f"[bold green]Submitted {total_submitted} jobs (skipped {total_skipped})[/bold green]")


@app.command()
def status() -> None:
    """Show progress across all Winnow splits."""
    table = Table(title="Winnow Splits Inference Progress")
    table.add_column("Split", style="bold")
    table.add_column("HDF Files", justify="right")
    table.add_column("Completed", justify="right")
    table.add_column("Progress", justify="right")

    for split_name in ALL_SPLITS:
        hdf_dir = HDF_ROOT / split_name
        pred_dir = PREDICTIONS_ROOT / split_name

        n_hdf = len(list(hdf_dir.glob("*.hdf"))) if hdf_dir.exists() else 0
        n_done = len(list(pred_dir.glob("*_winnow.csv"))) if pred_dir.exists() else 0

        pct = f"{100 * n_done / n_hdf:.0f}%" if n_hdf > 0 else "-"
        style = "green" if n_done == n_hdf and n_hdf > 0 else "yellow" if n_done > 0 else "red"
        table.add_row(split_name, str(n_hdf), f"[{style}]{n_done}[/{style}]", pct)

    console.print(table)


@app.command()
def merge() -> None:
    """Merge per-HDF winnow CSVs into per-split CSVs."""
    import pandas as pd

    for split_name in ALL_SPLITS:
        pred_dir = PREDICTIONS_ROOT / split_name
        if not pred_dir.exists():
            logger.warning("No predictions for {}, skipping", split_name)
            continue

        csv_files = sorted(pred_dir.glob("*_winnow.csv"))
        if not csv_files:
            logger.warning("No winnow CSVs in {}, skipping", pred_dir)
            continue

        logger.info("Merging {} CSVs for {}", len(csv_files), split_name)
        dfs = [pd.read_csv(f) for f in csv_files]
        merged = pd.concat(dfs, ignore_index=True)

        output = PREDICTIONS_ROOT / f"{split_name}_winnow.csv"
        merged.to_csv(output, index=False)
        logger.info("  {} rows -> {}", len(merged), output.name)

    logger.info("Merge complete")


if __name__ == "__main__":
    app()
