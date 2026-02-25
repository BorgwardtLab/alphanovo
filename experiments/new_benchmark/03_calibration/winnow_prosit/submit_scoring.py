#!/usr/bin/env python3
"""SLURM submission for Winnow-Prosit scoring pipeline.

Submits three chained jobs:
1. Array job running ``score_prosit.py process`` per HDF file (CPU).
2. Merge job running ``score_prosit.py merge`` (depends on array).
3. iRT job running ``score_irt.py process`` (depends on merge).

Usage
-----
::

    uv run python experiments/new_benchmark/03_calibration/winnow_prosit/submit_scoring.py \
        submit --model alphanovo

    uv run python experiments/new_benchmark/03_calibration/winnow_prosit/submit_scoring.py \
        submit --model instanovo --dry-run
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from rich.console import Console

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))
from common import (
    KOINA_DIR,
    PARTITION_CPU,
    SCRIPT_DIR,
    WORKTREE,
    dataset_paths,
    get_num_hdf_files,
    submit_job,
    validate_url,
)

console = Console()
app = typer.Typer()

# Koina server info
SERVER_INFO_FILE = KOINA_DIR / "server_info.txt"

WINNOW_PROSIT_SCRIPT_DIR = SCRIPT_DIR / "03_calibration" / "winnow_prosit"


def _get_koina_url() -> str:
    """Read the Koina server URL from ``server_info.txt``.

    Returns
    -------
    str
        URL of the running Koina server.

    Raises
    ------
    FileNotFoundError
        If the server info file does not exist.
    ValueError
        If ``KOINA_URL`` is not found in the file.
    """
    if not SERVER_INFO_FILE.exists():
        raise FileNotFoundError(
            f"Server info not found at {SERVER_INFO_FILE}. Start the Koina server first (submit_koina_server.sh)."
        )
    with open(SERVER_INFO_FILE) as f:
        for line in f:
            if line.startswith("KOINA_URL="):
                return line.strip().split("=", 1)[1]
    raise ValueError("KOINA_URL not found in server_info.txt")


@app.command()
def submit(
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model name: alphanovo or instanovo"),
    ] = "alphanovo",
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    predictions_dir: Annotated[
        Path | None,
        typer.Option("--predictions-dir", "-p", help="Override predictions directory"),
    ] = None,
    collision_energy: Annotated[float, typer.Option("--ce", help="Collision energy (NCE)")] = 25.0,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", help="Koina batch size")] = 500,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print scripts without submitting")] = False,
    dependency: Annotated[
        str | None,
        typer.Option("--dependency", "-d", help="SLURM dependency for the array job (job IDs)"),
    ] = None,
) -> None:
    """Submit the scoring + iRT pipeline to SLURM."""
    if model not in ("alphanovo", "instanovo"):
        logger.error(f"Unknown model: {model}")
        sys.exit(1)

    paths = dataset_paths(dataset)

    console.print("\n[bold cyan]Winnow-Prosit Scoring Submission[/bold cyan]")
    console.print(f"  Model: {model}")
    console.print(f"  Dataset: {dataset}")

    # Verify Koina server
    try:
        koina_url = _get_koina_url()
        validate_url(koina_url, "Koina URL")
        console.print(f"  Koina URL: {koina_url}")
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    n_files = get_num_hdf_files(paths.hdf)
    console.print(f"  HDF files: {n_files}")

    if predictions_dir is None:
        if model == "instanovo":
            predictions_dir = paths.predictions_instanovo
        else:
            predictions_dir = paths.predictions
    console.print(f"  Predictions dir: {predictions_dir}")

    output_dir = paths.root / f"prosit_scored_{model}"
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"  Output dir: {output_dir}")

    # ---- Job 1: array scoring ----
    score_script = f"""#!/bin/bash
#SBATCH --job-name=wp_score_{model}
#SBATCH --partition={PARTITION_CPU}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-{n_files - 1}
#SBATCH --output={logs_dir}/score_%a_%j.out
#SBATCH --error={logs_dir}/score_%a_%j.err

set -e
cd {WORKTREE}
uv sync --quiet
uv run python {WINNOW_PROSIT_SCRIPT_DIR}/score_prosit.py process \\
    --denovo-model {model} \\
    --predictions-dir {predictions_dir} \\
    --hdf-dir {paths.hdf} \\
    --output-dir {output_dir} \\
    --file-idx ${{SLURM_ARRAY_TASK_ID}} \\
    --ce {collision_energy} \\
    --batch-size {batch_size} \\
    --koina-url "{koina_url}"
"""

    # ---- Job 2: merge ----
    merge_script = f"""#!/bin/bash
#SBATCH --job-name=wp_merge_{model}
#SBATCH --partition={PARTITION_CPU}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output={logs_dir}/merge_%j.out
#SBATCH --error={logs_dir}/merge_%j.err

set -e
cd {WORKTREE}
uv sync --quiet
uv run python {WINNOW_PROSIT_SCRIPT_DIR}/score_prosit.py merge \\
    --denovo-model {model} \\
    --output-dir {output_dir}
"""

    # ---- Job 3: iRT scoring ----
    irt_script = f"""#!/bin/bash
#SBATCH --job-name=wp_irt_{model}
#SBATCH --partition={PARTITION_CPU}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output={logs_dir}/irt_%j.out
#SBATCH --error={logs_dir}/irt_%j.err

set -e
cd {WORKTREE}
uv sync --quiet
uv run python {WINNOW_PROSIT_SCRIPT_DIR}/score_irt.py \\
    --predictor prosit \\
    --denovo-model {model} \\
    --scored-csv {output_dir}/all_scored.csv \\
    --hdf-dir {paths.hdf} \\
    --koina-url "{koina_url}" \\
    --batch-size {batch_size}
"""

    if dry_run:
        console.print("\n[yellow]DRY RUN — scripts not submitted[/yellow]\n")
        console.print("[bold]Score array job:[/bold]")
        console.print(score_script)
        console.print("[bold]Merge job:[/bold]")
        console.print(merge_script)
        console.print("[bold]iRT job:[/bold]")
        console.print(irt_script)
        return

    # Submit chained jobs: array -> merge -> iRT
    array_id = submit_job(score_script, f"Score array ({model})", after=dependency)
    if array_id is None:
        raise typer.Exit(1)

    merge_id = submit_job(merge_script, f"Merge ({model})", after=array_id)
    if merge_id is None:
        raise typer.Exit(1)

    irt_id = submit_job(irt_script, f"iRT ({model})", after=merge_id)
    if irt_id is None:
        raise typer.Exit(1)

    # Write last job ID for downstream dependency chaining (P3.24)
    (output_dir / ".last_job_id").write_text(irt_id)

    console.print(
        f"\n[green]Pipeline submitted for {model}:[/green] score({array_id}) -> merge({merge_id}) -> irt({irt_id})"
    )


@app.command()
def status(
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model name: alphanovo or instanovo"),
    ] = "alphanovo",
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
) -> None:
    """Check status of Winnow-Prosit scoring jobs."""
    import getpass
    import subprocess

    if model not in ("alphanovo", "instanovo"):
        logger.error(f"Unknown model: {model}")
        raise typer.Exit(1)

    paths = dataset_paths(dataset)
    output_dir = paths.root / f"prosit_scored_{model}"
    n_files = get_num_hdf_files(paths.hdf)

    console.print(f"\n[bold cyan]Winnow-Prosit Status — {model} ({dataset})[/bold cyan]\n")

    scored_files = list(output_dir.glob("scored_file_*.csv")) if output_dir.exists() else []
    console.print(f"[bold]Scored:[/bold] {len(scored_files)} / {n_files}")

    merged = output_dir / "all_scored.csv"
    console.print(f"[bold]Merged:[/bold] {'Yes' if merged.exists() else 'No'}")

    irt_done = output_dir / "all_scored_with_irt.csv"
    console.print(f"[bold]iRT:[/bold] {'Yes' if irt_done.exists() else 'No'}")

    console.print(f"\n[bold]Running SLURM Jobs:[/bold]")
    result = subprocess.run(
        ["squeue", "-u", getpass.getuser(), "-n", f"wp_score_{model},wp_merge_{model},wp_irt_{model}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stdout.strip():
        console.print(result.stdout)
    else:
        console.print(f"  No Winnow-Prosit {model} jobs running")


if __name__ == "__main__":
    app()
