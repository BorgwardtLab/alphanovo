#!/usr/bin/env python3
"""Submit a self-contained SLURM GPU job for Winnow-Prosit scoring.

Starts Koina server inside the job, processes all files sequentially,
merges, runs iRT, then shuts down. No external Koina server needed.

Usage
-----
::

    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark
    uv run python experiments/calibration/03_calibration/winnow_prosit/submit_batch.py \
        --model alphanovo
    uv run python experiments/calibration/03_calibration/winnow_prosit/submit_batch.py \
        --model instanovo
"""

from __future__ import annotations

import sys
from pathlib import Path
from textwrap import dedent
from typing import Annotated

import typer
from rich.console import Console

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import (  # noqa: E402
    KOINA_DIR,
    PARTITION_GPU,
    SCRIPT_DIR,
    WORKTREE,
    dataset_paths,
    get_num_hdf_files,
    sbatch_submit,
)

console = Console()
app = typer.Typer()

WINNOW_PROSIT_DIR = SCRIPT_DIR / "03_calibration" / "winnow_prosit"


def _resolve_koina_image() -> tuple[Path, bool]:
    """Find the Koina container image (SIF or sandbox).

    Returns
    -------
    tuple[Path, bool]
        ``(image_path, is_sandbox)``
    """
    sif = KOINA_DIR / "koina.sif"
    sandbox = KOINA_DIR / "koina_sandbox"
    if sandbox.exists():
        return sandbox, True
    return sif, False


def _create_batch_script(model: str, nce: float, batch_size: int, dataset: str = "monodelphis") -> str:
    """Create a self-contained SLURM script that starts Koina and scores everything."""
    paths = dataset_paths(dataset)
    n_files = get_num_hdf_files(paths.hdf)
    output_dir = paths.root / f"prosit_scored_{model}"
    predictions_dir = paths.predictions
    log_dir = output_dir / "logs"
    image, is_sandbox = _resolve_koina_image()
    model_cache = KOINA_DIR / "model_cache"
    model_repo = KOINA_DIR / "repo"
    koina_tmp = KOINA_DIR / "tmp"

    if is_sandbox:
        apptainer_cmd = dedent(f"""\
            export APPTAINER_TMPDIR="{koina_tmp}"
            export TMPDIR="{koina_tmp}"
            apptainer run --nv --writable \\
                --env MODEL_PATTERN="Prosit_20??_i*" \\
                --bind "{model_cache}:/root/.cache" \\
                "{image}" &""")
    else:
        boot_script = WINNOW_PROSIT_DIR / "boot_koina.py"
        apptainer_cmd = dedent(f"""\
            apptainer exec --nv --writable-tmpfs \\
                --bind "{model_cache}:/root/.cache" \\
                --bind "{model_repo}:/models/repo" \\
                --bind "{boot_script}:/mnt/boot_koina.py:ro" \\
                "{image}" python3 -u /mnt/boot_koina.py &""")

    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=wp_batch_{model}
        #SBATCH --partition={PARTITION_GPU}
        #SBATCH --nodes=1
        #SBATCH --gres=gpu:1
        #SBATCH --cpus-per-task=8
        #SBATCH --mem=64G
        #SBATCH --time=24:00:00
        #SBATCH --output={log_dir}/batch_%j.out
        #SBATCH --error={log_dir}/batch_%j.err

        set -e
        echo "=== Winnow-Prosit Batch Job for {model} ==="
        echo "Host: $(hostname), Job: $SLURM_JOB_ID"
        echo "Time: $(date)"

        # ---- Start Koina server in background ----
        mkdir -p "{model_cache}" "{model_repo}" "{koina_tmp}"

        echo "Starting Koina server..."
        {apptainer_cmd}
        KOINA_PID=$!
        echo "Koina PID: $KOINA_PID"

        # Wait for Triton server on port 8503 and verify model is loaded.
        # Koina runs a proxy on 8501 that forwards to 8503, but the proxy
        # responds to health checks before models are loaded. We must wait
        # for the actual Triton server (8503) and confirm the model exists.
        KOINA_PORT=8503
        KOINA_API="http://localhost:$KOINA_PORT/v2/models"
        MAX_WAIT=600
        WAITED=0
        echo "Waiting for Koina Triton server on port $KOINA_PORT..."
        while true; do
            # Check health AND model availability
            if curl -sf "http://localhost:$KOINA_PORT/v2/health/ready" > /dev/null 2>&1; then
                if curl -sf "$KOINA_API/Prosit_2020_intensity_HCD" > /dev/null 2>&1; then
                    break
                fi
                echo "  Server ready but model not loaded yet (${{WAITED}}s)"
            fi
            sleep 10
            WAITED=$((WAITED + 10))
            if [ $WAITED -ge $MAX_WAIT ]; then
                echo "ERROR: Koina server/model not ready within ${{MAX_WAIT}}s"
                kill $KOINA_PID 2>/dev/null || true
                exit 1
            fi
            echo "  Waiting... (${{WAITED}}s)"
        done
        echo "Koina server ready with models on port $KOINA_PORT after ${{WAITED}}s"

        # Ensure cleanup on exit
        trap "echo 'Stopping Koina...'; kill $KOINA_PID 2>/dev/null || true; wait $KOINA_PID 2>/dev/null || true" EXIT

        cd {WORKTREE}
        uv sync --extra calibration --quiet

        # ---- Score all files sequentially ----
        echo ""
        echo "=== Scoring {n_files} files ==="
        for IDX in $(seq 0 {n_files - 1}); do
            echo ""
            echo "--- File $IDX / {n_files - 1} ---"
            uv run --extra calibration python {WINNOW_PROSIT_DIR}/score_prosit.py process \\
                --dataset {dataset} \\
                --predictions-dir {predictions_dir} \\
                --hdf-dir {paths.hdf} \\
                --output-dir {output_dir} \\
                --file-idx $IDX \\
                --ce {nce} \\
                --batch-size {batch_size} \\
                --koina-url "$KOINA_API"
        done

        # ---- Merge ----
        echo ""
        echo "=== Merging scored files ==="
        uv run --extra calibration python {WINNOW_PROSIT_DIR}/score_prosit.py merge \\
            --dataset {dataset} \\
            --output-dir {output_dir}

        # ---- iRT scoring ----
        echo ""
        echo "=== iRT scoring ==="
        uv run --extra calibration python {WINNOW_PROSIT_DIR}/score_irt.py \\
            --dataset {dataset} \\
            --scored-csv {output_dir}/all_scored.csv \\
            --hdf-dir {paths.hdf} \\
            --koina-url "$KOINA_API" \\
            --batch-size {batch_size}

        echo ""
        echo "=== Winnow-Prosit scoring complete for {model} ==="
        echo "End time: $(date)"
    """)


@app.command()
def submit(
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model name: alphanovo or instanovo"),
    ],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    nce: Annotated[
        float,
        typer.Option("--nce", help="Collision energy"),
    ] = 25.0,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", "-b", help="Koina batch size"),
    ] = 500,
    dependency: Annotated[
        str | None,
        typer.Option("--dependency", "-d", help="SLURM dependency"),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print script without submitting"),
    ] = False,
) -> None:
    """Submit self-contained Winnow-Prosit batch job (starts Koina internally)."""
    if model not in ("alphanovo", "instanovo"):
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    if not dry_run:
        koina_image, _ = _resolve_koina_image()
        if not koina_image.exists():
            console.print(f"[red]Koina image not found: {koina_image}[/red]")
            console.print("[yellow]Run setup_koina.sh first.[/yellow]")
            raise typer.Exit(1)

    paths = dataset_paths(dataset)
    n_files = get_num_hdf_files(paths.hdf)
    console.print(f"\n[bold cyan]Winnow-Prosit Batch — {model} ({dataset})[/bold cyan]")
    console.print(f"  HDF files: {n_files}")
    console.print(f"  NCE: {nce}")
    console.print(f"  Batch size: {batch_size}")

    output_dir = paths.root / f"prosit_scored_{model}"
    log_dir = output_dir / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    script = _create_batch_script(model, nce, batch_size, dataset=dataset)

    if dry_run:
        console.print("[dim]Dry run — showing job script[/dim]\n")
        console.print(script)
        return

    dep_str = f"afterok:{dependency}" if dependency else None
    job_id = sbatch_submit(script, dependency=dep_str)
    if job_id:
        console.print(f"[green]Submitted![/green] Job ID: {job_id}")
    else:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
