#!/usr/bin/env python3
"""SLURM submission for Winnow-Prosit scoring pipeline.

Submits a chain of jobs that automatically starts and stops a Koina server:

1. **Koina server** (GPU) — starts Apptainer container with Prosit models.
2. **Score array** (CPU, ``after:`` Koina) — each task waits for Koina readiness,
   then runs ``score_prosit.py process``.
3. **Merge** (CPU, ``afterok:`` array) — ``score_prosit.py merge``.
4. **iRT** (CPU, ``afterok:`` merge) — ``score_irt.py process``.
5. **Koina cleanup** (``afterany:`` iRT) — ``scancel`` the Koina server job.

Use ``--koina-url`` to skip auto-start and point at a running server instead.

Usage
-----
::

    # Auto-start Koina (default)
    uv run python experiments/calibration/03_calibration/winnow_prosit/submit_scoring.py \
        submit --model alphanovo

    # Use an existing server
    uv run python experiments/calibration/03_calibration/winnow_prosit/submit_scoring.py \
        submit --model instanovo --koina-url http://node123:8503/v2/models
"""

from __future__ import annotations

import sys
from pathlib import Path
from textwrap import dedent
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
    sbatch_submit,
    submit_job,
)

console = Console()
app = typer.Typer()

WINNOW_PROSIT_SCRIPT_DIR = SCRIPT_DIR / "03_calibration" / "winnow_prosit"


def _resolve_koina_image() -> tuple[Path, bool]:
    """Find the Koina container image (SIF or sandbox).

    Returns
    -------
    tuple[Path, bool]
        ``(image_path, is_sandbox)`` — path to the image and whether it is
        a writable sandbox directory.
    """
    sif = KOINA_DIR / "koina.sif"
    sandbox = KOINA_DIR / "koina_sandbox"
    if sandbox.exists():
        return sandbox, True
    return sif, False


# Maximum seconds each scoring task will wait for Koina readiness.
_KOINA_WAIT_TIMEOUT = 600


# ---------------------------------------------------------------------------
# Koina server lifecycle
# ---------------------------------------------------------------------------


def _koina_server_script(logs_dir: Path) -> str:
    """Generate a SLURM script that runs the Koina server until cancelled.

    Parameters
    ----------
    logs_dir : Path
        Directory for SLURM log files.

    Returns
    -------
    str
        SLURM job script content.
    """
    boot_script = WINNOW_PROSIT_SCRIPT_DIR / "boot_koina.py"
    model_cache = KOINA_DIR / "model_cache"
    model_repo = KOINA_DIR / "repo"
    server_info = KOINA_DIR / "server_info.txt"
    koina_tmp = KOINA_DIR / "tmp"
    image, is_sandbox = _resolve_koina_image()

    if is_sandbox:
        # Writable sandbox: run directly (apptainer run --writable)
        apptainer_cmd = dedent(f"""\
export APPTAINER_TMPDIR="{koina_tmp}"
export TMPDIR="{koina_tmp}"
apptainer run --nv --writable \\
    --env MODEL_PATTERN="Prosit_20??_i*" \\
    --bind "{model_cache}:/root/.cache" \\
    "{image}"
""")
    else:
        # SIF image: use boot_koina.py with writable-tmpfs overlay
        apptainer_cmd = dedent(f"""\
apptainer exec --nv --writable-tmpfs \\
    --bind "{model_cache}:/root/.cache" \\
    --bind "{model_repo}:/models/repo" \\
    --bind "{boot_script}:/mnt/boot_koina.py:ro" \\
    "{image}" python3 -u /mnt/boot_koina.py
""")

    return dedent(f"""\
#!/bin/bash
#SBATCH --job-name=koina_auto
#SBATCH --partition={PARTITION_CPU}
#SBATCH --gres=gpu:rtx5000:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output={logs_dir}/koina_%j.out
#SBATCH --error={logs_dir}/koina_%j.err

set -e
echo "=== Auto-managed Koina server ==="
echo "Host: $(hostname), Job: $SLURM_JOB_ID"

mkdir -p "{model_cache}" "{model_repo}" "{koina_tmp}"

# Write server info so scoring jobs know where to connect
echo "KOINA_HOST=$(hostname)" > "{server_info}"
echo "KOINA_PORT=8503" >> "{server_info}"
echo "KOINA_URL=http://$(hostname):8503/v2/models" >> "{server_info}"
cat "{server_info}"

echo "Starting Koina via Apptainer..."
{apptainer_cmd}
""")


def _koina_readiness_snippet(server_info: Path) -> str:
    """Shell snippet that blocks until Koina is serving Prosit models.

    Reads the server URL from ``server_info.txt`` and polls until the Prosit
    HCD model responds to a health check, or times out.

    Parameters
    ----------
    server_info : Path
        Path to the ``server_info.txt`` written by the Koina server job.

    Returns
    -------
    str
        Bash code to prepend to scoring scripts.
    """
    return dedent(f"""\
# ---- Wait for Koina readiness ----
KOINA_URL=$(grep KOINA_URL "{server_info}" | cut -d= -f2)
MAX_WAIT={_KOINA_WAIT_TIMEOUT}
WAITED=0
echo "Waiting for Koina at $KOINA_URL ..."
while true; do
    if curl -sf "${{KOINA_URL}}/Prosit_2020_intensity_HCD" > /dev/null 2>&1; then
        echo "Koina ready after ${{WAITED}}s"
        break
    fi
    sleep 10
    WAITED=$((WAITED + 10))
    if [ $WAITED -ge $MAX_WAIT ]; then
        echo "ERROR: Koina not ready after ${{MAX_WAIT}}s"
        exit 1
    fi
done
""")


def _koina_cleanup_script(koina_job_id: str, logs_dir: Path) -> str:
    """Generate a SLURM script that cancels the Koina server job.

    Parameters
    ----------
    koina_job_id : str
        SLURM job ID of the running Koina server.
    logs_dir : Path
        Directory for SLURM log files.

    Returns
    -------
    str
        SLURM job script content.
    """
    return dedent(f"""\
#!/bin/bash
#SBATCH --job-name=koina_stop
#SBATCH --partition={PARTITION_CPU}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output={logs_dir}/koina_stop_%j.out
#SBATCH --error={logs_dir}/koina_stop_%j.err

echo "Cancelling Koina server job {koina_job_id}"
scancel {koina_job_id}
echo "Done"
""")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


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
        typer.Option("--dependency", "-d", help="SLURM dependency for the first job"),
    ] = None,
    koina_url: Annotated[
        str | None,
        typer.Option("--koina-url", help="Use a running Koina server instead of auto-starting one"),
    ] = None,
    suffix: Annotated[
        str,
        typer.Option("--suffix", help="Suffix for directory names (e.g. _noconstraint)"),
    ] = "",
) -> None:
    """Submit the Prosit scoring + iRT pipeline to SLURM.

    By default, automatically starts a Koina server job and cancels it
    after iRT completes. Pass ``--koina-url`` to skip auto-start.
    """
    if model not in ("alphanovo", "instanovo"):
        logger.error(f"Unknown model: {model}")
        sys.exit(1)

    paths = dataset_paths(dataset)
    auto_koina = koina_url is None

    console.print("\n[bold cyan]Winnow-Prosit Scoring Submission[/bold cyan]")
    console.print(f"  Model: {model}{suffix}")
    console.print(f"  Dataset: {dataset}")
    console.print(f"  Koina: {'auto-start' if auto_koina else koina_url}")

    if auto_koina and not dry_run:
        koina_image, _ = _resolve_koina_image()
        if not koina_image.exists():
            console.print(f"[red]Koina image not found: {koina_image}[/red]")
            console.print("[yellow]Run setup_koina.sh first.[/yellow]")
            sys.exit(1)

    n_files = get_num_hdf_files(paths.hdf)
    console.print(f"  HDF files: {n_files}")

    if predictions_dir is None:
        if suffix and model == "alphanovo":
            predictions_dir = paths.root / f"predictions{suffix}"
        else:
            predictions_dir = paths.predictions_instanovo if model == "instanovo" else paths.predictions
    console.print(f"  Predictions dir: {predictions_dir}")

    output_dir = paths.root / f"prosit_scored_{model}{suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"  Output dir: {output_dir}")

    server_info = KOINA_DIR / "server_info.txt"

    # Koina URL placeholder — resolved at runtime from server_info.txt when
    # auto-starting, or fixed when an explicit URL is provided.
    if auto_koina:
        readiness_block = _koina_readiness_snippet(server_info)
        url_ref = '$(grep KOINA_URL "' + str(server_info) + '" | cut -d= -f2)'
    else:
        readiness_block = ""
        url_ref = koina_url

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
{readiness_block}
cd {WORKTREE}
uv sync --extra calibration --quiet
uv run --extra calibration python {WINNOW_PROSIT_SCRIPT_DIR}/score_prosit.py process \\
    --denovo-model {model} \\
    --predictions-dir {predictions_dir} \\
    --hdf-dir {paths.hdf} \\
    --output-dir {output_dir} \\
    --file-idx ${{SLURM_ARRAY_TASK_ID}} \\
    --ce {collision_energy} \\
    --batch-size {batch_size} \\
    --koina-url "{url_ref}"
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
uv sync --extra calibration --quiet
uv run --extra calibration python {WINNOW_PROSIT_SCRIPT_DIR}/score_prosit.py merge \\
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
uv sync --extra calibration --quiet
uv run --extra calibration python {WINNOW_PROSIT_SCRIPT_DIR}/score_irt.py \\
    --predictor prosit \\
    --denovo-model {model} \\
    --scored-csv {output_dir}/all_scored.csv \\
    --hdf-dir {paths.hdf} \\
    --koina-url "{url_ref}" \\
    --batch-size {batch_size}
"""

    if dry_run:
        console.print("\n[yellow]DRY RUN — scripts not submitted[/yellow]\n")
        if auto_koina:
            console.print("[bold]Koina server job:[/bold]")
            console.print(_koina_server_script(logs_dir))
        console.print("[bold]Score array job:[/bold]")
        console.print(score_script)
        console.print("[bold]Merge job:[/bold]")
        console.print(merge_script)
        console.print("[bold]iRT job:[/bold]")
        console.print(irt_script)
        if auto_koina:
            console.print("[bold]Koina cleanup job:[/bold]")
            console.print("  scancel <koina_job_id>")
        return

    # ---- Submit chain ----
    koina_job_id: str | None = None

    if auto_koina:
        # Start Koina server; scoring depends on it starting (after:, not afterok:)
        koina_script = _koina_server_script(logs_dir)
        dep_str = f"afterok:{dependency}" if dependency else None
        koina_job_id = sbatch_submit(koina_script, dependency=dep_str)
        if koina_job_id is None:
            console.print("[red]Failed to submit Koina server job[/red]")
            raise typer.Exit(1)
        console.print(f"  Koina server: job {koina_job_id}")
        # Use after: (not afterok:) so scoring starts once Koina is allocated,
        # not after it exits. The readiness wait loop handles the rest.
        array_id = sbatch_submit(score_script, dependency=f"after:{koina_job_id}")
        if array_id is None:
            console.print("[red]Failed to submit score array[/red]")
            raise typer.Exit(1)
        console.print(f"  Score array: job {array_id}")
    else:
        array_id = submit_job(score_script, f"Score array ({model})", after=dependency)
        if array_id is None:
            raise typer.Exit(1)

    merge_id = submit_job(merge_script, f"Merge ({model})", after=array_id)
    if merge_id is None:
        raise typer.Exit(1)

    irt_id = submit_job(irt_script, f"iRT ({model})", after=merge_id)
    if irt_id is None:
        raise typer.Exit(1)

    # Auto-cancel Koina after iRT finishes (success or failure)
    if koina_job_id:
        cleanup_script = _koina_cleanup_script(koina_job_id, logs_dir)
        cleanup_id = sbatch_submit(cleanup_script, dependency=f"afterany:{irt_id}")
        if cleanup_id:
            console.print(f"  Koina cleanup: job {cleanup_id} (cancels {koina_job_id} after iRT)")

    # Write last job ID for downstream dependency chaining
    (output_dir / ".last_job_id").write_text(irt_id)

    chain = f"score({array_id}) -> merge({merge_id}) -> irt({irt_id})"
    if koina_job_id:
        chain = f"koina({koina_job_id}) -> {chain} -> cleanup"
    console.print(f"\n[green]Pipeline submitted for {model}:[/green] {chain}")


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

    console.print(f"\n[bold]Running SLURM Jobs:[/bold]")
    result = subprocess.run(
        [
            "squeue",
            "-u",
            getpass.getuser(),
            "-n",
            f"koina_auto,wp_score_{model},wp_merge_{model},wp_irt_{model},koina_stop",
        ],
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
