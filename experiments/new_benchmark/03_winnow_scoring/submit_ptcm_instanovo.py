#!/usr/bin/env python3
"""Submit SLURM jobs for PeptDeepPTCM scoring of InstaNovo predictions.

Dependency chain:
  [Convert jobs x24] (CPU) → [Predict jobs x24] (GPU, PTCM venv) →
  [Score jobs x24] (CPU) → [Merge job] (CPU)

Usage:
    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark
    uv run python experiments/new_benchmark/03_winnow_scoring/submit_ptcm_instanovo.py submit
    uv run python experiments/new_benchmark/03_winnow_scoring/submit_ptcm_instanovo.py submit --dry-run
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from textwrap import dedent

import typer
from rich.console import Console

console = Console()
app = typer.Typer()

# Paths
WORKTREE = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark")
DATA_DIR = WORKTREE / "data" / "monodelphis"
SCRIPT_DIR = WORKTREE / "experiments" / "new_benchmark"
HDF_DIR = DATA_DIR / "hdf"
PREDICTIONS_CSV = DATA_DIR / "winnow_results" / "instanovo" / "preprocessed_predictions.csv"

# PeptDeepPTCM paths
PTCM_REPO = Path("/fs/pool/pool-hartout/Documents/Git/peptdeepptcm")
PTCM_VENV = PTCM_REPO / ".venv"
PTCM_MODEL_DIR = PTCM_REPO / "PTCM_631"

# Context paths
CONTEXT_PATH = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.7/context/contexts_PTCM598.json")

# Output directories
PTCM_INPUT_DIR = DATA_DIR / "ptcm_input_instanovo"
PTCM_PREDICTED_DIR = DATA_DIR / "ptcm_predicted_instanovo"
PTCM_SCORED_DIR = DATA_DIR / "ptcm_instanovo"
LOG_DIR = DATA_DIR / "logs"

# SLURM settings
PARTITION_CPU = "p.hpcl8"
PARTITION_GPU = "p.hpcl94g"


def get_num_hdf_files() -> int:
    """Count number of HDF files."""
    return len(list(HDF_DIR.glob("*.hdf")))


def create_convert_script(file_idx: int) -> str:
    """Create SLURM job script for conversion step."""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_conv_in_{file_idx}
        #SBATCH --output={LOG_DIR}/ptcm_conv_in_{file_idx}_%j.out
        #SBATCH --error={LOG_DIR}/ptcm_conv_in_{file_idx}_%j.err
        #SBATCH --time=00:30:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=16G

        echo "Converting InstaNovo file {file_idx} to alphabase HDF"
        echo "Time: $(date)"
        echo "Node: $(hostname)"

        cd {SCRIPT_DIR}

        uv run python 03_winnow_scoring/convert_instanovo_to_ptcm.py convert \\
            --predictions-csv {PREDICTIONS_CSV} \\
            --hdf-dir {HDF_DIR} \\
            --output-dir {PTCM_INPUT_DIR} \\
            --context-path {CONTEXT_PATH} \\
            --file-idx {file_idx}

        echo "Convert {file_idx} complete"
        echo "End time: $(date)"
    """)


def create_predict_script(file_idx: int) -> str:
    """Create SLURM job script for PeptDeepPTCM prediction."""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_pred_in_{file_idx}
        #SBATCH --output={LOG_DIR}/ptcm_pred_in_{file_idx}_%j.out
        #SBATCH --error={LOG_DIR}/ptcm_pred_in_{file_idx}_%j.err
        #SBATCH --time=04:00:00
        #SBATCH --partition={PARTITION_GPU}
        #SBATCH --gres=gpu:h100:1
        #SBATCH --cpus-per-task=8
        #SBATCH --mem=64G

        echo "PeptDeepPTCM prediction for InstaNovo file {file_idx}"
        echo "Time: $(date)"
        echo "Node: $(hostname)"
        echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"

        # Activate PTCM venv
        source {PTCM_VENV}/bin/activate

        cd {SCRIPT_DIR}

        python 03_winnow_scoring/run_ptcm_scoring.py predict \\
            --input-hdf {PTCM_INPUT_DIR}/ptcm_input_{file_idx}.hdf \\
            --output-dir {PTCM_PREDICTED_DIR} \\
            --context-path {CONTEXT_PATH} \\
            --model-dir {PTCM_MODEL_DIR} \\
            --file-idx {file_idx}

        echo "Prediction {file_idx} complete"
        echo "End time: $(date)"
    """)


def create_score_script(file_idx: int) -> str:
    """Create SLURM job script for spectral scoring."""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_score_in_{file_idx}
        #SBATCH --output={LOG_DIR}/ptcm_score_in_{file_idx}_%j.out
        #SBATCH --error={LOG_DIR}/ptcm_score_in_{file_idx}_%j.err
        #SBATCH --time=02:00:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=32G

        echo "Scoring InstaNovo file {file_idx} with PeptDeepPTCM predictions"
        echo "Time: $(date)"

        cd {SCRIPT_DIR}

        uv run python 03_winnow_scoring/run_ptcm_scoring.py score \\
            --predicted-dir {PTCM_PREDICTED_DIR} \\
            --predictions-dir {PTCM_INPUT_DIR} \\
            --hdf-dir {HDF_DIR} \\
            --input-dir {PTCM_INPUT_DIR} \\
            --output-dir {PTCM_SCORED_DIR} \\
            --file-idx {file_idx}

        echo "Score {file_idx} complete"
        echo "End time: $(date)"
    """)


def create_merge_script() -> str:
    """Create merge job script."""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_merge_in
        #SBATCH --output={LOG_DIR}/ptcm_merge_in_%j.out
        #SBATCH --error={LOG_DIR}/ptcm_merge_in_%j.err
        #SBATCH --time=00:30:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=32G

        echo "Merging PeptDeepPTCM scored files for InstaNovo"
        echo "Time: $(date)"

        cd {SCRIPT_DIR}

        uv run python 03_winnow_scoring/run_ptcm_scoring.py merge \\
            --output-dir {PTCM_SCORED_DIR}

        echo "Merge complete"
        echo "End time: $(date)"
    """)


def sbatch_submit(script: str, dependency: str | None = None) -> str | None:
    """Submit a SLURM job and return the job ID."""
    cmd = ["sbatch"]
    if dependency:
        cmd.append(f"--dependency={dependency}")

    result = subprocess.run(
        cmd,
        input=script,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode == 0:
        return result.stdout.strip().split()[-1]
    console.print(f"  [red]sbatch failed: {result.stderr.strip()}[/red]")
    return None


@app.command()
def submit(
    dry_run: bool = typer.Option(False, "--dry-run", help="Print scripts without submitting"),
    dependency: str | None = typer.Option(None, "--dependency", "-d", help="SLURM job dependency (afterok:JOBID)"),
):
    """Submit PeptDeepPTCM scoring pipeline for InstaNovo predictions."""
    num_files = get_num_hdf_files()

    console.print(f"\n[bold cyan]PeptDeepPTCM Scoring Pipeline — InstaNovo[/bold cyan]")
    console.print(f"  HDF files: {num_files}")
    console.print(f"  Predictions CSV: {PREDICTIONS_CSV}")
    console.print(f"  Context: {CONTEXT_PATH}")
    console.print(f"  Model: {PTCM_MODEL_DIR}")
    console.print(f"  PTCM venv: {PTCM_VENV}")
    console.print(f"  Input dir: {PTCM_INPUT_DIR}")
    console.print(f"  Predicted dir: {PTCM_PREDICTED_DIR}")
    console.print(f"  Scored dir: {PTCM_SCORED_DIR}")
    if dependency:
        console.print(f"  Dependency: {dependency}")
    console.print()

    if not PTCM_VENV.exists():
        console.print(f"[red]PTCM venv not found at {PTCM_VENV}[/red]")
        console.print("[yellow]Create it with: cd peptdeepptcm && python -m venv .venv && pip install -e .[/yellow]")
        raise typer.Exit(1)

    if not PREDICTIONS_CSV.exists():
        console.print(f"[red]Predictions CSV not found: {PREDICTIONS_CSV}[/red]")
        raise typer.Exit(1)

    # Ensure directories exist
    for d in [PTCM_INPUT_DIR, PTCM_PREDICTED_DIR, PTCM_SCORED_DIR, LOG_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    if dry_run:
        console.print("[dim]Dry run — showing first job scripts[/dim]\n")
        console.print("[bold]Convert job 0:[/bold]")
        console.print(create_convert_script(0))
        console.print("[bold]Predict job 0:[/bold]")
        console.print(create_predict_script(0))
        console.print("[bold]Score job 0:[/bold]")
        console.print(create_score_script(0))
        console.print("[bold]Merge job:[/bold]")
        console.print(create_merge_script())
        return

    # Phase 1: Convert jobs (CPU, parallel)
    console.print("[bold]Phase 1: Converting InstaNovo predictions to alphabase HDF[/bold]")
    convert_job_ids = []
    for i in range(num_files):
        dep = f"afterok:{dependency}" if dependency else None
        script = create_convert_script(i)
        job_id = sbatch_submit(script, dependency=dep)
        if job_id:
            convert_job_ids.append(job_id)
            console.print(f"  Convert {i}: {job_id}")

    # Phase 2: Predict jobs (GPU, parallel, depends on convert)
    console.print(f"\n[bold]Phase 2: PeptDeepPTCM prediction ({num_files} GPU jobs)[/bold]")
    predict_job_ids = []
    for i in range(num_files):
        dep_str = f"afterok:{convert_job_ids[i]}" if i < len(convert_job_ids) else None
        script = create_predict_script(i)
        job_id = sbatch_submit(script, dependency=dep_str)
        if job_id:
            predict_job_ids.append(job_id)
            console.print(f"  Predict {i}: {job_id}")

    # Phase 3: Score jobs (CPU, parallel, depends on predict)
    console.print(f"\n[bold]Phase 3: Spectral scoring ({num_files} CPU jobs)[/bold]")
    score_job_ids = []
    for i in range(num_files):
        dep_str = f"afterok:{predict_job_ids[i]}" if i < len(predict_job_ids) else None
        script = create_score_script(i)
        job_id = sbatch_submit(script, dependency=dep_str)
        if job_id:
            score_job_ids.append(job_id)
            console.print(f"  Score {i}: {job_id}")

    # Phase 4: Merge job (depends on all score jobs)
    console.print(f"\n[bold]Phase 4: Merge[/bold]")
    if score_job_ids:
        dep_str = f"afterok:{':'.join(score_job_ids)}"
        script = create_merge_script()
        merge_id = sbatch_submit(script, dependency=dep_str)
        if merge_id:
            console.print(f"  Merge: {merge_id}")

    total_jobs = len(convert_job_ids) + len(predict_job_ids) + len(score_job_ids) + 1
    console.print(f"\n[green]Submitted {total_jobs} jobs[/green]")
    console.print(f"Output will be in: {PTCM_SCORED_DIR}")


@app.command()
def status():
    """Check status of PeptDeepPTCM InstaNovo jobs."""
    import getpass

    console.print(f"\n[bold cyan]PeptDeepPTCM InstaNovo Status[/bold cyan]\n")

    num_files = get_num_hdf_files()

    # Check convert
    convert_files = list(PTCM_INPUT_DIR.glob("ptcm_input_*.hdf"))
    console.print(f"[bold]Convert:[/bold] {len(convert_files)} / {num_files}")

    # Check predict
    predict_files = list(PTCM_PREDICTED_DIR.glob("predicted_*.hdf"))
    console.print(f"[bold]Predict:[/bold] {len(predict_files)} / {num_files}")

    # Check score
    score_files = list(PTCM_SCORED_DIR.glob("scored_file_*.csv"))
    console.print(f"[bold]Score:[/bold] {len(score_files)} / {num_files}")

    # Check merge
    merged = PTCM_SCORED_DIR / "all_scored.csv"
    console.print(f"[bold]Merged:[/bold] {'Yes' if merged.exists() else 'No'}")

    # Running jobs
    console.print(f"\n[bold]Running SLURM Jobs:[/bold]")
    result = subprocess.run(
        [
            "squeue",
            "-u",
            getpass.getuser(),
            "-n",
            "ptcm_conv_in,ptcm_pred_in,ptcm_score_in,ptcm_merge_in",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stdout.strip():
        console.print(result.stdout)
    else:
        console.print("  No PeptDeepPTCM InstaNovo jobs running")


if __name__ == "__main__":
    app()
