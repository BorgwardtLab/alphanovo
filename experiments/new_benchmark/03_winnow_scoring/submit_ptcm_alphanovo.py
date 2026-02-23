#!/usr/bin/env python3
"""Submit SLURM jobs for PeptDeepPTCM scoring of AlphaNovo predictions.

Dependency chain:
  [Convert jobs x24] (CPU) → [Predict jobs x24] (GPU, PTCM venv) →
  [Score jobs x24] (CPU) → [Merge job] (CPU)

Supports both TTO (pre-computed context) and no-TTO (zero context) conditions.

Usage:
    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark
    uv run python experiments/new_benchmark/03_winnow_scoring/submit_ptcm_alphanovo.py submit
    uv run python experiments/new_benchmark/03_winnow_scoring/submit_ptcm_alphanovo.py submit --no-tto
    uv run python experiments/new_benchmark/03_winnow_scoring/submit_ptcm_alphanovo.py submit --dry-run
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
PREDICTIONS_DIR = DATA_DIR / "predictions_winnow"

# PeptDeepPTCM paths
PTCM_REPO = Path("/fs/pool/pool-hartout/Documents/Git/peptdeepptcm")
PTCM_VENV = PTCM_REPO / ".venv"
PTCM_MODEL_DIR = PTCM_REPO / "PTCM_631"

# Context paths
CONTEXT_PATH = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.7/context/contexts_PTCM598.json")

# SLURM settings
PARTITION_CPU = "p.hpcl8"
PARTITION_GPU = "p.hpcl94g"


def get_output_dirs(no_tto: bool) -> tuple[Path, Path, Path, Path]:
    """Get output directories based on condition."""
    suffix = "_no_tto" if no_tto else ""
    ptcm_input_dir = DATA_DIR / f"ptcm_input{suffix}"
    ptcm_predicted_dir = DATA_DIR / f"ptcm_predicted{suffix}"
    ptcm_scored_dir = DATA_DIR / f"ptcm_alphanovo{suffix}"
    log_dir = DATA_DIR / "logs"
    return ptcm_input_dir, ptcm_predicted_dir, ptcm_scored_dir, log_dir


def get_context_path(no_tto: bool) -> Path:
    """Get context path based on condition."""
    if no_tto:
        return DATA_DIR / "ptcm_input_no_tto" / "zero_context.json"
    return CONTEXT_PATH


def get_num_hdf_files() -> int:
    """Count number of HDF files."""
    return len(list(HDF_DIR.glob("*.hdf")))


def create_convert_script(
    file_idx: int,
    ptcm_input_dir: Path,
    log_dir: Path,
    no_tto: bool,
) -> str:
    """Create SLURM job script for conversion step."""
    suffix = "_notto" if no_tto else ""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_conv{suffix}_{file_idx}
        #SBATCH --output={log_dir}/ptcm_conv{suffix}_{file_idx}_%j.out
        #SBATCH --error={log_dir}/ptcm_conv{suffix}_{file_idx}_%j.err
        #SBATCH --time=00:30:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=16G

        echo "Converting file {file_idx} to alphabase HDF"
        echo "Time: $(date)"
        echo "Node: $(hostname)"

        cd {SCRIPT_DIR}

        uv run python 03_winnow_scoring/convert_alphanovo_to_ptcm.py convert \\
            --predictions-dir {PREDICTIONS_DIR} \\
            --hdf-dir {HDF_DIR} \\
            --output-dir {ptcm_input_dir} \\
            --context-path {CONTEXT_PATH} \\
            --file-idx {file_idx}

        echo "Convert {file_idx} complete"
        echo "End time: $(date)"
    """)


def create_zero_context_script(ptcm_input_dir: Path, log_dir: Path) -> str:
    """Create SLURM script to generate zero context file."""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_zeroctx
        #SBATCH --output={log_dir}/ptcm_zeroctx_%j.out
        #SBATCH --error={log_dir}/ptcm_zeroctx_%j.err
        #SBATCH --time=00:10:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=1
        #SBATCH --mem=4G

        echo "Creating zero context file"
        cd {SCRIPT_DIR}

        uv run python 03_winnow_scoring/convert_alphanovo_to_ptcm.py create-zero-ctx \\
            --context-path {CONTEXT_PATH} \\
            --output {ptcm_input_dir}/zero_context.json

        echo "Zero context created"
    """)


def create_predict_script(
    file_idx: int,
    ptcm_input_dir: Path,
    ptcm_predicted_dir: Path,
    context_path: Path,
    log_dir: Path,
    no_tto: bool,
) -> str:
    """Create SLURM job script for PeptDeepPTCM prediction."""
    suffix = "_notto" if no_tto else ""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_pred{suffix}_{file_idx}
        #SBATCH --output={log_dir}/ptcm_pred{suffix}_{file_idx}_%j.out
        #SBATCH --error={log_dir}/ptcm_pred{suffix}_{file_idx}_%j.err
        #SBATCH --time=04:00:00
        #SBATCH --partition={PARTITION_GPU}
        #SBATCH --gres=gpu:h100:1
        #SBATCH --cpus-per-task=8
        #SBATCH --mem=64G

        echo "PeptDeepPTCM prediction for file {file_idx}"
        echo "Time: $(date)"
        echo "Node: $(hostname)"
        echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"

        # Activate PTCM venv
        source {PTCM_VENV}/bin/activate

        cd {SCRIPT_DIR}

        python 03_winnow_scoring/run_ptcm_scoring.py predict \\
            --input-hdf {ptcm_input_dir}/ptcm_input_{file_idx}.hdf \\
            --output-dir {ptcm_predicted_dir} \\
            --context-path {context_path} \\
            --model-dir {PTCM_MODEL_DIR} \\
            --file-idx {file_idx}

        echo "Prediction {file_idx} complete"
        echo "End time: $(date)"
    """)


def create_score_script(
    file_idx: int,
    ptcm_predicted_dir: Path,
    ptcm_input_dir: Path,
    ptcm_scored_dir: Path,
    log_dir: Path,
    no_tto: bool,
) -> str:
    """Create SLURM job script for spectral scoring."""
    suffix = "_notto" if no_tto else ""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_score{suffix}_{file_idx}
        #SBATCH --output={log_dir}/ptcm_score{suffix}_{file_idx}_%j.out
        #SBATCH --error={log_dir}/ptcm_score{suffix}_{file_idx}_%j.err
        #SBATCH --time=02:00:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=32G

        echo "Scoring file {file_idx} with PeptDeepPTCM predictions"
        echo "Time: $(date)"

        cd {SCRIPT_DIR}

        uv run python 03_winnow_scoring/run_ptcm_scoring.py score \\
            --predicted-dir {ptcm_predicted_dir} \\
            --predictions-dir {PREDICTIONS_DIR} \\
            --hdf-dir {HDF_DIR} \\
            --input-dir {ptcm_input_dir} \\
            --output-dir {ptcm_scored_dir} \\
            --file-idx {file_idx}

        echo "Score {file_idx} complete"
        echo "End time: $(date)"
    """)


def create_merge_script(ptcm_scored_dir: Path, log_dir: Path, no_tto: bool) -> str:
    """Create merge job script."""
    suffix = "_notto" if no_tto else ""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_merge{suffix}
        #SBATCH --output={log_dir}/ptcm_merge{suffix}_%j.out
        #SBATCH --error={log_dir}/ptcm_merge{suffix}_%j.err
        #SBATCH --time=00:30:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=32G

        echo "Merging PeptDeepPTCM scored files"
        echo "Time: $(date)"

        cd {SCRIPT_DIR}

        uv run python 03_winnow_scoring/run_ptcm_scoring.py merge \\
            --output-dir {ptcm_scored_dir}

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
    no_tto: bool = typer.Option(False, "--no-tto", help="Use zero context (no TTO)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print scripts without submitting"),
    dependency: str | None = typer.Option(None, "--dependency", "-d", help="SLURM job dependency (afterok:JOBID)"),
):
    """Submit PeptDeepPTCM scoring pipeline for AlphaNovo predictions."""
    num_files = get_num_hdf_files()
    ptcm_input_dir, ptcm_predicted_dir, ptcm_scored_dir, log_dir = get_output_dirs(no_tto)
    context_path = get_context_path(no_tto)
    condition = "no-TTO (zero context)" if no_tto else "TTO (pre-computed context)"

    console.print(f"\n[bold cyan]PeptDeepPTCM Scoring Pipeline[/bold cyan]")
    console.print(f"  Condition: {condition}")
    console.print(f"  HDF files: {num_files}")
    console.print(f"  Context: {context_path}")
    console.print(f"  Model: {PTCM_MODEL_DIR}")
    console.print(f"  PTCM venv: {PTCM_VENV}")
    console.print(f"  Input dir: {ptcm_input_dir}")
    console.print(f"  Predicted dir: {ptcm_predicted_dir}")
    console.print(f"  Scored dir: {ptcm_scored_dir}")
    if dependency:
        console.print(f"  Dependency: {dependency}")
    console.print()

    if not PTCM_VENV.exists():
        console.print(f"[red]PTCM venv not found at {PTCM_VENV}[/red]")
        console.print("[yellow]Create it with: cd peptdeepptcm && python -m venv .venv && pip install -e .[/yellow]")
        raise typer.Exit(1)

    # Ensure directories exist
    for d in [ptcm_input_dir, ptcm_predicted_dir, ptcm_scored_dir, log_dir]:
        d.mkdir(parents=True, exist_ok=True)

    if dry_run:
        console.print("[dim]Dry run - showing first job scripts[/dim]\n")
        console.print("[bold]Convert job 0:[/bold]")
        console.print(create_convert_script(0, ptcm_input_dir, log_dir, no_tto))
        if no_tto:
            console.print("[bold]Zero context job:[/bold]")
            console.print(create_zero_context_script(ptcm_input_dir, log_dir))
        console.print("[bold]Predict job 0:[/bold]")
        console.print(create_predict_script(0, ptcm_input_dir, ptcm_predicted_dir, context_path, log_dir, no_tto))
        console.print("[bold]Score job 0:[/bold]")
        console.print(create_score_script(0, ptcm_predicted_dir, ptcm_input_dir, ptcm_scored_dir, log_dir, no_tto))
        console.print("[bold]Merge job:[/bold]")
        console.print(create_merge_script(ptcm_scored_dir, log_dir, no_tto))
        return

    # Phase 1: Convert jobs (CPU, parallel)
    console.print("[bold]Phase 1: Converting predictions to alphabase HDF[/bold]")
    convert_job_ids = []
    for i in range(num_files):
        dep = f"afterok:{dependency}" if dependency else None
        script = create_convert_script(i, ptcm_input_dir, log_dir, no_tto)
        job_id = sbatch_submit(script, dependency=dep)
        if job_id:
            convert_job_ids.append(job_id)
            console.print(f"  Convert {i}: {job_id}")

    # Phase 1b: Zero context (if no-TTO)
    zero_ctx_job_id = None
    if no_tto:
        script = create_zero_context_script(ptcm_input_dir, log_dir)
        dep = f"afterok:{dependency}" if dependency else None
        zero_ctx_job_id = sbatch_submit(script, dependency=dep)
        if zero_ctx_job_id:
            console.print(f"  Zero context: {zero_ctx_job_id}")

    # Phase 2: Predict jobs (GPU, parallel, depends on convert)
    console.print(f"\n[bold]Phase 2: PeptDeepPTCM prediction ({num_files} GPU jobs)[/bold]")
    predict_job_ids = []
    for i in range(num_files):
        deps = [convert_job_ids[i]] if i < len(convert_job_ids) else []
        if zero_ctx_job_id:
            deps.append(zero_ctx_job_id)
        dep_str = f"afterok:{':'.join(deps)}" if deps else None

        script = create_predict_script(i, ptcm_input_dir, ptcm_predicted_dir, context_path, log_dir, no_tto)
        job_id = sbatch_submit(script, dependency=dep_str)
        if job_id:
            predict_job_ids.append(job_id)
            console.print(f"  Predict {i}: {job_id}")

    # Phase 3: Score jobs (CPU, parallel, depends on predict)
    console.print(f"\n[bold]Phase 3: Spectral scoring ({num_files} CPU jobs)[/bold]")
    score_job_ids = []
    for i in range(num_files):
        dep_str = f"afterok:{predict_job_ids[i]}" if i < len(predict_job_ids) else None

        script = create_score_script(i, ptcm_predicted_dir, ptcm_input_dir, ptcm_scored_dir, log_dir, no_tto)
        job_id = sbatch_submit(script, dependency=dep_str)
        if job_id:
            score_job_ids.append(job_id)
            console.print(f"  Score {i}: {job_id}")

    # Phase 4: Merge job (depends on all score jobs)
    console.print(f"\n[bold]Phase 4: Merge[/bold]")
    if score_job_ids:
        dep_str = f"afterok:{':'.join(score_job_ids)}"
        script = create_merge_script(ptcm_scored_dir, log_dir, no_tto)
        merge_id = sbatch_submit(script, dependency=dep_str)
        if merge_id:
            console.print(f"  Merge: {merge_id}")

    console.print(
        f"\n[green]Submitted {len(convert_job_ids) + len(predict_job_ids) + len(score_job_ids) + 1} jobs[/green]"
    )
    console.print(f"Output will be in: {ptcm_scored_dir}")


@app.command()
def status(
    no_tto: bool = typer.Option(False, "--no-tto", help="Check no-TTO condition"),
):
    """Check status of PeptDeepPTCM jobs."""
    import getpass

    ptcm_input_dir, ptcm_predicted_dir, ptcm_scored_dir, _ = get_output_dirs(no_tto)
    condition = "no-TTO" if no_tto else "TTO"

    console.print(f"\n[bold cyan]PeptDeepPTCM Status ({condition})[/bold cyan]\n")

    num_files = get_num_hdf_files()

    # Check convert
    convert_files = list(ptcm_input_dir.glob("ptcm_input_*.hdf"))
    console.print(f"[bold]Convert:[/bold] {len(convert_files)} / {num_files}")

    # Check predict
    predict_files = list(ptcm_predicted_dir.glob("predicted_*.hdf"))
    console.print(f"[bold]Predict:[/bold] {len(predict_files)} / {num_files}")

    # Check score
    score_files = list(ptcm_scored_dir.glob("scored_file_*.csv"))
    console.print(f"[bold]Score:[/bold] {len(score_files)} / {num_files}")

    # Check merge
    merged = ptcm_scored_dir / "all_scored.csv"
    console.print(f"[bold]Merged:[/bold] {'Yes' if merged.exists() else 'No'}")

    # Running jobs
    console.print(f"\n[bold]Running SLURM Jobs:[/bold]")
    result = subprocess.run(
        [
            "squeue",
            "-u",
            getpass.getuser(),
            "-n",
            "ptcm_conv,ptcm_pred,ptcm_score,ptcm_merge,"
            "ptcm_conv_notto,ptcm_pred_notto,ptcm_score_notto,ptcm_merge_notto",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stdout.strip():
        console.print(result.stdout)
    else:
        console.print("  No PeptDeepPTCM jobs running")


if __name__ == "__main__":
    app()
