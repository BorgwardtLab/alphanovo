#!/usr/bin/env python3
"""Submit the RoPE AlphaNovo experiment pipeline for all datasets.

Orchestrates per-dataset:
1. AlphaNovo inference with RoPE checkpoint → predictions_rope/
2. FASTA mapping for RoPE predictions
3. Prosit scoring (with suffix _rope)
4. PTCM scoring (with suffix _rope)
5. Calibration (4 strategies, with suffix _rope)
6. Per-dataset analysis → analysis_rope/

Then combined analysis across all datasets.

Usage
-----
::

    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark

    # Dry run (all datasets)
    uv run python experiments/new_benchmark/submit_rope_experiment.py submit --dry-run

    # Submit everything
    uv run python experiments/new_benchmark/submit_rope_experiment.py submit

    # Single dataset
    uv run python experiments/new_benchmark/submit_rope_experiment.py submit --dataset monodelphis
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

_CALIBRATION_DIR = Path(__file__).resolve().parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import (
    PARTITION_CPU,
    SCRIPT_DIR,
    WORKTREE,
    dataset_paths,
    discover_datasets,
    submit_job,
)

console = Console()
app = typer.Typer(help="Submit RoPE AlphaNovo experiment pipeline.")

SUFFIX = "_rope"
CHECKPOINT = (
    "/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/rope_best_1_3_26/model-epoch09-step036770-peprecall0.3287.ckpt"
)

_DELEAKED_BASE = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/filtered_validation")
DELEAKED_HDF_MAP: dict[str, Path] = {
    "monodelphis": _DELEAKED_BASE / "Monodelphis_domestica" / "validation.hdf",
    "chromera_velia": _DELEAKED_BASE / "Chromera_Velia" / "validation.hdf",
    "neurospora_crassa": _DELEAKED_BASE / "N_crassa" / "validation.hdf",
    "oryzias_latipes": _DELEAKED_BASE / "Oryzias_latipes" / "validation.hdf",
    "phaeodactylum_tricornutum": _DELEAKED_BASE / "Phaeodactylum_tricornutum" / "validation.hdf",
}


def _resolve_datasets(dataset: str) -> list[str]:
    if dataset == "all":
        return discover_datasets()
    return [dataset]


def _submit_dataset(dataset: str, dry_run: bool, skip_inference: bool) -> None:
    """Submit the full pipeline for a single dataset."""
    paths = dataset_paths(dataset)

    console.print(f"\n[bold magenta]{'=' * 60}[/bold magenta]")
    console.print(f"[bold magenta]  Dataset: {dataset}[/bold magenta]")
    console.print(f"[bold magenta]{'=' * 60}[/bold magenta]")
    console.print(f"  Suffix: {SUFFIX}")
    console.print(f"  Checkpoint: {CHECKPOINT}")
    console.print(f"  Predictions dir: {paths.root / f'predictions{SUFFIX}'}")
    console.print()

    # Step 1: Inference
    inference_dep: str | None = None
    if skip_inference:
        console.print("[bold]Step 1: Inference — SKIPPED[/bold]")
    else:
        console.print("[bold]Step 1: AlphaNovo inference (RoPE checkpoint)[/bold]")
        if dry_run:
            console.print(
                f"  [dim]Would run: submit_alphanovo_parallel_winnow.py submit --output-suffix {SUFFIX}[/dim]"
            )
        else:
            result = subprocess.run(
                [
                    "uv",
                    "run",
                    "python",
                    str(SCRIPT_DIR / "02_model_inference" / "submit_alphanovo_parallel_winnow.py"),
                    "submit",
                    "--dataset",
                    dataset,
                    "--checkpoint",
                    CHECKPOINT,
                    "--output-suffix",
                    SUFFIX,
                    "--no-skip-existing",
                ],
                cwd=WORKTREE,
                capture_output=True,
                text=True,
                check=False,
            )
            console.print(result.stdout)
            if result.returncode != 0:
                console.print(f"[red]Inference submission failed: {result.stderr}[/red]")
                raise typer.Exit(1)

            job_ids = []
            for line in result.stdout.split("\n"):
                if "Submitted" in line and ":" in line:
                    parts = line.split()
                    for p in parts:
                        stripped = p.rstrip(":")
                        if stripped.isdigit():
                            job_ids.append(stripped)
                            break
            if job_ids:
                inference_dep = ":".join(job_ids)
                console.print(f"  [green]Inference jobs: {len(job_ids)} submitted[/green]")

    # Step 2: FASTA mapping
    console.print(f"\n[bold]Step 2: FASTA mapping for RoPE predictions ({dataset})[/bold]")
    fasta_script = f"""#!/bin/bash
#SBATCH --job-name=fasta_rope_{dataset[:8]}
#SBATCH --partition={PARTITION_CPU}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output={paths.logs}/fasta_rope_%j.out
#SBATCH --error={paths.logs}/fasta_rope_%j.err

set -e
cd {WORKTREE}
uv sync --quiet
uv run python {SCRIPT_DIR}/04_fasta_mapping/run_fasta_mapping.py run \\
    --dataset {dataset} \\
    --model alphanovo \\
    --predictions-dir {paths.root / f"predictions{SUFFIX}"} \\
    --cache-name alphanovo{SUFFIX}_raw
"""

    fasta_dep: str | None = None
    if dry_run:
        console.print("  [dim]Would submit FASTA mapping job[/dim]")
    else:
        fasta_dep = submit_job(fasta_script, f"FASTA mapping ({dataset})", after=inference_dep)

    # Step 3: Prosit scoring
    console.print(f"\n[bold]Step 3: Prosit scoring (suffix={SUFFIX}, {dataset})[/bold]")
    if dry_run:
        console.print(f"  [dim]Would run: submit_scoring.py submit --model alphanovo --suffix {SUFFIX}[/dim]")
        prosit_last_dep = None
    else:
        result = subprocess.run(
            [
                "uv",
                "run",
                "python",
                str(SCRIPT_DIR / "03_calibration" / "winnow_prosit" / "submit_scoring.py"),
                "submit",
                "--model",
                "alphanovo",
                "--dataset",
                dataset,
                "--suffix",
                SUFFIX,
                *(["--dependency", inference_dep] if inference_dep else []),
            ],
            cwd=WORKTREE,
            capture_output=True,
            text=True,
            check=False,
        )
        console.print(result.stdout)
        if result.returncode != 0:
            console.print(f"[yellow]Prosit scoring submission issue: {result.stderr}[/yellow]")

        prosit_last_job_file = paths.root / f"prosit_scored_alphanovo{SUFFIX}" / ".last_job_id"
        prosit_last_dep = prosit_last_job_file.read_text().strip() if prosit_last_job_file.exists() else None

    # Step 4: PTCM scoring
    console.print(f"\n[bold]Step 4: PTCM scoring (suffix={SUFFIX}, {dataset})[/bold]")
    if dry_run:
        console.print(f"  [dim]Would run: submit_scoring.py submit --model alphanovo --suffix {SUFFIX}[/dim]")
        ptcm_last_dep = None
    else:
        result = subprocess.run(
            [
                "uv",
                "run",
                "python",
                str(SCRIPT_DIR / "03_calibration" / "winnow_ptcm" / "submit_scoring.py"),
                "submit",
                "--model",
                "alphanovo",
                "--dataset",
                dataset,
                "--suffix",
                SUFFIX,
                *(["--dependency", inference_dep] if inference_dep else []),
            ],
            cwd=WORKTREE,
            capture_output=True,
            text=True,
            check=False,
        )
        console.print(result.stdout)
        if result.returncode != 0:
            console.print(f"[yellow]PTCM scoring submission issue: {result.stderr}[/yellow]")

        ptcm_last_job_file = paths.root / f"ptcm_scored_alphanovo{SUFFIX}" / ".last_job_id"
        ptcm_last_dep = ptcm_last_job_file.read_text().strip() if ptcm_last_job_file.exists() else None

    # Step 5: Calibration (all 4 strategies)
    console.print(f"\n[bold]Step 5: Calibration (4 strategies, suffix={SUFFIX}, {dataset})[/bold]")
    if dry_run:
        console.print(f"  [dim]Would run: submit_calibration.py submit-all --model alphanovo --suffix {SUFFIX}[/dim]")
    else:
        result = subprocess.run(
            [
                "uv",
                "run",
                "python",
                str(SCRIPT_DIR / "03_calibration" / "submit_calibration.py"),
                "submit-all",
                "--model",
                "alphanovo",
                "--dataset",
                dataset,
                "--suffix",
                SUFFIX,
                *(["--prosit-dep", prosit_last_dep] if prosit_last_dep else []),
                *(["--ptcm-dep", ptcm_last_dep] if ptcm_last_dep else []),
                *(["--extra-dep", fasta_dep] if fasta_dep else []),
            ],
            cwd=WORKTREE,
            capture_output=True,
            text=True,
            check=False,
        )
        console.print(result.stdout)
        if result.returncode != 0:
            console.print(f"[yellow]Calibration submission issue: {result.stderr}[/yellow]")

    # Step 6: Per-dataset analysis
    console.print(f"\n[bold]Step 6: Per-dataset analysis → analysis{SUFFIX}/ ({dataset})[/bold]")
    deleaked_hdf = DELEAKED_HDF_MAP.get(dataset)
    deleaked_flag = f"--deleaked-hdf {deleaked_hdf}" if deleaked_hdf and deleaked_hdf.exists() else ""

    analysis_script = f"""#!/bin/bash
#SBATCH --job-name=analysis_rope_{dataset[:8]}
#SBATCH --partition={PARTITION_CPU}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output={paths.logs}/analysis_rope_%j.out
#SBATCH --error={paths.logs}/analysis_rope_%j.err

set -e
cd {WORKTREE}
uv sync --quiet
uv run python {SCRIPT_DIR}/05_analysis/run_all.py \\
    --dataset {dataset} \\
    --output-dir analysis{SUFFIX} \\
    --alphanovo-key alphanovo{SUFFIX} {deleaked_flag}
"""

    if dry_run:
        console.print("  [dim]Would submit per-dataset analysis job[/dim]")
    else:
        # Depend on calibration jobs finishing — use a generous afterany on all prior deps
        all_deps = [d for d in [prosit_last_dep, ptcm_last_dep, fasta_dep] if d]
        submit_job(analysis_script, f"Analysis ({dataset})", after=all_deps or None)


@app.command()
def submit(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name or 'all'")] = "all",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print plan without submitting")] = False,
    skip_inference: Annotated[bool, typer.Option("--skip-inference", help="Skip inference (already done)")] = False,
) -> None:
    """Submit the full RoPE experiment pipeline."""
    datasets = _resolve_datasets(dataset)

    console.print("\n[bold cyan]RoPE AlphaNovo Experiment[/bold cyan]")
    console.print(f"  Datasets: {datasets}")
    console.print(f"  Checkpoint: {CHECKPOINT}")
    console.print(f"  Suffix: {SUFFIX}")
    console.print()

    for ds in datasets:
        _submit_dataset(ds, dry_run=dry_run, skip_inference=skip_inference)

    # Step 7: Combined analysis (all datasets together)
    if len(datasets) > 1:
        console.print(f"\n[bold]Step 7: Combined analysis (all datasets)[/bold]")
        combined_script = f"""#!/bin/bash
#SBATCH --job-name=combined_rope
#SBATCH --partition={PARTITION_CPU}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output={WORKTREE}/data/logs/combined_rope_%j.out
#SBATCH --error={WORKTREE}/data/logs/combined_rope_%j.err

set -e
cd {WORKTREE}
uv sync --quiet
uv run python {SCRIPT_DIR}/05_analysis/run_combined.py \\
    --alphanovo-key alphanovo{SUFFIX} \\
    --output-dir {WORKTREE}/data/combined_analysis{SUFFIX}
"""

        if dry_run:
            console.print("  [dim]Would submit combined analysis job (depends on all per-dataset analyses)[/dim]")
        else:
            Path(f"{WORKTREE}/data/logs").mkdir(parents=True, exist_ok=True)
            submit_job(combined_script, "Combined analysis")

    console.print(f"\n[bold green]Pipeline {'planned' if dry_run else 'submitted'}![/bold green]")


if __name__ == "__main__":
    app()
