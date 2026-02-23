#!/usr/bin/env python3
"""Run the full benchmark pipeline after predictions are ready.

This script:
1. Runs MS2PIP scoring on AlphaNovo predictions (after inference completes)
2. Runs PeptDeepPTCM scoring on AlphaNovo predictions
3. Runs PeptDeepPTCM scoring on InstaNovo predictions
4. Runs the analysis and generates plots

Usage:
    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark
    uv run python experiments/new_benchmark/run_full_pipeline.py run-ms2pip-alphanovo
    uv run python experiments/new_benchmark/run_full_pipeline.py run-ptcm-alphanovo
    uv run python experiments/new_benchmark/run_full_pipeline.py run-ptcm-instanovo
    uv run python experiments/new_benchmark/run_full_pipeline.py run-analysis
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import typer
from rich.console import Console

console = Console()
app = typer.Typer()

WORKTREE = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark")
DATA_DIR = WORKTREE / "data" / "monodelphis"
SCRIPT_DIR = WORKTREE / "experiments" / "new_benchmark"


@app.command()
def run_ms2pip_alphanovo():
    """Submit MS2PIP scoring jobs for AlphaNovo predictions."""
    console.print("\n[bold cyan]Submitting MS2PIP AlphaNovo jobs...[/bold cyan]\n")

    # Check that predictions exist
    predictions_dir = DATA_DIR / "predictions_winnow"
    pred_files = list(predictions_dir.glob("*_winnow.csv"))

    if not pred_files:
        console.print(f"[red]No prediction files found in {predictions_dir}[/red]")
        console.print("[yellow]Wait for AlphaNovo inference to complete first.[/yellow]")
        raise typer.Exit(1)

    console.print(f"Found {len(pred_files)} prediction files")

    # Submit MS2PIP jobs
    result = subprocess.run(
        [
            "uv",
            "run",
            "python",
            str(SCRIPT_DIR / "03_winnow_scoring" / "submit_ms2pip_alphanovo.py"),
            "submit",
        ],
        cwd=WORKTREE,
        check=False,
    )

    if result.returncode != 0:
        console.print("[red]Failed to submit MS2PIP jobs[/red]")
        raise typer.Exit(1)


@app.command()
def run_ptcm_alphanovo(
    no_tto: bool = typer.Option(False, "--no-tto", help="Also run no-TTO condition"),
):
    """Submit PeptDeepPTCM scoring jobs for AlphaNovo predictions."""
    console.print("\n[bold cyan]Submitting PeptDeepPTCM AlphaNovo jobs...[/bold cyan]\n")

    predictions_dir = DATA_DIR / "predictions_winnow"
    pred_files = list(predictions_dir.glob("*_winnow.csv"))

    if not pred_files:
        console.print(f"[red]No prediction files found in {predictions_dir}[/red]")
        console.print("[yellow]Wait for AlphaNovo inference to complete first.[/yellow]")
        raise typer.Exit(1)

    console.print(f"Found {len(pred_files)} prediction files")

    # Submit TTO condition
    result = subprocess.run(
        [
            "uv",
            "run",
            "python",
            str(SCRIPT_DIR / "03_winnow_scoring" / "submit_ptcm_alphanovo.py"),
            "submit",
        ],
        cwd=WORKTREE,
        check=False,
    )

    if result.returncode != 0:
        console.print("[red]Failed to submit PeptDeepPTCM TTO jobs[/red]")
        raise typer.Exit(1)

    # Submit no-TTO condition if requested
    if no_tto:
        console.print("\n[bold cyan]Submitting no-TTO condition...[/bold cyan]\n")
        result = subprocess.run(
            [
                "uv",
                "run",
                "python",
                str(SCRIPT_DIR / "03_winnow_scoring" / "submit_ptcm_alphanovo.py"),
                "submit",
                "--no-tto",
            ],
            cwd=WORKTREE,
            check=False,
        )

        if result.returncode != 0:
            console.print("[red]Failed to submit PeptDeepPTCM no-TTO jobs[/red]")
            raise typer.Exit(1)


@app.command()
def run_ptcm_instanovo():
    """Submit PeptDeepPTCM scoring jobs for InstaNovo predictions."""
    console.print("\n[bold cyan]Submitting PeptDeepPTCM InstaNovo jobs...[/bold cyan]\n")

    predictions_csv = DATA_DIR / "winnow_results" / "instanovo" / "preprocessed_predictions.csv"
    if not predictions_csv.exists():
        console.print(f"[red]InstaNovo predictions not found: {predictions_csv}[/red]")
        raise typer.Exit(1)

    console.print(f"Predictions CSV: {predictions_csv}")

    result = subprocess.run(
        [
            "uv",
            "run",
            "python",
            str(SCRIPT_DIR / "03_winnow_scoring" / "submit_ptcm_instanovo.py"),
            "submit",
        ],
        cwd=WORKTREE,
        check=False,
    )

    if result.returncode != 0:
        console.print("[red]Failed to submit PeptDeepPTCM InstaNovo jobs[/red]")
        raise typer.Exit(1)


@app.command()
def run_winnow_mlp():
    """Run Winnow-style MLP calibration for both models using PTCM features."""
    console.print("\n[bold cyan]Running Winnow MLP Calibration...[/bold cyan]\n")

    script = str(SCRIPT_DIR / "03_winnow_scoring" / "run_winnow_mlp_calibration.py")

    for model in ("alphanovo", "instanovo"):
        console.print(f"\n[bold]Calibrating {model}...[/bold]")
        result = subprocess.run(
            ["uv", "run", "python", script, "--model", model],
            cwd=WORKTREE,
            check=False,
        )
        if result.returncode != 0:
            console.print(f"[red]Winnow MLP calibration failed for {model}[/red]")
            raise typer.Exit(1)

    console.print("\n[green]Winnow MLP calibration complete for both models![/green]")


@app.command()
def run_analysis():
    """Run the analysis pipeline and generate all outputs."""
    console.print("\n[bold cyan]Running Analysis Pipeline...[/bold cyan]\n")

    cmd = [
        "uv",
        "run",
        "python",
        str(SCRIPT_DIR / "05_analysis" / "run_all.py"),
    ]

    result = subprocess.run(cmd, cwd=WORKTREE, check=False)

    if result.returncode != 0:
        console.print("[red]Analysis failed[/red]")
        raise typer.Exit(1)

    console.print("\n[green]Analysis complete![/green]")
    console.print(f"Outputs saved to: {DATA_DIR / 'analysis'}")


@app.command()
def status():
    """Check status of all pipeline jobs."""
    import getpass

    console.print("\n[bold cyan]Pipeline Status[/bold cyan]\n")

    # Check AlphaNovo inference
    console.print("[bold]AlphaNovo Inference:[/bold]")
    predictions_dir = DATA_DIR / "predictions_winnow"
    pred_files = list(predictions_dir.glob("*_winnow.csv"))
    hdf_files = list((DATA_DIR / "hdf").glob("*.hdf"))
    console.print(f"  Completed: {len(pred_files)} / {len(hdf_files)} files")

    # Check MS2PIP AlphaNovo
    console.print("\n[bold]MS2PIP AlphaNovo:[/bold]")
    ms2pip_dir = DATA_DIR / "ms2pip_alphanovo"
    scored_files = list(ms2pip_dir.glob("scored_file_*.csv"))
    merged = ms2pip_dir / "all_scored.csv"
    console.print(f"  Scored files: {len(scored_files)} / {len(hdf_files)}")
    console.print(f"  Merged: {'Yes' if merged.exists() else 'No'}")

    # Check PeptDeepPTCM AlphaNovo
    console.print("\n[bold]PeptDeepPTCM AlphaNovo:[/bold]")
    ptcm_dir = DATA_DIR / "ptcm_alphanovo"
    ptcm_input = list((DATA_DIR / "ptcm_input").glob("ptcm_input_*.hdf")) if (DATA_DIR / "ptcm_input").exists() else []
    ptcm_predicted = (
        list((DATA_DIR / "ptcm_predicted").glob("predicted_*")) if (DATA_DIR / "ptcm_predicted").exists() else []
    )
    ptcm_scored = list(ptcm_dir.glob("scored_file_*.csv")) if ptcm_dir.exists() else []
    ptcm_merged = ptcm_dir / "all_scored.csv"
    console.print(f"  Converted: {len(ptcm_input)} / {len(hdf_files)}")
    console.print(f"  Predicted: {len(ptcm_predicted)} / {len(hdf_files)}")
    console.print(f"  Scored: {len(ptcm_scored)} / {len(hdf_files)}")
    console.print(f"  Merged: {'Yes' if ptcm_merged.exists() else 'No'}")

    # Check PeptDeepPTCM InstaNovo
    console.print("\n[bold]PeptDeepPTCM InstaNovo:[/bold]")
    ptcm_in_input = (
        list((DATA_DIR / "ptcm_input_instanovo").glob("ptcm_input_*.hdf"))
        if (DATA_DIR / "ptcm_input_instanovo").exists()
        else []
    )
    ptcm_in_predicted = (
        list((DATA_DIR / "ptcm_predicted_instanovo").glob("predicted_*"))
        if (DATA_DIR / "ptcm_predicted_instanovo").exists()
        else []
    )
    ptcm_in_dir = DATA_DIR / "ptcm_instanovo"
    ptcm_in_scored = list(ptcm_in_dir.glob("scored_file_*.csv")) if ptcm_in_dir.exists() else []
    ptcm_in_merged = ptcm_in_dir / "all_scored.csv"
    console.print(f"  Converted: {len(ptcm_in_input)} / {len(hdf_files)}")
    console.print(f"  Predicted: {len(ptcm_in_predicted)} / {len(hdf_files)}")
    console.print(f"  Scored: {len(ptcm_in_scored)} / {len(hdf_files)}")
    console.print(f"  Merged: {'Yes' if ptcm_in_merged.exists() else 'No'}")

    # Check running jobs
    console.print("\n[bold]Running SLURM Jobs:[/bold]")
    result = subprocess.run(
        ["squeue", "-u", getpass.getuser(), "-o", "%.10i %.25j %.10T %.10M"],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [
        l
        for l in result.stdout.split("\n")
        if any(
            x in l
            for x in [
                "an_",
                "ms2pip",
                "ptcm",
                "ptcm_conv_in",
                "ptcm_pred_in",
                "ptcm_score_in",
                "ptcm_merge_in",
                "JOBID",
            ]
        )
    ]
    for line in lines[:30]:
        console.print(f"  {line}")


if __name__ == "__main__":
    app()
