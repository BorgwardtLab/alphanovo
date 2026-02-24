#!/usr/bin/env python3
"""Run the full benchmark pipeline after predictions are ready.

Each calibration strategy has its own command.  Commands submit SLURM jobs
and can be chained via ``--dependency``.

Usage
-----
::

    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark

    # Strategy 1: Winnow-Prosit (Koina MS2 + iRT)
    uv run python experiments/new_benchmark/run_full_pipeline.py run-winnow-prosit --model alphanovo
    uv run python experiments/new_benchmark/run_full_pipeline.py run-winnow-prosit --model instanovo

    # Strategy 2: Winnow-PTCM (PeptDeepPTCM spectral features)
    uv run python experiments/new_benchmark/run_full_pipeline.py run-winnow-ptcm --model alphanovo
    uv run python experiments/new_benchmark/run_full_pipeline.py run-winnow-ptcm --model instanovo

    # Strategy 3: TabPFN-PTCM (requires PTCM scoring done first)
    uv run python experiments/new_benchmark/run_full_pipeline.py run-tabpfn-ptcm --model alphanovo

    # Analysis
    uv run python experiments/new_benchmark/run_full_pipeline.py run-analysis

    # Status
    uv run python experiments/new_benchmark/run_full_pipeline.py status
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

# Import dataset_paths from calibration common
_CALIBRATION_DIR = Path(__file__).resolve().parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import WORKTREE, dataset_paths, discover_datasets  # noqa: E402

console = Console()
app = typer.Typer(help="Benchmark pipeline orchestrator.")

SCRIPT_DIR = WORKTREE / "experiments" / "new_benchmark"
CALIBRATION_DIR = SCRIPT_DIR / "03_calibration"

INFERENCE_DIR = SCRIPT_DIR / "02_model_inference"
MODELS = ("alphanovo", "instanovo")


def _resolve_datasets(dataset: str) -> list[str]:
    """Resolve ``"all"`` to discovered datasets, else return a single-element list."""
    if dataset == "all":
        datasets = discover_datasets()
        console.print(f"[cyan]Running for all {len(datasets)} datasets: {datasets}[/cyan]\n")
        return datasets
    return [dataset]


def _run(args: list[str], description: str) -> None:
    """Run a subprocess, raising on failure."""
    result = subprocess.run(args, cwd=WORKTREE, check=False)
    if result.returncode != 0:
        console.print(f"[red]{description} failed (exit {result.returncode})[/red]")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# Preprocessing: InstaNovo
# ---------------------------------------------------------------------------


@app.command()
def preprocess_instanovo(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name (or 'all')")] = "monodelphis",
) -> None:
    """Preprocess InstaNovo predictions: fix confidence, delta_mass_ppm, split per-file."""
    for ds in _resolve_datasets(dataset):
        console.print(f"\n[bold cyan]Preprocessing InstaNovo — {ds}[/bold cyan]\n")
        _run(
            [
                "uv",
                "run",
                "python",
                str(INFERENCE_DIR / "preprocess_instanovo.py"),
                "--dataset",
                ds,
            ],
            f"InstaNovo preprocessing ({ds})",
        )


# ---------------------------------------------------------------------------
# Strategy: Winnow-Prosit
# ---------------------------------------------------------------------------


@app.command()
def run_winnow_prosit(
    model: Annotated[str, typer.Option("--model", "-m", help="Model: alphanovo or instanovo")],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name (or 'all')")] = "monodelphis",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print scripts without submitting")] = False,
    dependency: Annotated[str | None, typer.Option("--dependency", "-d", help="SLURM dependency")] = None,
) -> None:
    """Submit Winnow-Prosit scoring + calibration jobs."""
    if model not in MODELS:
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    for ds in _resolve_datasets(dataset):
        console.print(f"\n[bold cyan]Winnow-Prosit — {model} ({ds})[/bold cyan]\n")

        scoring_cmd = [
            "uv",
            "run",
            "python",
            str(CALIBRATION_DIR / "winnow_prosit" / "submit_scoring.py"),
            "submit",
            "--model",
            model,
            "--dataset",
            ds,
        ]
        if dependency:
            scoring_cmd += ["--dependency", dependency]
        if dry_run:
            scoring_cmd.append("--dry-run")

        _run(scoring_cmd, f"Winnow-Prosit scoring ({model}, {ds})")

        if not dry_run:
            console.print(
                "[yellow]Note: submit calibration after scoring completes:[/yellow]\n"
                f"  uv run python {CALIBRATION_DIR / 'winnow_prosit' / 'submit_calibration.py'} "
                f"submit --model {model} --dataset {ds} --dependency <scoring_job_id>"
            )


# ---------------------------------------------------------------------------
# Strategy: Winnow-PTCM
# ---------------------------------------------------------------------------


@app.command()
def run_winnow_ptcm(
    model: Annotated[str, typer.Option("--model", "-m", help="Model: alphanovo or instanovo")],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name (or 'all')")] = "monodelphis",
    no_tto: Annotated[bool, typer.Option("--no-tto", help="Skip test-time optimization")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print scripts without submitting")] = False,
    dependency: Annotated[str | None, typer.Option("--dependency", "-d", help="SLURM dependency")] = None,
) -> None:
    """Submit Winnow-PTCM scoring + calibration jobs."""
    if model not in MODELS:
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    for ds in _resolve_datasets(dataset):
        console.print(f"\n[bold cyan]Winnow-PTCM — {model} ({ds})[/bold cyan]\n")

        scoring_cmd = [
            "uv",
            "run",
            "python",
            str(CALIBRATION_DIR / "winnow_ptcm" / "submit_scoring.py"),
            "submit",
            "--model",
            model,
            "--dataset",
            ds,
        ]
        if no_tto:
            scoring_cmd.append("--no-tto")
        if dependency:
            scoring_cmd += ["--dependency", dependency]
        if dry_run:
            scoring_cmd.append("--dry-run")

        _run(scoring_cmd, f"Winnow-PTCM scoring ({model}, {ds})")

        if not dry_run:
            console.print(
                "[yellow]Note: submit calibration after scoring completes:[/yellow]\n"
                f"  uv run python {CALIBRATION_DIR / 'winnow_ptcm' / 'submit_calibration.py'} "
                f"submit --model {model} --dataset {ds} --dependency <merge_job_id>"
            )


# ---------------------------------------------------------------------------
# Strategy: TabPFN-PTCM
# ---------------------------------------------------------------------------


@app.command()
def run_tabpfn_ptcm(
    model: Annotated[str, typer.Option("--model", "-m", help="Model: alphanovo or instanovo")],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name (or 'all')")] = "monodelphis",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print script without submitting")] = False,
    dependency: Annotated[str | None, typer.Option("--dependency", "-d", help="SLURM dependency")] = None,
) -> None:
    """Submit TabPFN-PTCM calibration job (requires PTCM scoring done)."""
    if model not in MODELS:
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    for ds in _resolve_datasets(dataset):
        paths = dataset_paths(ds)

        # Verify PTCM scored CSV exists
        scored_path = paths.root / f"ptcm_{model}" / "all_scored.csv"
        if not scored_path.exists() and not dry_run:
            console.print(f"[red]PTCM scored CSV not found: {scored_path}[/red]")
            console.print("[yellow]Run winnow-ptcm scoring first.[/yellow]")
            raise typer.Exit(1)

        console.print(f"\n[bold cyan]TabPFN-PTCM — {model} ({ds})[/bold cyan]\n")

        cal_cmd = [
            "uv",
            "run",
            "python",
            str(CALIBRATION_DIR / "tabpfn_ptcm" / "submit_calibration.py"),
            "submit",
            "--model",
            model,
            "--dataset",
            ds,
        ]
        if dependency:
            cal_cmd += ["--dependency", dependency]
        if dry_run:
            cal_cmd.append("--dry-run")

        _run(cal_cmd, f"TabPFN-PTCM calibration ({model}, {ds})")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


@app.command()
def run_analysis(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name (or 'all')")] = "monodelphis",
) -> None:
    """Run the analysis pipeline and generate all outputs."""
    for ds in _resolve_datasets(dataset):
        paths = dataset_paths(ds)
        console.print(f"\n[bold cyan]Running Analysis Pipeline ({ds})...[/bold cyan]\n")

        _run(
            [
                "uv",
                "run",
                "python",
                str(SCRIPT_DIR / "05_analysis" / "run_all.py"),
                "--dataset",
                ds,
            ],
            f"Analysis ({ds})",
        )

        console.print(f"\n[green]Analysis complete for {ds}![/green]")
        console.print(f"Outputs saved to: {paths.root / 'analysis'}")


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


@app.command()
def status(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name (or 'all')")] = "monodelphis",
) -> None:
    """Check status of all pipeline stages."""
    import getpass

    for ds in _resolve_datasets(dataset):
        paths = dataset_paths(ds)
        console.print(f"\n[bold cyan]Pipeline Status ({ds})[/bold cyan]\n")

        hdf_files = list(paths.hdf.glob("*.hdf")) if paths.hdf.exists() else []
        n_hdf = len(hdf_files)

        # AlphaNovo inference
        console.print("[bold]AlphaNovo Inference:[/bold]")
        pred_files = list(paths.predictions.glob("*_winnow.csv")) if paths.predictions.exists() else []
        console.print(f"  Completed: {len(pred_files)} / {n_hdf} files")

        # Calibration strategies
        strategies = {
            "winnow_prosit": "Winnow-Prosit",
            "winnow_ptcm": "Winnow-PTCM",
            "tabpfn_ptcm": "TabPFN-PTCM",
        }

        for strat_key, strat_label in strategies.items():
            console.print(f"\n[bold]{strat_label}:[/bold]")
            for model in MODELS:
                cal_path = paths.root / f"{strat_key}_{model}" / "all_calibrated.csv"
                console.print(f"  {model}: {'Done' if cal_path.exists() else 'Pending'}")

        # Analysis
        console.print("\n[bold]Analysis:[/bold]")
        analysis_dir = paths.root / "analysis"
        for fname in ("matched_vs_unmatched.pdf", "fasta_enrichment_by_rank.pdf", "summary.csv"):
            fpath = analysis_dir / fname
            console.print(f"  {fname}: {'Done' if fpath.exists() else 'Pending'}")

    # Running SLURM jobs (show once, not per dataset)
    console.print("\n[bold]Running SLURM Jobs:[/bold]")
    result = subprocess.run(
        ["squeue", "-u", getpass.getuser(), "-o", "%.10i %.30j %.10T %.10M"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        lines = result.stdout.strip().split("\n")
        relevant = [
            line
            for line in lines
            if any(
                kw in line.lower()
                for kw in [
                    "jobid",
                    "winnow",
                    "prosit",
                    "ptcm",
                    "tabpfn",
                    "koina",
                    "an_",
                    "calibrat",
                ]
            )
        ]
        for line in relevant[:30]:
            console.print(f"  {line}")
        if len(relevant) <= 1:
            console.print("  No relevant jobs running")


if __name__ == "__main__":
    app()
