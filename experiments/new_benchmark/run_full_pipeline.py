#!/usr/bin/env python3
"""Benchmark pipeline orchestrator.

Parameterized interface for scoring and calibration, supporting the full
2x2 matrix of predictor (prosit/ptcm) x classifier (mlp/tabpfn).

Usage
-----
::

    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark

    # Score with a specific predictor
    uv run python experiments/new_benchmark/run_full_pipeline.py score \
        --predictor prosit --model alphanovo
    uv run python experiments/new_benchmark/run_full_pipeline.py score \
        --predictor ptcm --model instanovo

    # Calibrate with a specific predictor + classifier
    uv run python experiments/new_benchmark/run_full_pipeline.py calibrate \
        --predictor prosit --classifier mlp --model alphanovo
    uv run python experiments/new_benchmark/run_full_pipeline.py calibrate \
        --predictor ptcm --classifier tabpfn --model instanovo

    # Run everything for a model
    uv run python experiments/new_benchmark/run_full_pipeline.py run-all \
        --model alphanovo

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

_CALIBRATION_DIR = Path(__file__).resolve().parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import (  # noqa: E402
    VALID_CLASSIFIERS,
    VALID_MODELS,
    VALID_PREDICTORS,
    WORKTREE,
    dataset_paths,
    discover_datasets,
)

console = Console()
app = typer.Typer(help="Benchmark pipeline orchestrator.")

SCRIPT_DIR = WORKTREE / "experiments" / "new_benchmark"
CALIBRATION_DIR = SCRIPT_DIR / "03_calibration"
INFERENCE_DIR = SCRIPT_DIR / "02_model_inference"

MODELS = VALID_MODELS
PREDICTORS = VALID_PREDICTORS
CLASSIFIERS = VALID_CLASSIFIERS

# Deleaked validation HDF paths (training-set-filtered ground truth).
_DELEAKED_BASE = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/filtered_validation")
DELEAKED_HDF_MAP: dict[str, Path] = {
    "monodelphis": _DELEAKED_BASE / "Monodelphis_domestica" / "validation.hdf",
    "chromera_velia": _DELEAKED_BASE / "Chromera_Velia" / "validation.hdf",
    "neurospora_crassa": _DELEAKED_BASE / "N_crassa" / "validation.hdf",
    "oryzias_latipes": _DELEAKED_BASE / "Oryzias_latipes" / "validation.hdf",
    "phaeodactylum_tricornutum": _DELEAKED_BASE / "Phaeodactylum_tricornutum" / "validation.hdf",
}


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
# Preprocessing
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
# Scoring
# ---------------------------------------------------------------------------


@app.command()
def score(
    predictor: Annotated[str, typer.Option("--predictor", "-p", help="Predictor: prosit or ptcm")],
    model: Annotated[str, typer.Option("--model", "-m", help="Model: alphanovo or instanovo")],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name (or 'all')")] = "monodelphis",
    no_tto: Annotated[bool, typer.Option("--no-tto", help="Skip test-time optimization (PTCM only)")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print scripts without submitting")] = False,
    dependency: Annotated[str | None, typer.Option("--dependency", "-d", help="SLURM dependency")] = None,
) -> None:
    """Submit scoring jobs for a given predictor + model."""
    if predictor not in PREDICTORS:
        console.print(f"[red]Unknown predictor: {predictor}. Choose from {PREDICTORS}[/red]")
        raise typer.Exit(1)
    if model not in MODELS:
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    for ds in _resolve_datasets(dataset):
        console.print(f"\n[bold cyan]Scoring: {predictor} — {model} ({ds})[/bold cyan]\n")

        if predictor == "prosit":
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
        else:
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

        _run(scoring_cmd, f"{predictor} scoring ({model}, {ds})")


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


@app.command()
def calibrate(
    predictor: Annotated[str, typer.Option("--predictor", "-p", help="Predictor: prosit or ptcm")],
    classifier: Annotated[str, typer.Option("--classifier", "-c", help="Classifier: mlp or tabpfn")],
    model: Annotated[str, typer.Option("--model", "-m", help="Model: alphanovo or instanovo")],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name (or 'all')")] = "monodelphis",
    dependency: Annotated[str | None, typer.Option("--dependency", "-d", help="SLURM dependency")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print script without submitting")] = False,
) -> None:
    """Submit a calibration job for a given predictor + classifier + model."""
    if predictor not in PREDICTORS:
        console.print(f"[red]Unknown predictor: {predictor}[/red]")
        raise typer.Exit(1)
    if classifier not in CLASSIFIERS:
        console.print(f"[red]Unknown classifier: {classifier}[/red]")
        raise typer.Exit(1)
    if model not in MODELS:
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    for ds in _resolve_datasets(dataset):
        console.print(f"\n[bold cyan]Calibration: {classifier}+{predictor} — {model} ({ds})[/bold cyan]\n")

        cal_cmd = [
            "uv",
            "run",
            "python",
            str(CALIBRATION_DIR / "submit_calibration.py"),
            "submit",
            "--predictor",
            predictor,
            "--classifier",
            classifier,
            "--model",
            model,
            "--dataset",
            ds,
        ]
        if dependency:
            cal_cmd += ["--dependency", dependency]
        if dry_run:
            cal_cmd.append("--dry-run")

        _run(cal_cmd, f"{classifier}+{predictor} calibration ({model}, {ds})")


# ---------------------------------------------------------------------------
# Run all
# ---------------------------------------------------------------------------


@app.command()
def run_all(
    model: Annotated[str, typer.Option("--model", "-m", help="Model: alphanovo or instanovo")],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name (or 'all')")] = "monodelphis",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print scripts without submitting")] = False,
    dependency: Annotated[str | None, typer.Option("--dependency", "-d", help="SLURM dependency")] = None,
) -> None:
    """Submit scoring + all 4 calibrations for a model.

    Submits Prosit and PTCM scoring, then automatically chains all 4
    calibration combinations with the correct SLURM dependencies.
    """
    if model not in MODELS:
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    for ds in _resolve_datasets(dataset):
        paths = dataset_paths(ds)
        console.print(f"\n[bold cyan]Full pipeline for {model} ({ds})[/bold cyan]\n")

        # Submit scoring for both predictors
        for predictor in PREDICTORS:
            scoring_script = (
                CALIBRATION_DIR / "winnow_prosit" / "submit_scoring.py"
                if predictor == "prosit"
                else CALIBRATION_DIR / "winnow_ptcm" / "submit_scoring.py"
            )
            scoring_cmd = [
                "uv",
                "run",
                "python",
                str(scoring_script),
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

            _run(scoring_cmd, f"{predictor} scoring ({model}, {ds})")

        if dry_run:
            console.print(
                "\n[yellow]Dry run — calibration not submitted. Re-run without --dry-run to auto-chain.[/yellow]"
            )
            continue

        # Read last job IDs written by scoring scripts for dependency chaining
        prosit_job_file = paths.root / f"prosit_scored_{model}" / ".last_job_id"
        ptcm_job_file = paths.root / f"ptcm_scored_{model}" / ".last_job_id"
        prosit_dep = prosit_job_file.read_text().strip() if prosit_job_file.exists() else None
        ptcm_dep = ptcm_job_file.read_text().strip() if ptcm_job_file.exists() else None

        if not prosit_dep and not ptcm_dep:
            console.print(
                "\n[yellow]No scoring job IDs found — submit calibration manually:[/yellow]\n"
                f"  uv run python {CALIBRATION_DIR / 'submit_calibration.py'} "
                f"submit-all --model {model} --dataset {ds} "
                f"--prosit-dep <prosit_last_job_id> --ptcm-dep <ptcm_last_job_id>"
            )
            continue

        console.print(
            f"\n[bold cyan]Auto-chaining calibration[/bold cyan]"
            f"  (prosit dep: {prosit_dep or 'none'}, ptcm dep: {ptcm_dep or 'none'})"
        )
        cal_cmd = [
            "uv",
            "run",
            "python",
            str(CALIBRATION_DIR / "submit_calibration.py"),
            "submit-all",
            "--model",
            model,
            "--dataset",
            ds,
        ]
        if prosit_dep:
            cal_cmd += ["--prosit-dep", prosit_dep]
        if ptcm_dep:
            cal_cmd += ["--ptcm-dep", ptcm_dep]

        _run(cal_cmd, f"calibration ({model}, {ds})")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


@app.command()
def run_analysis(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name (or 'all')")] = "monodelphis",
    deleaked_hdf: Annotated[
        str | None,
        typer.Option("--deleaked-hdf", help="Override deleaked HDF path (auto-mapped if omitted)"),
    ] = None,
) -> None:
    """Run the analysis pipeline and generate all outputs."""
    for ds in _resolve_datasets(dataset):
        paths = dataset_paths(ds)
        console.print(f"\n[bold cyan]Running Analysis Pipeline ({ds})...[/bold cyan]\n")

        hdf_path = deleaked_hdf or str(DELEAKED_HDF_MAP.get(ds, ""))
        cmd = [
            "uv",
            "run",
            "python",
            str(SCRIPT_DIR / "05_analysis" / "run_all.py"),
            "--dataset",
            ds,
        ]
        if hdf_path:
            cmd += ["--deleaked-hdf", hdf_path]

        _run(cmd, f"Analysis ({ds})")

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

    strategies = {
        "winnow_prosit": "Winnow-Prosit",
        "winnow_ptcm": "Winnow-PTCM",
        "tabpfn_prosit": "TabPFN-Prosit",
        "tabpfn_ptcm": "TabPFN-PTCM",
    }

    for ds in _resolve_datasets(dataset):
        paths = dataset_paths(ds)
        console.print(f"\n[bold cyan]Pipeline Status ({ds})[/bold cyan]\n")

        hdf_files = list(paths.hdf.glob("*.hdf")) if paths.hdf.exists() else []
        n_hdf = len(hdf_files)

        # Inference
        console.print("[bold]AlphaNovo Inference:[/bold]")
        pred_files = list(paths.predictions.glob("*_winnow.csv")) if paths.predictions.exists() else []
        console.print(f"  Completed: {len(pred_files)} / {n_hdf} files")

        # Scoring
        console.print("\n[bold]Scoring:[/bold]")
        for predictor in PREDICTORS:
            for model in MODELS:
                if predictor == "prosit":
                    scored_path = paths.root / f"prosit_scored_{model}" / "all_scored.csv"
                else:
                    scored_path = paths.root / f"ptcm_scored_{model}" / "all_scored.csv"
                console.print(f"  {predictor}/{model}: {'Done' if scored_path.exists() else 'Pending'}")

        # Calibration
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

    # Running SLURM jobs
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
                    "cal_",
                ]
            )
        ]
        for line in relevant[:30]:
            console.print(f"  {line}")
        if len(relevant) <= 1:
            console.print("  No relevant jobs running")


if __name__ == "__main__":
    app()
