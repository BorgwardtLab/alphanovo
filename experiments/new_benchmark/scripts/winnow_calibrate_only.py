#!/usr/bin/env python3
"""Run Winnow calibration without FDR filtering.

This script computes calibrated confidence scores without applying
FDR thresholds, which is useful for de novo predictions without
ground truth labels.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from huggingface_hub import snapshot_download
from rich.console import Console

console = Console()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def run_winnow_calibration(
    predictions_path: Path,
    spectra_path: Path,
    output_path: Path,
    model_name: str = "InstaDeepAI/winnow-general-model",
) -> None:
    """Run Winnow calibration and output all results with calibrated scores.

    Parameters
    ----------
    predictions_path : Path
        Path to predictions CSV file (InstaNovo format).
    spectra_path : Path
        Path to spectrum Parquet file.
    output_path : Path
        Output CSV path for results with calibrated scores.
    model_name : str
        HuggingFace model name for winnow calibrator.
    """
    from winnow.calibration.calibrator import ProbabilityCalibrator
    from winnow.datasets.data_loaders import InstaNovoDatasetLoader
    from winnow.scripts.main import filter_dataset

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load dataset
    console.print("[cyan]Loading dataset...[/cyan]")
    loader = InstaNovoDatasetLoader()
    dataset = loader.load(data_path=spectra_path, predictions_path=predictions_path)
    console.print(f"  Loaded {len(dataset.metadata)} PSMs")

    # Apply Winnow's built-in filtering
    console.print("[cyan]Filtering dataset for Prosit compatibility...[/cyan]")
    original_count = len(dataset.metadata)
    dataset = filter_dataset(dataset)
    filtered_count = len(dataset.metadata)
    console.print(f"  After filtering: {filtered_count} PSMs ({100 * filtered_count / original_count:.1f}% retained)")

    if filtered_count == 0:
        console.print("[red]No PSMs remaining after filtering![/red]")
        return

    # Download model
    console.print(f"[cyan]Loading model from {model_name}...[/cyan]")
    model_dir = Path(snapshot_download(repo_id=model_name))
    console.print(f"  Model at {model_dir}")

    # Load and run calibrator
    console.print("[cyan]Running calibration...[/cyan]")
    calibrator = ProbabilityCalibrator.load(model_dir)
    calibrator.predict(dataset)

    # Get results with calibrated confidence
    results = dataset.metadata.copy()

    console.print("[cyan]Calibrated confidence stats:[/cyan]")
    console.print(f"  Min: {results['calibrated_confidence'].min():.4f}")
    console.print(f"  Max: {results['calibrated_confidence'].max():.4f}")
    console.print(f"  Mean: {results['calibrated_confidence'].mean():.4f}")
    console.print(f"  Median: {results['calibrated_confidence'].median():.4f}")

    # Save all results (no FDR filtering)
    results.to_csv(output_path, index=False)
    console.print(f"[green]Results saved to {output_path}[/green]")
    console.print(f"[green]Total PSMs with calibrated scores: {len(results)}[/green]")


def main(
    predictions: Annotated[
        Path,
        typer.Option("--predictions", "-p", help="Path to predictions CSV"),
    ],
    spectra: Annotated[
        Path,
        typer.Option("--spectra", "-s", help="Path to spectrum Parquet file"),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output CSV path"),
    ],
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="HuggingFace model"),
    ] = "InstaDeepAI/winnow-general-model",
) -> None:
    """Compute Winnow calibrated scores without FDR filtering."""
    run_winnow_calibration(
        predictions_path=predictions,
        spectra_path=spectra,
        output_path=output,
        model_name=model,
    )


if __name__ == "__main__":
    typer.run(main)
