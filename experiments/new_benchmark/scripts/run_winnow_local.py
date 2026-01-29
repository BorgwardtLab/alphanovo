#!/usr/bin/env python3
"""Run Winnow scoring locally without Prosit/Koina features.

This script uses Winnow's Python API directly, configuring it to skip
the Prosit features that require an external server.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

console = Console()

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def run_winnow_without_prosit(  # noqa: PLR0915
    predictions_path: Path,
    spectra_path: Path,
    output_path: Path,
    fdr_threshold: float = 0.01,
) -> None:
    """Run Winnow calibration and FDR estimation without Prosit features.

    Parameters
    ----------
    predictions_path : Path
        Path to InstaNovo predictions CSV.
    spectra_path : Path
        Path to spectrum Parquet file.
    output_path : Path
        Output CSV path for results.
    fdr_threshold : float
        FDR threshold for filtering.
    """
    from huggingface_hub import snapshot_download
    from winnow.calibration.calibration_features import (
        BeamFeatures,
        CalibrationFeatures,
        ChimericFeatures,
        MassErrorFeature,
    )
    from winnow.calibration.probability_calibrator import ProbabilityCalibrator
    from winnow.scripts.main import InstaNovoDatasetConfig, InstaNovoDatasetLoader

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load dataset
    console.print("[cyan]Loading dataset...[/cyan]")
    # Note: dataset_config is created but not used directly (InstaNovoDatasetLoader.load uses separate args)
    _ = InstaNovoDatasetConfig(
        beam_predictions_path=predictions_path,
        spectrum_path=spectra_path,
    )

    loader = InstaNovoDatasetLoader()
    dataset = loader.load(
        data_path=spectra_path,
        predictions_path=predictions_path,
    )

    console.print(f"  Loaded {len(dataset.metadata)} PSMs")

    # Download model
    console.print("[cyan]Downloading calibrator model...[/cyan]")
    model_dir = Path(snapshot_download(repo_id="InstaDeepAI/winnow-general-model"))
    console.print(f"  Model at {model_dir}")

    # Load calibrator
    console.print("[cyan]Loading calibrator...[/cyan]")
    calibrator = ProbabilityCalibrator.load(model_dir)

    # Set up features WITHOUT Prosit
    console.print("[cyan]Setting up calibration features (no Prosit)...[/cyan]")
    features = CalibrationFeatures()

    # Add only local features (no Prosit/Koina)
    features.add_feature(MassErrorFeature(residue_masses={}))
    features.add_feature(ChimericFeatures(mz_tolerance=20.0))
    features.add_feature(BeamFeatures())

    console.print("  Features: MassError, Chimeric, Beam")

    # Compute features
    console.print("[cyan]Computing calibration features...[/cyan]")
    try:
        feature_matrix = features.compute(dataset)
        console.print(f"  Feature matrix shape: {feature_matrix.shape}")
    except (ValueError, RuntimeError, KeyError) as e:
        console.print(f"[yellow]Warning: Feature computation failed: {e}[/yellow]")
        console.print("[yellow]Falling back to confidence scores only[/yellow]")
        feature_matrix = None

    # Get confidence scores
    confidence_col = "instanovo_prediction_log_probability"
    if confidence_col in dataset.metadata.columns:
        confidences = dataset.metadata[confidence_col].values
    else:
        confidence_col = "log_probs"
        confidences = dataset.metadata[confidence_col].values

    console.print(f"  Using confidence column: {confidence_col}")

    # Calibrate scores
    console.print("[cyan]Calibrating scores...[/cyan]")
    if feature_matrix is not None:
        try:
            calibrated_scores = calibrator.calibrate(feature_matrix)
        except (ValueError, RuntimeError) as e:
            console.print(f"[yellow]Calibration failed: {e}[/yellow]")
            console.print("[yellow]Using raw confidence scores[/yellow]")
            # Convert log probs to probabilities
            import numpy as np

            calibrated_scores = np.exp(confidences)
    else:
        import numpy as np

        calibrated_scores = np.exp(confidences)

    # Add calibrated scores to results
    results = dataset.metadata.copy()
    results["calibrated_confidence"] = calibrated_scores

    # Apply FDR threshold
    console.print(f"[cyan]Applying FDR threshold: {fdr_threshold}[/cyan]")

    # Sort by calibrated confidence (descending)
    results = results.sort_values("calibrated_confidence", ascending=False)

    # Calculate q-values (simple approach: 1 - confidence as proxy)
    results["q_value"] = 1 - results["calibrated_confidence"]

    # Filter by FDR
    results_filtered = results[results["q_value"] <= fdr_threshold]

    console.print(f"  Total PSMs: {len(results)}")
    console.print(f"  PSMs at {fdr_threshold * 100}% FDR: {len(results_filtered)}")

    # Save results
    results.to_csv(output_path, index=False)
    console.print(f"[green]Results saved to {output_path}[/green]")

    # Save filtered results
    filtered_path = output_path.parent / f"{output_path.stem}_fdr{int(fdr_threshold * 100)}.csv"
    results_filtered.to_csv(filtered_path, index=False)
    console.print(f"[green]Filtered results saved to {filtered_path}[/green]")


def main(
    predictions: Annotated[
        Path,
        typer.Option("--predictions", "-p", help="Path to InstaNovo predictions CSV"),
    ],
    spectra: Annotated[
        Path,
        typer.Option("--spectra", "-s", help="Path to spectrum Parquet file"),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output CSV path"),
    ],
    fdr: Annotated[
        float,
        typer.Option("--fdr", help="FDR threshold"),
    ] = 0.01,
) -> None:
    """Score predictions with Winnow (no Prosit features)."""
    run_winnow_without_prosit(
        predictions_path=predictions,
        spectra_path=spectra,
        output_path=output,
        fdr_threshold=fdr,
    )


if __name__ == "__main__":
    typer.run(main)
