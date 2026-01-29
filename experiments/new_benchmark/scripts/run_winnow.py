#!/usr/bin/env python3
"""Run Winnow scoring on predictions.

This script provides a simpler interface to Winnow for scoring predictions.

Usage:
    python run_winnow.py instanovo \
        --predictions /path/to/predictions.csv \
        --spectra /path/to/spectra.parquet \
        --output /path/to/output/

    python run_winnow.py search \
        --predictions /path/to/search_predictions.csv \
        --spectra /path/to/spectra.parquet \
        --output /path/to/output/
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

console = Console()
app = typer.Typer()

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def preprocess_instanovo_predictions(input_path: Path, output_path: Path) -> None:
    """Preprocess InstaNovo predictions to match Winnow expected schema.

    Winnow expects columns like 'preds', 'preds_beam_1', 'preds_tokenised'
    but InstaNovo produces 'predictions', 'instanovo_predictions_beam_0', etc.
    """
    import polars as pl

    console.print("[cyan]Preprocessing predictions for Winnow compatibility...[/cyan]")

    df = pl.read_csv(input_path)
    console.print(f"  Loaded {len(df)} predictions")
    console.print(f"  Columns: {df.columns}")

    # Column renaming map - only rename if target doesn't already exist
    rename_map = {
        "predictions": "preds",
        "predictions_tokenised": "preds_tokenised",
    }

    # Rename beam columns: instanovo_predictions_beam_0 -> preds_beam_1, etc.
    for col in df.columns:
        if col.startswith("instanovo_predictions_beam_") and "log" not in col:
            beam_num = int(col.split("_")[-1]) + 1  # Convert 0-indexed to 1-indexed
            rename_map[col] = f"preds_beam_{beam_num}"
        elif col.startswith("instanovo_predictions_log_probability_beam_"):
            beam_num = int(col.split("_")[-1]) + 1
            rename_map[col] = f"log_probs_beam_{beam_num}"
        elif col.startswith("instanovo_predictions_token_log_probabilities_beam_"):
            beam_num = int(col.split("_")[-1]) + 1
            rename_map[col] = f"token_log_probs_beam_{beam_num}"

    # Apply renaming only if target column doesn't already exist
    for old_name, new_name in rename_map.items():
        if old_name in df.columns and new_name not in df.columns:
            df = df.rename({old_name: new_name})

    df.write_csv(output_path)
    console.print(f"  Saved preprocessed predictions to {output_path}")


def run_winnow_scoring(  # noqa: PLR0913
    predictions_path: Path,
    spectra_path: Path,
    output_dir: Path,
    fdr_threshold: float = 0.01,
    model_name: str = "InstaDeepAI/winnow-general-model",
    data_source: str = "instanovo",
) -> None:
    """Run Winnow scoring on predictions.

    Parameters
    ----------
    predictions_path : Path
        Path to predictions CSV file.
    spectra_path : Path
        Path to spectrum Parquet file.
    output_dir : Path
        Output directory.
    fdr_threshold : float
        FDR threshold.
    model_name : str
        HuggingFace model name.
    data_source : str
        Data source type (instanovo, mztab, etc.).
    """
    import yaml
    from huggingface_hub import snapshot_download

    output_dir.mkdir(parents=True, exist_ok=True)

    # Preprocess predictions to match Winnow schema
    preprocessed_predictions = output_dir / "preprocessed_predictions.csv"
    preprocess_instanovo_predictions(predictions_path, preprocessed_predictions)
    predictions_path = preprocessed_predictions

    # Download model from HuggingFace
    console.print(f"[cyan]Downloading model from {model_name}...[/cyan]")
    model_dir = Path(snapshot_download(repo_id=model_name))
    console.print(f"[green]Model downloaded to {model_dir}[/green]")

    # Create dataset config with correct field names
    dataset_config = {
        "spectrum_path": str(spectra_path),
        "beam_predictions_path": str(predictions_path),
    }

    config_path = output_dir / "dataset_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(dataset_config, f)

    console.print(f"[cyan]Dataset config saved to {config_path}[/cyan]")

    # Run winnow predict via subprocess (cleaner than fighting with imports)
    import subprocess

    cmd = [
        "winnow",
        "predict",
        "--data-source",
        data_source,
        "--dataset-config-path",
        str(config_path),
        "--model-folder",
        str(model_dir),
        "--method",
        "winnow",
        "--fdr-threshold",
        str(fdr_threshold),
        "--confidence-column",
        "instanovo_prediction_log_probability",
        "--output-path",
        str(output_dir / "winnow_results.csv"),
    ]

    console.print(f"[cyan]Running: {' '.join(cmd)}[/cyan]")

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603

    if result.returncode != 0:
        console.print(f"[red]Error:[/red]\n{result.stderr}")
        raise RuntimeError(f"Winnow predict failed: {result.stderr}")

    console.print(result.stdout)
    console.print(f"[green]Results saved to {output_dir}[/green]")


@app.command()
def instanovo(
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
        typer.Option("--output", "-o", help="Output directory"),
    ],
    fdr: Annotated[
        float,
        typer.Option("--fdr", help="FDR threshold"),
    ] = 0.01,
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="HuggingFace model"),
    ] = "InstaDeepAI/winnow-general-model",
) -> None:
    """Score InstaNovo predictions with Winnow."""
    run_winnow_scoring(
        predictions_path=predictions,
        spectra_path=spectra,
        output_dir=output,
        fdr_threshold=fdr,
        model_name=model,
        data_source="instanovo",
    )


@app.command()
def search(
    predictions: Annotated[
        Path,
        typer.Option("--predictions", "-p", help="Path to search engine predictions CSV"),
    ],
    spectra: Annotated[
        Path,
        typer.Option("--spectra", "-s", help="Path to spectrum Parquet file"),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output directory"),
    ],
    fdr: Annotated[
        float,
        typer.Option("--fdr", help="FDR threshold"),
    ] = 0.01,
) -> None:
    """Score search engine predictions with Winnow."""
    # For search engine results formatted as InstaNovo-style CSV
    run_winnow_scoring(
        predictions_path=predictions,
        spectra_path=spectra,
        output_dir=output,
        fdr_threshold=fdr,
        data_source="instanovo",  # Using our converted format
    )


def main() -> None:
    """Run the CLI."""
    app()


if __name__ == "__main__":
    main()
