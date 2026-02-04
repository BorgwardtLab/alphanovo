#!/usr/bin/env python3
"""Run Winnow calibration using Koina spectral angles as features.

Uses pre-computed Koina spectral angles (CE=100) for calibration.

Usage:
    uv run python 03_winnow_scoring/run_winnow_koina.py train \
        --input-dir data/monodelphis/koina_prosit_2020_intensity_hcd \
        --output-dir data/monodelphis/winnow_koina

    uv run python 03_winnow_scoring/run_winnow_koina.py calibrate \
        --input-dir data/monodelphis/koina_prosit_2020_intensity_hcd \
        --output-dir data/monodelphis/winnow_koina
"""

from __future__ import annotations

import glob
import pickle
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from sklearn.isotonic import IsotonicRegression

console = Console()
app = typer.Typer()


def prepare_features(df: pd.DataFrame) -> np.ndarray:
    """Prepare feature matrix for Winnow calibration."""
    features = []

    # Raw model score
    features.append(df["score"].values)

    # Beam search features
    if "beam_margin" in df.columns:
        features.append(df["beam_margin"].fillna(0).values)
    if "beam_entropy" in df.columns:
        features.append(df["beam_entropy"].fillna(0).values)

    # Koina spectral features
    features.append(df["koina_spectral_angle"].fillna(0).values)
    features.append(df["koina_ion_match_rate"].fillna(0).values)
    features.append(df["koina_intensity_fraction"].fillna(0).values)

    return np.column_stack(features)


@app.command()
def train(
    input_dir: Annotated[Path, typer.Option("--input-dir", "-i")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    fasta_path: Annotated[Path, typer.Option("--fasta")] = None,
):
    """Train Winnow calibration model using Koina features."""
    console.print("\n[bold cyan]Winnow Training with Koina Features[/bold cyan]\n")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all scored files
    files = sorted(glob.glob(str(input_dir / "scored_file_*.csv")))
    console.print(f"Loading {len(files)} scored files...")

    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    console.print(f"Total predictions: {len(df):,}")

    # Prepare features
    X = prepare_features(df)
    console.print(f"Feature matrix shape: {X.shape}")

    # Use FASTA matching as pseudo-labels if available
    if fasta_path and fasta_path.exists():
        console.print(f"Using FASTA for pseudo-labels: {fasta_path}")
        from ahocorasick import Automaton

        # Build automaton from FASTA
        automaton = Automaton()
        with open(fasta_path) as f:
            seq = ""
            for line in f:
                if line.startswith(">"):
                    if seq:
                        for i in range(len(seq) - 5):
                            automaton.add_word(seq[i : i + 6], seq[i : i + 6])
                    seq = ""
                else:
                    seq += line.strip()
            if seq:
                for i in range(len(seq) - 5):
                    automaton.add_word(seq[i : i + 6], seq[i : i + 6])
        automaton.make_automaton()

        # Check matches
        peptides = df["peptide_prediction_detokenized_unmodified"].tolist()
        y = np.array([any(automaton.iter(p)) if isinstance(p, str) else False for p in peptides], dtype=float)
        console.print(f"FASTA matches: {y.sum():,.0f} ({y.mean() * 100:.1f}%)")
    else:
        # Use spectral angle as proxy for correctness
        console.print("Using spectral angle as pseudo-labels")
        y = (df["koina_spectral_angle"] > 0.5).astype(float).values
        console.print(f"High SA (>0.5): {y.sum():,.0f} ({y.mean() * 100:.1f}%)")

    # Train isotonic regression on combined score
    # Combine features into single score using weighted sum
    weights = np.array([0.3, 0.2, 0.1, 0.25, 0.1, 0.05])[: X.shape[1]]
    combined_score = X @ weights / weights.sum()

    # Sort by combined score and fit isotonic regression
    sort_idx = np.argsort(combined_score)
    ir = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    ir.fit(combined_score[sort_idx], y[sort_idx])

    # Save model
    model_path = output_dir / "winnow_koina_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"isotonic": ir, "weights": weights}, f)
    console.print(f"Model saved to: {model_path}")

    # Quick evaluation
    calibrated = ir.predict(combined_score)
    console.print("\nCalibration summary:")
    console.print(f"  Raw score range: [{df['score'].min():.3f}, {df['score'].max():.3f}]")
    console.print(f"  Calibrated range: [{calibrated.min():.3f}, {calibrated.max():.3f}]")


@app.command()
def calibrate(
    input_dir: Annotated[Path, typer.Option("--input-dir", "-i")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    model_path: Annotated[Path, typer.Option("--model")] = None,
):
    """Apply Winnow calibration to predictions."""
    console.print("\n[bold cyan]Winnow Calibration with Koina Features[/bold cyan]\n")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    if model_path is None:
        model_path = output_dir / "winnow_koina_model.pkl"

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    ir = model["isotonic"]
    weights = model["weights"]

    # Process each file
    files = sorted(glob.glob(str(input_dir / "scored_file_*.csv")))
    console.print(f"Calibrating {len(files)} files...")

    for f in files:
        df = pd.read_csv(f)

        # Prepare features and compute combined score
        X = prepare_features(df)
        combined_score = X @ weights[: X.shape[1]] / weights[: X.shape[1]].sum()

        # Apply calibration
        df["winnow_koina_calibrated"] = ir.predict(combined_score)

        # Save
        out_path = output_dir / Path(f).name
        df.to_csv(out_path, index=False)

    console.print(f"Calibrated files saved to: {output_dir}")

    # Merge all files
    all_dfs = [pd.read_csv(output_dir / Path(f).name) for f in files]
    merged = pd.concat(all_dfs, ignore_index=True)
    merged.to_csv(output_dir / "all_calibrated.csv", index=False)
    console.print(f"Merged file: {output_dir / 'all_calibrated.csv'}")

    # Summary stats
    console.print("\nCalibration summary:")
    console.print(f"  Total predictions: {len(merged):,}")
    console.print(f"  Calibrated score mean: {merged['winnow_koina_calibrated'].mean():.4f}")
    console.print(f"  Calibrated score median: {merged['winnow_koina_calibrated'].median():.4f}")


if __name__ == "__main__":
    app()
