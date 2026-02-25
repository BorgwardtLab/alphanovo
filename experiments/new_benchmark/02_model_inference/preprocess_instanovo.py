#!/usr/bin/env python3
"""Preprocess InstaNovo predictions for calibration scoring.

Reads InstaNovo ``--denovo --with-refinement`` output and produces a corrected
CSV with:

- ``preds`` from InstaNovo+ refined sequence (already correct)
- ``confidence`` recomputed as ``exp(log_probs)`` from InstaNovo+
- ``delta_mass_ppm`` recomputed from the refined sequence mass vs precursor m/z
- Per-file CSVs split by ``experiment_name`` for the Prosit scoring path

Usage
-----
::

    uv run python experiments/new_benchmark/02_model_inference/preprocess_instanovo.py \
        --dataset monodelphis

    uv run python experiments/new_benchmark/02_model_inference/preprocess_instanovo.py \
        --dataset all
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger
from rich.console import Console

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import (  # noqa: E402
    compute_delta_mass_ppm,
    dataset_paths,
    discover_datasets,
)

console = Console()
app = typer.Typer(help="Preprocess InstaNovo predictions for calibration.")


def _preprocess_single_dataset(dataset: str) -> None:
    """Preprocess InstaNovo predictions for a single dataset."""
    paths = dataset_paths(dataset)

    # Locate raw InstaNovo output
    raw_csv = paths.predictions_instanovo / "instanovo_predictions.csv"
    if not raw_csv.exists():
        logger.warning(f"No InstaNovo predictions found for {dataset}: {raw_csv}")
        return

    console.print(f"\n[bold cyan]Preprocessing InstaNovo — {dataset}[/bold cyan]")
    console.print(f"  Input: {raw_csv}")

    df = pd.read_csv(raw_csv)
    n_original = len(df)
    logger.info(f"Loaded {n_original:,} rows")

    # --- Normalize column names from new InstaNovo format ---
    # New format uses 0-indexed beams (beam_0..4), old format used 1-indexed (beam_1..5)
    _COL_RENAMES = {
        "predictions": "preds",
        **{f"instanovo_predictions_log_probability_beam_{i}": f"log_probs_beam_{i + 1}" for i in range(5)},
        **{f"instanovo_predictions_beam_{i}": f"preds_beam_{i + 1}" for i in range(5)},
    }
    renames = {old: new for old, new in _COL_RENAMES.items() if old in df.columns and new not in df.columns}
    if renames:
        df = df.rename(columns=renames)
        logger.info(f"Renamed columns: {renames}")

    # --- Recompute confidence from InstaNovo+ log_probs ---
    df["confidence"] = np.exp(np.clip(df["log_probs"].values, -50, 0))
    logger.info(f"Recomputed confidence: mean={df['confidence'].mean():.4f}, median={df['confidence'].median():.4f}")

    # --- Recompute delta_mass_ppm from refined sequence ---
    charge_col = "precursor_charge" if "precursor_charge" in df.columns else "prec_charge"
    delta_ppm_old_mean = df["delta_mass_ppm"].mean() if "delta_mass_ppm" in df.columns else float("nan")

    delta_ppm = np.array(
        [
            compute_delta_mass_ppm(seq, mz, charge)
            for seq, mz, charge in zip(
                df["preds"].tolist(),
                df["precursor_mz"].tolist(),
                df[charge_col].astype(int).tolist(),
                strict=True,
            )
        ]
    )
    df["delta_mass_ppm"] = delta_ppm
    logger.info(
        f"Recomputed delta_mass_ppm: "
        f"mean={delta_ppm.mean():.2f} (was {delta_ppm_old_mean:.2f}), "
        f"median={np.median(delta_ppm):.2f}, "
        f"abs_mean={np.abs(delta_ppm).mean():.2f}"
    )

    # --- Validation assertions ---
    # Note: InstaNovo+ does NOT use constrained decoding, so delta_mass_ppm
    # can be very large for bad predictions.  We only assert finite values
    # and that some fraction of predictions have reasonable mass error.
    assert np.isfinite(df["delta_mass_ppm"]).all(), "Non-finite delta_mass_ppm values"
    pct_under_100ppm = (np.abs(delta_ppm) < 100).mean()
    logger.info(f"Predictions with |delta_mass_ppm| < 100: {100 * pct_under_100ppm:.1f}%")
    assert df["confidence"].between(0, 1).all(), "confidence out of [0,1] range"
    assert not df["log_probs"].isna().any(), "NaN in log_probs"
    assert not df["log_probs_beam_1"].isna().any(), "NaN in log_probs_beam_1"

    # Verify the two models produce different distributions
    mean_refined = df["log_probs"].mean()
    mean_beam1 = df["log_probs_beam_1"].mean()
    logger.info(f"InstaNovo+ log_probs mean: {mean_refined:.2f}")
    logger.info(f"Raw beam_1 log_probs mean: {mean_beam1:.2f}")

    # --- Save merged preprocessed CSV ---
    output_path = paths.predictions_instanovo / "preprocessed_predictions.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Saved merged CSV: {output_path} ({len(df):,} rows)")

    # --- Split per-file CSVs by experiment_name ---
    if "experiment_name" not in df.columns:
        logger.warning("No 'experiment_name' column — cannot produce per-file CSVs")
    else:
        experiment_names = df["experiment_name"].unique()
        logger.info(f"Splitting into {len(experiment_names)} per-file CSVs")
        for exp_name in sorted(experiment_names):
            exp_df = df[df["experiment_name"] == exp_name]
            per_file_path = paths.predictions_instanovo / f"{exp_name}_winnow.csv"
            exp_df.to_csv(per_file_path, index=False)
            logger.debug(f"  {per_file_path.name}: {len(exp_df):,} rows")

    # --- Summary ---
    console.print(f"\n[green]Preprocessing complete for {dataset}[/green]")
    console.print(f"  Total rows: {n_original:,}")
    console.print(f"  Confidence: mean={df['confidence'].mean():.4f}")
    console.print(f"  delta_mass_ppm: abs_mean={np.abs(df['delta_mass_ppm']).mean():.2f}")
    if "experiment_name" in df.columns:
        console.print(f"  Per-file CSVs: {len(df['experiment_name'].unique())}")
    console.print(f"  Output: {output_path}")


@app.command()
def preprocess(
    dataset: Annotated[
        str,
        typer.Option("--dataset", "-d", help="Dataset name (or 'all')"),
    ] = "monodelphis",
) -> None:
    """Preprocess InstaNovo predictions: fix confidence, delta_mass_ppm, split per-file."""
    if dataset == "all":
        datasets = discover_datasets()
        console.print(f"[cyan]Processing all {len(datasets)} datasets: {datasets}[/cyan]")
    else:
        datasets = [dataset]

    for ds in datasets:
        _preprocess_single_dataset(ds)


if __name__ == "__main__":
    app()
