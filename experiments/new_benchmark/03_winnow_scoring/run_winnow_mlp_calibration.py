#!/usr/bin/env python3
"""Winnow-style MLP calibration using PTCM spectral features.

Trains a 2-layer MLP classifier (matching Winnow architecture) on PTCM spectral
features + beam search features, using FASTA mapping as training labels.  Uses
5-fold stratified cross-validation so every row gets an out-of-fold prediction.

Usage
-----
::

    uv run python experiments/new_benchmark/03_winnow_scoring/run_winnow_mlp_calibration.py \
        calibrate --model alphanovo

    uv run python experiments/new_benchmark/03_winnow_scoring/run_winnow_mlp_calibration.py \
        calibrate --model instanovo
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger
from rich.console import Console
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

console = Console()
app = typer.Typer()

WORKTREE = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark")
DATA_DIR = WORKTREE / "data" / "monodelphis"
CACHE_DIR = DATA_DIR / "cache"

_VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
_UNIMOD_RE = re.compile(r"\[UNIMOD:\d+\]")

FEATURE_COLUMNS = [
    "confidence",
    "ptcm_ion_match_rate",
    "ptcm_intensity_fraction",
    "ptcm_spectral_angle",
    "delta_mass_ppm",
    "margin",
    "median_margin",
    "entropy",
    "z_score",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def normalize_sequence(seq: str) -> str:
    """Remove modifications and keep only standard amino-acid letters."""
    if pd.isna(seq):
        return ""
    seq = _UNIMOD_RE.sub("", str(seq))
    seq = "".join(c for c in seq.upper() if c in _VALID_AA)
    return seq.replace("I", "L")


def compute_beam_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute beam search features from log-probability columns.

    Adds ``margin``, ``median_margin``, ``entropy``, and ``z_score`` columns
    (only where they don't already exist).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``log_probs`` and ``log_probs_beam_{1..5}`` columns.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with beam features added/updated.
    """
    from scipy.stats import entropy as scipy_entropy

    df = df.copy()

    beam_log_cols = [f"log_probs_beam_{i}" for i in range(1, 6)]
    missing_cols = [c for c in ["log_probs"] + beam_log_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing beam columns: {missing_cols}")

    # Convert log-probs to probs (clamped to avoid overflow)
    top_probs = np.exp(np.clip(df["log_probs"].values, -50, 0))
    beam_probs = np.column_stack([np.exp(np.clip(df[c].values, -50, 0)) for c in beam_log_cols])  # shape (N, 5)

    # All probs: top + 5 beams → shape (N, 6)
    all_probs = np.column_stack([top_probs, beam_probs])

    # margin: top - 2nd best
    if "margin" not in df.columns:
        df["margin"] = top_probs - beam_probs[:, 0]

    # median_margin: top - median(beams)
    df["median_margin"] = top_probs - np.median(beam_probs, axis=1)

    # entropy: Shannon entropy of beam probs (normalised)
    beam_sum = beam_probs.sum(axis=1, keepdims=True)
    beam_sum = np.where(beam_sum < 1e-30, 1.0, beam_sum)
    beam_normed = beam_probs / beam_sum
    df["entropy_computed"] = np.array([scipy_entropy(row) for row in beam_normed])
    if "entropy" not in df.columns:
        df["entropy"] = df["entropy_computed"]
    df.drop(columns=["entropy_computed"], inplace=True)

    # z_score: (top - mean(all)) / std(all)
    mean_all = all_probs.mean(axis=1)
    std_all = all_probs.std(axis=1)
    std_all = np.where(std_all < 1e-30, 1.0, std_all)
    df["z_score"] = (top_probs - mean_all) / std_all

    return df


def load_fasta_labels(cache_name: str) -> pd.DataFrame:
    """Load FASTA mapping labels from cached parquet (deduplicated by sequence).

    Returns
    -------
    pd.DataFrame
        Columns: ``sequence``, ``maps_to_fasta`` (one row per unique sequence).
    """
    path = CACHE_DIR / f"{cache_name}_with_fasta_mapping.parquet"
    if not path.exists():
        raise FileNotFoundError(f"FASTA mapping cache not found: {path}")
    df = pd.read_parquet(path)[["sequence", "maps_to_fasta"]]
    # Normalize I→L in cached sequences to match normalize_sequence() output
    df["sequence"] = df["sequence"].str.replace("I", "L", regex=False)
    # Deduplicate: if any occurrence maps to FASTA, mark the sequence as True
    return df.groupby("sequence", as_index=False)["maps_to_fasta"].max()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@app.command()
def calibrate(
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model name: alphanovo or instanovo"),
    ],
    n_folds: Annotated[
        int,
        typer.Option("--n-folds", help="Number of CV folds"),
    ] = 5,
    random_state: Annotated[
        int,
        typer.Option("--random-state", help="Random seed"),
    ] = 42,
) -> None:
    """Train Winnow-style MLP on PTCM features and produce calibrated scores."""
    if model not in ("alphanovo", "instanovo"):
        logger.error(f"Unknown model: {model}")
        sys.exit(1)

    # ---- Load scored CSV ----
    scored_path = DATA_DIR / f"ptcm_{model}" / "all_scored.csv"
    if not scored_path.exists():
        logger.error(f"Scored CSV not found: {scored_path}")
        sys.exit(1)

    logger.info(f"Loading scored CSV: {scored_path}")
    df = pd.read_csv(scored_path)
    logger.info(f"Loaded {len(df):,} rows")

    # ---- Compute beam features ----
    logger.info("Computing beam features...")
    df = compute_beam_features(df)

    # ---- Attach FASTA labels ----
    cache_name = f"{model}_raw"
    logger.info(f"Loading FASTA labels from cache: {cache_name}")
    fasta_df = load_fasta_labels(cache_name)
    df["normalized_seq"] = df["preds"].apply(normalize_sequence)
    df = df.merge(
        fasta_df,
        left_on="normalized_seq",
        right_on="sequence",
        how="left",
    )
    df["maps_to_fasta"] = df["maps_to_fasta"].fillna(False).astype(bool)
    logger.info(f"FASTA matches: {df['maps_to_fasta'].sum():,} / {len(df):,} ({100 * df['maps_to_fasta'].mean():.1f}%)")

    # ---- Build feature matrix ----
    logger.info(f"Feature columns: {FEATURE_COLUMNS}")
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            logger.error(f"Missing feature column: {col}")
            sys.exit(1)

    X = df[FEATURE_COLUMNS].values.astype(np.float64)
    y = df["maps_to_fasta"].values.astype(int)

    # Replace NaN/inf with 0
    mask = ~np.isfinite(X)
    if mask.any():
        logger.warning(f"Replacing {mask.sum()} non-finite feature values with 0")
        X[mask] = 0.0

    logger.info(f"Feature matrix: {X.shape}, label balance: {y.mean():.3f}")

    # ---- 5-fold stratified CV ----
    logger.info(f"Running {n_folds}-fold stratified cross-validation...")
    oof_predictions = np.full(len(df), np.nan)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    for fold_i, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        logger.info(f"Fold {fold_i + 1}/{n_folds}: train={len(train_idx):,}, val={len(val_idx):,}")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train = y[train_idx]

        # Standardize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Train MLP (Winnow architecture)
        clf = MLPClassifier(
            hidden_layer_sizes=(50, 50),
            learning_rate_init=0.001,
            alpha=0.0001,
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=random_state,
        )
        clf.fit(X_train_scaled, y_train)

        # Out-of-fold predictions
        proba = clf.predict_proba(X_val_scaled)[:, 1]
        oof_predictions[val_idx] = proba

        val_acc = ((proba >= 0.5) == y[val_idx]).mean()
        logger.info(f"  Fold {fold_i + 1} val accuracy: {val_acc:.4f}")

    # ---- Save output ----
    df["winnow_ptcm_calibrated"] = oof_predictions

    output_dir = DATA_DIR / f"winnow_ptcm_{model}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "all_calibrated.csv"
    df.to_csv(output_path, index=False)

    logger.info(f"Saved calibrated predictions to {output_path}")

    # Summary
    console.print(f"\n[green]Calibration complete for {model}[/green]")
    console.print(f"  Rows: {len(df):,}")
    console.print(f"  OOF mean P(correct): {np.nanmean(oof_predictions):.4f}")
    console.print(f"  Output: {output_path}")


if __name__ == "__main__":
    app()
