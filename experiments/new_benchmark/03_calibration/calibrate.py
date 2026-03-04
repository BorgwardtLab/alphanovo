#!/usr/bin/env python3
"""Unified calibration: predictor x classifier.

Trains a classifier (Winnow MLP or TabPFN) on spectral features produced by
either Prosit or PTCM scoring, using search engine results as training labels
and 5-fold stratified cross-validation.

Feature sets:
  - ``base``: 13 predictor-agnostic features (original)
  - ``tier1``: 26 features (base + Arrow/speclib-derived features)
  - ``all``: 37 features (tier1 + mzML-derived XIC/isotope features)

Usage
-----
::

    # Winnow MLP + Prosit (base 13 features)
    uv run python experiments/new_benchmark/03_calibration/calibrate.py \
        calibrate --predictor prosit --classifier mlp --model alphanovo

    # With expanded features (requires enriched CSVs from merge_features.py)
    uv run python experiments/new_benchmark/03_calibration/calibrate.py \
        calibrate --predictor prosit --classifier mlp --model alphanovo \
        --feature-set all

    # All 4 combinations for a given model
    uv run python experiments/new_benchmark/03_calibration/calibrate.py \
        calibrate-all --model alphanovo --feature-set tier1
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

_CALIBRATION_DIR = Path(__file__).resolve().parent
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))
from common import (
    VALID_CLASSIFIERS,
    VALID_MODELS,
    VALID_PREDICTORS,
    compute_beam_features,
    dataset_paths,
    normalize_sequence,
    predict_unlabeled,
    train_tabpfn,
    train_winnow_mlp,
)

# Import search engine loader (lives in 05_analysis/).
_ANALYSIS_DIR = str(Path(__file__).resolve().parent.parent / "05_analysis")
if _ANALYSIS_DIR not in sys.path:
    sys.path.insert(0, _ANALYSIS_DIR)
from search_engine_loader import load_search_engine_results  # noqa: E402

console = Console()
app = typer.Typer()

BASE_FEATURE_COLUMNS = [
    "confidence",
    "ion_match_rate",
    "intensity_fraction",
    "spectral_angle",
    "is_missing_spectral",
    "chimeric_ion_match_rate",
    "chimeric_intensity_fraction",
    "is_missing_chimeric",
    "irt_error",
    "is_missing_irt",
    "margin",
    "median_margin",
    "entropy",
]

TIER1_FEATURE_COLUMNS = [
    "pif",
    "precursor_ppm",
    "abs_precursor_ppm",
    "fragment_ppm",
    "delta_rt",
    "n_b_ions",
    "n_y_ions",
    "sum_b_ion_intensity",
    "sum_y_ion_intensity",
    "diff_b_y_ion_intensity",
    "top_3_ms2_mass_error",
    "sequence_coverage",
    "score",
]

TIER2_FEATURE_COLUMNS = [
    "base_width_rt",
    "mono_ms1_intensity",
    "top_ms1_intensity",
    "sum_ms1_intensity",
    "weighted_ms1_intensity",
    "mono_ms1_height",
    "top_ms1_height",
    "sum_ms1_height",
    "weighted_ms1_height",
    "isotope_intensity_correlation",
    "isotope_height_correlation",
]

FEATURE_SETS: dict[str, list[str]] = {
    "base": BASE_FEATURE_COLUMNS,
    "tier1": BASE_FEATURE_COLUMNS + TIER1_FEATURE_COLUMNS,
    "all": BASE_FEATURE_COLUMNS + TIER1_FEATURE_COLUMNS + TIER2_FEATURE_COLUMNS,
}

VALID_FEATURE_SETS = list(FEATURE_SETS.keys())

BOOL_FEATURES = [
    "is_missing_spectral",
    "is_missing_chimeric",
    "is_missing_irt",
]

# Scored CSV directory naming per predictor.
_SCORED_DIR_PATTERNS: dict[str, str] = {
    "prosit": "prosit_scored_{model}",
    "ptcm": "ptcm_scored_{model}",
}


def _resolve_scored_csv(predictor: str, model: str, root: Path, suffix: str = "", feature_set: str = "base") -> Path:
    """Locate the scored CSV for a given predictor + model.

    Parameters
    ----------
    predictor : str
        ``"prosit"`` or ``"ptcm"``.
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    root : Path
        Dataset root directory.
    suffix : str
        Optional suffix appended to directory names (e.g. ``"_noconstraint"``).
    feature_set : str
        Feature set name. When not ``"base"``, prefers
        ``all_scored_enriched.csv`` over ``all_scored.csv``.

    Returns
    -------
    Path
        Path to the scored CSV.

    Raises
    ------
    FileNotFoundError
        If no suitable scored CSV exists.
    """
    pattern = _SCORED_DIR_PATTERNS[predictor]
    scored_dir = root / f"{pattern.format(model=model)}{suffix}"

    enriched_csv = scored_dir / "all_scored_enriched.csv"
    scored_csv = scored_dir / "all_scored.csv"

    if feature_set != "base" and enriched_csv.exists():
        logger.info(f"Using enriched CSV: {enriched_csv}")
        return enriched_csv

    if feature_set != "base" and not enriched_csv.exists():
        logger.warning(
            f"Enriched CSV not found ({enriched_csv}). Falling back to {scored_csv} — new features will be missing."
        )

    if not scored_csv.exists():
        raise FileNotFoundError(f"Scored CSV not found: {scored_csv}. Run {predictor} scoring + iRT for {model} first.")
    return scored_csv


def _run_calibration(
    predictor: str,
    classifier: str,
    model: str,
    dataset: str,
    n_folds: int,
    random_state: int,
    suffix: str = "",
    feature_set: str = "base",
) -> Path:
    """Run a single predictor x classifier calibration.

    Parameters
    ----------
    predictor : str
        ``"prosit"`` or ``"ptcm"``.
    classifier : str
        ``"mlp"`` or ``"tabpfn"``.
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    dataset : str
        Dataset name.
    n_folds : int
        Number of cross-validation folds.
    random_state : int
        Random seed.
    suffix : str
        Optional suffix appended to directory names (e.g. ``"_noconstraint"``).
    feature_set : str
        Feature set to use: ``"base"`` (13), ``"tier1"`` (26), or ``"all"`` (37).

    Returns
    -------
    Path
        Path to the output ``all_calibrated.csv``.
    """
    feature_columns = FEATURE_SETS[feature_set]
    paths = dataset_paths(dataset)

    scored_csv = _resolve_scored_csv(predictor, model, paths.root, suffix=suffix, feature_set=feature_set)
    logger.info(f"Loading scored CSV: {scored_csv} (feature_set={feature_set}, {len(feature_columns)} features)")
    df = pd.read_csv(scored_csv)
    logger.info(f"Loaded {len(df):,} rows")

    # ---- Normalize confidence to raw beam-1 log probability ----
    # Both models store raw beam search log-probabilities in log_probs_beam_1.
    # InstaNovo's ``log_probs`` column comes from InstaNovo+ (a refinement
    # model), giving it an unfair advantage over AlphaNovo which has no
    # refinement step.  Using log_probs_beam_1 for both ensures the
    # ``confidence`` feature reflects the same quantity: the raw top-beam
    # sequence-level score.
    if "log_probs_beam_1" in df.columns:
        old_conf = df["confidence"].mean()
        df["confidence"] = np.exp(np.clip(df["log_probs_beam_1"].values, -50, 0))
        logger.info(
            f"Normalized confidence from log_probs_beam_1: mean {old_conf:.4f} -> {df['confidence'].mean():.4f}"
        )

    # ---- Compute beam features ----
    logger.info("Computing beam features...")
    df = compute_beam_features(df)

    # ---- Ensure is_missing_spectral exists ----
    if "is_missing_spectral" not in df.columns:
        df["is_missing_spectral"] = (df["spectral_angle"] == 0).astype(float)
        logger.info("Computed is_missing_spectral from spectral_angle == 0")

    # ---- Ensure chimeric columns exist (fill missing with defaults) ----
    for col, default in [
        ("chimeric_ion_match_rate", 0.0),
        ("chimeric_intensity_fraction", 0.0),
        ("is_missing_chimeric", True),
    ]:
        if col not in df.columns:
            df[col] = default
            logger.warning(f"Column {col} not found — filled with {default}")

    # ---- Ensure iRT columns exist ----
    for col, default in [
        ("irt_error", 0.0),
        ("is_missing_irt", True),
    ]:
        if col not in df.columns:
            df[col] = default
            logger.warning(f"Column {col} not found — filled with {default}")

    # ---- Attach search engine labels ----
    seq_col = "preds" if "preds" in df.columns else "peptide_prediction_detokenized_unmodified"
    df["normalized_seq"] = df[seq_col].apply(normalize_sequence)

    # Parse spectrum_id into (raw_name, scan_number) for joining.
    sid = df["spectrum_id"].astype(str).str.replace(".mzML", "", regex=False)
    parts = sid.str.rsplit(":", n=1)
    df["raw_name"] = parts.str[0]
    df["scan_number"] = parts.str[1].astype(int)

    search_df = load_search_engine_results(dataset)
    # Normalize raw_name on both sides: strip '+' that may differ between
    # HDF filenames (no '+') and search engine raw file names (has '+').
    df["raw_name"] = df["raw_name"].str.replace("+", "", regex=False)
    search_df["raw_name"] = search_df["raw_name"].str.replace("+", "", regex=False)
    df = df.merge(search_df, on=["raw_name", "scan_number"], how="left")
    df["has_search_result"] = df["search_sequence"].notna()
    df["matches_search_result"] = df["has_search_result"] & (df["normalized_seq"] == df["search_sequence"])

    n_with_search = int(df["has_search_result"].sum())
    n_matches = int(df["matches_search_result"].sum())
    match_pct = 100 * n_matches / n_with_search if n_with_search > 0 else 0.0
    logger.info(
        f"Search engine labels: {n_with_search:,}/{len(df):,} spectra have search results, "
        f"{n_matches:,} match ({match_pct:.1f}%)"
    )
    if n_with_search == 0:
        logger.warning("No search engine results matched — check spectrum_id format vs raw_name in search results")

    logger.info(f"Feature columns ({len(feature_columns)}): {feature_columns}")
    missing_cols = [c for c in feature_columns if c not in df.columns]
    if missing_cols:
        logger.error(f"Missing feature columns: {missing_cols}")
        raise typer.Exit(1)

    for col in BOOL_FEATURES:
        df[col] = df[col].astype(float)

    labeled_mask = df["has_search_result"].values
    X_labeled = df.loc[labeled_mask, feature_columns].values.astype(np.float64)
    y_labeled = df.loc[labeled_mask, "matches_search_result"].values.astype(int)

    n_nan = np.isnan(X_labeled).sum()
    n_inf = np.isinf(X_labeled).sum()
    if n_nan > 0 or n_inf > 0:
        logger.warning(f"Labeled features: {n_nan} NaN and {n_inf} Inf values — replacing with 0")
        X_labeled = np.nan_to_num(X_labeled, nan=0.0, posinf=0.0, neginf=0.0)

    classifier_label = "Winnow MLP" if classifier == "mlp" else "TabPFN"
    logger.info(f"Training {classifier_label} ({n_folds}-fold CV) on {len(X_labeled):,} labeled spectra...")

    train_fn = train_winnow_mlp if classifier == "mlp" else train_tabpfn
    oof_labeled = train_fn(
        X_labeled,
        y_labeled,
        feature_columns,
        n_folds=n_folds,
        random_state=random_state,
    )

    X_unlabeled = df.loc[~labeled_mask, feature_columns].values.astype(np.float64)
    X_unlabeled = np.nan_to_num(X_unlabeled, nan=0.0, posinf=0.0, neginf=0.0)
    logger.info(f"Full retrain on {len(X_labeled):,} labeled → predicting {len(X_unlabeled):,} unlabeled spectra...")
    pred_unlabeled = predict_unlabeled(classifier, X_labeled, y_labeled, X_unlabeled)

    oof_predictions = np.full(len(df), np.nan)
    oof_predictions[labeled_mask] = oof_labeled
    oof_predictions[~labeled_mask] = pred_unlabeled

    cal_col = f"winnow_{predictor}_calibrated" if classifier == "mlp" else f"tabpfn_{predictor}_calibrated"
    df[cal_col] = oof_predictions

    fs_suffix = f"_{feature_set}" if feature_set != "base" else ""
    output_dir_name = f"{'winnow' if classifier == 'mlp' else 'tabpfn'}_{predictor}_{model}{suffix}{fs_suffix}"
    output_dir = paths.root / output_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "all_calibrated.csv"
    df.to_csv(output_path, index=False)

    logger.info(f"Saved calibrated predictions to {output_path}")

    console.print(f"\n[green]{classifier_label} + {predictor} calibration complete for {model}[/green]")
    console.print(f"  Rows: {len(df):,}")
    console.print(f"  OOF mean P(correct): {np.nanmean(oof_predictions):.4f}")
    console.print(f"  Output: {output_path}")

    return output_path


@app.command()
def calibrate(
    predictor: Annotated[
        str,
        typer.Option("--predictor", "-p", help="Spectrum predictor: prosit or ptcm"),
    ],
    classifier: Annotated[
        str,
        typer.Option("--classifier", "-c", help="Classifier: mlp or tabpfn"),
    ],
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="De novo model: alphanovo or instanovo"),
    ],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    n_folds: Annotated[
        int,
        typer.Option("--n-folds", help="Number of CV folds"),
    ] = 5,
    random_state: Annotated[
        int,
        typer.Option("--random-state", help="Random seed"),
    ] = 42,
    suffix: Annotated[
        str,
        typer.Option("--suffix", help="Suffix for directory names (e.g. _noconstraint)"),
    ] = "",
    feature_set: Annotated[
        str,
        typer.Option("--feature-set", "-f", help="Feature set: base (13), tier1 (26), or all (37)"),
    ] = "base",
) -> None:
    """Train a single predictor x classifier calibration."""
    if predictor not in VALID_PREDICTORS:
        console.print(f"[red]Unknown predictor: {predictor}. Choose from {VALID_PREDICTORS}[/red]")
        raise typer.Exit(1)
    if classifier not in VALID_CLASSIFIERS:
        console.print(f"[red]Unknown classifier: {classifier}. Choose from {VALID_CLASSIFIERS}[/red]")
        raise typer.Exit(1)
    if model not in VALID_MODELS:
        console.print(f"[red]Unknown model: {model}. Choose from {VALID_MODELS}[/red]")
        raise typer.Exit(1)
    if feature_set not in VALID_FEATURE_SETS:
        console.print(f"[red]Unknown feature set: {feature_set}. Choose from {VALID_FEATURE_SETS}[/red]")
        raise typer.Exit(1)

    console.print(
        f"\n[bold cyan]Calibration: {classifier} + {predictor} for {model}{suffix} (features={feature_set})[/bold cyan]"
    )
    _run_calibration(
        predictor, classifier, model, dataset, n_folds, random_state, suffix=suffix, feature_set=feature_set
    )


@app.command()
def calibrate_all(
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="De novo model: alphanovo or instanovo"),
    ],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    n_folds: Annotated[
        int,
        typer.Option("--n-folds", help="Number of CV folds"),
    ] = 5,
    random_state: Annotated[
        int,
        typer.Option("--random-state", help="Random seed"),
    ] = 42,
    suffix: Annotated[
        str,
        typer.Option("--suffix", help="Suffix for directory names (e.g. _noconstraint)"),
    ] = "",
    feature_set: Annotated[
        str,
        typer.Option("--feature-set", "-f", help="Feature set: base (13), tier1 (26), or all (37)"),
    ] = "base",
) -> None:
    """Run all 4 predictor x classifier combinations for a given model."""
    if model not in VALID_MODELS:
        console.print(f"[red]Unknown model: {model}. Choose from {VALID_MODELS}[/red]")
        raise typer.Exit(1)
    if feature_set not in VALID_FEATURE_SETS:
        console.print(f"[red]Unknown feature set: {feature_set}. Choose from {VALID_FEATURE_SETS}[/red]")
        raise typer.Exit(1)

    console.print(f"\n[bold cyan]Running all calibrations for {model}{suffix} (features={feature_set})[/bold cyan]")

    results: list[tuple[str, str, Path | None]] = []
    for predictor in VALID_PREDICTORS:
        for classifier in VALID_CLASSIFIERS:
            combo = f"{classifier}+{predictor}"
            try:
                output = _run_calibration(
                    predictor,
                    classifier,
                    model,
                    dataset,
                    n_folds,
                    random_state,
                    suffix=suffix,
                    feature_set=feature_set,
                )
                results.append((combo, "ok", output))
            except FileNotFoundError as e:
                logger.warning(f"Skipping {combo}: {e}")
                results.append((combo, "skipped", None))

    console.print(f"\n[bold]Results for {model}:[/bold]")
    for combo, status, path in results:
        if status == "ok":
            console.print(f"  [green]{combo}: {path}[/green]")
        else:
            console.print(f"  [yellow]{combo}: skipped (scored data not found)[/yellow]")


if __name__ == "__main__":
    app()
