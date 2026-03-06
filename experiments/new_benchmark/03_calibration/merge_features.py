#!/usr/bin/env python3
"""Phase 3: Aggregate per-project feature parquets and merge into scored CSVs.

Reads all per-project Tier 1 + Tier 2 feature parquets, joins them, and
appends the new feature columns to the existing scored CSVs used by the
calibration pipeline.

Usage
-----
::

    uv run python experiments/new_benchmark/03_calibration/merge_features.py \
        --predictor prosit --model alphanovo --dataset monodelphis

    # All combinations:
    uv run python experiments/new_benchmark/03_calibration/merge_features.py \
        --predictor prosit --predictor ptcm \
        --model alphanovo --model instanovo \
        --dataset monodelphis
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger

_CALIBRATION_DIR = Path(__file__).resolve().parent
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))
from common import DATA_ROOT, WORKTREE

app = typer.Typer()

RESULTS_DIR = WORKTREE / "experiments" / "new_benchmark" / "05_analysis" / "results"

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

_SCORED_DIR_PATTERNS: dict[str, str] = {
    "prosit": "prosit_scored_{model}",
    "ptcm": "ptcm_scored_{model}",
}


def _load_all_features(results_dir: Path) -> pd.DataFrame:
    """Load and join all per-project Tier 1 + Tier 2 feature parquets.

    Parameters
    ----------
    results_dir : Path
        Directory containing ``*_tier1_features.parquet`` and
        ``*_tier2_features.parquet`` files.

    Returns
    -------
    pd.DataFrame
        Combined features with columns: raw_name, spec_idx, + all feature columns.
    """
    tier1_files = sorted(results_dir.glob("*_tier1_features.parquet"))
    tier2_files = sorted(results_dir.glob("*_tier2_features.parquet"))

    if not tier1_files:
        raise FileNotFoundError(f"No Tier 1 feature parquets found in {results_dir}")

    logger.info(f"Loading {len(tier1_files)} Tier 1 parquets, {len(tier2_files)} Tier 2 parquets")

    tier1_frames = [pd.read_parquet(f) for f in tier1_files]
    tier1_df = pd.concat(tier1_frames, ignore_index=True)
    logger.info(f"Tier 1: {len(tier1_df):,} rows")

    if tier2_files:
        tier2_frames = [pd.read_parquet(f) for f in tier2_files]
        tier2_df = pd.concat(tier2_frames, ignore_index=True)
        logger.info(f"Tier 2: {len(tier2_df):,} rows")

        combined = tier1_df.merge(
            tier2_df,
            on=["raw_name", "spec_idx"],
            how="left",
        )
    else:
        logger.warning("No Tier 2 parquets found — Tier 2 features will be NaN")
        combined = tier1_df
        for col in TIER2_FEATURE_COLUMNS:
            combined[col] = float("nan")

    logger.info(f"Combined: {len(combined):,} rows, {len(combined.columns)} columns")
    return combined


def _merge_into_scored_csv(
    scored_csv: Path,
    features: pd.DataFrame,
    output_path: Path,
) -> None:
    """Merge new features into an existing scored CSV.

    Parameters
    ----------
    scored_csv : Path
        Path to the original ``all_scored.csv``.
    features : pd.DataFrame
        Combined features with raw_name, spec_idx, + feature columns.
    output_path : Path
        Where to write the enriched CSV.
    """
    df = pd.read_csv(scored_csv)
    logger.info(f"Loaded scored CSV: {len(df):,} rows from {scored_csv}")

    sid = df["spectrum_id"].astype(str).str.replace(".mzML", "", regex=False)
    parts = sid.str.rsplit(":", n=1)
    df["_raw_name"] = parts.str[0].str.replace("+", "", regex=False)
    df["_scan_number"] = parts.str[1].astype(int)

    new_cols = [c for c in TIER1_FEATURE_COLUMNS + TIER2_FEATURE_COLUMNS if c not in df.columns]
    if not new_cols:
        logger.warning("All feature columns already present in scored CSV — skipping")
        return

    feat_subset = features[["raw_name", "spec_idx"] + [c for c in new_cols if c in features.columns]].copy()
    feat_subset = feat_subset.drop_duplicates(subset=["raw_name", "spec_idx"], keep="first")

    n_before = len(df)
    df = df.merge(
        feat_subset,
        left_on=["_raw_name", "_scan_number"],
        right_on=["raw_name", "spec_idx"],
        how="left",
        suffixes=("", "_feat"),
    )
    df = df.drop(columns=["_raw_name", "_scan_number", "raw_name_feat", "spec_idx_feat"], errors="ignore")

    match_rate = df[new_cols[0]].notna().mean() if new_cols else 0
    logger.info(f"Feature join rate: {match_rate:.1%} ({df[new_cols[0]].notna().sum():,}/{len(df):,})")

    if len(df) != n_before:
        logger.warning(f"Row count changed: {n_before:,} → {len(df):,} (possible duplicate join keys)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved enriched CSV: {output_path} ({len(df):,} rows, {len(df.columns)} columns)")


@app.command()
def merge(
    predictor: Annotated[
        list[str],
        typer.Option("--predictor", "-p", help="Predictors to process"),
    ] = ["prosit", "ptcm"],
    model: Annotated[
        list[str],
        typer.Option("--model", "-m", help="Models to process"),
    ] = ["alphanovo", "instanovo"],
    dataset: Annotated[
        str,
        typer.Option("--dataset", help="Dataset name"),
    ] = "monodelphis",
    results_dir: Annotated[
        Path,
        typer.Option("--results-dir", help="Directory with feature parquets"),
    ] = RESULTS_DIR,
    suffix: Annotated[
        str,
        typer.Option("--suffix", help="Suffix for scored directory names"),
    ] = "",
) -> None:
    """Merge extracted features into scored CSVs."""
    features = _load_all_features(results_dir)

    root = DATA_ROOT / dataset

    for pred in predictor:
        for mod in model:
            pattern = _SCORED_DIR_PATTERNS.get(pred)
            if pattern is None:
                logger.warning(f"Unknown predictor: {pred}")
                continue

            scored_dir = root / f"{pattern.format(model=mod)}{suffix}"
            scored_csv = scored_dir / "all_scored.csv"

            if not scored_csv.exists():
                logger.info(f"Skipping {pred}+{mod}: {scored_csv} not found")
                continue

            output_path = scored_dir / "all_scored_enriched.csv"
            logger.info(f"\nMerging features into {pred}+{mod}{suffix}...")
            _merge_into_scored_csv(scored_csv, features, output_path)


if __name__ == "__main__":
    app()
