#!/usr/bin/env python3
"""Merge per-file inference results into aggregate outputs.

Concatenates all ``*_predictions.csv`` files into a single CSV and computes
weighted-average metrics (weighted by number of spectra per file) from the
individual ``*_metrics.csv`` files.
"""

import argparse
from pathlib import Path

import pandas as pd
from loguru import logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge per-file inference results.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory containing per-file *_predictions.csv and *_metrics.csv files.",
    )
    args = parser.parse_args()

    output_dir: Path = args.output_dir

    # --- Merge predictions ---
    pred_files = sorted(output_dir.glob("*_predictions.csv"))
    if not pred_files:
        logger.error(f"No prediction files found in {output_dir}")
        return

    logger.info(f"Found {len(pred_files)} prediction files")
    all_preds = pd.concat([pd.read_csv(f) for f in pred_files], ignore_index=True)
    merged_path = output_dir / "all_predictions.csv"
    all_preds.to_csv(merged_path, index=False)
    logger.info(f"Merged predictions ({len(all_preds)} rows) -> {merged_path}")

    # --- Weighted-average metrics ---
    metric_files = sorted(output_dir.glob("*_metrics.csv"))
    if not metric_files:
        logger.warning("No metric files found; skipping aggregate metrics.")
        return

    logger.info(f"Found {len(metric_files)} metric files")

    # Count spectra per file (from the corresponding predictions file)
    spectra_counts: dict[str, int] = {}
    for mf in metric_files:
        stem = mf.name.replace("_metrics.csv", "")
        pf = mf.parent / f"{stem}_predictions.csv"
        if pf.exists():
            spectra_counts[stem] = len(pd.read_csv(pf))
        else:
            logger.warning(f"No predictions file for {stem}; using metric file without weighting")
            spectra_counts[stem] = 1

    total_spectra = sum(spectra_counts.values())

    # Read all metrics into a dict of {file_stem: {metric_name: value}}
    all_metrics: dict[str, dict[str, float]] = {}
    for mf in metric_files:
        stem = mf.name.replace("_metrics.csv", "")
        df = pd.read_csv(mf, index_col=0)
        all_metrics[stem] = df["value"].to_dict()

    # Compute weighted average
    metric_names = list(next(iter(all_metrics.values())).keys())
    weighted_avg: dict[str, float] = {}
    for metric_name in metric_names:
        weighted_sum = sum(all_metrics[stem].get(metric_name, 0.0) * spectra_counts[stem] for stem in all_metrics)
        weighted_avg[metric_name] = weighted_sum / total_spectra

    agg_df = pd.DataFrame.from_dict(weighted_avg, orient="index", columns=["value"])
    agg_path = output_dir / "aggregate_metrics.csv"
    agg_df.to_csv(agg_path)
    logger.info(f"Aggregate metrics ({total_spectra} total spectra) -> {agg_path}")

    for name, val in weighted_avg.items():
        logger.info(f"  {name}: {val:.6f}")


if __name__ == "__main__":
    main()
