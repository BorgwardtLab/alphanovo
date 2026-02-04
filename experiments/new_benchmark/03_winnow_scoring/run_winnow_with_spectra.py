#!/usr/bin/env python3
"""Run Winnow calibration with AlphaPeptDeep features using original spectra.

This script matches predictions back to their source HDF files to compute
spectral similarity with AlphaPeptDeep predicted spectra.

Usage:
    uv run python 03_winnow_scoring/run_winnow_with_spectra.py \
        --predictions-dir data/monodelphis/predictions_beam \
        --hdf-dir data/monodelphis/hdf \
        --output-dir data/monodelphis/winnow_beam_with_spectra \
        --file-idx 0
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pandas as pd
import typer
from loguru import logger
from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

console = Console()
app = typer.Typer()


def get_sorted_hdf_files(hdf_dir: Path) -> list[Path]:
    """Get sorted list of HDF files."""
    return sorted(hdf_dir.glob("*.hdf"))


def load_spectrum_from_hdf(
    hdf_path: Path,
    spec_idx: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Load spectrum data from HDF file.

    Returns
    -------
    mz : np.ndarray
        m/z values
    intensity : np.ndarray
        Intensity values
    precursor_mz : float
        Precursor m/z
    charge : int
        Precursor charge
    """
    with h5py.File(hdf_path, "r") as f:
        precursor_df = f["library"]["precursor_df"]
        fragment_df = f["library"]["fragment_df"]

        # Get fragment indices for this spectrum
        start = int(precursor_df["flat_frag_start_idx"][spec_idx])
        stop = int(precursor_df["flat_frag_stop_idx"][spec_idx])

        # Get spectrum data
        mz = fragment_df["mz"][start:stop]
        intensity = fragment_df["intensity"][start:stop]

        # Get precursor info
        precursor_mz = float(precursor_df["precursor_mz"][spec_idx])
        charge = int(precursor_df["charge"][spec_idx])

        return mz, intensity, precursor_mz, charge


def predict_ms2_alphapeptdeep(
    sequences: list[str],
    charges: list[int],
    nce: float = 30.0,
    batch_size: int = 100,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predict MS2 spectra using AlphaPeptDeep."""
    from peptdeep.pretrained_models import ModelManager

    # Load model
    model_mgr = ModelManager()
    model_mgr.load_installed_models()

    # Clean sequences
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")

    def clean_seq(s):
        if pd.isna(s):
            return ""
        import re

        s = re.sub(r"\[UNIMOD:\d+\]", "", str(s))
        return "".join(c.upper() for c in s if c.upper() in valid_aa)

    cleaned = [clean_seq(s) for s in sequences]

    results = []
    for i in range(0, len(cleaned), batch_size):
        batch_seqs = cleaned[i : i + batch_size]
        batch_charges = charges[i : i + batch_size]

        # Filter valid sequences (>= 6 AA)
        valid_idx = [j for j, s in enumerate(batch_seqs) if len(s) >= 6]

        if not valid_idx:
            results.extend([(np.array([]), np.array([]))] * len(batch_seqs))
            continue

        valid_seqs = [batch_seqs[j] for j in valid_idx]
        valid_charges = [batch_charges[j] for j in valid_idx]

        try:
            precursor_df = pd.DataFrame(
                {
                    "sequence": valid_seqs,
                    "mods": [""] * len(valid_seqs),
                    "mod_sites": [""] * len(valid_seqs),
                    "charge": valid_charges,
                    "nce": [nce] * len(valid_seqs),
                }
            )

            result = model_mgr.predict_all(precursor_df, predict_items=["ms2"])

            batch_results = [(np.array([]), np.array([]))] * len(batch_seqs)

            if "fragment_mz_df" in result and "fragment_intensity_df" in result:
                frag_mz_df = result["fragment_mz_df"]
                frag_int_df = result["fragment_intensity_df"]
                pred_df = result["precursor_df"]

                for result_idx, orig_idx in enumerate(valid_idx):
                    try:
                        start = int(pred_df["frag_start_idx"].iloc[result_idx])
                        stop = int(pred_df["frag_stop_idx"].iloc[result_idx])
                        mz = frag_mz_df.iloc[start:stop].values.flatten()
                        intensity = frag_int_df.iloc[start:stop].values.flatten()
                        mask = (mz > 0) & (intensity > 0) & np.isfinite(mz) & np.isfinite(intensity)
                        mz_valid = mz[mask]
                        int_valid = intensity[mask]
                        sort_idx = np.argsort(mz_valid)
                        batch_results[orig_idx] = (mz_valid[sort_idx], int_valid[sort_idx])
                    except Exception:
                        pass

            results.extend(batch_results)

        except Exception as e:
            logger.warning(f"Batch prediction failed: {e}")
            results.extend([(np.array([]), np.array([]))] * len(batch_seqs))

    return results


def compute_spectral_features(
    pred_mz: np.ndarray,
    pred_int: np.ndarray,
    exp_mz: np.ndarray,
    exp_int: np.ndarray,
    tolerance: float = 0.02,
) -> tuple[float, float, float]:
    """Compute ion matches and spectral angle."""
    if len(pred_mz) == 0 or len(exp_mz) == 0:
        return 0.0, 0.0, 0.0

    # Ensure sorted for binary search
    if len(exp_mz) > 1 and exp_mz[0] > exp_mz[-1]:
        sort_idx = np.argsort(exp_mz)
        exp_mz = exp_mz[sort_idx]
        exp_int = exp_int[sort_idx]

    # Ion matching
    import bisect

    n_matched = 0
    matched_intensity = 0.0
    total_exp_intensity = np.sum(exp_int)

    matched_pred_intensities = []
    matched_exp_intensities = []

    for i, mz in enumerate(pred_mz):
        idx = bisect.bisect_left(exp_mz, mz)
        match_found = False
        matched_exp_idx = None

        if idx < len(exp_mz) and exp_mz[idx] - mz < tolerance:
            match_found = True
            matched_exp_idx = idx
        elif idx > 0 and mz - exp_mz[idx - 1] < tolerance:
            match_found = True
            matched_exp_idx = idx - 1

        if match_found:
            n_matched += 1
            matched_intensity += exp_int[matched_exp_idx]
            matched_pred_intensities.append(pred_int[i])
            matched_exp_intensities.append(exp_int[matched_exp_idx])

    ion_match_rate = n_matched / len(pred_mz) if len(pred_mz) > 0 else 0.0
    intensity_fraction = matched_intensity / total_exp_intensity if total_exp_intensity > 0 else 0.0

    # Spectral angle from matched peaks only
    if len(matched_pred_intensities) >= 3:
        pred_vec = np.array(matched_pred_intensities)
        exp_vec = np.array(matched_exp_intensities)

        pred_norm = np.linalg.norm(pred_vec)
        exp_norm = np.linalg.norm(exp_vec)

        if pred_norm > 1e-10 and exp_norm > 1e-10:
            dot_product = np.dot(pred_vec / pred_norm, exp_vec / exp_norm)
            dot_product = np.clip(dot_product, 0.0, 1.0)
            spectral_angle = 1.0 - (2.0 * np.arccos(dot_product) / np.pi)
        else:
            spectral_angle = 0.0
    else:
        spectral_angle = 0.0

    return ion_match_rate, intensity_fraction, spectral_angle


@app.command()
def process_file(
    predictions_dir: Annotated[Path, typer.Option("--predictions-dir", "-p", help="Predictions directory")],
    hdf_dir: Annotated[Path, typer.Option("--hdf-dir", "-h", help="HDF files directory")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory")],
    file_idx: Annotated[int, typer.Option("--file-idx", "-f", help="File index to process")],
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", help="Batch size for MS2 prediction")] = 50,
    nce: Annotated[float, typer.Option("--nce", help="Collision energy")] = 30.0,
):
    """Process a single file pair (predictions + HDF)."""
    console.print("\n[bold cyan]Winnow Calibration with Spectra[/bold cyan]")
    console.print(f"  File index: {file_idx}")
    console.print()

    # Get files
    hdf_files = get_sorted_hdf_files(hdf_dir)
    if file_idx >= len(hdf_files):
        logger.error(f"File index {file_idx} out of range (have {len(hdf_files)} HDF files)")
        sys.exit(1)

    hdf_path = hdf_files[file_idx]
    pred_path = predictions_dir / f"predictions_file_{file_idx}.csv"

    if not pred_path.exists():
        logger.error(f"Predictions file not found: {pred_path}")
        sys.exit(1)

    logger.info(f"Processing HDF: {hdf_path.name}")
    logger.info(f"Predictions: {pred_path.name}")

    # Load predictions
    predictions_df = pd.read_csv(pred_path)
    logger.info(f"Loaded {len(predictions_df)} predictions")

    # Extract data for AlphaPeptDeep
    sequences = predictions_df["peptide_prediction_detokenized_unmodified"].tolist()
    charges = predictions_df["prec_charge"].astype(int).tolist()
    scores = predictions_df["score"].values
    spec_indices = predictions_df["spec_idx"].values

    # Predict MS2 spectra
    logger.info("Predicting MS2 spectra with AlphaPeptDeep...")
    ms2_predictions = predict_ms2_alphapeptdeep(sequences, charges, nce, batch_size)

    # Compute spectral features
    logger.info("Computing spectral features...")

    ion_matches = []
    intensity_fractions = []
    spectral_angles = []

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
    ) as progress:
        task = progress.add_task("Matching spectra", total=len(predictions_df))

        for i, (pred_mz, pred_int) in enumerate(ms2_predictions):
            progress.advance(task)

            try:
                spec_idx = int(spec_indices[i])
                exp_mz, exp_int, _, _ = load_spectrum_from_hdf(hdf_path, spec_idx)

                if len(exp_mz) > 0 and len(pred_mz) > 0:
                    ion_match, int_frac, spec_angle = compute_spectral_features(pred_mz, pred_int, exp_mz, exp_int)
                    ion_matches.append(ion_match)
                    intensity_fractions.append(int_frac)
                    spectral_angles.append(spec_angle)
                    continue
            except Exception as e:
                logger.debug(f"Failed to load spectrum {spec_indices[i]}: {e}")

            # Default values if matching failed
            ion_matches.append(0.0)
            intensity_fractions.append(0.0)
            spectral_angles.append(0.0)

    # Add features to dataframe
    predictions_df = predictions_df.copy()
    predictions_df["alphapeptdeep_ion_matches"] = ion_matches
    predictions_df["alphapeptdeep_intensity_fraction"] = intensity_fractions
    predictions_df["alphapeptdeep_spectral_angle"] = spectral_angles

    # Compute calibrated confidence
    predictions_df["calibrated_confidence"] = scores * (1 + np.array(spectral_angles)) / 2
    predictions_df["calibrated_confidence_v2"] = (
        0.7 * scores + 0.2 * np.array(ion_matches) + 0.1 * np.array(spectral_angles)
    )

    # Save output
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"calibrated_file_{file_idx}.csv"
    predictions_df.to_csv(output_path, index=False)

    logger.info(f"Saved {len(predictions_df)} calibrated predictions to {output_path}")

    # Summary stats
    valid_angles = [a for a in spectral_angles if a > 0]
    console.print(f"\n[green]File {file_idx} complete[/green]")
    console.print(f"  Predictions: {len(predictions_df)}")
    console.print(
        f"  Valid spectral angles: {len(valid_angles)} ({100 * len(valid_angles) / len(predictions_df):.1f}%)"
    )
    if valid_angles:
        console.print(f"  Mean spectral angle: {np.mean(valid_angles):.4f}")


@app.command()
def merge(
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory")],
):
    """Merge all calibrated files into one."""
    files = sorted(output_dir.glob("calibrated_file_*.csv"))
    if not files:
        logger.error("No calibrated files found")
        sys.exit(1)

    logger.info(f"Merging {len(files)} files...")

    dfs = []
    for f in files:
        df = pd.read_csv(f)
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    output_path = output_dir / "all_calibrated.csv"
    merged.to_csv(output_path, index=False)

    console.print(f"[green]Merged {len(merged)} predictions to {output_path}[/green]")

    # Stats
    valid_angles = merged[merged["alphapeptdeep_spectral_angle"] > 0]
    console.print(f"  Valid spectral angles: {len(valid_angles)} ({100 * len(valid_angles) / len(merged):.1f}%)")
    if len(valid_angles) > 0:
        console.print(f"  Mean spectral angle: {valid_angles['alphapeptdeep_spectral_angle'].mean():.4f}")


if __name__ == "__main__":
    app()
