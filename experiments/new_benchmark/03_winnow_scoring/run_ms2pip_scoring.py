#!/usr/bin/env python3
"""Compute spectral features using MS2PIP Immuno-HCD model.

MS2PIP Immuno-HCD is specifically trained for non-tryptic peptides
(immunopeptides/HLA peptides), making it more suitable for this dataset
which uses Chymotrypsin, Elastase, and Proteinase K digestion.

Usage:
    uv run python 03_winnow_scoring/run_ms2pip_scoring.py process \
        --predictions-dir data/monodelphis/predictions_beam \
        --hdf-dir data/monodelphis/hdf \
        --output-dir data/monodelphis/ms2pip_scored \
        --file-idx 0

    uv run python 03_winnow_scoring/run_ms2pip_scoring.py merge \
        --output-dir data/monodelphis/ms2pip_scored
"""

from __future__ import annotations

import bisect
import re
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

# Valid amino acids (no PTMs)
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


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
        mz = np.array(fragment_df["mz"][start:stop])
        intensity = np.array(fragment_df["intensity"][start:stop])

        # Get precursor info
        precursor_mz = float(precursor_df["precursor_mz"][spec_idx])
        charge = int(precursor_df["charge"][spec_idx])

        return mz, intensity, precursor_mz, charge


def clean_sequence(seq: str) -> str:
    """Clean peptide sequence - remove PTMs, keep only amino acids."""
    if pd.isna(seq):
        return ""
    # Remove UNIMOD modifications
    seq = re.sub(r"\[UNIMOD:\d+\]", "", str(seq))
    # Keep only valid amino acids
    return "".join(c.upper() for c in seq if c.upper() in VALID_AA)


def predict_ms2_ms2pip(
    sequences: list[str],
    charges: list[int],
    model: str = "Immuno-HCD",
    processes: int = 8,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predict MS2 spectra using MS2PIP batch prediction.

    Parameters
    ----------
    sequences : list[str]
        Peptide sequences (clean, no modifications)
    charges : list[int]
        Precursor charges
    model : str
        MS2PIP model to use. Options:
        - "Immuno-HCD": Non-tryptic peptides (recommended for this dataset)
        - "HCD2021": Standard tryptic HCD
        - "timsTOF2024": timsTOF instruments
    processes : int
        Number of parallel processes for prediction

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        List of (mz, intensity) tuples for each peptide
    """
    from ms2pip import predict_batch
    from psm_utils import PSM, PSMList
    from psm_utils.peptidoform import Peptidoform

    # Build PSM list for valid sequences
    valid_indices = []
    psms = []

    for i, (seq, charge) in enumerate(zip(sequences, charges)):
        if len(seq) >= 6 and len(seq) <= 50:
            try:
                psm = PSM(
                    peptidoform=Peptidoform(f"{seq}/{charge}"),
                    spectrum_id=str(i),
                )
                psms.append(psm)
                valid_indices.append(i)
            except Exception as e:
                logger.debug(f"Failed to create PSM for {seq}/{charge}: {e}")

    logger.info(f"  Valid sequences for MS2PIP: {len(psms)} / {len(sequences)}")

    if not psms:
        return [(np.array([]), np.array([]))] * len(sequences)

    # Batch prediction
    psm_list = PSMList(psm_list=psms)

    try:
        batch_results = predict_batch(psm_list, model=model, processes=processes)
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        return [(np.array([]), np.array([]))] * len(sequences)

    # Map results back to original indices
    results = [(np.array([]), np.array([]))] * len(sequences)

    for idx, result in zip(valid_indices, batch_results):
        try:
            # Combine b and y ions
            mz = np.concatenate([result.theoretical_mz["b"], result.theoretical_mz["y"]])
            intensity = np.concatenate([result.predicted_intensity["b"], result.predicted_intensity["y"]])

            # Convert from log-space and normalize
            intensity = np.exp(intensity)
            intensity = intensity / intensity.max() if intensity.max() > 0 else intensity

            # Sort by m/z
            sort_idx = np.argsort(mz)
            results[idx] = (mz[sort_idx], intensity[sort_idx])
        except Exception as e:
            logger.debug(f"Failed to process result {idx}: {e}")

    return results


def compute_spectral_features(
    pred_mz: np.ndarray,
    pred_int: np.ndarray,
    exp_mz: np.ndarray,
    exp_int: np.ndarray,
    tolerance: float = 0.02,
) -> tuple[float, int, float, float]:
    """Compute spectral matching features.

    Returns
    -------
    ion_match_rate : float
        Fraction of predicted peaks that matched experimental peaks
    n_matched : int
        Number of matched peaks
    intensity_fraction : float
        Fraction of experimental intensity covered by matches
    spectral_angle : float
        Cosine similarity between matched peak intensities (0-1)
    """
    if len(pred_mz) == 0 or len(exp_mz) == 0:
        return 0.0, 0, 0.0, 0.0

    # Ensure sorted for binary search
    if len(exp_mz) > 1 and exp_mz[0] > exp_mz[-1]:
        sort_idx = np.argsort(exp_mz)
        exp_mz = exp_mz[sort_idx]
        exp_int = exp_int[sort_idx]

    # Ion matching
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

    # Spectral angle from matched peaks only (need >= 3 matches)
    spectral_angle = 0.0
    if len(matched_pred_intensities) >= 3:
        pred_vec = np.array(matched_pred_intensities)
        exp_vec = np.array(matched_exp_intensities)

        pred_norm = np.linalg.norm(pred_vec)
        exp_norm = np.linalg.norm(exp_vec)

        if pred_norm > 1e-10 and exp_norm > 1e-10:
            dot_product = np.dot(pred_vec / pred_norm, exp_vec / exp_norm)
            dot_product = np.clip(dot_product, 0.0, 1.0)
            spectral_angle = 1.0 - (2.0 * np.arccos(dot_product) / np.pi)

    return ion_match_rate, n_matched, intensity_fraction, spectral_angle


@app.command()
def process(
    predictions_dir: Annotated[Path, typer.Option("--predictions-dir", "-p", help="Predictions directory")],
    hdf_dir: Annotated[Path, typer.Option("--hdf-dir", "-h", help="HDF files directory")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory")],
    file_idx: Annotated[int, typer.Option("--file-idx", "-f", help="File index to process")],
    model: Annotated[str, typer.Option("--model", "-m", help="MS2PIP model")] = "Immuno-HCD",
    tolerance: Annotated[float, typer.Option("--tolerance", "-t", help="m/z matching tolerance")] = 0.02,
    processes: Annotated[int, typer.Option("--processes", help="Number of parallel processes")] = 8,
):
    """Process a single file pair (predictions + HDF) with MS2PIP."""
    console.print(f"\n[bold cyan]MS2PIP Spectral Scoring[/bold cyan]")
    console.print(f"  Model: {model}")
    console.print(f"  File index: {file_idx}")
    console.print()

    # Get files
    hdf_files = get_sorted_hdf_files(hdf_dir)
    if file_idx >= len(hdf_files):
        logger.error(f"File index {file_idx} out of range (have {len(hdf_files)} HDF files)")
        sys.exit(1)

    hdf_path = hdf_files[file_idx]

    # Try standard naming first, then winnow naming
    pred_path = predictions_dir / f"predictions_file_{file_idx}.csv"
    if not pred_path.exists():
        # Try winnow naming: HDF_NAME_winnow.csv
        hdf_stem = hdf_path.stem  # e.g., "20241216_ECL1_JBMR_SA_Chymotrypsin_GPF350_460_Organism7"
        pred_path = predictions_dir / f"{hdf_stem}_winnow.csv"

    if not pred_path.exists():
        logger.error(f"Predictions file not found: {pred_path}")
        sys.exit(1)

    logger.info(f"Processing HDF: {hdf_path.name}")
    logger.info(f"Predictions: {pred_path.name}")

    # Load predictions
    predictions_df = pd.read_csv(pred_path)
    logger.info(f"Loaded {len(predictions_df)} predictions")

    # Get number of spectra in HDF to validate spec_idx
    with h5py.File(hdf_path, "r") as f:
        n_spectra_hdf = len(f["library"]["precursor_df"]["precursor_mz"])
    logger.info(f"HDF contains {n_spectra_hdf} spectra")

    # Extract and clean sequences (handle both standard and winnow formats)
    seq_col = "peptide_prediction_detokenized_unmodified"
    if seq_col not in predictions_df.columns:
        seq_col = "peptide_prediction_detokenized"
    if seq_col not in predictions_df.columns:
        seq_col = "preds"  # Winnow format

    sequences = [clean_sequence(s) for s in predictions_df[seq_col].tolist()]

    # Handle charge column (standard: prec_charge, winnow: precursor_charge)
    charge_col = "prec_charge" if "prec_charge" in predictions_df.columns else "precursor_charge"
    charges = predictions_df[charge_col].astype(int).tolist()

    # Handle score column (standard: score, winnow: confidence or log_probs)
    if "score" in predictions_df.columns:
        scores = predictions_df["score"].values
    elif "confidence" in predictions_df.columns:
        scores = predictions_df["confidence"].values
    else:
        scores = predictions_df["log_probs"].values

    # Handle spec_idx (standard: spec_idx, winnow: extract from spectrum_id or use prediction_id)
    if "spec_idx" in predictions_df.columns:
        spec_indices = predictions_df["spec_idx"].values
    elif "spectrum_id" in predictions_df.columns:
        # Extract scan number from spectrum_id like "filename.mzML:12345"
        spec_indices = (
            predictions_df["spectrum_id"]
            .apply(lambda x: int(str(x).split(":")[-1]) if ":" in str(x) else int(x))
            .values
        )
    else:
        spec_indices = predictions_df["prediction_id"].values

    # Download model if needed
    logger.info(f"Loading MS2PIP model: {model}")
    from ms2pip import download_models

    download_models([model])

    # Predict MS2 spectra
    logger.info(f"Predicting MS2 spectra with MS2PIP (processes={processes})...")
    ms2_predictions = predict_ms2_ms2pip(sequences, charges, model=model, processes=processes)

    # Compute spectral features
    logger.info("Computing spectral features...")

    ion_matches = []
    n_matched_peaks = []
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

                # Validate spec_idx
                if spec_idx >= n_spectra_hdf:
                    raise ValueError(f"spec_idx {spec_idx} >= {n_spectra_hdf}")

                exp_mz, exp_int, _, _ = load_spectrum_from_hdf(hdf_path, spec_idx)

                if len(exp_mz) > 0 and len(pred_mz) > 0:
                    ion_match, n_match, int_frac, spec_angle = compute_spectral_features(
                        pred_mz, pred_int, exp_mz, exp_int, tolerance
                    )
                    ion_matches.append(ion_match)
                    n_matched_peaks.append(n_match)
                    intensity_fractions.append(int_frac)
                    spectral_angles.append(spec_angle)
                    continue

            except Exception as e:
                logger.debug(f"Failed to process spectrum {spec_indices[i]}: {e}")

            # Default values if matching failed
            ion_matches.append(0.0)
            n_matched_peaks.append(0)
            intensity_fractions.append(0.0)
            spectral_angles.append(0.0)

    # Add features to dataframe
    predictions_df = predictions_df.copy()
    predictions_df["ms2pip_ion_match_rate"] = ion_matches
    predictions_df["ms2pip_n_matched_peaks"] = n_matched_peaks
    predictions_df["ms2pip_intensity_fraction"] = intensity_fractions
    predictions_df["ms2pip_spectral_angle"] = spectral_angles

    # Compute calibrated confidence using spectral angle
    predictions_df["calibrated_confidence"] = scores * (1 + np.array(spectral_angles)) / 2

    # Save output
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"scored_file_{file_idx}.csv"
    predictions_df.to_csv(output_path, index=False)

    logger.info(f"Saved {len(predictions_df)} scored predictions to {output_path}")

    # Summary stats
    valid_angles = [a for a in spectral_angles if a > 0]
    console.print(f"\n[green]File {file_idx} complete[/green]")
    console.print(f"  Predictions: {len(predictions_df)}")
    console.print(
        f"  Valid spectral angles: {len(valid_angles)} ({100 * len(valid_angles) / len(predictions_df):.1f}%)"
    )
    if valid_angles:
        console.print(f"  Mean spectral angle: {np.mean(valid_angles):.4f}")
        console.print(f"  Mean ion match rate: {np.mean(ion_matches):.4f}")


@app.command()
def merge(
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory")],
):
    """Merge all scored files into one."""
    files = sorted(output_dir.glob("scored_file_*.csv"))
    if not files:
        logger.error("No scored files found")
        sys.exit(1)

    logger.info(f"Merging {len(files)} files...")

    dfs = []
    for f in files:
        df = pd.read_csv(f)
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    output_path = output_dir / "all_scored.csv"
    merged.to_csv(output_path, index=False)

    console.print(f"[green]Merged {len(merged)} predictions to {output_path}[/green]")

    # Stats
    valid_angles = merged[merged["ms2pip_spectral_angle"] > 0]
    console.print(f"  Valid spectral angles: {len(valid_angles)} ({100 * len(valid_angles) / len(merged):.1f}%)")
    if len(valid_angles) > 0:
        console.print(f"  Mean spectral angle: {valid_angles['ms2pip_spectral_angle'].mean():.4f}")
        console.print(f"  Mean ion match rate: {valid_angles['ms2pip_ion_match_rate'].mean():.4f}")


if __name__ == "__main__":
    app()
