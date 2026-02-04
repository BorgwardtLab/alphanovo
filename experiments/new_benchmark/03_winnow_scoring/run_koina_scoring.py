#!/usr/bin/env python3
"""Compute spectral features using Koina API with Prosit/MS2PIP models.

Koina provides access to multiple MS2 prediction models including:
- Prosit_2020_intensity_HCD: Trained on HCD data, supports non-tryptic
- Prosit_2023_intensity_timsTOF: Newer model for timsTOF instruments
- ms2pip_Immuno_HCD: MS2PIP model for immunopeptides/non-tryptic

Usage:
    uv run python 03_winnow_scoring/run_koina_scoring.py process \
        --predictions-dir data/monodelphis/predictions_beam \
        --hdf-dir data/monodelphis/hdf \
        --output-dir data/monodelphis/koina_scored \
        --model Prosit_2020_intensity_HCD \
        --file-idx 0

    uv run python 03_winnow_scoring/run_koina_scoring.py merge \
        --output-dir data/monodelphis/koina_scored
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
import requests
import typer
from loguru import logger
from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

console = Console()
app = typer.Typer()

# Valid amino acids (no PTMs, no non-standard AAs like O, U, J, B, X, Z)
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Koina API configuration
# Default to local server on port 8500
DEFAULT_KOINA_URL = "http://localhost:8503/v2/models"


def get_sorted_hdf_files(hdf_dir: Path) -> list[Path]:
    """Get sorted list of HDF files."""
    return sorted(hdf_dir.glob("*.hdf"))


def load_spectrum_from_hdf(
    hdf_path: Path,
    spec_idx: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Load spectrum data from HDF file."""
    with h5py.File(hdf_path, "r") as f:
        precursor_df = f["library"]["precursor_df"]
        fragment_df = f["library"]["fragment_df"]

        start = int(precursor_df["flat_frag_start_idx"][spec_idx])
        stop = int(precursor_df["flat_frag_stop_idx"][spec_idx])

        mz = np.array(fragment_df["mz"][start:stop])
        intensity = np.array(fragment_df["intensity"][start:stop])

        precursor_mz = float(precursor_df["precursor_mz"][spec_idx])
        charge = int(precursor_df["charge"][spec_idx])

        return mz, intensity, precursor_mz, charge


def clean_sequence(seq: str) -> str:
    """Clean peptide sequence - remove PTMs, keep only valid amino acids."""
    if pd.isna(seq):
        return ""
    seq = re.sub(r"\[UNIMOD:\d+\]", "", str(seq))
    return "".join(c.upper() for c in seq if c.upper() in VALID_AA)


def predict_ms2_koina(
    sequences: list[str],
    charges: list[int],
    model: str = "Prosit_2020_intensity_HCD",
    collision_energy: float = 30.0,
    batch_size: int = 500,
    timeout: int = 60,
    koina_url: str = DEFAULT_KOINA_URL,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predict MS2 spectra using Koina API.

    Parameters
    ----------
    sequences : list[str]
        Peptide sequences (clean, valid amino acids only)
    charges : list[int]
        Precursor charges
    model : str
        Koina model name. Options:
        - "Prosit_2020_intensity_HCD": HCD fragmentation
        - "Prosit_2023_intensity_timsTOF": timsTOF data
        - "ms2pip_Immuno_HCD": Non-tryptic immunopeptides
    collision_energy : float
        Collision energy (for Prosit models)
    batch_size : int
        Batch size for API calls
    timeout : int
        Request timeout in seconds

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        List of (mz, intensity) tuples for each peptide
    """
    results = [(np.array([]), np.array([]))] * len(sequences)

    # Build valid sequence indices
    valid_indices = []
    valid_seqs = []
    valid_charges = []

    for i, (seq, charge) in enumerate(zip(sequences, charges, strict=False)):
        if 6 <= len(seq) <= 30 and all(c in VALID_AA for c in seq):
            valid_indices.append(i)
            valid_seqs.append(seq)
            valid_charges.append(charge)

    logger.info(f"  Valid sequences for Koina: {len(valid_seqs)} / {len(sequences)}")

    if not valid_seqs:
        return results

    url = f"{koina_url}/{model}/infer"
    needs_ce = "Prosit" in model or "prosit" in model

    # Process in batches
    for batch_start in range(0, len(valid_seqs), batch_size):
        batch_end = min(batch_start + batch_size, len(valid_seqs))
        batch_seqs = valid_seqs[batch_start:batch_end]
        batch_charges = valid_charges[batch_start:batch_end]
        batch_indices = valid_indices[batch_start:batch_end]

        # Build payload
        inputs = [
            {"name": "peptide_sequences", "shape": [len(batch_seqs), 1], "datatype": "BYTES", "data": batch_seqs},
            {"name": "precursor_charges", "shape": [len(batch_charges), 1], "datatype": "INT32", "data": batch_charges},
        ]

        if needs_ce:
            inputs.append(
                {
                    "name": "collision_energies",
                    "shape": [len(batch_seqs), 1],
                    "datatype": "FP32",
                    "data": [collision_energy] * len(batch_seqs),
                }
            )

        payload = {"inputs": inputs}

        try:
            resp = requests.post(url, json=payload, timeout=timeout)

            if resp.ok:
                result = resp.json()

                # Extract mz and intensities
                mz_data = None
                int_data = None

                for output in result["outputs"]:
                    if output["name"] == "mz":
                        mz_data = np.array(output["data"]).reshape(output["shape"])
                    elif output["name"] == "intensities":
                        int_data = np.array(output["data"]).reshape(output["shape"])

                if mz_data is not None and int_data is not None:
                    for i, orig_idx in enumerate(batch_indices):
                        mz = mz_data[i]
                        intensity = int_data[i]

                        # Filter valid peaks (mz > 0, intensity > 0)
                        mask = (mz > 0) & (intensity > 0) & np.isfinite(mz) & np.isfinite(intensity)
                        mz_valid = mz[mask]
                        int_valid = intensity[mask]

                        if len(mz_valid) > 0:
                            # Normalize intensities
                            int_valid = int_valid / int_valid.max()
                            # Sort by mz
                            sort_idx = np.argsort(mz_valid)
                            results[orig_idx] = (mz_valid[sort_idx], int_valid[sort_idx])
            else:
                logger.warning(f"Koina API error (batch {batch_start}): {resp.text[:200]}")

        except Exception as e:
            logger.warning(f"Koina request failed (batch {batch_start}): {e}")

    return results


def compute_spectral_features(
    pred_mz: np.ndarray,
    pred_int: np.ndarray,
    exp_mz: np.ndarray,
    exp_int: np.ndarray,
    tolerance: float = 0.02,
) -> tuple[float, int, float, float]:
    """Compute spectral matching features."""
    if len(pred_mz) == 0 or len(exp_mz) == 0:
        return 0.0, 0, 0.0, 0.0

    if len(exp_mz) > 1 and exp_mz[0] > exp_mz[-1]:
        sort_idx = np.argsort(exp_mz)
        exp_mz = exp_mz[sort_idx]
        exp_int = exp_int[sort_idx]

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
    predictions_dir: Annotated[Path, typer.Option("--predictions-dir", "-p")],
    hdf_dir: Annotated[Path, typer.Option("--hdf-dir", "-h")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    file_idx: Annotated[int, typer.Option("--file-idx", "-f")],
    model: Annotated[str, typer.Option("--model", "-m")] = "Prosit_2020_intensity_HCD",
    collision_energy: Annotated[float, typer.Option("--ce")] = 30.0,
    tolerance: Annotated[float, typer.Option("--tolerance", "-t")] = 0.02,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b")] = 500,
    koina_url: Annotated[str, typer.Option("--koina-url")] = DEFAULT_KOINA_URL,
):
    """Process a single file with Koina MS2 predictions."""
    console.print("\n[bold cyan]Koina Spectral Scoring[/bold cyan]")
    console.print(f"  Model: {model}")
    console.print(f"  Koina URL: {koina_url}")
    console.print(f"  File index: {file_idx}")
    console.print()

    hdf_files = get_sorted_hdf_files(hdf_dir)
    if file_idx >= len(hdf_files):
        logger.error(f"File index {file_idx} out of range")
        sys.exit(1)

    hdf_path = hdf_files[file_idx]
    pred_path = predictions_dir / f"predictions_file_{file_idx}.csv"

    if not pred_path.exists():
        logger.error(f"Predictions file not found: {pred_path}")
        sys.exit(1)

    logger.info(f"Processing HDF: {hdf_path.name}")
    logger.info(f"Predictions: {pred_path.name}")

    predictions_df = pd.read_csv(pred_path)
    logger.info(f"Loaded {len(predictions_df)} predictions")

    with h5py.File(hdf_path, "r") as f:
        n_spectra_hdf = len(f["library"]["precursor_df"]["precursor_mz"])
    logger.info(f"HDF contains {n_spectra_hdf} spectra")

    seq_col = "peptide_prediction_detokenized_unmodified"
    if seq_col not in predictions_df.columns:
        seq_col = "peptide_prediction_detokenized"

    sequences = [clean_sequence(s) for s in predictions_df[seq_col].tolist()]
    charges = predictions_df["prec_charge"].astype(int).tolist()
    scores = predictions_df["score"].values
    spec_indices = predictions_df["spec_idx"].values

    # Predict MS2 spectra via Koina
    logger.info(f"Predicting MS2 spectra with Koina ({model})...")
    ms2_predictions = predict_ms2_koina(
        sequences, charges, model=model, collision_energy=collision_energy, batch_size=batch_size, koina_url=koina_url
    )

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

            ion_matches.append(0.0)
            n_matched_peaks.append(0)
            intensity_fractions.append(0.0)
            spectral_angles.append(0.0)

    # Add features to dataframe
    predictions_df = predictions_df.copy()
    predictions_df["koina_ion_match_rate"] = ion_matches
    predictions_df["koina_n_matched_peaks"] = n_matched_peaks
    predictions_df["koina_intensity_fraction"] = intensity_fractions
    predictions_df["koina_spectral_angle"] = spectral_angles
    predictions_df["koina_model"] = model

    # Calibrated confidence
    predictions_df["calibrated_confidence"] = scores * (1 + np.array(spectral_angles)) / 2

    # Save output
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"scored_file_{file_idx}.csv"
    predictions_df.to_csv(output_path, index=False)

    logger.info(f"Saved {len(predictions_df)} scored predictions to {output_path}")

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
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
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

    valid_angles = merged[merged["koina_spectral_angle"] > 0]
    console.print(f"  Valid spectral angles: {len(valid_angles)} ({100 * len(valid_angles) / len(merged):.1f}%)")
    if len(valid_angles) > 0:
        console.print(f"  Mean spectral angle: {valid_angles['koina_spectral_angle'].mean():.4f}")


if __name__ == "__main__":
    app()
