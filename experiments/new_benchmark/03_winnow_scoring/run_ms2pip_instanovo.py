#!/usr/bin/env python3
"""Compute spectral features for InstaNovo predictions using MS2PIP Immuno-HCD.

MS2PIP Immuno-HCD is specifically trained for non-tryptic peptides,
making it more suitable for this dataset which uses Chymotrypsin,
Elastase, and Proteinase K digestion.

Usage:
    uv run python 03_winnow_scoring/run_ms2pip_instanovo.py process \
        --input data/monodelphis/winnow_results/instanovo/preprocessed_predictions.csv \
        --output data/monodelphis/ms2pip_instanovo/chunk_0000.csv \
        --chunk-start 0 \
        --chunk-size 20000
"""

from __future__ import annotations

import bisect
import re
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

DATA_DIR = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis")
HDF_DIR = DATA_DIR / "hdf"

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def normalize_sequence(seq: str) -> str:
    """Normalize sequence by removing modifications."""
    if pd.isna(seq):
        return ""
    seq = re.sub(r"\[UNIMOD:\d+\]", "", str(seq))
    return "".join(c.upper() for c in seq if c.upper() in VALID_AA)


def get_hdf_file_for_experiment(experiment_name: str) -> Path | None:
    """Find the HDF file matching the experiment name."""
    hdf_path = HDF_DIR / f"{experiment_name}.hdf"
    return hdf_path if hdf_path.exists() else None


def load_spectrum_from_hdf(
    hdf_path: Path,
    scan_number: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load spectrum data from HDF file by scan number."""
    try:
        with h5py.File(hdf_path, "r") as f:
            precursor_df = f["library"]["precursor_df"]
            fragment_df = f["library"]["fragment_df"]
            n_spectra = precursor_df["charge"].shape[0]

            if scan_number < n_spectra:
                idx = scan_number
            else:
                return None

            start = int(precursor_df["flat_frag_start_idx"][idx])
            stop = int(precursor_df["flat_frag_stop_idx"][idx])

            mz = fragment_df["mz"][start:stop]
            intensity = fragment_df["intensity"][start:stop]

            return np.array(mz), np.array(intensity)
    except Exception as e:
        logger.debug(f"Failed to load spectrum: {e}")
        return None


def predict_ms2_ms2pip(
    sequences: list[str],
    charges: list[int],
    model: str = "Immuno-HCD",
    processes: int = 8,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predict MS2 spectra using MS2PIP batch prediction."""
    from ms2pip import download_models, predict_batch
    from psm_utils import PSM, PSMList
    from psm_utils.peptidoform import Peptidoform

    # Download model if needed
    download_models([model])

    # Build PSM list for valid sequences
    valid_indices = []
    psms = []

    for i, (seq, charge) in enumerate(zip(sequences, charges)):
        if 6 <= len(seq) <= 50:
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
            mz = np.concatenate([result.theoretical_mz["b"], result.theoretical_mz["y"]])
            intensity = np.concatenate([result.predicted_intensity["b"], result.predicted_intensity["y"]])
            intensity = np.exp(intensity)
            intensity = intensity / intensity.max() if intensity.max() > 0 else intensity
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
) -> tuple[float, float, float]:
    """Compute ion matches and spectral angle."""
    if len(pred_mz) == 0 or len(exp_mz) == 0:
        return 0.0, 0.0, 0.0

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
def process(
    input_file: Annotated[Path, typer.Option("--input", "-i", help="Input predictions CSV")],
    output_file: Annotated[Path, typer.Option("--output", "-o", help="Output CSV")],
    chunk_start: Annotated[int, typer.Option("--chunk-start", help="Starting row")] = 0,
    chunk_size: Annotated[int, typer.Option("--chunk-size", help="Rows to process")] = 20000,
    model: Annotated[str, typer.Option("--model", "-m", help="MS2PIP model")] = "Immuno-HCD",
    processes: Annotated[int, typer.Option("--processes", help="Number of parallel processes")] = 8,
):
    """Process InstaNovo predictions and compute spectral angles with MS2PIP."""
    console.print("\n[bold cyan]InstaNovo MS2PIP Spectral Scoring[/bold cyan]")
    console.print(f"  Model: {model}")
    console.print(f"  Input: {input_file}")
    console.print(f"  Chunk: {chunk_start} to {chunk_start + chunk_size}")
    console.print()

    # Load predictions
    logger.info(f"Loading predictions chunk {chunk_start}:{chunk_start + chunk_size}")
    df = pd.read_csv(
        input_file,
        skiprows=range(1, chunk_start + 1) if chunk_start > 0 else None,
        nrows=chunk_size,
    )
    if chunk_start > 0:
        header = pd.read_csv(input_file, nrows=0)
        df.columns = header.columns

    logger.info(f"Loaded {len(df)} predictions")

    # Normalize sequences
    df["normalized_seq"] = df["preds"].apply(normalize_sequence)

    # Get sequences and charges
    sequences = df["normalized_seq"].tolist()
    charges = df["precursor_charge"].astype(int).tolist()

    # Predict MS2 spectra
    logger.info(f"Predicting MS2 spectra with MS2PIP {model}...")
    ms2_predictions = predict_ms2_ms2pip(sequences, charges, model=model, processes=processes)

    # Match with experimental spectra
    logger.info("Matching with experimental spectra...")

    ion_matches = []
    intensity_fractions = []
    spectral_angles = []

    # Cache HDF file handles
    hdf_cache: dict[str, Path | None] = {}

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
    ) as progress:
        task = progress.add_task("Computing spectral features", total=len(df))

        for i, (pred_mz, pred_int) in enumerate(ms2_predictions):
            progress.advance(task)

            exp_name = df.iloc[i]["experiment_name"]
            scan_num = int(df.iloc[i]["scan_number"])

            # Get HDF file
            if exp_name not in hdf_cache:
                hdf_path = get_hdf_file_for_experiment(exp_name)
                hdf_cache[exp_name] = hdf_path

            hdf_path = hdf_cache[exp_name]

            if hdf_path is not None and len(pred_mz) > 0:
                spectrum = load_spectrum_from_hdf(hdf_path, scan_num)
                if spectrum is not None:
                    exp_mz, exp_int = spectrum
                    if len(exp_mz) > 0:
                        ion_match, int_frac, spec_angle = compute_spectral_features(pred_mz, pred_int, exp_mz, exp_int)
                        ion_matches.append(ion_match)
                        intensity_fractions.append(int_frac)
                        spectral_angles.append(spec_angle)
                        continue

            ion_matches.append(0.0)
            intensity_fractions.append(0.0)
            spectral_angles.append(0.0)

    # Add to dataframe
    df["ms2pip_ion_matches"] = ion_matches
    df["ms2pip_intensity_fraction"] = intensity_fractions
    df["ms2pip_spectral_angle"] = spectral_angles

    # Compute calibrated confidence
    scores = np.exp(df["log_probs"].values)
    df["confidence"] = scores
    df["calibrated_confidence"] = scores * (1 + np.array(spectral_angles)) / 2

    # Save
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    valid_angles = sum(1 for a in spectral_angles if a > 0)
    logger.info(f"Saved {len(df)} predictions to {output_file}")
    logger.info(f"Valid spectral angles: {valid_angles} ({100 * valid_angles / len(df):.1f}%)")


@app.command()
def merge(
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory")],
):
    """Merge all chunk files."""
    files = sorted(output_dir.glob("chunk_*.csv"))
    if not files:
        logger.error("No chunk files found")
        return

    logger.info(f"Merging {len(files)} files...")
    dfs = [pd.read_csv(f) for f in files]
    merged = pd.concat(dfs, ignore_index=True)

    output_path = output_dir / "all_calibrated.csv"
    merged.to_csv(output_path, index=False)

    valid = (merged["ms2pip_spectral_angle"] > 0).sum()
    console.print(f"[green]Merged {len(merged)} predictions to {output_path}[/green]")
    console.print(f"  Valid spectral angles: {valid} ({100 * valid / len(merged):.1f}%)")


if __name__ == "__main__":
    app()
