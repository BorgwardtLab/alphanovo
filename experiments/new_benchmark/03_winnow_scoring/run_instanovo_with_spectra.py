#!/usr/bin/env python3
"""Compute spectral angles for InstaNovo predictions using original spectra.

Matches InstaNovo predictions back to their source HDF files to compute
spectral similarity with AlphaPeptDeep predicted spectra.
"""

from __future__ import annotations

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


def normalize_sequence(seq: str) -> str:
    """Normalize sequence by removing modifications."""
    if pd.isna(seq):
        return ""
    seq = re.sub(r"\[UNIMOD:\d+\]", "", str(seq))
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join(c.upper() for c in seq if c.upper() in valid_aa)


def get_hdf_file_for_experiment(experiment_name: str) -> Path | None:
    """Find the HDF file matching the experiment name."""
    # experiment_name format: "20241216_ECL1_JBMR_SA_Elastase_GPF670_740_Organism7"
    hdf_path = HDF_DIR / f"{experiment_name}.hdf"
    if hdf_path.exists():
        return hdf_path
    return None


def load_spectrum_from_hdf(
    hdf_path: Path,
    scan_number: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load spectrum data from HDF file by scan number.

    Returns
    -------
    tuple[np.ndarray, np.ndarray] | None
        (mz, intensity) arrays or None if not found
    """
    try:
        with h5py.File(hdf_path, "r") as f:
            precursor_df = f["library"]["precursor_df"]
            fragment_df = f["library"]["fragment_df"]

            # Find the spectrum index matching scan_number
            # In our HDF format, spec_idx corresponds to row index
            # scan_number might be stored differently
            n_spectra = precursor_df["charge"].shape[0]

            # Try direct index first (scan_number as 0-based index)
            if scan_number < n_spectra:
                idx = scan_number
            else:
                # Fall back to searching - but this is slow
                return None

            start = int(precursor_df["flat_frag_start_idx"][idx])
            stop = int(precursor_df["flat_frag_stop_idx"][idx])

            mz = fragment_df["mz"][start:stop]
            intensity = fragment_df["intensity"][start:stop]

            return np.array(mz), np.array(intensity)
    except Exception as e:
        logger.debug(f"Failed to load spectrum: {e}")
        return None


def predict_ms2_alphapeptdeep(
    sequences: list[str],
    charges: list[int],
    nce: float = 30.0,
    batch_size: int = 100,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predict MS2 spectra using AlphaPeptDeep."""
    from peptdeep.pretrained_models import ModelManager

    model_mgr = ModelManager()
    model_mgr.load_installed_models()

    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")

    def clean_seq(s):
        if pd.isna(s):
            return ""
        s = re.sub(r"\[UNIMOD:\d+\]", "", str(s))
        return "".join(c.upper() for c in s if c.upper() in valid_aa)

    cleaned = [clean_seq(s) for s in sequences]

    results = []
    for i in range(0, len(cleaned), batch_size):
        batch_seqs = cleaned[i : i + batch_size]
        batch_charges = charges[i : i + batch_size]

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

    if len(exp_mz) > 1 and exp_mz[0] > exp_mz[-1]:
        sort_idx = np.argsort(exp_mz)
        exp_mz = exp_mz[sort_idx]
        exp_int = exp_int[sort_idx]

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
    batch_size: Annotated[int, typer.Option("--batch-size", help="MS2 prediction batch")] = 50,
    nce: Annotated[float, typer.Option("--nce", help="Collision energy")] = 30.0,
):
    """Process InstaNovo predictions and compute spectral angles."""
    console.print("\n[bold cyan]InstaNovo Spectral Angle Computation[/bold cyan]")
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
    logger.info("Predicting MS2 spectra with AlphaPeptDeep...")
    ms2_predictions = predict_ms2_alphapeptdeep(sequences, charges, nce, batch_size)

    # Match with experimental spectra
    logger.info("Matching with experimental spectra...")

    ion_matches = []
    intensity_fractions = []
    spectral_angles = []

    # Cache HDF file handles
    hdf_cache = {}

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
    df["alphapeptdeep_ion_matches"] = ion_matches
    df["alphapeptdeep_intensity_fraction"] = intensity_fractions
    df["alphapeptdeep_spectral_angle"] = spectral_angles

    # Compute calibrated confidence
    scores = np.exp(df["log_probs"].values)  # Convert log_probs to confidence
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

    valid = (merged["alphapeptdeep_spectral_angle"] > 0).sum()
    console.print(f"[green]Merged {len(merged)} predictions to {output_path}[/green]")
    console.print(f"  Valid spectral angles: {valid} ({100 * valid / len(merged):.1f}%)")


if __name__ == "__main__":
    app()
