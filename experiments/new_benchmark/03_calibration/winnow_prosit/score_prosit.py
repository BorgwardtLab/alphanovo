#!/usr/bin/env python3
"""Koina MS2 scoring with chimeric features for the Winnow-Prosit calibration strategy.

Scores BOTH top-1 AND beam-2 (chimeric) sequences against experimental spectra
in a single pass, producing ion matching and spectral angle features required
by the Winnow MLP.

Usage
-----
::

    uv run python experiments/new_benchmark/03_calibration/winnow_prosit/score_prosit.py \
        process --file-idx 0

    uv run python experiments/new_benchmark/03_calibration/winnow_prosit/score_prosit.py \
        merge --output-dir data/monodelphis/prosit_scored_alphanovo
"""

from __future__ import annotations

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

_CALIBRATION_DIR = str(Path(__file__).resolve().parent.parent)
if _CALIBRATION_DIR not in sys.path:
    sys.path.insert(0, _CALIBRATION_DIR)
from common import (
    VALID_AA,
    clean_sequence,
    compute_spectral_features,
    dataset_paths,
    get_sorted_hdf_files,
)

console = Console()
app = typer.Typer()

# Koina API configuration
DEFAULT_KOINA_URL = "http://localhost:8503/v2/models"
DEFAULT_MODEL = "Prosit_2020_intensity_HCD"
# Winnow preprint hardcodes NCE=25 for Prosit
DEFAULT_NCE = 25.0

# Prosit validity constraints
MIN_SEQ_LEN = 7
MAX_SEQ_LEN = 30
MAX_CHARGE = 6


# ---------------------------------------------------------------------------
# Koina MS2 prediction (Prosit-specific, kept local)
# ---------------------------------------------------------------------------


def predict_ms2_koina(
    sequences: list[str],
    charges: list[int],
    model: str = DEFAULT_MODEL,
    collision_energy: float = DEFAULT_NCE,
    batch_size: int = 500,
    timeout: int = 60,
    koina_url: str = DEFAULT_KOINA_URL,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predict MS2 spectra using the Koina API with a Prosit model.

    Parameters
    ----------
    sequences : list[str]
        Peptide sequences (clean, valid amino acids only).
    charges : list[int]
        Precursor charges.
    model : str
        Koina model name (e.g. ``"Prosit_2020_intensity_HCD"``).
    collision_energy : float
        Collision energy for the Prosit model.
    batch_size : int
        Number of sequences per API call.
    timeout : int
        Request timeout in seconds.
    koina_url : str
        Base URL for the Koina server.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        List of ``(mz, intensity)`` tuples for each input peptide. Empty
        arrays are returned for sequences that could not be predicted.
    """
    results: list[tuple[np.ndarray, np.ndarray]] = [(np.array([]), np.array([])) for _ in range(len(sequences))]

    valid_indices: list[int] = []
    valid_seqs: list[str] = []
    valid_charges: list[int] = []

    for i, (seq, charge) in enumerate(zip(sequences, charges, strict=False)):
        if MIN_SEQ_LEN <= len(seq) <= MAX_SEQ_LEN and charge <= MAX_CHARGE and all(c in VALID_AA for c in seq):
            valid_indices.append(i)
            valid_seqs.append(seq)
            valid_charges.append(charge)

    logger.info(f"  Valid sequences for Koina: {len(valid_seqs)} / {len(sequences)}")

    if not valid_seqs:
        return results

    url = f"{koina_url}/{model}/infer"
    needs_ce = "prosit" in model.lower()

    for batch_start in range(0, len(valid_seqs), batch_size):
        batch_end = min(batch_start + batch_size, len(valid_seqs))
        batch_seqs = valid_seqs[batch_start:batch_end]
        batch_charges = valid_charges[batch_start:batch_end]
        batch_indices = valid_indices[batch_start:batch_end]

        inputs = [
            {
                "name": "peptide_sequences",
                "shape": [len(batch_seqs), 1],
                "datatype": "BYTES",
                "data": batch_seqs,
            },
            {
                "name": "precursor_charges",
                "shape": [len(batch_charges), 1],
                "datatype": "INT32",
                "data": batch_charges,
            },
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
                        mask = (mz > 0) & (intensity > 0) & np.isfinite(mz) & np.isfinite(intensity)
                        mz_valid = mz[mask]
                        int_valid = intensity[mask]
                        if len(mz_valid) > 0:
                            int_valid = int_valid / int_valid.max()
                            sort_idx = np.argsort(mz_valid)
                            results[orig_idx] = (
                                mz_valid[sort_idx],
                                int_valid[sort_idx],
                            )
            else:
                logger.warning(f"Koina API error (batch {batch_start}): {resp.text[:200]}")
        except Exception as e:
            logger.warning(f"Koina request failed (batch {batch_start}): {e}")

    return results


# ---------------------------------------------------------------------------
# Missingness helpers
# ---------------------------------------------------------------------------


def _is_prosit_invalid(seq: str, charge: int) -> bool:
    """Return True when Prosit cannot produce a prediction for this PSM.

    Parameters
    ----------
    seq : str
        Cleaned amino-acid-only sequence.
    charge : int
        Precursor charge.

    Returns
    -------
    bool
        True if the sequence/charge combination is unsupported.
    """
    if len(seq) > MAX_SEQ_LEN or len(seq) < MIN_SEQ_LEN:
        return True
    if charge > MAX_CHARGE:
        return True
    if not all(c in VALID_AA for c in seq):
        return True
    return False


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


@app.command()
def process(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    predictions_dir: Annotated[
        Path | None, typer.Option("--predictions-dir", "-p", help="Directory with Winnow CSVs")
    ] = None,
    hdf_dir: Annotated[
        Path | None, typer.Option("--hdf-dir", "-h", help="Directory with experimental HDF files")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option("--output-dir", "-o", help="Output directory for scored CSVs")
    ] = None,
    file_idx: Annotated[int, typer.Option("--file-idx", "-f", help="HDF file index to process")] = 0,
    denovo_model: Annotated[
        str, typer.Option("--denovo-model", help="De novo model: alphanovo or instanovo")
    ] = "alphanovo",
    model: Annotated[str, typer.Option("--model", "-m", help="Prosit model name")] = DEFAULT_MODEL,
    collision_energy: Annotated[float, typer.Option("--ce", help="Collision energy (NCE)")] = DEFAULT_NCE,
    tolerance: Annotated[float, typer.Option("--tolerance", "-t", help="m/z matching tolerance in Da")] = 0.02,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", help="Koina API batch size")] = 500,
    koina_url: Annotated[str, typer.Option("--koina-url", help="Koina server URL")] = DEFAULT_KOINA_URL,
) -> None:
    """Score a single file: top-1 and chimeric (beam-2) against experimental spectra."""
    paths = dataset_paths(dataset)
    if predictions_dir is None:
        if denovo_model == "instanovo":
            predictions_dir = paths.predictions_instanovo
        else:
            predictions_dir = paths.predictions
    if hdf_dir is None:
        hdf_dir = paths.hdf
    if output_dir is None:
        output_dir = paths.root / f"prosit_scored_{denovo_model}"

    console.print("\n[bold cyan]Winnow-Prosit Spectral Scoring[/bold cyan]")
    console.print(f"  Dataset: {dataset}")
    console.print(f"  Model: {model}")
    console.print(f"  NCE: {collision_energy}")
    console.print(f"  Koina URL: {koina_url}")
    console.print(f"  File index: {file_idx}")
    console.print()

    # Resolve HDF file
    hdf_files = get_sorted_hdf_files(hdf_dir)
    if file_idx >= len(hdf_files):
        logger.error(f"File index {file_idx} out of range (have {len(hdf_files)} files)")
        raise typer.Exit(1)
    hdf_path = hdf_files[file_idx]

    # Resolve predictions CSV — try winnow naming conventions
    raw_name = hdf_path.stem
    pred_path = predictions_dir / f"predictions_file_{file_idx}.csv"
    if not pred_path.exists():
        pred_path = predictions_dir / f"{raw_name}_winnow.csv"
    if not pred_path.exists():
        pred_path = predictions_dir / f"{raw_name}_predictions.csv"
    if not pred_path.exists():
        logger.error(f"No prediction file found for file {file_idx} ({raw_name})")
        raise typer.Exit(1)

    logger.info(f"HDF: {hdf_path.name}")
    logger.info(f"Predictions: {pred_path.name}")

    df = pd.read_csv(pred_path)
    logger.info(f"Loaded {len(df)} predictions")

    with h5py.File(hdf_path, "r") as f:
        n_spectra_hdf = len(f["library"]["precursor_df"]["precursor_mz"])
    logger.info(f"HDF contains {n_spectra_hdf} spectra")

    # ----- Resolve spec indices -----
    if "spec_idx" in df.columns:
        spec_indices = df["spec_idx"].values
    elif "spectrum_id" in df.columns:
        spec_indices = df["spectrum_id"].apply(lambda x: int(str(x).split(":")[-1]) if ":" in str(x) else int(x)).values
    else:
        spec_indices = df["prediction_id"].values

    # ----- Resolve charge -----
    if "precursor_charge" in df.columns:
        charges_col = df["precursor_charge"].astype(int).tolist()
    elif "prec_charge" in df.columns:
        charges_col = df["prec_charge"].astype(int).tolist()
    else:
        logger.error("No charge column found")
        raise typer.Exit(1)

    # ----- Clean top-1 and beam-2 sequences -----
    if "preds" in df.columns:
        seq_col = "preds"
    elif "peptide_prediction_detokenized_unmodified" in df.columns:
        seq_col = "peptide_prediction_detokenized_unmodified"
    else:
        seq_col = "peptide_prediction_detokenized"

    top1_seqs = [clean_sequence(s) for s in df[seq_col].tolist()]

    # Chimeric: 2nd-best beam candidate (beam columns are 1-indexed, so beam_2 = second-best)
    has_beam2 = "preds_beam_2" in df.columns
    if has_beam2:
        beam2_seqs = [clean_sequence(s) for s in df["preds_beam_2"].tolist()]
    else:
        beam2_seqs = [""] * len(df)

    # ----- Missingness indicators -----
    is_missing_prosit: list[bool] = []
    is_missing_chimeric: list[bool] = []
    for i in range(len(df)):
        top1_invalid = _is_prosit_invalid(top1_seqs[i], charges_col[i])
        is_missing_prosit.append(top1_invalid)

        # Chimeric is missing if: Prosit invalid for beam-2, OR no distinct beam-2
        if top1_invalid:
            is_missing_chimeric.append(True)
        elif not has_beam2 or beam2_seqs[i] == "" or beam2_seqs[i] == top1_seqs[i]:
            is_missing_chimeric.append(True)
        else:
            beam2_invalid = _is_prosit_invalid(beam2_seqs[i], charges_col[i])
            is_missing_chimeric.append(beam2_invalid)

    # ----- Predict MS2 for top-1 -----
    logger.info(f"Predicting MS2 spectra for top-1 ({model})...")
    top1_ms2 = predict_ms2_koina(
        top1_seqs,
        charges_col,
        model=model,
        collision_energy=collision_energy,
        batch_size=batch_size,
        koina_url=koina_url,
    )

    # ----- Predict MS2 for beam-2 (chimeric) -----
    logger.info(f"Predicting MS2 spectra for beam-2 ({model})...")
    beam2_ms2 = predict_ms2_koina(
        beam2_seqs,
        charges_col,
        model=model,
        collision_energy=collision_energy,
        batch_size=batch_size,
        koina_url=koina_url,
    )

    # ----- Compute spectral features for both -----
    logger.info("Computing spectral features (top-1 + chimeric)...")

    ion_matches_list: list[float] = []
    ion_match_intensity_list: list[float] = []
    spectral_angle_list: list[float] = []
    chimeric_ion_matches_list: list[float] = []
    chimeric_ion_match_intensity_list: list[float] = []

    with h5py.File(hdf_path, "r") as hdf_file:
        precursor_df = hdf_file["library"]["precursor_df"]
        fragment_df = hdf_file["library"]["fragment_df"]

        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
        ) as progress:
            task = progress.add_task("Matching spectra", total=len(df))

            for i in range(len(df)):
                progress.advance(task)
                try:
                    spec_idx = int(spec_indices[i])
                    if spec_idx >= n_spectra_hdf:
                        raise ValueError(f"spec_idx {spec_idx} >= {n_spectra_hdf}")

                    start = int(precursor_df["flat_frag_start_idx"][spec_idx])
                    stop = int(precursor_df["flat_frag_stop_idx"][spec_idx])
                    exp_mz = np.array(fragment_df["mz"][start:stop])
                    exp_int = np.array(fragment_df["intensity"][start:stop])

                    # Top-1 features
                    pred_mz_t1, pred_int_t1 = top1_ms2[i]
                    if len(exp_mz) > 0 and len(pred_mz_t1) > 0:
                        rate, _, int_frac, sa = compute_spectral_features(
                            pred_mz_t1, pred_int_t1, exp_mz, exp_int, tolerance
                        )
                        ion_matches_list.append(rate)
                        ion_match_intensity_list.append(int_frac)
                        spectral_angle_list.append(sa)
                    else:
                        ion_matches_list.append(0.0)
                        ion_match_intensity_list.append(0.0)
                        spectral_angle_list.append(0.0)

                    # Chimeric (beam-2) features
                    pred_mz_b2, pred_int_b2 = beam2_ms2[i]
                    if len(exp_mz) > 0 and len(pred_mz_b2) > 0:
                        c_rate, _, c_int_frac, _ = compute_spectral_features(
                            pred_mz_b2, pred_int_b2, exp_mz, exp_int, tolerance
                        )
                        chimeric_ion_matches_list.append(c_rate)
                        chimeric_ion_match_intensity_list.append(c_int_frac)
                    else:
                        chimeric_ion_matches_list.append(0.0)
                        chimeric_ion_match_intensity_list.append(0.0)

                except Exception as e:
                    logger.debug(f"Failed to process spectrum {spec_indices[i]}: {e}")
                    ion_matches_list.append(0.0)
                    ion_match_intensity_list.append(0.0)
                    spectral_angle_list.append(0.0)
                    chimeric_ion_matches_list.append(0.0)
                    chimeric_ion_match_intensity_list.append(0.0)

    # ----- Attach columns -----
    df["ion_match_rate"] = ion_matches_list
    df["intensity_fraction"] = ion_match_intensity_list
    df["spectral_angle"] = spectral_angle_list
    df["is_missing_spectral"] = is_missing_prosit
    df["chimeric_ion_match_rate"] = chimeric_ion_matches_list
    df["chimeric_intensity_fraction"] = chimeric_ion_match_intensity_list
    df["is_missing_chimeric"] = is_missing_chimeric

    # ----- Save -----
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"scored_file_{file_idx}.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df)} scored predictions to {output_path}")

    valid_angles = [a for a in spectral_angle_list if a > 0]
    console.print(f"\n[green]File {file_idx} complete[/green]")
    console.print(f"  Predictions: {len(df)}")
    console.print(f"  Valid spectral angles: {len(valid_angles)} ({100 * len(valid_angles) / max(len(df), 1):.1f}%)")
    if valid_angles:
        console.print(f"  Mean spectral angle: {np.mean(valid_angles):.4f}")
        console.print(f"  Mean ion match rate: {np.mean(ion_matches_list):.4f}")


@app.command()
def merge(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    denovo_model: Annotated[
        str, typer.Option("--denovo-model", help="De novo model: alphanovo or instanovo")
    ] = "alphanovo",
    output_dir: Annotated[
        Path | None, typer.Option("--output-dir", "-o", help="Directory with scored_file_*.csv")
    ] = None,
) -> None:
    """Merge all per-file scored CSVs into ``all_scored.csv``."""
    if output_dir is None:
        output_dir = dataset_paths(dataset).root / f"prosit_scored_{denovo_model}"
    files = sorted(output_dir.glob("scored_file_*.csv"))
    if not files:
        logger.error(f"No scored files found in {output_dir}")
        raise typer.Exit(1)

    logger.info(f"Merging {len(files)} files from {output_dir}...")
    dfs = [pd.read_csv(f) for f in files]
    merged = pd.concat(dfs, ignore_index=True)

    output_path = output_dir / "all_scored.csv"
    merged.to_csv(output_path, index=False)

    console.print(f"[green]Merged {len(merged):,} predictions to {output_path}[/green]")
    valid_angles = merged[merged["spectral_angle"] > 0]
    console.print(
        f"  Valid spectral angles: {len(valid_angles):,} ({100 * len(valid_angles) / max(len(merged), 1):.1f}%)"
    )
    if len(valid_angles) > 0:
        console.print(f"  Mean spectral angle: {valid_angles['spectral_angle'].mean():.4f}")


if __name__ == "__main__":
    app()
