#!/usr/bin/env python3
"""iRT prediction and error computation — predictor-agnostic.

Supports both Prosit and PTCM as the RT predictor backend:

**Prosit mode** (default):
1. Call ``Prosit_2019_irt`` via Koina for each sequence to get predicted iRT.
2. Train an ``MLPRegressor`` on the top 10 % most confident predictions,
   mapping observed retention time to Prosit iRT.
3. For all rows compute ``irt_error = |mlp.predict(observed_RT) - predicted_iRT|``.

**PTCM mode**:
1. Read ``predicted_rt`` column from the scored CSV (written by ``score_ptcm.py``).
2. Same MLP training and error computation as Prosit mode.

Usage
-----
::

    # Prosit backend
    uv run python experiments/new_benchmark/03_calibration/winnow_prosit/score_irt.py \
        process --predictor prosit --scored-csv data/monodelphis/prosit_scored_alphanovo/all_scored.csv

    # PTCM backend
    uv run python experiments/new_benchmark/03_calibration/winnow_prosit/score_irt.py \
        process --predictor ptcm --scored-csv data/monodelphis/ptcm_scored_alphanovo/all_scored.csv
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

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))
from common import (
    VALID_AA,
    clean_sequence,
    dataset_paths,
    get_sorted_hdf_files,
)

console = Console()
app = typer.Typer()

# Koina defaults
DEFAULT_KOINA_URL = "http://localhost:8503/v2/models"
IRT_MODEL = "Prosit_2019_irt"

# Prosit validity constraints (same as score_prosit.py)
MIN_SEQ_LEN = 7
MAX_SEQ_LEN = 30
MAX_CHARGE = 6


# ---------------------------------------------------------------------------
# Koina iRT prediction
# ---------------------------------------------------------------------------


def predict_irt_koina(
    sequences: list[str],
    charges: list[int],
    koina_url: str = DEFAULT_KOINA_URL,
    batch_size: int = 500,
    timeout: int = 60,
) -> np.ndarray:
    """Predict indexed retention times (iRT) using ``Prosit_2019_irt`` via Koina.

    Parameters
    ----------
    sequences : list[str]
        Clean amino-acid-only sequences.
    charges : list[int]
        Precursor charges.
    koina_url : str
        Base URL for the Koina server.
    batch_size : int
        Number of sequences per API call.
    timeout : int
        Request timeout in seconds.

    Returns
    -------
    np.ndarray
        Predicted iRT values. ``np.nan`` for sequences that could not be
        predicted.
    """
    irt_values = np.full(len(sequences), np.nan)

    valid_indices: list[int] = []
    valid_seqs: list[str] = []
    valid_charges: list[int] = []

    for i, (seq, charge) in enumerate(zip(sequences, charges, strict=False)):
        if MIN_SEQ_LEN <= len(seq) <= MAX_SEQ_LEN and charge <= MAX_CHARGE and all(c in VALID_AA for c in seq):
            valid_indices.append(i)
            valid_seqs.append(seq)
            valid_charges.append(charge)

    logger.info(f"  Valid sequences for iRT: {len(valid_seqs)} / {len(sequences)}")
    if not valid_seqs:
        return irt_values

    url = f"{koina_url}/{IRT_MODEL}/infer"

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
            {
                "name": "collision_energies",
                "shape": [len(batch_seqs), 1],
                "datatype": "FP32",
                "data": [25.0] * len(batch_seqs),
            },
        ]
        payload = {"inputs": inputs}

        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            if resp.ok:
                result = resp.json()
                for output in result["outputs"]:
                    if output["name"] == "irt":
                        irt_data = np.array(output["data"]).reshape(output["shape"])
                        for j, orig_idx in enumerate(batch_indices):
                            val = float(irt_data[j].item() if irt_data[j].ndim == 0 else irt_data[j][0])
                            if np.isfinite(val):
                                irt_values[orig_idx] = val
            else:
                logger.warning(f"Koina iRT error (batch {batch_start}): {resp.text[:200]}")
        except Exception as e:
            logger.warning(f"Koina iRT request failed (batch {batch_start}): {e}")

    n_valid = int(np.isfinite(irt_values).sum())
    logger.info(f"  Obtained iRT for {n_valid} / {len(sequences)} sequences")
    return irt_values


# ---------------------------------------------------------------------------
# Retention-time extraction from HDF
# ---------------------------------------------------------------------------


def _load_retention_times(hdf_dir: Path) -> dict[str, np.ndarray]:
    """Load retention times from HDF files, keyed by raw file stem.

    Parameters
    ----------
    hdf_dir : Path
        Directory containing experimental HDF files.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from HDF stem to array of retention times (one per spectrum).
        Empty dict if no RT data is available.
    """
    rt_map: dict[str, np.ndarray] = {}
    for hdf_path in get_sorted_hdf_files(hdf_dir):
        try:
            with h5py.File(hdf_path, "r") as f:
                prec = f["library"]["precursor_df"]
                if "rt" in prec:
                    rt_map[hdf_path.stem] = np.array(prec["rt"])
                elif "retention_time" in prec:
                    rt_map[hdf_path.stem] = np.array(prec["retention_time"])
        except Exception as e:
            logger.warning(f"Could not read RT from {hdf_path.name}: {e}")
    return rt_map


def _resolve_observed_rt(
    df: pd.DataFrame,
    hdf_dir: Path,
) -> np.ndarray:
    """Resolve observed retention times for every row in *df*.

    Parameters
    ----------
    df : pd.DataFrame
        Scored DataFrame (must have ``spectrum_id`` or ``spec_idx`` column).
    hdf_dir : Path
        Directory with experimental HDF files.

    Returns
    -------
    np.ndarray
        Observed RT values. ``np.nan`` when unavailable.
    """
    rt_map = _load_retention_times(hdf_dir)
    if not rt_map:
        logger.warning("No retention-time data found in HDF files")
        return np.full(len(df), np.nan)

    # Build a lookup: (raw_stem, scan_idx) -> RT
    hdf_files = get_sorted_hdf_files(hdf_dir)
    stem_to_rt = {p.stem: rt_map.get(p.stem) for p in hdf_files}
    stem_list = [p.stem for p in hdf_files]

    obs_rt = np.full(len(df), np.nan)

    if "spectrum_id" in df.columns:
        sids = df["spectrum_id"].astype(str).values
        # Vectorize the split: extract raw_name and scan_idx
        for i, sid in enumerate(sids):
            parts = sid.rsplit(":", 1)
            if len(parts) == 2:
                raw_name = parts[0].replace(".mzML", "")
                scan_idx = int(parts[1])
                rt_arr = stem_to_rt.get(raw_name)
                if rt_arr is not None and scan_idx < len(rt_arr):
                    obs_rt[i] = rt_arr[scan_idx]
    elif "spec_idx" in df.columns:
        # Fall back: assume a single HDF or enumerate by file index
        if len(hdf_files) == 1:
            rt_arr = rt_map.get(stem_list[0])
            if rt_arr is not None:
                indices = df["spec_idx"].values.astype(int)
                valid = indices < len(rt_arr)
                obs_rt[valid] = rt_arr[indices[valid]]

    n_valid = int(np.isfinite(obs_rt).sum())
    logger.info(f"Resolved observed RT for {n_valid} / {len(df)} rows")
    return obs_rt


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _get_predicted_rt_from_csv(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Read predicted RT values from the scored CSV (PTCM path).

    Parameters
    ----------
    df : pd.DataFrame
        Scored DataFrame with a ``predicted_rt`` column.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (predicted_rt, missing_mask) — predicted RT values and a boolean mask
        indicating which rows have no predicted RT.
    """
    if "predicted_rt" not in df.columns:
        logger.warning("Column 'predicted_rt' not found in scored CSV")
        return np.full(len(df), np.nan), np.ones(len(df), dtype=bool)

    predicted_rt = df["predicted_rt"].values.astype(float)
    missing = ~np.isfinite(predicted_rt)
    n_valid = int((~missing).sum())
    logger.info(f"  Read predicted_rt from CSV: {n_valid} / {len(df)} valid")
    return predicted_rt, missing


@app.command()
def process(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    predictor: Annotated[
        str, typer.Option("--predictor", "-p", help="RT predictor backend: prosit or ptcm")
    ] = "prosit",
    denovo_model: Annotated[
        str, typer.Option("--denovo-model", help="De novo model: alphanovo or instanovo")
    ] = "alphanovo",
    scored_csv: Annotated[
        Path | None,
        typer.Option("--scored-csv", "-s", help="Merged scored CSV"),
    ] = None,
    hdf_dir: Annotated[Path | None, typer.Option("--hdf-dir", "-h", help="Experimental HDF directory")] = None,
    koina_url: Annotated[str, typer.Option("--koina-url", help="Koina server URL")] = DEFAULT_KOINA_URL,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", help="Koina batch size")] = 500,
    output_csv: Annotated[
        Path | None, typer.Option("--output-csv", "-o", help="Output CSV (default: overwrite input)")
    ] = None,
) -> None:
    """Add ``irt_error`` and ``is_missing_irt`` columns to the scored CSV."""
    if predictor not in ("prosit", "ptcm"):
        console.print(f"[red]Unknown predictor: {predictor}. Use 'prosit' or 'ptcm'.[/red]")
        raise typer.Exit(1)

    paths = dataset_paths(dataset)
    if scored_csv is None:
        if predictor == "prosit":
            scored_csv = paths.root / f"prosit_scored_{denovo_model}" / "all_scored.csv"
        else:
            scored_csv = paths.root / f"ptcm_scored_{denovo_model}" / "all_scored.csv"
    if hdf_dir is None:
        hdf_dir = paths.hdf

    console.print(f"\n[bold cyan]iRT Scoring ({predictor})[/bold cyan]")
    console.print(f"  Predictor: {predictor}")
    console.print(f"  Input: {scored_csv}")
    console.print(f"  HDF dir: {hdf_dir}")
    if predictor == "prosit":
        console.print(f"  Koina URL: {koina_url}")
    console.print()

    if not scored_csv.exists():
        logger.error(f"Scored CSV not found: {scored_csv}")
        raise typer.Exit(1)

    df = pd.read_csv(scored_csv)
    logger.info(f"Loaded {len(df):,} rows")

    # ----- Get predicted RT values (predictor-specific) -----
    if predictor == "prosit":
        # Resolve sequences and charges for Koina
        seq_col = "preds" if "preds" in df.columns else "peptide_prediction_detokenized_unmodified"
        sequences = [clean_sequence(s) for s in df[seq_col].tolist()]

        charge_col = "precursor_charge" if "precursor_charge" in df.columns else "prec_charge"
        charges = df[charge_col].astype(int).tolist()

        # Prosit missingness
        if "is_missing_spectral" in df.columns:
            predictor_missing = df["is_missing_spectral"].astype(bool).values
        elif "is_missing_prosit_features" in df.columns:
            predictor_missing = df["is_missing_prosit_features"].astype(bool).values
        else:
            predictor_missing = np.array(
                [
                    len(s) > MAX_SEQ_LEN
                    or len(s) < MIN_SEQ_LEN
                    or c > MAX_CHARGE
                    or not all(ch in VALID_AA for ch in s)
                    for s, c in zip(sequences, charges, strict=False)
                ]
            )

        logger.info("Predicting iRT values via Koina...")
        predicted_rt = predict_irt_koina(sequences, charges, koina_url=koina_url, batch_size=batch_size)
    else:
        # PTCM: read predicted_rt from the scored CSV
        predicted_rt, predictor_missing = _get_predicted_rt_from_csv(df)

    # ----- Load observed retention times -----
    logger.info("Loading observed retention times from HDF files...")
    observed_rt = _resolve_observed_rt(df, hdf_dir)

    has_rt = np.isfinite(observed_rt).any()
    if not has_rt:
        logger.warning("No retention-time data found; all rows get is_missing_irt=True and irt_error=0.0")
        df["irt_error"] = 0.0
        df["is_missing_irt"] = True
    else:
        # ----- Train MLP on top-10% most confident -----
        from sklearn.neural_network import MLPRegressor

        confidence_col = "confidence" if "confidence" in df.columns else "score"
        confidences = df[confidence_col].values

        # Rows eligible for training: have both observed RT and predicted RT
        trainable = np.isfinite(observed_rt) & np.isfinite(predicted_rt) & ~predictor_missing
        n_trainable = int(trainable.sum())
        logger.info(f"Trainable rows (valid RT + valid predicted RT): {n_trainable:,}")

        if n_trainable < 10:
            logger.warning("Too few trainable rows; all rows get is_missing_irt=True and irt_error=0.0")
            df["irt_error"] = 0.0
            df["is_missing_irt"] = True
        else:
            # Select top 10% by confidence among trainable rows
            trainable_idx = np.where(trainable)[0]
            trainable_conf = confidences[trainable_idx]
            top10_threshold = np.percentile(trainable_conf, 90)
            top10_mask = trainable_conf >= top10_threshold
            top10_idx = trainable_idx[top10_mask]
            logger.info(f"Training MLP on top 10%: {len(top10_idx):,} rows (confidence >= {top10_threshold:.4f})")

            X_train = observed_rt[top10_idx].reshape(-1, 1)
            y_train = predicted_rt[top10_idx]

            mlp = MLPRegressor(
                hidden_layer_sizes=(10,),
                learning_rate_init=0.001,
                max_iter=200,
                random_state=42,
            )
            mlp.fit(X_train, y_train)
            logger.info("MLP regressor trained")

            # ----- Compute iRT error for all rows -----
            irt_error = np.zeros(len(df))
            is_missing_irt = np.ones(len(df), dtype=bool)

            # Rows where we can compute error: have observed RT, valid predicted RT
            can_compute = np.isfinite(observed_rt) & np.isfinite(predicted_rt) & ~predictor_missing
            can_idx = np.where(can_compute)[0]

            if len(can_idx) > 0:
                mapped_irt = mlp.predict(observed_rt[can_idx].reshape(-1, 1))
                irt_error[can_idx] = np.abs(mapped_irt - predicted_rt[can_idx])
                is_missing_irt[can_idx] = False

            df["irt_error"] = irt_error
            df["is_missing_irt"] = is_missing_irt

    # ----- Save -----
    if output_csv is None:
        output_csv = scored_csv
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    n_missing = df["is_missing_irt"].sum()
    console.print(f"\n[green]iRT scoring complete ({predictor})[/green]")
    console.print(f"  Rows: {len(df):,}")
    console.print(f"  Missing iRT error: {n_missing:,} ({100 * n_missing / max(len(df), 1):.1f}%)")
    if not df["is_missing_irt"].all():
        valid_err = df.loc[~df["is_missing_irt"], "irt_error"]
        console.print(f"  Mean iRT error: {valid_err.mean():.4f}")
        console.print(f"  Median iRT error: {valid_err.median():.4f}")
    console.print(f"  Output: {output_csv}")


if __name__ == "__main__":
    app()
