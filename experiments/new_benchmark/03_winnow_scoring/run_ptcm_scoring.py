#!/usr/bin/env python3
"""PeptDeepPTCM spectrum prediction and spectral scoring.

Three subcommands run in different environments:
  - predict: Runs in PeptDeepPTCM venv (requires peptdeepptcm, torch, GPU)
  - score:   Runs in benchmark venv (requires alphabase, numpy, h5py)
  - merge:   Runs in benchmark venv (requires pandas)

Usage:
    # Step 1: Predict spectra (PTCM venv, GPU)
    python run_ptcm_scoring.py predict \
        --input-hdf data/monodelphis/ptcm_input/ptcm_input_0.hdf \
        --output-dir data/monodelphis/ptcm_predicted \
        --context-path contexts_PTCM598.json \
        --model-dir /path/to/PTCM_631 \
        --file-idx 0

    # Step 2: Score against experimental spectra (benchmark venv, CPU)
    uv run python 03_winnow_scoring/run_ptcm_scoring.py score \
        --predicted-dir data/monodelphis/ptcm_predicted \
        --predictions-dir data/monodelphis/predictions_winnow \
        --hdf-dir data/monodelphis/hdf \
        --input-dir data/monodelphis/ptcm_input \
        --output-dir data/monodelphis/ptcm_alphanovo \
        --file-idx 0

    # Step 3: Merge scored files (benchmark venv, CPU)
    uv run python 03_winnow_scoring/run_ptcm_scoring.py merge \
        --output-dir data/monodelphis/ptcm_alphanovo
"""

from __future__ import annotations

import bisect
import re
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger
from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

console = Console()
app = typer.Typer()

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

# All 24 fragment types supported by PTCM_631
CHARGED_FRAG_TYPES = [
    "a_z1",
    "a_z2",
    "b_z1",
    "b_z2",
    "c_z1",
    "c_z2",
    "x_z1",
    "x_z2",
    "y_z1",
    "y_z2",
    "z_z1",
    "z_z2",
    "b_H2O_z1",
    "b_H2O_z2",
    "b_NH3_z1",
    "b_NH3_z2",
    "c_lossH_z1",
    "c_lossH_z2",
    "y_H2O_z1",
    "y_H2O_z2",
    "y_NH3_z1",
    "y_NH3_z2",
    "z_addH_z1",
    "z_addH_z2",
]


def get_sorted_hdf_files(hdf_dir: Path) -> list[Path]:
    """Get sorted list of HDF files."""
    return sorted(hdf_dir.glob("*.hdf"))


def clean_sequence(seq: str) -> str:
    """Clean peptide sequence - remove PTMs, keep only amino acids."""
    if pd.isna(seq):
        return ""
    seq = re.sub(r"\[UNIMOD:\d+\]", "", str(seq))
    return "".join(c.upper() for c in seq if c.upper() in VALID_AA)


def load_spectrum_from_hdf(
    hdf_path: Path,
    spec_idx: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Load spectrum data from HDF file."""
    import h5py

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
        Fraction of predicted peaks that matched experimental peaks.
    n_matched : int
        Number of matched peaks.
    intensity_fraction : float
        Fraction of experimental intensity covered by matches.
    spectral_angle : float
        Cosine similarity between matched peak intensities (0-1).
    """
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
def predict(
    input_hdf: Annotated[Path, typer.Option("--input-hdf", "-i", help="Input alphabase HDF from convert step")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory for predicted speclib")],
    context_path: Annotated[Path, typer.Option("--context-path", "-c", help="Path to context JSON")],
    model_dir: Annotated[Path, typer.Option("--model-dir", "-m", help="Path to PTCM model directory (e.g. PTCM_631)")],
    file_idx: Annotated[int, typer.Option("--file-idx", "-f", help="File index (for output naming)")],
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", help="Prediction batch size")] = 10000,
):
    """Run PeptDeepPTCM spectrum prediction. Requires PTCM venv with GPU."""
    # Lazy imports - only available in PTCM venv
    from peptdeepptcm.core.model_manager import ModelManager, ModelManagerConfig
    from peptdeepptcm.datasets.prediction_dataset import PredictionDatasetConfig
    from peptdeepptcm.utils.cfg import get_pretrained_model_config_from_dir

    console.print(f"\n[bold cyan]PeptDeepPTCM Prediction[/bold cyan]")
    console.print(f"  Input: {input_hdf}")
    console.print(f"  Model: {model_dir}")
    console.print(f"  Context: {context_path}")
    console.print(f"  File index: {file_idx}")

    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"predicted_{file_idx}.hdf"

    model_mgr_config = ModelManagerConfig(
        pretrained_downstream_model=get_pretrained_model_config_from_dir(str(model_dir / "ContextDownstream")),
        dataset_config=PredictionDatasetConfig(
            feat_extractor="BertaFeatureExtractor",
            indicator_columns=[
                "metadata_project_name",
                "metadata_partition_name",
                "metadata_raw_name",
            ],
            drop_unsupported=True,
        ),
        library_path=str(input_hdf),
        context_source_path=str(context_path),
        requested_properties=["rt_norm", "ms2"],
        requested_charged_fragment_types=CHARGED_FRAG_TYPES,
        prediction_batch_size=batch_size,
    )

    model_mgr = ModelManager(model_mgr_config)

    # Replicate ModelManager.run() logic to strip indicator columns before save
    from alphabase.spectral_library.base import SpecLibBase
    from peptdeepptcm.datasets.context import Context
    from peptdeepptcm.datasets.prediction_aggregator import PredictionAggregator
    from peptdeepptcm.datasets.prediction_dataset import PredictionDataset

    speclib = SpecLibBase()
    speclib.load_hdf(str(input_hdf))

    context = Context()
    context.load(str(context_path))

    dataset = PredictionDataset(model_mgr_config.dataset_config, speclib.precursor_df, context)
    aggregator = PredictionAggregator(dataset.precursor_df)
    aggregator.reset()
    model_mgr.predict(dataset, aggregator)

    out_speclib = aggregator.predicted_spectral_library

    # Save with h5py directly to avoid alphabase string serialization issues
    import h5py

    precursor_df = out_speclib.precursor_df
    frag_int_df = out_speclib._fragment_intensity_df

    with h5py.File(str(save_path), "w") as f:
        lib = f.create_group("library")
        prec_grp = lib.create_group("precursor_df")
        for col in precursor_df.columns:
            if col.startswith("metadata_"):
                continue
            data = precursor_df[col].values
            try:
                prec_grp.create_dataset(col, data=data, compression="lzf")
            except TypeError:
                str_data = [str(x) for x in data]
                prec_grp.create_dataset(col, data=str_data, dtype=h5py.string_dtype())

        frag_grp = lib.create_group("fragment_intensity_df")
        for col in frag_int_df.columns:
            frag_grp.create_dataset(col, data=frag_int_df[col].values, compression="lzf")

    logger.info(f"Saved {len(precursor_df)} precursors, {len(frag_int_df)} fragment rows")

    logger.info(f"Prediction complete. Output in {save_path}")
    console.print(f"[green]Predicted spectra saved to {save_path}[/green]")


@app.command()
def score(
    predicted_dir: Annotated[Path, typer.Option("--predicted-dir", help="Directory with predicted speclib HDFs")],
    predictions_dir: Annotated[Path, typer.Option("--predictions-dir", "-p", help="Original predictions directory")],
    hdf_dir: Annotated[Path, typer.Option("--hdf-dir", "-h", help="Experimental HDF files directory")],
    input_dir: Annotated[Path, typer.Option("--input-dir", help="PTCM input directory (for valid masks)")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory for scored CSVs")],
    file_idx: Annotated[int, typer.Option("--file-idx", "-f", help="File index to score")],
    tolerance: Annotated[float, typer.Option("--tolerance", "-t", help="m/z matching tolerance")] = 0.02,
):
    """Score predicted spectra against experimental. Runs in benchmark venv."""
    import h5py
    from alphabase.peptide.fragment import create_fragment_mz_dataframe

    console.print(f"\n[bold cyan]PeptDeepPTCM Spectral Scoring[/bold cyan]")
    console.print(f"  File index: {file_idx}")

    # Load experimental HDF info
    hdf_files = get_sorted_hdf_files(hdf_dir)
    if file_idx >= len(hdf_files):
        logger.error(f"File index {file_idx} out of range")
        sys.exit(1)

    hdf_path = hdf_files[file_idx]
    raw_name = hdf_path.stem
    logger.info(f"Experimental HDF: {hdf_path.name}")

    with h5py.File(hdf_path, "r") as f:
        n_spectra_hdf = len(f["library"]["precursor_df"]["precursor_mz"])
    logger.info(f"HDF contains {n_spectra_hdf} spectra")

    # Load original predictions (for score and spec_idx)
    pred_path = predictions_dir / f"predictions_file_{file_idx}.csv"
    if not pred_path.exists():
        pred_path = predictions_dir / f"{raw_name}_winnow.csv"
    if not pred_path.exists():
        pred_path = predictions_dir / f"{raw_name}_predictions.csv"
    if not pred_path.exists():
        logger.error(f"No prediction file found for file {file_idx}")
        sys.exit(1)

    predictions_df = pd.read_csv(pred_path)
    logger.info(f"Loaded {len(predictions_df)} predictions")

    # Get scores
    if "score" in predictions_df.columns:
        scores = predictions_df["score"].values
    elif "confidence" in predictions_df.columns:
        scores = predictions_df["confidence"].values
    else:
        scores = predictions_df["log_probs"].values

    # Get spec indices
    if "spec_idx" in predictions_df.columns:
        spec_indices = predictions_df["spec_idx"].values
    elif "spectrum_id" in predictions_df.columns:
        spec_indices = (
            predictions_df["spectrum_id"]
            .apply(lambda x: int(str(x).split(":")[-1]) if ":" in str(x) else int(x))
            .values
        )
    else:
        spec_indices = predictions_df["prediction_id"].values

    # Load valid mask from convert step
    mask_path = input_dir / f"valid_mask_{file_idx}.npy"
    if mask_path.exists():
        valid_mask = np.load(mask_path)
    else:
        logger.warning("No valid mask found, assuming all sequences valid")
        valid_mask = np.ones(len(predictions_df), dtype=bool)

    # Load predicted speclib
    predicted_hdf_path = predicted_dir / f"predicted_{file_idx}.hdf"
    if not predicted_hdf_path.exists():
        logger.error(f"No predicted HDF found at {predicted_hdf_path}")
        sys.exit(1)
    logger.info(f"Predicted speclib: {predicted_hdf_path.name}")

    # Load predicted precursor_df and fragment_intensity_df
    with h5py.File(predicted_hdf_path, "r") as f:
        pred_lib = f["library"]
        pred_precursor_cols = list(pred_lib["precursor_df"].keys())
        logger.info(f"Predicted precursor columns: {pred_precursor_cols}")

        # Read precursor info
        pred_sequences = np.array(pred_lib["precursor_df"]["sequence"]).astype(str)
        pred_mods = np.array(pred_lib["precursor_df"]["mods"]).astype(str)
        pred_mod_sites = np.array(pred_lib["precursor_df"]["mod_sites"]).astype(str)
        pred_charges = np.array(pred_lib["precursor_df"]["charge"])
        pred_nAA = np.array(pred_lib["precursor_df"]["nAA"])
        pred_frag_start = np.array(pred_lib["precursor_df"]["frag_start_idx"])
        pred_frag_stop = np.array(pred_lib["precursor_df"]["frag_stop_idx"])

        # Read fragment intensities
        frag_int_cols = list(pred_lib["fragment_intensity_df"].keys())
        logger.info(f"Fragment intensity columns ({len(frag_int_cols)}): {frag_int_cols[:6]}...")

        frag_intensity_data = {}
        for col in frag_int_cols:
            frag_intensity_data[col] = np.array(pred_lib["fragment_intensity_df"][col])

    n_predicted = len(pred_sequences)
    logger.info(f"Predicted {n_predicted} spectra")

    # Build precursor_df for fragment m/z calculation
    pred_precursor_df = pd.DataFrame(
        {
            "sequence": pred_sequences,
            "mods": pred_mods,
            "mod_sites": pred_mod_sites,
            "charge": pred_charges,
            "nAA": pred_nAA,
            "frag_start_idx": pred_frag_start,
            "frag_stop_idx": pred_frag_stop,
        }
    )

    # Compute theoretical fragment m/z using alphabase
    logger.info("Computing theoretical fragment m/z values...")
    fragment_mz_df = create_fragment_mz_dataframe(
        pred_precursor_df,
        frag_int_cols,
        batch_size=500000,
    )
    logger.info(f"Fragment m/z shape: {fragment_mz_df.shape}")

    # Compute spectral features for each predicted spectrum
    logger.info("Computing spectral features...")

    # Initialize default values for all predictions (including invalid ones)
    all_ion_matches = np.zeros(len(predictions_df))
    all_n_matched = np.zeros(len(predictions_df), dtype=int)
    all_intensity_fracs = np.zeros(len(predictions_df))
    all_spectral_angles = np.zeros(len(predictions_df))

    # Map valid predictions back to original indices
    valid_indices = np.where(valid_mask)[0]

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
    ) as progress:
        task = progress.add_task("Scoring spectra", total=n_predicted)

        for pred_i in range(n_predicted):
            progress.advance(task)

            # Get the original index for this predicted spectrum
            if pred_i >= len(valid_indices):
                continue
            orig_idx = valid_indices[pred_i]

            try:
                spec_idx = int(spec_indices[orig_idx])
                if spec_idx >= n_spectra_hdf:
                    continue

                # Get predicted fragment m/z and intensities
                frag_start = int(pred_frag_start[pred_i])
                frag_stop = int(pred_frag_stop[pred_i])

                # Collect all non-zero predicted peaks
                pred_mz_list = []
                pred_int_list = []

                for col in frag_int_cols:
                    intensities = frag_intensity_data[col][frag_start:frag_stop]
                    mz_values = fragment_mz_df[col].values[frag_start:frag_stop]

                    for j in range(len(intensities)):
                        if intensities[j] > 1e-6 and mz_values[j] > 0:
                            pred_mz_list.append(float(mz_values[j]))
                            pred_int_list.append(float(intensities[j]))

                if not pred_mz_list:
                    continue

                pred_mz_arr = np.array(pred_mz_list)
                pred_int_arr = np.array(pred_int_list)

                # Normalize predicted intensities
                max_int = pred_int_arr.max()
                if max_int > 0:
                    pred_int_arr = pred_int_arr / max_int

                # Sort by m/z
                sort_idx = np.argsort(pred_mz_arr)
                pred_mz_arr = pred_mz_arr[sort_idx]
                pred_int_arr = pred_int_arr[sort_idx]

                # Load experimental spectrum
                exp_mz, exp_int, _, _ = load_spectrum_from_hdf(hdf_path, spec_idx)

                if len(exp_mz) > 0 and len(pred_mz_arr) > 0:
                    ion_match, n_match, int_frac, spec_angle = compute_spectral_features(
                        pred_mz_arr, pred_int_arr, exp_mz, exp_int, tolerance
                    )
                    all_ion_matches[orig_idx] = ion_match
                    all_n_matched[orig_idx] = n_match
                    all_intensity_fracs[orig_idx] = int_frac
                    all_spectral_angles[orig_idx] = spec_angle

            except Exception as e:
                logger.debug(f"Failed to score spectrum {orig_idx}: {e}")

    # Add features to predictions DataFrame
    predictions_df = predictions_df.copy()
    predictions_df["ptcm_ion_match_rate"] = all_ion_matches
    predictions_df["ptcm_n_matched_peaks"] = all_n_matched
    predictions_df["ptcm_intensity_fraction"] = all_intensity_fracs
    predictions_df["ptcm_spectral_angle"] = all_spectral_angles

    # Calibrated confidence
    predictions_df["calibrated_confidence"] = scores * (1 + all_spectral_angles) / 2

    # Save output
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"scored_file_{file_idx}.csv"
    predictions_df.to_csv(output_path, index=False)

    logger.info(f"Saved {len(predictions_df)} scored predictions to {output_path}")

    # Summary stats
    valid_angles = all_spectral_angles[all_spectral_angles > 0]
    console.print(f"\n[green]File {file_idx} complete[/green]")
    console.print(f"  Predictions: {len(predictions_df)}")
    console.print(
        f"  Valid spectral angles: {len(valid_angles)} ({100 * len(valid_angles) / len(predictions_df):.1f}%)"
    )
    if len(valid_angles) > 0:
        console.print(f"  Mean spectral angle: {np.mean(valid_angles):.4f}")
        console.print(f"  Mean ion match rate: {np.mean(all_ion_matches[all_ion_matches > 0]):.4f}")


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

    valid_angles = merged[merged["ptcm_spectral_angle"] > 0]
    console.print(f"  Valid spectral angles: {len(valid_angles)} ({100 * len(valid_angles) / len(merged):.1f}%)")
    if len(valid_angles) > 0:
        console.print(f"  Mean spectral angle: {valid_angles['ptcm_spectral_angle'].mean():.4f}")
        console.print(f"  Mean ion match rate: {valid_angles['ptcm_ion_match_rate'].mean():.4f}")


if __name__ == "__main__":
    app()
