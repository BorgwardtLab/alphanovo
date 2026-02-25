#!/usr/bin/env python3
"""PeptDeepPTCM spectrum prediction and spectral scoring.

Three subcommands run in different environments:

- ``predict``: Runs in PeptDeepPTCM venv (requires peptdeepptcm, torch, GPU).
- ``score``:   Runs in benchmark venv (requires alphabase, numpy, h5py).
- ``merge``:   Runs in benchmark venv (requires pandas).

Usage
-----
::

    # Step 1: Predict spectra (PTCM venv, GPU)
    python 03_calibration/winnow_ptcm/score_ptcm.py predict \
        --input-hdf data/monodelphis/ptcm_input/ptcm_input_0.hdf \
        --output-dir data/monodelphis/ptcm_predicted \
        --context-path contexts_PTCM598.json \
        --model-dir /path/to/PTCM_631 \
        --file-idx 0

    # Step 2: Score against experimental spectra (benchmark venv, CPU)
    uv run python 03_calibration/winnow_ptcm/score_ptcm.py score \
        --predicted-dir data/monodelphis/ptcm_predicted \
        --predictions-dir data/monodelphis/predictions_winnow \
        --hdf-dir data/monodelphis/hdf \
        --input-dir data/monodelphis/ptcm_input \
        --output-dir data/monodelphis/ptcm_alphanovo \
        --file-idx 0

    # Step 3: Merge scored files (benchmark venv, CPU)
    uv run python 03_calibration/winnow_ptcm/score_ptcm.py merge \
        --output-dir data/monodelphis/ptcm_alphanovo
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger
from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))
from common import (
    CHARGED_FRAG_TYPES,
    clean_sequence,
    compute_spectral_features,
    get_sorted_hdf_files,
)

console = Console()
app = typer.Typer()


@app.command()
def predict(
    input_hdf: Annotated[
        Path,
        typer.Option("--input-hdf", "-i", help="Input alphabase HDF from convert step"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for predicted speclib"),
    ],
    context_path: Annotated[Path, typer.Option("--context-path", "-c", help="Path to context JSON")],
    model_dir: Annotated[
        Path,
        typer.Option(
            "--model-dir",
            "-m",
            help="Path to PTCM model directory (e.g. PTCM_631)",
        ),
    ],
    file_idx: Annotated[
        int,
        typer.Option("--file-idx", "-f", help="File index (for output naming)"),
    ],
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", "-b", help="Prediction batch size"),
    ] = 10000,
    beam: Annotated[
        str,
        typer.Option("--beam", help="Beam identifier: top1 or beam2"),
    ] = "top1",
) -> None:
    """Run PeptDeepPTCM spectrum prediction.

    Requires the PTCM virtual environment with GPU support.
    """
    # Lazy imports -- only available in the PTCM venv
    from peptdeepptcm.core.model_manager import ModelManager, ModelManagerConfig
    from peptdeepptcm.datasets.prediction_dataset import PredictionDatasetConfig
    from peptdeepptcm.utils.cfg import get_pretrained_model_config_from_dir

    console.print(f"\n[bold cyan]PeptDeepPTCM Prediction[/bold cyan]")
    console.print(f"  Input: {input_hdf}")
    console.print(f"  Model: {model_dir}")
    console.print(f"  Context: {context_path}")
    console.print(f"  File index: {file_idx}")

    output_dir.mkdir(parents=True, exist_ok=True)
    beam_suffix = "_beam2" if beam == "beam2" else ""
    save_path = output_dir / f"predicted_{file_idx}{beam_suffix}.hdf"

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

    # Save with h5py directly to avoid alphabase string serialisation issues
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
    predicted_dir: Annotated[
        Path,
        typer.Option("--predicted-dir", help="Directory with predicted speclib HDFs"),
    ],
    predictions_dir: Annotated[
        Path,
        typer.Option("--predictions-dir", "-p", help="Original predictions directory"),
    ],
    hdf_dir: Annotated[
        Path,
        typer.Option("--hdf-dir", "-h", help="Experimental HDF files directory"),
    ],
    input_dir: Annotated[
        Path,
        typer.Option("--input-dir", help="PTCM input directory (for valid masks)"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for scored CSVs"),
    ],
    file_idx: Annotated[
        int,
        typer.Option("--file-idx", "-f", help="File index to score"),
    ],
    tolerance: Annotated[
        float,
        typer.Option("--tolerance", "-t", help="m/z matching tolerance"),
    ] = 0.02,
    include_chimeric: Annotated[
        bool,
        typer.Option("--include-chimeric", help="Also score beam-2 for chimeric features"),
    ] = False,
) -> None:
    """Score predicted spectra against experimental.

    Runs in the benchmark venv (CPU).
    """
    import h5py
    from alphabase.peptide.fragment import create_fragment_mz_dataframe

    console.print(f"\n[bold cyan]PeptDeepPTCM Spectral Scoring[/bold cyan]")
    console.print(f"  File index: {file_idx}")

    # Load experimental HDF info
    hdf_files = get_sorted_hdf_files(hdf_dir)
    if file_idx >= len(hdf_files):
        logger.error(f"File index {file_idx} out of range")
        raise typer.Exit(1)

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
        raise typer.Exit(1)

    predictions_df = pd.read_csv(pred_path)
    logger.info(f"Loaded {len(predictions_df)} predictions")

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
        raise typer.Exit(1)
    logger.info(f"Predicted speclib: {predicted_hdf_path.name}")

    # Load predicted precursor_df and fragment_intensity_df
    with h5py.File(predicted_hdf_path, "r") as f:
        pred_lib = f["library"]
        pred_precursor_cols = list(pred_lib["precursor_df"].keys())
        logger.info(f"Predicted precursor columns: {pred_precursor_cols}")

        pred_sequences = np.array(pred_lib["precursor_df"]["sequence"]).astype(str)
        pred_mods = np.array(pred_lib["precursor_df"]["mods"]).astype(str)
        pred_mod_sites = np.array(pred_lib["precursor_df"]["mod_sites"]).astype(str)
        pred_charges = np.array(pred_lib["precursor_df"]["charge"])
        pred_nAA = np.array(pred_lib["precursor_df"]["nAA"])
        pred_frag_start = np.array(pred_lib["precursor_df"]["frag_start_idx"])
        pred_frag_stop = np.array(pred_lib["precursor_df"]["frag_stop_idx"])

        # Extract predicted retention time if available
        pred_rt_norm = None
        if "rt_norm_pred" in pred_precursor_cols:
            pred_rt_norm = np.array(pred_lib["precursor_df"]["rt_norm_pred"])
            logger.info(f"Extracted rt_norm_pred: mean={pred_rt_norm.mean():.4f}")
        elif "rt_norm" in pred_precursor_cols:
            pred_rt_norm = np.array(pred_lib["precursor_df"]["rt_norm"])
            logger.info(f"Extracted rt_norm: mean={pred_rt_norm.mean():.4f}")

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

    all_ion_matches = np.zeros(len(predictions_df))
    all_n_matched = np.zeros(len(predictions_df), dtype=int)
    all_intensity_fracs = np.zeros(len(predictions_df))
    all_spectral_angles = np.zeros(len(predictions_df))

    valid_indices = np.where(valid_mask)[0]

    with h5py.File(hdf_path, "r") as exp_hdf:
        exp_precursor_df = exp_hdf["library"]["precursor_df"]
        exp_fragment_df = exp_hdf["library"]["fragment_df"]

        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
        ) as progress:
            task = progress.add_task("Scoring spectra", total=n_predicted)

            for pred_i in range(n_predicted):
                progress.advance(task)

                if pred_i >= len(valid_indices):
                    continue
                orig_idx = valid_indices[pred_i]

                try:
                    spec_idx = int(spec_indices[orig_idx])
                    if spec_idx >= n_spectra_hdf:
                        continue

                    frag_start = int(pred_frag_start[pred_i])
                    frag_stop = int(pred_frag_stop[pred_i])

                    pred_mz_list: list[float] = []
                    pred_int_list: list[float] = []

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

                    max_int = pred_int_arr.max()
                    if max_int > 0:
                        pred_int_arr = pred_int_arr / max_int

                    sort_idx = np.argsort(pred_mz_arr)
                    pred_mz_arr = pred_mz_arr[sort_idx]
                    pred_int_arr = pred_int_arr[sort_idx]

                    start = int(exp_precursor_df["flat_frag_start_idx"][spec_idx])
                    stop = int(exp_precursor_df["flat_frag_stop_idx"][spec_idx])
                    exp_mz = np.array(exp_fragment_df["mz"][start:stop])
                    exp_int = np.array(exp_fragment_df["intensity"][start:stop])

                    if len(exp_mz) > 0 and len(pred_mz_arr) > 0:
                        ion_match, n_match, int_frac, spec_angle = compute_spectral_features(
                            pred_mz_arr,
                            pred_int_arr,
                            exp_mz,
                            exp_int,
                            tolerance,
                        )
                        all_ion_matches[orig_idx] = ion_match
                        all_n_matched[orig_idx] = n_match
                        all_intensity_fracs[orig_idx] = int_frac
                        all_spectral_angles[orig_idx] = spec_angle

                except Exception as e:
                    logger.debug(f"Failed to score spectrum {orig_idx}: {e}")

    # Add features to predictions DataFrame
    predictions_df = predictions_df.copy()
    predictions_df["ion_match_rate"] = all_ion_matches
    predictions_df["n_matched_peaks"] = all_n_matched
    predictions_df["intensity_fraction"] = all_intensity_fracs
    predictions_df["spectral_angle"] = all_spectral_angles
    predictions_df["is_missing_spectral"] = ~valid_mask

    # Map predicted RT back to original indices
    if pred_rt_norm is not None:
        predicted_rt = np.full(len(predictions_df), np.nan)
        for pred_i in range(min(n_predicted, len(valid_indices))):
            orig_idx = valid_indices[pred_i]
            predicted_rt[orig_idx] = pred_rt_norm[pred_i]
        predictions_df["predicted_rt"] = predicted_rt
        logger.info(f"Mapped predicted_rt: {np.isfinite(predicted_rt).sum()} valid values")

    # ---- Chimeric (beam-2) scoring ----
    if include_chimeric:
        chimeric_ion_matches = np.zeros(len(predictions_df))
        chimeric_intensity_fracs = np.zeros(len(predictions_df))
        is_missing_chimeric = np.ones(len(predictions_df), dtype=bool)

        beam2_hdf_path = predicted_dir / f"predicted_{file_idx}_beam2.hdf"
        beam2_mask_path = input_dir / f"valid_mask_{file_idx}_beam2.npy"

        if beam2_hdf_path.exists() and beam2_mask_path.exists():
            beam2_mask = np.load(beam2_mask_path)
            beam2_valid_indices = np.where(beam2_mask)[0]

            with h5py.File(beam2_hdf_path, "r") as f:
                b2_lib = f["library"]
                b2_frag_start = np.array(b2_lib["precursor_df"]["frag_start_idx"])
                b2_frag_stop = np.array(b2_lib["precursor_df"]["frag_stop_idx"])
                b2_frag_int_cols = list(b2_lib["fragment_intensity_df"].keys())
                b2_frag_data = {col: np.array(b2_lib["fragment_intensity_df"][col]) for col in b2_frag_int_cols}
                b2_sequences = np.array(b2_lib["precursor_df"]["sequence"]).astype(str)
                b2_mods = np.array(b2_lib["precursor_df"]["mods"]).astype(str)
                b2_mod_sites = np.array(b2_lib["precursor_df"]["mod_sites"]).astype(str)
                b2_charges = np.array(b2_lib["precursor_df"]["charge"])
                b2_nAA = np.array(b2_lib["precursor_df"]["nAA"])

            n_beam2 = len(b2_sequences)
            logger.info(f"Loaded beam-2 predictions: {n_beam2}")

            # Build beam-2 fragment m/z
            b2_precursor_df = pd.DataFrame(
                {
                    "sequence": b2_sequences,
                    "mods": b2_mods,
                    "mod_sites": b2_mod_sites,
                    "charge": b2_charges,
                    "nAA": b2_nAA,
                    "frag_start_idx": b2_frag_start,
                    "frag_stop_idx": b2_frag_stop,
                }
            )
            b2_frag_mz_df = create_fragment_mz_dataframe(
                b2_precursor_df,
                b2_frag_int_cols,
                batch_size=500000,
            )

            logger.info("Scoring chimeric (beam-2) spectra...")
            with h5py.File(hdf_path, "r") as exp_hdf_b2:
                exp_prec_b2 = exp_hdf_b2["library"]["precursor_df"]
                exp_frag_b2 = exp_hdf_b2["library"]["fragment_df"]

                with Progress(
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TaskProgressColumn(),
                ) as progress:
                    task = progress.add_task("Chimeric scoring", total=n_beam2)

                    for b2_i in range(n_beam2):
                        progress.advance(task)
                        if b2_i >= len(beam2_valid_indices):
                            continue
                        orig_idx = beam2_valid_indices[b2_i]

                        try:
                            spec_idx = int(spec_indices[orig_idx])
                            if spec_idx >= n_spectra_hdf:
                                continue

                            fs = int(b2_frag_start[b2_i])
                            fe = int(b2_frag_stop[b2_i])

                            b2_mz_list: list[float] = []
                            b2_int_list: list[float] = []
                            for col in b2_frag_int_cols:
                                intensities = b2_frag_data[col][fs:fe]
                                mz_values = b2_frag_mz_df[col].values[fs:fe]
                                for j in range(len(intensities)):
                                    if intensities[j] > 1e-6 and mz_values[j] > 0:
                                        b2_mz_list.append(float(mz_values[j]))
                                        b2_int_list.append(float(intensities[j]))

                            if not b2_mz_list:
                                continue

                            b2_mz_arr = np.array(b2_mz_list)
                            b2_int_arr = np.array(b2_int_list)
                            max_int = b2_int_arr.max()
                            if max_int > 0:
                                b2_int_arr = b2_int_arr / max_int
                            sort_idx = np.argsort(b2_mz_arr)
                            b2_mz_arr = b2_mz_arr[sort_idx]
                            b2_int_arr = b2_int_arr[sort_idx]

                            start = int(exp_prec_b2["flat_frag_start_idx"][spec_idx])
                            stop = int(exp_prec_b2["flat_frag_stop_idx"][spec_idx])
                            exp_mz = np.array(exp_frag_b2["mz"][start:stop])
                            exp_int = np.array(exp_frag_b2["intensity"][start:stop])
                            if len(exp_mz) > 0 and len(b2_mz_arr) > 0:
                                c_rate, _, c_int_frac, _ = compute_spectral_features(
                                    b2_mz_arr,
                                    b2_int_arr,
                                    exp_mz,
                                    exp_int,
                                    tolerance,
                                )
                                chimeric_ion_matches[orig_idx] = c_rate
                                chimeric_intensity_fracs[orig_idx] = c_int_frac
                                is_missing_chimeric[orig_idx] = False
                        except Exception as e:
                            logger.debug(f"Failed chimeric scoring for {orig_idx}: {e}")

            n_chimeric_valid = (~is_missing_chimeric).sum()
            logger.info(
                f"Chimeric features: {n_chimeric_valid} valid ({100 * n_chimeric_valid / len(predictions_df):.1f}%)"
            )
        else:
            logger.warning(f"Beam-2 HDF or mask not found — chimeric features will be all zero")

        predictions_df["chimeric_ion_match_rate"] = chimeric_ion_matches
        predictions_df["chimeric_intensity_fraction"] = chimeric_intensity_fracs
        predictions_df["is_missing_chimeric"] = is_missing_chimeric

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
) -> None:
    """Merge all scored files into one CSV."""
    files = sorted(output_dir.glob("scored_file_*.csv"))
    if not files:
        logger.error("No scored files found")
        raise typer.Exit(1)

    logger.info(f"Merging {len(files)} files...")

    dfs = []
    for f in files:
        df = pd.read_csv(f)
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    output_path = output_dir / "all_scored.csv"
    merged.to_csv(output_path, index=False)

    console.print(f"[green]Merged {len(merged)} predictions to {output_path}[/green]")

    # Summary stats
    sa_col = "spectral_angle"
    im_col = "ion_match_rate"
    if sa_col in merged.columns:
        valid_angles = merged[merged[sa_col] > 0]
        console.print(f"  Valid spectral angles: {len(valid_angles)} ({100 * len(valid_angles) / len(merged):.1f}%)")
        if len(valid_angles) > 0:
            console.print(f"  Mean spectral angle: {valid_angles[sa_col].mean():.4f}")
            if im_col in merged.columns:
                console.print(f"  Mean ion match rate: {valid_angles[im_col].mean():.4f}")
    if "chimeric_ion_match_rate" in merged.columns:
        n_chimeric = (merged["chimeric_ion_match_rate"] > 0).sum()
        console.print(f"  Valid chimeric features: {n_chimeric} ({100 * n_chimeric / len(merged):.1f}%)")
    if "predicted_rt" in merged.columns:
        n_rt = merged["predicted_rt"].notna().sum()
        console.print(f"  Valid predicted_rt: {n_rt} ({100 * n_rt / len(merged):.1f}%)")


if __name__ == "__main__":
    app()
