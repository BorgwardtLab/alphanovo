#!/usr/bin/env python3
"""Convert de novo prediction CSVs to alphabase HDF format for PeptDeepPTCM.

Supports both AlphaNovo and InstaNovo predictions via a ``--model`` flag.
Creates HDF files compatible with PeptDeepPTCM's ModelManager, including
the indicator columns needed for context lookup.

Key differences between models:

- **AlphaNovo**: reads per-file CSVs from a ``predictions_winnow/`` directory.
- **InstaNovo**: reads from a single ``preprocessed_predictions.csv``, filters
  by ``experiment_name``, computes ``confidence = exp(log_probs)``, and saves
  per-file prediction CSVs (needed by the scoring step).

Usage
-----
::

    # AlphaNovo -- convert single file
    uv run python 03_calibration/winnow_ptcm/convert_to_ptcm.py convert \
        --model alphanovo --file-idx 0

    # InstaNovo -- convert all files
    uv run python 03_calibration/winnow_ptcm/convert_to_ptcm.py convert-all \
        --model instanovo

    # Create zero-context JSON (for no-TTO condition)
    uv run python 03_calibration/winnow_ptcm/convert_to_ptcm.py create-zero-ctx \
        --output /path/to/zero_context.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Optional

import numpy as np
import pandas as pd
import typer
from loguru import logger
from rich.console import Console

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))
from common import (
    CONTEXT_PATH,
    VALID_AA,
    build_context_key_mapping,
    clean_sequence,
    dataset_paths,
    get_sorted_hdf_files,
)

console = Console()
app = typer.Typer()


def _output_dir_for_model(model: str, root: Path) -> Path:
    """Return the default PTCM input directory for a model.

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    root : Path
        Dataset root directory.

    Returns
    -------
    Path
        Default output directory for the model's PTCM input files.
    """
    if model == "alphanovo":
        return root / "ptcm_input"
    return root / "ptcm_input_instanovo"


# ---------------------------------------------------------------------------
# InstaNovo loader
# ---------------------------------------------------------------------------


def _load_instanovo_for_file(
    predictions_csv: Path,
    experiment_name: str,
) -> pd.DataFrame:
    """Load and filter InstaNovo predictions for a single experiment.

    Parameters
    ----------
    predictions_csv : Path
        Path to ``preprocessed_predictions.csv`` (all experiments).
    experiment_name : str
        Experiment name to filter for (matches HDF file stem).

    Returns
    -------
    pd.DataFrame
        Filtered predictions for the given experiment.
    """
    df = pd.read_csv(predictions_csv)
    filtered = df[df["experiment_name"] == experiment_name].reset_index(drop=True)
    logger.info(f"Filtered {len(filtered)} predictions for experiment {experiment_name} (from {len(df)} total)")
    return filtered


# ---------------------------------------------------------------------------
# Shared conversion core
# ---------------------------------------------------------------------------


def _convert_single(
    model: str,
    file_idx: int,
    predictions_dir: Path | None,
    predictions_csv: Path | None,
    hdf_dir: Path,
    output_dir: Path,
    context_path: Path,
    beam: str = "top1",
) -> None:
    """Convert predictions for one HDF file to alphabase HDF format.

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    file_idx : int
        Index into the sorted list of HDF files.
    predictions_dir : Path | None
        Directory with per-file CSV predictions (AlphaNovo).
    predictions_csv : Path | None
        Single CSV with all predictions (InstaNovo).
    hdf_dir : Path
        Directory with experimental HDF files.
    output_dir : Path
        Where to write alphabase HDF output.
    context_path : Path
        Path to the PeptDeepPTCM context JSON.
    beam : str
        Which beam to convert: ``"top1"`` (default) or ``"beam2"``.
    """
    from alphabase.spectral_library.base import SpecLibBase

    hdf_files = get_sorted_hdf_files(hdf_dir)
    if file_idx >= len(hdf_files):
        logger.error(f"File index {file_idx} out of range (have {len(hdf_files)} files)")
        sys.exit(1)

    hdf_path = hdf_files[file_idx]
    raw_name = hdf_path.stem

    console.print(f"\n[bold cyan]Converting {model} to alphabase HDF[/bold cyan]")
    console.print(f"  File index: {file_idx}")
    console.print(f"  Raw name: {raw_name}")

    # ---- Load predictions ----
    if model == "alphanovo":
        pred_path = predictions_dir / f"predictions_file_{file_idx}.csv"
        if not pred_path.exists():
            pred_path = predictions_dir / f"{raw_name}_winnow.csv"
        if not pred_path.exists():
            pred_path = predictions_dir / f"{raw_name}_predictions.csv"
        if not pred_path.exists():
            logger.error(f"No prediction file found for file {file_idx} ({raw_name})")
            sys.exit(1)
        console.print(f"  Predictions: {pred_path.name}")
        predictions_df = pd.read_csv(pred_path)
        logger.info(f"Loaded {len(predictions_df)} predictions")
    else:
        predictions_df = _load_instanovo_for_file(predictions_csv, raw_name)
        if len(predictions_df) == 0:
            logger.error(f"No predictions found for experiment {raw_name}")
            sys.exit(1)
        # InstaNovo has no confidence column -- compute it
        predictions_df["confidence"] = np.exp(predictions_df["log_probs"].values)

    # ---- Extract sequences ----
    if beam == "beam2":
        # Use 2nd-best beam candidate for chimeric scoring
        beam2_col = "preds_beam_2"
        if beam2_col not in predictions_df.columns:
            logger.warning(f"Column {beam2_col} not found — writing all-invalid mask")
            output_dir.mkdir(parents=True, exist_ok=True)
            mask_path = output_dir / f"valid_mask_{file_idx}_beam2.npy"
            np.save(mask_path, np.zeros(len(predictions_df), dtype=bool))
            return
        seq_col = beam2_col
    else:
        seq_col = None
        for candidate in [
            "peptide_prediction_detokenized_unmodified",
            "peptide_prediction_detokenized",
            "preds",
        ]:
            if candidate in predictions_df.columns:
                seq_col = candidate
                break
        if seq_col is None:
            logger.error("No recognised sequence column found in predictions")
            sys.exit(1)

    sequences = [clean_sequence(s) for s in predictions_df[seq_col].tolist()]

    # ---- Extract charges and precursor m/z ----
    charge_col = "prec_charge" if "prec_charge" in predictions_df.columns else "precursor_charge"
    charges = predictions_df[charge_col].astype(int).tolist()

    mz_col = "prec_mz" if "prec_mz" in predictions_df.columns else "precursor_mz"
    precursor_mzs = predictions_df[mz_col].tolist()

    # ---- Filter valid sequences (length 6-50, valid AAs) ----
    # For beam2, also mark sequences identical to top-1 as invalid
    if beam == "beam2":
        top1_col = None
        for candidate in [
            "peptide_prediction_detokenized_unmodified",
            "peptide_prediction_detokenized",
            "preds",
        ]:
            if candidate in predictions_df.columns:
                top1_col = candidate
                break
        top1_seqs = (
            [clean_sequence(s) for s in predictions_df[top1_col].tolist()] if top1_col else [""] * len(sequences)
        )
    else:
        top1_seqs = None

    valid_mask = []
    clean_seqs = []
    for i, seq in enumerate(sequences):
        is_valid = 6 <= len(seq) <= 50 and all(c in VALID_AA for c in seq)
        # Beam-2 identical to top-1 is not useful for chimeric scoring
        if is_valid and top1_seqs is not None and seq == top1_seqs[i]:
            is_valid = False
        valid_mask.append(is_valid)
        clean_seqs.append(seq if is_valid else "")

    n_valid = sum(valid_mask)
    logger.info(f"Valid sequences ({beam}): {n_valid} / {len(sequences)}")

    # ---- Build context key mapping ----
    ctx_mapping = build_context_key_mapping(context_path, [raw_name])
    if raw_name not in ctx_mapping:
        logger.error(f"No context entry for raw_name={raw_name}. Cannot set indicator columns.")
        sys.exit(1)

    project, partition, raw = ctx_mapping[raw_name]
    logger.info(f"Context key: {project}/{partition}/{raw}")

    # ---- Create precursor DataFrame ----
    n = len(sequences)
    precursor_df = pd.DataFrame(
        {
            "sequence": clean_seqs,
            "mods": [""] * n,
            "mod_sites": [""] * n,
            "charge": charges,
            "nAA": [len(s) for s in clean_seqs],
            "precursor_mz": precursor_mzs,
            "metadata_project_name": [project] * n,
            "metadata_partition_name": [partition] * n,
            "metadata_raw_name": [raw] * n,
            "raw_name": [raw] * n,
        }
    )

    # Filter to valid sequences only
    precursor_df = precursor_df[valid_mask].reset_index(drop=True)
    logger.info(f"Precursor DataFrame: {len(precursor_df)} rows")

    # ---- Save as alphabase HDF ----
    beam_suffix = "_beam2" if beam == "beam2" else ""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"ptcm_input_{file_idx}{beam_suffix}.hdf"

    speclib = SpecLibBase()
    speclib._precursor_df = precursor_df
    speclib.save_hdf(str(output_path))

    logger.info(f"Saved alphabase HDF to {output_path}")
    console.print(f"[green]Converted {len(precursor_df)} sequences to {output_path}[/green]")

    # ---- Save valid mask for scoring step ----
    mask_path = output_dir / f"valid_mask_{file_idx}{beam_suffix}.npy"
    np.save(mask_path, np.array(valid_mask))
    logger.info(f"Saved valid mask to {mask_path}")

    # ---- InstaNovo: save per-file prediction CSV (needed by scoring) ----
    if model == "instanovo":
        pred_csv_path = output_dir / f"predictions_file_{file_idx}.csv"
        predictions_df.to_csv(pred_csv_path, index=False)
        logger.info(f"Saved per-file predictions to {pred_csv_path}")


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


@app.command()
def convert(
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model name: alphanovo or instanovo"),
    ],
    file_idx: Annotated[
        int,
        typer.Option("--file-idx", "-f", help="File index to convert"),
    ],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    predictions_dir: Annotated[
        Optional[Path],
        typer.Option(
            "--predictions-dir",
            "-p",
            help="Predictions directory (AlphaNovo)",
        ),
    ] = None,
    predictions_csv: Annotated[
        Optional[Path],
        typer.Option(
            "--predictions-csv",
            help="Path to preprocessed_predictions.csv (InstaNovo)",
        ),
    ] = None,
    hdf_dir: Annotated[
        Optional[Path],
        typer.Option("--hdf-dir", "-h", help="HDF files directory"),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output-dir", "-o", help="Output directory for alphabase HDFs"),
    ] = None,
    context_path: Annotated[
        Path,
        typer.Option("--context-path", "-c", help="Path to context JSON"),
    ] = CONTEXT_PATH,
    beam: Annotated[
        str,
        typer.Option("--beam", help="Beam to convert: top1 or beam2"),
    ] = "top1",
) -> None:
    """Convert a single prediction file to alphabase HDF format."""
    if model not in ("alphanovo", "instanovo"):
        logger.error(f"Unknown model: {model}. Choose alphanovo or instanovo.")
        sys.exit(1)

    paths = dataset_paths(dataset)

    # Resolve model-specific defaults
    if output_dir is None:
        output_dir = _output_dir_for_model(model, paths.root)
    if hdf_dir is None:
        hdf_dir = paths.hdf
    if model == "alphanovo" and predictions_dir is None:
        predictions_dir = paths.predictions
    if model == "instanovo" and predictions_csv is None:
        predictions_csv = paths.root / "winnow_results" / "instanovo" / "preprocessed_predictions.csv"

    _convert_single(
        model=model,
        file_idx=file_idx,
        predictions_dir=predictions_dir,
        predictions_csv=predictions_csv,
        hdf_dir=hdf_dir,
        output_dir=output_dir,
        context_path=context_path,
        beam=beam,
    )


@app.command()
def convert_all(
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model name: alphanovo or instanovo"),
    ],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    predictions_dir: Annotated[
        Optional[Path],
        typer.Option(
            "--predictions-dir",
            "-p",
            help="Predictions directory (AlphaNovo)",
        ),
    ] = None,
    predictions_csv: Annotated[
        Optional[Path],
        typer.Option(
            "--predictions-csv",
            help="Path to preprocessed_predictions.csv (InstaNovo)",
        ),
    ] = None,
    hdf_dir: Annotated[
        Optional[Path],
        typer.Option("--hdf-dir", "-h", help="HDF files directory"),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output-dir", "-o", help="Output directory"),
    ] = None,
    context_path: Annotated[
        Path,
        typer.Option("--context-path", "-c", help="Path to context JSON"),
    ] = CONTEXT_PATH,
    beam: Annotated[
        str,
        typer.Option("--beam", help="Beam to convert: top1 or beam2"),
    ] = "top1",
) -> None:
    """Convert all prediction files to alphabase HDF format."""
    if model not in ("alphanovo", "instanovo"):
        logger.error(f"Unknown model: {model}. Choose alphanovo or instanovo.")
        sys.exit(1)

    paths = dataset_paths(dataset)

    if output_dir is None:
        output_dir = _output_dir_for_model(model, paths.root)
    if hdf_dir is None:
        hdf_dir = paths.hdf
    if model == "alphanovo" and predictions_dir is None:
        predictions_dir = paths.predictions
    if model == "instanovo" and predictions_csv is None:
        predictions_csv = paths.root / "winnow_results" / "instanovo" / "preprocessed_predictions.csv"

    hdf_files = get_sorted_hdf_files(hdf_dir)
    console.print(f"\n[bold cyan]Converting {len(hdf_files)} files for {model}[/bold cyan]")

    for i in range(len(hdf_files)):
        _convert_single(
            model=model,
            file_idx=i,
            predictions_dir=predictions_dir,
            predictions_csv=predictions_csv,
            hdf_dir=hdf_dir,
            output_dir=output_dir,
            context_path=context_path,
            beam=beam,
        )


@app.command()
def create_zero_ctx(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    context_path: Annotated[
        Path,
        typer.Option("--context-path", "-c", help="Source context JSON"),
    ] = CONTEXT_PATH,
    output_path: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output zero context JSON"),
    ] = None,
) -> None:
    """Create a zero-context JSON file for no-TTO predictions.

    Copies all keys from the input context but replaces values with zero
    vectors of the same length.
    """
    if output_path is None:
        paths = dataset_paths(dataset)
        output_path = paths.root / "ptcm_input_no_tto" / "zero_context.json"

    with open(context_path) as f:
        ctx = json.load(f)

    zero_ctx = {}
    for key, val in ctx.items():
        zero_ctx[key] = [0.0] * len(val)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(zero_ctx, f)
    logger.info(f"Created zero context with {len(zero_ctx)} entries at {output_path}")


if __name__ == "__main__":
    app()
