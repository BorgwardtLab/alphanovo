#!/usr/bin/env python3
"""Convert AlphaNovo prediction CSVs to alphabase HDF format for PeptDeepPTCM.

Creates HDF files compatible with PeptDeepPTCM's ModelManager, including
the indicator columns needed for context lookup.

Usage:
    # Convert a single file
    uv run python 03_winnow_scoring/convert_alphanovo_to_ptcm.py convert \
        --predictions-dir data/monodelphis/predictions_winnow \
        --hdf-dir data/monodelphis/hdf \
        --output-dir data/monodelphis/ptcm_input \
        --context-path /fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.7/context/contexts_PTCM598.json \
        --file-idx 0

    # Convert all files
    uv run python 03_winnow_scoring/convert_alphanovo_to_ptcm.py convert-all \
        --predictions-dir data/monodelphis/predictions_winnow \
        --hdf-dir data/monodelphis/hdf \
        --output-dir data/monodelphis/ptcm_input \
        --context-path /fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.7/context/contexts_PTCM598.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger
from rich.console import Console

console = Console()
app = typer.Typer()

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def get_sorted_hdf_files(hdf_dir: Path) -> list[Path]:
    """Get sorted list of HDF files."""
    return sorted(hdf_dir.glob("*.hdf"))


def clean_sequence(seq: str) -> str:
    """Clean peptide sequence - remove PTMs, keep only amino acids."""
    if pd.isna(seq):
        return ""
    seq = re.sub(r"\[UNIMOD:\d+\]", "", str(seq))
    return "".join(c.upper() for c in seq if c.upper() in VALID_AA)


def build_context_key_mapping(
    context_path: Path,
    raw_names: list[str],
) -> dict[str, tuple[str, str, str]]:
    """Build mapping from raw_name to (project, partition, raw_name) indicator values.

    Searches the context JSON for keys containing each raw_name and extracts
    the project and partition components.

    Parameters
    ----------
    context_path : Path
        Path to contexts_PTCM598.json.
    raw_names : list[str]
        Raw file names to find context entries for.

    Returns
    -------
    dict[str, tuple[str, str, str]]
        Mapping from raw_name to (metadata_project_name, metadata_partition_name,
        metadata_raw_name).
    """
    with open(context_path) as f:
        ctx = json.load(f)

    mapping = {}
    for raw_name in raw_names:
        matches = [k for k in ctx if k.endswith(f"/{raw_name}")]
        if not matches:
            logger.warning(f"No context entry found for raw_name: {raw_name}")
            continue

        # Use the first match (prefer muller_2024_5 over muller_2024_3)
        best_match = sorted(matches, key=lambda k: "muller_2024_5" not in k)[0]
        parts = best_match.split("/")
        if len(parts) >= 3:
            project = parts[0]
            partition = "/".join(parts[1:-1])
            mapping[raw_name] = (project, partition, raw_name)
        else:
            logger.warning(f"Unexpected context key format: {best_match}")

    return mapping


def create_zero_context(
    context_path: Path,
    output_path: Path,
) -> None:
    """Create a zero-context JSON file for no-TTO predictions.

    Copies all keys from the input context but replaces values with zero vectors.

    Parameters
    ----------
    context_path : Path
        Path to the source context JSON.
    output_path : Path
        Where to write the zero context JSON.
    """
    with open(context_path) as f:
        ctx = json.load(f)

    zero_ctx = {}
    for key, val in ctx.items():
        zero_ctx[key] = [0.0] * len(val)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(zero_ctx, f)
    logger.info(f"Created zero context with {len(zero_ctx)} entries at {output_path}")


@app.command()
def convert(
    predictions_dir: Annotated[Path, typer.Option("--predictions-dir", "-p", help="Predictions directory")],
    hdf_dir: Annotated[Path, typer.Option("--hdf-dir", "-h", help="HDF files directory")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory for alphabase HDF files")],
    context_path: Annotated[Path, typer.Option("--context-path", "-c", help="Path to context JSON")],
    file_idx: Annotated[int, typer.Option("--file-idx", "-f", help="File index to convert")],
):
    """Convert a single AlphaNovo prediction CSV to alphabase HDF format."""
    from alphabase.spectral_library.base import SpecLibBase

    hdf_files = get_sorted_hdf_files(hdf_dir)
    if file_idx >= len(hdf_files):
        logger.error(f"File index {file_idx} out of range (have {len(hdf_files)} files)")
        sys.exit(1)

    hdf_path = hdf_files[file_idx]
    raw_name = hdf_path.stem

    # Find prediction CSV
    pred_path = predictions_dir / f"predictions_file_{file_idx}.csv"
    if not pred_path.exists():
        pred_path = predictions_dir / f"{raw_name}_winnow.csv"
    if not pred_path.exists():
        pred_path = predictions_dir / f"{raw_name}_predictions.csv"
    if not pred_path.exists():
        logger.error(f"No prediction file found for file {file_idx} ({raw_name})")
        sys.exit(1)

    console.print(f"\n[bold cyan]Converting to alphabase HDF[/bold cyan]")
    console.print(f"  File index: {file_idx}")
    console.print(f"  Raw name: {raw_name}")
    console.print(f"  Predictions: {pred_path.name}")

    # Read predictions
    predictions_df = pd.read_csv(pred_path)
    logger.info(f"Loaded {len(predictions_df)} predictions")

    # Extract sequences
    seq_col = "peptide_prediction_detokenized_unmodified"
    if seq_col not in predictions_df.columns:
        seq_col = "peptide_prediction_detokenized"
    if seq_col not in predictions_df.columns:
        seq_col = "preds"

    sequences = [clean_sequence(s) for s in predictions_df[seq_col].tolist()]

    # Extract charges
    charge_col = "prec_charge" if "prec_charge" in predictions_df.columns else "precursor_charge"
    charges = predictions_df[charge_col].astype(int).tolist()

    # Extract precursor m/z
    mz_col = "prec_mz" if "prec_mz" in predictions_df.columns else "precursor_mz"
    precursor_mzs = predictions_df[mz_col].tolist()

    # Filter valid sequences (length 6-50, valid amino acids only)
    valid_mask = []
    clean_seqs = []
    for seq in sequences:
        is_valid = 6 <= len(seq) <= 50 and all(c in VALID_AA for c in seq)
        valid_mask.append(is_valid)
        clean_seqs.append(seq if is_valid else "")

    n_valid = sum(valid_mask)
    logger.info(f"Valid sequences: {n_valid} / {len(sequences)}")

    # Build context key mapping
    ctx_mapping = build_context_key_mapping(context_path, [raw_name])
    if raw_name not in ctx_mapping:
        logger.error(f"No context entry for raw_name={raw_name}. Cannot set indicator columns.")
        sys.exit(1)

    project, partition, raw = ctx_mapping[raw_name]
    logger.info(f"Context key: {project}/{partition}/{raw}")

    # Create precursor DataFrame
    precursor_df = pd.DataFrame(
        {
            "sequence": clean_seqs,
            "mods": [""] * len(sequences),
            "mod_sites": [""] * len(sequences),
            "charge": charges,
            "nAA": [len(s) for s in clean_seqs],
            "precursor_mz": precursor_mzs,
            "metadata_project_name": [project] * len(sequences),
            "metadata_partition_name": [partition] * len(sequences),
            "metadata_raw_name": [raw] * len(sequences),
            "raw_name": [raw] * len(sequences),
        }
    )

    # Filter to valid sequences only
    precursor_df = precursor_df[valid_mask].reset_index(drop=True)
    logger.info(f"Precursor DataFrame: {len(precursor_df)} rows")

    # Save as alphabase HDF
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"ptcm_input_{file_idx}.hdf"

    speclib = SpecLibBase()
    speclib._precursor_df = precursor_df
    speclib.save_hdf(str(output_path))

    logger.info(f"Saved alphabase HDF to {output_path}")
    console.print(f"[green]Converted {len(precursor_df)} sequences to {output_path}[/green]")

    # Also save the valid mask for later scoring step
    mask_path = output_dir / f"valid_mask_{file_idx}.npy"
    np.save(mask_path, np.array(valid_mask))
    logger.info(f"Saved valid mask to {mask_path}")


@app.command()
def convert_all(
    predictions_dir: Annotated[Path, typer.Option("--predictions-dir", "-p", help="Predictions directory")],
    hdf_dir: Annotated[Path, typer.Option("--hdf-dir", "-h", help="HDF files directory")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory")],
    context_path: Annotated[Path, typer.Option("--context-path", "-c", help="Path to context JSON")],
):
    """Convert all prediction CSVs to alphabase HDF format."""
    hdf_files = get_sorted_hdf_files(hdf_dir)
    console.print(f"\n[bold cyan]Converting {len(hdf_files)} files[/bold cyan]")

    for i in range(len(hdf_files)):
        convert(predictions_dir, hdf_dir, output_dir, context_path, i)


@app.command()
def create_zero_ctx(
    context_path: Annotated[Path, typer.Option("--context-path", "-c", help="Source context JSON")],
    output_path: Annotated[Path, typer.Option("--output", "-o", help="Output zero context JSON")],
):
    """Create a zero-context JSON file for no-TTO predictions."""
    create_zero_context(context_path, output_path)


if __name__ == "__main__":
    app()
