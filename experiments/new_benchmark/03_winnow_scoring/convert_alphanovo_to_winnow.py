#!/usr/bin/env python3
"""Convert AlphaNoVo predictions to Winnow-compatible format.

This script converts AlphaNoVo beam search output to the format expected by
Winnow's InstaNovoDatasetLoader.

Winnow expects columns like:
- spectrum_id: string in format "source_file:scan_number"
- preds: top predicted sequence (string)
- log_probs: log probability of top prediction
- preds_beam_1, preds_beam_2, ...: beam search candidates
- log_probs_beam_1, log_probs_beam_2, ...: log probabilities for each beam
- precursor_mz, precursor_charge: precursor information

Usage:
    python convert_alphanovo_to_winnow.py \
        --input /path/to/alphanovo_predictions.csv \
        --output /path/to/winnow_compatible.csv \
        --hdf-dir /path/to/hdf/files  # to get source file names
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pandas as pd
import typer
from loguru import logger
from rich.console import Console

console = Console()
app = typer.Typer()


def load_spec_idx_to_spectrum_id_mapping(hdf_dir: Path) -> dict[int, str]:
    """Load mapping from spec_idx to spectrum_id (source_file:scan_number).

    Parameters
    ----------
    hdf_dir : Path
        Directory containing HDF files with spectral data.

    Returns
    -------
    dict[int, str]
        Mapping from spec_idx to spectrum_id string.
    """
    logger.info(f"Loading spec_idx to spectrum_id mapping from {hdf_dir}")
    mapping = {}

    hdf_files = list(hdf_dir.glob("*.hdf"))
    for hdf_path in hdf_files:
        try:
            with h5py.File(hdf_path, "r") as f:
                if "library" not in f:
                    continue
                lib = f["library"]
                if "precursor_df" not in lib:
                    continue

                prec_df = lib["precursor_df"]
                spec_idx = prec_df["spec_idx"][:]
                scan_id = prec_df["scan_id"][:]

                # Get source file names
                if "source_file" in prec_df:
                    source_files = []
                    for s in prec_df["source_file"][:]:
                        sf = s.decode() if isinstance(s, bytes) else str(s)
                        source_files.append(sf)
                else:
                    source_files = [hdf_path.stem] * len(spec_idx)

                for i in range(len(spec_idx)):
                    sid = int(spec_idx[i])
                    spectrum_id = f"{source_files[i]}:{int(scan_id[i])}"
                    mapping[sid] = spectrum_id

        except Exception as e:
            logger.warning(f"Error reading {hdf_path}: {e}")

    logger.info(f"Loaded mapping for {len(mapping)} spectra")
    return mapping


def parse_beam_predictions(row: pd.Series, num_beams: int) -> dict:
    """Parse beam search predictions from AlphaNoVo output format.

    AlphaNoVo outputs beam predictions as:
    - peptide_prediction: list of lists (beam x seq_len) of token IDs
    - conf: list of confidence scores for each beam

    Parameters
    ----------
    row : pd.Series
        Row from AlphaNoVo predictions DataFrame.
    num_beams : int
        Number of beam candidates to extract.

    Returns
    -------
    dict
        Dictionary with beam predictions and scores.
    """
    result = {}

    # Parse peptide_prediction - can be nested list for beam search
    pred = row.get("peptide_prediction")
    if isinstance(pred, str):
        pred = ast.literal_eval(pred)

    # Parse confidence scores
    conf = row.get("conf")
    if isinstance(conf, str):
        conf = ast.literal_eval(conf)

    # Check if this is beam search output (nested list) or single prediction
    if pred and isinstance(pred[0], list):
        # Beam search output - extract each beam
        for beam_idx in range(min(num_beams, len(pred))):
            beam_tokens = pred[beam_idx]
            beam_conf = conf[beam_idx] if conf and beam_idx < len(conf) else None
            result[f"beam_{beam_idx}"] = {
                "tokens": beam_tokens,
                "conf": beam_conf,
            }
    else:
        # Single prediction
        result["beam_0"] = {
            "tokens": pred,
            "conf": conf if not isinstance(conf, list) else conf[0] if conf else None,
        }

    return result


def decode_sequence(tokens: list, valid_aa: set | None = None) -> str:
    """Decode token IDs to amino acid sequence.

    Parameters
    ----------
    tokens : list
        List of token IDs (integers).
    valid_aa : set, optional
        Set of valid amino acid characters. If None, uses standard 20 AAs.

    Returns
    -------
    str
        Decoded amino acid sequence.
    """
    if valid_aa is None:
        valid_aa = set("ACDEFGHIKLMNPQRSTVWY")

    # Simple token to AA mapping based on common alphabets
    # This assumes standard alphabase-style indexing
    # Tokens 0-2 are usually special (pad, cls, eos)
    # Tokens 3+ are amino acids
    aa_list = list("ACDEFGHIKLMNPQRSTVWY")

    result = []
    for tok in tokens:
        if isinstance(tok, int) and 3 <= tok < 3 + len(aa_list):
            result.append(aa_list[tok - 3])
        # Skip special tokens and modifications for now

    return "".join(result)


@app.command()
def convert(
    input_file: Annotated[Path, typer.Option("--input", "-i", help="AlphaNoVo predictions CSV")],
    output_file: Annotated[Path, typer.Option("--output", "-o", help="Output Winnow-compatible CSV")],
    hdf_dir: Annotated[Path, typer.Option("--hdf-dir", "-h", help="HDF directory for spectrum IDs")] = None,
    num_beams: Annotated[int, typer.Option("--num-beams", "-n", help="Number of beam candidates")] = 5,
    use_detokenized: Annotated[bool, typer.Option("--use-detokenized", help="Use pre-detokenized sequences")] = True,
):
    """Convert AlphaNoVo predictions to Winnow-compatible format."""
    console.print("\n[bold cyan]Converting AlphaNoVo to Winnow Format[/bold cyan]")
    console.print(f"  Input: {input_file}")
    console.print(f"  Output: {output_file}")
    console.print(f"  Num beams: {num_beams}")
    console.print()

    # Load AlphaNoVo predictions
    logger.info(f"Loading predictions from {input_file}")
    df = pd.read_csv(input_file)
    logger.info(f"Loaded {len(df)} predictions")

    # Load spectrum ID mapping if HDF dir provided
    if hdf_dir and hdf_dir.exists():
        spec_idx_to_id = load_spec_idx_to_spectrum_id_mapping(hdf_dir)
    else:
        spec_idx_to_id = {}
        logger.warning("No HDF directory provided, will generate spectrum_id from spec_idx")

    # Prepare output columns
    output_data = []

    for idx, row in df.iterrows():
        if idx % 10000 == 0:
            logger.info(f"Processing row {idx}/{len(df)}")

        out_row = {}

        # Spectrum identification
        spec_idx = row.get("spec_idx")
        if spec_idx in spec_idx_to_id:
            out_row["spectrum_id"] = spec_idx_to_id[spec_idx]
        else:
            # Generate a placeholder spectrum_id
            out_row["spectrum_id"] = f"spectrum:{spec_idx}"

        out_row["prediction_id"] = idx

        # Precursor info
        out_row["precursor_mz"] = row.get("prec_mz", row.get("precursor_mz"))
        out_row["precursor_charge"] = int(row.get("prec_charge", row.get("precursor_charge", 2)))

        # Get sequence - prefer pre-detokenized if available
        if use_detokenized and "peptide_prediction_detokenized_unmodified" in df.columns:
            top_seq = row["peptide_prediction_detokenized_unmodified"]
        elif "peptide_prediction_detokenized" in df.columns:
            top_seq = row["peptide_prediction_detokenized"]
            # Remove modifications
            top_seq = re.sub(r"\[UNIMOD:\d+\]", "", str(top_seq))
        else:
            # Need to decode from tokens
            pred = row.get("peptide_prediction")
            if isinstance(pred, str):
                pred = ast.literal_eval(pred)
            if pred and isinstance(pred[0], list):
                top_seq = decode_sequence(pred[0])
            else:
                top_seq = decode_sequence(pred) if pred else ""

        out_row["preds"] = top_seq

        # Get confidence/log_prob
        conf = row.get("conf", row.get("score"))
        if isinstance(conf, str):
            conf = ast.literal_eval(conf)
        if isinstance(conf, list):
            top_conf = conf[0] if conf else 0.0
        else:
            top_conf = conf if conf else 0.0

        # Convert confidence to log probability
        if top_conf and top_conf > 0:
            out_row["log_probs"] = np.log(top_conf) if top_conf < 1.0 else 0.0
        else:
            out_row["log_probs"] = -10.0  # Very low log prob for invalid

        out_row["confidence"] = top_conf

        # InstaNovo-style columns for compatibility
        out_row["instanovo_predictions"] = str([c for c in top_seq])
        out_row["instanovo_prediction_log_probability"] = out_row["log_probs"]

        # Tokenized format
        out_row["preds_tokenised"] = ", ".join(list(top_seq))

        # Beam search columns - for now just replicate the top prediction
        # In a full implementation, this would parse multi-beam output
        for beam_idx in range(1, num_beams + 1):
            out_row[f"preds_beam_{beam_idx}"] = top_seq
            out_row[f"log_probs_beam_{beam_idx}"] = out_row["log_probs"]
            out_row[f"token_log_probs_beam_{beam_idx}"] = ""

        # Additional metadata
        out_row["group"] = "alphanovo"
        out_row["delta_mass_ppm"] = 0.0

        # Beam features if available
        if "beam_margin" in df.columns:
            out_row["beam_margin"] = row.get("beam_margin")
        if "beam_entropy" in df.columns:
            out_row["beam_entropy"] = row.get("beam_entropy")

        output_data.append(out_row)

    # Create output DataFrame
    output_df = pd.DataFrame(output_data)

    # Reorder columns to match Winnow expectations
    winnow_columns = [
        "spectrum_id",
        "prediction_id",
        "preds",
        "log_probs",
        "confidence",
        "group",
        "instanovo_predictions",
        "instanovo_prediction_log_probability",
        "preds_tokenised",
        "delta_mass_ppm",
        "precursor_mz",
        "precursor_charge",
    ]

    # Add beam columns
    for beam_idx in range(1, num_beams + 1):
        winnow_columns.extend(
            [
                f"preds_beam_{beam_idx}",
                f"log_probs_beam_{beam_idx}",
                f"token_log_probs_beam_{beam_idx}",
            ]
        )

    # Keep only columns that exist
    existing_columns = [c for c in winnow_columns if c in output_df.columns]
    remaining_columns = [c for c in output_df.columns if c not in existing_columns]
    output_df = output_df[existing_columns + remaining_columns]

    # Save output
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_file, index=False)

    console.print(f"\n[green]Converted {len(output_df)} predictions[/green]")
    console.print(f"[green]Output saved to {output_file}[/green]")

    # Show sample
    console.print("\n[cyan]Sample output:[/cyan]")
    console.print(output_df[["spectrum_id", "preds", "log_probs", "precursor_mz"]].head(3).to_string())


if __name__ == "__main__":
    app()
