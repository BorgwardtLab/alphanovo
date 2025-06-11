"""
Script to process Casanovo predictions and calculate metrics.

This script processes Casanovo predictions and calculates various metrics
including accuracy, precision, recall, F1 score, and more. It supports
processing multiple prediction files and saving the results to a CSV file.
"""

import argparse
import glob
import os

import pandas as pd
import torch
from loguru import logger
from mgf_to_speclib import ModificationParser
from pyteomics import mgf

from alphapeptseq.constants import TOKENS
from alphapeptseq.model.evaluate import get_batchable_metrics
from alphapeptseq.tokenizers import (
    Alphabet,
    BatchConverter,
)


def extract_sequences(mgf_file: str) -> list[str]:
    """Extract raw sequences from MGF file without modifying them.

    Parameters
    ----------
    mgf_file : str
        Path to MGF file

    Returns
    -------
    list[str]
        List of sequences exactly as they appear in the MGF file
    """
    sequences = []

    for spectrum in mgf.read(mgf_file, use_index=False):
        params = spectrum.get("params", {})
        if "seq" in params:
            sequences.append(params["seq"])

    return sequences


def process_sequences(
    sequences: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Process raw peptide sequences using ModificationParser.

    Parameters
    ----------
    sequences : list[str]
        List of raw sequences

    Returns
    -------
    tuple[list[str], list[str], list[str]]
        Tuple containing (sequences, mods, mod_sites)
    """
    processed_sequences = []
    processed_mods = []
    processed_mod_sites = []

    for seq in sequences:
        try:
            aa_sequence, mods, mod_sites, _ = (
                ModificationParser.parse_modifications(seq)
            )
            processed_sequences.append(aa_sequence)
            processed_mods.append(";".join(mods) if mods else "")
            processed_mod_sites.append(
                ";".join(map(str, mod_sites)) if mod_sites else ""
            )
        except ValueError as e:
            logger.error(f"Error processing sequence {seq}: {e}")
            continue

    return processed_sequences, processed_mods, processed_mod_sites


def tokenize_sequences(
    sequences: list[str], mods: list[str], mod_sites: list[str]
) -> torch.Tensor:
    """Tokenize processed sequences.

    Parameters
    ----------
    sequences : list[str]
        List of amino acid sequences
    mods : list[str]
        List of modifications (semicolon-separated)
    mod_sites : list[str]
        List of modification sites (semicolon-separated)

    Returns
    -------
    torch.Tensor
        Tensor containing tokenized sequences
    """
    batch = {"sequence": sequences, "mods": mods, "mod_sites": mod_sites}

    alphabet = Alphabet(TOKENS)
    batch_converter = BatchConverter(alphabet)

    _, tokenized = batch_converter.process_batch(batch)
    return tokenized


def calculate_metrics(
    preds: torch.Tensor, targets: torch.Tensor, alphabet: Alphabet
):
    """Calculate various peptide and amino acid level metrics.

    Parameters
    ----------
    preds : torch.Tensor
        Predicted tokenized sequences
    targets : torch.Tensor
        Target tokenized sequences
    alphabet : Alphabet
        Alphabet object for token conversion

    Returns
    -------
    dict
        Dictionary containing calculated metrics
    """
    metrics_dict = get_batchable_metrics("test", alphabet)

    for _metric_name, metric in metrics_dict.items():
        metric.update(preds, targets)

    results = {
        name: metric.compute().item() for name, metric in metrics_dict.items()
    }

    return results


def process_file_pair(mztab_path: str, mgf_path: str):
    """Process and calculate metrics for a pair of mztab and MGF files.

    Parameters
    ----------
    mztab_path : str
        Path to mztab file with predictions
    mgf_path : str
        Path to MGF file with ground truth

    Returns
    -------
    dict
        Dictionary containing calculated metrics
    """
    psh_line = None
    with open(mztab_path, "r") as f:
        for i, line in enumerate(f):
            if line.startswith("PSH"):
                psh_line = i
                break

    if psh_line is None:
        logger.error(f"Error: No PSH line found in {mztab_path}")
        return None

    df = pd.read_csv(mztab_path, sep="\t", skiprows=psh_line)
    mztab_raw_sequences = df["sequence"].tolist()
    mztab_sequences, mztab_mods, mztab_mod_sites = process_sequences(
        mztab_raw_sequences
    )
    mgf_raw_sequences = extract_sequences(mgf_path)
    mgf_sequences, mgf_mods, mgf_mod_sites = process_sequences(
        mgf_raw_sequences
    )
    try:
        mztab_tokenized = tokenize_sequences(
            mztab_sequences, mztab_mods, mztab_mod_sites
        )
        mgf_tokenized = tokenize_sequences(
            mgf_sequences, mgf_mods, mgf_mod_sites
        )

        alphabet = Alphabet(TOKENS)
        metrics = calculate_metrics(mztab_tokenized, mgf_tokenized, alphabet)
    except Exception as e:
        logger.error(f"Error calculating metrics: {e}")
        return None

    return metrics


def extract_species_name(filename):
    """Extract species name from the filename."""
    base_name = os.path.basename(filename)
    species_name = os.path.splitext(base_name)[0]
    if species_name.endswith("_predictions"):
        species_name = species_name[:-12]
    if species_name.endswith("_reverse_false"):
        species_name = species_name[:-14]
    if species_name.endswith("_default"):
        species_name = species_name[:-8]
    return species_name


def process_prediction_folder(pred_dir, mgf_dir, output_csv):
    """Process all prediction files in a folder and create a CSV summary.

    Parameters
    ----------
    pred_dir : str
        Directory containing prediction mztab files
    mgf_dir : str
        Directory containing ground truth MGF files
    output_csv : str
        Path to output CSV file
    """
    mztab_files = glob.glob(os.path.join(pred_dir, "*.mztab"))

    if not mztab_files:
        logger.info(f"No mztab files found in {pred_dir}")
        return

    results = []

    for mztab_path in mztab_files:
        species_name = extract_species_name(mztab_path)
        mgf_path = os.path.join(mgf_dir, f"{species_name}.mgf")

        if not os.path.exists(mgf_path):
            logger.warning(
                f"Warning: Corresponding MGF file not found for {species_name}"
            )
            continue

        logger.info(f"Processing {species_name}...")
        metrics = process_file_pair(mztab_path, mgf_path)

        if metrics:
            metrics["species"] = species_name
            results.append(metrics)

    if results:
        df = pd.DataFrame(results)
        cols = df.columns.tolist()
        cols.remove("species")
        cols = ["species"] + cols
        df = df[cols]
        df.to_csv(output_csv, index=False)
        logger.info(f"Results saved to {output_csv}")
    else:
        logger.info("No results to save")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process prediction files and create metrics CSV"
    )
    parser.add_argument(
        "pred_dir", help="Directory containing prediction mztab files"
    )
    parser.add_argument(
        "--mgf_dir",
        default="/fs/home/lebedev/alphapeptseq/filtered_mgfs/mgf_files",
        help="Directory containing ground truth MGF files",
    )
    parser.add_argument("--output", help="Output CSV file path", required=True)

    args = parser.parse_args()

    process_prediction_folder(args.pred_dir, args.mgf_dir, args.output)
