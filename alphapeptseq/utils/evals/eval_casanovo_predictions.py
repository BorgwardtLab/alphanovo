"""
Script to process Casanovo predictions and calculate metrics.

This script processes Casanovo peptide sequence predictions and calculates various metrics
including accuracy, precision, recall, F1 score, and more.
"""

import argparse
from typing import Optional

import pandas as pd
from loguru import logger

from alphapeptseq.utils.evals.external_model_helpers import (
    extract_aa_sequence_and_mod_details,
    process_prediction_folder,
)


def load_casanovo_predictions(mztab_path: str) -> list[str]:
    """Load peptide sequences from Casanovo mztab file.

    Parameters
    ----------
    mztab_path : str
        Path to mztab file with predictions

    Returns
    -------
    list[str]
        List of peptide sequences
    """
    psh_line = None
    with open(mztab_path, "r") as f:
        for i, line in enumerate(f):
            if line.startswith("PSH"):
                psh_line = i
                break

    if psh_line is None:
        logger.error(f"Error: No PSH line found in {mztab_path}")
        return []

    df: pd.DataFrame = pd.read_csv(mztab_path, sep="\t", skiprows=psh_line)
    return df["sequence"].tolist()


def _load_casanovo_predictions_helper(
    pred_path: str,
) -> Optional[tuple[list[str], list[str], list[str], None]]:
    """Load and process Casanovo predictions."""
    raw_predictions = load_casanovo_predictions(pred_path)
    if not raw_predictions:
        return None

    sequences, mods, mod_sites = extract_aa_sequence_and_mod_details(raw_predictions)
    return sequences, mods, mod_sites, None


def main():
    """Main entry point for Casanovo prediction processing."""
    parser = argparse.ArgumentParser(description="Process Casanovo prediction files and create metrics CSV")
    parser.add_argument("pred_dir", help="Directory containing Casanovo mztab prediction files")
    parser.add_argument(
        "--mgf_dir",
        default="/fs/pool/pool-mann-borgwardt/alphapeptseq/casanovo/ninespecies/ninespecies_mgf/",
        help="Directory containing ground truth MGF files",
    )
    parser.add_argument("--output", help="Output CSV file path", required=True)
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level (default: INFO)",
    )

    args = parser.parse_args()

    process_prediction_folder(
        args.pred_dir,
        args.mgf_dir,
        args.output,
        ".mztab",
        _load_casanovo_predictions_helper,
    )


if __name__ == "__main__":
    main()
