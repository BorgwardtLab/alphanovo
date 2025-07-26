"""
Script to process Casanovo predictions and calculate metrics.

This script processes Casanovo peptide sequence predictions in either numeric mass-shift or
ProForma notation (e.g., "VM[Oxidation]QYFLK") and calculates various metrics including
accuracy, precision, recall, F1 score, and more.
"""

import argparse
import re

import pandas as pd
from loguru import logger

from alphanovo.utils.evals.external_model_helpers import extract_aa_sequence_and_mod_details, process_prediction_folder


def load_casanovo_predictions(mztab_path: str) -> pd.DataFrame | None:
    """Load peptide sequences from Casanovo mztab file.

    Parameters
    ----------
    mztab_path : str
        Path to mztab file with predictions

    Returns
    -------
    pd.DataFrame | None
        DataFrame with predictions or None if the file is invalid
    """
    psh_line = None
    with open(mztab_path) as f:
        for i, line in enumerate(f):
            if line.startswith("PSH"):
                psh_line = i
                break

    if psh_line is None:
        logger.error(f"Error: No PSH line found in {mztab_path}")
        return None

    df: pd.DataFrame = pd.read_csv(mztab_path, sep="\t", skiprows=psh_line)

    return df


def process_casanovo_predictions(mztab_path: str) -> list[str]:
    """
    Load peptide sequences from a Casanovo mztab file and align them with scan indices.

    This function reads peptide predictions and aligns them to their corresponding
    scan numbers. If a scan number is missing in the predictions, an empty string
    is inserted into the returned list, ensuring that the list length matches the
    highest scan number.

    Parameters
    ----------
    mztab_path : str
        Path to the mztab file with predictions.

    Returns
    -------
    list[str]
        A list of peptide sequences aligned by scan index. Empty strings are used
        as placeholders for scans without a corresponding prediction.
    """
    df = load_casanovo_predictions(mztab_path)

    if df is None:
        return []

    if "sequence" not in df.columns:
        return []

    if "spectra_ref" not in df.columns:
        logger.info(f"Loaded {len(df)} predictions from {mztab_path} (no alignment with scans performed)")
        return df["sequence"].tolist()

    spectra_refs = df["spectra_ref"].astype(str)

    # Extract numeric scan index from strings like "ms_run[1]:index=123".
    scan_indices: list[int] = []
    for ref in spectra_refs:
        match = re.search(r"index=(\d+)", ref)
        if match:
            scan_indices.append(int(match.group(1)))
        else:
            scan_indices.append(-1)  # mark unparsable entries

    # Determine the total number of scans we need to cover.
    valid_indices = [idx for idx in scan_indices if idx >= 0]

    # If extraction failed for every entry we fall back to the simple behaviour.
    if not valid_indices:
        logger.info(f"Loaded {len(df)} predictions from {mztab_path} (no alignment with scans performed)")
        return df["sequence"].tolist()

    max_scan = max(valid_indices)

    sequences_full: list[str] = [""] * (max_scan + 1)
    for seq, idx in zip(df["sequence"], scan_indices, strict=False):
        if idx < 0:
            continue  # skip unparsable

        if sequences_full[idx]:
            logger.debug(f"Duplicate prediction for scan index {idx} - keeping the first occurrence.")
            continue

        sequences_full[idx] = seq

    num_missing = sequences_full.count("")
    logger.info(
        f"Loaded {len(df)} predictions from {mztab_path}. "
        f"Inserted {num_missing} dummy sequence(s) for missing scans (total scans = {len(sequences_full)})."
    )
    return sequences_full


def _load_casanovo_predictions_helper(
    pred_path: str,
) -> tuple[list[str], list[str], list[str], None] | None:
    """Load and process Casanovo predictions."""
    raw_predictions = process_casanovo_predictions(pred_path)
    if not raw_predictions:
        return None

    sequences, mods, mod_sites = extract_aa_sequence_and_mod_details(raw_predictions)
    return sequences, mods, mod_sites, None


def main() -> None:
    """Main entry point for Casanovo prediction processing."""
    parser = argparse.ArgumentParser(description="Process Casanovo prediction files and create metrics CSV")
    parser.add_argument("pred_dir", help="Directory containing Casanovo mztab prediction files")
    parser.add_argument(
        "--mgf_dir",
        default="/fs/pool/pool-mann-borgwardt/alphanovo/casanovo/ninespecies/ninespecies_mgf/",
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
