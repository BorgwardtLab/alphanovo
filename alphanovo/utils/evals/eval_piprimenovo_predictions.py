"""
Script to process PiPrimeNovo predictions and calculate metrics.

This script processes PiPrimeNovo peptide sequence predictions (tab-separated files with the
columns: label, prediction, charge, score) and calculates metrics using the shared helper
functions in `external_model_helpers`.

The `label` column is expected to contain strings like ``Index=123,SourceFile=XYZ`` - the numeric
part after ``Index=`` is interpreted as the scan index so that predictions can be aligned with
the spectra in the corresponding MGF file. When a scan index is missing in the predictions,
empty placeholders are inserted to keep the alignment intact.
"""

import argparse
import re

import pandas as pd
import torch
from loguru import logger

from alphanovo.utils.evals.external_model_helpers import (
    export_prediction_folder,
    extract_aa_sequence_and_mod_details,
    process_prediction_folder,
)

pd.set_option("display.max_columns", None)


def load_piprimenovo_predictions(tsv_path: str) -> pd.DataFrame | None:
    """Load a TSV file produced by PiPrimeNovo.

    The expected columns are: ``label`` (e.g. ``Index=0,SourceFile=Sample``),
    ``prediction`` (raw peptide string), ``charge`` (integer), and ``score`` (float).
    If the file does not contain the required columns, *None* is returned.
    """
    try:
        df = pd.read_csv(tsv_path, sep="\t")
    except (FileNotFoundError, pd.errors.ParserError) as e:
        logger.error(f"Error reading {tsv_path}: {e}")
        return None

    required_cols = {"label", "prediction", "score"}
    if not required_cols.issubset(df.columns):
        logger.error(f"File {tsv_path} is missing required columns. Found columns: {list(df.columns)}")
        return None

    return df


def _extract_scan_indices(labels: pd.Series) -> list[int]:
    """Extract numeric scan indices from the *label* column.

    Each *label* entry should look like ``Index=123,SourceFile=…``. If the pattern
    cannot be parsed, ``-1`` is returned for that entry so that the caller can
    fall back appropriately.
    """
    scan_indices: list[int] = []
    for lbl in labels.astype(str):
        match = re.search(r"Index=(\d+)", lbl)
        if match:
            scan_indices.append(int(match.group(1)))
        else:
            scan_indices.append(-1)
    return scan_indices


def process_piprimenovo_predictions(tsv_path: str) -> tuple[list[str], list[float]]:
    """Align PiPrimeNovo predictions with scan indices.

    Parameters
    ----------
    tsv_path
        Path to the TSV file with predictions.

    Returns
    -------
    tuple[list[str], list[float]]
        Two equally long lists containing the peptide sequences and their
        corresponding confidence scores (place-holders are empty string / 0.0
        where no prediction is available for the scan).
    """
    df = load_piprimenovo_predictions(tsv_path)
    if df is None or df.empty:
        return [], []

    if "label" not in df.columns:
        logger.info(f"Loaded {len(df)} predictions from {tsv_path} (no alignment with scans performed)")
        return df["prediction"].tolist(), df["score"].astype(float).tolist()

    scan_indices = _extract_scan_indices(df["label"])
    valid_indices = [idx for idx in scan_indices if idx >= 0]

    # If no scan indices could be parsed, fall back to simple behaviour.
    if not valid_indices:
        logger.info(f"Loaded {len(df)} predictions from {tsv_path} (no alignment with scans performed)")
        return df["prediction"].tolist(), df["score"].astype(float).tolist()

    max_scan = max(valid_indices)
    sequences_full: list[str] = [""] * (max_scan + 1)
    conf_full: list[float] = [0.0] * (max_scan + 1)

    for seq, conf, idx in zip(df["prediction"], df["score"].astype(float), scan_indices, strict=False):
        if idx < 0:
            continue  # unparsable entry - skip alignment

        if sequences_full[idx]:
            logger.debug(f"Duplicate prediction for scan index {idx} - keeping the first occurrence.")
            continue

        sequences_full[idx] = seq
        conf_full[idx] = conf

    num_missing = sequences_full.count("")
    logger.info(
        f"Loaded {len(df)} predictions from {tsv_path}. "
        f"Inserted {num_missing} dummy sequence(s) for missing scans (total scans = {len(sequences_full)})."
    )

    return sequences_full, conf_full


def _load_piprimenovo_predictions_helper(
    pred_path: str,
) -> tuple[list[str], list[str], list[str], torch.Tensor | None] | None:
    """Load and transform PiPrimeNovo predictions into the common tuple format."""
    raw_sequences, conf_scores = process_piprimenovo_predictions(pred_path)
    if not raw_sequences:
        return None
    normalised_sequences: list[str] = [seq.replace("]-", "").replace("]", "").replace("[", "") for seq in raw_sequences]
    sequences, mods, mod_sites = extract_aa_sequence_and_mod_details(normalised_sequences)

    conf_tensor = None
    if conf_scores and len(conf_scores) == len(sequences):
        conf_tensor = torch.tensor(conf_scores, dtype=torch.float32)

    return sequences, mods, mod_sites, conf_tensor


def main() -> None:
    """Entry point for evaluating PiPrimeNovo predictions."""
    parser = argparse.ArgumentParser(
        description="Process PiPrimeNovo prediction files and create a metrics CSV",
    )
    parser.add_argument("pred_dir", help="Directory containing PiPrimeNovo prediction files")
    parser.add_argument(
        "--mgf_dir",
        default="/fs/pool/pool-mann-borgwardt/alphanovo/piprimenovo/ninespecies/ninespecies_mgf/",
        help="Directory containing ground truth MGF files",
    )
    parser.add_argument("--output", help="Output CSV file path", required=True)
    parser.add_argument(
        "--export-tokenized-only",
        action="store_true",
        help="Only export tokenized predictions, skip metrics calculation",
    )
    parser.add_argument(
        "--export-tokenized-with-metrics",
        action="store_true",
        help="Export tokenized predictions in addition to metrics calculation",
    )
    parser.add_argument(
        "--output-tokenized",
        help="Output path for tokenized predictions CSV (required if --export-tokenized-only or --export-tokenized-with-metrics is used)",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level (default: INFO)",
    )

    args = parser.parse_args()
    logger.remove()
    logger.add(lambda msg: print(msg, end=""), level=args.log_level)

    if (args.export_tokenized_only or args.export_tokenized_with_metrics) and not args.output_tokenized:
        parser.error("--output-tokenized is required when using export options")

    if args.export_tokenized_only:
        export_prediction_folder(
            args.pred_dir,
            args.mgf_dir,
            args.output_tokenized,
            ".tsv",
            _load_piprimenovo_predictions_helper,
        )
        return

    process_prediction_folder(
        args.pred_dir,
        args.mgf_dir,
        args.output,
        ".tsv",
        _load_piprimenovo_predictions_helper,
    )

    if args.export_tokenized_with_metrics:
        export_prediction_folder(
            args.pred_dir,
            args.mgf_dir,
            args.output_tokenized,
            ".tsv",
            _load_piprimenovo_predictions_helper,
        )


if __name__ == "__main__":
    main()
