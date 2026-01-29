#!/usr/bin/env python3
"""Filter predictions and spectra for Prosit compatibility.

This script removes spectra whose predictions contain modifications
that Prosit cannot handle.
"""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl

# Prosit invalid tokens - modifications it cannot predict
INVALID_PROSIT_TOKENS = [
    r"\+25\.98",
    "UNIMOD:7",  # Deamidation
    "UNIMOD:21",  # Phosphorylation
    "UNIMOD:1",  # Acetylation
    "UNIMOD:5",  # Carbamylation
    "UNIMOD:385",  # Ammonia-loss
]

# Prosit only supports: C[UNIMOD:4] (carbamidomethyl) and M[UNIMOD:35] (oxidation)
# Unmodified cysteine is not allowed
UNMODIFIED_CYSTEINE_PATTERN = re.compile(r"C(?!\[)")


def get_peptide_length(peptide: str) -> int:
    """Get the number of amino acids in a peptide (excluding modifications).

    Parameters
    ----------
    peptide : str
        Peptide sequence with modifications.

    Returns
    -------
    int
        Number of amino acids.
    """
    # Count uppercase letters (amino acids), ignoring modifications in brackets
    return sum(1 for c in peptide if c.isupper())


def has_invalid_prosit_token(peptide: str | None, max_length: int = 30) -> bool:
    """Check if a peptide contains invalid Prosit tokens or exceeds length limit.

    Parameters
    ----------
    peptide : str | None
        Peptide sequence with modifications.
    max_length : int
        Maximum allowed peptide length (default 30 for Prosit).

    Returns
    -------
    bool
        True if peptide contains invalid tokens or is too long.
    """
    if peptide is None or not isinstance(peptide, str):
        return True

    # Check peptide length (Prosit max is 30)
    if get_peptide_length(peptide) > max_length:
        return True

    # Check for invalid UNIMOD modifications
    for token in INVALID_PROSIT_TOKENS:
        if re.search(token, peptide):
            return True

    # Check for unmodified cysteine
    return bool(UNMODIFIED_CYSTEINE_PATTERN.search(peptide))


def filter_predictions_for_prosit(
    predictions_path: Path,
    output_path: Path,
    *,
    beam_columns: list[str] | None = None,
) -> tuple[int, int, set[str]]:
    """Filter predictions to remove Prosit-incompatible peptides.

    Parameters
    ----------
    predictions_path : Path
        Path to predictions CSV.
    output_path : Path
        Output path for filtered predictions.
    beam_columns : list[str] | None
        Column names containing beam predictions.
        If None, auto-detects preds_beam_* columns.

    Returns
    -------
    tuple[int, int, set[str]]
        Original count, filtered count, and set of removed spectrum IDs.
    """
    print(f"Loading predictions from {predictions_path}")
    df = pl.read_csv(predictions_path)
    original_count = len(df)

    # Auto-detect beam columns if not provided
    if beam_columns is None:
        beam_columns = ["preds"] + [
            col for col in df.columns if col.startswith("preds_beam_") and "log" not in col.lower()
        ]

    print(f"Checking columns: {beam_columns}")

    # Check each row for invalid tokens in any beam prediction
    def row_has_invalid(row: dict) -> bool:
        return any(col in row and has_invalid_prosit_token(row[col]) for col in beam_columns)

    # Mark rows with invalid predictions
    invalid_mask = [row_has_invalid(row) for row in df.iter_rows(named=True)]

    # Get spectrum IDs to remove
    removed_spectrum_ids = set(df.filter(pl.Series(invalid_mask))["spectrum_id"].to_list())

    # Filter to keep only valid rows
    df_filtered = df.filter(~pl.Series(invalid_mask))
    filtered_count = len(df_filtered)

    print(f"Original: {original_count}, After filtering: {filtered_count}")
    print(
        f"Removed: {original_count - filtered_count} ({100 * (original_count - filtered_count) / original_count:.2f}%)"
    )

    # Save filtered predictions
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_filtered.write_csv(output_path)
    print(f"Saved filtered predictions to {output_path}")

    return original_count, filtered_count, removed_spectrum_ids


def filter_spectra(
    spectra_path: Path,
    output_path: Path,
    valid_spectrum_ids: set[str],
) -> tuple[int, int]:
    """Filter spectra to keep only those with valid predictions.

    Parameters
    ----------
    spectra_path : Path
        Path to spectra parquet file.
    output_path : Path
        Output path for filtered spectra.
    valid_spectrum_ids : set[str]
        Set of spectrum IDs to keep.

    Returns
    -------
    tuple[int, int]
        Original count and filtered count.
    """
    print(f"Loading spectra from {spectra_path}")
    df = pl.read_parquet(spectra_path)
    original_count = len(df)

    # Filter to keep only spectra with valid predictions
    df_filtered = df.filter(pl.col("spectrum_id").is_in(valid_spectrum_ids))
    filtered_count = len(df_filtered)

    print(f"Spectra - Original: {original_count}, After filtering: {filtered_count}")

    # Save filtered spectra
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_filtered.write_parquet(output_path)
    print(f"Saved filtered spectra to {output_path}")

    return original_count, filtered_count


def main(
    predictions_path: str,
    spectra_path: str,
    output_dir: str,
) -> None:
    """Filter predictions and spectra for Prosit compatibility.

    Parameters
    ----------
    predictions_path : str
        Path to predictions CSV.
    spectra_path : str
        Path to spectra parquet file.
    output_dir : str
        Output directory for filtered files.
    """
    predictions_path = Path(predictions_path)
    spectra_path = Path(spectra_path)
    output_dir = Path(output_dir)

    # Filter predictions
    filtered_preds_path = output_dir / "predictions_prosit_compatible.csv"
    orig_preds, filt_preds, removed_ids = filter_predictions_for_prosit(predictions_path, filtered_preds_path)

    # Get valid spectrum IDs (those not removed)
    all_spectrum_ids = set(pl.read_csv(predictions_path)["spectrum_id"].to_list())
    valid_spectrum_ids = all_spectrum_ids - removed_ids

    # Filter spectra
    filtered_spectra_path = output_dir / "spectra_prosit_compatible.parquet"
    filter_spectra(spectra_path, filtered_spectra_path, valid_spectrum_ids)

    print("\n=== Summary ===")
    print(f"Predictions: {orig_preds} -> {filt_preds} ({100 * filt_preds / orig_preds:.1f}% retained)")
    print(f"Output predictions: {filtered_preds_path}")
    print(f"Output spectra: {filtered_spectra_path}")


if __name__ == "__main__":
    import typer

    typer.run(main)
