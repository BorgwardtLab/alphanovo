#!/usr/bin/env python3
"""Convert predicted spectral libraries (dense format) to AlphaNovo flat format.

Predicted spectral libraries from tools like Prosit/AlphaBase store fragments in
a dense matrix format (fragment_mz_df + fragment_intensity_df with 24 ion-type
columns).  AlphaNovo expects the flat SpecLibFlat format where each fragment is a
single row with ``mz`` and ``intensity`` columns, indexed by
``flat_frag_start_idx`` / ``flat_frag_stop_idx`` in the precursor table.

This script converts from dense to flat, computing any missing columns
(``precursor_mz``, ``spec_idx``, ``rt``, ``rt_norm``) along the way.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from alphabase.peptide.fragment import flatten_fragments
from alphabase.spectral_library.base import SpecLibBase
from loguru import logger


def _save_flat_hdf(
    path: Path,
    precursor_df: pd.DataFrame,
    fragment_df: pd.DataFrame,
) -> None:
    """Save precursor and fragment DataFrames as a flat HDF spectral library.

    Writes the exact HDF structure AlphaNovo expects::

        library/precursor_df/<column>   -- one dataset per precursor column
        library/fragment_df/mz          -- flat fragment m/z array
        library/fragment_df/intensity   -- flat fragment intensity array

    Parameters
    ----------
    path : Path
        Output HDF file path.
    precursor_df : pd.DataFrame
        Precursor table (must include ``flat_frag_start_idx`` etc.).
    fragment_df : pd.DataFrame
        Fragment table with ``mz`` and ``intensity`` columns.
    """
    with h5py.File(path, "w") as f:
        prec_grp = f.create_group("library/precursor_df")
        for col in precursor_df.columns:
            data = precursor_df[col].to_numpy()
            if data.dtype == object:
                data = data.astype("S")
            prec_grp.create_dataset(col, data=data)

        frag_grp = f.create_group("library/fragment_df")
        frag_grp.create_dataset("mz", data=fragment_df["mz"].values)
        frag_grp.create_dataset("intensity", data=fragment_df["intensity"].values)


def convert_single_file(
    input_path: Path,
    output_path: Path,
    min_fragment_intensity: float = 0.001,
    keep_top_k_fragments: int = 200,
) -> None:
    """Convert a single dense predicted library to flat format.

    Parameters
    ----------
    input_path : Path
        Path to the input dense HDF spectral library.
    output_path : Path
        Path where the converted flat HDF will be saved.
    min_fragment_intensity : float
        Minimum fragment intensity to retain during flattening.
    keep_top_k_fragments : int
        Maximum number of fragments to keep per precursor.
    """
    logger.info(f"Loading {input_path}")
    lib = SpecLibBase()
    lib.load_hdf(str(input_path), load_mod_seq=False)

    precursor_df = lib.precursor_df.copy()

    # Compute precursor_mz from sequence + charge + mods
    lib.calc_precursor_mz()
    precursor_df["precursor_mz"] = lib.precursor_df["precursor_mz"]

    # Add spec_idx (per-file, 0-indexed)
    precursor_df["spec_idx"] = np.arange(len(precursor_df), dtype=int)

    # Map rt_norm_pred -> rt_norm if present
    if "rt_norm_pred" in precursor_df.columns and "rt_norm" not in precursor_df.columns:
        precursor_df["rt_norm"] = precursor_df["rt_norm_pred"]
    if "rt" not in precursor_df.columns:
        precursor_df["rt"] = 0.0

    # Flatten fragments: dense (matrix) -> flat (mz, intensity pairs)
    logger.info(
        f"Flattening {len(lib.fragment_mz_df)} fragment rows "
        f"(min_intensity={min_fragment_intensity}, top_k={keep_top_k_fragments})"
    )
    precursor_df, fragment_df = flatten_fragments(
        precursor_df,
        lib.fragment_mz_df,
        lib.fragment_intensity_df,
        min_fragment_intensity=min_fragment_intensity,
        keep_top_k_fragments=keep_top_k_fragments,
        custom_columns=[],
    )

    # flatten_fragments already creates flat_frag_start_idx / flat_frag_stop_idx;
    # drop the old dense-format pointers to avoid duplicate columns.
    precursor_df = precursor_df.drop(columns=["frag_start_idx", "frag_stop_idx"], errors="ignore")

    # Save as HDF in the flat structure AlphaNovo expects:
    #   library/precursor_df/<col>  for each precursor column
    #   library/fragment_df/mz      flat fragment m/z values
    #   library/fragment_df/intensity flat fragment intensities
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".hdf.tmp")
    _save_flat_hdf(tmp_path, precursor_df, fragment_df[["mz", "intensity"]])
    tmp_path.rename(output_path)

    logger.info(f"Saved flat lib: {len(precursor_df)} precursors, {len(fragment_df)} fragments -> {output_path}")


def main() -> None:
    """Entry point for the conversion CLI."""
    parser = argparse.ArgumentParser(description="Convert dense predicted spectral libraries to AlphaNovo flat format.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with dense HDF files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for converted flat HDF files.")
    parser.add_argument(
        "--min-fragment-intensity",
        type=float,
        default=0.001,
        help="Minimum fragment intensity to retain (default: 0.001).",
    )
    parser.add_argument(
        "--keep-top-k-fragments",
        type=int,
        default=200,
        help="Max fragments per precursor (default: 200).",
    )
    parser.add_argument(
        "--file-index",
        type=int,
        default=None,
        help="Process only this file index (0-based, for SLURM array jobs).",
    )
    args = parser.parse_args()

    hdf_files = sorted(args.input_dir.glob("*.hdf"))
    if not hdf_files:
        logger.error(f"No .hdf files found in {args.input_dir}")
        return

    if args.file_index is not None:
        if args.file_index >= len(hdf_files):
            logger.error(f"File index {args.file_index} out of range (0-{len(hdf_files) - 1})")
            return
        hdf_files = [hdf_files[args.file_index]]

    logger.info(f"Processing {len(hdf_files)} file(s)")
    for hdf_file in hdf_files:
        output_path = args.output_dir / hdf_file.name
        if output_path.exists():
            logger.info(f"Skipping {hdf_file.name} (already converted)")
            continue
        convert_single_file(
            hdf_file,
            output_path,
            min_fragment_intensity=args.min_fragment_intensity,
            keep_top_k_fragments=args.keep_top_k_fragments,
        )


if __name__ == "__main__":
    main()
