#!/usr/bin/env python3
"""Winnow scoring utilities for benchmark.

This module provides utilities to:
1. Convert HDF spectral libraries to formats Winnow can use
2. Convert search engine results (HDF) to mzTab format for Winnow
3. Prepare InstaNovo predictions for Winnow scoring
4. Run Winnow FDR estimation on both search engine and de novo results

Winnow expects:
- Spectrum data in Parquet/IPC format (m/z arrays, intensities, metadata)
- Predictions in InstaNovo CSV format OR mzTab format
"""

from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


def extract_spectra_from_hdf(
    hdf_path: Path,
    output_path: Path,
) -> int:
    """Extract spectrum data from HDF file to Parquet format for Winnow.

    Parameters
    ----------
    hdf_path : Path
        Path to the HDF file containing spectral library.
    output_path : Path
        Output path for the Parquet file.

    Returns
    -------
    int
        Number of spectra extracted.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(hdf_path, "r") as f:
        precursor_df = f["library/precursor_df"]
        fragment_df = f["library/fragment_df"]

        n_spectra = len(precursor_df["precursor_mz"])
        logger.info(f"Processing {n_spectra} spectra from {hdf_path}")

        # Extract precursor-level data
        charges = precursor_df["charge"][:]
        precursor_mzs = precursor_df["precursor_mz"][:]
        rts = precursor_df["rt"][:]
        scan_ids = precursor_df["scan_id"][:] if "scan_id" in precursor_df else np.arange(n_spectra)

        # Handle source file extraction
        if "source_file" in precursor_df:
            source_files = [s.decode() if isinstance(s, bytes) else s for s in precursor_df["source_file"][:]]
        elif "raw_name" in precursor_df:
            source_files = [s.decode() if isinstance(s, bytes) else s for s in precursor_df["raw_name"][:]]
        else:
            source_files = [hdf_path.stem] * n_spectra

        # Get fragment indices
        frag_start_idx = precursor_df["flat_frag_start_idx"][:]
        frag_stop_idx = precursor_df["flat_frag_stop_idx"][:]

        # Extract fragment m/z and intensity arrays
        all_frag_mz = fragment_df["mz"][:]
        all_frag_int = fragment_df["intensity"][:]

        # Build spectrum records
        records = []
        for i in range(n_spectra):
            start_idx = frag_start_idx[i]
            stop_idx = frag_stop_idx[i]

            mz_array = all_frag_mz[start_idx:stop_idx].tolist()
            int_array = all_frag_int[start_idx:stop_idx].tolist()

            records.append(
                {
                    "scan_number": int(scan_ids[i]),
                    "precursor_mz": float(precursor_mzs[i]),
                    "precursor_charge": int(charges[i]),
                    "retention_time": float(rts[i]),
                    "mz_array": mz_array,
                    "intensity_array": int_array,
                    "experiment_name": source_files[i],
                    "spectrum_id": f"{source_files[i]}:{scan_ids[i]}",
                }
            )

    # Create DataFrame and save as Parquet
    df = pd.DataFrame(records)

    # Convert list columns to pyarrow arrays for efficient storage
    table = pa.Table.from_pandas(df)
    pq.write_table(table, output_path)

    logger.info(f"Saved {len(df)} spectra to {output_path}")
    return len(df)


def convert_search_results_to_mztab(
    hdf_path: Path,
    output_path: Path,
    *,
    score_column: str = "score",
) -> int:
    """Convert search engine results from HDF to mzTab format for Winnow.

    Parameters
    ----------
    hdf_path : Path
        Path to HDF file with search engine results.
    output_path : Path
        Output path for mzTab file.
    score_column : str, optional
        Name of the score column in HDF, by default "score".

    Returns
    -------
    int
        Number of PSMs converted.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(hdf_path, "r") as f:
        precursor_df = f["library/precursor_df"]

        # Extract data
        sequences = [s.decode() if isinstance(s, bytes) else s for s in precursor_df["sequence"][:]]
        charges = precursor_df["charge"][:]
        precursor_mzs = precursor_df["precursor_mz"][:]
        rts = precursor_df["rt"][:]
        scores = precursor_df[score_column][:] if score_column in precursor_df else np.zeros(len(sequences))

        # Handle modifications
        mods = [s.decode() if isinstance(s, bytes) else s for s in precursor_df["mods"][:]]
        mod_sites = [s.decode() if isinstance(s, bytes) else s for s in precursor_df["mod_sites"][:]]

        # Get spectrum identifiers
        if "raw_name" in precursor_df:
            raw_names = [s.decode() if isinstance(s, bytes) else s for s in precursor_df["raw_name"][:]]
        else:
            raw_names = [hdf_path.stem] * len(sequences)

        if "spec_idx" in precursor_df:
            spec_indices = precursor_df["spec_idx"][:]
        else:
            spec_indices = np.arange(len(sequences))

    # Filter out empty sequences
    valid_mask = [bool(seq) for seq in sequences]
    n_valid = sum(valid_mask)

    logger.info(f"Found {n_valid}/{len(sequences)} valid PSMs with sequences")

    # Build mzTab-style DataFrame
    records = []
    for seq, charge, mz, rt, score, mod, mod_site, raw_name, spec_idx in zip(
        sequences, charges, precursor_mzs, rts, scores, mods, mod_sites, raw_names, spec_indices, strict=True
    ):
        if not seq:
            continue

        # Convert modifications to ProForma-style notation
        modified_sequence = _apply_modifications(seq, mod, mod_site)

        records.append(
            {
                "sequence": seq,
                "modified_sequence": modified_sequence,
                "charge": int(charge),
                "precursor_mz": float(mz),
                "retention_time": float(rt),
                "search_engine_score": float(score),
                "spectra_ref": f"ms_run[1]:scan={spec_idx}",
                "experiment_name": raw_name,
                "spectrum_id": f"{raw_name}:{spec_idx}",
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False, sep="\t")

    logger.info(f"Saved {len(df)} PSMs to {output_path}")
    return len(df)


def convert_search_results_to_instanovo_format(
    hdf_path: Path,
    output_path: Path,
    *,
    score_column: str = "score",
) -> int:
    """Convert search engine results to InstaNovo-compatible CSV format for Winnow.

    This format is compatible with Winnow's InstaNovo data loader.

    Parameters
    ----------
    hdf_path : Path
        Path to HDF file with search engine results.
    output_path : Path
        Output path for CSV file.
    score_column : str, optional
        Name of the score column in HDF, by default "score".

    Returns
    -------
    int
        Number of PSMs converted.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(hdf_path, "r") as f:
        precursor_df = f["library/precursor_df"]

        # Extract data
        sequences = [s.decode() if isinstance(s, bytes) else s for s in precursor_df["sequence"][:]]
        charges = precursor_df["charge"][:]
        precursor_mzs = precursor_df["precursor_mz"][:]
        scores = precursor_df[score_column][:] if score_column in precursor_df else np.zeros(len(sequences))

        # Handle modifications
        mods = [s.decode() if isinstance(s, bytes) else s for s in precursor_df["mods"][:]]
        mod_sites = [s.decode() if isinstance(s, bytes) else s for s in precursor_df["mod_sites"][:]]

        # Get spectrum identifiers
        if "raw_name" in precursor_df:
            raw_names = [s.decode() if isinstance(s, bytes) else s for s in precursor_df["raw_name"][:]]
        else:
            raw_names = [hdf_path.stem] * len(sequences)

        if "spec_idx" in precursor_df:
            spec_indices = precursor_df["spec_idx"][:]
        else:
            spec_indices = np.arange(len(sequences))

    # Build InstaNovo-compatible DataFrame
    records = []
    for i, (seq, charge, mz, score, mod, mod_site, raw_name, spec_idx) in enumerate(
        zip(sequences, charges, precursor_mzs, scores, mods, mod_sites, raw_names, spec_indices, strict=True)
    ):
        if not seq:
            continue

        # Convert modifications to UNIMOD format
        modified_sequence = _apply_modifications_unimod(seq, mod, mod_site)

        # Convert score to log probability (normalize roughly)
        # Search engine scores are typically positive, convert to log-prob scale
        log_prob = -float(score) / 10.0 if score > 0 else -10.0

        # Tokenize sequence
        tokens = _tokenize_sequence(modified_sequence)

        records.append(
            {
                "experiment_name": raw_name,
                "scan_number": int(spec_idx),
                "spectrum_id": f"{raw_name}:{spec_idx}",
                "precursor_mz": float(mz),
                "precursor_charge": int(charge),
                "prediction_id": i,
                "predictions": modified_sequence,
                "log_probs": log_prob,
                "token_log_probs": "",
                "group": "search_engine",
                "instanovo_predictions": str(tokens),
                "instanovo_prediction_log_probability": log_prob,
                "instanovo_prediction_token_log_probabilities": str([log_prob / len(tokens)] * len(tokens)),
                "predictions_tokenised": ", ".join(tokens),
                "delta_mass_ppm": 0.0,
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)

    logger.info(f"Saved {len(df)} PSMs to {output_path}")
    return len(df)


def _apply_modifications(sequence: str, mods: str, mod_sites: str) -> str:
    """Apply modifications to sequence in ProForma notation.

    Parameters
    ----------
    sequence : str
        Plain amino acid sequence.
    mods : str
        Modification names (comma-separated).
    mod_sites : str
        Modification sites (comma-separated).

    Returns
    -------
    str
        Modified sequence in ProForma notation.
    """
    if not mods or not mod_sites:
        return sequence

    # Parse modifications
    mod_list = [m.strip() for m in mods.split(";") if m.strip()]
    site_list = [s.strip() for s in mod_sites.split(";") if s.strip()]

    if len(mod_list) != len(site_list):
        return sequence

    # Build modified sequence
    seq_list = list(sequence)
    # Process in reverse order to maintain indices
    modifications = sorted(
        zip(site_list, mod_list, strict=False), key=lambda x: int(x[0]) if x[0].isdigit() else 0, reverse=True
    )

    for site, mod in modifications:
        if site.isdigit():
            idx = int(site) - 1  # 1-indexed to 0-indexed
            if 0 <= idx < len(seq_list):
                seq_list[idx] = f"{seq_list[idx]}[{mod}]"

    return "".join(seq_list)


def _apply_modifications_unimod(sequence: str, mods: str, mod_sites: str) -> str:
    """Apply modifications to sequence in UNIMOD notation.

    Parameters
    ----------
    sequence : str
        Plain amino acid sequence.
    mods : str
        Modification names.
    mod_sites : str
        Modification sites.

    Returns
    -------
    str
        Modified sequence with UNIMOD notation.
    """
    # Common modification mapping to UNIMOD
    mod_mapping = {
        "Carbamidomethyl": "UNIMOD:4",
        "Oxidation": "UNIMOD:35",
        "Phospho": "UNIMOD:21",
        "Acetyl": "UNIMOD:1",
        "Deamidated": "UNIMOD:7",
    }

    if not mods or not mod_sites:
        return sequence

    # Parse modifications
    mod_list = [m.strip() for m in mods.split(";") if m.strip()]
    site_list = [s.strip() for s in mod_sites.split(";") if s.strip()]

    if len(mod_list) != len(site_list):
        return sequence

    # Build modified sequence
    seq_list = list(sequence)
    modifications = sorted(
        zip(site_list, mod_list, strict=False),
        key=lambda x: int(x[0]) if x[0].isdigit() else 0,
        reverse=True,
    )

    for site, mod in modifications:
        if site.isdigit():
            idx = int(site) - 1
            if 0 <= idx < len(seq_list):
                unimod = mod_mapping.get(mod, f"UNIMOD:{mod}")
                seq_list[idx] = f"{seq_list[idx]}[{unimod}]"

    return "".join(seq_list)


def _tokenize_sequence(sequence: str) -> list[str]:
    """Tokenize a modified sequence into amino acid tokens.

    Parameters
    ----------
    sequence : str
        Potentially modified sequence.

    Returns
    -------
    list[str]
        List of tokens (amino acids with modifications).
    """
    tokens = []
    i = 0
    while i < len(sequence):
        if sequence[i].isupper():
            token = sequence[i]
            # Check for modification
            if i + 1 < len(sequence) and sequence[i + 1] == "[":
                # Find closing bracket
                bracket_end = sequence.find("]", i + 1)
                if bracket_end != -1:
                    token = sequence[i : bracket_end + 1]
                    i = bracket_end + 1
                    tokens.append(token)
                    continue
            tokens.append(token)
        i += 1
    return tokens


def merge_hdf_spectra_files(
    hdf_paths: list[Path],
    output_path: Path,
) -> int:
    """Merge multiple HDF spectrum files into a single Parquet file.

    Parameters
    ----------
    hdf_paths : list[Path]
        List of HDF files to merge.
    output_path : Path
        Output Parquet file path.

    Returns
    -------
    int
        Total number of spectra merged.
    """
    all_records = []

    for hdf_path in hdf_paths:
        logger.info(f"Processing {hdf_path}")

        with h5py.File(hdf_path, "r") as f:
            precursor_df = f["library/precursor_df"]
            fragment_df = f["library/fragment_df"]

            n_spectra = len(precursor_df["precursor_mz"])

            charges = precursor_df["charge"][:]
            precursor_mzs = precursor_df["precursor_mz"][:]
            rts = precursor_df["rt"][:]
            scan_ids = precursor_df["scan_id"][:] if "scan_id" in precursor_df else np.arange(n_spectra)

            if "source_file" in precursor_df:
                source_files = [s.decode() if isinstance(s, bytes) else s for s in precursor_df["source_file"][:]]
            else:
                source_files = [hdf_path.stem] * n_spectra

            frag_start_idx = precursor_df["flat_frag_start_idx"][:]
            frag_stop_idx = precursor_df["flat_frag_stop_idx"][:]

            all_frag_mz = fragment_df["mz"][:]
            all_frag_int = fragment_df["intensity"][:]

            for i in range(n_spectra):
                start_idx = frag_start_idx[i]
                stop_idx = frag_stop_idx[i]

                all_records.append(
                    {
                        "scan_number": int(scan_ids[i]),
                        "precursor_mz": float(precursor_mzs[i]),
                        "precursor_charge": int(charges[i]),
                        "retention_time": float(rts[i]),
                        "mz_array": all_frag_mz[start_idx:stop_idx].tolist(),
                        "intensity_array": all_frag_int[start_idx:stop_idx].tolist(),
                        "experiment_name": source_files[i],
                        "spectrum_id": f"{source_files[i]}:{scan_ids[i]}",
                    }
                )

    df = pd.DataFrame(all_records)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    table = pa.Table.from_pandas(df)
    pq.write_table(table, output_path)

    logger.info(f"Merged {len(df)} spectra from {len(hdf_paths)} files to {output_path}")
    return len(df)


def prepare_winnow_inputs(
    spectra_hdf_dir: Path,
    search_results_hdf: Path | None,
    instanovo_predictions: Path | None,
    output_dir: Path,
) -> dict[str, Path]:
    """Prepare all inputs needed for Winnow scoring.

    Parameters
    ----------
    spectra_hdf_dir : Path
        Directory containing HDF files with spectral data.
    search_results_hdf : Path | None
        Path to HDF file with search engine results.
    instanovo_predictions : Path | None
        Path to InstaNovo predictions CSV.
    output_dir : Path
        Output directory for prepared files.

    Returns
    -------
    dict[str, Path]
        Dictionary with paths to prepared files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}

    # 1. Merge and convert spectra to Parquet
    hdf_files = sorted(spectra_hdf_dir.glob("*.hdf"))
    if hdf_files:
        spectra_parquet = output_dir / "spectra.parquet"
        merge_hdf_spectra_files(hdf_files, spectra_parquet)
        outputs["spectra"] = spectra_parquet

    # 2. Convert search engine results if provided
    if search_results_hdf and search_results_hdf.exists():
        search_csv = output_dir / "search_engine_predictions.csv"
        convert_search_results_to_instanovo_format(search_results_hdf, search_csv)
        outputs["search_predictions"] = search_csv

    # 3. Copy/link InstaNovo predictions if provided
    if instanovo_predictions and instanovo_predictions.exists():
        outputs["instanovo_predictions"] = instanovo_predictions

    return outputs


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Example usage
    if len(sys.argv) > 1:
        cmd = sys.argv[1]

        if cmd == "extract-spectra" and len(sys.argv) >= 4:
            hdf_path = Path(sys.argv[2])
            output_path = Path(sys.argv[3])
            extract_spectra_from_hdf(hdf_path, output_path)

        elif cmd == "convert-search" and len(sys.argv) >= 4:
            hdf_path = Path(sys.argv[2])
            output_path = Path(sys.argv[3])
            convert_search_results_to_instanovo_format(hdf_path, output_path)

        elif cmd == "merge-spectra" and len(sys.argv) >= 4:
            hdf_dir = Path(sys.argv[2])
            output_path = Path(sys.argv[3])
            hdf_files = sorted(hdf_dir.glob("*.hdf"))
            merge_hdf_spectra_files(hdf_files, output_path)

        else:
            print("Usage:")
            print("  python winnow_scoring.py extract-spectra <hdf_file> <output.parquet>")
            print("  python winnow_scoring.py convert-search <search_hdf> <output.csv>")
            print("  python winnow_scoring.py merge-spectra <hdf_dir> <output.parquet>")
    else:
        print("Winnow scoring utilities")
        print("Run with --help for usage")
