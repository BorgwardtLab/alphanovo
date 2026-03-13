"""Convert Winnow HuggingFace parquet files to AlphaNovo-compatible HDF5.

Reads a Winnow parquet file containing spectral data (mz_array,
intensity_array, precursor metadata) and writes one or more HDF5 files
in the ``SpecLibFlat`` format that AlphaNovo's inference pipeline expects.

Column mapping
--------------
====================  ==================  ====================================
Parquet               HDF                 Notes
====================  ==================  ====================================
precursor_charge      charge              Direct
precursor_mass+charge precursor_mz        ``(mass + charge * PROTON) / charge``
retention_time        rt                  Direct
—                     rt_norm             ``rt / max(rt)`` per output file
sequence              sequence            For metric computation
—                     mods                Empty string
—                     mod_sites           Empty string
len(sequence)         nAA                 Amino-acid count (ignoring mods)
row index             spec_idx            Monotonic integer
spectrum_id           source_file+scan_id Parsed from ``"raw:scan"``
mz_array (flat)       fragment_df.mz      Contiguous float32 array
intensity_array       fragment_df.intensity Contiguous float32 array
cumulative lengths    flat_frag_start/stop Index pointers into fragment_df
====================  ==================  ====================================

Usage
-----
    # Split general_train by source_dataset (one HDF per dataset):
    uv run python experiments/new_benchmark/01_data_preparation/convert_parquet_to_hdf.py \\
        --parquet winnow_splits/general_train.parquet \\
        --output-dir winnow_splits/hdf/general_train/ \\
        --split-by-dataset

    # Chunk a single-dataset split into 50K-spectra HDF files:
    uv run python experiments/new_benchmark/01_data_preparation/convert_parquet_to_hdf.py \\
        --parquet winnow_splits/celegans_raw.parquet \\
        --output-dir winnow_splits/hdf/celegans_raw/ \\
        --chunk-size 50000

    # Extract only herceptin from general_train (prototype):
    uv run python experiments/new_benchmark/01_data_preparation/convert_parquet_to_hdf.py \\
        --parquet winnow_splits/general_train.parquet \\
        --output-dir winnow_splits/hdf/prototype/ \\
        --filter-dataset herceptin
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import DATA_ROOT, PROTON_MASS  # noqa: E402

app = typer.Typer(help="Convert Winnow parquet to AlphaNovo HDF5 (SpecLibFlat).")

UNIMOD_TAG_RE = re.compile(r"\[UNIMOD:\d+\]")


def count_amino_acids(sequence: str) -> int:
    """Count amino acid residues, ignoring UNIMOD modification tags.

    Parameters
    ----------
    sequence : str
        Peptide sequence with optional UNIMOD annotations
        (e.g. ``"PEPTC[UNIMOD:4]IDE"``).

    Returns
    -------
    int
        Number of amino acid residues.
    """
    stripped = UNIMOD_TAG_RE.sub("", sequence)
    return len(stripped)


def parse_spectrum_id(spectrum_id: str) -> tuple[str, int]:
    """Parse a spectrum identifier into ``(source_file, scan_id)``.

    Handles two formats:
    - ``"raw_name:scan_number"`` → ``(raw_name, scan_number)``
    - ``"flat_identifier"`` (no colon) → ``(flat_identifier, 0)``

    Parameters
    ----------
    spectrum_id : str
        Spectrum identifier string.

    Returns
    -------
    tuple[str, int]
        ``(source_file, scan_id)``
    """
    parts = spectrum_id.rsplit(":", 1)
    if len(parts) == 2:
        try:
            return parts[0], int(parts[1])
        except ValueError:
            pass
    return spectrum_id, 0


def convert_chunk_to_hdf(
    df: pd.DataFrame,
    output_path: Path,
    *,
    start_spec_idx: int = 0,
) -> int:
    """Convert a DataFrame chunk to a single HDF5 SpecLibFlat file.

    Parameters
    ----------
    df : pd.DataFrame
        Subset of the parquet with columns: spectrum_id, sequence,
        precursor_charge, precursor_mass, retention_time, mz_array,
        intensity_array.
    output_path : Path
        Path for the output ``.hdf`` file.
    start_spec_idx : int
        Starting spec_idx for this chunk (for global uniqueness).

    Returns
    -------
    int
        Number of spectra written (may be less than ``len(df)`` if some
        were skipped).
    """
    from alphabase.spectral_library.flat import SpecLibFlat

    empty_mz = df["mz_array"].apply(lambda x: len(x) == 0)
    zero_charge = df["precursor_charge"] == 0
    skip_mask = empty_mz | zero_charge
    if skip_mask.any():
        n_skip = skip_mask.sum()
        logger.warning("Skipping {} spectra (empty mz or zero charge)", n_skip)
        df = df[~skip_mask].reset_index(drop=True)

    if df.empty:
        logger.warning("No valid spectra in chunk, skipping {}", output_path.name)
        return 0

    n = len(df)

    source_files = []
    scan_ids = []
    for sid in df["spectrum_id"]:
        sf, sc = parse_spectrum_id(sid)
        source_files.append(sf)
        scan_ids.append(sc)

    charges = df["precursor_charge"].values.astype(int)
    masses = df["precursor_mass"].values.astype(np.float64)
    precursor_mz = (masses + charges * PROTON_MASS) / charges

    rt = df["retention_time"].values.astype(np.float64)
    rt_max = rt.max()
    rt_norm = rt / rt_max if rt_max > 0 else np.zeros_like(rt)

    naa = df["sequence"].apply(count_amino_acids).values.astype(int)
    sequences = df["sequence"].values.astype(str)

    spec_idx = np.arange(start_spec_idx, start_spec_idx + n, dtype=int)

    flat_mz_parts = []
    flat_int_parts = []
    frag_start = np.empty(n, dtype=int)
    frag_stop = np.empty(n, dtype=int)
    offset = 0

    for i in range(n):
        mzs = np.asarray(df.iloc[i]["mz_array"], dtype=np.float32)
        ints = np.asarray(df.iloc[i]["intensity_array"], dtype=np.float32)
        frag_start[i] = offset
        offset += len(mzs)
        frag_stop[i] = offset
        flat_mz_parts.append(mzs)
        flat_int_parts.append(ints)

    flat_mz = np.concatenate(flat_mz_parts) if flat_mz_parts else np.array([], dtype=np.float32)
    flat_int = np.concatenate(flat_int_parts) if flat_int_parts else np.array([], dtype=np.float32)

    spectrum_ids = df["spectrum_id"].values.astype(str)

    precursor_df = pd.DataFrame(
        {
            "spec_idx": spec_idx,
            "charge": charges,
            "precursor_mz": precursor_mz,
            "rt": rt,
            "rt_norm": rt_norm,
            "sequence": sequences,
            "mods": [""] * n,
            "mod_sites": [""] * n,
            "nAA": naa,
            "spectrum_id": spectrum_ids,
            "source_file": source_files,
            "scan_id": scan_ids,
            "flat_frag_start_idx": frag_start,
            "flat_frag_stop_idx": frag_stop,
        }
    )

    fragment_df = pd.DataFrame(
        {
            "mz": flat_mz,
            "intensity": flat_int,
        }
    )

    speclib = SpecLibFlat()
    speclib._precursor_df = precursor_df
    speclib._fragment_df = fragment_df
    speclib._protein_df = pd.DataFrame()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    speclib.save_hdf(str(output_path))

    logger.info(
        "Wrote {} spectra, {} fragments to {}",
        n,
        len(flat_mz),
        output_path.name,
    )
    return n


@app.command()
def convert(
    parquet: Annotated[
        Path,
        typer.Option(help="Input Winnow parquet file"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(help="Output directory for HDF files"),
    ],
    split_by_dataset: Annotated[
        bool,
        typer.Option("--split-by-dataset", help="Split into one HDF per source_dataset"),
    ] = False,
    chunk_size: Annotated[
        int,
        typer.Option(help="Max spectra per HDF file (0 = single file)"),
    ] = 0,
    filter_dataset: Annotated[
        str | None,
        typer.Option(help="Only convert rows where source_dataset == this value"),
    ] = None,
) -> None:
    """Convert a Winnow parquet file to AlphaNovo HDF5 format."""
    logger.info("Reading parquet: {}", parquet)
    df = pd.read_parquet(parquet)
    logger.info("Loaded {} rows, columns: {}", len(df), list(df.columns))

    required = {
        "spectrum_id",
        "precursor_charge",
        "precursor_mass",
        "retention_time",
        "mz_array",
        "intensity_array",
    }
    missing = required - set(df.columns)
    if missing:
        logger.error("Missing required columns: {}", missing)
        raise typer.Exit(1)

    if "sequence" not in df.columns:
        logger.warning("No 'sequence' column — filling with empty strings (raw/unlabelled split)")
        df["sequence"] = ""

    if filter_dataset:
        if "source_dataset" not in df.columns:
            logger.error("--filter-dataset requires source_dataset column")
            raise typer.Exit(1)
        df = df[df["source_dataset"] == filter_dataset].reset_index(drop=True)
        logger.info("Filtered to {} rows (source_dataset={})", len(df), filter_dataset)

    output_dir.mkdir(parents=True, exist_ok=True)
    total_written = 0
    stem = parquet.stem

    if split_by_dataset and "source_dataset" in df.columns:
        datasets = sorted(df["source_dataset"].unique())
        logger.info("Splitting by source_dataset: {}", datasets)
        for ds_name in datasets:
            subset = df[df["source_dataset"] == ds_name].reset_index(drop=True)
            out_path = output_dir / f"{stem}_{ds_name}.hdf"
            n = convert_chunk_to_hdf(subset, out_path, start_spec_idx=total_written)
            total_written += n

    elif chunk_size > 0:
        n_chunks = (len(df) + chunk_size - 1) // chunk_size
        logger.info("Chunking into {} files of up to {} spectra", n_chunks, chunk_size)
        for i in range(n_chunks):
            start = i * chunk_size
            end = min(start + chunk_size, len(df))
            chunk_df = df.iloc[start:end].reset_index(drop=True)
            out_path = output_dir / f"{stem}_chunk{i:04d}.hdf"
            n = convert_chunk_to_hdf(chunk_df, out_path, start_spec_idx=total_written)
            total_written += n

    else:
        out_path = output_dir / f"{stem}.hdf"
        total_written = convert_chunk_to_hdf(df, out_path)

    logger.info("Conversion complete: {} spectra written to {}", total_written, output_dir)


if __name__ == "__main__":
    app()
