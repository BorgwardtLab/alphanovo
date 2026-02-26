"""Unified loader for database search engine results.

Supports three formats:

- **MSFragger** ``psm.tsv`` (post-Philosopher, already FDR-filtered)
- **MaxQuant** ``msms.txt`` (requires decoy removal and multi-PSM dedup)
- **search_engine_hdf** (HDF5 spectral libraries with ground-truth sequences)

All loaders return a normalised DataFrame with columns
``(raw_name, scan_number, search_sequence)`` suitable for spectrum-level
joining with de novo predictions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from loguru import logger

# Import normalize_sequence from the calibration common module.
_CALIBRATION_DIR = str(Path(__file__).resolve().parent.parent / "03_calibration")
if _CALIBRATION_DIR not in sys.path:
    sys.path.insert(0, _CALIBRATION_DIR)
from common import DatasetPaths, dataset_paths, normalize_sequence  # noqa: E402


# ---------------------------------------------------------------------------
# Format-specific loaders
# ---------------------------------------------------------------------------


def _load_msfragger_psm(psm_path: Path) -> pd.DataFrame:
    """Parse MSFragger ``psm.tsv`` (post-Philosopher output).

    The ``Spectrum`` column has the format
    ``raw_name.scan.scan.charge`` where *raw_name* may itself contain
    dots.  We split from the right to extract scan and charge.

    Parameters
    ----------
    psm_path : Path
        Path to ``psm.tsv``.

    Returns
    -------
    pd.DataFrame
        Columns: ``raw_name``, ``scan_number``, ``search_sequence``.
    """
    df = pd.read_csv(psm_path, sep="\t", usecols=["Spectrum", "Peptide"])
    logger.info(f"MSFragger: loaded {len(df):,} PSMs from {psm_path.name}")

    # Spectrum = "raw_name.scan.scan.charge"  →  rsplit('.', 3)
    parts = df["Spectrum"].str.rsplit(".", n=3)
    df["raw_name"] = parts.str[0]
    df["scan_number"] = parts.str[1].astype(int)

    df["search_sequence"] = df["Peptide"].apply(normalize_sequence)

    return df[["raw_name", "scan_number", "search_sequence"]]


def _load_maxquant_msms(msms_path: Path) -> pd.DataFrame:
    """Parse MaxQuant ``msms.txt``.

    Filters decoy (``Reverse == "+"``) rows and deduplicates multi-PSM
    scans by keeping the row with the lowest PEP per
    ``(Raw file, Scan number)``.

    Parameters
    ----------
    msms_path : Path
        Path to ``msms.txt``.

    Returns
    -------
    pd.DataFrame
        Columns: ``raw_name``, ``scan_number``, ``search_sequence``.
    """
    df = pd.read_csv(
        msms_path,
        sep="\t",
        usecols=["Raw file", "Scan number", "Sequence", "PEP", "Reverse"],
    )
    n_total = len(df)

    # Remove decoy hits.
    decoy_mask = df["Reverse"].fillna("").str.strip() == "+"
    n_decoy = decoy_mask.sum()
    df = df[~decoy_mask]

    # Deduplicate: keep lowest PEP per (Raw file, Scan number).
    n_before_dedup = len(df)
    df = df.sort_values("PEP").drop_duplicates(subset=["Raw file", "Scan number"], keep="first")
    n_dedup = n_before_dedup - len(df)

    logger.info(
        f"MaxQuant: loaded {n_total:,} rows from {msms_path.name}, "
        f"removed {n_decoy:,} decoys, deduplicated {n_dedup:,} multi-PSMs "
        f"→ {len(df):,} unique PSMs"
    )

    df = df.rename(columns={"Raw file": "raw_name", "Scan number": "scan_number"})
    df["search_sequence"] = df["Sequence"].apply(normalize_sequence)

    return df[["raw_name", "scan_number", "search_sequence"]]


def _load_hdf_precursor_df(hdf_path: Path) -> pd.DataFrame:
    """Load ``(raw_name, scan_number, search_sequence)`` from a single HDF5 file.

    Reads ``library/precursor_df`` fields ``raw_name``, ``spec_idx``, and
    ``sequence``.  The ``spec_idx`` is 0-based while mzML scan numbers are
    1-based, so we add 1 to convert.

    Parameters
    ----------
    hdf_path : Path
        Path to a single ``.hdf`` file.

    Returns
    -------
    pd.DataFrame
        Columns: ``raw_name``, ``scan_number``, ``search_sequence``.
    """
    with h5py.File(hdf_path, "r") as f:
        pdf = f["library"]["precursor_df"]
        raw_names = np.array(pdf["raw_name"][:])
        spec_idx = np.array(pdf["spec_idx"][:])
        sequences = np.array(pdf["sequence"][:])

    records: list[dict[str, object]] = []
    for rn, si, sq in zip(raw_names, spec_idx, sequences):
        records.append(
            {
                "raw_name": rn.decode() if isinstance(rn, bytes) else str(rn),
                # spec_idx is 0-based; mzML scan numbers are 1-based.
                "scan_number": int(si) + 1,
                "search_sequence": normalize_sequence(sq.decode() if isinstance(sq, bytes) else str(sq)),
            }
        )
    return pd.DataFrame(records)


def _load_search_engine_hdf(hdf_dir: Path) -> pd.DataFrame:
    """Load ground-truth sequences from all search_engine_hdf files.

    Each HDF5 file contains ``library/precursor_df`` with fields
    ``raw_name`` (bytes), ``spec_idx`` (int, 0-based scan index), and
    ``sequence`` (bytes, unmodified peptide).

    The ``spec_idx`` is 0-based while mzML scan numbers are 1-based,
    so we add 1 to convert to scan number.

    Parameters
    ----------
    hdf_dir : Path
        Directory containing ``.hdf`` files.

    Returns
    -------
    pd.DataFrame
        Columns: ``raw_name``, ``scan_number``, ``search_sequence``.
    """
    hdf_files = sorted(hdf_dir.glob("*.hdf"))
    if not hdf_files:
        raise FileNotFoundError(f"No HDF files found in {hdf_dir}")

    dfs = [_load_hdf_precursor_df(p) for p in hdf_files]
    df = pd.concat(dfs, ignore_index=True)
    logger.info(f"search_engine_hdf: loaded {len(df):,} PSMs from {len(hdf_files)} files in {hdf_dir.name}")
    return df


def load_deleaked_hdf(hdf_path: Path) -> pd.DataFrame:
    """Load deleaked (training-set-filtered) ground-truth from a single HDF5.

    The deleaked validation files have the same ``library/precursor_df``
    layout as ``search_engine_hdf`` files but contain only spectra whose
    sequences do not appear in the training set.

    Parameters
    ----------
    hdf_path : Path
        Path to the deleaked ``validation.hdf`` file.

    Returns
    -------
    pd.DataFrame
        Columns: ``raw_name``, ``scan_number``, ``search_sequence``.
    """
    df = _load_hdf_precursor_df(hdf_path)
    logger.info(f"deleaked_hdf: loaded {len(df):,} PSMs from {hdf_path}")
    return df


# ---------------------------------------------------------------------------
# Auto-detection and unified entry point
# ---------------------------------------------------------------------------


def _detect_search_engine(paths: DatasetPaths) -> str:
    """Auto-detect the available search engine format for a dataset.

    Precedence: ``search_results/`` (psm.tsv or msms.txt) over
    ``search_engine_hdf/``.

    Parameters
    ----------
    paths : DatasetPaths
        Dataset path layout.

    Returns
    -------
    str
        One of ``"msfragger"``, ``"maxquant"``, or ``"hdf"``.

    Raises
    ------
    FileNotFoundError
        If no search engine results are found for the dataset.
    """
    sr = paths.search_results

    # MSFragger: search_results/msfragger/psm.tsv
    msfragger_psm = sr / "msfragger" / "psm.tsv"
    if msfragger_psm.exists():
        return "msfragger"

    # MaxQuant: search_results/maxquant[/txt]/msms.txt
    for msms_path in sr.rglob("msms.txt"):
        if "maxquant" in str(msms_path):
            return "maxquant"

    # Fallback: search_engine_hdf/
    if paths.search_engine_hdf.exists() and any(paths.search_engine_hdf.glob("*.hdf")):
        return "hdf"

    raise FileNotFoundError(
        f"No search engine results found for dataset '{paths.dataset}'. "
        f"Checked: {msfragger_psm}, {sr / 'maxquant'}, {paths.search_engine_hdf}"
    )


def load_search_engine_results(dataset: str) -> pd.DataFrame:
    """Load and normalise search engine results for *dataset*.

    Auto-detects the format (MSFragger, MaxQuant, or HDF) and returns a
    unified DataFrame.

    Parameters
    ----------
    dataset : str
        Dataset name (directory under ``data/``).

    Returns
    -------
    pd.DataFrame
        Columns: ``raw_name``, ``scan_number``, ``search_sequence``.
        One row per unique (raw_name, scan_number) pair.
    """
    paths = dataset_paths(dataset)
    engine = _detect_search_engine(paths)
    logger.info(f"Detected search engine format for {dataset}: {engine}")

    if engine == "msfragger":
        psm_path = paths.search_results / "msfragger" / "psm.tsv"
        df = _load_msfragger_psm(psm_path)
    elif engine == "maxquant":
        # Find msms.txt recursively under search_results/maxquant/
        candidates = list(paths.search_results.rglob("msms.txt"))
        maxquant_candidates = [p for p in candidates if "maxquant" in str(p)]
        if not maxquant_candidates:
            raise FileNotFoundError(f"No msms.txt found under {paths.search_results}")
        msms_path = maxquant_candidates[0]
        df = _load_maxquant_msms(msms_path)
    elif engine == "hdf":
        df = _load_search_engine_hdf(paths.search_engine_hdf)
    else:
        raise ValueError(f"Unknown search engine format: {engine}")

    # Final dedup safety net (should already be unique for MSFragger/HDF).
    n_before = len(df)
    df = df.drop_duplicates(subset=["raw_name", "scan_number"], keep="first")
    if len(df) < n_before:
        logger.warning(f"Removed {n_before - len(df):,} duplicate (raw_name, scan_number) entries after loading")

    # Drop rows with empty sequences.
    empty_mask = df["search_sequence"].str.len() == 0
    if empty_mask.any():
        logger.warning(f"Dropped {empty_mask.sum():,} rows with empty sequences")
        df = df[~empty_mask]

    logger.info(f"Search engine results for {dataset}: {len(df):,} unique PSMs, {df['raw_name'].nunique()} raw files")
    return df.reset_index(drop=True)
