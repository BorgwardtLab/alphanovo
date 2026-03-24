#!/usr/bin/env python3
"""Compute sequence and intensity coverage for de novo predictions.

For each prediction (AlphaNovo and InstaNovo), generates theoretical
fragment m/z values using alphabase, matches them against experimental
MS2 spectra, and computes sequence_coverage and pif.

Usage
-----
::

    uv run python experiments/calibration/05_analysis/compute_coverage.py \
        --dataset monodelphis
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pandas as pd
import typer
from loguru import logger

_SCRIPT_DIR = Path(__file__).resolve().parent
_CALIBRATION_DIR = str(_SCRIPT_DIR.parent / "03_calibration")
if _CALIBRATION_DIR not in sys.path:
    sys.path.insert(0, _CALIBRATION_DIR)

from common import (  # noqa: E402
    CHARGED_FRAG_TYPES,
    DatasetPaths,
    dataset_paths,
    get_sorted_hdf_files,
    normalize_sequence,
)

app = typer.Typer()


def _build_precursor_df(sequences: list[str], charges: list[int]) -> pd.DataFrame:
    """Build a precursor DataFrame suitable for alphabase fragment m/z calculation."""
    return pd.DataFrame(
        {
            "sequence": sequences,
            "mods": [""] * len(sequences),
            "mod_sites": [""] * len(sequences),
            "charge": charges,
            "nAA": [len(s) for s in sequences],
        }
    )


def _compute_theoretical_mz(
    precursor_df: pd.DataFrame,
    charged_frag_types: list[str],
) -> pd.DataFrame:
    """Generate theoretical fragment m/z using alphabase."""
    from alphabase.peptide.fragment import create_fragment_mz_dataframe

    precursor_df = precursor_df.copy()
    n_aa = precursor_df["nAA"].values
    frag_stop = np.cumsum(n_aa - 1)
    frag_start = np.concatenate([[0], frag_stop[:-1]])
    precursor_df["frag_start_idx"] = frag_start
    precursor_df["frag_stop_idx"] = frag_stop

    fragment_mz_df = create_fragment_mz_dataframe(
        precursor_df,
        charged_frag_types,
        batch_size=500_000,
    )
    return fragment_mz_df


def _compute_site_coverage(
    fragment_mz_df: pd.DataFrame,
    frag_start: int,
    frag_stop: int,
    charged_frag_types: list[str],
    exp_mz: np.ndarray,
    exp_int: np.ndarray,
    tolerance: float,
) -> tuple[float, float]:
    """Compute cleavage-site-level sequence coverage and intensity coverage.

    A cleavage site is "covered" if ANY ion type at that position matches
    an experimental peak within tolerance. Sequence coverage is the fraction
    of sites covered. Intensity coverage is the fraction of experimental
    intensity explained by matched peaks (best match per site).

    Returns
    -------
    sequence_coverage : float
        Fraction of cleavage sites with at least one matched ion.
    pif : float
        Fraction of experimental intensity explained by matched ions.
    """
    n_sites = frag_stop - frag_start
    if n_sites <= 0 or len(exp_mz) == 0:
        return 0.0, 0.0

    if len(exp_mz) > 1 and exp_mz[0] > exp_mz[-1]:
        sort_idx = np.argsort(exp_mz)
        exp_mz = exp_mz[sort_idx]
        exp_int = exp_int[sort_idx]

    site_covered = np.zeros(n_sites, dtype=bool)
    matched_exp_intensity = np.zeros(n_sites)

    for col in charged_frag_types:
        if col not in fragment_mz_df.columns:
            continue
        mz_vals = fragment_mz_df[col].values[frag_start:frag_stop]
        valid = mz_vals > 0
        if not valid.any():
            continue

        valid_mz = mz_vals[valid]
        indices = np.searchsorted(exp_mz, valid_mz)

        idx_right = np.clip(indices, 0, len(exp_mz) - 1)
        idx_left = np.clip(indices - 1, 0, len(exp_mz) - 1)

        diff_right = np.abs(exp_mz[idx_right] - valid_mz)
        diff_left = np.abs(exp_mz[idx_left] - valid_mz)

        best_idx = np.where(diff_left < diff_right, idx_left, idx_right)
        best_diff = np.minimum(diff_left, diff_right)
        matched = best_diff < tolerance

        valid_indices = np.where(valid)[0]
        site_covered[valid_indices[matched]] = True
        np.maximum.at(matched_exp_intensity, valid_indices[matched], exp_int[best_idx[matched]])

    sequence_coverage = site_covered.sum() / n_sites
    total_exp_int = exp_int.sum()
    pif = matched_exp_intensity.sum() / total_exp_int if total_exp_int > 0 else 0.0
    return sequence_coverage, pif


def compute_coverage_for_model(
    calibrated_csv: Path,
    paths: DatasetPaths,
    tolerance: float = 0.02,
) -> pd.DataFrame | None:
    """Compute coverage features for all predictions in a calibrated CSV.

    Parameters
    ----------
    calibrated_csv : Path
        Path to the all_calibrated.csv file.
    paths : DatasetPaths
        Dataset path configuration.
    tolerance : float
        Fragment m/z matching tolerance in Da.

    Returns
    -------
    pd.DataFrame | None
        DataFrame with spectrum_id, sequence_coverage, pif,
        spectral_angle columns. None if the CSV doesn't exist.
    """
    if not calibrated_csv.exists():
        logger.warning(f"Not found: {calibrated_csv}")
        return None

    logger.info(f"Loading predictions from {calibrated_csv}")
    df = pd.read_csv(
        calibrated_csv,
        usecols=["spectrum_id", "preds", "precursor_charge"],
        low_memory=False,
    )
    n_total = len(df)
    logger.info(f"  {n_total:,} predictions")

    df["clean_seq"] = df["preds"].apply(normalize_sequence)
    df["nAA"] = df["clean_seq"].str.len()
    valid = df["nAA"].between(2, 50)
    df_valid = df[valid].reset_index(drop=True)
    n_valid = len(df_valid)
    logger.info(f"  {n_valid:,} valid (2-50 AA), {n_total - n_valid:,} skipped")

    logger.info("  Computing theoretical fragment m/z via alphabase...")
    precursor_df = _build_precursor_df(
        df_valid["clean_seq"].tolist(),
        df_valid["precursor_charge"].astype(int).tolist(),
    )
    fragment_mz_df = _compute_theoretical_mz(precursor_df, CHARGED_FRAG_TYPES)

    n_aa = precursor_df["nAA"].values
    frag_stop = np.cumsum(n_aa - 1)
    frag_start = np.concatenate([[0], frag_stop[:-1]])

    hdf_files = get_sorted_hdf_files(paths.hdf)
    hdf_by_name: dict[str, Path] = {f.stem: f for f in hdf_files}

    sequence_coverages = np.zeros(n_valid)
    pifs = np.zeros(n_valid)

    spectrum_ids = df_valid["spectrum_id"].astype(str).values
    raw_names = []
    scan_numbers = []
    for sid in spectrum_ids:
        sid_clean = sid.replace(".mzML", "")
        if ":" in sid_clean:
            parts = sid_clean.rsplit(":", 1)
            raw_names.append(parts[0])
            scan_numbers.append(int(parts[1]))
        else:
            raw_names.append(sid_clean)
            scan_numbers.append(-1)

    grouped = {}
    for i, rn in enumerate(raw_names):
        grouped.setdefault(rn, []).append(i)

    n_matched_total = 0
    n_missing_hdf = 0

    for raw_name, indices in grouped.items():
        hdf_path = hdf_by_name.get(raw_name)
        if hdf_path is None:
            n_missing_hdf += len(indices)
            continue

        with h5py.File(hdf_path, "r") as f:
            exp_precursor = f["library"]["precursor_df"]
            exp_fragment = f["library"]["fragment_df"]
            n_spectra = len(exp_precursor["precursor_mz"])

            exp_mz_all = np.array(exp_fragment["mz"])
            exp_int_all = np.array(exp_fragment["intensity"])
            exp_frag_start = np.array(exp_precursor["flat_frag_start_idx"])
            exp_frag_stop = np.array(exp_precursor["flat_frag_stop_idx"])

            for i in indices:
                scan = scan_numbers[i]
                if scan < 0 or scan >= n_spectra:
                    continue

                exp_start = int(exp_frag_start[scan])
                exp_stop = int(exp_frag_stop[scan])
                exp_mz = exp_mz_all[exp_start:exp_stop]
                exp_int = exp_int_all[exp_start:exp_stop]

                sc, pi = _compute_site_coverage(
                    fragment_mz_df,
                    int(frag_start[i]),
                    int(frag_stop[i]),
                    CHARGED_FRAG_TYPES,
                    exp_mz,
                    exp_int,
                    tolerance,
                )
                sequence_coverages[i] = sc
                pifs[i] = pi
                n_matched_total += 1

    if n_missing_hdf > 0:
        logger.warning(f"  {n_missing_hdf:,} spectra had no matching HDF file")
    logger.info(f"  Computed coverage for {n_matched_total:,}/{n_valid:,} spectra")

    result = pd.DataFrame(
        {
            "spectrum_id": df["spectrum_id"].values,
            "sequence_coverage": 0.0,
            "pif": 0.0,
        }
    )
    valid_idx = df.index[valid].values
    result.loc[valid_idx, "sequence_coverage"] = sequence_coverages
    result.loc[valid_idx, "pif"] = pifs

    nonzero = (result["sequence_coverage"] > 0).sum()
    logger.info(
        f"  sequence_coverage: mean={result['sequence_coverage'].mean():.3f}, "
        f"non-zero={nonzero:,}/{n_total:,} ({100 * nonzero / n_total:.1f}%)"
    )
    logger.info(f"  pif: mean={result['pif'].mean():.3f}")
    return result


MODELS = ["alphanovo", "instanovo", "alphanovo_rope"]
STRATEGY_PREFIXES = ["winnow_prosit", "winnow_ptcm", "tabpfn_prosit", "tabpfn_ptcm"]


@app.command()
def main(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    tolerance: Annotated[float, typer.Option("--tolerance", help="m/z tolerance in Da")] = 0.02,
) -> None:
    """Compute coverage for all models and update calibrated CSVs."""
    paths = dataset_paths(dataset)

    for model in MODELS:
        for strat in STRATEGY_PREFIXES:
            csv_path = paths.root / f"{strat}_{model}" / "all_calibrated.csv"
            if not csv_path.exists():
                continue

            logger.info(f"Processing {strat}_{model}...")
            coverage_df = compute_coverage_for_model(csv_path, paths, tolerance)
            if coverage_df is None:
                continue

            logger.info(f"  Updating {csv_path}")
            full_df = pd.read_csv(csv_path, low_memory=False)
            for col in ["sequence_coverage", "pif"]:
                full_df[col] = coverage_df[col].values
            full_df.to_csv(csv_path, index=False)
            logger.info(f"  Written {len(full_df):,} rows")

            # Only need to compute once per model (same predictions across strategies)
            break

        # Copy coverage to other strategy CSVs for the same model
        first_csv = None
        first_coverage = None
        for strat in STRATEGY_PREFIXES:
            csv_path = paths.root / f"{strat}_{model}" / "all_calibrated.csv"
            if not csv_path.exists():
                continue
            if first_csv is None:
                first_csv = csv_path
                first_coverage = pd.read_csv(
                    csv_path,
                    usecols=["sequence_coverage", "pif"],
                )
                continue

            logger.info(f"  Copying coverage to {csv_path}")
            other_df = pd.read_csv(csv_path, low_memory=False)
            for col in ["sequence_coverage", "pif"]:
                other_df[col] = first_coverage[col].values
            other_df.to_csv(csv_path, index=False)

    logger.info("Done!")


if __name__ == "__main__":
    app()
