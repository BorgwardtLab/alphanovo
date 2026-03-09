#!/usr/bin/env python3
"""Per-project Tier 1 feature extraction from Arrow + Sage + speclib.

Extracts 13 new features that do not require mzML files:
  pif, precursor_ppm, abs_precursor_ppm, fragment_ppm, delta_rt,
  n_b_ions, n_y_ions, sum_b_ion_intensity, sum_y_ion_intensity,
  diff_b_y_ion_intensity, top_3_ms2_mass_error, sequence_coverage, score

Designed to run as a SLURM array job (one task per project).

Usage
-----
::

    uv run python experiments/new_benchmark/03_calibration/extract_features.py \
        --project akimov_2018 \
        --shard-index experiments/new_benchmark/03_calibration/shard_index.json \
        --output-dir /fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data/combined_features
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import typer
from loguru import logger

app = typer.Typer()

HF_DIRTY_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training/hf_dirty/precursor")
PROJECTS_DIR = Path("/fs/pool/pool-mann-projects/metaptcm/projects")

ARROW_COLUMNS = [
    "metadata_raw_name",
    "spec_idx",
    "pif",
    "precursor_mz",
    "precursor_mz_observed",
    "rt",
    "score",
    "sequence_coverage",
    "charge",
]

SCAN_RE = re.compile(r"scan=(\d+)")


def _parse_sage_scan_number(scannr: str) -> int:
    """Extract integer scan number from Sage's scannr string.

    Parameters
    ----------
    scannr : str
        E.g. ``"controllerType=0 controllerNumber=1 scan=24888"``.

    Returns
    -------
    int
        The scan number.
    """
    m = SCAN_RE.search(scannr)
    if m:
        return int(m.group(1))
    return -1


def _parse_sage_raw_name(filename: str) -> str:
    """Extract raw file name from Sage's filename column.

    Parameters
    ----------
    filename : str
        E.g. ``"20150713SL_Qe2_Jurkat_UBISITE_RE3_HpH_12.mzML"``.

    Returns
    -------
    str
        Raw file name without extension.
    """
    return Path(filename).stem


def _load_arrow_for_project(project: str, shard_index: dict[str, list[int]]) -> pd.DataFrame:
    """Load Arrow data for a single project using the shard index.

    Parameters
    ----------
    project : str
        Project name.
    shard_index : dict[str, list[int]]
        Mapping from project name to shard indices.

    Returns
    -------
    pd.DataFrame
        Arrow data filtered to this project.
    """
    shard_files = sorted(HF_DIRTY_DIR.glob("*.arrow"))
    shard_indices = shard_index.get(project, [])

    if not shard_indices:
        logger.warning(f"No shards found for project {project} in index")
        return pd.DataFrame()

    logger.info(f"Reading {len(shard_indices)} shards for project {project}")

    frames: list[pd.DataFrame] = []
    for idx in shard_indices:
        if idx >= len(shard_files):
            logger.warning(f"Shard index {idx} out of range (total {len(shard_files)})")
            continue

        with open(shard_files[idx], "rb") as f:
            reader = ipc.open_stream(f)
            for batch in reader:
                proj_col = batch.column("metadata_project_name")
                mask = pa.compute.equal(proj_col, project)
                filtered = batch.filter(mask)
                if len(filtered) > 0:
                    cols = {c: filtered.column(c).to_pylist() for c in ARROW_COLUMNS}
                    frames.append(pd.DataFrame(cols))

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    logger.info(f"Loaded {len(df):,} spectra from Arrow for {project}")
    return df


def _load_sage(project: str) -> pd.DataFrame:
    """Load Sage search results for a project.

    Parameters
    ----------
    project : str
        Project name.

    Returns
    -------
    pd.DataFrame
        Sage results with parsed raw_name and scan_number.
    """
    sage_path = PROJECTS_DIR / project / "output" / "sage" / "results.sage.parquet"
    if not sage_path.exists():
        logger.warning(f"No Sage output for {project}: {sage_path}")
        return pd.DataFrame()

    cols = ["filename", "scannr", "precursor_ppm", "fragment_ppm", "longest_b", "longest_y", "delta_rt_model"]
    df = pd.read_parquet(sage_path, columns=cols)

    df["raw_name"] = df["filename"].apply(_parse_sage_raw_name)
    df["scan_number"] = df["scannr"].apply(_parse_sage_scan_number)
    df = df.drop(columns=["filename", "scannr"])

    logger.info(f"Loaded {len(df):,} Sage results for {project}")
    return df


def _compute_fragment_features(project: str) -> pd.DataFrame:
    """Compute fragment-level features from speclib HDF files.

    Computes per-spectrum:
      - sum_b_ion_intensity, sum_y_ion_intensity, diff_b_y_ion_intensity
      - top_3_ms2_mass_error (mean absolute error of top-3 fragments by intensity)
      - fragment_ppm (mean absolute fragment mass error across all matched fragments)
      - n_b_ions, n_y_ions (count of unique b/y ion positions matched)

    Parameters
    ----------
    project : str
        Project name.

    Returns
    -------
    pd.DataFrame
        Columns: raw_name, spec_idx, sum_b_ion_intensity, sum_y_ion_intensity,
        diff_b_y_ion_intensity, top_3_ms2_mass_error, fragment_ppm,
        n_b_ions, n_y_ions.
    """
    speclib_dir = PROJECTS_DIR / project / "output" / "speclib"
    if not speclib_dir.exists():
        logger.warning(f"No speclib for {project}: {speclib_dir}")
        return pd.DataFrame()

    hdf_files = sorted(speclib_dir.glob("*.hdf"))
    if not hdf_files:
        logger.warning(f"No HDF files in {speclib_dir}")
        return pd.DataFrame()

    logger.info(f"Computing fragment features from {len(hdf_files)} HDF files for {project}")

    TYPE_B = ord("b")
    TYPE_Y = ord("y")

    rows: list[dict] = []

    for hdf_path in hdf_files:
        with h5py.File(hdf_path, "r") as f:
            prec = f["library"]["precursor_df"]
            frag = f["library"]["fragment_df"]

            n_prec = prec["spec_idx"].shape[0]
            spec_idx_arr = np.array(prec["spec_idx"])
            raw_name_arr = prec["metadata_raw_name"]
            frag_start = np.array(prec["flat_frag_start_idx"])
            frag_stop = np.array(prec["flat_frag_stop_idx"])

            frag_type_all = np.array(frag["type"])
            frag_intensity_all = np.array(frag["intensity"])
            frag_error_all = np.array(frag["error"])

            has_position = "position" in frag
            frag_position_all = np.array(frag["position"]) if has_position else np.array([], dtype=np.uint8)

            for i in range(n_prec):
                start = int(frag_start[i])
                stop = int(frag_stop[i])

                rn = raw_name_arr[i]
                rn_str = rn.decode() if isinstance(rn, bytes) else str(rn)

                if stop <= start:
                    rows.append(
                        {
                            "raw_name": rn_str,
                            "spec_idx": int(spec_idx_arr[i]),
                            "sum_b_ion_intensity": 0.0,
                            "sum_y_ion_intensity": 0.0,
                            "diff_b_y_ion_intensity": 0.0,
                            "top_3_ms2_mass_error": np.nan,
                            "fragment_ppm": np.nan,
                            "n_b_ions": 0,
                            "n_y_ions": 0,
                        }
                    )
                    continue

                types = frag_type_all[start:stop]
                intensities = frag_intensity_all[start:stop]
                errors = frag_error_all[start:stop]

                b_mask = types == TYPE_B
                y_mask = types == TYPE_Y

                sum_b = float(np.sum(intensities[b_mask])) if b_mask.any() else 0.0
                sum_y = float(np.sum(intensities[y_mask])) if y_mask.any() else 0.0

                if has_position:
                    positions = frag_position_all[start:stop]
                    n_b = int(len(np.unique(positions[b_mask]))) if b_mask.any() else 0
                    n_y = int(len(np.unique(positions[y_mask]))) if y_mask.any() else 0
                else:
                    n_b = int(b_mask.sum())
                    n_y = int(y_mask.sum())

                matched_mask = types != 255
                matched_errors = errors[matched_mask]
                frag_ppm = float(np.mean(np.abs(matched_errors))) if len(matched_errors) > 0 else np.nan

                if matched_mask.sum() >= 3:
                    matched_int = intensities[matched_mask]
                    top3_idx = np.argsort(matched_int)[-3:]
                    top3_err = float(np.mean(np.abs(matched_errors[top3_idx])))
                else:
                    top3_err = np.nan

                rows.append(
                    {
                        "raw_name": rn_str,
                        "spec_idx": int(spec_idx_arr[i]),
                        "sum_b_ion_intensity": sum_b,
                        "sum_y_ion_intensity": sum_y,
                        "diff_b_y_ion_intensity": abs(sum_b - sum_y),
                        "top_3_ms2_mass_error": top3_err,
                        "fragment_ppm": frag_ppm,
                        "n_b_ions": n_b,
                        "n_y_ions": n_y,
                    }
                )

    df = pd.DataFrame(rows)
    logger.info(f"Computed fragment features for {len(df):,} spectra from speclib")
    return df


@app.command()
def extract(
    project: Annotated[
        str,
        typer.Option("--project", "-p", help="Project name"),
    ],
    shard_index_path: Annotated[
        Path,
        typer.Option("--shard-index", help="Path to shard_index.json"),
    ] = Path("experiments/new_benchmark/03_calibration/shard_index.json"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for feature parquets"),
    ] = Path("/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data/combined_features"),
) -> None:
    """Extract Tier 1 features for a single project."""
    with open(shard_index_path) as f:
        shard_index = json.load(f)

    arrow_df = _load_arrow_for_project(project, shard_index)
    if arrow_df.empty:
        logger.error(f"No Arrow data for {project}")
        raise typer.Exit(1)

    arrow_df = arrow_df.rename(columns={"metadata_raw_name": "raw_name"})

    sage_df = _load_sage(project)

    frag_df = _compute_fragment_features(project)

    result = arrow_df[
        ["raw_name", "spec_idx", "pif", "score", "sequence_coverage", "precursor_mz", "precursor_mz_observed"]
    ].copy()

    precursor_mz = result["precursor_mz"].values
    precursor_mz_obs = result["precursor_mz_observed"].values
    valid = (precursor_mz > 0) & np.isfinite(precursor_mz_obs)
    result["precursor_ppm"] = np.where(valid, (precursor_mz_obs - precursor_mz) / precursor_mz * 1e6, np.nan)
    result["abs_precursor_ppm"] = result["precursor_ppm"].abs()
    result = result.drop(columns=["precursor_mz", "precursor_mz_observed"])

    if not sage_df.empty:
        sage_dedup = sage_df.drop_duplicates(subset=["raw_name", "scan_number"], keep="first")
        result = result.merge(
            sage_dedup[["raw_name", "scan_number", "delta_rt_model"]],
            left_on=["raw_name", "spec_idx"],
            right_on=["raw_name", "scan_number"],
            how="left",
        )
        result = result.drop(columns=["scan_number"], errors="ignore")
        result = result.rename(columns={"delta_rt_model": "delta_rt"})

        match_rate = result["delta_rt"].notna().mean()
        logger.info(f"Sage join rate: {match_rate:.1%} ({result['delta_rt'].notna().sum():,}/{len(result):,})")
    else:
        logger.info("No Sage output — delta_rt will be NaN")
        result["delta_rt"] = np.nan

    if not frag_df.empty:
        frag_dedup = frag_df.drop_duplicates(subset=["raw_name", "spec_idx"], keep="first")
        result = result.merge(
            frag_dedup,
            on=["raw_name", "spec_idx"],
            how="left",
        )

        frag_match_rate = result["sum_b_ion_intensity"].notna().mean()
        logger.info(f"Speclib join rate: {frag_match_rate:.1%}")
    else:
        for col in [
            "sum_b_ion_intensity",
            "sum_y_ion_intensity",
            "diff_b_y_ion_intensity",
            "top_3_ms2_mass_error",
            "fragment_ppm",
            "n_b_ions",
            "n_y_ions",
        ]:
            result[col] = np.nan

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{project}_tier1_features.parquet"
    result.to_parquet(output_path, index=False)

    logger.info(f"Saved {len(result):,} rows to {output_path}")
    logger.info(f"Columns: {list(result.columns)}")
    logger.info(f"NaN rates:")
    for col in result.columns:
        if col not in ("raw_name", "spec_idx"):
            nan_rate = result[col].isna().mean()
            logger.info(f"  {col}: {nan_rate:.1%}")


@app.command()
def extract_all(
    shard_index_path: Annotated[
        Path,
        typer.Option("--shard-index", help="Path to shard_index.json"),
    ] = Path("experiments/new_benchmark/03_calibration/shard_index.json"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory"),
    ] = Path("/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data/combined_features"),
) -> None:
    """Extract Tier 1 features for all projects (sequential, for testing)."""
    with open(shard_index_path) as f:
        shard_index = json.load(f)

    for project in sorted(shard_index.keys()):
        logger.info(f"\n{'=' * 60}\nProcessing {project}\n{'=' * 60}")
        try:
            extract(
                project=project,
                shard_index_path=shard_index_path,
                output_dir=output_dir,
            )
        except Exception as e:
            logger.error(f"Failed for {project}: {e}")


if __name__ == "__main__":
    app()
