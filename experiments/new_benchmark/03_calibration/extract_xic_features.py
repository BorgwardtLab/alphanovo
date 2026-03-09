#!/usr/bin/env python3
"""Per-project Tier 2 XIC feature extraction from mzML files.

Extracts 11 features that require MS1 survey scans from mzML files:
  base_width_rt,
  mono_ms1_intensity, top_ms1_intensity, sum_ms1_intensity, weighted_ms1_intensity,
  mono_ms1_height, top_ms1_height, sum_ms1_height, weighted_ms1_height,
  isotope_intensity_correlation, isotope_height_correlation

For raw-only projects, uses a process-and-discard strategy: convert one .raw
file at a time to mzML, extract features, delete the mzML immediately.

Designed to run as a SLURM array job (one task per project).

Usage
-----
::

    uv run python experiments/new_benchmark/03_calibration/extract_xic_features.py \
        --project derks_2023 \
        --shard-index experiments/new_benchmark/03_calibration/shard_index.json \
        --output-dir /fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data/combined_features
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import typer
from loguru import logger
from alphatims.bruker import TimsTOF
from pyteomics import mzml

app = typer.Typer()

HF_DIRTY_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training/hf_dirty/precursor")
PROJECTS_DIR = Path("/fs/pool/pool-mann-projects/metaptcm/projects")
PROTEOWIZARD_IMAGE = "docker://chambm/pwiz-skyline-i-agree-to-the-vendor-licenses:latest"

PROTON_MASS = 1.003355  # neutron mass difference for isotope spacing
RT_WINDOW = 30.0  # seconds, +/- around MS2 RT
PPM_TOLERANCE = 10.0  # ppm for XIC extraction
N_ISOTOPES = 5  # M+0 through M+4

SCAN_RE = re.compile(r"scan=(\d+)")


def _find_container_runtime() -> str:
    """Find apptainer or singularity."""
    for runtime in ["apptainer", "singularity"]:
        path = shutil.which(runtime)
        if path:
            return path
    raise RuntimeError("Neither apptainer nor singularity found")


def _convert_raw_to_mzml(raw_path: Path, cache_dir: Path) -> Path | None:
    """Convert a single .raw file to mzML using msconvert.

    Parameters
    ----------
    raw_path : Path
        Path to the .raw file.
    cache_dir : Path
        Directory to write temporary mzML.

    Returns
    -------
    Path | None
        Path to the mzML file, or None on failure.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    runtime = _find_container_runtime()

    input_dir = raw_path.parent.resolve()
    output_dir = cache_dir.resolve()

    cmd = [
        runtime,
        "exec",
        "--bind",
        f"{input_dir}:/input:ro",
        "--bind",
        f"{str(output_dir)}:/output",
        PROTEOWIZARD_IMAGE,
        "wine",
        "msconvert",
        "--mzML",
        "--filter",
        "peakPicking vendor msLevel=1-2",
        "--filter",
        "zeroSamples removeExtra",
        "-o",
        "/output",
        f"/input/{raw_path.name}",
    ]

    logger.info(f"Converting {raw_path.name} to mzML...")
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=3600)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        logger.error(f"Conversion failed for {raw_path.name}: {e}")
        return None

    expected = cache_dir / f"{raw_path.stem}.mzML"
    if expected.exists():
        logger.info(f"Converted {raw_path.name} -> {expected.name}")
        return expected
    logger.error(f"Expected mzML not found: {expected}")
    return None


def _averagine_envelope(mass: float, n_isotopes: int = N_ISOTOPES) -> np.ndarray:
    """Compute theoretical isotope envelope using averagine model.

    Parameters
    ----------
    mass : float
        Monoisotopic neutral mass.
    n_isotopes : int
        Number of isotope peaks (M+0 through M+n-1).

    Returns
    -------
    np.ndarray
        Relative intensities of isotope peaks (normalized to sum=1).
    """
    lam = 0.000594 * mass
    envelope = np.zeros(n_isotopes)
    for i in range(n_isotopes):
        log_poisson = i * np.log(lam) - lam
        for j in range(1, i + 1):
            log_poisson -= np.log(j)
        envelope[i] = np.exp(log_poisson)

    total = envelope.sum()
    if total > 0:
        envelope /= total
    return envelope


def _extract_xic_from_ms1(
    ms1_scans: list[dict],
    target_mz: float,
    target_rt: float,
    charge: int,
) -> dict:
    """Extract XIC features for one precursor from preloaded MS1 scans.

    Parameters
    ----------
    ms1_scans : list[dict]
        Preloaded MS1 scans with keys: rt, mz_array, intensity_array.
    target_mz : float
        Monoisotopic precursor m/z.
    target_rt : float
        Retention time of the MS2 event (seconds).
    charge : int
        Precursor charge state.

    Returns
    -------
    dict
        Feature values for this precursor.
    """
    result = {
        "base_width_rt": np.nan,
        "mono_ms1_intensity": np.nan,
        "top_ms1_intensity": np.nan,
        "sum_ms1_intensity": np.nan,
        "weighted_ms1_intensity": np.nan,
        "mono_ms1_height": np.nan,
        "top_ms1_height": np.nan,
        "sum_ms1_height": np.nan,
        "weighted_ms1_height": np.nan,
        "isotope_intensity_correlation": np.nan,
        "isotope_height_correlation": np.nan,
    }

    if not ms1_scans or target_mz <= 0 or charge <= 0:
        return result

    ppm_tol = PPM_TOLERANCE * 1e-6
    isotope_spacing = PROTON_MASS / charge
    isotope_mzs = [target_mz + i * isotope_spacing for i in range(N_ISOTOPES)]

    rt_min = target_rt - RT_WINDOW
    rt_max = target_rt + RT_WINDOW

    isotope_traces: list[list[float]] = [[] for _ in range(N_ISOTOPES)]
    trace_rts: list[float] = []

    for scan in ms1_scans:
        if scan["rt"] < rt_min or scan["rt"] > rt_max:
            continue

        mz_arr = scan["mz_array"]
        int_arr = scan["intensity_array"]
        if len(mz_arr) == 0:
            continue

        trace_rts.append(scan["rt"])
        for iso_i, iso_mz in enumerate(isotope_mzs):
            mz_low = iso_mz * (1 - ppm_tol)
            mz_high = iso_mz * (1 + ppm_tol)
            mask = (mz_arr >= mz_low) & (mz_arr <= mz_high)
            isotope_traces[iso_i].append(float(np.sum(int_arr[mask])) if mask.any() else 0.0)

    if not trace_rts:
        return result

    trace_rts_arr = np.array(trace_rts)
    iso_traces = [np.array(t) for t in isotope_traces]
    mono_trace = iso_traces[0]

    if mono_trace.sum() > 0:
        above_zero = mono_trace > 0
        if above_zero.any():
            first = np.argmax(above_zero)
            last = len(above_zero) - 1 - np.argmax(above_zero[::-1])
            result["base_width_rt"] = float(trace_rts_arr[last] - trace_rts_arr[first])

    heights = np.array([t.max() if len(t) > 0 and t.max() > 0 else 0.0 for t in iso_traces])
    areas = np.array(
        [float(np.trapezoid(t, trace_rts_arr)) if len(t) == len(trace_rts_arr) else 0.0 for t in iso_traces]
    )

    result["mono_ms1_height"] = float(heights[0])
    result["mono_ms1_intensity"] = float(areas[0])

    if heights.max() > 0:
        top_idx = int(np.argmax(heights))
        result["top_ms1_height"] = float(heights[top_idx])
        result["top_ms1_intensity"] = float(areas[top_idx])

    result["sum_ms1_height"] = float(heights.sum())
    result["sum_ms1_intensity"] = float(areas.sum())

    total_h = heights.sum()
    if total_h > 0:
        weights = heights / total_h
        result["weighted_ms1_height"] = float(np.dot(weights, heights))
        result["weighted_ms1_intensity"] = float(np.dot(weights, areas))

    neutral_mass = (target_mz - 1.00728) * charge
    theoretical = _averagine_envelope(neutral_mass, N_ISOTOPES)

    nonzero = heights > 0
    if nonzero.sum() >= 3:
        obs_h = heights[nonzero]
        theo_h = theoretical[nonzero]
        if obs_h.std() > 0 and theo_h.std() > 0:
            result["isotope_height_correlation"] = float(np.corrcoef(obs_h, theo_h)[0, 1])

    nonzero_a = areas > 0
    if nonzero_a.sum() >= 3:
        obs_a = areas[nonzero_a]
        theo_a = theoretical[nonzero_a]
        if obs_a.std() > 0 and theo_a.std() > 0:
            result["isotope_intensity_correlation"] = float(np.corrcoef(obs_a, theo_a)[0, 1])

    return result


def _load_ms1_scans(mzml_path: Path) -> list[dict]:
    """Load all MS1 scans from an mzML file into memory.

    Parameters
    ----------
    mzml_path : Path
        Path to the mzML file.

    Returns
    -------
    list[dict]
        List of MS1 scans with keys: rt, scan_number, mz_array, intensity_array.
    """
    ms1_scans: list[dict] = []

    for spec in mzml.read(str(mzml_path)):
        if spec.get("ms level", 0) != 1:
            continue

        scan_list = spec.get("scanList", {}).get("scan", [{}])
        rt = scan_list[0].get("scan start time", 0.0) if scan_list else 0.0
        if isinstance(rt, dict):
            rt = rt.get("value", 0.0)

        scan_id = spec.get("id", "")
        m = SCAN_RE.search(scan_id)
        scan_number = int(m.group(1)) if m else -1

        ms1_scans.append(
            {
                "rt": float(rt) * 60.0 if float(rt) < 200 else float(rt),
                "scan_number": scan_number,
                "mz_array": np.asarray(spec.get("m/z array", []), dtype=np.float64),
                "intensity_array": np.asarray(spec.get("intensity array", []), dtype=np.float64),
            }
        )

    ms1_scans.sort(key=lambda x: x["rt"])
    return ms1_scans


def _load_ms1_scans_bruker(d_path: Path) -> list[dict]:
    """Load all MS1 scans from a Bruker timsTOF .d directory.

    Each timsTOF frame contains multiple ion-mobility scans. This function
    collapses all mobility scans within each MS1 frame into a single
    (mz_array, intensity_array) pair, equivalent to a conventional MS1 scan.

    Parameters
    ----------
    d_path : Path
        Path to the .d directory.

    Returns
    -------
    list[dict]
        List of MS1 scans with keys: rt, scan_number, mz_array, intensity_array.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        data = TimsTOF(str(d_path), slice_as_dataframe=False)

    ms1_mask = (data.frames["MsMsType"] == 0) & (data.frames["Id"] > 0)
    ms1_frame_ids = data.frames.loc[ms1_mask, "Id"].astype(int).values
    ms1_frame_times = data.frames.loc[ms1_mask, "Time"].values

    ms1_scans: list[dict] = []
    scan_max = data.scan_max_index

    for frame_id, frame_time_min in zip(ms1_frame_ids, ms1_frame_times):
        start = data.push_indptr[frame_id * scan_max]
        end = data.push_indptr[(frame_id + 1) * scan_max]
        if start >= end:
            continue

        tof_idx = data.tof_indices[start:end]
        intensities = data.intensity_values[start:end]
        mzs = data.mz_values[tof_idx]

        rt_seconds = float(frame_time_min) * 60.0

        ms1_scans.append(
            {
                "rt": rt_seconds,
                "scan_number": int(frame_id),
                "mz_array": mzs,
                "intensity_array": intensities.astype(np.float64),
            }
        )

    ms1_scans.sort(key=lambda x: x["rt"])
    return ms1_scans


def _load_arrow_precursors(project: str, shard_index: dict[str, list[int]]) -> pd.DataFrame:
    """Load precursor info (raw_name, spec_idx, precursor_mz, rt, charge) from Arrow.

    Parameters
    ----------
    project : str
        Project name.
    shard_index : dict[str, list[int]]
        Shard index mapping.

    Returns
    -------
    pd.DataFrame
        Precursor info for this project.
    """
    shard_files = sorted(HF_DIRTY_DIR.glob("*.arrow"))
    shard_indices = shard_index.get(project, [])
    columns = ["metadata_raw_name", "spec_idx", "precursor_mz", "precursor_mz_observed", "rt", "charge"]

    frames: list[pd.DataFrame] = []
    for idx in shard_indices:
        if idx >= len(shard_files):
            continue
        with open(shard_files[idx], "rb") as f:
            reader = ipc.open_stream(f)
            for batch in reader:
                proj_col = batch.column("metadata_project_name")
                mask = pa.compute.equal(proj_col, project)
                filtered = batch.filter(mask)
                if len(filtered) > 0:
                    cols = {c: filtered.column(c).to_pylist() for c in columns}
                    frames.append(pd.DataFrame(cols))

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"metadata_raw_name": "raw_name"})
    return df


def _process_raw_file(
    raw_name: str,
    precursors: pd.DataFrame,
    mzml_path: Path,
) -> pd.DataFrame:
    """Extract XIC features for all precursors from one raw file.

    Parameters
    ----------
    raw_name : str
        Raw file name (without extension).
    precursors : pd.DataFrame
        Precursor info filtered to this raw file.
    mzml_path : Path
        Path to the mzML file.

    Returns
    -------
    pd.DataFrame
        XIC features for all precursors from this raw file.
    """
    logger.info(f"Loading MS1 scans from {mzml_path.name}...")
    try:
        ms1_scans = _load_ms1_scans(mzml_path)
    except Exception as e:
        logger.error(f"Failed to parse {mzml_path.name}: {e}")
        return pd.DataFrame()
    logger.info(f"Loaded {len(ms1_scans)} MS1 scans")

    if not ms1_scans:
        logger.warning(f"No MS1 scans found in {mzml_path.name}")
        return pd.DataFrame()

    rows: list[dict] = []
    for _, row in precursors.iterrows():
        target_mz = (
            float(row["precursor_mz_observed"])
            if pd.notna(row["precursor_mz_observed"])
            else float(row["precursor_mz"])
        )
        features = _extract_xic_from_ms1(
            ms1_scans=ms1_scans,
            target_mz=target_mz,
            target_rt=float(row["rt"]),
            charge=int(row["charge"]) if pd.notna(row["charge"]) else 2,
        )
        features["raw_name"] = raw_name
        features["spec_idx"] = int(row["spec_idx"])
        rows.append(features)

    return pd.DataFrame(rows)


def _process_bruker_file(
    raw_name: str,
    precursors: pd.DataFrame,
    d_path: Path,
) -> pd.DataFrame:
    """Extract XIC features for all precursors from a Bruker timsTOF .d file.

    Parameters
    ----------
    raw_name : str
        Raw file name (without extension).
    precursors : pd.DataFrame
        Precursor info filtered to this raw file.
    d_path : Path
        Path to the .d directory.

    Returns
    -------
    pd.DataFrame
        XIC features for all precursors from this raw file.
    """
    logger.info(f"Loading MS1 scans from Bruker .d: {d_path.name}...")
    try:
        ms1_scans = _load_ms1_scans_bruker(d_path)
    except Exception as e:
        logger.error(f"Failed to read Bruker .d {d_path.name}: {e}")
        return pd.DataFrame()
    logger.info(f"Loaded {len(ms1_scans)} MS1 frames")

    if not ms1_scans:
        logger.warning(f"No MS1 frames found in {d_path.name}")
        return pd.DataFrame()

    rows: list[dict] = []
    for _, row in precursors.iterrows():
        target_mz = (
            float(row["precursor_mz_observed"])
            if pd.notna(row["precursor_mz_observed"])
            else float(row["precursor_mz"])
        )
        features = _extract_xic_from_ms1(
            ms1_scans=ms1_scans,
            target_mz=target_mz,
            target_rt=float(row["rt"]),
            charge=int(row["charge"]) if pd.notna(row["charge"]) else 2,
        )
        features["raw_name"] = raw_name
        features["spec_idx"] = int(row["spec_idx"])
        rows.append(features)

    return pd.DataFrame(rows)


def _process_one_file_task(args: tuple) -> pd.DataFrame:
    """Process a single raw file end-to-end (for parallel file processing).

    Parameters
    ----------
    args : tuple
        (raw_name, precursors_dict, raw_data_dir, cache_dir) where
        precursors_dict is a dict-of-lists from DataFrame.to_dict("list").

    Returns
    -------
    pd.DataFrame
        XIC features, or empty DataFrame on failure.
    """
    raw_name, prec_dict, raw_data_dir_str, cache_dir_str = args
    raw_data_dir = Path(raw_data_dir_str)
    cache_dir = Path(cache_dir_str)
    precursors = pd.DataFrame(prec_dict)

    mzml_path = _find_mzml_for_raw(raw_name, raw_data_dir)
    if mzml_path is not None:
        return _process_raw_file(raw_name, precursors, mzml_path)

    raw_path = _find_raw_for_name(raw_name, raw_data_dir)
    if raw_path is not None:
        converted_mzml = _convert_raw_to_mzml(raw_path, cache_dir)
        if converted_mzml is None:
            logger.warning(f"Conversion failed for {raw_name} — skipping")
            return pd.DataFrame()
        try:
            return _process_raw_file(raw_name, precursors, converted_mzml)
        finally:
            if converted_mzml.exists():
                converted_mzml.unlink()
                logger.info(f"Deleted temporary mzML: {converted_mzml.name}")

    d_path = _find_bruker_d_for_raw(raw_name, raw_data_dir)
    if d_path is not None:
        return _process_bruker_file(raw_name, precursors, d_path)

    logger.warning(f"No mzML, .raw, or .d file for {raw_name} — skipping")
    return pd.DataFrame()


def _find_mzml_for_raw(raw_name: str, raw_data_dir: Path) -> Path | None:
    """Find the mzML file corresponding to a raw file name.

    Parameters
    ----------
    raw_name : str
        Raw file name (without extension).
    raw_data_dir : Path
        Directory containing raw data files.

    Returns
    -------
    Path | None
        Path to the mzML file, or None if not found.
    """
    candidates = (
        list(raw_data_dir.glob(f"{raw_name}*.mzML"))
        + list(raw_data_dir.glob(f"{raw_name}*.mzml"))
        + list(raw_data_dir.glob(f"**/{raw_name}*.mzML"))
        + list(raw_data_dir.glob(f"**/{raw_name}*.mzml"))
    )
    if candidates:
        return candidates[0]
    return None


def _find_raw_for_name(raw_name: str, raw_data_dir: Path) -> Path | None:
    """Find the .raw file for a given raw name.

    Parameters
    ----------
    raw_name : str
        Raw file name (without extension).
    raw_data_dir : Path
        Directory containing raw data files.

    Returns
    -------
    Path | None
        Path to .raw file, or None.
    """
    candidates = (
        list(raw_data_dir.glob(f"{raw_name}.raw"))
        + list(raw_data_dir.glob(f"{raw_name}.RAW"))
        + list(raw_data_dir.glob(f"**/{raw_name}.raw"))
        + list(raw_data_dir.glob(f"**/{raw_name}.RAW"))
    )
    if candidates:
        return candidates[0]
    return None


def _find_bruker_d_for_raw(raw_name: str, raw_data_dir: Path) -> Path | None:
    """Find the Bruker timsTOF .d directory for a given raw name.

    Parameters
    ----------
    raw_name : str
        Raw file name (without extension).
    raw_data_dir : Path
        Directory containing raw data files.

    Returns
    -------
    Path | None
        Path to the .d directory, or None.
    """
    candidates = list(raw_data_dir.glob(f"{raw_name}.d")) + list(raw_data_dir.glob(f"**/{raw_name}.d"))
    if candidates:
        return candidates[0]
    return None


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
        typer.Option("--output-dir", "-o", help="Output directory"),
    ] = Path("/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data/combined_features"),
    cache_dir: Annotated[
        Path,
        typer.Option("--cache-dir", help="Temporary directory for mzML conversion"),
    ] = Path("data/conversion_cache"),
    workers: Annotated[
        int,
        typer.Option("--workers", "-w", help="Parallel workers for file-level processing"),
    ] = 1,
) -> None:
    """Extract Tier 2 XIC features for a single project."""
    with open(shard_index_path) as f:
        shard_index = json.load(f)

    precursors = _load_arrow_precursors(project, shard_index)
    if precursors.empty:
        logger.error(f"No precursor data for {project}")
        raise typer.Exit(1)

    logger.info(f"Loaded {len(precursors):,} precursors for {project}")

    raw_data_dir = PROJECTS_DIR / project / "raw_data"
    if not raw_data_dir.exists():
        logger.warning(f"No raw_data directory for {project}")
        raw_data_dir = PROJECTS_DIR / project

    raw_names = precursors["raw_name"].unique()
    logger.info(f"Processing {len(raw_names)} raw files for {project} ({workers} workers)")

    project_cache = cache_dir / project

    if workers <= 1:
        all_features: list[pd.DataFrame] = []
        for raw_name in raw_names:
            prec_subset = precursors[precursors["raw_name"] == raw_name]
            logger.info(f"Processing {raw_name} ({len(prec_subset):,} precursors)")
            result = _process_one_file_task(
                (
                    raw_name,
                    prec_subset.to_dict("list"),
                    str(raw_data_dir),
                    str(project_cache),
                )
            )
            if not result.empty:
                all_features.append(result)
    else:
        tasks = []
        for raw_name in raw_names:
            prec_subset = precursors[precursors["raw_name"] == raw_name]
            tasks.append(
                (
                    raw_name,
                    prec_subset.to_dict("list"),
                    str(raw_data_dir),
                    str(project_cache),
                )
            )

        logger.info(f"Submitting {len(tasks)} files to {workers} workers")
        with ProcessPoolExecutor(max_workers=workers) as executor:
            all_features = [df for df in executor.map(_process_one_file_task, tasks) if not df.empty]

    if project_cache.exists() and not any(project_cache.iterdir()):
        project_cache.rmdir()

    if not all_features:
        logger.warning(f"No XIC features extracted for {project}")
        raise typer.Exit(0)

    result = pd.concat(all_features, ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{project}_tier2_features.parquet"
    result.to_parquet(output_path, index=False)

    logger.info(f"Saved {len(result):,} rows to {output_path}")
    logger.info(f"Columns: {list(result.columns)}")
    for col in result.columns:
        if col not in ("raw_name", "spec_idx"):
            nan_rate = result[col].isna().mean()
            logger.info(f"  {col}: NaN rate = {nan_rate:.1%}")


@app.command()
def extract_file(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to manifest JSON (list of {project, raw_name})"),
    ],
    index: Annotated[
        int,
        typer.Option("--index", "-i", help="Index into the manifest (SLURM_ARRAY_TASK_ID)"),
    ],
    shard_index_path: Annotated[
        Path,
        typer.Option("--shard-index", help="Path to shard_index.json"),
    ] = Path("experiments/new_benchmark/03_calibration/shard_index.json"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for per-file parquets"),
    ] = Path("/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data/combined_features/tier2_per_file"),
    cache_dir: Annotated[
        Path,
        typer.Option("--cache-dir", help="Temporary directory for mzML conversion"),
    ] = Path("data/conversion_cache"),
) -> None:
    """Extract Tier 2 XIC features for a single raw file (one SLURM array task)."""
    with open(manifest) as f:
        entries = json.load(f)

    if index >= len(entries):
        logger.error(f"Index {index} out of range (manifest has {len(entries)} entries)")
        raise typer.Exit(1)

    entry = entries[index]
    project = entry["project"]
    raw_name = entry["raw_name"]

    logger.info(f"[{index}] Processing {project}/{raw_name}")

    with open(shard_index_path) as f:
        shard_index = json.load(f)

    precursors = _load_arrow_precursors(project, shard_index)
    if precursors.empty:
        logger.error(f"No precursor data for {project}")
        raise typer.Exit(1)

    prec_subset = precursors[precursors["raw_name"] == raw_name]
    if prec_subset.empty:
        logger.warning(f"No precursors for {raw_name} in {project}")
        raise typer.Exit(0)

    logger.info(f"  {len(prec_subset):,} precursors for {raw_name}")

    raw_data_dir = PROJECTS_DIR / project / "raw_data"
    if not raw_data_dir.exists():
        raw_data_dir = PROJECTS_DIR / project

    project_cache = cache_dir / project
    result = _process_one_file_task((raw_name, prec_subset.to_dict("list"), str(raw_data_dir), str(project_cache)))

    if result.empty:
        logger.warning(f"No features extracted for {raw_name}")
        raise typer.Exit(0)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{project}__{raw_name}.parquet"
    result.to_parquet(output_path, index=False)
    logger.info(f"Saved {len(result):,} rows to {output_path}")


@app.command()
def merge(
    per_file_dir: Annotated[
        Path,
        typer.Option("--per-file-dir", help="Directory with per-file parquets"),
    ] = Path("/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data/combined_features/tier2_per_file"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for per-project parquets"),
    ] = Path("/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data/combined_features"),
) -> None:
    """Merge per-file parquets into per-project tier2 parquets."""
    files = sorted(per_file_dir.glob("*.parquet"))
    if not files:
        logger.error(f"No parquet files in {per_file_dir}")
        raise typer.Exit(1)

    by_project: dict[str, list[Path]] = {}
    for f in files:
        project = f.stem.split("__")[0]
        by_project.setdefault(project, []).append(f)

    output_dir.mkdir(parents=True, exist_ok=True)
    for project, project_files in sorted(by_project.items()):
        frames = [pd.read_parquet(f) for f in project_files]
        merged = pd.concat(frames, ignore_index=True)
        out_path = output_dir / f"{project}_tier2_features.parquet"
        merged.to_parquet(out_path, index=False)
        logger.info(f"{project}: merged {len(project_files)} files → {len(merged):,} rows → {out_path}")


if __name__ == "__main__":
    app()
