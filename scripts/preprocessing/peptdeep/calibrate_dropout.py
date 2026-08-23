"""Calibrate PeptDeep backbone dropout with direct and neutral-loss ions."""

# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "peptdeep_kontext @ git+https://github.com/MannLabs/peptdeep_kontext.git@1bc6ff90fc591f0a7f68451b281494b05adda77b",
#   "alphabase @ git+https://github.com/MannLabs/alphabase.git@9e80cf4775920dbb7276606cd173a17d079553f7",
#   "numpy==1.26.4",
#   "torch==2.13.0",
#   "pandas",
#   "typer==0.24.1",
#   "pyarrow",
#   "loguru",
# ]
# ///

import hashlib
import json
import multiprocessing
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import typer
from alphabase.peptide.fragment import FRAGMENT_TYPES, SERIES_MAPPING
from loguru import logger
from pyarrow import ipc

from alphanovo.dataset.peptdeep_backbone import (
    INTENSITY_BIN_EDGES,
    INTENSITY_BIN_LABELS,
    PEPTDEEP_FRAGMENT_TYPES,
)
from alphanovo.utils.logging import configure_logging
from scripts.preprocessing.peptdeep.common import (
    build_fragment_mz_matrices,
    make_peptdeep_prediction_fn,
    peptide_support_mask,
)

app = typer.Typer(add_completion=False)

_NTERM_SERIES = frozenset(series for series in SERIES_MAPPING if FRAGMENT_TYPES[series].direction_id == 1)

# Observed peaks carry only series, charge and number, not which neutral loss they are, so a
# label is resolved to the closest theoretical m/z among the channels its series can produce.
LOSS_AWARE_CHANNELS = {
    ("a", 1): ("a_z1",),
    ("a", 2): ("a_z2",),
    ("b", 1): ("b_z1", "b_H2O_z1", "b_NH3_z1"),
    ("b", 2): ("b_z2", "b_H2O_z2", "b_NH3_z2"),
    ("c", 1): ("c_z1", "c_lossH_z1"),
    ("c", 2): ("c_z2", "c_lossH_z2"),
    ("x", 1): ("x_z1",),
    ("x", 2): ("x_z2",),
    ("y", 1): ("y_z1", "y_H2O_z1", "y_NH3_z1"),
    ("y", 2): ("y_z2", "y_H2O_z2", "y_NH3_z2"),
    ("z", 1): ("z_z1", "z_addH_z1"),
    ("z", 2): ("z_z2", "z_addH_z2"),
}
_CHANNEL_TYPES = np.asarray(PEPTDEEP_FRAGMENT_TYPES, dtype=object)
_LOSS_AWARE_COLUMN_INDICES = {
    key: np.asarray(
        [PEPTDEEP_FRAGMENT_TYPES.index(frag_type) for frag_type in fragment_types],
        dtype=np.int64,
    )
    for key, fragment_types in LOSS_AWARE_CHANNELS.items()
}


_PRECURSOR_FIELDS = (
    "sequence",
    "mods",
    "mod_sites",
    "charge",
    "nAA",
    "metadata_project_name",
    "metadata_partition_name",
    "metadata_raw_name",
)


def _sample_shard(args: tuple[Path, int, int]) -> pd.DataFrame:
    """Sample non-K/R precursors from one observed train shard."""
    path, per_shard, seed = args
    with path.open("rb") as handle:
        table = ipc.open_stream(handle).read_all()
    missing = set(_PRECURSOR_FIELDS).difference(table.column_names)
    if missing:
        raise KeyError(f"{path} is missing calibration columns: {sorted(missing)}")
    non_kr = pc.fill_null(
        pc.match_substring_regex(pc.utf8_upper(table.column("sequence")), pattern=r"[^KR]$"),
        fill_value=False,
    )
    candidates = np.flatnonzero(non_kr.to_numpy(zero_copy_only=False))
    if candidates.size == 0:
        return pd.DataFrame()
    shard_seed = int.from_bytes(hashlib.blake2b(path.name.encode(), digest_size=8).digest(), "little")
    rng = np.random.default_rng([seed, shard_seed])
    chosen = rng.choice(candidates, size=min(per_shard, candidates.size), replace=False)
    frame = table.select(list(_PRECURSOR_FIELDS)).take(chosen).to_pandas()
    frame.insert(0, "row_id", [f"{path.name}:{int(index)}" for index in chosen])
    return frame.rename(
        columns={
            "metadata_project_name": "project",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "raw_name",
        }
    )


def sample_nontryptic_precursors(
    train_dir: Path,
    *,
    samples: int = 20_000,
    seed: int = 42,
    workers: int = 1,
) -> pd.DataFrame:
    """Deterministically sample non-K/R precursors from observed spectra."""
    if samples < 1:
        raise ValueError("samples must be at least 1.")
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    shards = sorted(train_dir.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No Arrow shards in {train_dir}")
    per_shard = max(1, -(-samples // len(shards)))
    tasks = [(path, per_shard, seed) for path in shards]
    if workers == 1:
        frames = [_sample_shard(task) for task in tasks]
    else:
        with multiprocessing.Pool(min(workers, len(tasks))) as pool:
            frames = pool.map(_sample_shard, tasks)
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise ValueError("No non-K/R rows were available for dropout calibration.")
    sampled = pd.concat(frames, ignore_index=True)
    if len(sampled) > samples:
        sampled = sampled.sample(n=samples, random_state=seed)
    return sampled.sort_values("row_id").reset_index(drop=True)


def load_original_rows(train_dir: Path, row_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Load the observed peaks for each sampled row, addressed as ``<shard file>:<row index>``."""
    ids_by_shard: dict[str, list[int]] = defaultdict(list)
    for row_id in row_ids:
        shard_name, row_idx_raw = row_id.rsplit(":", maxsplit=1)
        ids_by_shard[shard_name].append(int(row_idx_raw))

    rows: dict[str, dict[str, Any]] = {}
    for shard_name, row_indices in ids_by_shard.items():
        shard_path = train_dir / shard_name
        if not shard_path.exists():
            raise FileNotFoundError(f"Referenced Arrow shard does not exist: {shard_path}")
        with shard_path.open("rb") as handle:
            table = ipc.open_stream(handle).read_all()
        indices = np.asarray(row_indices, dtype=np.int64)
        invalid = indices[(indices < 0) | (indices >= table.num_rows)]
        if invalid.size:
            raise IndexError(
                f"Referenced row index {invalid[0]} is out of range for {shard_path} with {table.num_rows} rows."
            )
        selected_rows = table.take(indices).to_pylist()
        rows.update(
            zip(
                (f"{shard_name}:{row_idx}" for row_idx in row_indices),
                selected_rows,
                strict=True,
            )
        )
    if len(rows) != len(set(row_ids)):
        missing = sorted(set(row_ids).difference(rows))
        raise RuntimeError(f"Failed to load {len(missing)} referenced original rows: {missing[:10]}")
    return rows


def observed_presence_matrix(row: dict[str, Any], mz_matrix: np.ndarray, *, tolerance_da: float) -> np.ndarray:
    """Map observed a/b/c/x/y/z labels onto their direct and neutral-loss PeptDeep channels."""
    nAA = int(row["nAA"])  # noqa: N806  # nAA mirrors the peptdeep schema field name
    present = np.zeros((nAA - 1, len(PEPTDEEP_FRAGMENT_TYPES)), dtype=bool)
    observed_mzs = np.asarray(row["mzs"], dtype=np.float32)
    fragment_types = np.asarray(row["fragment_types"], dtype=np.uint8)
    fragment_charges = np.asarray(row["fragment_charges"], dtype=np.uint8)
    fragment_numbers = np.asarray(row["fragment_numbers"], dtype=np.uint8)

    valid_number = (fragment_numbers > 0) & (fragment_numbers < nAA)
    for (series, charge), candidate_cols in _LOSS_AWARE_COLUMN_INDICES.items():
        peak_indices = np.flatnonzero(
            valid_number & (fragment_types == SERIES_MAPPING[series]) & (fragment_charges == charge)
        )
        if peak_indices.size == 0:
            continue
        numbers = fragment_numbers[peak_indices]
        row_indices = numbers - 1 if series in _NTERM_SERIES else nAA - numbers - 1
        deltas = np.abs(mz_matrix[row_indices[:, None], candidate_cols] - observed_mzs[peak_indices, None])
        finite = np.isfinite(deltas)
        best_indices = np.argmin(np.where(finite, deltas, np.inf), axis=1)
        best_deltas = np.take_along_axis(deltas, best_indices[:, None], axis=1).ravel()
        matched = finite.any(axis=1) & (best_deltas <= tolerance_da)
        present[row_indices[matched], candidate_cols[best_indices[matched]]] = True
    return present


def build_ion_table(
    precursor_df: pd.DataFrame,
    original_rows: dict[str, dict[str, Any]],
    predictions: dict[str, np.ndarray],
    mz_matrices: dict[str, np.ndarray],
    *,
    tolerance_da: float,
) -> pd.DataFrame:
    """Build the fragment-type, prediction, and observation columns used for fitting."""
    fragment_types: list[np.ndarray] = []
    predicted_intensities: list[np.ndarray] = []
    observed_presence: list[np.ndarray] = []
    for row_id in precursor_df["row_id"].astype(str):
        observed = observed_presence_matrix(original_rows[row_id], mz_matrices[row_id], tolerance_da=tolerance_da)
        predicted = predictions[row_id]
        if predicted.shape != observed.shape:
            raise ValueError(
                f"Prediction shape {predicted.shape} does not match observed-ion shape {observed.shape} for {row_id}."
            )
        fragment_types.append(np.tile(_CHANNEL_TYPES, predicted.shape[0]))
        predicted_intensities.append(predicted.ravel().astype(np.float32, copy=False))
        observed_presence.append(observed.ravel())

    ion_df = pd.DataFrame(
        {
            "frag_type": np.concatenate(fragment_types),
            "predicted_intensity": np.concatenate(predicted_intensities),
            "observed_present": np.concatenate(observed_presence),
        }
    )
    ion_df["predicted_bin"] = pd.cut(
        ion_df["predicted_intensity"],
        bins=INTENSITY_BIN_EDGES,
        labels=INTENSITY_BIN_LABELS,
        include_lowest=True,
    )
    return ion_df


def fit_dropout_table(
    ion_df: pd.DataFrame,
    *,
    min_keep_prob: float,
    max_keep_prob: float,
) -> pd.DataFrame:
    """Fit a complete finite keep-probability table."""
    grouped = ion_df.groupby(["frag_type", "predicted_bin"], observed=False)["observed_present"].agg(
        possible="size", observed_present_rate="mean"
    )
    index = pd.MultiIndex.from_product(
        [PEPTDEEP_FRAGMENT_TYPES, INTENSITY_BIN_LABELS],
        names=["frag_type", "predicted_bin"],
    )
    table = grouped.reindex(index).reset_index()
    table["possible"] = table["possible"].fillna(0).astype(int)
    table["observed_present_rate"] = table.groupby("frag_type", sort=False)["observed_present_rate"].transform(
        lambda values: values.ffill().bfill()
    )
    if table["observed_present_rate"].isna().any():
        missing = table.loc[table["observed_present_rate"].isna(), "frag_type"].unique().tolist()
        raise RuntimeError(f"No calibration observations for fragment types: {missing}")
    table["recommended_keep_prob"] = table["observed_present_rate"].clip(
        lower=min_keep_prob,
        upper=max_keep_prob,
    )
    table["recommended_dropout_prob"] = 1.0 - table["recommended_keep_prob"]
    return table


def calibrate_dropout(  # noqa: PLR0913
    train_dir: Path,
    model_root: Path,
    context_path: Path,
    output: Path,
    *,
    samples: int = 20_000,
    seed: int = 42,
    batch_size: int = 1_024,
    mz_tolerance_da: float = 0.05,
    min_keep_prob: float = 0.05,
    max_keep_prob: float = 0.98,
    workers: int = 1,
    overwrite: bool = False,
    prediction_factory: Callable[[Path, Path], Callable[[pd.DataFrame], dict[str, np.ndarray]]] | None = None,
    fragment_mz_fn: Callable[[pd.DataFrame], dict[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Calibrate PeptDeep dropout directly from an observed train split."""
    if min_keep_prob > max_keep_prob:
        raise ValueError("min_keep_prob cannot exceed max_keep_prob.")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {output}. Use --overwrite.")
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(output.with_suffix(".log"))

    sampled = sample_nontryptic_precursors(train_dir, samples=samples, seed=seed, workers=workers)
    sampled_count = len(sampled)
    supported = peptide_support_mask(sampled)
    precursor_df = sampled.loc[supported].reset_index(drop=True)
    if precursor_df.empty:
        raise ValueError("No sampled peptides are supported by PeptDeep.")
    original_rows = load_original_rows(train_dir, precursor_df["row_id"].tolist())

    if prediction_factory is None:
        prediction_fn = make_peptdeep_prediction_fn(model_root, context_path, batch_size=batch_size)
    else:
        prediction_fn = prediction_factory(model_root, context_path)
    predictions = prediction_fn(precursor_df)
    mz_matrices = (build_fragment_mz_matrices if fragment_mz_fn is None else fragment_mz_fn)(precursor_df)
    ion_df = build_ion_table(
        precursor_df,
        original_rows,
        predictions,
        mz_matrices,
        tolerance_da=mz_tolerance_da,
    )
    table = fit_dropout_table(
        ion_df,
        min_keep_prob=min_keep_prob,
        max_keep_prob=max_keep_prob,
    )
    table.to_csv(output, index=False)

    summary = {
        "train_dir": str(train_dir),
        "model_root": str(model_root),
        "context_path": str(context_path),
        "output": str(output),
        "requested_samples": samples,
        "sampled_non_kr_rows": sampled_count,
        "supported_rows": len(precursor_df),
        "possible_ions": len(ion_df),
        "dropout_table_rows": len(table),
        "seed": seed,
        "batch_size": batch_size,
        "mz_tolerance_da": mz_tolerance_da,
        "keep_probability_clip": [min_keep_prob, max_keep_prob],
    }
    summary_path = output.with_name(f"{output.stem}_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    logger.info("Wrote {} and {}", output, summary_path)
    return summary


@app.command()
def main(  # noqa: PLR0913
    train_dir: Annotated[Path, typer.Option(help="Observed train split with real peak lists.")],
    model_root: Annotated[Path, typer.Option(help="PeptDeep Kontext model root.")],
    context_path: Annotated[Path, typer.Option(help="Learned TTO context.json.")],
    output: Annotated[Path, typer.Option(help="Destination dropout_table.csv.")],
    samples: Annotated[int, typer.Option(min=1)] = 20_000,
    seed: Annotated[int, typer.Option(min=0)] = 42,
    batch_size: Annotated[int, typer.Option(min=1)] = 1_024,
    mz_tolerance_da: Annotated[float, typer.Option(min=0.0)] = 0.05,
    min_keep_prob: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.05,
    max_keep_prob: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.98,
    workers: Annotated[int, typer.Option(min=1)] = 1,
    overwrite: Annotated[bool, typer.Option()] = False,  # noqa: FBT002
) -> None:
    """Fit a complete loss-aware PeptDeep dropout table."""
    calibrate_dropout(
        train_dir,
        model_root,
        context_path,
        output,
        samples=samples,
        seed=seed,
        batch_size=batch_size,
        mz_tolerance_da=mz_tolerance_da,
        min_keep_prob=min_keep_prob,
        max_keep_prob=max_keep_prob,
        workers=workers,
        overwrite=overwrite,
    )


if __name__ == "__main__":
    app()
