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

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Annotated, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import typer
from alphabase.peptide.fragment import FRAGMENT_TYPES, SERIES_MAPPING, parse_charged_frag_type
from loguru import logger
from pyarrow import ipc

from alphanovo.dataset.peptdeep_backbone import (
    INTENSITY_BIN_EDGES,
    INTENSITY_BIN_LABELS,
    PEPTDEEP_FRAGMENT_TYPES,
)
from alphanovo.utils.logging import configure_logging
from scripts.peptdeep_kontext_common import (
    build_fragment_mz_matrices,
    make_peptdeep_prediction_fn,
    peptide_support_mask,
)

app = typer.Typer(add_completion=False)

_SERIES_BY_CODE = {code: series for series, code in SERIES_MAPPING.items()}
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


def load_nontryptic_precursors(analysis_dir: Path) -> pd.DataFrame:
    """Load supported non-tryptic sampled precursors for calibration."""
    rows_df = pd.read_json(analysis_dir / "sampled_rows.json")
    rows_df = rows_df[rows_df["stratum"].str.startswith("nontryptic_nonKR")].copy()
    precursor_df = pd.read_parquet(analysis_dir / "sampled_precursors.parquet")
    precursor_df = precursor_df[precursor_df["row_id"].isin(rows_df["row_id"])].copy()
    precursor_df = precursor_df[peptide_support_mask(precursor_df)].copy()
    return precursor_df.reset_index(drop=True)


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
        for row_idx in row_indices:
            if not 0 <= row_idx < table.num_rows:
                raise IndexError(
                    f"Referenced row index {row_idx} is out of range for {shard_path} with {table.num_rows} rows."
                )
            rows[f"{shard_name}:{row_idx}"] = {name: table.column(name)[row_idx].as_py() for name in table.schema.names}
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

    for peak_idx, raw_type in enumerate(fragment_types):
        series = _SERIES_BY_CODE.get(int(raw_type))
        if series is None:
            continue
        charge = int(fragment_charges[peak_idx])
        if charge not in (1, 2):
            continue
        number = int(fragment_numbers[peak_idx])
        if number <= 0 or number >= nAA:
            continue
        row_idx = number - 1 if series in _NTERM_SERIES else nAA - number - 1
        candidates = LOSS_AWARE_CHANNELS[(series, charge)]
        candidate_cols = np.asarray(
            [PEPTDEEP_FRAGMENT_TYPES.index(frag_type) for frag_type in candidates], dtype=np.int64
        )
        deltas = np.abs(mz_matrix[row_idx, candidate_cols] - observed_mzs[peak_idx])
        finite = np.isfinite(deltas)
        if not finite.any():
            continue
        best_idx = int(np.argmin(np.where(finite, deltas, np.inf)))
        if float(deltas[best_idx]) <= tolerance_da:
            present[row_idx, int(candidate_cols[best_idx])] = True
    return present


def build_ion_table(
    precursor_df: pd.DataFrame,
    original_rows: dict[str, dict[str, Any]],
    predictions: dict[str, np.ndarray],
    mz_matrices: dict[str, np.ndarray],
    *,
    tolerance_da: float,
) -> pd.DataFrame:
    """Build one row per possible PeptDeep channel and fragment position."""
    records: list[pd.DataFrame] = []
    channel_types = np.asarray(PEPTDEEP_FRAGMENT_TYPES, dtype=object)
    parsed_types = [parse_charged_frag_type(frag_type) for frag_type in PEPTDEEP_FRAGMENT_TYPES]
    channel_series = np.asarray(
        [_SERIES_BY_CODE[FRAGMENT_TYPES[frag_type].series_id] for frag_type, _ in parsed_types],
        dtype=object,
    )
    channel_charges = np.asarray([charge for _, charge in parsed_types], dtype=np.int8)
    for precursor in precursor_df.to_dict("records"):
        row_id = str(precursor["row_id"])
        observed = observed_presence_matrix(original_rows[row_id], mz_matrices[row_id], tolerance_da=tolerance_da)
        predicted = predictions[row_id]
        nAA = int(precursor["nAA"])  # noqa: N806  # nAA mirrors the peptdeep schema field name
        row_indices, col_indices = np.indices(predicted.shape)
        flat_rows = row_indices.ravel()
        flat_cols = col_indices.ravel()
        fragment_numbers = np.where(
            np.isin(channel_series[flat_cols], list(_NTERM_SERIES)),
            flat_rows + 1,
            nAA - flat_rows - 1,
        )
        records.append(
            pd.DataFrame(
                {
                    "row_id": row_id,
                    "sequence": str(precursor["sequence"]),
                    "mods": str(precursor["mods"] or ""),
                    "charge": int(precursor["charge"]),
                    "nAA": nAA,
                    "frag_type": channel_types[flat_cols],
                    "series": channel_series[flat_cols],
                    "ion_charge": channel_charges[flat_cols],
                    "fragment_number": fragment_numbers.astype(np.int16, copy=False),
                    "predicted_intensity": predicted.ravel().astype(np.float32, copy=False),
                    "observed_present": observed.ravel(),
                }
            )
        )
    ion_df = pd.concat(records, ignore_index=True)
    ion_df["predicted_bin"] = pd.cut(
        ion_df["predicted_intensity"],
        bins=INTENSITY_BIN_EDGES,
        labels=INTENSITY_BIN_LABELS,
        include_lowest=True,
    )
    return ion_df


def summarize_ions(
    ion_df: pd.DataFrame,
    output_dir: Path,
    *,
    min_keep_prob: float,
    max_keep_prob: float,
) -> None:
    """Write calibration summaries."""
    by_type = (
        ion_df.groupby("frag_type", dropna=False)
        .agg(
            possible=("observed_present", "size"),
            observed_present_rate=("observed_present", "mean"),
            predicted_mean=("predicted_intensity", "mean"),
            predicted_median=("predicted_intensity", "median"),
            predicted_q90=("predicted_intensity", lambda values: values.quantile(0.90)),
            predicted_q99=("predicted_intensity", lambda values: values.quantile(0.99)),
        )
        .reset_index()
    )
    by_type.to_csv(output_dir / "nontryptic_loss_aware_ion_presence_by_type.csv", index=False)
    by_bin = (
        ion_df.groupby(["frag_type", "predicted_bin"], dropna=False, observed=False)
        .agg(
            possible=("observed_present", "size"),
            observed_present_rate=("observed_present", "mean"),
            predicted_mean=("predicted_intensity", "mean"),
            predicted_median=("predicted_intensity", "median"),
        )
        .reset_index()
    )
    # Some (fragment type, intensity bin) cells are physically unreachable — b_NH3_z1 above 0.5
    # never occurs, since that ion is essentially never a base peak. Those cells hold no
    # observations and would otherwise emit NaN, which the dropout table rejects at load time.
    # Carry the nearest populated lower-intensity bin forward, which matches the monotone trend
    # of keep probability with intensity, and name every cell that was filled.
    # groupby(observed=False) already emits rows in ascending bin-category order per fragment
    # type, so a forward fill walks from lower to higher intensity. Re-sorting would risk
    # lexicographic order and carry the wrong neighbour.
    empty = by_bin["possible"] == 0
    if empty.any():
        filled = by_bin.loc[empty, ["frag_type", "predicted_bin"]].to_records(index=False)
        logger.warning(
            "Filling {} unobserved dropout cells by carrying the previous bin forward: {}",
            int(empty.sum()),
            ", ".join(f"{f}/{b}" for f, b in filled),
        )
        by_bin["observed_present_rate"] = by_bin.groupby("frag_type", observed=False)["observed_present_rate"].ffill()

    by_bin["recommended_keep_prob"] = by_bin["observed_present_rate"].clip(
        lower=min_keep_prob,
        upper=max_keep_prob,
    )
    if by_bin["recommended_keep_prob"].isna().any():
        missing = by_bin.loc[by_bin["recommended_keep_prob"].isna(), ["frag_type", "predicted_bin"]]
        raise RuntimeError(f"Dropout table still has unfilled cells:\n{missing.to_string(index=False)}")
    by_bin["recommended_dropout_prob"] = 1.0 - by_bin["recommended_keep_prob"]
    by_bin.to_csv(output_dir / "nontryptic_loss_aware_dropout_table.csv", index=False)
    threshold_rows = []
    for threshold in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        tmp = ion_df.assign(
            predicted_above=ion_df["predicted_intensity"] >= threshold,
            predicted_only=(ion_df["predicted_intensity"] >= threshold) & (~ion_df["observed_present"]),
            observed_and_predicted=(ion_df["predicted_intensity"] >= threshold) & ion_df["observed_present"],
        )
        summary = (
            tmp.groupby("frag_type", dropna=False)
            .agg(
                possible=("observed_present", "size"),
                predicted_above=("predicted_above", "sum"),
                predicted_only=("predicted_only", "sum"),
                observed_and_predicted=("observed_and_predicted", "sum"),
            )
            .reset_index()
        )
        summary["threshold"] = threshold
        summary["predicted_only_fraction_of_predicted"] = summary["predicted_only"] / summary[
            "predicted_above"
        ].replace(0, np.nan)
        threshold_rows.append(summary)
    threshold_df = pd.concat(threshold_rows, ignore_index=True)
    threshold_df.to_csv(output_dir / "nontryptic_loss_aware_predicted_only_by_threshold.csv", index=False)


def write_report(output_dir: Path, ion_df: pd.DataFrame) -> None:
    """Write a compact Markdown calibration report."""
    status = Counter(ion_df["frag_type"])
    lines = [
        "# PeptDeepPTCM Loss-Aware Dropout Calibration",
        "",
        f"Rows: `{ion_df['row_id'].nunique()}`.",
        f"Possible loss-aware ions: `{len(ion_df)}`.",
        f"Channels: `{json.dumps(dict(status), sort_keys=True)}`.",
        "",
        "Primary output:",
        "",
        "- `nontryptic_loss_aware_dropout_table.csv`",
        "",
        "Use this file as `--dropout-table` for `build_peptdeep_backbone_parallel.py`.",
    ]
    (output_dir / "nontryptic_loss_aware_dropout_report.md").write_text("\n".join(lines) + "\n")


@app.command()
def main(  # noqa: PLR0913
    analysis_dir: Annotated[Path, typer.Option(help="Directory containing sampled calibration inputs.")],
    train_dir: Annotated[Path, typer.Option(help="Materialized train split containing observed peaks.")],
    model_root: Annotated[Path, typer.Option(help="Directory containing the Kontext downstream model.")],
    output_dir: Annotated[Path, typer.Option(help="Destination for calibration outputs.")],
    batch_size: Annotated[int, typer.Option(min=1)] = 1024,
    mz_tolerance_da: Annotated[float, typer.Option(min=0.0)] = 0.05,
    min_keep_prob: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.05,
    max_keep_prob: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.98,
) -> None:
    """Run loss-aware dropout calibration."""
    if min_keep_prob > max_keep_prob:
        raise ValueError("--min-keep-prob cannot exceed --max-keep-prob.")
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "peptdeepptcm_loss_aware_dropout_calibration.log")
    precursor_df = load_nontryptic_precursors(analysis_dir)
    original_rows = load_original_rows(train_dir, precursor_df["row_id"].tolist())
    logger.info("Calibrating on {} supported non-tryptic rows", len(precursor_df))
    prediction_fn = make_peptdeep_prediction_fn(
        model_root,
        analysis_dir / "learned_contexts.json",
        batch_size=batch_size,
    )
    predictions = prediction_fn(precursor_df)
    mz_matrices = build_fragment_mz_matrices(precursor_df)
    ion_df = build_ion_table(
        precursor_df,
        original_rows,
        predictions,
        mz_matrices,
        tolerance_da=mz_tolerance_da,
    )
    ion_df.to_parquet(output_dir / "nontryptic_loss_aware_ion_table.parquet", index=False)
    summarize_ions(
        ion_df,
        output_dir,
        min_keep_prob=min_keep_prob,
        max_keep_prob=max_keep_prob,
    )
    write_report(output_dir, ion_df)
    logger.info("Wrote {}", output_dir / "nontryptic_loss_aware_dropout_report.md")


if __name__ == "__main__":
    app()
