"""Pool a cohort's competed PSMs and report how well each candidate feature separates them.

Per-sample decoy counts are thin — a plasma donor yields a few hundred against ten thousand
targets — so a per-sample, per-length split leaves most groups below the minimum population
the calibration itself requires. Pooling the cohort is what makes the question answerable.

Precursor mass error is recomputed here from the source prediction CSV and spectrum HDF so a
cohort published before modification masses were carried can still be assessed without a
re-run.
"""

import json
from pathlib import Path

import h5py
import pandas as pd
import pyarrow.parquet as pq
import typer
from loguru import logger

from kaleidoscope.precursor import modification_masses, precursor_ppm_abs
from kaleidoscope.result_io import RUN_CONTRACT_KEY
from kaleidoscope.search import normalize_il
from kaleidoscope.separation import attach_match_mode, feature_separation

app = typer.Typer(add_completion=False)

REPORT_FEATURES = ("Score", "precursor_ppm_abs")


def _run_inputs(psm_results: Path) -> dict[str, object]:
    """Return the run contract's recorded input identities."""
    metadata = pq.read_metadata(psm_results).metadata
    key = RUN_CONTRACT_KEY.encode() if isinstance(RUN_CONTRACT_KEY, str) else RUN_CONTRACT_KEY
    assert key in metadata, "a published result carries its run contract"
    return json.loads(metadata[key])["inputs"]


def _recomputed_ppm(sample_dir: Path, psms: pd.DataFrame) -> pd.Series:
    """Recompute precursor mass error including modification masses."""
    inputs = _run_inputs(sample_dir / "psm_results.parquet")
    predictions = pd.read_csv(inputs["predictions"]["path"])
    rank_zero = predictions.loc[predictions["beam_rank"].eq(0)] if "beam_rank" in predictions else predictions
    with h5py.File(inputs["spectrum_hdf"]["path"], "r") as handle:
        group = handle["library/precursor_df"]
        precursors = pd.DataFrame(
            {
                "spec_idx": group["spec_idx"][:],
                "charge": group["charge"][:],
                "precursor_mz": group["precursor_mz"][:],
            }
        )
    modified_column = (
        "peptide_prediction_detokenized"
        if "peptide_prediction_detokenized" in rank_zero
        else "peptide_prediction_detokenized_unmodified"
    )
    merged = (
        psms[["spec_idx", "Sequence"]]
        .merge(rank_zero[["spec_idx", modified_column]], on="spec_idx", how="left")
        .merge(precursors, on="spec_idx", how="left")
    )
    assert len(merged) == len(psms), "recomputation cannot change the spectrum population"
    ppm = precursor_ppm_abs(
        merged["Sequence"].map(normalize_il).to_numpy(),
        merged["precursor_mz"].to_numpy(),
        merged["charge"].to_numpy(),
        modification_masses(merged[modified_column].to_numpy()),
    )
    return pd.Series(ppm, index=psms.index)


def _load_sample(sample_dir: Path) -> pd.DataFrame:
    """Load one published sample with match-mode labels and a corrected ppm column."""
    psms = pd.read_parquet(sample_dir / "psm_results.parquet")
    psms = attach_match_mode(
        psms,
        pd.read_parquet(sample_dir / "psm_mappings.parquet"),
        pd.read_parquet(sample_dir / "provenance.parquet"),
    )
    psms["precursor_ppm_abs"] = _recomputed_ppm(sample_dir, psms)
    psms["sample"] = sample_dir.name
    return psms


@app.command()
def main(
    results_root: str = typer.Option(..., help="directory holding one subdirectory per published sample"),
    out_csv: str = typer.Option(..., help="where to write the pooled separation report"),
    by_match_mode: bool = typer.Option(  # noqa: FBT001
        True,  # noqa: FBT003
        help="stratify by realization route as well as pool and length",
    ),
) -> None:
    """Report pooled target/decoy separation for one cohort."""
    root = Path(results_root)
    samples = sorted(path for path in root.iterdir() if (path / "psm_results.parquet").exists())
    if not samples:
        raise ValueError(f"no published samples under {root}")
    logger.info("pooling {} samples from {}", len(samples), root)
    pooled = pd.concat([_load_sample(path) for path in samples], ignore_index=True)
    states = pooled["competition_state"].value_counts().to_dict()
    logger.info("pooled {} spectra; competition states {}", len(pooled), states)
    strata = ("match_mode",) if by_match_mode else ()
    report = feature_separation(pooled, REPORT_FEATURES, extra_strata=strata)
    scored = report.loc[report["reason"].eq("ok")]
    logger.info("{} of {} groups were populous enough to score", len(scored), len(report))
    if not scored.empty:
        summary = scored.groupby("feature")["auc_strength"].agg(["count", "median", "max"])
        logger.info("separation strength by feature\n{}", summary.to_string())
    destination = Path(out_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(destination, index=False)
    logger.info("wrote {} rows to {}", len(report), destination)
    unpooled = feature_separation(pooled, REPORT_FEATURES)
    unpooled.to_csv(destination.with_name(destination.stem + "_pooled_routes.csv"), index=False)


if __name__ == "__main__":
    app()
