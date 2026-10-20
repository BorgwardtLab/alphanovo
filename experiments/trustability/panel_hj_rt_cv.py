"""Retention-time and repeat-injection CV tables for the manuscript MPNST population."""

import json
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.trustability.mpnst_inputs import (
    ACCEPTANCE_RULE,
    DEFAULT_DETECTIONS,
    DEFAULT_REPORT,
    DEFAULT_SPECLIB,
    MAX_PEP,
    MIN_LENGTH,
    OUT_DIR,
    WELL_LINES,
    library_retention_times,
    load_report,
)

MIN_REPLICATES_FOR_CV = 3

app = typer.Typer(add_completion=False)


def retention_time_table(frame: pd.DataFrame, speclib: Path) -> pd.DataFrame:
    """Observed median RT per peptide and charge beside the library prediction."""
    table = frame.rename(columns={"Precursor.Charge": "charge", "RT": "rt"})
    best = table.loc[table.groupby(["peptide", "charge"]).PEP.idxmin(), ["peptide", "charge", "sequence"]]
    summary = table.groupby(["side", "peptide", "charge"], as_index=False).agg(
        rt=("rt", "median"), n_runs=("Run", "nunique")
    )
    summary = summary.merge(best, on=["peptide", "charge"])
    library = library_retention_times(speclib, set(summary.sequence))
    return summary.merge(library, on=["sequence", "charge"], how="left")


def cv_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Coefficient of variation of precursor quantity across injections of one well.

    A precursor is an I/L-equivalent modified sequence at one charge. A run that reports
    several I/L spellings of it contributes its lowest-PEP row, and the precursor needs at
    least three distinct runs of the cell line and IFNg condition.
    """
    quantified = frame[frame["Precursor.Normalised"] > 0].copy()
    quantified["precursor"] = quantified["Modified.Sequence"].map(normalize_peptide_sequence)
    quantified = quantified.sort_values("PEP", kind="stable").drop_duplicates(["Run", "precursor", "Precursor.Charge"])
    grouped = quantified.groupby(["well", "line", "side", "precursor", "Precursor.Charge"])
    table = grouped.agg(
        n_injections=("Run", "nunique"),
        mean_quantity=("Precursor.Normalised", "mean"),
        sd_quantity=("Precursor.Normalised", "std"),
    ).reset_index()
    table = table[table.n_injections >= MIN_REPLICATES_FOR_CV].copy()
    table["cv_pct"] = 100 * table.sd_quantity / table.mean_quantity
    return table.rename(columns={"Precursor.Charge": "charge"})


@app.command()
def main(
    report: Path = typer.Option(DEFAULT_REPORT),
    detections: Path = typer.Option(DEFAULT_DETECTIONS),
    speclib: Path = typer.Option(DEFAULT_SPECLIB),
    out_dir: Path = typer.Option(OUT_DIR),
) -> None:
    """Write panel_h_rt.csv.gz, panel_j_cv.csv.gz and the receipt."""
    frame = load_report(report, detections)
    rt = retention_time_table(frame, speclib)
    cv = cv_table(frame)

    out_dir.mkdir(parents=True, exist_ok=True)
    rt.to_csv(out_dir / "panel_h_rt.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    cv.to_csv(out_dir / "panel_j_cv.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    receipt = {
        "report": str(report),
        "detections": str(detections),
        "speclib": str(speclib),
        "acceptance_rule": ACCEPTANCE_RULE,
        "pep_max_exclusive": MAX_PEP,
        "min_length": MIN_LENGTH,
        "min_replicates_for_cv": MIN_REPLICATES_FOR_CV,
        "wells": WELL_LINES,
        "runs": sorted(frame.Run.unique()),
        "counts": {
            "precursor_rows": len(frame),
            "appended_rows": int((frame.side == "appended").sum()),
            "canonical_rows": int((frame.side == "canonical").sum()),
            "appended_peptides": int(frame.loc[frame.side == "appended", "peptide"].nunique()),
            "folded_peptides": int(frame.loc[frame.origin == "folded", "peptide"].nunique()),
            "canonical_peptides": int(frame.loc[frame.side == "canonical", "peptide"].nunique()),
            "rt_rows": len(rt),
            "rt_rows_with_library_rt": int(rt.library_rt.notna().sum()),
            "cv_rows": len(cv),
            "cv_rows_appended": int((cv.side == "appended").sum()),
            "cv_rows_canonical": int((cv.side == "canonical").sum()),
        },
    }
    (out_dir / "panel_hj_rt_cv_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote panel_h_rt.csv.gz ({} rows), panel_j_cv.csv.gz ({} rows)", len(rt), len(cv))


if __name__ == "__main__":
    app()
