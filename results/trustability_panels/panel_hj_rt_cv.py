"""Extract MPNST HLA-I panel data for the trustability figure from existing searches.

Reads the HumanP1 extended-FASTA DIA search and classifies every accepted precursor as
appended (a de novo peptide added to the search space) or canonical (present in the
reference proteome), then writes one tidy CSV per panel. The search database is never
modified: appended peptides are recognised by sequence membership in the
``alphanovo_peptide_*`` records of the FASTA the library was built from, because the
spectral library carries numeric protein identifiers that cannot be traced back to
headers.

Outputs
-------
panel_h_rt.csv.gz (one row per peptide and charge)
    Observed retention time against the library prediction, one row per peptide and charge.
panel_j_cv.csv.gz
    Per-peptide quantification CV across repeat injections of one well, for panel k.
panel_f_exemplar_candidates.csv
    Appended peptides that also carry a ribosome-profiling ORF assignment, ranked by
    evidence, for the panel f exemplar.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence

DARK_ROOT = Path("/fs/pool/pool-mann-projects/Lebedev/dark")
DEFAULT_REPORT = DARK_ROOT / "HumanP1/diann_search/DIA_results/report.parquet"
DEFAULT_FASTA = DARK_ROOT / "shared/fasta/combined_human_reference_extended.fasta"
DEFAULT_ORF_TABLE = DARK_ROOT / "HumanP1/dark_proteome/step06_mapping/dark_explained_by_riboseq.tsv"
DEFAULT_PREDICTION_ROOT = DARK_ROOT / "HumanP1/DDA/raw/alphanovo_old"
DEFAULT_SPECLIB = DARK_ROOT / "HumanP1/speclib/combined_human_reference_extended_speclib_no_hlafilter_alphanovo.tsv"
OUT_DIR = Path(__file__).resolve().parent

MPNST_WELLS = ("C7", "C8", "C9", "C10", "C11", "C12", "D1", "D2")
WELL_LINES = {
    "C7": "90-8TL",
    "C8": "90-8TL +IFN",
    "C9": "S462",
    "C10": "S462 +IFN",
    "C11": "88-14",
    "C12": "88-14 +IFN",
    "D1": "88-3T",
    "D2": "88-3T +IFN",
}
APPENDED_PREFIX = "alphanovo_peptide"
Q_WORKING = 0.01
ACCEPT_PEP = 0.01
PREDICTION_SCORE_MIN = 0.9
MIN_REPLICATES_FOR_CV = 3
REPORT_COLUMNS = [
    "Run",
    "Stripped.Sequence",
    "Precursor.Charge",
    "Q.Value",
    "PEP",
    "RT",
    "Predicted.RT",
    "Precursor.Normalised",
    "Ms1.Profile.Corr",
]

app = typer.Typer(add_completion=False)


def appended_peptides(fasta: Path) -> set[str]:
    """I/L-normalised sequences of the peptide records appended to the reference FASTA."""
    peptides: set[str] = set()
    keep = False
    for line in fasta.read_text().splitlines():
        if line.startswith(">"):
            keep = line[1:].startswith(APPENDED_PREFIX)
        elif keep and line:
            peptides.add(normalize_peptide_sequence(line.strip().upper()))
    return peptides


def _well(run: str) -> str | None:
    """Plate well of a DIA run name, or None when the run is not an MPNST well."""
    tail = run.split("_HumanP1_", 1)[-1].split("_")
    return tail[1] if len(tail) > 1 and tail[1] in MPNST_WELLS else None


def load_report(report: Path, fasta: Path) -> pd.DataFrame:
    """Accepted MPNST precursors, labelled appended or canonical.

    Acceptance is the accept list of the calibration panels' per-peptide filter: reported
    q-value and PEP both at most 1%, so the deployment panels describe the filtered output.
    """
    frame = pd.read_parquet(report, columns=REPORT_COLUMNS)
    frame["well"] = frame.Run.map(_well)
    frame = frame[frame.well.notna() & (frame["Q.Value"] <= Q_WORKING) & (frame["PEP"] <= ACCEPT_PEP)].copy()
    frame["sequence"] = frame["Stripped.Sequence"]
    frame["peptide"] = frame["Stripped.Sequence"].map(normalize_peptide_sequence)
    appended = appended_peptides(fasta)
    frame["side"] = np.where(frame.peptide.isin(appended), "appended", "canonical")
    frame["line"] = frame.well.map(WELL_LINES)
    logger.info(
        "MPNST precursors at q<={} and PEP<=0.01: {} rows, {} runs, {} appended peptides, {} canonical",
        Q_WORKING,
        len(frame),
        frame.Run.nunique(),
        frame.loc[frame.side == "appended", "peptide"].nunique(),
        frame.loc[frame.side == "canonical", "peptide"].nunique(),
    )
    return frame


def library_retention_times(speclib: Path) -> pd.DataFrame:
    """One library retention time per peptide and charge.

    The library value is the AlphaPeptDeep prediction the search space was built from, in
    the model's own normalised units. The report's ``Predicted.RT`` is that value after
    DIA-NN recalibrates it against each run, so it agrees with the observation by
    construction and cannot test the prediction.
    """
    table = pd.read_csv(speclib, sep="\t", usecols=["StrippedPeptide", "PrecursorCharge", "RT"])
    table["peptide"] = table.StrippedPeptide.map(normalize_peptide_sequence)
    table = table.drop_duplicates(["peptide", "PrecursorCharge"])
    return table.rename(columns={"PrecursorCharge": "charge", "RT": "library_rt"})[["peptide", "charge", "library_rt"]]


def retention_time_table(frame: pd.DataFrame, speclib: Path) -> pd.DataFrame:
    """One row per peptide and charge: the observed RT as the median over the runs it was
    accepted in, beside the library prediction, so a peptide seen in many injections does not
    weigh more than one seen once."""
    table = frame.rename(columns={"Precursor.Charge": "charge", "RT": "rt"})
    table = table.groupby(["side", "peptide", "charge"], as_index=False).agg(
        rt=("rt", "median"), n_runs=("Run", "nunique")
    )
    table = table.merge(library_retention_times(speclib), on=["peptide", "charge"], how="left")
    return table.assign(rt=table.rt.round(4), library_rt=table.library_rt.round(6))


def cv_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Coefficient of variation of precursor quantity across injections of one well."""
    quantified = frame[frame["Precursor.Normalised"] > 0]
    grouped = quantified.groupby(["well", "line", "side", "peptide", "Precursor.Charge"])["Precursor.Normalised"]
    table = grouped.agg(n_injections="size", mean_quantity="mean", sd_quantity="std").reset_index()
    table = table[table.n_injections >= MIN_REPLICATES_FOR_CV]
    table["cv_pct"] = (100 * table.sd_quantity / table.mean_quantity).round(3)
    return table.drop(columns=["mean_quantity", "sd_quantity"]).rename(columns={"Precursor.Charge": "charge"})


def exemplar_table(frame: pd.DataFrame, orf_table: Path, prediction_root: Path) -> pd.DataFrame:
    """Appended MPNST peptides carrying a ribosome-profiling ORF assignment.

    The ORF assignment comes from the dark-proteome pipeline, which ran on the DDA
    identifications; the de novo score comes from the prediction set the search space was
    built from, so the exemplar is anchored in both.
    """
    orfs = pd.read_csv(orf_table, sep="\t")
    orfs["peptide"] = orfs.peptide.map(normalize_peptide_sequence)
    orfs = orfs.drop_duplicates("peptide")

    scores = []
    for well in MPNST_WELLS:
        stem = f"20251126_OA3_Eno03_16p3min_MW_DDA_HumanP1_{well}"
        path = prediction_root / stem / f"{stem}_predictions.csv"
        predictions = pd.read_csv(path, usecols=["peptide_prediction_detokenized_unmodified", "score"])
        predictions = predictions[predictions.score >= PREDICTION_SCORE_MIN]
        predictions["peptide"] = predictions.peptide_prediction_detokenized_unmodified.map(normalize_peptide_sequence)
        predictions["dda_well"] = well
        scores.append(predictions[["peptide", "score", "dda_well"]])
    best_score = (
        pd.concat(scores)
        .sort_values("score", ascending=False)
        .drop_duplicates("peptide")
        .rename(columns={"score": "de_novo_score"})
    )

    appended = frame[frame.side == "appended"]
    best_hit = appended.sort_values("PEP").drop_duplicates("peptide")
    table = best_hit.merge(orfs[["peptide", "orf_id", "orf_type", "gene"]], on="peptide").merge(
        best_score, on="peptide"
    )
    columns = [
        "sequence",
        "peptide",
        "well",
        "line",
        "Run",
        "Precursor.Charge",
        "PEP",
        "Ms1.Profile.Corr",
        "rt_error",
        "orf_type",
        "gene",
        "orf_id",
        "de_novo_score",
        "dda_well",
    ]
    table["rt_error"] = table.RT - table["Predicted.RT"]
    return table[columns].rename(columns={"Precursor.Charge": "charge"}).sort_values("PEP")


@app.command()
def main(  # noqa: PLR0913
    report: Path = typer.Option(DEFAULT_REPORT, help="DIA-NN report of the extended-FASTA search."),
    fasta: Path = typer.Option(DEFAULT_FASTA, help="FASTA the spectral library was built from."),
    orf_table: Path = typer.Option(DEFAULT_ORF_TABLE, help="Dark-proteome ribosome-profiling assignments."),
    prediction_root: Path = typer.Option(DEFAULT_PREDICTION_ROOT, help="Per-well de novo prediction directories."),
    speclib: Path = typer.Option(
        DEFAULT_SPECLIB, help="Spectral library the search used, for the uncalibrated predicted RT."
    ),
    out_dir: Path = typer.Option(OUT_DIR, help="Destination for the per-panel CSVs."),
) -> None:
    """Write the MPNST panel tables and a receipt of what went into them."""
    frame = load_report(report, fasta)
    rt = retention_time_table(frame, speclib)
    cv = cv_table(frame)
    exemplars = exemplar_table(frame, orf_table, prediction_root)

    out_dir.mkdir(parents=True, exist_ok=True)
    rt.to_csv(out_dir / "panel_h_rt.csv.gz", index=False)
    cv.to_csv(out_dir / "panel_j_cv.csv.gz", index=False)
    exemplars.to_csv(out_dir / "panel_f_exemplar_candidates.csv", index=False)
    receipt = {
        "report": str(report),
        "fasta": str(fasta),
        "orf_table": str(orf_table),
        "prediction_root": str(prediction_root),
        "speclib": str(speclib),
        "wells": {well: WELL_LINES[well] for well in MPNST_WELLS},
        "q_value_max": Q_WORKING,
        "accept_pep_max": ACCEPT_PEP,
        "prediction_score_min": PREDICTION_SCORE_MIN,
        "min_replicates_for_cv": MIN_REPLICATES_FOR_CV,
        "runs": sorted(frame.Run.unique()),
        "counts": {
            "precursor_rows": len(frame),
            "appended_peptides": int(frame.loc[frame.side == "appended", "peptide"].nunique()),
            "canonical_peptides": int(frame.loc[frame.side == "canonical", "peptide"].nunique()),
            "cv_rows": len(cv),
            "exemplar_candidates": len(exemplars),
        },
    }
    (out_dir / "panel_hj_rt_cv_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Wrote panel_h_rt.csv.gz ({} rows), panel_j_cv.csv.gz ({}), panel_f_exemplar_candidates.csv ({})",
        len(rt),
        len(cv),
        len(exemplars),
    )


if __name__ == "__main__":
    app()
