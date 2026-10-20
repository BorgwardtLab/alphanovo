"""MPNST inputs and population selection shared by the Figure 3 table producers."""

from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from loguru import logger

TRACK_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/mpnst_beam10_window_bags")
DEFAULT_REPORT = TRACK_DIR / "search_mpnst_dia_files_diann/report.parquet"
DEFAULT_SPECLIB = TRACK_DIR / "speclib.parquet"
DEFAULT_MANIFEST = TRACK_DIR / "extended.extend_manifest.json"
DEFAULT_DETECTIONS = Path("/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/outputs/mpnst_detections.csv")
OUT_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/outputs")
DEFAULT_WORK = Path("data/trustability_panels/dia_agreement_work")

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
MAX_PEP = 0.01
MIN_LENGTH = 9
POPULATION_SIDE = {"Canonical": "canonical", "Noncanonical": "appended"}
REPORT_COLUMNS = [
    "Run",
    "Stripped.Sequence",
    "Modified.Sequence",
    "Precursor.Charge",
    "Q.Value",
    "PEP",
    "RT",
    "Precursor.Normalised",
]
ACCEPTANCE_RULE = (
    "PEP < 0.01 and stripped length >= 9 (Figure 6 detection gate; no q-value cut); "
    "population from the Figure 6 detection matrix: Canonical -> canonical, Noncanonical "
    "(origins alphanovo and folded) -> appended; Source match and peptides absent from the "
    "matrix excluded"
)


def normalize_il(sequence: str) -> str:
    """Collapse leucine onto isoleucine, as the Figure 6 population tables do."""
    return sequence.strip().upper().replace("L", "I")


def _well(run: str) -> str | None:
    tail = run.split("_HumanP1_", 1)[-1].split("_")
    return tail[1] if len(tail) > 1 and tail[1] in WELL_LINES else None


def load_report(report: Path, detections: Path) -> pd.DataFrame:
    """Accepted MPNST precursor rows labelled by the Figure 6 population.

    Parameters
    ----------
    report : pathlib.Path
        DIA-NN report of the Figure 6 MPNST search.
    detections : pathlib.Path
        Figure 6 ``mpnst_detections.csv`` (peptide, population, origin, wells).

    Returns
    -------
    pandas.DataFrame
        One row per report row that passes the detection gate and belongs to one of the two
        populations, with ``well``, ``line``, ``sequence`` (library spelling), ``peptide``
        (I/L-normalised), ``side`` and ``origin``.
    """
    frame = pd.read_parquet(report, columns=REPORT_COLUMNS)
    frame["well"] = frame.Run.map(_well)
    if frame.well.isna().any():
        raise ValueError(f"runs outside the MPNST wells: {sorted(frame.loc[frame.well.isna(), 'Run'].unique())}")
    gate = (frame["PEP"] < MAX_PEP) & (frame["Stripped.Sequence"].str.len() >= MIN_LENGTH)
    frame = frame[gate].copy()
    frame["sequence"] = frame["Stripped.Sequence"]
    frame["peptide"] = frame["Stripped.Sequence"].map(normalize_il)

    matrix = pd.read_csv(detections, usecols=["peptide", "population", "origin"])
    matrix["peptide"] = matrix.peptide.map(normalize_il)
    frame = frame.merge(matrix, on="peptide", how="left", validate="many_to_one")
    excluded = ~frame.population.isin(POPULATION_SIDE)
    logger.info(
        "Gate PEP<{} len>={}: {} rows; excluded {} rows ({} source-match rows, {} rows of peptides outside the matrix)",
        MAX_PEP,
        MIN_LENGTH,
        len(frame),
        int(excluded.sum()),
        int((frame.population == "Source match").sum()),
        int(frame.population.isna().sum()),
    )
    frame = frame[~excluded].copy()
    frame["side"] = frame.population.map(POPULATION_SIDE)
    frame["line"] = frame.well.map(WELL_LINES)
    logger.info(
        "Accepted MPNST precursors: {} rows, {} runs, {} appended peptides ({} folded), {} canonical peptides",
        len(frame),
        frame.Run.nunique(),
        frame.loc[frame.side == "appended", "peptide"].nunique(),
        frame.loc[frame.origin == "folded", "peptide"].nunique(),
        frame.loc[frame.side == "canonical", "peptide"].nunique(),
    )
    return frame


def library_retention_times(speclib: Path, sequences: set[str]) -> pd.DataFrame:
    """One library retention time per library spelling and charge.

    The library value is the peptdeep prediction the search space was built from, in the
    model's normalised units; the report's ``Predicted.RT`` is that value after DIA-NN
    recalibrates it to each run and cannot test the prediction.
    """
    rows = (
        ds.dataset(str(speclib), format="parquet")
        .to_table(
            columns=["Stripped.Sequence", "Precursor.Charge", "RT"],
            filter=pc.field("Stripped.Sequence").isin(sorted(sequences)),
        )
        .to_pandas()
    )
    rows = rows.drop_duplicates(["Stripped.Sequence", "Precursor.Charge"])
    return rows.rename(columns={"Stripped.Sequence": "sequence", "Precursor.Charge": "charge", "RT": "library_rt"})


def predicted_grids(speclib: Path, sequences: set[str]) -> pd.DataFrame:
    """Library fragment intensities (b/y, no loss) for the wanted spellings, per-precursor normalised."""
    columns = [
        "Stripped.Sequence",
        "Precursor.Charge",
        "Fragment.Type",
        "Fragment.Charge",
        "Fragment.Series.Number",
        "Relative.Intensity",
    ]
    condition = pc.field("Stripped.Sequence").isin(sorted(sequences)) & (pc.field("Fragment.Loss.Type") == "noloss")
    frame = (
        ds.dataset(str(speclib), format="parquet")
        .to_table(columns=columns, filter=condition)
        .to_pandas()
        .rename(
            columns={
                "Stripped.Sequence": "sequence",
                "Precursor.Charge": "precursor_charge",
                "Fragment.Type": "series",
                "Fragment.Charge": "fragment_charge",
                "Fragment.Series.Number": "number",
                "Relative.Intensity": "predicted",
            }
        )
    )
    frame = frame.drop_duplicates(["sequence", "precursor_charge", "series", "fragment_charge", "number"])
    peak = frame.groupby(["sequence", "precursor_charge"]).predicted.transform("max")
    frame["predicted"] = frame.predicted / peak
    logger.info("Library: {} fragment rows for {} spellings", len(frame), frame.sequence.nunique())
    return frame
