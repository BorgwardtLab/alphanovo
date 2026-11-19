"""MPNST population selection shared by the Figure 3 table producers.

Paths and selection settings come from the ``mpnst`` section of ``figures.yaml``; the
population itself is the Figure 6 ``mpnst_detections.csv`` that section names.
"""

from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from loguru import logger
from pyarrow import csv

from alphanovo.utils.peptides import normalize_peptide_sequence

POPULATION_SIDE = {"Canonical": "canonical", "Noncanonical": "appended"}
LIBRARY_COLUMNS = {
    "sequence": "StrippedPeptide",
    "precursor_charge": "PrecursorCharge",
    "library_rt": "RT",
    "series": "FragmentType",
    "fragment_charge": "FragmentCharge",
    "number": "FragmentNumber",
    "predicted": "RelativeIntensity",
    "loss": "FragmentLossType",
}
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


def _well(run: str, well_lines: dict[str, str]) -> str | None:
    tail = run.split("_HumanP1_", 1)[-1].split("_")
    return tail[1] if len(tail) > 1 and tail[1] in well_lines else None


def load_report(report: Path, detections: Path, settings: dict) -> pd.DataFrame:
    """Accepted MPNST precursor rows labelled by the Figure 6 population.

    Parameters
    ----------
    report : pathlib.Path
        DIA-NN report of the Figure 6 MPNST search.
    detections : pathlib.Path
        Figure 6 ``mpnst_detections.csv`` (peptide, population, origin, wells).
    settings : dict
        ``max_pep`` (inclusive), ``min_length`` and ``well_lines`` (well to cell line and
        IFNg condition) of the ``mpnst`` configuration section.

    Returns
    -------
    pandas.DataFrame
        One row per report row that passes the detection gate and belongs to one of the two
        populations, with ``well``, ``line``, ``sequence`` (library spelling), ``peptide``
        (I/L-normalised), ``side`` and ``origin``.
    """
    max_pep, min_length, well_lines = settings["max_pep"], settings["min_length"], settings["well_lines"]
    frame = pd.read_parquet(report, columns=REPORT_COLUMNS)
    frame["well"] = frame.Run.map(lambda run: _well(run, well_lines))
    if frame.well.isna().any():
        raise ValueError(f"runs outside the MPNST wells: {sorted(frame.loc[frame.well.isna(), 'Run'].unique())}")
    gate = (frame["PEP"] <= max_pep) & (frame["Stripped.Sequence"].str.len() >= min_length)
    frame = frame[gate].copy()
    frame["sequence"] = frame["Stripped.Sequence"]
    frame["peptide"] = frame["Stripped.Sequence"].map(normalize_peptide_sequence)

    matrix = pd.read_csv(detections, usecols=["peptide", "population", "origin"])
    matrix["peptide"] = matrix.peptide.map(normalize_peptide_sequence)
    frame = frame.merge(matrix, on="peptide", how="left", validate="many_to_one")
    excluded = ~frame.population.isin(POPULATION_SIDE)
    logger.info(
        "Gate PEP<={} len>={}: {} rows; excluded {} rows ({} source-match rows, {} rows of peptides outside the matrix)",
        max_pep,
        min_length,
        len(frame),
        int(excluded.sum()),
        int((frame.population == "Source match").sum()),
        int(frame.population.isna().sum()),
    )
    frame = frame[~excluded].copy()
    frame["side"] = frame.population.map(POPULATION_SIDE)
    frame["line"] = frame.well.map(well_lines)
    logger.info(
        "Accepted MPNST precursors: {} rows, {} runs, {} appended peptides ({} folded), {} canonical peptides",
        len(frame),
        frame.Run.nunique(),
        frame.loc[frame.side == "appended", "peptide"].nunique(),
        frame.loc[frame.origin == "folded", "peptide"].nunique(),
        frame.loc[frame.side == "canonical", "peptide"].nunique(),
    )
    return frame


def accepted_exemplar(accepted: pd.DataFrame, exemplars: list[dict]) -> pd.Series:
    """The accepted row of the first configured example precursor that this population accepts.

    Parameters
    ----------
    accepted : pandas.DataFrame
        Best-PEP precursors of the population, as :func:`best_precursors` returns them.
    exemplars : list of dict
        Candidate examples in preference order, each with ``sequence`` and ``charge``.

    Returns
    -------
    pandas.Series
        The chosen precursor's row, with its best-PEP ``Run`` and its ``PEP``.
    """
    for candidate in exemplars:
        rows = accepted[(accepted.sequence == candidate["sequence"]) & (accepted.charge == candidate["charge"])]
        if not rows.empty:
            logger.info("Example precursor {} {}+", candidate["sequence"], candidate["charge"])
            return rows.iloc[0]
    raise ValueError(f"none of the configured examples is in the population: {exemplars}")


def best_precursors(frame: pd.DataFrame) -> pd.DataFrame:
    """The best-PEP spelling and run of each I/L-normalised peptide and charge.

    The retention-time table keys on the same peptide and charge, so every panel describes one
    set of precursors, and the fragment evidence is sliced from this spelling in this run.
    """
    best = frame.loc[frame.groupby(["peptide", "Precursor.Charge"]).PEP.idxmin()]
    return best[["Run", "sequence", "peptide", "Precursor.Charge", "side", "origin", "PEP", "Q.Value"]].rename(
        columns={"Precursor.Charge": "charge"}
    )


def library_dataset(speclib: Path) -> ds.Dataset:
    """The AlphaPeptDeep spectral library TSV that the search space was built from, as a dataset."""
    return ds.dataset(str(speclib), format=ds.CsvFileFormat(parse_options=csv.ParseOptions(delimiter="\t")))


def library_retention_times(speclib: Path, sequences: set[str]) -> pd.DataFrame:
    """One library retention time per library spelling and charge.

    The library value is the peptdeep prediction the search space was built from, in the
    model's normalised units; the report's ``Predicted.RT`` is that value after DIA-NN
    recalibrates it to each run and cannot test the prediction.
    """
    rows = (
        library_dataset(speclib)
        .to_table(
            columns={
                "sequence": pc.field(LIBRARY_COLUMNS["sequence"]),
                "charge": pc.field(LIBRARY_COLUMNS["precursor_charge"]),
                "library_rt": pc.field(LIBRARY_COLUMNS["library_rt"]),
            },
            filter=pc.field(LIBRARY_COLUMNS["sequence"]).isin(sorted(sequences)),
        )
        .to_pandas()
    )
    return rows.drop_duplicates(["sequence", "charge"])


def predicted_grids(speclib: Path, sequences: set[str]) -> pd.DataFrame:
    """Library fragment intensities (b/y, no loss) for the wanted spellings, per-precursor normalised."""
    columns = {
        key: pc.field(LIBRARY_COLUMNS[key])
        for key in ("sequence", "precursor_charge", "series", "fragment_charge", "number", "predicted")
    }
    condition = pc.field(LIBRARY_COLUMNS["sequence"]).isin(sorted(sequences)) & (
        pc.field(LIBRARY_COLUMNS["loss"]) == "noloss"
    )
    frame = library_dataset(speclib).to_table(columns=columns, filter=condition).to_pandas()
    frame = frame.drop_duplicates(["sequence", "precursor_charge", "series", "fragment_charge", "number"])
    peak = frame.groupby(["sequence", "precursor_charge"]).predicted.transform("max")
    frame["predicted"] = frame.predicted / peak
    logger.info("Library: {} fragment rows for {} spellings", len(frame), frame.sequence.nunique())
    return frame
