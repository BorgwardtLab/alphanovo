"""Build the per-donor peptide confirmation table for a dia_search cohort.

`dia_search` writes an aggregate report per donor, not the per-peptide join that
downstream figures need: which predicted peptides entered a donor's search FASTA, and
which of those the paired DIA runs then identified at 1% FDR. That join is the only
evidence that separates a de novo claim from an independent measurement, so it is
rebuilt here from the three artifacts the pipeline already leaves behind — the
prediction CSV, the extended FASTA and the DIA-NN report.

Nothing is inferred about the search itself. Membership comes from reading the appended
records out of `extended.fasta`, so a table built from a mass-equivalent run describes
that run, and a table built from an exact run describes that one.

The output reproduces the frozen schema:
`donor`, `peptide`, `prediction_score_max`, `prediction_rows`, `bagged`,
`appended_to_extended_fasta`, `best_q_value`, `confirmed`, `confirmed_neat`,
`confirmed_spec`, `accepted_rows`.
"""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils.mass_equivalent import STANDARD_AMINO_ACIDS
from alphanovo.utils.peptides import normalize_peptide_sequence

app = typer.Typer(add_completion=False)

Q_VALUE_MAX = 0.01
APPENDED_HEADER_PREFIX = ">a|alphanovo"
PREPARATIONS = {"confirmed_neat": "_Neat_", "confirmed_spec": "_SPEC_"}
COLUMNS = (
    "donor",
    "peptide",
    "prediction_score_max",
    "prediction_rows",
    "bagged",
    "appended_to_extended_fasta",
    "best_q_value",
    "confirmed",
    "confirmed_neat",
    "confirmed_spec",
    "accepted_rows",
)


def read_appended_peptides(fasta: Path) -> set[str]:
    """Return the peptides a run appended to its search FASTA.

    Read from the FASTA rather than recomputed from the prediction filter, so the answer
    holds whatever the filter did — including a mass-equivalence screen that dropped
    candidates the reference already explains.
    """
    appended: set[str] = set()
    keep = False
    with fasta.open() as handle:
        for line in handle:
            if line.startswith(">"):
                keep = line.startswith(APPENDED_HEADER_PREFIX)
            elif keep and line.strip():
                appended.add(normalize_peptide_sequence(line.strip().upper()))
    if not appended:
        raise ValueError(f"{fasta} contains no appended records")
    return appended


def read_predictions(path: Path, min_score: float) -> pd.DataFrame:
    """Collapse a prediction CSV to one row per peptide above the score cutoff."""
    frame = pd.read_csv(
        path,
        usecols=["score", "peptide_prediction_detokenized_unmodified", "sequence_with_bags"],
    ).dropna(subset=["score", "peptide_prediction_detokenized_unmodified"])
    kept = frame.loc[frame["score"] >= min_score].copy()
    if kept.empty:
        raise ValueError(f"{path} has no prediction at or above score {min_score}")
    kept["peptide"] = (
        kept["peptide_prediction_detokenized_unmodified"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map(normalize_peptide_sequence)
    )
    # The decoder can emit an <unk> token where it could not name a residue. Such a string
    # is not a peptide, can never appear in a FASTA or a DIA report, and is dropped rather
    # than carried as a candidate that is unfalsifiable by construction.
    sequenced = kept["peptide"].str.fullmatch(f"[{STANDARD_AMINO_ACIDS}]+")
    if not sequenced.all():
        logger.info(
            "{}: dropping {:,} prediction rows without a full residue sequence", path.name, int((~sequenced).sum())
        )
    kept = kept.loc[sequenced]
    # A bag is an unresolved run of residues the decoder could not order, spelled "[...]"
    # in sequence_with_bags; the peptide column already holds its concrete best guess.
    kept["has_bag"] = kept["sequence_with_bags"].astype(str).str.contains(r"\[", regex=True, na=False)
    return kept.groupby("peptide", as_index=False).agg(
        prediction_score_max=("score", "max"),
        prediction_rows=("score", "size"),
        bagged=("has_bag", "any"),
    )


def read_accepted_identifications(search_dir: Path, q_max: float) -> pd.DataFrame:
    """Return accepted DIA identifications with normalized peptides."""
    report = search_dir / "report.parquet"
    frame = pq.read_table(report, columns=["Run", "Stripped.Sequence", "Q.Value"]).to_pandas()
    accepted = frame.loc[frame["Q.Value"] <= q_max].copy()
    if accepted.empty:
        raise ValueError(f"{report} has no identification at or below q-value {q_max}")
    accepted["peptide"] = accepted["Stripped.Sequence"].astype(str).map(normalize_peptide_sequence)
    return accepted


def donor_confirmations(
    donor: str, prediction_csv: Path, donor_dir: Path, min_score: float, q_max: float
) -> pd.DataFrame:
    """Join one donor's predictions, appended FASTA records and DIA identifications."""
    predictions = read_predictions(prediction_csv, min_score)
    appended = read_appended_peptides(donor_dir / "extended.fasta")
    accepted = read_accepted_identifications(donor_dir / "search_dia_files_diann", q_max)

    table = predictions.assign(
        donor=donor,
        appended_to_extended_fasta=predictions["peptide"].isin(appended),
        best_q_value=predictions["peptide"].map(accepted.groupby("peptide")["Q.Value"].min()),
        accepted_rows=predictions["peptide"].map(accepted.groupby("peptide").size()).fillna(0).astype(int),
    )
    for column, marker in PREPARATIONS.items():
        hits = set(accepted.loc[accepted["Run"].str.contains(marker, regex=False), "peptide"])
        table[column] = table["peptide"].isin(hits)
    table["confirmed"] = table["confirmed_neat"] | table["confirmed_spec"]

    if not table["prediction_score_max"].between(min_score, 1).all():
        raise ValueError(f"{donor}: prediction scores fall outside [{min_score}, 1]")
    if table["peptide"].duplicated().any():
        raise ValueError(f"{donor}: duplicate peptide after collapsing predictions")
    if not table["confirmed"].equals(table["best_q_value"].notna()):
        raise ValueError(f"{donor}: confirmation disagrees with the accepted q-values")
    return table.loc[:, list(COLUMNS)]


@app.command()
def run(
    cohort_root: Path = typer.Option(..., help="dia_search cohort directory holding cohort_manifest.tsv."),
    out_root: Path = typer.Option(None, help="Destination root; defaults to the cohort directory."),
    q_max: float = typer.Option(Q_VALUE_MAX, help="Run-level q-value cutoff for an accepted identification."),
) -> None:
    """Write per-donor and cohort peptide confirmation tables.

    Parameters
    ----------
    cohort_root : pathlib.Path
        Cohort directory with `cohort_manifest.tsv` and one directory per donor.
    out_root : pathlib.Path | None
        Destination root. Defaults to `cohort_root`.
    q_max : float
        Run-level q-value cutoff.
    """
    manifest = pd.read_csv(cohort_root / "cohort_manifest.tsv", sep="\t")
    out_root = out_root or cohort_root
    tables = []
    for row in manifest.itertuples():
        table = donor_confirmations(
            row.donor,
            Path(row.prediction_csv),
            cohort_root / row.donor,
            float(row.min_score),
            q_max,
        )
        destination = out_root / row.donor / "peptide_confirmations.tsv"
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(destination, sep="\t", index=False)
        tables.append(table)
        logger.info(
            "{}: {:,} candidates, {:,} appended, {:,} confirmed",
            row.donor,
            len(table),
            int(table["appended_to_extended_fasta"].sum()),
            int(table["confirmed"].sum()),
        )

    cohort = pd.concat(tables, ignore_index=True)
    cohort_path = out_root / "peptide_confirmations.tsv"
    if cohort_path.exists():
        raise FileExistsError(f"refusing to overwrite {cohort_path}")
    cohort.to_csv(cohort_path, sep="\t", index=False)
    logger.info(
        "cohort: {:,} rows, {:,} appended, {:,} confirmed across {} donors",
        len(cohort),
        int(cohort["appended_to_extended_fasta"].sum()),
        int(cohort["confirmed"].sum()),
        cohort["donor"].nunique(),
    )


if __name__ == "__main__":
    app()
