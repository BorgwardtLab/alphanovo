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

import hashlib
import json
import os
import shutil
import tempfile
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

GENERATION_ROOT_NAME = ".peptide_confirmation_generations"
CURRENT_GENERATION_NAME = "peptide_confirmations"
GENERATION_MANIFEST_NAME = "generation.json"


def read_appended_peptides(fasta: Path) -> set[str]:
    """Return the peptides a run appended to its search FASTA.

    Read from the FASTA instead of recomputing the prediction filter so the result includes every
    filter decision, including mass-equivalence exclusions.

    Parameters
    ----------
    fasta : pathlib.Path
        Search FASTA containing appended AlphaNovo records.

    Returns
    -------
    set of str
        Normalized sequences from appended records.

    Raises
    ------
    ValueError
        If the FASTA contains no appended records.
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
    """Collapse prediction rows above a score cutoff by normalized peptide.

    Parameters
    ----------
    path : pathlib.Path
        Prediction CSV with scores, decoded sequences, and anchor-bag sequences.
    min_score : float
        Inclusive minimum prediction score.

    Returns
    -------
    pandas.DataFrame
        One row per peptide with its maximum score, source-row count, and bag indicator.

    Raises
    ------
    ValueError
        If no prediction reaches ``min_score``.
    """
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
    """Return accepted DIA identifications with normalized peptides.

    Parameters
    ----------
    search_dir : pathlib.Path
        DIA search directory containing ``report.parquet``.
    q_max : float
        Inclusive maximum run-level q-value.

    Returns
    -------
    pandas.DataFrame
        Accepted report rows with a normalized ``peptide`` column.

    Raises
    ------
    ValueError
        If the report contains no identification at or below ``q_max``.
    """
    report = search_dir / "report.parquet"
    accepted = pq.read_table(
        report,
        columns=["Run", "Stripped.Sequence", "Q.Value"],
        filters=[("Q.Value", "<=", q_max)],
    ).to_pandas()
    if accepted.empty:
        raise ValueError(f"{report} has no identification at or below q-value {q_max}")
    accepted["peptide"] = accepted["Stripped.Sequence"].astype(str).map(normalize_peptide_sequence)
    return accepted


def donor_confirmations(
    donor: str, prediction_csv: Path, donor_dir: Path, min_score: float, q_max: float
) -> pd.DataFrame:
    """Join one donor's predictions, appended FASTA records, and DIA identifications.

    Parameters
    ----------
    donor : str
        Donor identifier written to every output row.
    prediction_csv : pathlib.Path
        Donor prediction CSV.
    donor_dir : pathlib.Path
        Donor search directory containing the extended FASTA and DIA report.
    min_score : float
        Inclusive minimum prediction score.
    q_max : float
        Inclusive maximum run-level identification q-value.

    Returns
    -------
    pandas.DataFrame
        One row per normalized prediction peptide with FASTA-admission and confirmation evidence.

    Raises
    ------
    ValueError
        If an input has no qualifying records or the joined confirmation invariants fail.
    """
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
        table[column] = table["appended_to_extended_fasta"] & table["peptide"].isin(hits)
    table["confirmed"] = table["appended_to_extended_fasta"] & table["best_q_value"].notna()

    if not table["prediction_score_max"].between(min_score, 1).all():
        raise ValueError(f"{donor}: prediction scores fall outside [{min_score}, 1]")
    if table["peptide"].duplicated().any():
        raise ValueError(f"{donor}: duplicate peptide after collapsing predictions")
    if not table["confirmed"].equals(table["confirmed_neat"] | table["confirmed_spec"]):
        raise ValueError(f"{donor}: preparation confirmations disagree with the accepted q-values")
    return table.loc[:, list(COLUMNS)]


def _file_identity(path: Path) -> dict[str, int | str]:
    resolved = path.resolve(strict=True)
    stat = resolved.stat()
    if not resolved.is_file() or stat.st_size <= 0:
        raise ValueError(f"confirmation input is not a non-empty file: {resolved}")
    return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _prediction_path(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else manifest_path.parent / path


def generation_record(cohort_root: Path, manifest: pd.DataFrame, q_max: float) -> dict:
    """Describe every material input behind one confirmation generation."""
    manifest_path = cohort_root / "cohort_manifest.tsv"
    donors = []
    for row in manifest.itertuples(index=False):
        donor_dir = cohort_root / row.donor
        donors.append(
            {
                "donor": row.donor,
                "min_score": float(row.min_score),
                "prediction": _file_identity(_prediction_path(manifest_path, row.prediction_csv)),
                "extended_fasta": _file_identity(donor_dir / "extended.fasta"),
                "dia_report": _file_identity(donor_dir / "search_dia_files_diann" / "report.parquet"),
            }
        )
    return {
        "schema": 1,
        "q_max": q_max,
        "cohort_manifest": _file_identity(manifest_path),
        "donors": donors,
    }


def _generation_digest(record: dict) -> str:
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_generation(out_root: Path, digest: str, tables: dict[str, pd.DataFrame], record: dict) -> Path:
    generations = out_root / GENERATION_ROOT_NAME
    generations.mkdir(parents=True, exist_ok=True)
    destination = generations / digest
    if destination.exists():
        existing = json.loads((destination / GENERATION_MANIFEST_NAME).read_text(encoding="utf-8"))
        if existing != record:
            raise RuntimeError(f"confirmation generation digest collision at {destination}")
        return destination

    staging = Path(tempfile.mkdtemp(prefix=f".{digest}.", dir=generations))
    try:
        for donor, table in tables.items():
            donor_dir = staging / donor
            donor_dir.mkdir()
            table.to_csv(donor_dir / "peptide_confirmations.tsv", sep="\t", index=False)
        cohort = pd.concat(list(tables.values()), ignore_index=True)
        cohort.to_csv(staging / "peptide_confirmations.tsv", sep="\t", index=False)
        (staging / GENERATION_MANIFEST_NAME).write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging.replace(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def _replace_symlink(path: Path, target: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(target, target_is_directory=False)
    temporary.replace(path)


def _publish_generation(out_root: Path, generation: Path, donors: tuple[str, ...]) -> None:
    cohort_path = out_root / "peptide_confirmations.tsv"
    if cohort_path.is_dir() and not cohort_path.is_symlink():
        raise IsADirectoryError(cohort_path)
    cohort_path.unlink(missing_ok=True)
    for donor in donors:
        _replace_symlink(
            out_root / donor / "peptide_confirmations.tsv",
            Path("..") / CURRENT_GENERATION_NAME / donor / "peptide_confirmations.tsv",
        )
    _replace_symlink(
        out_root / CURRENT_GENERATION_NAME,
        Path(GENERATION_ROOT_NAME) / generation.name,
    )
    _replace_symlink(cohort_path, Path(CURRENT_GENERATION_NAME) / "peptide_confirmations.tsv")


@app.command()
def run(
    cohort_root: Path = typer.Option(..., help="dia_search cohort directory holding cohort_manifest.tsv."),
    out_root: Path = typer.Option(None, help="Destination root; defaults to the cohort directory."),
    q_max: float = typer.Option(Q_VALUE_MAX, help="Run-level q-value cutoff for an accepted identification."),
) -> None:
    """Publish all donor and cohort confirmation tables as one resumable generation."""
    manifest_path = cohort_root / "cohort_manifest.tsv"
    manifest = pd.read_csv(manifest_path, sep="\t")
    out_root = out_root or cohort_root
    tables: dict[str, pd.DataFrame] = {}
    for row in manifest.itertuples(index=False):
        prediction_csv = _prediction_path(manifest_path, row.prediction_csv)
        table = donor_confirmations(row.donor, prediction_csv, cohort_root / row.donor, float(row.min_score), q_max)
        tables[row.donor] = table
        logger.info(
            "{}: {:,} candidates, {:,} appended, {:,} confirmed",
            row.donor,
            len(table),
            int(table["appended_to_extended_fasta"].sum()),
            int(table["confirmed"].sum()),
        )
    if len(tables) != len(manifest) or len(tables) == 0:
        raise ValueError(f"{manifest_path} must name one unique donor per row")
    record = generation_record(cohort_root, manifest, q_max)
    generation = _write_generation(out_root, _generation_digest(record), tables, record)
    _publish_generation(out_root, generation, tuple(tables))
    cohort = pd.concat(list(tables.values()), ignore_index=True)
    logger.info(
        "published generation {}: {:,} rows, {:,} appended, {:,} confirmed across {} donors",
        generation.name,
        len(cohort),
        int(cohort["appended_to_extended_fasta"].sum()),
        int(cohort["confirmed"].sum()),
        cohort["donor"].nunique(),
    )


if __name__ == "__main__":
    app()
