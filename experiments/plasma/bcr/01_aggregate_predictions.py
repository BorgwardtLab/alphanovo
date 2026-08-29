"""Aggregate AlphaNovo DDA predictions across the 18 individuals into one table.

Pipeline
--------
::

    alphanovo/*_predictions.csv
           |
           v
    best-PSM per (individual, peptide) by score
           |
           v
    results/peptides_all.parquet
    results/peptides_spectrum_level.parquet
    results/peptide_summary.tsv

AlphaNovo score is a log-prob style confidence; higher is better. The unfiltered
table is persisted so thresholds can be applied downstream.

Both tables carry the prediction's modified spelling (``peptide_mod``) and unresolved-region
pattern (``sequence_with_bags``) beside the sequence. Later stages need all three to apply exact,
mass-equivalent, carbamidomethyl-aware, and unresolved-region matching. The pattern and modified
spelling cannot be recovered from a peptide string, so dropping them here silently removes match
types from every downstream reference search.
"""

import re
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.plasma.bcr.plasma_bcr_data import RESULTS_DIR
from experiments.plasma.plasma_config import N_DONORS

app = typer.Typer(add_completion=False)

IND_RE = re.compile(r"_Ind(?P<ind>\d+)_", re.IGNORECASE)
SCORE_CUTOFFS = (-1.0, -0.5, 0.0, 0.5, 0.9)
MIN_PEP_LEN = 6
# Columns read from every prediction CSV. ``sequence_with_bags`` stores the unresolved-region
# pattern, and ``peptide_prediction_detokenized`` carries the carbamidomethyl sites used to generate
# mass-equivalent spellings. Both are properties of the prediction that cannot be recovered from
# the sequence, so matching stages cannot apply those match types without them.
PREDICTION_COLS = (
    "prec_charge",
    "prec_mz",
    "score",
    "spec_idx",
    "peptide_prediction_detokenized",
    "peptide_prediction_detokenized_unmodified",
    "sequence_with_bags",
)


def parse_individual(fname: str) -> int:
    """Extract the individual number from a prediction filename."""
    m = IND_RE.search(fname)
    if not m:
        raise ValueError(f"Cannot parse individual id from {fname}")
    return int(m.group("ind"))


def load_one(path: Path) -> pd.DataFrame:
    """Load and clean one AlphaNovo prediction CSV.

    Parameters
    ----------
    path : Path
        Path to a ``*_predictions.csv`` file.

    Returns
    -------
    pd.DataFrame
        Spectrum-level predictions for one individual with peptides of length
        >= 6 retained, carrying the modified spelling and unresolved-region pattern required by
        downstream matching.

    Raises
    ------
    ValueError
        If the file lacks a prediction column. A missing column indicates an older export, not a
        prediction without a pattern. The error names the file instead of silently removing match
        types from every downstream stage.
    """
    header = pd.read_csv(path, nrows=0).columns
    missing = [column for column in PREDICTION_COLS if column not in header]
    if missing:
        raise ValueError(f"{path} lacks prediction column(s) {missing}; re-export it with them")

    df = pd.read_csv(path, usecols=list(PREDICTION_COLS))
    df = df.rename(
        columns={
            "peptide_prediction_detokenized": "peptide_mod",
            "peptide_prediction_detokenized_unmodified": "peptide",
        }
    )
    df["individual"] = parse_individual(path.name)
    df["source_file"] = path.name
    df = df.dropna(subset=["peptide"])
    df = df[df["peptide"].str.len() >= MIN_PEP_LEN]
    df["pep_len"] = df["peptide"].str.len()
    assert not df.empty, f"{path} holds no prediction of at least {MIN_PEP_LEN} residues"
    assert df["sequence_with_bags"].notna().any(), f"{path} holds no anchor-bag pattern at all"
    return df


def prediction_files_from_manifest(manifest_path: Path) -> list[Path]:
    """Return the exact donor prediction files recorded by a DIA cohort."""
    manifest = pd.read_csv(manifest_path, sep="\t", usecols=["donor", "prediction_csv"])
    if len(manifest) != N_DONORS:
        raise ValueError(f"{manifest_path} holds {len(manifest)} donors, expected {N_DONORS}")
    if not manifest["donor"].is_unique:
        raise ValueError(f"{manifest_path} lists a donor more than once")

    files: list[tuple[int, Path]] = []
    seen: set[Path] = set()
    for row in manifest.itertuples(index=False):
        path = Path(row.prediction_csv).resolve(strict=True)
        individual = parse_individual(path.name)
        if row.donor != f"Ind{individual}":
            raise ValueError(f"{row.donor} is bound to mismatched prediction file {path.name}")
        if path in seen:
            raise ValueError(f"{manifest_path} lists prediction file more than once: {path}")
        seen.add(path)
        files.append((individual, path))
    if len(files) != N_DONORS:
        raise ValueError(f"{manifest_path} resolves to {len(files)} unique predictions, expected {N_DONORS}")
    return [path for _, path in sorted(files)]


@app.command()
def main(
    cohort_manifest: Path = typer.Option(
        ...,
        "--cohort-manifest",
        help="DIA cohort manifest naming the exact prediction CSV for every donor.",
    ),
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Output results directory"),
) -> None:
    """Aggregate the DIA cohort's recorded predictions into best-PSM and spectrum-level tables."""
    results_dir.mkdir(parents=True, exist_ok=True)
    files = prediction_files_from_manifest(cohort_manifest)
    logger.info(f"Found {len(files)} manifest-bound prediction files")

    parts = []
    for p in files:
        d = load_one(p)
        parts.append(d)
        logger.info(
            f"  Ind{d['individual'].iat[0]:>2}: {len(d):>7} spectra, {d['peptide'].nunique():>6} unique peptides"
        )
    raw = pd.concat(parts, ignore_index=True)
    logger.info(
        f"Total spectrum-level rows: {len(raw):,} | unique peptides: {raw['peptide'].nunique():,} "
        f"| individuals: {raw['individual'].nunique()}"
    )

    raw.to_parquet(results_dir / "peptides_spectrum_level.parquet", index=False)

    best = raw.sort_values("score", ascending=False).drop_duplicates(["individual", "peptide"]).reset_index(drop=True)
    best.to_parquet(results_dir / "peptides_all.parquet", index=False)
    logger.info(f"Best-PSM table: {len(best):,} (individual, peptide) rows")

    rows = []
    for ind, g in best.groupby("individual"):
        row = {"individual": ind, "n_total": len(g)}
        for c in SCORE_CUTOFFS:
            row[f"n_score>={c}"] = int((g["score"] >= c).sum())
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values("individual")
    summary.to_csv(results_dir / "peptide_summary.tsv", sep="\t", index=False)
    logger.info(f"Wrote per-individual summary to {results_dir / 'peptide_summary.tsv'}")


if __name__ == "__main__":
    app()
