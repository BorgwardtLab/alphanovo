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
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from plasma_bcr_data import ALPHANOVO_DIR, RESULTS_DIR

app = typer.Typer(add_completion=False)

IND_RE = re.compile(r"_Ind(?P<ind>\d+)_", re.IGNORECASE)
SCORE_CUTOFFS = (-1.0, -0.5, 0.0, 0.5, 0.9)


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
        >= 6 retained.
    """
    df = pd.read_csv(
        path,
        usecols=[
            "prec_charge",
            "prec_mz",
            "score",
            "spec_idx",
            "peptide_prediction_detokenized",
            "peptide_prediction_detokenized_unmodified",
        ],
    )
    df = df.rename(
        columns={
            "peptide_prediction_detokenized": "peptide_mod",
            "peptide_prediction_detokenized_unmodified": "peptide",
        }
    )
    df["individual"] = parse_individual(path.name)
    df["source_file"] = path.name
    df = df.dropna(subset=["peptide"])
    df = df[df["peptide"].str.len() >= 6]
    df["pep_len"] = df["peptide"].str.len()
    return df


@app.command()
def main(
    alphanovo_dir: Path = typer.Option(ALPHANOVO_DIR, "--alphanovo-dir", help="Directory of *_predictions.csv files"),
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Output results directory"),
) -> None:
    """Aggregate AlphaNovo predictions into best-PSM and spectrum-level tables."""
    results_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(alphanovo_dir.glob("*_predictions.csv"))
    if not files:
        raise FileNotFoundError(f"No prediction CSVs found in {alphanovo_dir}")
    logger.info(f"Found {len(files)} prediction files")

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
