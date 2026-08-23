"""Aggregate direct DIA-NN search identifications across the 18 individuals into one table.

Companion to :mod:`01_aggregate_alphanovo` sourcing a different, wider candidate
population: every peptide DIA-NN itself identified at 1% run-level FDR in the combined
search, not only the ones AlphaNovo's de novo model happened to call. Writes the same
table names and columns :mod:`01_aggregate_alphanovo` does, so
:mod:`02_categorise_peptides` and :mod:`03_per_individual_report` run unmodified against
either source.

Pipeline
--------
::

    <cohort>/combined_search_diann/report.parquet
           |
           v
    best precursor-run per (individual, peptide) by Q-value
           |
           v
    results/peptides_all.parquet
    results/peptides_spectrum_level.parquet
    results/peptide_summary.tsv

The report is already gated at 1% run-level FDR (``Q.Value < 0.01``, ``Decoy == 0``), so
no extra confidence cutoff belongs here the way AlphaNovo's raw score needed one. ``score``
is set to ``1 - Q.Value`` (always >= ~0.99, i.e. safely above the shared pipeline's default
0.9 score-cutoff) purely so that machinery never re-filters what DIA-NN already accepted,
while still preferring the most confident precursor when several identify the same
(individual, peptide) pair.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from plasma_bcr_data import RESULTS_DIR

app = typer.Typer(add_completion=False)

DEFAULT_REPORT_PATH = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dia_search/"
    "lab_cohort_holdout_per_run_mass_equiv/combined_search_diann/report.parquet"
)
IND_RE = re.compile(r"_Ind(?P<ind>\d+)_", re.IGNORECASE)
SCORE_CUTOFFS = (-1.0, -0.5, 0.0, 0.5, 0.9)
REPORT_COLUMNS = [
    "Run",
    "Stripped.Sequence",
    "Modified.Sequence",
    "Precursor.Charge",
    "Precursor.Mz",
    "Q.Value",
    "Decoy",
]


def parse_individual(run: str) -> int:
    """Extract the individual number from a DIA-NN ``Run`` value."""
    m = IND_RE.search(run)
    if not m:
        raise ValueError(f"Cannot parse individual id from Run={run!r}")
    return int(m.group("ind"))


def load_report(report_path: Path) -> pd.DataFrame:
    """Load and reshape the DIA-NN combined report into 01's spectrum-level schema.

    Returns
    -------
    pd.DataFrame
        One row per accepted precursor-run identification, with peptides of length
        >= 6 retained, columns matching :func:`01_aggregate_alphanovo.load_one`'s output.
    """
    raw = pd.read_parquet(report_path, columns=REPORT_COLUMNS)
    n_before = len(raw)
    raw = raw[(raw["Decoy"] == 0) & (raw["Q.Value"] < 0.01)].reset_index(drop=True)
    if len(raw) != n_before:
        logger.warning(
            f"{n_before - len(raw):,} / {n_before:,} rows failed the 1% Q-value/decoy gate "
            "DIA-NN's combined report was expected to already satisfy"
        )

    raw = raw.rename(
        columns={
            "Stripped.Sequence": "peptide",
            "Modified.Sequence": "peptide_mod",
            "Precursor.Charge": "prec_charge",
            "Precursor.Mz": "prec_mz",
        }
    )
    raw["individual"] = raw["Run"].map(parse_individual)
    raw["source_file"] = raw["Run"]
    raw = raw.drop(columns=["Run", "Decoy"])
    raw = raw.dropna(subset=["peptide"])
    raw = raw[raw["peptide"].str.len() >= 6]
    raw["pep_len"] = raw["peptide"].str.len()
    raw["score"] = 1.0 - raw["Q.Value"]
    raw = raw.drop(columns=["Q.Value"])
    raw["spec_idx"] = raw.index.to_numpy()
    return raw.reset_index(drop=True)


@app.command()
def main(
    report_path: Path = typer.Option(
        DEFAULT_REPORT_PATH, "--report-path", help="DIA-NN combined search report.parquet"
    ),
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Output results directory"),
) -> None:
    """Aggregate DIA-NN direct-search identifications into best-PSM and spectrum-level tables."""
    results_dir.mkdir(parents=True, exist_ok=True)
    if not report_path.exists():
        raise FileNotFoundError(f"Missing DIA-NN report: {report_path}")

    raw = load_report(report_path)
    logger.info(
        f"Total precursor-run rows: {len(raw):,} | unique peptides: {raw['peptide'].nunique():,} "
        f"| individuals: {raw['individual'].nunique()}"
    )
    for ind, g in raw.groupby("individual"):
        logger.info(f"  Ind{ind:>2}: {len(g):>7} rows, {g['peptide'].nunique():>6} unique peptides")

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
