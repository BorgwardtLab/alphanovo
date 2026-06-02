"""Shared paths and data loaders for the Plasma BCR analysis pipeline.

This module is the single source of truth for every filesystem location the
pipeline reads or writes. Two roots are kept deliberately separate:

- ``SOURCE_DIR`` — the collaborator's read-only inputs (AlphaNovo predictions,
  raw BCR-seq FASTQs, IgBLAST AIRR output, and the UniProt/IMGT references).
  Never written to.
- ``OUTPUT_DIR`` — our writable analysis artifacts (results, figures), under the
  shared ``alphanovo/figure_data`` area, like the other experiment pipelines.

Both roots can be overridden with the ``PLASMA_BCR_SOURCE`` and ``PLASMA_BCR_OUTPUT``
environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

SOURCE_DIR = Path(os.environ.get("PLASMA_BCR_SOURCE", "/fs/pool/pool-mann-projects/Johannes/Plasma_BCR"))
ALPHANOVO_DIR = SOURCE_DIR / "alphanovo"
IGBLAST_DIR = SOURCE_DIR / "P1045_BCR_TCR" / "igblast"
FASTQ_DIR = SOURCE_DIR / "P1045_BCR_TCR" / "conc.fastq"
REFS_DIR = SOURCE_DIR / "analysis" / "refs"
TOOLS_DIR = SOURCE_DIR / "analysis" / "tools"
UNIPROT_FASTAS = (REFS_DIR / "UP000005640_9606.fasta", REFS_DIR / "UP000005640_9606_additional.fasta")
IMGT_FASTA = REFS_DIR / "IMGT_GENE-DB.fasta"

OUTPUT_DIR = Path(os.environ.get("PLASMA_BCR_OUTPUT", "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr"))
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
BCR_MATCH_DIR = RESULTS_DIR / "05_bcr_matches"
BLAST_DIR = RESULTS_DIR / "06_blast"
IGBLAST_LOG_DIR = RESULTS_DIR / "04_igblast"
# Germline BLAST DBs are written by 04 build-db and read by 04 run-sample; kept in
# OUTPUT_DIR so building never writes into the read-only source.
GERMLINE_DIR = OUTPUT_DIR / "igblast_germline"

N_INDIVIDUALS = 18
DEFAULT_SCORE_CUTOFF = 0.9
DEFAULT_MIN_LEN = 7


def airr_path(ind: int) -> Path:
    """Return the IgBLAST AIRR TSV path for one individual.

    Parameters
    ----------
    ind : int
        Individual / sample number (1-18).

    Returns
    -------
    Path
        Path to ``<IGBLAST_DIR>/sample_S{ind:02d}/airr.tsv``.
    """
    return IGBLAST_DIR / f"sample_S{ind:02d}" / "airr.tsv"


def load_airr(ind: int, usecols: list[str] | None = None) -> pd.DataFrame:
    """Load one individual's IgBLAST AIRR records.

    Parameters
    ----------
    ind : int
        Individual / sample number (1-18).
    usecols : list[str] | None
        Columns to read; ``None`` reads all columns.

    Returns
    -------
    pd.DataFrame
        The AIRR table.

    Raises
    ------
    FileNotFoundError
        If the AIRR file for ``ind`` does not exist.
    """
    fp = airr_path(ind)
    if not fp.exists():
        raise FileNotFoundError(f"Missing AIRR output for individual {ind}: {fp}")
    if usecols is not None:
        return pd.read_csv(fp, sep="\t", low_memory=False, usecols=lambda c: c in set(usecols))
    return pd.read_csv(fp, sep="\t", low_memory=False)


def load_productive_airr(ind: int, usecols: list[str] | None = None) -> pd.DataFrame:
    """Load one individual's productive AIRR records (``productive == 'T'``)."""
    cols = None if usecols is None else sorted(set(usecols) | {"productive"})
    df = load_airr(ind, usecols=cols)
    return df[df["productive"] == "T"].reset_index(drop=True)


def load_classified() -> pd.DataFrame:
    """Load the per-(individual, peptide) classified table written by script 03.

    Returns
    -------
    pd.DataFrame
        Contents of ``results/peptides_classified.parquet``.

    Raises
    ------
    FileNotFoundError
        If the classified table does not exist yet.
    """
    fp = RESULTS_DIR / "peptides_classified.parquet"
    if not fp.exists():
        raise FileNotFoundError(f"Missing {fp}; run 03_per_individual_report.py first.")
    return pd.read_parquet(fp)
