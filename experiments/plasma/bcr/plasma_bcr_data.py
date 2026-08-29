"""Shared paths and data loaders for the plasma AIRR analysis pipeline.

The module keeps collaborator inputs under ``SOURCE_DIR`` separate from writable analysis
artifacts under ``OUTPUT_DIR``. The repertoire boundary is the published FASTA generation and its
AIRR record parquets; downstream analysis never reads raw sequencing data or source AIRR tables.

Both roots can be overridden with ``PLASMA_BCR_SOURCE`` and ``PLASMA_BCR_OUTPUT``.
"""

import os
from pathlib import Path

import pandas as pd

from experiments.plasma.plasma_config import DIA_COHORT_DIR

SOURCE_DIR = Path(os.environ.get("PLASMA_BCR_SOURCE", "/fs/pool/pool-mann-projects/Johannes/Plasma_BCR"))
REFS_DIR = SOURCE_DIR / "analysis" / "refs"
UNIPROT_FASTAS = (REFS_DIR / "UP000005640_9606.fasta", REFS_DIR / "UP000005640_9606_additional.fasta")

# `/fs/pool` is a symlink to the GPFS path, so both spellings open the same directory. The short
# one is what every other reference in this experiment uses, and two spellings of one root compare
# unequal wherever a path is treated as a string.
OUTPUT_DIR = Path(os.environ.get("PLASMA_BCR_OUTPUT", "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr"))
# Full-depth repertoires, 1% DIA-observed candidates, mass-equivalent matching, and at least nine
# resolved residues define the default BCR results.
RESULTS_DIR = Path(os.environ.get("PLASMA_BCR_RESULTS_DIR", str(OUTPUT_DIR / "results_dia_confirmed_jbd_epoch08")))
# Per-donor repertoire FASTA and record table written by experiments/plasma/airr_to_fasta.py, which
# replaced the pool artifacts: `Ind<N>.ig.fasta` holds one entry per distinct protein sequence and
# is what peptides are searched against, `Ind<N>.ig.records.parquet` one row per kept AIRR record in
# AIRR row order. The sub-directory names the AIRR protein column the sequences were taken from.
IG_FASTA_DIR = Path(
    os.environ.get(
        "PLASMA_BCR_IG_FASTA_DIR",
        str(OUTPUT_DIR / "ig_fasta_fulldepth" / "sequence_aa" / "current"),
    )
)

DEFAULT_SCORE_CUTOFF = 0.9
DEFAULT_DIA_CONFIRMED_ROOT = DIA_COHORT_DIR


def records_path(ind: int) -> Path:
    """Return the per-record table path beside one individual's repertoire FASTA.

    Parameters
    ----------
    ind : int
        Individual / sample number (1-18).

    Returns
    -------
    Path
        Path to ``<IG_FASTA_DIR>/Ind{ind}.ig.records.parquet``.
    """
    return IG_FASTA_DIR / f"Ind{ind}.ig.records.parquet"


def load_records(ind: int, usecols: list[str] | None = None) -> pd.DataFrame:
    """Load one individual's kept AIRR records, in AIRR row order.

    Parameters
    ----------
    ind : int
        Individual / sample number (1-18).
    usecols : list[str] | None
        Columns to read; ``None`` reads all columns.

    Returns
    -------
    pd.DataFrame
        One row per kept AIRR record, carrying the FASTA entry ``name`` its sequence
        became and the ``sequence`` that was searched, in the source I/L alphabet.

    Raises
    ------
    FileNotFoundError
        If the record table for ``ind`` does not exist.
    """
    fp = records_path(ind)
    if not fp.exists():
        raise FileNotFoundError(
            f"Missing record table for individual {ind}: {fp}. Build it with `airr_to_fasta build-cohort`."
        )
    return pd.read_parquet(fp, columns=usecols)
