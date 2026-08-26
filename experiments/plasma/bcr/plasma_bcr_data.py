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
from bcr import il

from alphanovo.utils.anchor_bag_matcher import parse_pattern

SOURCE_DIR = Path(os.environ.get("PLASMA_BCR_SOURCE", "/fs/pool/pool-mann-projects/Johannes/Plasma_BCR"))
ALPHANOVO_DIR = SOURCE_DIR / "alphanovo"
# IgBLAST AIRR output. Defaults to the collaborator's 50k-read subsample under the
# read-only source; override with PLASMA_BCR_IGBLAST_DIR to point matching at a
# re-run at a different depth (e.g. the full-depth output root from 04 run-all).
IGBLAST_DIR = Path(os.environ.get("PLASMA_BCR_IGBLAST_DIR", str(SOURCE_DIR / "P1045_BCR_TCR" / "igblast")))
FASTQ_DIR = SOURCE_DIR / "P1045_BCR_TCR" / "conc.fastq"
REFS_DIR = SOURCE_DIR / "analysis" / "refs"
TOOLS_DIR = SOURCE_DIR / "analysis" / "tools"
UNIPROT_FASTAS = (REFS_DIR / "UP000005640_9606.fasta", REFS_DIR / "UP000005640_9606_additional.fasta")
IMGT_FASTA = REFS_DIR / "IMGT_GENE-DB.fasta"

OUTPUT_DIR = Path(
    os.environ.get(
        "PLASMA_BCR_OUTPUT", "/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr"
    )
)
# Results root: the canonical population (full-depth repertoires, 1% DIA-confirmed candidates,
# mass-equivalent matching). A bare stage run writes that tree; a re-run on another population
# must say so out loud via PLASMA_BCR_RESULTS_DIR (alongside PLASMA_BCR_IGBLAST_DIR when the
# repertoire depth differs), so nothing lands silently in a superseded tree.
RESULTS_DIR = Path(
    os.environ.get(
        "PLASMA_BCR_RESULTS_DIR", str(OUTPUT_DIR / "results_dia_confirmed_no_pxd006939_ptm_holdout_mass_equiv")
    )
)
FIGURES_DIR = RESULTS_DIR / "figures"
BCR_MATCH_DIR = RESULTS_DIR / "05_bcr_matches"
BLAST_DIR = RESULTS_DIR / "06_blast"
IGBLAST_LOG_DIR = RESULTS_DIR / "04_igblast"
# Germline BLAST DBs are written by 04 build-db and read by 04 run-sample; kept in
# OUTPUT_DIR so building never writes into the read-only source.
GERMLINE_DIR = OUTPUT_DIR / "igblast_germline"

N_INDIVIDUALS = 18
DEFAULT_SCORE_CUTOFF = 0.9
# The finalized DIA cohort whose 1%-FDR identifications gate the candidate population, with
# mass-equivalent matching, so every artifact of the panel describes one population.
# Same root as panels/plasma_panel_data.DEFAULT_DATA_ROOT: the flat bcr scripts cannot import
# the panels package and it cannot import them, so the two literals must be moved together.
DEFAULT_DIA_CONFIRMED_ROOT = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dia_search/lab_cohort_holdout_per_run_mass_equiv"
)
# One floor for every stage, on the residues the prediction resolved rather than on the peptide's
# length: a bag stands for residues the spectrum did not order, so they cannot say which antibody
# the peptide came from. Kept as a literal beside the root above for the same reason -- the flat
# bcr scripts cannot import the plasma package that defines it -- and it must move with
# `fasta_match.MIN_RESOLVED_LENGTH`.
MIN_RESOLVED_LENGTH = 9

# Shared, versioned local BLAST databases (see download_nr_blastdb.sbatch and the
# human/cRAP build). Invalidation BLAST runs against human + cRAP contaminants; a
# 100%/full-length match to a non-Ig protein there invalidates a BCR-peptide claim.
BLASTDB_DIR = Path(os.environ.get("PLASMA_BCR_BLASTDB", "/fs/pool/pool-mlsb/blastdb"))
HUMAN_BLAST_DB = BLASTDB_DIR / "human" / "latest" / "human"
CRAP_BLAST_DB = BLASTDB_DIR / "crap" / "latest" / "crap"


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


def load_dia_confirmed(root: Path) -> set[tuple[int, str]]:
    """Return the (individual, I/L-collapsed peptide) pairs a paired DIA run identified.

    Read from ``peptide_confirmations.tsv`` in a finalized dia_search cohort, where
    ``confirmed`` means the peptide was accepted at 1% run-level FDR in that donor's Neat or
    SPEC preparation. The pair, not the peptide, is the unit: a sequence confirmed in one
    donor is evidence about that donor only.
    """
    path = root / "peptide_confirmations.tsv"
    table = pd.read_csv(path, sep="\t", usecols=["donor", "peptide", "confirmed"])
    confirmed = table.loc[table["confirmed"].astype(bool)]
    if confirmed.empty:
        raise ValueError(f"{path} contains no confirmed peptide")
    return {
        (int(str(donor).removeprefix("Ind")), il(str(peptide)))
        for donor, peptide in zip(confirmed["donor"], confirmed["peptide"], strict=True)
    }


def resolved_lengths(peptides: pd.Series, bags: pd.Series) -> pd.Series:
    """Return how many residues each prediction resolved.

    Parameters
    ----------
    peptides : pandas.Series
        Peptide sequences.
    bags : pandas.Series
        Their ``sequence_with_bags`` patterns. A parquet round-trip can spell a resolved
        prediction's absent pattern as the string ``"nan"``, which the FASTA extension reads as no
        pattern and so does this.

    Returns
    -------
    pandas.Series
        Residues outside every bag, indexed like the inputs.
    """
    assert len(peptides) == len(bags), "every peptide needs its own pattern column entry"
    patterns = bags.astype(str)
    return pd.Series(
        [
            len(peptide)
            if pattern in {"", "nan", "None"} or "[" not in pattern
            else sum(len(element) for element in parse_pattern(pattern) if isinstance(element, str))
            for peptide, pattern in zip(peptides, patterns, strict=True)
        ],
        index=peptides.index,
        dtype=int,
    )


def load_candidates(
    score_cutoff: float = DEFAULT_SCORE_CUTOFF,
    dia_confirmed_root: Path | None = None,
) -> pd.DataFrame:
    """Return non-reference candidate (individual, peptide) rows for the matching steps.

    Every downstream step - owner matching, depth rarefaction, the IMGT partition and WGS
    recovery - must start from one population, or their counts are not comparable.

    A candidate has to resolve at least :data:`MIN_RESOLVED_LENGTH` residues. A peptide whose
    prediction left more of itself in a bag is not a shorter claim about an antibody, it is a
    claim the spectrum never supported, so it leaves the analysis here rather than at any later
    stage.

    Passing ``dia_confirmed_root`` restricts candidates to the peptides a paired DIA run
    independently identified at 1% FDR in the same donor. That trades depth for evidence:
    a de novo sequence with no DIA support can no longer enter a specificity claim, and the
    claim is then about peptides two acquisitions agree on.
    """
    candidates = load_classified()
    resolved = resolved_lengths(candidates["peptide"], candidates["sequence_with_bags"])
    candidates = candidates[
        (candidates["score"] >= score_cutoff)
        & (candidates["category"] == "non_canonical")
        & (resolved >= MIN_RESOLVED_LENGTH)
    ].copy()
    candidates["peptide_il"] = candidates["peptide"].map(il)

    if dia_confirmed_root is not None:
        confirmed = load_dia_confirmed(dia_confirmed_root)
        keep = [
            (int(individual), peptide_il) in confirmed
            for individual, peptide_il in zip(candidates["individual"], candidates["peptide_il"], strict=True)
        ]
        candidates = candidates.loc[keep]
        if candidates.empty:
            raise ValueError(f"no candidate survives DIA confirmation from {dia_confirmed_root}")
    return candidates
