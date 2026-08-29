"""Select non-reference, nine-residue peptides confirmed by paired DIA."""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.bcr.plasma_bcr_data import (
    DEFAULT_DIA_CONFIRMED_ROOT,
    DEFAULT_SCORE_CUTOFF,
    RESULTS_DIR,
)
from experiments.plasma.fasta_match import anchored_positions
from experiments.plasma.peptide_confirmations import Q_VALUE_MAX
from experiments.plasma.peptide_confirmations import run as publish_peptide_confirmations
from experiments.plasma.plasma_config import MIN_RESOLVED_RESIDUES

app = typer.Typer(add_completion=False)
CANDIDATE_TABLE = "dia_confirmed_candidates.parquet"


def load_dia_confirmed(root: Path) -> set[tuple[int, str]]:
    """Return donor-peptide pairs accepted by the paired DIA search."""
    path = root / "peptide_confirmations.tsv"
    table = pd.read_csv(path, sep="\t", usecols=["donor", "peptide", "confirmed"])
    confirmed = table.loc[table["confirmed"].astype(bool)]
    if confirmed.empty:
        raise ValueError(f"{path} contains no confirmed peptide")
    return {
        (int(str(donor).removeprefix("Ind")), normalize_peptide_sequence(str(peptide)))
        for donor, peptide in zip(confirmed["donor"], confirmed["peptide"], strict=True)
    }


def resolved_position_counts(peptides: pd.Series, patterns: pd.Series) -> pd.Series:
    """Count sequence positions outside unresolved regions."""
    assert len(peptides) == len(patterns), "every peptide needs one unresolved-region pattern"
    return pd.Series(
        [anchored_positions(str(peptide), str(pattern)) for peptide, pattern in zip(peptides, patterns, strict=True)],
        index=peptides.index,
        dtype=int,
    )


def select_candidates(
    classified: pd.DataFrame,
    confirmed: set[tuple[int, str]],
    score_cutoff: float,
) -> pd.DataFrame:
    """Return the donor-specific candidate population consumed by stage 04."""
    candidates = classified.copy()
    candidates["peptide_il"] = candidates["peptide"].map(normalize_peptide_sequence)
    candidates["resolved_residues"] = resolved_position_counts(
        candidates["peptide"],
        candidates["sequence_with_bags"].astype(str),
    )
    confirmed_mask = pd.Series(
        [
            (int(individual), str(peptide)) in confirmed
            for individual, peptide in zip(candidates["individual"], candidates["peptide_il"], strict=True)
        ],
        index=candidates.index,
        dtype=bool,
    )
    candidates = candidates.loc[
        (candidates["score"] >= score_cutoff)
        & (candidates["category"] == "non_canonical")
        & (candidates["resolved_residues"] >= MIN_RESOLVED_RESIDUES)
        & confirmed_mask
    ].copy()
    if candidates.empty:
        raise ValueError("no non-reference peptide survives the score, sequence, and DIA gates")
    if candidates.duplicated(["individual", "peptide"]).any():
        raise ValueError("candidate table repeats donor-peptide rows")
    return candidates.sort_values(["individual", "score"], ascending=[True, False]).reset_index(drop=True)


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)."),
    dia_confirmed_root: Path = typer.Option(
        DEFAULT_DIA_CONFIRMED_ROOT,
        "--dia-confirmed-root",
        help="Finalized DIA cohort containing peptide_confirmations.tsv.",
    ),
    score_cutoff: float = typer.Option(
        DEFAULT_SCORE_CUTOFF,
        "--score-cutoff",
        help="Minimum de novo prediction score.",
    ),
) -> None:
    """Join reference classifications and publish the DIA-confirmed candidate table."""
    publish_peptide_confirmations(
        cohort_root=dia_confirmed_root,
        out_root=None,
        q_max=Q_VALUE_MAX,
    )
    peptides = pd.read_parquet(results_dir / "peptides_all.parquet")
    categories = pd.read_parquet(results_dir / "peptide_categories.parquet")
    classified = peptides.merge(
        categories[["peptide", "category", "n_hits", "example_hit"]],
        on="peptide",
        how="left",
    )
    classified["category"] = classified["category"].fillna("non_canonical")
    classified.to_parquet(results_dir / "peptides_classified.parquet", index=False)

    candidates = select_candidates(classified, load_dia_confirmed(dia_confirmed_root), score_cutoff)
    output = results_dir / CANDIDATE_TABLE
    candidates.to_parquet(output, index=False)
    logger.info(
        "Wrote {} donor-peptide candidates with at least {} resolved residues to {}",
        len(candidates),
        MIN_RESOLVED_RESIDUES,
        output,
    )


if __name__ == "__main__":
    app()
