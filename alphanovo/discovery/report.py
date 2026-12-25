"""Explain exact reference misses while keeping ambiguous source assignments visible."""

import csv
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd
from loguru import logger

from alphanovo.constants.constants import AMINO_ACIDS
from alphanovo.discovery.index import MIN_LENGTH, Protein, search_index
from alphanovo.utils.data import (
    PREDICTION_COLUMN_ACQUISITION,
    PREDICTION_COLUMN_CALIBRATED_SCORE,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
    calibrated_score_cutoff,
    canonicalize_predictions,
)
from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.peptides import normalize_peptide_sequence


def select_predictions(paths: list[Path], predicted_error: float) -> tuple[pd.DataFrame, float | None]:
    """Select rank zero within each acquisition and pool scores across acquisitions."""
    frames = []
    columns = [
        "spec_idx",
        "beam_rank",
        PREDICTION_COLUMN_UNCALIBRATED_SCORE,
        PREDICTION_COLUMN_CALIBRATED_SCORE,
        PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    ]
    selected = {*columns, PREDICTION_COLUMN_ACQUISITION, "source_file", PREDICTION_COLUMN_PEPTIDE_MODIFIED}
    for path in paths:
        frame = pd.read_csv(path, usecols=lambda column: column in selected, keep_default_na=False)
        if missing := set(columns) - set(frame):
            raise ValueError(f"{path} lacks prediction columns {sorted(missing)}")
        if "source_file" not in frame:
            frame["source_file"] = frame.get(PREDICTION_COLUMN_ACQUISITION, str(path))
        # A concatenated export can restart scan numbering for each acquisition.
        for _, acquisition in frame.groupby("source_file", sort=False):
            frames.append(canonicalize_predictions(acquisition).assign(predictions=str(path)))
    if not frames:
        raise ValueError("No prediction rows in the input files")
    predictions = pd.concat(frames, ignore_index=True)
    scores = pd.to_numeric(predictions[PREDICTION_COLUMN_CALIBRATED_SCORE])
    if not scores.between(0, 1).all():
        raise ValueError("Rank-zero predictions need calibrated scores between zero and one")
    cutoff = calibrated_score_cutoff(scores.to_numpy(), predicted_error)
    accepted = predictions.loc[scores >= cutoff].copy()
    accepted["peptide"] = accepted[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].map(normalize_peptide_sequence)
    valid = accepted.peptide.str.fullmatch(f"[{''.join(AMINO_ACIDS)}]+")
    logger.info(f"Selected {valid.sum()} spectra. Excluded {(~valid).sum()} non-residue predictions.")
    return accepted.loc[valid], cutoff if len(accepted) else None


def _organism(protein: Protein) -> str:
    match = re.search(r" OS=(.+?)(?: OX=| GN=| PE=|$)", protein.header)
    if match:
        return match[1]
    if protein.source == "NCBI antibodies":
        return "Homo sapiens"
    return protein.source


def rank_catalogues(catalogues: Iterable[str], ranking: Sequence[str]) -> list[str]:
    """Order catalogues by the ranking, then unranked catalogues, such as local FASTAs, alphabetically."""
    position = {name: rank for rank, name in enumerate(ranking)}
    return sorted(catalogues, key=lambda name: (position.get(name, len(position)), name))


def _match_sources(
    peptides: set[str], indexes: list[Path], output: Path
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Retain every hit while counting each backbone only once per organism or unlabelled FASTA."""
    sources = defaultdict(set)
    catalogues = defaultdict(set)
    written = {}
    with (output / "matches.tsv").open("w", newline="") as table, (output / "candidates.fasta").open("w") as fasta:
        writer = csv.writer(table, delimiter="\t", lineterminator="\n")
        writer.writerow(["peptide", "index", "collection", "organism_or_file", "header", "start", "candidate"])
        for directory in indexes:
            for peptide, protein, start in search_index(directory, peptides):
                organism = _organism(protein)
                sources[peptide].add(organism)
                catalogues[peptide].add(protein.source)
                if protein.sequence not in written:
                    written[protein.sequence] = f"candidate_{len(written) + 1}"
                    fasta.write(f">{written[protein.sequence]} {protein.header}\n{protein.sequence}\n")
                writer.writerow(
                    [peptide, directory, protein.source, organism, protein.header, start, written[protein.sequence]]
                )
    return sources, catalogues


def reference_misses(accepted: pd.DataFrame, reference: dict[str, str]) -> set[str]:
    missing, _, _ = peptide_search(accepted.peptide.unique(), reference, normalize_peptide_sequence)
    if missing:
        scores = accepted.loc[accepted.peptide.isin(missing), PREDICTION_COLUMN_CALIBRATED_SCORE]
        logger.info(
            f"Mean 1 - score among spectra missing from the FASTA: {1 - scores.mean():.2%}. "
            "The pooled error target does not apply to this subset."
        )
    return missing


def write_report(  # noqa: PLR0913 - independent inputs chosen on the command line
    accepted: pd.DataFrame,
    missing: set[str],
    indexes: list[Path],
    output: Path,
    search: set[str] | None,
    ranking: Sequence[str],
) -> None:
    """Compare selected backbones to the fixed lab reference before searching any extra sequences."""
    summary = accepted.groupby("peptide").agg(spectra=("spec_idx", "size"), best_score=("calibrated_score", "max"))
    eligible = {peptide for peptide in missing if len(peptide) >= MIN_LENGTH}
    sources, catalogues = _match_sources(eligible, indexes, output)
    summary["status"] = "in_reference"
    summary.loc[list(missing), "status"] = "too_short"
    summary.loc[list(eligible), "status"] = "unexplained"
    summary.loc[list(sources), "status"] = "candidate"
    summary["sources"] = [len(sources.get(p, ())) for p in summary.index]
    summary["organisms_or_files"] = [" | ".join(sorted(sources.get(p, ()))) for p in summary.index]
    summary["catalogues"] = [" | ".join(rank_catalogues(catalogues.get(p, ()), ranking)) for p in summary.index]
    if search is not None:
        summary["in_search"] = summary.index.isin(search)
    summary.to_csv(output / "peptides.tsv", sep="\t")
    accepted.to_csv(output / "spectra.tsv", sep="\t", index=False)
    rows = [(source, peptide, len(names) == 1) for peptide, names in sources.items() for source in names]
    counts = pd.DataFrame(rows, columns=["organism_or_file", "peptide", "exclusive"])
    ranking = counts.groupby("organism_or_file").agg(peptides=("peptide", "size"), exclusive=("exclusive", "sum"))
    ranking.sort_values(["peptides", "exclusive"], ascending=False).to_csv(output / "sources.tsv", sep="\t")
    logger.info(
        f"{len(missing)} of {len(summary)} backbones absent from the reference. "
        f"{len(sources)} of {len(eligible)} eligible misses have candidate sources. See {output}/peptides.tsv"
    )
