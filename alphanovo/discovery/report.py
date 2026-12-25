"""Explain exact reference misses while keeping ambiguous source assignments visible."""

import csv
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

import pandas as pd
from loguru import logger

from alphanovo.constants.constants import AMINO_ACIDS
from alphanovo.discovery.database import parse_substitution, protein_accession, report_path
from alphanovo.discovery.index import MIN_PEPTIDE_LENGTH, Protein, search_index
from alphanovo.utils.data import (
    PREDICTION_COLUMN_ACQUISITION,
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_CALIBRATED_SCORE,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
    calibrated_score_cutoff,
    canonicalize_predictions,
)
from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.reference_matching import (
    FilterOptions,
    PeptideEvidence,
    build_peptide_bag_map,
    match_reference,
    reference_placements,
)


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
    precursors = ("prec_mz", "prec_charge")
    selected = {
        *columns,
        PREDICTION_COLUMN_ACQUISITION,
        PREDICTION_COLUMN_PEPTIDE_MODIFIED,
        PREDICTION_COLUMN_BAGS,
        "source_file",
        *precursors,
    }
    for path in paths:
        frame = pd.read_csv(
            path,
            usecols=lambda column: column in selected,
            dtype={"source_file": str, PREDICTION_COLUMN_ACQUISITION: str},
            keep_default_na=False,
        )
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
    overlap = predictions.duplicated(["source_file", "spec_idx"], keep=False)
    if overlap.any():
        example = predictions.loc[overlap].iloc[0]
        raise ValueError(
            f"Overlapping predictions for {example.source_file} scan {example.spec_idx}. "
            "Supply each spectrum in only one prediction file."
        )
    scores = pd.to_numeric(predictions[PREDICTION_COLUMN_CALIBRATED_SCORE])
    if not scores.between(0, 1).all():
        raise ValueError("Rank-zero predictions need calibrated scores between zero and one")
    predictions[PREDICTION_COLUMN_CALIBRATED_SCORE] = scores
    cutoff = calibrated_score_cutoff(scores.to_numpy(), predicted_error)
    accepted = predictions.loc[scores >= cutoff].copy()
    accepted["peptide"] = accepted[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].map(normalize_peptide_sequence)
    valid = accepted.peptide.str.fullmatch(f"[{''.join(AMINO_ACIDS)}]+")
    logger.info(f"Selected {valid.sum()} spectra. Excluded {(~valid).sum()} non-residue predictions.")
    ordered = [column for column in accepted if column not in precursors]
    ordered.extend(column for column in precursors if column in accepted)
    return accepted.loc[valid, ordered], cutoff if len(accepted) else None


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


def _gene(header: str) -> str | None:
    match = re.search(r"[\s|]GN=([^\s|]+)", header)
    return match[1] if match else None


class _Annotation(NamedTuple):
    accession: str
    gene: str | None
    matched_sequence: str
    reference_peptide: str | None = None
    reference_key: str | None = None
    variant_id: str | None = None
    protein_change: str | None = None
    rsid: str | None = None
    variant_site: int | None = None


def _annotate(protein: Protein, start: int, length: int) -> _Annotation:
    """Recover the Swiss-Prot parent by undoing the indexed substitution within this placement."""
    matched = protein.sequence[start - 1 : start - 1 + length]
    if protein.source != "Humsavar" or not protein.variant_site:
        return _Annotation(protein_accession(protein.header), _gene(protein.header), matched)

    variant, change, dbsnp, parent = protein.header.split(maxsplit=3)
    original, site, alternate = parse_substitution(variant, change)
    offset = site - start
    if site != protein.variant_site or matched[offset] != alternate:
        raise ValueError(f"Inconsistent indexed substitution for {variant} {change}")
    reference = matched[:offset] + original + matched[offset + 1 :]
    return _Annotation(
        accession=protein_accession(parent),
        gene=_gene(parent),
        matched_sequence=matched,
        reference_peptide=reference,
        reference_key=normalize_peptide_sequence(reference),
        variant_id=variant,
        protein_change=change,
        rsid=None if dbsnp == "-" else dbsnp,
        variant_site=site,
    )


def _match_sources(
    peptides: set[str], indexes: list[Path], output: Path
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Retain every hit while counting each backbone only once per organism or unlabelled FASTA."""
    sources = defaultdict(set)
    catalogues = defaultdict(set)
    written = {}
    with (output / "matches.tsv").open("w", newline="") as table, (output / "candidates.fasta").open("w") as fasta:
        writer = csv.writer(table, delimiter="\t", lineterminator="\n")
        writer.writerow(
            ["peptide", "index", "collection", "organism_or_file", "header", "start", "candidate", *_Annotation._fields]
        )
        for directory in indexes:
            label = report_path(directory)
            for peptide, protein, start in search_index(directory, peptides):
                organism = _organism(protein)
                sources[peptide].add(organism)
                catalogues[peptide].add(protein.source)
                if protein.sequence not in written:
                    written[protein.sequence] = f"candidate_{len(written) + 1}"
                    fasta.write(f">{written[protein.sequence]} {protein.header}\n{protein.sequence}\n")
                annotation = _annotate(protein, start, len(peptide))
                writer.writerow(
                    [
                        peptide,
                        label,
                        protein.source,
                        organism,
                        protein.header,
                        start,
                        written[protein.sequence],
                        *annotation,
                    ]
                )
    return sources, catalogues


class ReferenceMatches(NamedTuple):
    """Direct FASTA hits, alternative readings and peptides still eligible for discovery."""

    assignments: dict[str, set[tuple[Path, str]]]
    missing: set[str]
    eligible: set[str]
    alternatives: pd.DataFrame
    unsearchable: set[str]


def _reference_alternatives(
    spectra: pd.DataFrame, reference: dict[tuple[Path, str], str]
) -> tuple[pd.DataFrame, set[str]]:
    """Apply the same reference explanations as extend_fasta to selected spectra."""
    modified = PREDICTION_COLUMN_PEPTIDE_MODIFIED
    columns = ["peptide", "reference_peptide", "mods", "mod_sites", modified, "fasta", "accession", "gene", "header"]
    if spectra.empty:
        return pd.DataFrame(columns=columns), set()

    sequences = spectra[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].str.strip().str.upper()
    if modified in spectra:
        sequences = spectra[modified].str.strip().replace("", pd.NA).fillna(sequences)
    bags = spectra[PREDICTION_COLUMN_BAGS].fillna("").str.strip().tolist() if PREDICTION_COLUMN_BAGS in spectra else []
    evidence = PeptideEvidence(
        spectra.peptide.unique().tolist(),
        build_peptide_bag_map(spectra.peptide.tolist(), bags),
        sequences.groupby(spectra.peptide).agg(set).to_dict(),
    )
    if missing_bags := len(evidence.peptides) - len(evidence.bags):
        logger.warning(
            f"{missing_bags} reference misses lack {PREDICTION_COLUMN_BAGS}. "
            "Checking mass equivalents only for these peptides. Keep this column when exporting predictions."
        )
    proteins = {header: sequence for (_, header), sequence in reference.items()}
    paths = defaultdict(list)
    for path, header in reference:
        paths[header].append(path)
    options = FilterOptions(mass_equiv_chunk_size=1_000)
    matches = match_reference(evidence, proteins, options, workers=1)
    rows = set()
    for peptide, spelling, prediction, form, headers in reference_placements(matches, evidence.modified, options):
        mods = ";".join(name for _, name in form)
        sites = ";".join(str(site) for site, _ in form)
        reading = peptide, spelling, mods, sites, prediction
        for header in headers:
            protein = protein_accession(header), _gene(header) or "", header
            rows.update((*reading, path, *protein) for path in paths[header])
    return pd.DataFrame(sorted(rows), columns=columns), matches.unsearchable


def match_fasta(accepted: pd.DataFrame, reference: dict[tuple[Path, str], str]) -> ReferenceMatches:
    """Match backbones to the supplied FASTAs before deciding whether to install an index.

    Parameters
    ----------
    accepted : pandas.DataFrame
        Selected spectra with normalized peptide keys.
    reference : dict
        Protein sequences keyed by source FASTA path and full header.

    Returns
    -------
    ReferenceMatches
        Direct and alternative assignments, reference misses and queries for the additional libraries.
    """
    missing, matches, _ = peptide_search(accepted.peptide.unique(), reference, normalize_peptide_sequence)
    unmatched = accepted[accepted.peptide.isin(missing)]
    if missing:
        scores = unmatched[PREDICTION_COLUMN_CALIBRATED_SCORE]
        logger.info(
            f"Mean 1 - score among spectra missing from the FASTA: {1 - scores.mean():.2%}. "
            "The pooled error target does not apply to this subset."
        )
    alternatives, unsearchable = _reference_alternatives(unmatched, reference)
    remaining = missing.difference(alternatives.peptide, unsearchable)
    eligible = {peptide for peptide in remaining if len(peptide) >= MIN_PEPTIDE_LENGTH}
    return ReferenceMatches(matches, missing, eligible, alternatives, unsearchable)


def write_report(  # noqa: PLR0913 - independent inputs chosen on the command line
    accepted: pd.DataFrame,
    reference: ReferenceMatches,
    indexes: list[Path],
    output: Path,
    search: set[str] | None,
    ranking: Sequence[str],
) -> None:
    """Write the FASTA assignments and search the additional libraries for eligible misses."""
    matches, missing, eligible, alternatives, unsearchable = reference
    alternatives.to_csv(output / "reference_alternatives.tsv", sep="\t", index=False)
    with (output / "reference_matches.tsv").open("w", newline="") as table:
        writer = csv.writer(table, delimiter="\t", lineterminator="\n")
        writer.writerow(["peptide", "fasta", "accession", "gene", "header"])
        for peptide in sorted(matches):
            for path, header in sorted(matches[peptide]):
                writer.writerow([peptide, path, protein_accession(header), _gene(header), header])

    groups = accepted.groupby("peptide")
    summary = groups.size().to_frame("spectra")
    best = accepted.loc[groups[PREDICTION_COLUMN_CALIBRATED_SCORE].idxmax()].set_index("peptide")
    summary["best_score"] = best[PREDICTION_COLUMN_CALIBRATED_SCORE]
    sources, catalogues = _match_sources(eligible, indexes, output)
    summary["status"] = "in_reference"
    summary.loc[list(missing), "status"] = "too_short"
    summary.loc[list(unsearchable), "status"] = "unresolved_bags"
    summary.loc[alternatives.peptide.unique(), "status"] = "reference_alternative"
    summary.loc[list(eligible), "status"] = "unexplained"
    summary.loc[list(sources), "status"] = "found_elsewhere"
    summary["sources"] = [len(sources.get(p, ())) for p in summary.index]
    summary["organisms_or_files"] = [" | ".join(sorted(sources.get(p, ()))) for p in summary.index]
    summary["catalogues"] = [" | ".join(rank_catalogues(catalogues.get(p, ()), ranking)) for p in summary.index]
    if search is not None:
        summary["in_search"] = summary.index.isin(search)
    summary["n_acquisitions"] = groups["source_file"].nunique()
    summary["best_sequence"] = best[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]
    summary["best_source_file"] = best["source_file"]
    summary["best_spec_idx"] = best["spec_idx"]
    summary.to_csv(output / "peptides.tsv", sep="\t")
    accepted.to_csv(output / "spectra.tsv", sep="\t", index=False)
    rows = [(source, peptide, len(names) == 1) for peptide, names in sources.items() for source in names]
    counts = pd.DataFrame(rows, columns=["organism_or_file", "peptide", "exclusive"])
    by_source = counts.groupby("organism_or_file").agg(peptides=("peptide", "size"), exclusive=("exclusive", "sum"))
    by_source.sort_values(["peptides", "exclusive"], ascending=False).to_csv(output / "sources.tsv", sep="\t")
    logger.info(
        f"{len(missing)} of {len(summary)} backbones absent from the reference. "
        f"{alternatives.peptide.nunique()} have alternative reference explanations. "
        f"{len(sources)} of {len(eligible)} eligible misses have candidate sources. See {output}/peptides.tsv"
    )
