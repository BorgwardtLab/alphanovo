"""Reassign unresolved plasma peptides from the positions AlphaNovo resolved.

The strict origin analysis respects anchor-bag composition. This panel applies the same
composition-preserving anchor-bag relation used by the metaproteomics mapping after excluding
every peptide with fewer than nine resolved positions. Anchors retain their original offsets and
each bag must match the same unordered amino-acid composition within one FASTA record.
"""

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.anchor_bag_matcher import AnchorBagSearchOptions, anchor_bag_search
from alphanovo.utils.fasta_mapping import parse_fasta
from experiments.plasma.fasta_match import QuerySet, anchored_positions, queries_for
from experiments.plasma.personal_origins import MIN_SCORE
from experiments.plasma.plasma_config import DONORS, MIN_RESOLVED_RESIDUES

app = typer.Typer(add_completion=False)

STRICT_CDS_ORIGINS = frozenset({"CDS", "CDS_variant"})
STRICT_ORIGINS = frozenset({*STRICT_CDS_ORIGINS, "IG", "unassigned"})
RELAXED_ORIGINS = ("CDS", "IG", "unassigned")


def query_patterns(queries: QuerySet) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Index each peptide by the anchor-bag pattern searched for it.

    Parameters
    ----------
    queries : experiments.plasma.fasta_match.QuerySet
        Peptides already filtered on resolved positions, with their bag patterns.

    Returns
    -------
    tuple[dict[str, str], dict[str, set[str]]]
        Peptide-to-pattern and pattern-to-peptides maps.
    """
    peptide_patterns: dict[str, str] = {}
    pattern_peptides: dict[str, set[str]] = defaultdict(set)
    for peptide in queries.peptides:
        pattern = queries.bags.get(peptide, peptide)
        resolved = anchored_positions(peptide, queries.bags.get(peptide))
        if resolved < MIN_RESOLVED_RESIDUES:
            raise ValueError(f"{peptide} resolves {resolved} positions, below {MIN_RESOLVED_RESIDUES}")
        peptide_patterns[peptide] = pattern
        pattern_peptides[pattern].add(peptide)
    if not peptide_patterns:
        raise ValueError("no peptide patterns to map")
    return peptide_patterns, dict(pattern_peptides)


def anchor_bag_presence(pattern_peptides: Mapping[str, set[str]], fasta_paths: Sequence[Path]) -> set[str]:
    """Return peptides whose complete anchor-bag pattern maps to any supplied FASTA record.

    Parameters
    ----------
    pattern_peptides : Mapping[str, set[str]]
        Anchor-bag pattern to the peptides represented by it.
    fasta_paths : Sequence[pathlib.Path]
        FASTA files pooled as one source class. Each file is released before the next is read.

    Returns
    -------
    set[str]
        Peptides matched in at least one record of at least one FASTA.
    """
    if not pattern_peptides:
        raise ValueError("no patterns to search")
    if not fasta_paths:
        raise ValueError("no FASTA files to search")
    missing = [str(path) for path in fasta_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} FASTA files: {missing}")

    remaining = set(pattern_peptides)
    matched: set[str] = set()
    for path in fasta_paths:
        if not remaining:
            break
        fasta = parse_fasta(path)
        _, found, _ = anchor_bag_search(
            remaining,
            fasta,
            options=AnchorBagSearchOptions(
                expand_mass_equivalents=False,
                find_any=True,
                wildcard_bags=False,
            ),
        )
        for pattern in found:
            matched.update(pattern_peptides[pattern])
        remaining.difference_update(found)
        logger.info("{}: {:,} patterns matched; {:,} remain", path.name, len(found), len(remaining))
    return matched


def load_ig_fastas(manifest_path: Path) -> list[Path]:
    """Return the complete donor-ordered repertoire FASTA roster."""
    manifest = pd.read_csv(manifest_path, sep="\t", usecols=["donor", "ig_fasta"])
    if manifest["donor"].duplicated().any():
        raise ValueError(f"duplicate donors in {manifest_path}")
    observed = set(manifest["donor"])
    if observed != set(DONORS):
        raise ValueError(f"{manifest_path} donors differ from the expected cohort: {sorted(observed)}")
    by_donor = manifest.set_index("donor")["ig_fasta"]
    return [Path(by_donor[donor]) for donor in DONORS]


def load_cds_fastas(reference_fasta: Path, cohort_variant_dir: Path) -> list[Path]:
    """Return canonical CDS plus every available cohort personalized-protein FASTA."""
    variants = sorted(cohort_variant_dir.glob("s*_mutated_peptide_sequences.fasta"))
    if len(variants) != len(DONORS):
        raise ValueError(f"expected {len(DONORS)} cohort variant FASTAs in {cohort_variant_dir}, found {len(variants)}")
    return [reference_fasta, *variants]


def assign_relaxed_origins(
    origins: pd.DataFrame,
    peptide_patterns: Mapping[str, str],
    cds_matches: set[str],
    ig_matches: set[str],
) -> pd.DataFrame:
    """Add anchor-bag evidence and CDS-first relaxed assignments to strict origins.

    Parameters
    ----------
    origins : pandas.DataFrame
        One strict origin row per analysed peptide.
    peptide_patterns : Mapping[str, str]
        Peptide to the composition-preserving anchor-bag pattern used for mapping.
    cds_matches, ig_matches : set[str]
        Peptides matched against each pooled source class.

    Returns
    -------
    pandas.DataFrame
        Strict rows plus pattern, evidence flags, mapping layer and relaxed origin.
    """
    required = {"peptide", "origin", "sharing"}
    if not required <= set(origins):
        raise ValueError(f"origin table lacks columns {sorted(required - set(origins))}")
    if origins.empty or origins["peptide"].duplicated().any():
        raise ValueError("origin table must contain one unique peptide per row")
    unexpected = set(origins["origin"]) - STRICT_ORIGINS
    if unexpected:
        raise ValueError(f"unexpected strict origins: {sorted(unexpected)}")
    if set(origins["peptide"]) != set(peptide_patterns):
        raise ValueError("origin rows and resolved peptide patterns differ")

    assigned = origins.rename(columns={"origin": "strict_origin", "sharing": "strict_sharing"}).copy()
    assigned["sequence_with_bags"] = assigned["peptide"].map(peptide_patterns)
    assigned["resolved_positions"] = [
        anchored_positions(peptide, pattern if "[" in pattern else None)
        for peptide, pattern in zip(assigned["peptide"], assigned["sequence_with_bags"], strict=True)
    ]
    assigned["anchor_bag_cds"] = assigned["peptide"].isin(cds_matches)
    assigned["anchor_bag_ig"] = assigned["peptide"].isin(ig_matches)
    strict_unassigned = assigned["strict_origin"] == "unassigned"
    cds_evidence = strict_unassigned & assigned["anchor_bag_cds"]
    ig_evidence = strict_unassigned & assigned["anchor_bag_ig"]
    partial_evidence = cds_evidence | ig_evidence
    assigned["mapping"] = "strict"
    assigned.loc[strict_unassigned, "mapping"] = "unassigned"
    assigned.loc[partial_evidence, "mapping"] = "partial"
    assigned["relaxed_origin"] = assigned["strict_origin"].replace({"CDS_variant": "CDS"})
    assigned.loc[cds_evidence, "relaxed_origin"] = "CDS"
    assigned.loc[~cds_evidence & ig_evidence, "relaxed_origin"] = "IG"
    return assigned


def mapping_summary(
    assignments: pd.DataFrame,
    *,
    inputs: Mapping[str, object],
) -> dict[str, object]:
    """Summarize strict and relaxed origin counts with overlap evidence."""
    unassigned = assignments[assignments["strict_origin"] == "unassigned"]
    cds = unassigned["anchor_bag_cds"]
    ig = unassigned["anchor_bag_ig"]
    counts = assignments["relaxed_origin"].value_counts()
    partial_counts = unassigned["relaxed_origin"].value_counts()
    if set(counts.index) - set(RELAXED_ORIGINS):
        raise ValueError("relaxed assignments contain an unknown origin")
    return {
        "minimum_resolved_residues": MIN_RESOLVED_RESIDUES,
        "relation": "anchor-bag composition at fixed offsets",
        "priority": ["CDS", "IG", "unassigned"],
        "inputs": dict(inputs),
        "analysed_peptides": len(assignments),
        "strict_origins": assignments["strict_origin"].value_counts().sort_index().astype(int).to_dict(),
        "strict_unassigned": len(unassigned),
        "partial_evidence": {
            "CDS": int(cds.sum()),
            "IG": int(ig.sum()),
            "both": int((cds & ig).sum()),
            "CDS_only": int((cds & ~ig).sum()),
            "IG_only": int((ig & ~cds).sum()),
        },
        "partial_assignment": {origin: int(partial_counts.get(origin, 0)) for origin in RELAXED_ORIGINS},
        "relaxed_origins": {origin: int(counts.get(origin, 0)) for origin in RELAXED_ORIGINS},
    }


@app.command("run")
def run_cmd(  # noqa: PLR0913
    origins: Path = typer.Option(..., help="Resolved-nine peptide_origins.tsv from personal_origins."),
    predictions_dir: Path = typer.Option(..., help="Prediction CSV directory used to build the searched FASTA."),
    reference_fasta: Path = typer.Option(..., help="Canonical SwissProt FASTA."),
    cohort_variant_dir: Path = typer.Option(..., help="Directory of cohort personalized-protein FASTAs."),
    ig_manifest: Path = typer.Option(..., help="Manifest for the pooled complete IG sequence FASTAs."),
    out_dir: Path = typer.Option(..., help="New output directory."),
    min_score: float = typer.Option(MIN_SCORE, help="Prediction score floor used by the FASTA extension."),
) -> None:
    """Map strict-unassigned peptides with the composition-preserving anchor-bag relation."""
    if out_dir.exists():
        raise FileExistsError(f"output directory already exists: {out_dir}")
    strict = pd.read_csv(origins, sep="\t", usecols=["peptide", "origin", "sharing"])
    peptides = set(strict["peptide"])
    prediction_queries = queries_for(peptides, predictions_dir, min_score)
    missing_prediction = peptides - prediction_queries.peptides
    too_short = {peptide for peptide in missing_prediction if len(peptide) < MIN_RESOLVED_RESIDUES}
    if too_short:
        raise ValueError(f"{len(too_short)} peptides without bag evidence are shorter than the resolved-position floor")
    queries = QuerySet(
        peptides=peptides,
        bags=prediction_queries.bags,
        modified=prediction_queries.modified,
    )
    peptide_patterns, pattern_peptides = query_patterns(queries)
    unassigned = set(strict.loc[strict["origin"] == "unassigned", "peptide"])
    partial_patterns = {}
    for pattern, candidates in pattern_peptides.items():
        matched = candidates & unassigned
        if matched:
            partial_patterns[pattern] = matched

    cds_fastas = load_cds_fastas(reference_fasta, cohort_variant_dir)
    ig_fastas = load_ig_fastas(ig_manifest)
    cds_matches = anchor_bag_presence(partial_patterns, cds_fastas)
    ig_matches = anchor_bag_presence(partial_patterns, ig_fastas)
    assignments = assign_relaxed_origins(strict, peptide_patterns, cds_matches, ig_matches)
    inputs = {
        "origins": str(origins),
        "predictions_dir": str(predictions_dir),
        "reference_fasta": str(reference_fasta),
        "cohort_variant_fastas": [str(path) for path in cds_fastas[1:]],
        "ig_manifest": str(ig_manifest),
        "ig_fastas": [str(path) for path in ig_fastas],
        "min_score": min_score,
        "peptides_with_prediction_evidence": len(prediction_queries.peptides),
        "peptides_without_prediction_evidence": len(missing_prediction),
    }
    summary = mapping_summary(assignments, inputs=inputs)

    out_dir.mkdir(parents=True)
    assignments.to_csv(out_dir / "partial_origin_assignments.tsv", sep="\t", index=False)
    (out_dir / "partial_origin_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("strict unassigned: {:,}; partial assignment: {}", len(unassigned), summary["partial_assignment"])


if __name__ == "__main__":
    app()
