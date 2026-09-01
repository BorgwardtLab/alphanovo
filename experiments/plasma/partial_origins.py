"""Reassign unresolved plasma peptides from the positions AlphaNovo resolved.

The outer ring applies the complete mapping relation after strict source assignment: exact sequence,
composition-preserving anchor bags at fixed offsets, then the FASTA extension's full generalized
mass-equivalent expansion, including modified-sequence spellings. Every peptide has at least nine
resolved positions, and every match must occur within one FASTA record.
"""

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.plasma.fasta_match import QuerySet, anchored_positions, bag_entries, queries_for
from experiments.plasma.personal_origins import MIN_SCORE, SEPARATOR, build_search_index, read_protein_fasta
from experiments.plasma.plasma_config import DONORS, MIN_RESOLVED_RESIDUES

app = typer.Typer(add_completion=False)

STRICT_CDS_ORIGINS = frozenset({"CDS", "CDS_variant"})
STRICT_ORIGINS = frozenset({*STRICT_CDS_ORIGINS, "IG", "unassigned"})
RELAXED_ORIGINS = ("CDS", "IG", "unassigned")


@dataclass(frozen=True)
class ExpandedPresence:
    """Peptides explained by each ordered full-mapping relation."""

    exact: set[str]
    anchor_bag: set[str]
    mass_equivalent: set[str]

    @property
    def found(self) -> set[str]:
        """Return the union explained by exact, anchor-bag, or mass-equivalent matching."""
        return self.exact | self.anchor_bag | self.mass_equivalent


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


def expanded_presence(queries: QuerySet, fasta_paths: Sequence[Path]) -> ExpandedPresence:
    """Match one query set by exact, anchor-bag, then full mass-equivalent expansion.

    Parameters
    ----------
    queries : experiments.plasma.fasta_match.QuerySet
        Peptides with their unresolved-region and modified-sequence evidence.
    fasta_paths : Sequence[pathlib.Path]
        FASTA files pooled as one source class. Each file is released before the next is read.

    Returns
    -------
    ExpandedPresence
        Disjoint peptide sets assigned by the strongest relation that matched any source record.
    """
    if not queries.peptides:
        raise ValueError("no peptides to search")
    if not fasta_paths:
        raise ValueError("no FASTA files to search")
    missing = [str(path) for path in fasta_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} FASTA files: {missing}")

    automaton, hit_index = build_search_index(sorted(queries.peptides), modified=queries.modified)
    exact_candidates: set[str] = set()
    bag_candidates: set[str] = set()
    mass_candidates: set[str] = set()
    for path in fasta_paths:
        text = SEPARATOR.join(read_protein_fasta(path))
        for _, hit in automaton.iter(text):
            for peptide in hit_index[hit]:
                if hit == peptide:
                    exact_candidates.add(peptide)
                else:
                    mass_candidates.add(peptide)
        bag_candidates.update(bag_entries(queries, {path.name: text}))
        logger.info(
            "{}: exact {:,}; anchor-bag {:,}; mass-equivalent {:,}",
            path.name,
            len(exact_candidates),
            len(bag_candidates),
            len(mass_candidates),
        )

    exact = exact_candidates
    anchor_bag = bag_candidates - exact
    mass_equivalent = mass_candidates - exact - anchor_bag
    if exact & anchor_bag or exact & mass_equivalent or anchor_bag & mass_equivalent:
        raise RuntimeError("expanded mapping layers are not disjoint")
    return ExpandedPresence(exact=exact, anchor_bag=anchor_bag, mass_equivalent=mass_equivalent)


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
    cds_matches: ExpandedPresence,
    ig_matches: ExpandedPresence,
) -> pd.DataFrame:
    """Add full matching evidence and CDS-first relaxed assignments to strict origins.

    Parameters
    ----------
    origins : pandas.DataFrame
        One strict origin row per analysed peptide.
    peptide_patterns : Mapping[str, str]
        Peptide to the composition-preserving anchor-bag pattern used for mapping.
    cds_matches, ig_matches : ExpandedPresence
        Peptides matched by each ordered relation against each pooled source class.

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
    for source, evidence in (("cds", cds_matches), ("ig", ig_matches)):
        assigned[f"{source}_exact"] = assigned["peptide"].isin(evidence.exact)
        assigned[f"{source}_anchor_bag"] = assigned["peptide"].isin(evidence.anchor_bag)
        assigned[f"{source}_mass_equivalent"] = assigned["peptide"].isin(evidence.mass_equivalent)
        assigned[f"{source}_expanded"] = assigned["peptide"].isin(evidence.found)
    strict_unassigned = assigned["strict_origin"] == "unassigned"
    cds_evidence = strict_unassigned & assigned["cds_expanded"]
    ig_evidence = strict_unassigned & assigned["ig_expanded"]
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
    cds = unassigned["cds_expanded"]
    ig = unassigned["ig_expanded"]
    counts = assignments["relaxed_origin"].value_counts()
    partial_counts = unassigned["relaxed_origin"].value_counts()
    if set(counts.index) - set(RELAXED_ORIGINS):
        raise ValueError("relaxed assignments contain an unknown origin")
    return {
        "minimum_resolved_residues": MIN_RESOLVED_RESIDUES,
        "relation": "exact + anchor-bag composition + full mass-equivalent expansion",
        "matching_layers": ["exact", "anchor_bag", "mass_equivalent"],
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
        "evidence_by_layer": {
            source: {
                layer: int(unassigned[f"{source.lower()}_{layer}"].sum())
                for layer in ("exact", "anchor_bag", "mass_equivalent")
            }
            for source in ("CDS", "IG")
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
    """Map strict-unassigned peptides with exact, anchor-bag, and full mass-equivalent relations."""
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
    peptide_patterns, _ = query_patterns(queries)
    unassigned = set(strict.loc[strict["origin"] == "unassigned", "peptide"])
    partial_queries = queries.restricted_to(unassigned)

    cds_fastas = load_cds_fastas(reference_fasta, cohort_variant_dir)
    ig_fastas = load_ig_fastas(ig_manifest)
    cds_matches = expanded_presence(partial_queries, cds_fastas)
    ig_matches = expanded_presence(partial_queries, ig_fastas)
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
