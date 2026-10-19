"""Match peptides to GENCODE phase-1 Ribo-seq ORFs and summarize recovery by evidence tier."""

import re
from pathlib import Path

import pandas as pd

from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.io import read_fasta
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dark_immunopeptidome import mpnst_dia
from experiments.dark_immunopeptidome.data import INPUTS_DIR

ORF_FASTA = INPUTS_DIR / "gencode_Ribo-seq_ORFs.all.faa"
MAX_SUBSTITUTIONS = 2
TIER_ORDER = ("hla_tier1b", "hla_tier2b", "peptidein_hla", "peptidein_nonhla", "nonhla_only", "none")
TIER_LABELS = {
    "hla_tier1b": "HLA tier 1B",
    "hla_tier2b": "HLA tier 2B",
    "peptidein_hla": "peptidein, HLA",
    "peptidein_nonhla": "peptidein, non-HLA",
    "nonhla_only": "non-HLA only",
    "none": "no prior\npeptide evidence",
}
_CANONICAL = re.compile(r"^(sp|tr)\|[A-Z0-9-]+\||^NP_")


def orf_table(path: Path = ORF_FASTA) -> pd.DataFrame:
    """The catalogue with one row per ORF: ``orf``, ``gene``, ``biotype``, ``peptide_support``,
    ``annotation_decision`` and the I/L-normalised ``sequence``."""
    rows = []
    for header, seq in read_fasta(path):
        name, gene, *_ = header.split()[0].split(":")
        attrs = dict(item.split("=", 1) for item in header.split()[1:] if "=" in item)
        rows.append(
            {
                "orf": name,
                "gene": gene,
                "biotype": attrs["orf_biotype"],
                "peptide_support": attrs["peptide_support"],
                "annotation_decision": attrs.get("annotation_decision", ""),
                "sequence": normalize_peptide_sequence(seq.rstrip("*")),
            }
        )
    table = pd.DataFrame(rows)
    unknown = set(table["peptide_support"]) - set(TIER_ORDER)
    if unknown:
        raise ValueError(f"peptide_support labels outside the known tiers: {sorted(unknown)}")
    return table


def canonical_sequences(reference_fasta: Path = mpnst_dia.EXTENDED_FASTA_PATH) -> dict[str, str]:
    """Canonical proteins (sp|, tr|, NP_) and contaminants of the searched reference."""
    contaminants = mpnst_dia.contaminant_accessions()
    sequences = [
        normalize_peptide_sequence(seq)
        for header, seq in read_fasta(reference_fasta)
        if _CANONICAL.match(header.split()[0])
        or header.split()[0] in contaminants
        or "cRAP" in header.split()[0]
        or "Cont_" in header.split()[0]
    ]
    return {str(i): sequence for i, sequence in enumerate(sequences)}


def match_peptides(
    peptides: set[str], orfs: pd.DataFrame, canonical: dict[str, str], max_substitutions: int = MAX_SUBSTITUTIONS
) -> pd.DataFrame:
    """Match the earliest ORF spelling, rejecting exact and same-depth canonical explanations."""
    swaps = build_swap_table()
    sequences = {str(i): sequence for i, sequence in enumerate(orfs.sequence)}
    frontiers = {peptide: {peptide} for peptide in sorted(peptides)}
    seen = {peptide: {peptide} for peptide in frontiers}
    matches = {}
    for depth in range(max_substitutions + 1):
        if not frontiers:
            break
        queries = set().union(*frontiers.values())
        _, canonical_hits, _ = peptide_search(queries, canonical)
        _, orf_hits, _ = peptide_search(queries, sequences)
        remaining = {}
        for peptide, variants in frontiers.items():
            found = sorted(variants & orf_hits.keys())
            canonical_match = bool(variants & canonical_hits.keys())
            if found or (depth == 0 and canonical_match):
                if found and not canonical_match:
                    spelling = found[0]
                    matches[peptide] = [
                        {"peptide": peptide, "orf_spelling": spelling, "substitutions": depth, **orfs.iloc[i].to_dict()}
                        for i in sorted(int(index) for index in orf_hits[spelling])
                    ]
            elif depth < max_substitutions:
                next_variants = set().union(*(generate_variants(v, swaps) for v in variants)) - seen[peptide]
                seen[peptide] |= next_variants
                if next_variants:
                    remaining[peptide] = next_variants
        frontiers = remaining
    rows = [row for peptide in sorted(matches) for row in matches[peptide]]
    return pd.DataFrame(rows, columns=["peptide", "orf_spelling", "substitutions", *orfs.columns])


def recovery_by_tier(hits: pd.DataFrame, orfs: pd.DataFrame) -> pd.DataFrame:
    """Per evidence tier: ORFs in the catalogue, ORFs recovered, peptides, and the recovered fraction."""
    table = pd.DataFrame(
        {
            "catalogue": orfs.groupby("peptide_support").size(),
            "orfs": hits.groupby("peptide_support")["orf"].nunique(),
            "peptides": hits.groupby("peptide_support")["peptide"].nunique(),
        }
    ).reindex(TIER_ORDER)
    table = table.fillna(0).astype(int)
    table["fraction"] = table["orfs"] / table["catalogue"]
    table.index.name = "tier"
    return table
