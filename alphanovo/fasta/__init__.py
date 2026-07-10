"""Canonical FASTA matching and extension API."""

from alphanovo.fasta.core import (
    FastaIndex,
    MatchCandidate,
    MatchResult,
    PeptideQuery,
    ProteinOccurrence,
    ResidueTransformation,
    parse_fasta,
    validate_fasta_format,
)
from alphanovo.fasta.extension import FilterOptions, FilterResult, FilterStats, extend_fasta, filter_novel_peptides

__all__ = [
    "FastaIndex",
    "FilterOptions",
    "FilterResult",
    "FilterStats",
    "MatchCandidate",
    "MatchResult",
    "PeptideQuery",
    "ProteinOccurrence",
    "ResidueTransformation",
    "extend_fasta",
    "filter_novel_peptides",
    "parse_fasta",
    "validate_fasta_format",
]
