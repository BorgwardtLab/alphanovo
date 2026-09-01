"""Generic exact, anchor-bag, and mass-equivalent peptide matching."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cache
from pathlib import Path

from alphanovo.utils.anchor_bag_matcher import (
    anchor_bag_search,
    anchor_bag_search_streaming,
    is_searchable_pattern,
    parse_pattern,
)
from alphanovo.utils.fasta_mapping import STREAM_CHUNK_RESIDUES, iter_fasta_chunks, peptide_search
from alphanovo.utils.mass_equivalent import (
    build_swap_table,
    generate_modified_mass_equivalent_variants,
    generate_variants,
)
from alphanovo.utils.peptides import normalize_peptide_sequence

__all__ = [
    "PeptideMatchResult",
    "PeptideQuery",
    "ReferenceAccessMode",
    "match_peptides",
]


class ReferenceAccessMode(StrEnum):
    """How the matcher accesses reference FASTA records."""

    IN_MEMORY = "in_memory"
    STREAMING = "streaming"


@dataclass(frozen=True, slots=True)
class PeptideQuery:
    """One peptide query, independent of any prediction-file schema."""

    query_id: str
    sequence: str
    ambiguity_bag_pattern: str | None = None
    modified_spellings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not self.query_id.strip():
            raise ValueError("query_id must be a nonempty string")
        if not isinstance(self.sequence, str) or not self.sequence.strip():
            raise ValueError(f"sequence must be nonempty for query {self.query_id!r}")
        if self.ambiguity_bag_pattern is not None and (
            not isinstance(self.ambiguity_bag_pattern, str) or not self.ambiguity_bag_pattern.strip()
        ):
            raise ValueError(f"ambiguity_bag_pattern must be nonempty for query {self.query_id!r}")
        if isinstance(self.modified_spellings, str):
            raise TypeError("modified_spellings must be an iterable of strings, not a string")
        modified_spellings = tuple(dict.fromkeys(self.modified_spellings))
        if any(not isinstance(spelling, str) or not spelling.strip() for spelling in modified_spellings):
            raise ValueError(f"modified_spellings must contain nonempty strings for query {self.query_id!r}")
        object.__setattr__(self, "modified_spellings", modified_spellings)


@dataclass(frozen=True, slots=True)
class PeptideMatchResult:
    """Independent matching evidence for one query."""

    query_id: str
    exact_protein_ids: frozenset[str] = frozenset()
    bag_protein_ids: frozenset[str] = frozenset()
    mass_equivalent_protein_ids: frozenset[str] = frozenset()
    matched_mass_equivalent_variants: frozenset[str] = frozenset()
    bag_searchable: bool = False

    @property
    def mapped(self) -> bool:
        """Return whether any evidence route mapped the query."""
        return bool(self.exact_protein_ids or self.bag_protein_ids or self.mass_equivalent_protein_ids)


@dataclass(slots=True)
class _MutableEvidence:
    exact_protein_ids: set[str] = field(default_factory=set)
    bag_protein_ids: set[str] = field(default_factory=set)
    mass_equivalent_protein_ids: set[str] = field(default_factory=set)
    matched_mass_equivalent_variants: set[str] = field(default_factory=set)


@dataclass(slots=True)
class _SearchIndex:
    sequence_to_query_ids: dict[str, set[str]]
    bag_to_query_ids: dict[str, set[str]]
    variant_to_query_ids: dict[str, set[str]]
    bag_searchable: dict[str, bool]

    @property
    def search_terms(self) -> set[str]:
        return set(self.sequence_to_query_ids) | set(self.variant_to_query_ids)


def _validate_queries(queries: Iterable[PeptideQuery]) -> list[PeptideQuery]:
    query_list = list(queries)
    query_ids: set[str] = set()
    for index, query in enumerate(query_list):
        if not isinstance(query, PeptideQuery):
            raise TypeError(
                f"queries must contain PeptideQuery records; received {type(query).__name__} at position {index}"
            )
        if query.query_id in query_ids:
            raise ValueError(f"duplicate query_id: {query.query_id!r}")
        query_ids.add(query.query_id)
    return query_list


def _validate_fasta_shards(
    fasta_shards: Iterable[tuple[str | Path, str]] | None,
) -> tuple[tuple[Path, str], ...]:
    if fasta_shards is None:
        raise ValueError("streaming mode requires fasta_shards")
    shards: list[tuple[Path, str]] = []
    for index, shard in enumerate(fasta_shards):
        if not isinstance(shard, tuple) or len(shard) != 2:
            raise TypeError(f"fasta_shards[{index}] must be a (path, label) tuple")
        path_value, label = shard
        if not isinstance(path_value, (str, Path)):
            raise TypeError(f"fasta_shards[{index}] path must be str or Path")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"fasta_shards[{index}] label must be nonempty")
        path = Path(path_value)
        if not path.is_file():
            raise ValueError(f"FASTA shard does not exist or is not a file: {path}")
        shards.append((path, label))
    if not shards:
        raise ValueError("streaming mode requires at least one FASTA shard")
    return tuple(shards)


def _validate_references(
    mode: ReferenceAccessMode,
    fasta: dict[str, str] | None,
    fasta_shards: Iterable[tuple[str | Path, str]] | None,
) -> tuple[dict[str, str] | None, tuple[tuple[Path, str], ...]]:
    if mode is ReferenceAccessMode.IN_MEMORY:
        if fasta_shards is not None:
            raise ValueError("in_memory mode accepts fasta, not fasta_shards")
        if not isinstance(fasta, dict) or not fasta:
            raise ValueError("in_memory mode requires a nonempty parsed FASTA mapping")
        return fasta, ()
    if fasta is not None:
        raise ValueError("streaming mode accepts fasta_shards, not fasta")
    return None, _validate_fasta_shards(fasta_shards)


@cache
def _mass_swap_table() -> dict[str, tuple[str, ...]]:
    return build_swap_table()


def _build_search_index(queries: list[PeptideQuery]) -> _SearchIndex:
    sequence_to_query_ids: dict[str, set[str]] = defaultdict(set)
    bag_to_query_ids: dict[str, set[str]] = defaultdict(set)
    variant_to_query_ids: dict[str, set[str]] = defaultdict(set)
    bag_searchable: dict[str, bool] = {}

    for query in queries:
        sequence_to_query_ids[query.sequence].add(query.query_id)
        if query.ambiguity_bag_pattern is None:
            bag_searchable[query.query_id] = False
            continue
        try:
            elements = parse_pattern(query.ambiguity_bag_pattern)
        except ValueError as error:
            raise ValueError(f"invalid ambiguity bag for query {query.query_id!r}: {error}") from error
        if not elements or any(len(element) == 0 for element in elements):
            raise ValueError(f"invalid ambiguity bag for query {query.query_id!r}: empty pattern element")
        searchable = is_searchable_pattern(query.ambiguity_bag_pattern)
        bag_searchable[query.query_id] = searchable
        if searchable:
            bag_to_query_ids[query.ambiguity_bag_pattern].add(query.query_id)

    swap_table = _mass_swap_table()
    for query in queries:
        normalized_sequence = normalize_peptide_sequence(query.sequence)
        variants = generate_variants(normalized_sequence, swap_table)
        for modified in query.modified_spellings:
            variants.update(
                normalize_peptide_sequence(variant) for variant in generate_modified_mass_equivalent_variants(modified)
            )
        variants.discard(normalized_sequence)
        for variant in variants:
            variant_to_query_ids[variant].add(query.query_id)

    return _SearchIndex(
        sequence_to_query_ids=dict(sequence_to_query_ids),
        bag_to_query_ids=dict(bag_to_query_ids),
        variant_to_query_ids=dict(variant_to_query_ids),
        bag_searchable=bag_searchable,
    )


def _update_protein_ids(
    target: set[str],
    protein_ids: set[str],
    max_proteins_per_query: int | None,
    query_id: str,
    evidence_name: str,
) -> None:
    target.update(protein_ids)
    if max_proteins_per_query is not None and len(target) > max_proteins_per_query:
        raise ValueError(
            f"max_proteins_per_query={max_proteins_per_query} would truncate {evidence_name} evidence "
            f"for query {query_id!r}"
        )


def _apply_sequence_hits(
    hits: dict[str, set[str]],
    index: _SearchIndex,
    evidence: dict[str, _MutableEvidence],
    max_proteins_per_query: int | None,
) -> None:
    for sequence, protein_ids in hits.items():
        for query_id in index.sequence_to_query_ids.get(sequence, ()):
            _update_protein_ids(
                evidence[query_id].exact_protein_ids,
                protein_ids,
                max_proteins_per_query,
                query_id,
                "exact",
            )
        for query_id in index.variant_to_query_ids.get(sequence, ()):
            _update_protein_ids(
                evidence[query_id].mass_equivalent_protein_ids,
                protein_ids,
                max_proteins_per_query,
                query_id,
                "mass-equivalent",
            )
            evidence[query_id].matched_mass_equivalent_variants.add(sequence)


def _apply_bag_hits(
    hits: dict[str, set[str]],
    index: _SearchIndex,
    evidence: dict[str, _MutableEvidence],
    max_proteins_per_query: int | None,
) -> None:
    for pattern, protein_ids in hits.items():
        for query_id in index.bag_to_query_ids[pattern]:
            _update_protein_ids(
                evidence[query_id].bag_protein_ids,
                protein_ids,
                max_proteins_per_query,
                query_id,
                "bag",
            )


def _match_in_memory(
    fasta: dict[str, str],
    index: _SearchIndex,
    evidence: dict[str, _MutableEvidence],
    max_proteins_per_query: int | None,
) -> None:
    if index.search_terms:
        _, hits, _ = peptide_search(index.search_terms, fasta, normalizer=normalize_peptide_sequence)
        _apply_sequence_hits(hits, index, evidence, max_proteins_per_query)
    if index.bag_to_query_ids:
        _, hits, _ = anchor_bag_search(index.bag_to_query_ids, fasta)
        _apply_bag_hits(hits, index, evidence, max_proteins_per_query)


def _match_streaming(
    fasta_shards: tuple[tuple[Path, str], ...],
    index: _SearchIndex,
    evidence: dict[str, _MutableEvidence],
    max_proteins_per_query: int | None,
) -> None:
    search_terms = index.search_terms
    if search_terms:
        for fasta_path, _label in fasta_shards:
            for chunk in iter_fasta_chunks(fasta_path, STREAM_CHUNK_RESIDUES):
                _, hits, _ = peptide_search(search_terms, chunk, normalizer=normalize_peptide_sequence)
                _apply_sequence_hits(hits, index, evidence, max_proteins_per_query)
    if index.bag_to_query_ids:
        retained_cap = None if max_proteins_per_query is None else max_proteins_per_query + 1
        bag_result = anchor_bag_search_streaming(
            index.bag_to_query_ids,
            fasta_shards,
            max_proteins_per_pattern=retained_cap,
        )
        _apply_bag_hits(bag_result.pattern_to_proteins, index, evidence, max_proteins_per_query)


def _freeze_results(
    queries: list[PeptideQuery],
    index: _SearchIndex,
    evidence: dict[str, _MutableEvidence],
) -> dict[str, PeptideMatchResult]:
    return {
        query.query_id: PeptideMatchResult(
            query_id=query.query_id,
            exact_protein_ids=frozenset(evidence[query.query_id].exact_protein_ids),
            bag_protein_ids=frozenset(evidence[query.query_id].bag_protein_ids),
            mass_equivalent_protein_ids=frozenset(evidence[query.query_id].mass_equivalent_protein_ids),
            matched_mass_equivalent_variants=frozenset(evidence[query.query_id].matched_mass_equivalent_variants),
            bag_searchable=index.bag_searchable[query.query_id],
        )
        for query in queries
    }


def match_peptides(
    queries: Iterable[PeptideQuery],
    *,
    mode: ReferenceAccessMode,
    fasta: dict[str, str] | None = None,
    fasta_shards: Iterable[tuple[str | Path, str]] | None = None,
    max_proteins_per_query: int | None = None,
) -> dict[str, PeptideMatchResult]:
    """Match typed peptide queries against an explicitly selected reference source.

    A finite ``max_proteins_per_query`` is a fail-loud output bound applied to each
    independent evidence set. The matcher raises instead of returning truncated
    protein identifiers.
    """
    try:
        access_mode = ReferenceAccessMode(mode)
    except (TypeError, ValueError) as error:
        valid_modes = ", ".join(repr(item.value) for item in ReferenceAccessMode)
        raise ValueError(f"mode must be one of {valid_modes}") from error
    if max_proteins_per_query is not None:
        if not isinstance(max_proteins_per_query, int) or isinstance(max_proteins_per_query, bool):
            raise TypeError("max_proteins_per_query must be an integer or None")
        if max_proteins_per_query <= 0:
            raise ValueError("max_proteins_per_query must be positive")

    query_list = _validate_queries(queries)
    in_memory_fasta, streaming_shards = _validate_references(access_mode, fasta, fasta_shards)
    index = _build_search_index(query_list)
    evidence = {query.query_id: _MutableEvidence() for query in query_list}

    if access_mode is ReferenceAccessMode.IN_MEMORY:
        assert in_memory_fasta is not None
        _match_in_memory(in_memory_fasta, index, evidence, max_proteins_per_query)
    else:
        assert streaming_shards
        _match_streaming(streaming_shards, index, evidence, max_proteins_per_query)
    return _freeze_results(query_list, index, evidence)
