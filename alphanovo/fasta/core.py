"""Validated FASTA loading and batched peptide matching."""

import gzip
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Literal

import ahocorasick
from loguru import logger

from alphanovo.utils.anchor_bag_matcher import (
    anchor_bag_match_spans,
    is_searchable_pattern,
    normalize_il,
)
from alphanovo.utils.mass_equivalent import CAM_MODIFICATION, build_swap_table

MatchType = Literal["exact", "il_normalized", "anchor_bag", "mass_equivalent"]
MatchStatus = Literal["matched", "ambiguous", "not_found", "unsearchable"]


@dataclass(frozen=True, slots=True)
class PeptideQuery:
    """One peptide and its optional modified and anchor-bag forms."""

    sequence: str
    modified_sequence: str | None = None
    anchor_pattern: str | None = None


@dataclass(frozen=True, slots=True)
class ProteinOccurrence:
    """Zero-based, half-open occurrence of a candidate in one protein."""

    protein_id: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class ResidueTransformation:
    """One replaced interval from predicted to reference coordinates."""

    predicted_start: int
    predicted_end: int
    reference_start: int
    reference_end: int
    predicted_residues: str
    reference_residues: str


@dataclass(frozen=True, slots=True)
class MatchCandidate:
    """One concrete reference/transformation explanation for a query."""

    match_type: MatchType
    reference: str
    occurrences: tuple[ProteinOccurrence, ...]
    position_map: tuple[int | None, ...]
    transformations: tuple[ResidueTransformation, ...] = ()

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Ordered match result for one query, including every candidate."""

    query: PeptideQuery
    status: MatchStatus
    candidates: tuple[MatchCandidate, ...] = ()

    @property
    def matched(self) -> bool:
        """Whether at least one reference explanation was found."""
        return bool(self.candidates)

    @property
    def unique_candidate(self) -> MatchCandidate | None:
        """Return the sole explanation, or ``None`` for absent/ambiguous matches."""
        return self.candidates[0] if len(self.candidates) == 1 else None

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation."""
        return {
            "query": asdict(self.query),
            "status": self.status,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


@dataclass(frozen=True, slots=True)
class _Variant:
    sequence: str
    position_map: tuple[int | None, ...]
    transformations: tuple[ResidueTransformation, ...]


def _open_fasta(path: Path):  # noqa: ANN202
    if str(path).lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def validate_fasta_format(path: str | Path) -> tuple[bool, str]:
    """Validate basic FASTA record structure for plain or gzipped input."""
    fasta_path = Path(path)
    first_content_line: str | None = None
    sequence_count = 0
    current_has_sequence = False
    with _open_fasta(fasta_path) as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if first_content_line is None:
                first_content_line = stripped
                if not stripped.startswith(">"):
                    return False, f"Invalid FASTA: first non-empty line must start with '>', got: {stripped[:50]}"
                sequence_count = 1
                continue
            if stripped.startswith(">"):
                if not current_has_sequence:
                    return False, "Invalid FASTA: header found with no sequence"
                sequence_count += 1
                current_has_sequence = False
            else:
                current_has_sequence = True
    if first_content_line is None:
        return False, "Invalid FASTA: file is empty or contains only whitespace"
    if not current_has_sequence:
        return False, "Invalid FASTA: file ends with header but no sequence"
    return True, f"Valid FASTA with {sequence_count} sequence(s)"


def parse_fasta(path: str | Path) -> dict[str, str]:
    """Parse a plain or gzipped FASTA into protein sequences."""
    sequences: dict[str, str] = {}
    current_id: str | None = None
    residues: list[str] = []
    with _open_fasta(Path(path)) as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(residues)
                current_id = stripped[1:].split(maxsplit=1)[0]
                if current_id in sequences:
                    logger.warning(f"Duplicate protein ID found: {current_id}")
                residues = []
            else:
                residues.append(stripped)
    if current_id is not None:
        sequences[current_id] = "".join(residues)
    return sequences


def _identity_map(length: int) -> tuple[int, ...]:
    return tuple(range(length))


def _has_bag(pattern: str | None) -> bool:
    return pattern is not None and "[" in pattern


def _search_spans(
    patterns: Iterable[str], proteins: Mapping[str, str], *, normalize: bool
) -> dict[str, list[tuple[str, ProteinOccurrence]]]:
    normalized_to_patterns: dict[str, set[str]] = defaultdict(set)
    for pattern in patterns:
        if pattern:
            normalized_to_patterns[normalize_il(pattern) if normalize else pattern].add(pattern)
    if not normalized_to_patterns:
        return {}
    automaton = ahocorasick.Automaton()
    for pattern in sorted(normalized_to_patterns):
        automaton.add_word(pattern, pattern)
    automaton.make_automaton()
    found: dict[str, list[tuple[str, ProteinOccurrence]]] = defaultdict(list)
    for protein_id, raw_sequence in proteins.items():
        sequence = normalize_il(raw_sequence) if normalize else raw_sequence
        for end_index, normalized_pattern in automaton.iter(sequence):
            start = end_index - len(normalized_pattern) + 1
            end = end_index + 1
            occurrence = ProteinOccurrence(protein_id, start, end)
            for pattern in sorted(normalized_to_patterns[normalized_pattern]):
                found[pattern].append((raw_sequence[start:end], occurrence))
    return dict(found)


def _group_candidates(
    match_type: MatchType,
    found: Iterable[tuple[str, ProteinOccurrence]],
    position_map: tuple[int | None, ...],
    transformations: tuple[ResidueTransformation, ...] = (),
) -> tuple[MatchCandidate, ...]:
    grouped: dict[str, list[ProteinOccurrence]] = defaultdict(list)
    for reference, occurrence in found:
        grouped[reference].append(occurrence)
    return tuple(
        MatchCandidate(
            match_type,
            reference,
            tuple(sorted(occurrences, key=lambda item: (item.protein_id, item.start, item.end))),
            position_map,
            transformations,
        )
        for reference, occurrences in sorted(grouped.items())
    )


def _standard_variants(sequence: str) -> Iterator[_Variant]:
    normalized = normalize_il(sequence)
    for source, replacement in build_swap_table():
        for start in range(len(normalized) - len(source) + 1):
            if normalized[start : start + len(source)] != source:
                continue
            variant = normalized[:start] + replacement + normalized[start + len(source) :]
            if variant == normalized:
                continue
            delta = len(replacement) - len(source)
            position_map = tuple(
                index if index < start else None if index < start + len(source) else index + delta
                for index in range(len(sequence))
            )
            transformation = ResidueTransformation(
                start,
                start + len(source),
                start,
                start + len(replacement),
                sequence[start : start + len(source)],
                replacement,
            )
            yield _Variant(variant, position_map, (transformation,))


def _parse_modified_sequence(modified: str) -> tuple[str, tuple[int, ...]]:
    residues: list[str] = []
    cam_sites: list[int] = []
    index = 0
    while index < len(modified):
        if modified[index] != "[":
            residues.append(modified[index])
            index += 1
            continue
        end = modified.find("]", index + 1)
        if end < 0:
            raise ValueError(f"Modified peptide token is missing closing bracket: {modified}")
        token = modified[index + 1 : end]
        location = token.rsplit("@", maxsplit=1)[-1].split("^", maxsplit=1)[0]
        if len(location) == 1:
            if token == CAM_MODIFICATION:
                cam_sites.append(len(residues))
            residues.append(location)
        index = end + 1
    return "".join(residues), tuple(cam_sites)


def _cam_variants(query: PeptideQuery) -> Iterator[_Variant]:
    if query.modified_sequence is None or CAM_MODIFICATION not in query.modified_sequence:
        return
    underlying, cam_sites = _parse_modified_sequence(query.modified_sequence)
    if normalize_il(underlying) != normalize_il(query.sequence):
        # A single inconsistent prediction must not abort a whole batch match; skip its
        # CAM expansion and let exact/IL/standard mass-equivalent matching still apply.
        logger.debug(
            "Skipping CAM expansion; modified prediction does not resolve to its unmodified peptide: "
            f"{query.modified_sequence!r} versus {query.sequence!r}"
        )
        return
    for replacements in product(("CG", "GC"), repeat=len(cam_sites)):
        replacement_by_site = dict(zip(cam_sites, replacements, strict=True))
        reference_parts: list[str] = []
        position_map: list[int | None] = []
        transformations: list[ResidueTransformation] = []
        reference_index = 0
        for predicted_index, residue in enumerate(query.sequence):
            replacement = replacement_by_site.get(predicted_index)
            if replacement is None:
                reference_parts.append(residue)
                position_map.append(reference_index)
                reference_index += 1
                continue
            reference_parts.append(replacement)
            position_map.append(None)
            transformations.append(
                ResidueTransformation(
                    predicted_index,
                    predicted_index + 1,
                    reference_index,
                    reference_index + 2,
                    residue,
                    replacement,
                )
            )
            reference_index += 2
        yield _Variant("".join(reference_parts), tuple(position_map), tuple(transformations))


def _mass_variants(query: PeptideQuery) -> tuple[_Variant, ...]:
    unique: dict[tuple[str, tuple[int | None, ...], tuple[ResidueTransformation, ...]], _Variant] = {}
    variants = [*_standard_variants(query.sequence), *_cam_variants(query)]
    for variant in variants:
        unique[(normalize_il(variant.sequence), variant.position_map, variant.transformations)] = variant
    return tuple(unique[key] for key in sorted(unique, key=lambda item: (item[0], repr(item[2]))))


def _anchor_position_map(pattern: str, query_length: int) -> tuple[int | None, ...]:
    mapping: list[int | None] = []
    reference_index = 0
    index = 0
    while index < len(pattern):
        if pattern[index] != "[":
            mapping.append(reference_index)
            reference_index += 1
            index += 1
            continue
        end = pattern.find("]", index + 1)
        if end < 0:
            return tuple(None for _ in range(query_length))
        bag_length = len(pattern[index + 1 : end])
        mapping.extend(None for _ in range(bag_length))
        reference_index += bag_length
        index = end + 1
    if len(mapping) != query_length:
        return tuple(None for _ in range(query_length))
    return tuple(mapping)


class FastaIndex:
    """Reusable protein collection and batched peptide-search index."""

    def __init__(self, proteins: Mapping[str, str]) -> None:
        self.proteins = dict(proteins)

    @classmethod
    def from_path(cls, path: str | Path) -> "FastaIndex":
        """Load and validate a plain or gzipped FASTA file."""
        valid, message = validate_fasta_format(path)
        if not valid:
            raise ValueError(f"Reference FASTA validation failed: {message}")
        return cls(parse_fasta(path))

    def match(  # noqa: C901, PLR0912
        self,
        queries: Iterable[PeptideQuery],
        *,
        use_anchor_bags: bool = True,
        mass_equiv: bool = True,
    ) -> list[MatchResult]:
        """Match queries in exact, I/L, anchor-bag, then mass-equivalent precedence."""
        query_list = list(queries)
        results: list[MatchResult | None] = [None] * len(query_list)
        remaining = set(range(len(query_list)))

        exact_spans = _search_spans((query.sequence for query in query_list), self.proteins, normalize=False)
        for index in tuple(sorted(remaining)):
            query = query_list[index]
            if found := exact_spans.get(query.sequence):
                results[index] = MatchResult(
                    query, "matched", _group_candidates("exact", found, _identity_map(len(query.sequence)))
                )
                remaining.remove(index)

        il_spans = _search_spans(
            (query_list[index].sequence for index in sorted(remaining)), self.proteins, normalize=True
        )
        for index in tuple(sorted(remaining)):
            query = query_list[index]
            if found := il_spans.get(query.sequence):
                candidates = _group_candidates("il_normalized", found, _identity_map(len(query.sequence)))
                results[index] = MatchResult(query, "matched" if len(candidates) == 1 else "ambiguous", candidates)
                remaining.remove(index)

        if use_anchor_bags:
            patterns = {
                query_list[index].anchor_pattern for index in remaining if _has_bag(query_list[index].anchor_pattern)
            }
            searchable = {pattern for pattern in patterns if pattern is not None and is_searchable_pattern(pattern)}
            span_map = anchor_bag_match_spans(searchable, self.proteins)
            for index in tuple(sorted(remaining)):
                query = query_list[index]
                pattern = query.anchor_pattern
                if not pattern or "[" not in pattern:
                    continue
                if pattern not in searchable:
                    results[index] = MatchResult(query, "unsearchable")
                    remaining.remove(index)
                    continue
                matches = span_map.get(pattern, ())
                if not matches:
                    continue
                found = [
                    (match.matched_substring, ProteinOccurrence(match.protein_id, match.start, match.end))
                    for match in matches
                ]
                candidates = _group_candidates("anchor_bag", found, _anchor_position_map(pattern, len(query.sequence)))
                results[index] = MatchResult(query, "matched" if len(candidates) == 1 else "ambiguous", candidates)
                remaining.remove(index)

        if mass_equiv and remaining:
            variant_owners: dict[str, list[tuple[int, _Variant]]] = defaultdict(list)
            for index in sorted(remaining):
                for variant in _mass_variants(query_list[index]):
                    variant_owners[normalize_il(variant.sequence)].append((index, variant))
            variant_spans = _search_spans(variant_owners, self.proteins, normalize=True)
            per_query: dict[int, list[MatchCandidate]] = defaultdict(list)
            for variant_sequence, owners in sorted(variant_owners.items()):
                found = variant_spans.get(variant_sequence, ())
                if not found:
                    continue
                for index, variant in owners:
                    per_query[index].extend(
                        _group_candidates("mass_equivalent", found, variant.position_map, variant.transformations)
                    )
            for index, candidate_list in per_query.items():
                candidates = tuple(
                    sorted(
                        candidate_list,
                        key=lambda item: (item.reference, repr(item.transformations), item.position_map),
                    )
                )
                results[index] = MatchResult(
                    query_list[index], "matched" if len(candidates) == 1 else "ambiguous", candidates
                )
                remaining.remove(index)

        for index in remaining:
            results[index] = MatchResult(query_list[index], "not_found")
        return [result for result in results if result is not None]
