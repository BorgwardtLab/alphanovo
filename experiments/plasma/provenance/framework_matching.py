"""Match peptide evidence once per equivalent framework boundary group.

Observed AIRR pairs and annotated NCBI domains retain separate source support. Framework residues
that cannot match any query boundary are excluded from the matching key, not from reported
coordinates. Original pair counts, donor support and first-row evidence ties survive grouping.
"""

import csv
import gc
import gzip
import json
import math
import multiprocessing
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import chain, islice
from pathlib import Path
from time import monotonic
from typing import TextIO

import ahocorasick
import pandas as pd
from loguru import logger

from alphanovo.utils.io import write_json_atomic, write_tsv_atomic
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.provenance.framework_support import framework_support
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence, read_mapping_evidence
from experiments.plasma.provenance.sequence_relation import resolved_bag_variants

PEPTIDE_ALPHABET = re.compile(r"^[A-Z]+$")
PAIR_COLUMNS = (
    "locus",
    "cdr",
    "left_framework_region",
    "left_sequence_aa",
    "right_framework_region",
    "right_sequence_aa",
    "read_count",
    "donor_count",
    "donors",
)
MATCH_COLUMNS = (
    "peptide",
    "match_mode",
    "evidence_class",
    "extension_side",
    "locus",
    "cdr",
    "left_framework_region",
    "left_sequence_aa",
    "right_framework_region",
    "right_sequence_aa",
    "left_overlap_length",
    "right_overlap_length",
    "total_framework_overlap",
    "left_non_bagged_support",
    "right_non_bagged_support",
    "total_non_bagged_support",
    "unmatched_middle_length",
    "evidence_sequence",
    "evidence_expansion",
    "bag_expansion_type",
    "evidence_length",
    "left_evidence_start",
    "left_evidence_end",
    "right_evidence_start",
    "right_evidence_end",
    "left_framework_start",
    "left_framework_end",
    "right_framework_start",
    "right_framework_end",
    "left_overlap_sequence",
    "left_overlap_normalized",
    "right_overlap_sequence",
    "right_overlap_normalized",
    "unmatched_middle_evidence",
    "matching_framework_pairs",
    "framework_pair_read_count",
    "framework_pair_donor_count",
    "framework_pair_donors",
    "framework_source",
    "framework_ncbi_accessions",
    "framework_ncbi_domain_ids",
    "framework_ncbi_sequence_ids",
)


@dataclass(frozen=True)
class _OverlapConfig:
    """Resolved inputs and non-bagged framework-support thresholds."""

    an_hits_path: Path
    mass_and_bag_evidence_path: Path
    airr_framework_pairs_path: Path
    output_dir: Path
    peptide_column: str
    min_total_framework_overlap: int
    min_overlap_per_bridge_side: int
    workers: int
    ncbi_framework_pairs_path: Path | None = None


@dataclass(frozen=True, slots=True)
class FrameworkPair:
    """Framework flanks observed together in one AIRR record or one NCBI domain."""

    locus: str
    cdr: str
    left_framework_region: str
    left_sequence: str
    right_framework_region: str
    right_sequence: str
    read_count: int
    donors: tuple[str, ...]
    source_kind: str = "airr"
    source_accessions: tuple[str, ...] = ()
    source_domain_ids: tuple[str, ...] = ()
    source_sequence_ids: tuple[str, ...] = ()
    row_order: int = 0


@dataclass(frozen=True, slots=True)
class OrderedVariant:
    """One normalized, ordered mass-equivalent representation."""

    peptide: str
    sequence: str
    non_bagged_mask: int

    @property
    def reversed_sequence(self) -> str:
        """Return the opposite boundary orientation."""
        return self.sequence[::-1]


@dataclass(frozen=True, slots=True)
class OrderedBoundaryIndex:
    """Native prefix tries with one integer per distinct ordered sequence."""

    variants: tuple[OrderedVariant, ...]
    left_trie: ahocorasick.Automaton
    right_trie: ahocorasick.Automaton
    duplicate_associations: dict[int, tuple[int, ...]]
    seed_length: int
    max_evidence_length: int
    entries: int


@dataclass(frozen=True, slots=True)
class BagVariant:
    """One expanded anchor-bag pattern with residue-coordinate cut points."""

    peptide: str
    pattern: str
    expansion_type: str
    elements: tuple[str | Counter, ...]
    reversed_elements: tuple[str | Counter, ...]
    length: int
    expansion: str
    non_bagged_mask: int


@dataclass(frozen=True, slots=True)
class _BagBoundary:
    """One symbolic prefix with all original variant links."""

    cut: int
    variant_indexes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BagBoundaryIndex:
    """Indexed anchors and unordered boundary signatures for searchable bag variants."""

    variants: tuple[BagVariant, ...]
    left_automaton: ahocorasick.Automaton | None
    left_anchor_associations: dict[tuple[str, int], tuple[_BagBoundary, ...]]
    right_automaton: ahocorasick.Automaton | None
    right_anchor_associations: dict[tuple[str, int], tuple[_BagBoundary, ...]]
    left_counter_associations: dict[tuple[int, tuple[tuple[str, int], ...]], tuple[int, ...]]
    right_counter_associations: dict[tuple[int, tuple[tuple[str, int], ...]], tuple[int, ...]]
    left_counter_lengths: tuple[int, ...]
    right_counter_lengths: tuple[int, ...]
    entries: int
    seed_length: int


@dataclass(frozen=True, slots=True)
class CandidateMatch:
    """One boundary-supported interpretation of peptide evidence."""

    peptide: str
    mode: str
    evidence_class: str
    extension_side: str
    evidence_sequence: str
    evidence_expansion: str
    bag_expansion_type: str
    evidence_length: int
    left_overlap_length: int
    right_overlap_length: int
    unmatched_middle_evidence: str
    left_non_bagged_support: int
    right_non_bagged_support: int

    @property
    def total_non_bagged_support(self) -> int:
        return self.left_non_bagged_support + self.right_non_bagged_support

    @property
    def total_overlap(self) -> int:
        return self.left_overlap_length + self.right_overlap_length

    @property
    def unmatched_middle_length(self) -> int:
        return self.evidence_length - self.total_overlap


@dataclass(frozen=True, slots=True)
class DetailedMatch:
    candidate: CandidateMatch
    pair: FrameworkPair
    matching_framework_pairs: int
    framework_pair_read_count: int
    framework_pair_donors: tuple[str, ...]
    framework_ncbi_accessions: tuple[str, ...] = ()
    framework_ncbi_domain_ids: tuple[str, ...] = ()
    framework_ncbi_sequence_ids: tuple[str, ...] = ()


@dataclass(slots=True)
class _MatchAccumulator:
    candidate: CandidateMatch
    pair: FrameworkPair
    primary_rank: tuple[int, int, int]
    matching_framework_pairs: int
    framework_pair_read_count: int
    framework_pair_donors: set[str]
    framework_ncbi_accessions: set[str] = field(default_factory=set)
    framework_ncbi_domain_ids: set[str] = field(default_factory=set)
    framework_ncbi_sequence_ids: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class PairStats:
    rows: int = 0
    searched: int = 0


@dataclass(slots=True)
class _FrameworkSupport:
    pair: FrameworkPair
    pairs: int = 0
    reads: int = 0
    donors: set[str] = field(default_factory=set)
    accessions: set[str] = field(default_factory=set)
    domain_ids: set[str] = field(default_factory=set)
    sequence_ids: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _FrameworkEntry:
    ordered_left: str
    ordered_right: str
    bag_left: tuple[str, tuple[tuple[int, tuple[int, ...]], ...]]
    bag_right: tuple[str, tuple[tuple[int, tuple[int, ...]], ...]]
    supports: tuple[_FrameworkSupport, ...]


@dataclass(frozen=True)
class _InferenceResult:
    matches: tuple[DetailedMatch, ...]
    pair_stats: PairStats
    mass_associations: int
    bag_variants: int
    bag_associations: int
    boundary_groups: int
    support_provenance: dict
    matching_execution: dict
    preparation_execution: dict


def _amino_acid_sequence(sequence: str, *, field_name: str) -> str:
    value = sequence.strip().upper()
    if not value or PEPTIDE_ALPHABET.fullmatch(value) is None:
        raise ValueError(f"invalid amino-acid sequence in {field_name}: {sequence!r}")
    return value


def _read_an_hits(path: Path, peptide_column: str) -> tuple[pd.DataFrame, tuple[str, ...]]:
    frame = pd.read_csv(path, sep="\t", keep_default_na=False)
    if peptide_column not in frame.columns:
        raise ValueError(f"{path} lacks peptide column {peptide_column!r}")
    peptides = tuple(_amino_acid_sequence(value, field_name=peptide_column) for value in frame[peptide_column])
    if len(set(peptides)) != len(peptides):
        raise ValueError(f"{path} contains duplicate peptides in {peptide_column!r}")
    frame[peptide_column] = peptides
    return frame, peptides


def _open_pair_table(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return path.open(encoding="utf-8", newline="")


def _framework_pairs(path: Path) -> Iterator[FrameworkPair]:
    with _open_pair_table(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = set(PAIR_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks paired-framework columns: {sorted(missing)}")
        for row_order, row in enumerate(reader):
            read_count = int(row["read_count"])
            donor_count = int(row["donor_count"])
            if read_count < 1:
                raise ValueError(f"{path} has non-positive read_count: {row}")
            donors = tuple(sorted(row["donors"].split(",")))
            if not donors or "" in donors:
                raise ValueError(f"{path} has an empty donor: {row}")
            if donor_count != len(donors) or len(set(donors)) != donor_count:
                raise ValueError(f"{path} donor_count disagrees with donors: {row}")
            yield FrameworkPair(
                locus=row["locus"],
                cdr=row["cdr"],
                left_framework_region=row["left_framework_region"],
                left_sequence=_amino_acid_sequence(row["left_sequence_aa"], field_name="left_sequence_aa"),
                right_framework_region=row["right_framework_region"],
                right_sequence=_amino_acid_sequence(row["right_sequence_aa"], field_name="right_sequence_aa"),
                read_count=read_count,
                donors=donors,
                row_order=row_order,
            )


def _ncbi_framework_pairs(path: Path) -> Iterator[FrameworkPair]:
    with _open_pair_table(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {*PAIR_COLUMNS[:6], "source_accessions", "source_domain_ids", "source_sequence_ids"}
        if missing := required - set(reader.fieldnames or ()):
            raise ValueError(f"{path} lacks NCBI framework columns: {sorted(missing)}")
        for row_order, row in enumerate(reader):
            sources = {}
            for name in ("source_accessions", "source_domain_ids", "source_sequence_ids"):
                values = json.loads(row[name])
                if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v for v in values):
                    raise ValueError(f"{path} has invalid {name}")
                sources[name] = tuple(sorted(set(values)))
            yield FrameworkPair(
                locus=row["locus"],
                cdr=row["cdr"],
                left_framework_region=row["left_framework_region"],
                left_sequence=_amino_acid_sequence(row["left_sequence_aa"], field_name="left_sequence_aa"),
                right_framework_region=row["right_framework_region"],
                right_sequence=_amino_acid_sequence(row["right_sequence_aa"], field_name="right_sequence_aa"),
                read_count=0,
                donors=(),
                source_kind="ncbi",
                row_order=row_order,
                **sources,
            )


def _automaton(keys: Iterable[str]) -> ahocorasick.Automaton | None:
    ordered = sorted(set(keys))
    if not ordered:
        return None
    matcher = ahocorasick.Automaton()
    for key in ordered:
        matcher.add_word(key, key)
    matcher.make_automaton()
    return matcher


def _mass_variants(
    peptides: tuple[str, ...],
    evidence_by_peptide: dict[str, PeptideMappingEvidence],
    support: dict,
) -> Iterator[OrderedVariant]:
    for peptide in peptides:
        variants = {normalize_peptide_sequence(peptide)}
        variants.update(
            normalize_peptide_sequence(sequence) for sequence in evidence_by_peptide[peptide].mass_equivalents
        )
        for sequence in sorted(variants):
            for mask in support[peptide][sequence]:
                if sequence:
                    yield OrderedVariant(peptide, sequence, mask)


def _build_ordered_index(prepared_variants: Iterable[OrderedVariant], seed_length: int) -> OrderedBoundaryIndex:
    variants: list[OrderedVariant] = []
    left = ahocorasick.Automaton(ahocorasick.STORE_INTS)
    right = ahocorasick.Automaton(ahocorasick.STORE_INTS)
    duplicates: dict[int, list[int]] = defaultdict(list)
    maximum = 0
    started = last_log = monotonic()
    for variant in prepared_variants:
        index = len(variants)
        variants.append(variant)
        maximum = max(maximum, len(variant.sequence))
        previous = left.get(variant.sequence, None)
        if previous is None:
            left.add_word(variant.sequence, index)
            right.add_word(variant.reversed_sequence, index)
        else:
            duplicates[previous].append(index)
        if index % 4096 == 0:
            now = monotonic()
            if now - last_log >= 60:
                logger.info(
                    "ordered index: {:,} variants, {:,} sequences, {:.1f}s elapsed",
                    len(variants),
                    len(left),
                    now - started,
                )
                last_log = now
    return OrderedBoundaryIndex(
        variants=tuple(variants),
        left_trie=left,
        right_trie=right,
        duplicate_associations={index: tuple(values) for index, values in duplicates.items()},
        seed_length=seed_length,
        max_evidence_length=maximum,
        entries=2 * len(variants),
    )


def _ordered_candidate_ids(
    fragment: str,
    trie: ahocorasick.Automaton,
    index: OrderedBoundaryIndex,
    *,
    candidate_indexes: tuple[int, ...] | None = None,
    reverse: bool = False,
) -> dict[int, list[int]]:
    """Verify every strong boundary, using the trie or a necessary-seed shortlist."""
    candidates: dict[int, list[int]] = defaultdict(list)
    if candidate_indexes is not None:
        boundaries = tuple(
            fragment[start:]
            for start in range(
                max(0, len(fragment) - index.max_evidence_length + 1), len(fragment) - index.seed_length + 1
            )
        )
        for variant_index in candidate_indexes:
            variant = index.variants[variant_index]
            sequence = variant.reversed_sequence if reverse else variant.sequence
            for boundary in boundaries:
                if sequence.startswith(boundary):
                    candidates[variant_index].append(len(boundary))
        return candidates
    for start in range(max(0, len(fragment) - index.max_evidence_length + 1), len(fragment) - index.seed_length + 1):
        boundary = fragment[start:]
        for variant_index in trie.values(boundary, "?", ahocorasick.MATCH_AT_LEAST_PREFIX):
            candidates[variant_index].append(len(boundary))
            for duplicate in index.duplicate_associations.get(variant_index, ()):
                candidates[duplicate].append(len(boundary))
    return candidates


def _element_length(element: str | Counter) -> int:
    return len(element) if isinstance(element, str) else sum(element.values())


def _render_bag(elements: tuple[str | Counter, ...], start: int, end: int) -> str:
    """Render a residue interval whose endpoints never split an unordered bag."""
    parts: list[str] = []
    offset = 0
    for element in elements:
        if offset >= end:
            break
        element_end = offset + _element_length(element)
        overlap_start = max(start, offset)
        overlap_end = min(end, element_end)
        if overlap_start < overlap_end:
            if isinstance(element, str):
                parts.append(element[overlap_start - offset : overlap_end - offset])
            else:
                if overlap_start != offset or overlap_end != element_end:
                    raise ValueError("cannot render a partial unordered bag")
                parts.append("[" + "".join(sorted(element.elements())) + "]")
        offset = element_end
    return "".join(parts)


def _canonical_elements(elements: tuple[str | Counter, ...]) -> tuple[object, ...]:
    return tuple(element if isinstance(element, str) else tuple(sorted(element.items())) for element in elements)


def _bag_variants(
    peptides: tuple[str, ...],
    evidence_by_peptide: dict[str, PeptideMappingEvidence],
    min_total_framework_overlap: int,
    support: dict,
) -> tuple[BagVariant, ...]:
    variants: list[BagVariant] = []
    seen: set[tuple] = set()
    for peptide in peptides:
        for pattern in evidence_by_peptide[peptide].anchor_bags:
            for expanded in resolved_bag_variants(evidence_by_peptide[peptide], pattern):
                elements = tuple(expanded.elements)
                length = sum(_element_length(element) for element in elements)
                expansion = _render_bag(elements, 0, length)
                if length <= min_total_framework_overlap:
                    continue
                for mask in support[peptide][expansion]:
                    identity = (peptide, pattern, expanded.expansion_type, _canonical_elements(elements), mask)
                    if identity in seen or mask.bit_count() < min_total_framework_overlap:
                        continue
                    seen.add(identity)
                    variants.append(
                        BagVariant(
                            peptide=peptide,
                            pattern=pattern,
                            expansion_type=expanded.expansion_type,
                            elements=elements,
                            reversed_elements=_reverse_elements(elements),
                            length=length,
                            expansion=expansion,
                            non_bagged_mask=mask,
                        )
                    )
    return tuple(variants)


def _allowed_prefix_cuts(elements: tuple[str | Counter, ...]) -> Iterator[int]:
    offset = 0
    for element in elements:
        length = _element_length(element)
        if isinstance(element, str):
            yield from range(offset + 1, offset + length + 1)
        else:
            yield offset + length
        offset += length


def _bag_prefix_matches(elements: tuple[str | Counter, ...], observed: str, length: int) -> bool:
    observed_offset = 0
    evidence_offset = 0
    for element in elements:
        if evidence_offset == length:
            break
        element_length = _element_length(element)
        consumed = min(element_length, length - evidence_offset)
        segment = observed[observed_offset : observed_offset + consumed]
        if len(segment) != consumed:
            return False
        if isinstance(element, str):
            if segment != element[:consumed]:
                return False
        elif consumed != element_length or Counter(segment) != element:
            return False
        observed_offset += consumed
        evidence_offset += consumed
    return evidence_offset == length and observed_offset == len(observed)


def _reverse_elements(elements: tuple[str | Counter, ...]) -> tuple[str | Counter, ...]:
    return tuple(element[::-1] if isinstance(element, str) else element for element in reversed(elements))


def _bag_seed_signature(
    elements: tuple[str | Counter, ...],
    cut: int,
) -> tuple[str | None, int, tuple[tuple[str, int], ...] | None]:
    """Describe one legal boundary prefix using an ordered anchor or residue multiset."""
    anchors: list[tuple[int, str, int]] = []
    unordered = Counter()
    offset = 0
    for element in elements:
        if offset == cut:
            break
        consumed = min(_element_length(element), cut - offset)
        if isinstance(element, str):
            anchor = element[:consumed]
            anchors.append((len(anchor), anchor, offset))
        else:
            unordered.update(element)
        offset += consumed
    if anchors:
        _length, anchor, anchor_offset = max(anchors, key=lambda value: (value[0], value[1]))
        return anchor, anchor_offset, None
    return None, -1, tuple(sorted(unordered.items()))


def _bag_index_associations(variants: tuple[BagVariant, ...], seed_length: int) -> tuple[dict, dict, dict, dict]:
    """Prepare symbolic boundaries without constructing any native index."""
    left_anchors: dict[tuple[str, int], dict[tuple[int, str], list[int]]] = {}
    right_anchors: dict[tuple[str, int], dict[tuple[int, str], list[int]]] = {}
    left_counters: dict[tuple[int, tuple[tuple[str, int], ...]], set[int]] = defaultdict(set)
    right_counters: dict[tuple[int, tuple[tuple[str, int], ...]], set[int]] = defaultdict(set)
    for variant_index, variant in enumerate(variants):
        for elements, anchors, counters in (
            (variant.elements, left_anchors, left_counters),
            (variant.reversed_elements, right_anchors, right_counters),
        ):
            effective_seed_length = min(seed_length, variant.length - 1)
            for cut in _allowed_prefix_cuts(elements):
                if cut < effective_seed_length or cut >= variant.length:
                    continue
                anchor, anchor_offset, counter_signature = _bag_seed_signature(elements, cut)
                if anchor is not None:
                    prefixes = anchors.setdefault((anchor, cut - anchor_offset), {})
                    prefixes.setdefault((cut, _render_bag(elements, 0, cut)), []).append(variant_index)
                elif counter_signature is not None:
                    counters[(cut, counter_signature)].add(variant_index)
                else:
                    raise RuntimeError("bag boundary seed produced neither an anchor nor a signature")
    return left_anchors, right_anchors, left_counters, right_counters


def _build_bag_index(
    variants: tuple[BagVariant, ...], seed_length: int, associations: tuple[dict, dict, dict, dict]
) -> BagBoundaryIndex:
    left_anchors, right_anchors, left_counters, right_counters = associations
    frozen_left_anchors, frozen_right_anchors = (
        {
            seed: tuple(_BagBoundary(cut, tuple(links)) for (cut, _pattern), links in prefixes.items())
            for seed, prefixes in anchors.items()
        }
        for anchors in (left_anchors, right_anchors)
    )
    frozen_left_counters = {signature: tuple(sorted(indexes)) for signature, indexes in left_counters.items()}
    frozen_right_counters = {signature: tuple(sorted(indexes)) for signature, indexes in right_counters.items()}
    return BagBoundaryIndex(
        variants=variants,
        left_automaton=_automaton(anchor for anchor, _distance in frozen_left_anchors),
        left_anchor_associations=frozen_left_anchors,
        right_automaton=_automaton(anchor for anchor, _distance in frozen_right_anchors),
        right_anchor_associations=frozen_right_anchors,
        left_counter_associations=frozen_left_counters,
        right_counter_associations=frozen_right_counters,
        left_counter_lengths=tuple(sorted({length for length, _signature in frozen_left_counters})),
        right_counter_lengths=tuple(sorted({length for length, _signature in frozen_right_counters})),
        entries=(
            sum(len(boundary.variant_indexes) for boundaries in frozen_left_anchors.values() for boundary in boundaries)
            + sum(
                len(boundary.variant_indexes) for boundaries in frozen_right_anchors.values() for boundary in boundaries
            )
            + sum(map(len, frozen_left_counters.values()))
            + sum(map(len, frozen_right_counters.values()))
        ),
        seed_length=seed_length,
    )


def _anchor_boundary_lengths(
    fragment: str,
    automaton: ahocorasick.Automaton | None,
    associations: dict[tuple[str, int], tuple[_BagBoundary, ...]],
    variants: tuple[BagVariant, ...],
    *,
    reverse_evidence: bool,
) -> dict[int, tuple[int, ...]]:
    if automaton is None:
        return {}
    lengths: dict[int, set[int]] = defaultdict(set)
    for anchor_end, anchor in automaton.iter(fragment):
        anchor_start = anchor_end - len(anchor) + 1
        distance_to_boundary = len(fragment) - anchor_start
        for boundary in associations.get((anchor, distance_to_boundary), ()):
            variant = variants[boundary.variant_indexes[0]]
            cut = boundary.cut
            elements = variant.reversed_elements if reverse_evidence else variant.elements
            if cut <= len(fragment) and _bag_prefix_matches(elements, fragment[-cut:], cut):
                for variant_index in boundary.variant_indexes:
                    lengths[variant_index].add(cut)
    return {variant_index: tuple(sorted(values)) for variant_index, values in lengths.items()}


def _counter_boundary_lengths(
    fragment: str,
    lengths: tuple[int, ...],
    associations: dict[tuple[int, tuple[tuple[str, int], ...]], tuple[int, ...]],
    variants: tuple[BagVariant, ...],
    *,
    reverse_evidence: bool,
) -> dict[int, tuple[int, ...]]:
    matched: dict[int, set[int]] = defaultdict(set)
    for length in lengths:
        if length > len(fragment):
            continue
        signature = tuple(sorted(Counter(fragment[-length:]).items()))
        for variant_index in associations.get((length, signature), ()):
            elements = (
                variants[variant_index].reversed_elements if reverse_evidence else variants[variant_index].elements
            )
            if _bag_prefix_matches(elements, fragment[-length:], length):
                matched[variant_index].add(length)
    return {variant_index: tuple(sorted(values)) for variant_index, values in matched.items()}


def _merge_boundary_lengths(
    first: dict[int, tuple[int, ...]],
    second: dict[int, tuple[int, ...]],
) -> dict[int, tuple[int, ...]]:
    merged = {variant_index: set(lengths) for variant_index, lengths in first.items()}
    for variant_index, lengths in second.items():
        merged.setdefault(variant_index, set()).update(lengths)
    return {variant_index: tuple(sorted(values)) for variant_index, values in merged.items()}


def _candidate_rank(candidate: CandidateMatch) -> tuple[int, int, int, str, str, str]:
    return (
        candidate.total_overlap,
        -candidate.unmatched_middle_length,
        min(candidate.left_overlap_length, candidate.right_overlap_length),
        candidate.evidence_sequence,
        candidate.evidence_expansion,
        candidate.extension_side,
    )


def _best_bridge_lengths(
    left_support: dict[int, int],
    right_support: dict[int, int],
    evidence_length: int,
    config: _OverlapConfig,
) -> tuple[int, int] | None:
    valid = (
        (left, right)
        for left, right in _bridge_lengths(
            left_support, right_support, evidence_length, config.min_overlap_per_bridge_side
        )
        if left_support[left] + right_support[right] >= config.min_total_framework_overlap
    )
    return max(valid, key=lambda lengths: (sum(lengths), min(lengths), lengths), default=None)


def _boundary_support(
    non_bagged_mask: int, evidence_length: int, left_lengths: Iterable[int], right_lengths: Iterable[int]
) -> tuple[dict[int, int], dict[int, int]]:
    """Count resolved residues within each boundary for one coherent mask."""
    return (
        {length: (non_bagged_mask & ((1 << length) - 1)).bit_count() for length in left_lengths},
        {length: (non_bagged_mask >> (evidence_length - length)).bit_count() for length in right_lengths},
    )


def _bridge_lengths(
    left_support: dict[int, int], right_support: dict[int, int], evidence_length: int, minimum_side: int
) -> Iterator[tuple[int, int]]:
    """Retain all coherent bridges with a nonempty unmatched middle."""
    for left, left_count in left_support.items():
        if left_count >= minimum_side:
            for right, right_count in right_support.items():
                if right_count >= minimum_side and left + right < evidence_length:
                    yield left, right


def _make_candidates(  # noqa: PLR0913
    *,
    peptide: str,
    mode: str,
    evidence_sequence: str,
    evidence_expansion: str,
    bag_expansion_type: str,
    evidence_length: int,
    left_lengths: Iterable[int],
    right_lengths: Iterable[int],
    render_middle: Callable[[int, int], str],
    config: _OverlapConfig,
    non_bagged_mask: int,
) -> tuple[CandidateMatch, ...]:
    left_support, right_support = _boundary_support(non_bagged_mask, evidence_length, left_lengths, right_lengths)
    bridge = _best_bridge_lengths(left_support, right_support, evidence_length, config)
    if bridge is not None:
        left_length, right_length = bridge
        return (
            CandidateMatch(
                peptide=peptide,
                mode=mode,
                evidence_class="cdr_bridge",
                extension_side="",
                evidence_sequence=evidence_sequence,
                evidence_expansion=evidence_expansion,
                bag_expansion_type=bag_expansion_type,
                evidence_length=evidence_length,
                left_overlap_length=left_length,
                right_overlap_length=right_length,
                unmatched_middle_evidence=render_middle(left_length, evidence_length - right_length),
                left_non_bagged_support=left_support[left_length],
                right_non_bagged_support=right_support[right_length],
            ),
        )

    candidates: list[CandidateMatch] = []
    left_extension = max(
        (
            length
            for length, count in left_support.items()
            if count >= config.min_total_framework_overlap and length < evidence_length
        ),
        default=None,
    )
    if left_extension is not None:
        candidates.append(
            CandidateMatch(
                peptide=peptide,
                mode=mode,
                evidence_class="single_flank_extension",
                extension_side="left",
                evidence_sequence=evidence_sequence,
                evidence_expansion=evidence_expansion,
                bag_expansion_type=bag_expansion_type,
                evidence_length=evidence_length,
                left_overlap_length=left_extension,
                right_overlap_length=0,
                unmatched_middle_evidence=render_middle(left_extension, evidence_length),
                left_non_bagged_support=left_support[left_extension],
                right_non_bagged_support=0,
            )
        )
    right_extension = max(
        (
            length
            for length, count in right_support.items()
            if count >= config.min_total_framework_overlap and length < evidence_length
        ),
        default=None,
    )
    if right_extension is not None:
        candidates.append(
            CandidateMatch(
                peptide=peptide,
                mode=mode,
                evidence_class="single_flank_extension",
                extension_side="right",
                evidence_sequence=evidence_sequence,
                evidence_expansion=evidence_expansion,
                bag_expansion_type=bag_expansion_type,
                evidence_length=evidence_length,
                left_overlap_length=0,
                right_overlap_length=right_extension,
                unmatched_middle_evidence=render_middle(0, evidence_length - right_extension),
                left_non_bagged_support=0,
                right_non_bagged_support=right_support[right_extension],
            )
        )
    return tuple(candidates)


def _select_row_candidates(candidates: Iterable[CandidateMatch]) -> tuple[CandidateMatch, ...]:
    candidates = tuple(candidates)
    bridged = {
        (candidate.peptide, candidate.mode) for candidate in candidates if candidate.evidence_class == "cdr_bridge"
    }
    selected: dict[tuple[str, str, str, str], CandidateMatch] = {}
    for candidate in candidates:
        if (
            candidate.evidence_class == "single_flank_extension"
            and (
                candidate.peptide,
                candidate.mode,
            )
            in bridged
        ):
            continue
        key = (candidate.peptide, candidate.mode, candidate.evidence_class, candidate.extension_side)
        previous = selected.get(key)
        if previous is None or _candidate_rank(candidate) > _candidate_rank(previous):
            selected[key] = candidate
    return tuple(selected[key] for key in sorted(selected))


def _donor_sort_key(donor: str) -> int:
    match = re.fullmatch(r"Ind([1-9][0-9]*)", donor)
    if match is None:
        raise ValueError(f"invalid donor label in framework pair table: {donor!r}")
    return int(match.group(1))


def _match_group_key(candidate: CandidateMatch, pair: FrameworkPair) -> tuple[str, ...]:
    return (
        candidate.peptide,
        candidate.mode,
        candidate.evidence_class,
        candidate.extension_side,
        pair.locus,
        pair.cdr,
        pair.source_kind,
    )


def _candidate_primary_rank(candidate: CandidateMatch) -> tuple[int, int, int]:
    return (
        candidate.total_overlap,
        -candidate.unmatched_middle_length,
        min(candidate.left_overlap_length, candidate.right_overlap_length),
    )


def _example_rank(candidate: CandidateMatch, pair: FrameworkPair) -> tuple:
    return (
        pair.read_count,
        len(pair.donors),
        candidate.evidence_sequence,
        candidate.evidence_expansion,
        pair.left_sequence,
        pair.right_sequence,
        -pair.row_order,
    )


def _freeze_matches(grouped: dict[tuple[str, ...], _MatchAccumulator]) -> tuple[DetailedMatch, ...]:
    return tuple(
        DetailedMatch(
            candidate=aggregate.candidate,
            pair=aggregate.pair,
            matching_framework_pairs=aggregate.matching_framework_pairs,
            framework_pair_read_count=aggregate.framework_pair_read_count,
            framework_pair_donors=tuple(sorted(aggregate.framework_pair_donors, key=_donor_sort_key)),
            framework_ncbi_accessions=tuple(sorted(aggregate.framework_ncbi_accessions)),
            framework_ncbi_domain_ids=tuple(sorted(aggregate.framework_ncbi_domain_ids)),
            framework_ncbi_sequence_ids=tuple(sorted(aggregate.framework_ncbi_sequence_ids)),
        )
        for _key, aggregate in sorted(grouped.items())
    )


def _ordered_boundaries(
    config: _OverlapConfig,
    ordered_index: OrderedBoundaryIndex,
    left: str,
    right_reversed: str,
    *,
    candidate_indexes: tuple[int, ...] | None = None,
) -> Iterator[tuple[OrderedVariant, tuple[int, ...], tuple[int, ...]]]:
    """Discover ordered alternatives before threshold-dependent winner selection."""
    minimum_boundary_length = min(config.min_total_framework_overlap, config.min_overlap_per_bridge_side)
    ordered_left = _ordered_candidate_ids(
        left, ordered_index.left_trie, ordered_index, candidate_indexes=candidate_indexes
    )
    ordered_right = _ordered_candidate_ids(
        right_reversed, ordered_index.right_trie, ordered_index, candidate_indexes=candidate_indexes, reverse=True
    )
    left_weak = tuple(
        (length, left[-length:])
        for length in range(minimum_boundary_length, min(ordered_index.seed_length, len(left) + 1))
    )
    right_weak = tuple(
        (length, right_reversed[-length:][::-1])
        for length in range(minimum_boundary_length, min(ordered_index.seed_length, len(right_reversed) + 1))
    )
    for variant_index in sorted(ordered_left.keys() | ordered_right.keys()):
        variant = ordered_index.variants[variant_index]
        left_lengths = tuple(ordered_left.get(variant_index, ())) + tuple(
            length for length, boundary in left_weak if variant.sequence.startswith(boundary)
        )
        right_lengths = tuple(ordered_right.get(variant_index, ())) + tuple(
            length for length, boundary in right_weak if variant.sequence.endswith(boundary)
        )
        if not _can_support_boundary(max(left_lengths, default=0), max(right_lengths, default=0), config):
            continue
        yield variant, left_lengths, right_lengths


def _ordered_row_candidates(
    config: _OverlapConfig,
    ordered_index: OrderedBoundaryIndex,
    left: str,
    right_reversed: str,
) -> list[CandidateMatch]:
    row_candidates: list[CandidateMatch] = []
    for variant, left_lengths, right_lengths in _ordered_boundaries(config, ordered_index, left, right_reversed):
        row_candidates.extend(
            _make_candidates(
                peptide=variant.peptide,
                mode="mass_equivalent",
                evidence_sequence=variant.sequence,
                evidence_expansion=variant.sequence,
                bag_expansion_type="",
                evidence_length=len(variant.sequence),
                left_lengths=left_lengths,
                right_lengths=right_lengths,
                render_middle=lambda start, end, sequence=variant.sequence: sequence[start:end],
                config=config,
                non_bagged_mask=variant.non_bagged_mask,
            )
        )
    return row_candidates


def _bag_boundaries(
    bag_index: BagBoundaryIndex,
    left: tuple[str, tuple[tuple[int, tuple[int, ...]], ...]],
    right: tuple[str, tuple[tuple[int, tuple[int, ...]], ...]],
) -> Iterator[tuple[BagVariant, tuple[int, ...], tuple[int, ...]]]:
    """Discover whole-bag boundaries while retaining separate source masks."""
    bag_left, bag_right = dict(left[1]), dict(right[1])
    for variant_index in sorted(bag_left.keys() | bag_right.keys()):
        variant = bag_index.variants[variant_index]
        weak_lengths = []
        for elements, fragment in ((variant.elements, left[0]), (variant.reversed_elements, right[0])):
            weak_lengths.append(
                tuple(
                    length
                    for length in range(1, min(len(fragment), bag_index.seed_length - 1) + 1)
                    if _bag_prefix_matches(elements, fragment[-length:], length)
                )
            )
        yield (
            variant,
            (*weak_lengths[0], *bag_left.get(variant_index, ())),
            (*weak_lengths[1], *bag_right.get(variant_index, ())),
        )


def _bag_row_candidates(
    config: _OverlapConfig,
    bag_index: BagBoundaryIndex,
    left: tuple[str, tuple[tuple[int, tuple[int, ...]], ...]],
    right: tuple[str, tuple[tuple[int, tuple[int, ...]], ...]],
) -> list[CandidateMatch]:
    candidates: list[CandidateMatch] = []
    for variant, left_lengths, right_lengths in _bag_boundaries(bag_index, left, right):
        candidates.extend(
            _make_candidates(
                peptide=variant.peptide,
                mode="anchor_bag",
                evidence_sequence=variant.pattern,
                evidence_expansion=variant.expansion,
                bag_expansion_type=variant.expansion_type,
                evidence_length=variant.length,
                left_lengths=left_lengths,
                right_lengths=right_lengths,
                render_middle=lambda start, end, elements=variant.elements: _render_bag(elements, start, end),
                config=config,
                non_bagged_mask=variant.non_bagged_mask,
            )
        )
    return candidates


def _ordered_boundary_signature(fragment: str, trie: ahocorasick.Automaton, minimum: int, maximum: int) -> str:
    for start in range(max(0, len(fragment) - maximum), len(fragment) - minimum + 1):
        suffix = fragment[start:]
        if trie.match(suffix):
            return suffix
    return ""


def _bag_boundary_signature(
    fragment: str, index: BagBoundaryIndex, *, reverse: bool
) -> tuple[str, tuple[tuple[int, tuple[int, ...]], ...]]:
    matched = _merge_boundary_lengths(
        _anchor_boundary_lengths(
            fragment,
            index.right_automaton if reverse else index.left_automaton,
            index.right_anchor_associations if reverse else index.left_anchor_associations,
            index.variants,
            reverse_evidence=reverse,
        ),
        _counter_boundary_lengths(
            fragment,
            index.right_counter_lengths if reverse else index.left_counter_lengths,
            index.right_counter_associations if reverse else index.left_counter_associations,
            index.variants,
            reverse_evidence=reverse,
        ),
    )
    return fragment[-(index.seed_length - 1) :] if index.seed_length > 1 else "", tuple(sorted(matched.items()))


def _pair_example_rank(pair: FrameworkPair) -> tuple:
    return pair.read_count, len(pair.donors), pair.left_sequence, pair.right_sequence, -pair.row_order


def _add_framework_support(groups: dict, key: tuple, pair: FrameworkPair) -> None:
    supports = groups.setdefault(key, {})
    context = pair.locus, pair.cdr, pair.source_kind
    support = supports.get(context)
    if support is None:
        support = supports[context] = _FrameworkSupport(pair)
    support.pairs += 1
    support.reads += pair.read_count
    support.donors.update(pair.donors)
    support.accessions.update(pair.source_accessions)
    support.domain_ids.update(pair.source_domain_ids)
    support.sequence_ids.update(pair.source_sequence_ids)
    if _pair_example_rank(pair) > _pair_example_rank(support.pair):
        support.pair = pair


def _can_support_boundary(left: int, right: int, config: _OverlapConfig) -> bool:
    return max(left, right) >= config.min_total_framework_overlap or (
        min(left, right) >= config.min_overlap_per_bridge_side and left + right >= config.min_total_framework_overlap
    )


@contextmanager
def _preparation_pool(workers: int) -> Iterator[ProcessPoolExecutor | None]:
    if workers == 1:
        yield None
        return
    gc.collect()
    gc.freeze()
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
            yield pool
    finally:
        gc.unfreeze()


def _preparation_execution(execution: dict, config: _OverlapConfig, phase: str, units: str) -> None:
    execution.update(
        workers_requested=config.workers,
        start_method="serial" if config.workers == 1 else "fork",
        phase=phase,
        units=units,
        units_completed=0,
        chunks_completed=0,
        peak_pending_chunks=0,
        max_pending_chunks=2 * config.workers,
        worker_chunk_counts={},
    )
    logger.info("{} preparation started: {} requested workers", phase, config.workers)


def _bounded_preparation_results(
    pool: ProcessPoolExecutor | None, function: Callable, chunks: Iterator, execution: dict
) -> Iterator:
    last_log = monotonic()
    while batch := list(islice(chunks, execution["max_pending_chunks"])):
        if pool is not None:
            execution["peak_pending_chunks"] = max(execution["peak_pending_chunks"], len(batch))
        results = map(function, batch) if pool is None else pool.map(function, batch, chunksize=1)
        for pid, count, result in results:
            counts = execution["worker_chunk_counts"]
            counts[str(pid)] = counts.get(str(pid), 0) + 1
            execution["units_completed"] += count
            execution["chunks_completed"] += 1
            now = monotonic()
            if now - last_log >= 60:
                logger.info(
                    "{} preparation: {:,} {}, {:,} chunks, {} processes",
                    execution["phase"],
                    execution["units_completed"],
                    execution["units"],
                    execution["chunks_completed"],
                    len(counts),
                )
                last_log = now
            yield result


def _finish_preparation(execution: dict, started: float) -> None:
    execution["worker_pids"] = sorted(map(int, execution["worker_chunk_counts"]))
    execution["processes_used"] = len(execution["worker_pids"])
    logger.info(
        "{} preparation complete: {:,} {}, {:,} chunks, {} processes in {:.1f}s",
        execution["phase"],
        execution["units_completed"],
        execution["units"],
        execution["chunks_completed"],
        execution["processes_used"],
        monotonic() - started,
    )


class _FrameworkPreparationState:
    """Native query indexes inherited once; workers receive only bounded new fragments."""

    inputs: tuple[_OverlapConfig, OrderedBoundaryIndex, BagBoundaryIndex] | None = None


def _prepare_framework_fragments(fragments: tuple[tuple[bool, str], ...]) -> tuple:
    assert _FrameworkPreparationState.inputs is not None
    config, ordered, bags = _FrameworkPreparationState.inputs
    signatures = tuple(
        _framework_boundary_signature(fragment, config, ordered, bags, reverse=reverse)
        for reverse, fragment in fragments
    )
    return os.getpid(), len(fragments), signatures


def _framework_boundary_signature(
    fragment: str, config: _OverlapConfig, ordered: OrderedBoundaryIndex, bags: BagBoundaryIndex, *, reverse: bool
) -> tuple:
    """Clip a complete oriented framework only after its sequence is fixed."""
    minimum = min(config.min_total_framework_overlap, config.min_overlap_per_bridge_side)
    return (
        _ordered_boundary_signature(
            fragment, ordered.right_trie if reverse else ordered.left_trie, minimum, ordered.max_evidence_length
        ),
        _bag_boundary_signature(fragment, bags, reverse=reverse),
    )


def _framework_pair_signature(left: tuple, right: tuple, config: _OverlapConfig) -> tuple | None:
    """Group only boundary information that could meet the lowest support threshold."""
    (ordered_left, bag_left), (ordered_right, bag_right) = left, right
    ordered_possible = _can_support_boundary(len(ordered_left), len(ordered_right), config)
    left_length = max((max(lengths) for _, lengths in bag_left[1]), default=len(bag_left[0]))
    right_length = max((max(lengths) for _, lengths in bag_right[1]), default=len(bag_right[0]))
    bag_possible = bool(bag_left[1] or bag_right[1]) and _can_support_boundary(left_length, right_length, config)
    if not (ordered_possible or bag_possible):
        return None
    if not ordered_possible:
        ordered_left = ordered_right = ""
    if not bag_possible:
        bag_left = bag_right = ("", ())
    return ordered_left, ordered_right, bag_left, bag_right


def _build_framework_library(
    config: _OverlapConfig, ordered: OrderedBoundaryIndex, bags: BagBoundaryIndex, execution: dict | None = None
) -> tuple[tuple[_FrameworkEntry, ...], PairStats]:
    execution = {} if execution is None else execution
    _preparation_execution(execution, config, "framework library", "boundary signatures")
    execution.update(row_batch_size=2048, fragment_chunk_size=128, peak_buffered_rows=0, rows_completed=0)
    left_cache, right_cache, groups = {}, {}, {}
    sources = [_framework_pairs(config.airr_framework_pairs_path)]
    if config.ncbi_framework_pairs_path is not None:
        sources.append(_ncbi_framework_pairs(config.ncbi_framework_pairs_path))
    pairs = chain.from_iterable(sources)
    rows = airr_rows = 0
    started = last_log = monotonic()
    _FrameworkPreparationState.inputs = config, ordered, bags
    try:
        with _preparation_pool(config.workers) as pool:
            while row_batch := list(islice(pairs, execution["row_batch_size"])):
                execution["peak_buffered_rows"] = max(execution["peak_buffered_rows"], len(row_batch))
                boundaries = [
                    (
                        normalize_peptide_sequence(pair.left_sequence),
                        normalize_peptide_sequence(pair.right_sequence)[::-1],
                    )
                    for pair in row_batch
                ]
                # Each orientation/sequence is computed once across AIRR and NCBI, including duplicate rows.
                pending = dict.fromkeys(
                    (reverse, fragment)
                    for left, right in boundaries
                    for reverse, fragment, cache in ((False, left, left_cache), (True, right, right_cache))
                    if fragment not in cache
                )
                chunk_size = min(
                    execution["fragment_chunk_size"], max(1, math.ceil(len(pending) / (config.workers * 4)))
                )
                fragments = iter(pending)
                chunks = []
                while chunk := tuple(islice(fragments, chunk_size)):
                    chunks.append(chunk)
                # Only one bounded row batch is staged; the executor has at most 2*workers tasks pending.
                signatures = _bounded_preparation_results(pool, _prepare_framework_fragments, iter(chunks), execution)
                for chunk, results in zip(chunks, signatures, strict=True):
                    for (reverse, fragment), signature in zip(chunk, results, strict=True):
                        (right_cache if reverse else left_cache)[fragment] = signature
                for pair, (left, right) in zip(row_batch, boundaries, strict=True):
                    rows += 1
                    airr_rows += pair.source_kind == "airr"
                    signature = _framework_pair_signature(left_cache[left], right_cache[right], config)
                    if signature is not None:
                        _add_framework_support(groups, signature, pair)
                execution["rows_completed"] = rows
                now = monotonic()
                if now - last_log >= 60:
                    logger.info(
                        "library construction: {:,} rows, {:,} boundary patterns, {:,} distinct signatures, {:.1f}s",
                        rows,
                        len(groups),
                        len(left_cache) + len(right_cache),
                        now - started,
                    )
                    last_log = now
    finally:
        _FrameworkPreparationState.inputs = None
    if airr_rows == 0:
        raise ValueError(f"AIRR framework pair table contains no rows: {config.airr_framework_pairs_path}")
    execution.update(
        left_fragments_completed=len(left_cache),
        right_fragments_completed=len(right_cache),
        signatures_completed=len(left_cache) + len(right_cache),
        boundary_groups=len(groups),
    )
    _finish_preparation(execution, started)
    return (
        tuple(
            _FrameworkEntry(key[0], key[1], key[2], key[3], tuple(supports.values()))
            for key, supports in groups.items()
        ),
        PairStats(rows, rows),
    )


class _QueryPreparationState:
    """Evidence and coherent support masks inherited once, never copied into tasks."""

    inputs: tuple[_OverlapConfig, dict, tuple[str, ...], dict, int] | None = None


def _prepare_query_chunk(bounds: tuple[int, int]) -> tuple:
    assert _QueryPreparationState.inputs is not None
    config, evidence, peptides, support, seed_length = _QueryPreparationState.inputs
    start, stop = bounds
    group = peptides[start:stop]
    ordered = tuple(
        variant
        for variant in _mass_variants(group, evidence, support)
        if len(variant.sequence) > config.min_total_framework_overlap
        and variant.non_bagged_mask.bit_count() >= config.min_total_framework_overlap
    )
    bags = _bag_variants(group, evidence, config.min_total_framework_overlap, support)
    associations = _bag_index_associations(bags, seed_length)
    return os.getpid(), stop - start, (ordered, bags, associations)


def _build_query_indexes(
    config: _OverlapConfig,
    evidence: dict[str, PeptideMappingEvidence],
    peptides: tuple[str, ...],
    support: dict,
    execution: dict | None = None,
) -> tuple[OrderedBoundaryIndex, BagBoundaryIndex]:
    execution = {} if execution is None else execution
    _preparation_execution(execution, config, "query indexes", "peptides")
    seed_length = max(config.min_overlap_per_bridge_side, math.ceil(config.min_total_framework_overlap / 2))
    bag_seed_length = min(seed_length, config.min_total_framework_overlap)
    chunk_size = min(32, max(1, math.ceil(len(peptides) / (config.workers * 4))))
    execution.update(chunk_size=chunk_size, native_writer_pid=os.getpid())
    chunks = iter((start, min(start + chunk_size, len(peptides))) for start in range(0, len(peptides), chunk_size))
    bag_variants = []
    associations = ({}, {}, {}, {})
    started = monotonic()

    def prepared_variants(pool: ProcessPoolExecutor | None) -> Iterator[OrderedVariant]:
        for ordered, bags, prepared in _bounded_preparation_results(pool, _prepare_query_chunk, chunks, execution):
            offset = len(bag_variants)
            bag_variants.extend(bags)
            for destination, source in zip(associations[:2], prepared[:2], strict=True):
                for seed, prefixes in source.items():
                    merged = destination.setdefault(seed, {})
                    for identity, indexes in prefixes.items():
                        merged.setdefault(identity, []).extend(index + offset for index in indexes)
            for destination, source in zip(associations[2:], prepared[2:], strict=True):
                for signature, indexes in source.items():
                    destination.setdefault(signature, set()).update(index + offset for index in indexes)
            yield from ordered

    _QueryPreparationState.inputs = config, evidence, peptides, support, bag_seed_length
    try:
        with _preparation_pool(config.workers) as pool:
            # The parent alone assigns global IDs and inserts native trie words, in original peptide order.
            ordered_index = _build_ordered_index(prepared_variants(pool), seed_length)
    finally:
        _QueryPreparationState.inputs = None
    bag_index = _build_bag_index(tuple(bag_variants), bag_seed_length, associations)
    execution.update(
        peptides_completed=len(peptides),
        ordered_variants=len(ordered_index.variants),
        bag_variants=len(bag_index.variants),
        bag_associations=bag_index.entries,
    )
    _finish_preparation(execution, started)
    return ordered_index, bag_index


class _MatchWorkerState:
    """Inputs inherited once through fork, never submitted with individual ranges."""

    inputs: tuple[tuple[_FrameworkEntry, ...], _OverlapConfig, OrderedBoundaryIndex, BagBoundaryIndex] | None = None


def _match_library_range(  # noqa: PLR0913
    library: tuple[_FrameworkEntry, ...],
    config: _OverlapConfig,
    ordered: OrderedBoundaryIndex,
    bags: BagBoundaryIndex,
    start: int,
    stop: int,
) -> Iterator[tuple[int, tuple[CandidateMatch, ...]]]:
    for index in range(start, stop):
        entry = library[index]
        candidates = _ordered_row_candidates(config, ordered, entry.ordered_left, entry.ordered_right)
        candidates.extend(_bag_row_candidates(config, bags, entry.bag_left, entry.bag_right))
        selected = _select_row_candidates(candidates)
        if selected:
            yield index, selected


def _match_library_chunk(bounds: tuple[int, int]) -> tuple[int, tuple[tuple[int, tuple[CandidateMatch, ...]], ...]]:
    assert _MatchWorkerState.inputs is not None
    return os.getpid(), tuple(_match_library_range(*_MatchWorkerState.inputs, *bounds))


def _match_library(
    library: tuple[_FrameworkEntry, ...],
    config: _OverlapConfig,
    ordered: OrderedBoundaryIndex,
    bags: BagBoundaryIndex,
    execution: dict,
) -> Iterator[tuple[int, tuple[CandidateMatch, ...]]]:
    started = last_log = monotonic()
    chunk_size = 128
    chunks = iter((start, min(start + chunk_size, len(library))) for start in range(0, len(library), chunk_size))
    pids = set()
    execution.update(
        workers_requested=config.workers,
        start_method="serial" if config.workers == 1 or not library else "fork",
        chunk_size=chunk_size,
        chunks_completed=0,
        entries_completed=0,
        peak_pending_chunks=0,
        worker_pids=[],
    )
    logger.info("library matching started: {:,} boundary patterns, {} requested workers", len(library), config.workers)

    def record_chunk(stop: int, pid: int) -> None:
        nonlocal last_log
        pids.add(pid)
        execution["chunks_completed"] += 1
        execution["entries_completed"] = stop
        now = monotonic()
        if now - last_log >= 60:
            logger.info(
                "library matching: {:,}/{:,} boundary patterns, {} processes, {:.1f}s elapsed",
                stop,
                len(library),
                len(pids),
                now - started,
            )
            last_log = now

    if config.workers == 1:
        for start, stop in chunks:
            yield from _match_library_range(library, config, ordered, bags, start, stop)
            record_chunk(stop, os.getpid())
    elif library:
        _MatchWorkerState.inputs = library, config, ordered, bags
        gc.collect()
        gc.freeze()
        try:
            with ProcessPoolExecutor(
                max_workers=config.workers, mp_context=multiprocessing.get_context("fork")
            ) as pool:
                while batch := list(islice(chunks, config.workers * 2)):
                    execution["peak_pending_chunks"] = max(execution["peak_pending_chunks"], len(batch))
                    for (_, stop), (pid, selected) in zip(
                        batch, pool.map(_match_library_chunk, batch, chunksize=1), strict=True
                    ):
                        yield from selected
                        record_chunk(stop, pid)
        finally:
            _MatchWorkerState.inputs = None
            gc.unfreeze()
    execution["worker_pids"] = sorted(pids)
    execution["processes_used"] = len(pids)
    logger.info(
        "library matching complete: {:,} boundary patterns, {:,} chunks, {} processes in {:.1f}s",
        len(library),
        execution["chunks_completed"],
        len(pids),
        monotonic() - started,
    )


def _attach_support(
    matched: Iterable[tuple[_FrameworkEntry, tuple[CandidateMatch, ...]]],
) -> tuple[DetailedMatch, ...]:
    grouped: dict[tuple[str, ...], _MatchAccumulator] = {}
    for entry, candidates in matched:
        for candidate in candidates:
            matches = tuple(
                DetailedMatch(
                    candidate,
                    support.pair,
                    support.pairs,
                    support.reads,
                    tuple(sorted(support.donors, key=_donor_sort_key)),
                    tuple(sorted(support.accessions)),
                    tuple(sorted(support.domain_ids)),
                    tuple(sorted(support.sequence_ids)),
                )
                for support in entry.supports
            )
            _merge_row_matches(grouped, matches)
    return _freeze_matches(grouped)


def _merge_row_matches(grouped: dict[tuple[str, ...], _MatchAccumulator], matches: tuple[DetailedMatch, ...]) -> None:
    for match in matches:
        candidate, pair = match.candidate, match.pair
        key = _match_group_key(candidate, pair)
        rank = _candidate_primary_rank(candidate)
        current = grouped.get(key)
        if current is None or rank > current.primary_rank:
            grouped[key] = _MatchAccumulator(
                candidate,
                pair,
                rank,
                match.matching_framework_pairs,
                match.framework_pair_read_count,
                set(match.framework_pair_donors),
                set(match.framework_ncbi_accessions),
                set(match.framework_ncbi_domain_ids),
                set(match.framework_ncbi_sequence_ids),
            )
        elif rank == current.primary_rank:
            current.matching_framework_pairs += match.matching_framework_pairs
            current.framework_pair_read_count += match.framework_pair_read_count
            current.framework_pair_donors.update(match.framework_pair_donors)
            current.framework_ncbi_accessions.update(match.framework_ncbi_accessions)
            current.framework_ncbi_domain_ids.update(match.framework_ncbi_domain_ids)
            current.framework_ncbi_sequence_ids.update(match.framework_ncbi_sequence_ids)
            if _example_rank(candidate, pair) > _example_rank(current.candidate, current.pair):
                current.candidate, current.pair = candidate, pair


def _match_sort_key(match: DetailedMatch) -> tuple[object, ...]:
    candidate = match.candidate
    pair = match.pair
    return (
        candidate.peptide,
        candidate.mode,
        candidate.evidence_class,
        candidate.extension_side,
        pair.locus,
        pair.cdr,
        pair.left_framework_region,
        pair.left_sequence,
        pair.right_framework_region,
        pair.right_sequence,
        -candidate.total_overlap,
        candidate.evidence_sequence,
        candidate.evidence_expansion,
    )


def _match_frame(matches: tuple[DetailedMatch, ...]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for match in sorted(matches, key=_match_sort_key):
        candidate = match.candidate
        pair = match.pair
        left_length = candidate.left_overlap_length
        right_length = candidate.right_overlap_length
        evidence_length = candidate.evidence_length
        rows.append(
            {
                "peptide": candidate.peptide,
                "match_mode": candidate.mode,
                "evidence_class": candidate.evidence_class,
                "extension_side": candidate.extension_side,
                "locus": pair.locus,
                "cdr": pair.cdr,
                "left_framework_region": pair.left_framework_region,
                "left_sequence_aa": pair.left_sequence,
                "right_framework_region": pair.right_framework_region,
                "right_sequence_aa": pair.right_sequence,
                "left_overlap_length": left_length,
                "right_overlap_length": right_length,
                "total_framework_overlap": candidate.total_overlap,
                "left_non_bagged_support": candidate.left_non_bagged_support,
                "right_non_bagged_support": candidate.right_non_bagged_support,
                "total_non_bagged_support": candidate.total_non_bagged_support,
                "unmatched_middle_length": candidate.unmatched_middle_length,
                "evidence_sequence": candidate.evidence_sequence,
                "evidence_expansion": candidate.evidence_expansion,
                "bag_expansion_type": candidate.bag_expansion_type,
                "evidence_length": evidence_length,
                "left_evidence_start": 0 if left_length else -1,
                "left_evidence_end": left_length or -1,
                "right_evidence_start": evidence_length - right_length if right_length else -1,
                "right_evidence_end": evidence_length if right_length else -1,
                "left_framework_start": len(pair.left_sequence) - left_length if left_length else -1,
                "left_framework_end": len(pair.left_sequence) if left_length else -1,
                "right_framework_start": 0 if right_length else -1,
                "right_framework_end": right_length or -1,
                "left_overlap_sequence": pair.left_sequence[-left_length:] if left_length else "",
                "left_overlap_normalized": normalize_peptide_sequence(pair.left_sequence[-left_length:])
                if left_length
                else "",
                "right_overlap_sequence": pair.right_sequence[:right_length] if right_length else "",
                "right_overlap_normalized": normalize_peptide_sequence(pair.right_sequence[:right_length])
                if right_length
                else "",
                "unmatched_middle_evidence": candidate.unmatched_middle_evidence,
                "matching_framework_pairs": match.matching_framework_pairs,
                "framework_pair_read_count": match.framework_pair_read_count,
                "framework_pair_donor_count": len(match.framework_pair_donors),
                "framework_pair_donors": ";".join(match.framework_pair_donors),
                "framework_source": pair.source_kind,
                "framework_ncbi_accessions": json.dumps(match.framework_ncbi_accessions),
                "framework_ncbi_domain_ids": json.dumps(match.framework_ncbi_domain_ids),
                "framework_ncbi_sequence_ids": json.dumps(match.framework_ncbi_sequence_ids),
            }
        )
    return pd.DataFrame(rows, columns=MATCH_COLUMNS)


def _summary_frame(input_frame: pd.DataFrame, peptide_column: str, matches: pd.DataFrame) -> pd.DataFrame:
    summaries: dict[str, dict[str, object]] = {}
    for peptide, group in matches.groupby("peptide", sort=False):
        bridge_count = int((group["evidence_class"] == "cdr_bridge").sum())
        extension_count = int((group["evidence_class"] == "single_flank_extension").sum())
        summaries[str(peptide)] = {
            "inferred_airr_framework_match": True,
            "inferred_airr_match_groups": len(group),
            "inferred_airr_cdr_bridge_match": bridge_count > 0,
            "inferred_airr_cdr_bridge_match_groups": bridge_count,
            "inferred_airr_single_flank_extension_match": extension_count > 0,
            "inferred_airr_single_flank_extension_match_groups": extension_count,
            "inferred_airr_match_modes": ";".join(sorted(group["match_mode"].unique())),
            "inferred_airr_max_total_framework_overlap": int(group["total_framework_overlap"].max()),
            "inferred_airr_loci": ";".join(sorted(group["locus"].unique())),
            "inferred_airr_cdrs": ";".join(sorted(group["cdr"].unique())),
            "inferred_airr_framework_pair_reads_max": int(group["framework_pair_read_count"].max()),
            "inferred_airr_framework_pair_donor_count_max": int(group["framework_pair_donor_count"].max()),
            "inferred_framework_sources": ";".join(sorted(group["framework_source"].unique())),
        }
    columns = (
        "inferred_airr_framework_match",
        "inferred_airr_match_groups",
        "inferred_airr_cdr_bridge_match",
        "inferred_airr_cdr_bridge_match_groups",
        "inferred_airr_single_flank_extension_match",
        "inferred_airr_single_flank_extension_match_groups",
        "inferred_airr_match_modes",
        "inferred_airr_max_total_framework_overlap",
        "inferred_airr_loci",
        "inferred_airr_cdrs",
        "inferred_airr_framework_pair_reads_max",
        "inferred_airr_framework_pair_donor_count_max",
        "inferred_framework_sources",
    )
    empty = {
        "inferred_airr_framework_match": False,
        "inferred_airr_match_groups": 0,
        "inferred_airr_cdr_bridge_match": False,
        "inferred_airr_cdr_bridge_match_groups": 0,
        "inferred_airr_single_flank_extension_match": False,
        "inferred_airr_single_flank_extension_match_groups": 0,
        "inferred_airr_match_modes": "",
        "inferred_airr_max_total_framework_overlap": 0,
        "inferred_airr_loci": "",
        "inferred_airr_cdrs": "",
        "inferred_airr_framework_pair_reads_max": 0,
        "inferred_airr_framework_pair_donor_count_max": 0,
        "inferred_framework_sources": "",
    }
    rows = [{**row, **summaries.get(str(row[peptide_column]), empty)} for row in input_frame.to_dict("records")]
    return pd.DataFrame(rows, columns=[*input_frame.columns, *columns])


def _validate_config(config: _OverlapConfig) -> None:
    if isinstance(config.workers, bool) or not isinstance(config.workers, int) or config.workers < 1:
        raise ValueError("workers must be positive")
    if (
        isinstance(config.min_total_framework_overlap, bool)
        or not isinstance(config.min_total_framework_overlap, int)
        or config.min_total_framework_overlap < 1
    ):
        raise ValueError("min_total_framework_overlap must be positive")
    if (
        isinstance(config.min_overlap_per_bridge_side, bool)
        or not isinstance(config.min_overlap_per_bridge_side, int)
        or config.min_overlap_per_bridge_side < 1
    ):
        raise ValueError("min_overlap_per_bridge_side must be positive")


def _infer(
    config: _OverlapConfig,
    peptides: tuple[str, ...],
    evidence: dict[str, PeptideMappingEvidence],
) -> _InferenceResult:
    support, support_provenance = framework_support(config.mass_and_bag_evidence_path, evidence, workers=config.workers)
    index_execution = {}
    ordered, bags = _build_query_indexes(config, evidence, peptides, support, index_execution)
    logger.info(
        "indexed {:,} peptides once: {:,} ordered variants, {:,} unique sequences and {:,} bag boundaries",
        len(peptides),
        len(ordered.variants),
        len(ordered.left_trie),
        bags.entries,
    )
    library_execution = {}
    library, stats = _build_framework_library(config, ordered, bags, library_execution)
    preparation_execution = {"indexes": index_execution, "library": library_execution}
    logger.info("matching one library: {:,} boundary patterns from {:,} source rows", len(library), stats.rows)
    matching_execution = {}
    matches = _attach_support(
        (library[index], candidates)
        for index, candidates in _match_library(library, config, ordered, bags, matching_execution)
    )
    return _InferenceResult(
        matches,
        stats,
        ordered.entries,
        len(bags.variants),
        bags.entries,
        len(library),
        support_provenance,
        matching_execution,
        preparation_execution,
    )


def main(  # noqa: PLR0913
    an_hits_path: Path,
    airr_framework_pairs_path: Path,
    output_dir: Path,
    mass_and_bag_evidence_path: Path,
    peptide_column: str = "peptide",
    min_total_framework_overlap: int = 7,
    min_overlap_per_bridge_side: int = 2,
    ncbi_framework_pairs_path: Path | None = None,
    workers: int = 4,
) -> None:
    """Find inferred IG evidence at paired AIRR or annotated NCBI framework boundaries.

    Coordinates in the detailed output are zero-based and half-open. Thresholds count only
    framework residues supported by non-bagged source evidence, including mass equivalents.
    Overlap lengths remain coordinate lengths; cuts never split an unordered bag.
    """
    config = _OverlapConfig(
        an_hits_path=an_hits_path,
        mass_and_bag_evidence_path=mass_and_bag_evidence_path,
        airr_framework_pairs_path=airr_framework_pairs_path,
        output_dir=output_dir,
        peptide_column=peptide_column,
        min_total_framework_overlap=min_total_framework_overlap,
        min_overlap_per_bridge_side=min_overlap_per_bridge_side,
        ncbi_framework_pairs_path=ncbi_framework_pairs_path,
        workers=workers,
    )
    _validate_config(config)
    input_frame, peptides = _read_an_hits(config.an_hits_path, config.peptide_column)
    evidence = read_mapping_evidence(config.mass_and_bag_evidence_path, peptides)
    logger.debug(
        "AN hits={} mass-and-bag evidence={} paired frameworks={}",
        config.an_hits_path,
        config.mass_and_bag_evidence_path,
        config.airr_framework_pairs_path,
    )
    logger.info(
        "framework thresholds: {:,} non-bagged residues total, {:,} non-bagged residues per bridge side",
        config.min_total_framework_overlap,
        config.min_overlap_per_bridge_side,
    )
    execution = _infer(config, peptides, evidence)
    matches = _match_frame(execution.matches)
    summary = _summary_frame(input_frame, config.peptide_column, matches)
    residual = summary.loc[~summary["inferred_airr_framework_match"], [config.peptide_column]]

    config.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "matches": config.output_dir / "03_inferred_airr_framework_matches.tsv",
        "summary": config.output_dir / "03_inferred_airr_framework_summary.tsv",
        "residual": config.output_dir / "03_non_inferred_airr_peptides.tsv",
        "manifest": config.output_dir / "03_inferred_airr_manifest.json",
    }
    write_tsv_atomic(matches, outputs["matches"])
    write_tsv_atomic(summary, outputs["summary"])
    write_tsv_atomic(residual, outputs["residual"])
    bridge_groups = int((matches["evidence_class"] == "cdr_bridge").sum())
    extension_groups = int((matches["evidence_class"] == "single_flank_extension").sum())
    write_json_atomic(
        {
            "schema": 5,
            "stage": "inferred_airr",
            "inputs": [
                str(config.an_hits_path),
                str(config.mass_and_bag_evidence_path),
                str(config.airr_framework_pairs_path),
                *([str(config.ncbi_framework_pairs_path)] if config.ncbi_framework_pairs_path is not None else []),
            ],
            "thresholds": {
                "min_total_framework_overlap": config.min_total_framework_overlap,
                "min_overlap_per_bridge_side": config.min_overlap_per_bridge_side,
                "counting_unit": "framework_residues_derived_from_non_bagged_source_evidence",
                "bag_collapse_adds_support": False,
                "mass_expansion_counting": "Count target residues: ordered N to GG contributes two; unordered [GG] to N contributes zero.",
                "coordinate_overlap_lengths_include_bags": True,
            },
            "support_provenance": execution.support_provenance,
            "preparation": execution.preparation_execution,
            "framework_library": {
                "matching_boundary_patterns": execution.boundary_groups,
                "execution": execution.matching_execution,
                "source_support": "Attached after matching; same-record pairs and best-rank support retained.",
                "sequence_relation": "I/L-equivalent ordered evidence and complete symbolic anchor bags.",
            },
            "peptides": len(peptides),
            "peptides_matched": int(summary["inferred_airr_framework_match"].sum()),
            "match_groups": len(matches),
            "cdr_bridge_match_groups": bridge_groups,
            "single_flank_extension_match_groups": extension_groups,
            "mass_boundary_associations": execution.mass_associations,
            "anchor_bag_variants": execution.bag_variants,
            "anchor_bag_index_associations": execution.bag_associations,
            "framework_pairs": {"rows": execution.pair_stats.rows, "searched": execution.pair_stats.searched},
            "outputs": [str(outputs[name]) for name in ("matches", "summary", "residual")],
        },
        outputs["manifest"],
    )
    logger.success(
        "matched {:,} of {:,} AlphaNovo peptides to {:,} paired-framework evidence groups",
        int(summary["inferred_airr_framework_match"].sum()),
        len(summary),
        len(matches),
    )
