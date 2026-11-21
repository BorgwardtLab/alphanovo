"""Find framework support for peptides that no reference, NCBI or AIRR sequence explains.

Inputs are the cascade's residual peptides with their mapping evidence, meaning mass equivalents
(``alphanovo.utils.mass_equivalent``) and anchor bags (``alphanovo.utils.anchor_bag_matcher``), and
framework pairs: the two framework regions flanking one CDR, read from the same donor AIRR record
or the same annotated NCBI domain.

A peptide matches a pair when its start continues the end of the left framework, its end continues
the start of the right framework, or both. A match on both sides that leaves residues between them
is a CDR bridge; a match on one side is a single-flank extension. Thresholds count only framework
residues that the original prediction resolved in order (its support mask, from
``framework_support``), so bag residues never count and no cut splits a bag.

Steps:

1. Recover the support masks of every ordered variant and anchor-bag query of each peptide.
2. Index ordered variants in prefix tries, and bag variants by anchor seeds and residue composition.
3. Group framework pairs whose ends meet the same peptide boundaries, so each group is matched once.
4. Keep each peptide's best bridge in a group, or otherwise its best extension on each side, then
   keep the best match per locus, CDR and source and sum the pairs, reads and donors of equal matches.

Outputs are ``03_inferred_airr_framework_matches.tsv``, with coordinates, overlaps and support of each
match, and ``03_non_inferred_airr_peptides.tsv``, the peptides without one.
"""

import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import batched, chain, islice
from pathlib import Path
from time import monotonic
from typing import ClassVar, NamedTuple, TextIO

import ahocorasick
import pandas as pd
from loguru import logger

from alphanovo.constants.imgt import PAIR_COLUMNS
from alphanovo.utils.anchor_bag_matcher import element_width, pattern_width, render_pattern, whole_pattern_match
from alphanovo.utils.fasta_mapping import fork_pool
from alphanovo.utils.io import write_tsv_atomic
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.provenance.airr_inputs import donor_sort_key
from experiments.plasma.provenance.framework_support import framework_support
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence, read_mapping_evidence, read_peptides
from experiments.plasma.provenance.sequence_relation import resolved_bag_variants

PEPTIDE_ALPHABET = re.compile(r"^[A-Z]+$")


@dataclass(frozen=True)
class OverlapConfig:
    """Resolved inputs and non-bagged framework-support thresholds."""

    an_hits_path: Path
    mass_and_bag_evidence_path: Path
    airr_framework_pairs_path: Path
    output_dir: Path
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
    """One normalized, ordered mass-equivalent representation of a peptide.

    It exposes the same evidence attributes as :class:`BagVariant`, as a pattern of one anchor.
    """

    peptide: str
    sequence: str
    non_bagged_mask: int
    mode: ClassVar[str] = "mass_equivalent"
    expansion_type: ClassVar[str] = ""

    @property
    def reversed_sequence(self) -> str:
        """Return the opposite boundary orientation."""
        return self.sequence[::-1]

    @property
    def elements(self) -> tuple[str]:
        """Return the sequence as a pattern of one ordered anchor."""
        return (self.sequence,)

    @property
    def length(self) -> int:
        """Return the number of residues."""
        return len(self.sequence)

    @property
    def evidence_sequence(self) -> str:
        """Return the sequence reported as matching evidence."""
        return self.sequence

    @property
    def expansion(self) -> str:
        """Return the sequence, which needs no expansion."""
        return self.sequence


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
    mode: ClassVar[str] = "anchor_bag"

    @property
    def evidence_sequence(self) -> str:
        """Return the recorded anchor-bag pattern reported as matching evidence."""
        return self.pattern


type EvidenceVariant = OrderedVariant | BagVariant
type Boundaries = Iterator[tuple[EvidenceVariant, tuple[int, ...], tuple[int, ...]]]
type BagSignature = tuple[str, tuple[tuple[int, tuple[int, ...]], ...]]
type FragmentSignature = tuple[str, BagSignature]


@dataclass(frozen=True, slots=True)
class _BagBoundary:
    """One symbolic prefix with all original variant links."""

    cut: int
    variant_indexes: tuple[int, ...]


class SideAssociations(NamedTuple):
    """Bag-variant prefixes read from one end, keyed by their longest anchor or by their composition."""

    anchors: dict[tuple[str, int], dict[tuple[int, str], list[int]]]
    counters: dict[tuple[int, tuple[tuple[str, int], ...]], set[int]]


@dataclass(frozen=True, slots=True)
class BagSideIndex:
    """Searchable prefixes of bag variants read from one end."""

    automaton: ahocorasick.Automaton | None
    anchors: dict[tuple[str, int], tuple[_BagBoundary, ...]]
    counters: dict[tuple[int, tuple[tuple[str, int], ...]], tuple[int, ...]]
    counter_lengths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BagBoundaryIndex:
    """Indexed anchors and unordered boundary signatures for searchable bag variants."""

    variants: tuple[BagVariant, ...]
    left: BagSideIndex
    right: BagSideIndex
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
    """One selected candidate with the pairs, reads, donors and NCBI sources that support it."""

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


def _amino_acid_sequence(sequence: str, *, field_name: str) -> str:
    value = sequence.strip().upper()
    if not value or PEPTIDE_ALPHABET.fullmatch(value) is None:
        raise ValueError(f"invalid amino-acid sequence in {field_name}: {sequence!r}")
    return value


def _open_pair_table(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return path.open(encoding="utf-8", newline="")


def framework_pairs(path: Path) -> Iterator[FrameworkPair]:
    """Read donor AIRR framework pairs, rejecting nonpositive read counts and inconsistent donors.

    Parameters
    ----------
    path : Path
        Tab-separated pair table, optionally gzipped, with the IMGT pair columns.

    Returns
    -------
    iterator of FrameworkPair
        Pairs in table order with sorted donors and ``FR`` region names.
    """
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
                left_framework_region=row["left_framework_region"].replace("FWR", "FR"),
                left_sequence=_amino_acid_sequence(row["left_sequence_aa"], field_name="left_sequence_aa"),
                right_framework_region=row["right_framework_region"].replace("FWR", "FR"),
                right_sequence=_amino_acid_sequence(row["right_sequence_aa"], field_name="right_sequence_aa"),
                read_count=read_count,
                donors=donors,
                row_order=row_order,
            )


def ncbi_framework_pairs(path: Path) -> Iterator[FrameworkPair]:
    """Read framework pairs of annotated NCBI antibody domains with their source identifiers.

    Parameters
    ----------
    path : Path
        Tab-separated pair table with JSON lists of accessions, domain IDs and sequence IDs.

    Returns
    -------
    iterator of FrameworkPair
        Pairs in table order, without reads or donors.
    """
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
                left_framework_region=row["left_framework_region"].replace("FWR", "FR"),
                left_sequence=_amino_acid_sequence(row["left_sequence_aa"], field_name="left_sequence_aa"),
                right_framework_region=row["right_framework_region"].replace("FWR", "FR"),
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


def build_ordered_index(prepared_variants: Iterable[OrderedVariant], seed_length: int) -> OrderedBoundaryIndex:
    """Index ordered variants in left and right prefix tries, storing each distinct sequence once.

    Parameters
    ----------
    prepared_variants : iterable of OrderedVariant
        Variants in their global order; later duplicates of a sequence link to its first variant.
    seed_length : int
        Shortest boundary looked up in the tries; shorter boundaries are checked per candidate.

    Returns
    -------
    OrderedBoundaryIndex
        The variants, both tries and the links between duplicate sequences.
    """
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
    boundaries = tuple(
        fragment[start:]
        for start in range(max(0, len(fragment) - index.max_evidence_length + 1), len(fragment) - index.seed_length + 1)
    )
    if candidate_indexes is not None:
        for variant_index in candidate_indexes:
            variant = index.variants[variant_index]
            sequence = variant.reversed_sequence if reverse else variant.sequence
            for boundary in boundaries:
                if sequence.startswith(boundary):
                    candidates[variant_index].append(len(boundary))
        return candidates
    for boundary in boundaries:
        for variant_index in trie.values(boundary, "?", ahocorasick.MATCH_AT_LEAST_PREFIX):
            candidates[variant_index].append(len(boundary))
            for duplicate in index.duplicate_associations.get(variant_index, ()):
                candidates[duplicate].append(len(boundary))
    return candidates


def slice_elements(elements: tuple[str | Counter, ...], start: int, end: int) -> tuple[str | Counter, ...] | None:
    """Return the anchor pieces and whole bags covering residues ``start`` to ``end``.

    Returns ``None`` when the interval would cut an unordered bag.

    Example
    -------
    >>> from collections import Counter
    >>> from experiments.plasma.provenance.framework_matching import slice_elements
    >>> elements = ("AC", Counter("DE"), "FG")
    >>> slice_elements(elements, 1, 5)
    ('C', Counter({'D': 1, 'E': 1}), 'F')
    >>> slice_elements(elements, 0, 3) is None
    True
    """
    parts: list[str | Counter] = []
    offset = 0
    for element in elements:
        if offset >= end:
            break
        element_end = offset + element_width(element)
        overlap_start, overlap_end = max(start, offset), min(end, element_end)
        if overlap_start < overlap_end:
            if isinstance(element, str):
                parts.append(element[overlap_start - offset : overlap_end - offset])
            elif (overlap_start, overlap_end) != (offset, element_end):
                return None
            else:
                parts.append(element)
        offset = element_end
    return tuple(parts)


def render_bag(elements: tuple[str | Counter, ...], start: int, end: int) -> str:
    """Render a residue interval whose endpoints never split an unordered bag."""
    parts = slice_elements(elements, start, end)
    if parts is None:
        raise ValueError("cannot render a partial unordered bag")
    return render_pattern(parts)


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
                length = pattern_width(elements)
                expansion = render_pattern(elements)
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
                            reversed_elements=reverse_elements(elements),
                            length=length,
                            expansion=expansion,
                            non_bagged_mask=mask,
                        )
                    )
    return tuple(variants)


def allowed_prefix_cuts(elements: tuple[str | Counter, ...]) -> Iterator[int]:
    """Yield every prefix length that ends inside an anchor or after a whole bag."""
    offset = 0
    for element in elements:
        length = element_width(element)
        if isinstance(element, str):
            yield from range(offset + 1, offset + length + 1)
        else:
            yield offset + length
        offset += length


def _bag_prefix_matches(elements: tuple[str | Counter, ...], observed: str, length: int) -> bool:
    prefix = slice_elements(elements, 0, length)
    return prefix is not None and whole_pattern_match(prefix, observed)


def reverse_elements(elements: tuple[str | Counter, ...]) -> tuple[str | Counter, ...]:
    """Reverse a pattern, reading anchors backwards and keeping bags whole.

    Example
    -------
    >>> from collections import Counter
    >>> from experiments.plasma.provenance.framework_matching import reverse_elements
    >>> reverse_elements(("AC", Counter("DE"), "FG"))
    ('GF', Counter({'D': 1, 'E': 1}), 'CA')
    """
    return tuple(element[::-1] if isinstance(element, str) else element for element in reversed(elements))


def _bag_seed_signature(
    elements: tuple[str | Counter, ...],
    cut: int,
) -> tuple[str | None, int, tuple[tuple[str, int], ...] | None]:
    """Describe one legal boundary prefix using an ordered anchor or residue multiset."""
    anchors: list[tuple[int, str, int]] = []
    unordered = Counter()
    offset = 0
    for element in slice_elements(elements, 0, cut):
        if isinstance(element, str):
            anchors.append((len(element), element, offset))
        else:
            unordered.update(element)
        offset += element_width(element)
    if anchors:
        _length, anchor, anchor_offset = max(anchors, key=lambda value: (value[0], value[1]))
        return anchor, anchor_offset, None
    return None, -1, tuple(sorted(unordered.items()))


def bag_index_associations(
    variants: tuple[BagVariant, ...], seed_length: int
) -> tuple[SideAssociations, SideAssociations]:
    """Prepare symbolic boundaries of the left and right ends without constructing any native index."""
    sides = (SideAssociations({}, defaultdict(set)), SideAssociations({}, defaultdict(set)))
    for variant_index, variant in enumerate(variants):
        for elements, side in zip((variant.elements, variant.reversed_elements), sides, strict=True):
            effective_seed_length = min(seed_length, variant.length - 1)
            for cut in allowed_prefix_cuts(elements):
                if cut < effective_seed_length or cut >= variant.length:
                    continue
                anchor, anchor_offset, counter_signature = _bag_seed_signature(elements, cut)
                if anchor is not None:
                    prefixes = side.anchors.setdefault((anchor, cut - anchor_offset), {})
                    prefixes.setdefault((cut, render_bag(elements, 0, cut)), []).append(variant_index)
                elif counter_signature is not None:
                    side.counters[(cut, counter_signature)].add(variant_index)
                else:
                    raise RuntimeError("bag boundary seed produced neither an anchor nor a signature")
    return sides


def _build_bag_side(associations: SideAssociations) -> BagSideIndex:
    anchors = {
        seed: tuple(_BagBoundary(cut, tuple(links)) for (cut, _pattern), links in prefixes.items())
        for seed, prefixes in associations.anchors.items()
    }
    counters = {signature: tuple(sorted(indexes)) for signature, indexes in associations.counters.items()}
    return BagSideIndex(
        automaton=_automaton(anchor for anchor, _distance in anchors),
        anchors=anchors,
        counters=counters,
        counter_lengths=tuple(sorted({length for length, _signature in counters})),
    )


def _side_entries(side: BagSideIndex) -> int:
    links = sum(len(boundary.variant_indexes) for boundaries in side.anchors.values() for boundary in boundaries)
    return links + sum(map(len, side.counters.values()))


def build_bag_index(
    variants: tuple[BagVariant, ...], seed_length: int, associations: tuple[SideAssociations, SideAssociations]
) -> BagBoundaryIndex:
    """Build the left and right prefix indexes of the bag variants."""
    left, right = map(_build_bag_side, associations)
    return BagBoundaryIndex(variants, left, right, _side_entries(left) + _side_entries(right), seed_length)


def _anchor_boundary_lengths(
    fragment: str, side: BagSideIndex, variants: tuple[BagVariant, ...], *, reverse_evidence: bool
) -> dict[int, tuple[int, ...]]:
    if side.automaton is None:
        return {}
    lengths: dict[int, set[int]] = defaultdict(set)
    for anchor_end, anchor in side.automaton.iter(fragment):
        anchor_start = anchor_end - len(anchor) + 1
        distance_to_boundary = len(fragment) - anchor_start
        for boundary in side.anchors.get((anchor, distance_to_boundary), ()):
            variant = variants[boundary.variant_indexes[0]]
            cut = boundary.cut
            elements = variant.reversed_elements if reverse_evidence else variant.elements
            if cut <= len(fragment) and _bag_prefix_matches(elements, fragment[-cut:], cut):
                for variant_index in boundary.variant_indexes:
                    lengths[variant_index].add(cut)
    return {variant_index: tuple(sorted(values)) for variant_index, values in lengths.items()}


def _counter_boundary_lengths(
    fragment: str, side: BagSideIndex, variants: tuple[BagVariant, ...], *, reverse_evidence: bool
) -> dict[int, tuple[int, ...]]:
    matched: dict[int, set[int]] = defaultdict(set)
    for length in side.counter_lengths:
        if length > len(fragment):
            continue
        signature = tuple(sorted(Counter(fragment[-length:]).items()))
        for variant_index in side.counters.get((length, signature), ()):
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
    config: OverlapConfig,
) -> tuple[int, int] | None:
    valid = (
        (left, right)
        for left, right in bridge_lengths(
            left_support, right_support, evidence_length, config.min_overlap_per_bridge_side
        )
        if left_support[left] + right_support[right] >= config.min_total_framework_overlap
    )
    return max(valid, key=lambda lengths: (sum(lengths), min(lengths), lengths), default=None)


def boundary_support(
    non_bagged_mask: int, evidence_length: int, left_lengths: Iterable[int], right_lengths: Iterable[int]
) -> tuple[dict[int, int], dict[int, int]]:
    """Count resolved residues within each boundary for one coherent mask."""
    return (
        {length: (non_bagged_mask & ((1 << length) - 1)).bit_count() for length in left_lengths},
        {length: (non_bagged_mask >> (evidence_length - length)).bit_count() for length in right_lengths},
    )


def bridge_lengths(
    left_support: dict[int, int], right_support: dict[int, int], evidence_length: int, minimum_side: int
) -> Iterator[tuple[int, int]]:
    """Retain all coherent bridges with a nonempty unmatched middle."""
    for left, left_count in left_support.items():
        if left_count >= minimum_side:
            for right, right_count in right_support.items():
                if right_count >= minimum_side and left + right < evidence_length:
                    yield left, right


def _make_candidates(
    variant: EvidenceVariant, left_lengths: Iterable[int], right_lengths: Iterable[int], config: OverlapConfig
) -> tuple[CandidateMatch, ...]:
    """Keep the best bridge of one variant, or otherwise its best extension on each side."""
    evidence_length = variant.length
    left_support, right_support = boundary_support(
        variant.non_bagged_mask, evidence_length, left_lengths, right_lengths
    )
    bridge = _best_bridge_lengths(left_support, right_support, evidence_length, config)

    def candidate(left: int, right: int, side: str) -> CandidateMatch:
        return CandidateMatch(
            peptide=variant.peptide,
            mode=variant.mode,
            evidence_class="single_flank_extension" if side else "cdr_bridge",
            extension_side=side,
            evidence_sequence=variant.evidence_sequence,
            evidence_expansion=variant.expansion,
            bag_expansion_type=variant.expansion_type,
            evidence_length=evidence_length,
            left_overlap_length=left,
            right_overlap_length=right,
            unmatched_middle_evidence=render_bag(variant.elements, left, evidence_length - right),
            left_non_bagged_support=left_support.get(left, 0),
            right_non_bagged_support=right_support.get(right, 0),
        )

    if bridge is not None:
        return (candidate(*bridge, ""),)
    candidates = []
    for side, support in (("left", left_support), ("right", right_support)):
        if length := max(
            (k for k, v in support.items() if k < evidence_length and v >= config.min_total_framework_overlap),
            default=0,
        ):
            candidates.append(candidate(length, 0, side) if side == "left" else candidate(0, length, side))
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
            framework_pair_donors=tuple(sorted(aggregate.framework_pair_donors, key=donor_sort_key)),
            framework_ncbi_accessions=tuple(sorted(aggregate.framework_ncbi_accessions)),
            framework_ncbi_domain_ids=tuple(sorted(aggregate.framework_ncbi_domain_ids)),
            framework_ncbi_sequence_ids=tuple(sorted(aggregate.framework_ncbi_sequence_ids)),
        )
        for _key, aggregate in sorted(grouped.items())
    )


def ordered_boundaries(
    config: OverlapConfig,
    ordered_index: OrderedBoundaryIndex,
    left: str,
    right_reversed: str,
    *,
    candidate_indexes: tuple[int, ...] | None = None,
) -> Boundaries:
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


def row_candidates(boundaries: Boundaries, config: OverlapConfig) -> list[CandidateMatch]:
    """Turn the boundary lengths of ordered or bag variants into their candidate matches.

    Parameters
    ----------
    boundaries : iterator of tuple
        Variants with their left and right boundary lengths, as :func:`ordered_boundaries`
        and :func:`bag_boundaries` yield them.
    config : OverlapConfig
        Framework-support thresholds.

    Returns
    -------
    list of CandidateMatch
        Each variant's best bridge, or otherwise its best extension on each side.
    """
    return [
        candidate
        for variant, left_lengths, right_lengths in boundaries
        for candidate in _make_candidates(variant, left_lengths, right_lengths, config)
    ]


def bag_boundaries(bag_index: BagBoundaryIndex, left: BagSignature, right: BagSignature) -> Boundaries:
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


def _ordered_boundary_signature(fragment: str, trie: ahocorasick.Automaton, minimum: int, maximum: int) -> str:
    for start in range(max(0, len(fragment) - maximum), len(fragment) - minimum + 1):
        suffix = fragment[start:]
        if trie.match(suffix):
            return suffix
    return ""


def _bag_boundary_signature(fragment: str, index: BagBoundaryIndex, *, reverse: bool) -> BagSignature:
    side = index.right if reverse else index.left
    matched = _merge_boundary_lengths(
        _anchor_boundary_lengths(fragment, side, index.variants, reverse_evidence=reverse),
        _counter_boundary_lengths(fragment, side, index.variants, reverse_evidence=reverse),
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


def _can_support_boundary(left: int, right: int, config: OverlapConfig) -> bool:
    return max(left, right) >= config.min_total_framework_overlap or (
        min(left, right) >= config.min_overlap_per_bridge_side and left + right >= config.min_total_framework_overlap
    )


def bounded_results(pool: ProcessPoolExecutor | None, function: Callable, chunks: Iterator, workers: int) -> Iterator:
    """Evaluate bounded batches in input order."""
    while batch := list(islice(chunks, workers * 2)):
        yield from map(function, batch) if pool is None else pool.map(function, batch)


class _FrameworkPreparationState:
    """Native query indexes inherited once; workers receive only bounded new fragments."""

    inputs: tuple[OverlapConfig, OrderedBoundaryIndex, BagBoundaryIndex] | None = None


def _prepare_framework_fragments(fragments: tuple[tuple[bool, str], ...]) -> tuple[FragmentSignature, ...]:
    assert _FrameworkPreparationState.inputs is not None
    config, ordered, bags = _FrameworkPreparationState.inputs
    return tuple(
        framework_boundary_signature(fragment, config, ordered, bags, reverse=reverse)
        for reverse, fragment in fragments
    )


def framework_boundary_signature(
    fragment: str, config: OverlapConfig, ordered: OrderedBoundaryIndex, bags: BagBoundaryIndex, *, reverse: bool
) -> FragmentSignature:
    """Clip a complete oriented framework only after its sequence is fixed."""
    minimum = min(config.min_total_framework_overlap, config.min_overlap_per_bridge_side)
    return (
        _ordered_boundary_signature(
            fragment, ordered.right_trie if reverse else ordered.left_trie, minimum, ordered.max_evidence_length
        ),
        _bag_boundary_signature(fragment, bags, reverse=reverse),
    )


def framework_pair_signature(
    left: FragmentSignature, right: FragmentSignature, config: OverlapConfig
) -> tuple[str, str, BagSignature, BagSignature] | None:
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


def framework_library_signatures(
    config: OverlapConfig, ordered: OrderedBoundaryIndex, bags: BagBoundaryIndex, pairs: Iterable[tuple]
) -> Iterator[tuple]:
    """Yield each supported pair with its query-dependent boundary signature.

    The input supplies a pair identity and its normalized left and right sequences.
    Identical oriented framework sequences share signature calculation.
    """
    left_cache, right_cache = {}, {}
    _FrameworkPreparationState.inputs = config, ordered, bags
    try:
        with fork_pool(config.workers) as pool:
            for batch in batched(pairs, 2048, strict=False):
                boundaries = [(pair, left, right[::-1]) for pair, left, right in batch]
                pending = dict.fromkeys(
                    (reverse, fragment)
                    for _, left, right in boundaries
                    for reverse, fragment, cache in ((False, left, left_cache), (True, right, right_cache))
                    if fragment not in cache
                )
                chunk_size = min(128, max(1, math.ceil(len(pending) / (config.workers * 4))))
                chunks = list(batched(pending, chunk_size, strict=False))
                signatures = bounded_results(pool, _prepare_framework_fragments, iter(chunks), config.workers)
                for chunk, results in zip(chunks, signatures, strict=True):
                    for (reverse, fragment), signature in zip(chunk, results, strict=True):
                        (right_cache if reverse else left_cache)[fragment] = signature
                for pair, left, right in boundaries:
                    signature = framework_pair_signature(left_cache[left], right_cache[right], config)
                    if signature is not None:
                        yield pair, signature
    finally:
        _FrameworkPreparationState.inputs = None


def _build_framework_library(
    config: OverlapConfig, ordered: OrderedBoundaryIndex, bags: BagBoundaryIndex
) -> tuple[_FrameworkEntry, ...]:
    groups = {}
    sources = [framework_pairs(config.airr_framework_pairs_path)]
    if config.ncbi_framework_pairs_path is not None:
        sources.append(ncbi_framework_pairs(config.ncbi_framework_pairs_path))
    pairs = (
        (pair, normalize_peptide_sequence(pair.left_sequence), normalize_peptide_sequence(pair.right_sequence))
        for pair in chain.from_iterable(sources)
    )
    for pair, signature in framework_library_signatures(config, ordered, bags, pairs):
        _add_framework_support(groups, signature, pair)
    return tuple(
        _FrameworkEntry(left, right, bag_left, bag_right, tuple(supports.values()))
        for (left, right, bag_left, bag_right), supports in groups.items()
    )


class _QueryPreparationState:
    """Evidence and coherent support masks inherited once, never copied into tasks."""

    inputs: tuple[OverlapConfig, dict, tuple[str, ...], dict, int] | None = None


def _prepare_query_chunk(
    bounds: tuple[int, int],
) -> tuple[tuple[OrderedVariant, ...], tuple[BagVariant, ...], tuple[SideAssociations, SideAssociations]]:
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
    associations = bag_index_associations(bags, seed_length)
    return ordered, bags, associations


def build_query_indexes(
    config: OverlapConfig,
    evidence: dict[str, PeptideMappingEvidence],
    peptides: tuple[str, ...],
    support: dict,
) -> tuple[OrderedBoundaryIndex, BagBoundaryIndex]:
    """Index the ordered and anchor-bag variants of every peptide that could meet the thresholds.

    Parameters
    ----------
    config : OverlapConfig
        Support thresholds and worker count.
    evidence : dict of str to PeptideMappingEvidence
        Mapping evidence of each peptide.
    peptides : tuple of str
        Peptides in the order that assigns variant indexes.
    support : dict
        Support masks of each peptide's queries, from ``framework_support``.

    Returns
    -------
    tuple of OrderedBoundaryIndex and BagBoundaryIndex
        Indexes of variants longer than the total threshold with enough supported residues.
    """
    seed_length = max(config.min_overlap_per_bridge_side, math.ceil(config.min_total_framework_overlap / 2))
    bag_seed_length = min(seed_length, config.min_total_framework_overlap)
    chunk_size = min(32, max(1, math.ceil(len(peptides) / (config.workers * 4))))
    chunks = iter((start, min(start + chunk_size, len(peptides))) for start in range(0, len(peptides), chunk_size))
    bag_variants = []
    associations = (SideAssociations({}, {}), SideAssociations({}, {}))

    def prepared_variants(pool: ProcessPoolExecutor | None) -> Iterator[OrderedVariant]:
        for ordered, bags, prepared in bounded_results(pool, _prepare_query_chunk, chunks, config.workers):
            offset = len(bag_variants)
            bag_variants.extend(bags)
            for destination, source in zip(associations, prepared, strict=True):
                for seed, prefixes in source.anchors.items():
                    merged = destination.anchors.setdefault(seed, {})
                    for identity, indexes in prefixes.items():
                        merged.setdefault(identity, []).extend(index + offset for index in indexes)
                for signature, indexes in source.counters.items():
                    destination.counters.setdefault(signature, set()).update(index + offset for index in indexes)
            yield from ordered

    _QueryPreparationState.inputs = config, evidence, peptides, support, bag_seed_length
    try:
        with fork_pool(config.workers) as pool:
            # The parent alone assigns global IDs and inserts native trie words, in original peptide order.
            ordered_index = build_ordered_index(prepared_variants(pool), seed_length)
    finally:
        _QueryPreparationState.inputs = None
    bag_index = build_bag_index(tuple(bag_variants), bag_seed_length, associations)
    return ordered_index, bag_index


class _MatchWorkerState:
    """Inputs inherited once through fork, never submitted with individual ranges."""

    inputs: tuple[tuple[_FrameworkEntry, ...], OverlapConfig, OrderedBoundaryIndex, BagBoundaryIndex] | None = None


def _match_library_chunk(bounds: tuple[int, int]) -> tuple[tuple[int, tuple[CandidateMatch, ...]], ...]:
    assert _MatchWorkerState.inputs is not None
    library, config, ordered, bags = _MatchWorkerState.inputs
    matched = []
    for index in range(*bounds):
        entry = library[index]
        boundaries = chain(
            ordered_boundaries(config, ordered, entry.ordered_left, entry.ordered_right),
            bag_boundaries(bags, entry.bag_left, entry.bag_right),
        )
        if selected := _select_row_candidates(row_candidates(boundaries, config)):
            matched.append((index, selected))
    return tuple(matched)


def _match_library(
    library: tuple[_FrameworkEntry, ...],
    config: OverlapConfig,
    ordered: OrderedBoundaryIndex,
    bags: BagBoundaryIndex,
) -> Iterator[tuple[int, tuple[CandidateMatch, ...]]]:
    chunks = iter((start, min(start + 128, len(library))) for start in range(0, len(library), 128))
    _MatchWorkerState.inputs = library, config, ordered, bags
    try:
        with fork_pool(config.workers) as pool:
            yield from chain.from_iterable(bounded_results(pool, _match_library_chunk, chunks, config.workers))
    finally:
        _MatchWorkerState.inputs = None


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
                    tuple(sorted(support.donors, key=donor_sort_key)),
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
    matches = tuple(sorted(matches, key=_match_sort_key))
    candidates = [match.candidate for match in matches]
    pairs = [match.pair for match in matches]
    left_lengths = [candidate.left_overlap_length for candidate in candidates]
    right_lengths = [candidate.right_overlap_length for candidate in candidates]
    left_overlaps = [
        pair.left_sequence[-length:] if length else "" for pair, length in zip(pairs, left_lengths, strict=True)
    ]
    right_overlaps = [pair.right_sequence[:length] for pair, length in zip(pairs, right_lengths, strict=True)]
    return pd.DataFrame(
        {
            "peptide": [candidate.peptide for candidate in candidates],
            "match_mode": [candidate.mode for candidate in candidates],
            "evidence_class": [candidate.evidence_class for candidate in candidates],
            "extension_side": [candidate.extension_side for candidate in candidates],
            "locus": [pair.locus for pair in pairs],
            "cdr": [pair.cdr for pair in pairs],
            "left_framework_region": [pair.left_framework_region for pair in pairs],
            "left_sequence_aa": [pair.left_sequence for pair in pairs],
            "right_framework_region": [pair.right_framework_region for pair in pairs],
            "right_sequence_aa": [pair.right_sequence for pair in pairs],
            "left_overlap_length": left_lengths,
            "right_overlap_length": right_lengths,
            "total_framework_overlap": [candidate.total_overlap for candidate in candidates],
            "left_non_bagged_support": [candidate.left_non_bagged_support for candidate in candidates],
            "right_non_bagged_support": [candidate.right_non_bagged_support for candidate in candidates],
            "total_non_bagged_support": [candidate.total_non_bagged_support for candidate in candidates],
            "unmatched_middle_length": [candidate.unmatched_middle_length for candidate in candidates],
            "evidence_sequence": [candidate.evidence_sequence for candidate in candidates],
            "evidence_expansion": [candidate.evidence_expansion for candidate in candidates],
            "bag_expansion_type": [candidate.bag_expansion_type for candidate in candidates],
            "evidence_length": [candidate.evidence_length for candidate in candidates],
            "left_evidence_start": [0 if length else -1 for length in left_lengths],
            "left_evidence_end": [length or -1 for length in left_lengths],
            "right_evidence_start": [
                candidate.evidence_length - candidate.right_overlap_length if candidate.right_overlap_length else -1
                for candidate in candidates
            ],
            "right_evidence_end": [
                candidate.evidence_length if candidate.right_overlap_length else -1 for candidate in candidates
            ],
            "left_framework_start": [
                len(pair.left_sequence) - length if length else -1
                for pair, length in zip(pairs, left_lengths, strict=True)
            ],
            "left_framework_end": [
                len(pair.left_sequence) if length else -1 for pair, length in zip(pairs, left_lengths, strict=True)
            ],
            "right_framework_start": [0 if length else -1 for length in right_lengths],
            "right_framework_end": [length or -1 for length in right_lengths],
            "left_overlap_sequence": left_overlaps,
            "left_overlap_normalized": [normalize_peptide_sequence(sequence) for sequence in left_overlaps],
            "right_overlap_sequence": right_overlaps,
            "right_overlap_normalized": [normalize_peptide_sequence(sequence) for sequence in right_overlaps],
            "unmatched_middle_evidence": [candidate.unmatched_middle_evidence for candidate in candidates],
            "matching_framework_pairs": [match.matching_framework_pairs for match in matches],
            "framework_pair_read_count": [match.framework_pair_read_count for match in matches],
            "framework_pair_donor_count": [len(match.framework_pair_donors) for match in matches],
            "framework_pair_donors": [";".join(match.framework_pair_donors) for match in matches],
            "framework_source": [pair.source_kind for pair in pairs],
            "framework_ncbi_accessions": [json.dumps(match.framework_ncbi_accessions) for match in matches],
            "framework_ncbi_domain_ids": [json.dumps(match.framework_ncbi_domain_ids) for match in matches],
            "framework_ncbi_sequence_ids": [json.dumps(match.framework_ncbi_sequence_ids) for match in matches],
        }
    )


def validate_config(config: OverlapConfig) -> None:
    """Require positive integer support thresholds.

    Parameters
    ----------
    config : OverlapConfig
        Configuration to check.

    Raises
    ------
    ValueError
        If a threshold is not a positive integer.
    """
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
    config: OverlapConfig,
    peptides: tuple[str, ...],
    evidence: dict[str, PeptideMappingEvidence],
) -> tuple[DetailedMatch, ...]:
    support = framework_support(config.mass_and_bag_evidence_path, evidence, workers=config.workers)
    ordered, bags = build_query_indexes(config, evidence, peptides, support)
    library = _build_framework_library(config, ordered, bags)
    return _attach_support(
        (library[index], candidates) for index, candidates in _match_library(library, config, ordered, bags)
    )


def main(config: OverlapConfig) -> None:
    """Find inferred IG evidence at paired AIRR or annotated NCBI framework boundaries.

    Coordinates in the detailed output are zero-based and half-open. Thresholds count only
    framework residues supported by non-bagged source evidence, including mass equivalents.
    Overlap lengths remain coordinate lengths; cuts never split an unordered bag.

    Parameters
    ----------
    config : OverlapConfig
        Input paths, output directory, support thresholds and worker count.
    """
    validate_config(config)
    peptides = read_peptides(config.an_hits_path)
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
    matches = _match_frame(_infer(config, peptides, evidence))
    residual = pd.DataFrame({"peptide": sorted(set(peptides) - set(matches.peptide))})
    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv_atomic(matches, config.output_dir / "03_inferred_airr_framework_matches.tsv")
    write_tsv_atomic(residual, config.output_dir / "03_non_inferred_airr_peptides.tsv")
