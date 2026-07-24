"""Aho-Corasick search of anchor-bag patterns against translated ORFs.

Every query searches its resolved de novo sequence with I/L normalization and all
single-substitution mass-equivalent variants. Bagged patterns additionally use seeded
full-pattern verification when their exact anchor meets ``bag_min_seed``. The threshold
therefore controls only extra bag-order resolution; it never changes resolved-sequence
coverage or registers a bracket-stripped bag literal.
"""

from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Literal

import ahocorasick

from alphanovo.utils.anchor_bag_matcher import (
    _compute_element_lengths,
    _select_seed_anchor,
    _select_seed_anchors_spaced,
    is_searchable_pattern,
    normalize_il,
    parse_pattern,
)
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from kaleidoscope.orf import Orf

__all__ = [
    "ExactPeptideSearcher",
    "Hit",
    "PeptideMatch",
    "PeptideSearcher",
    "SearchSummary",
    "bag_variants",
    "isobaric_variant_upper_bound",
    "normalize_il",
    "normalized_swaps",
    "verify_pattern",
    "verify_prefix_backward",
]


@cache
def normalized_swaps() -> tuple[tuple[str, str], ...]:
    """The full di-AA mass-equivalent swap table with both fragments I/L-collapsed.

    Returns
    -------
    tuple[tuple[str, str], ...]
        Each element is ``(orig, repl)`` with both strings I/L-normalized via
        :func:`~alphanovo.utils.anchor_bag_matcher.normalize_il`.
    """
    return tuple((normalize_il(orig), normalize_il(repl)) for orig, repl in build_swap_table())


def isobaric_variant_upper_bound(peptide: str) -> int:
    """Return a conservative bound on exact isobaric variants for ``peptide``."""
    normalized = normalize_il(peptide)
    count = 1
    for original, _replacement in set(normalized_swaps()):
        count += sum(
            normalized.startswith(original, position) for position in range(len(normalized) - len(original) + 1)
        )
    return count


@cache
def _anchor_variants(anchor: str, swaps: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    """Return an anchor followed by its deterministic single-swap mass equivalents."""
    variants = generate_variants(anchor, list(swaps))
    return (anchor, *sorted(variants, key=lambda variant: (len(variant), variant)))


@cache
def _normalized_counter_swaps() -> tuple[tuple[Counter, Counter], ...]:
    return tuple((Counter(original), Counter(replacement)) for original, replacement in normalized_swaps())


@cache
def _cached_counter_swaps(
    swaps: tuple[tuple[str, str], ...],
) -> tuple[tuple[Counter, Counter], ...]:
    return tuple((Counter(original), Counter(replacement)) for original, replacement in swaps)


def _counter_swaps(swaps: tuple[tuple[str, str], ...]) -> tuple[tuple[Counter, Counter], ...]:
    """Return swap fragments indexed as Counters once per swap table."""
    if swaps is normalized_swaps():
        return _normalized_counter_swaps()
    return _cached_counter_swaps(swaps)


def bag_variants(bag: Counter, swaps: tuple[tuple[str, str], ...]) -> list[Counter]:
    """Bag multiset plus every single-substitution mass-equivalent multiset.

    A swap ``(orig, repl)`` applies when ``Counter(orig)`` is a sub-multiset of ``bag``;
    the variant is ``bag - Counter(orig) + Counter(repl)``. Single substitution per bag
    bounds the fan-out; the identity is always included first.

    Parameters
    ----------
    bag : Counter
        The amino-acid multiset of a single bag element.
    swaps : tuple[tuple[str, str], ...]
        The mass-equivalent swap table from :func:`normalized_swaps`.

    Returns
    -------
    list[Counter]
        All realizable multisets: identity first, then each single-swap variant.
    """
    variants: list[Counter] = [bag]
    for need, replacement in _counter_swaps(swaps):
        if all(bag[aa] >= count for aa, count in need.items()):
            variant = bag.copy()
            variant.subtract(need)
            variant += replacement
            variants.append(+variant)  # drop zero/negative counts
    return variants


@dataclass(frozen=True, slots=True)
class _CompiledAnchor:
    candidates: tuple[tuple[int, str], ...]


@dataclass(frozen=True, slots=True)
class _CompiledBag:
    candidates: tuple[tuple[int, tuple[tuple[str, int], ...]], ...]


_CompiledElement = _CompiledAnchor | _CompiledBag


def _build_compiled_anchor(anchor: str, swaps: tuple[tuple[str, str], ...]) -> _CompiledAnchor:
    return _CompiledAnchor(tuple((len(variant), variant) for variant in _anchor_variants(anchor, swaps)))


@cache
def _compile_normalized_anchor(anchor: str) -> _CompiledAnchor:
    return _build_compiled_anchor(anchor, normalized_swaps())


@cache
def _compile_cached_anchor(anchor: str, swaps: tuple[tuple[str, str], ...]) -> _CompiledAnchor:
    return _build_compiled_anchor(anchor, swaps)


def _compile_anchor(anchor: str, swaps: tuple[tuple[str, str], ...]) -> _CompiledAnchor:
    if swaps is normalized_swaps():
        return _compile_normalized_anchor(anchor)
    return _compile_cached_anchor(anchor, swaps)


def _build_compiled_bag(bag_key: tuple[tuple[str, int], ...], swaps: tuple[tuple[str, str], ...]) -> _CompiledBag:
    bag = Counter(dict(bag_key))
    return _CompiledBag(
        tuple(
            (
                sum(variant.values()),
                tuple(sorted((aa, count) for aa, count in variant.items() if count)),
            )
            for variant in bag_variants(bag, swaps)
        )
    )


@cache
def _compile_normalized_bag(bag_key: tuple[tuple[str, int], ...]) -> _CompiledBag:
    return _build_compiled_bag(bag_key, normalized_swaps())


@cache
def _compile_cached_bag(bag_key: tuple[tuple[str, int], ...], swaps: tuple[tuple[str, str], ...]) -> _CompiledBag:
    return _build_compiled_bag(bag_key, swaps)


def _compile_bag(bag_key: tuple[tuple[str, int], ...], swaps: tuple[tuple[str, str], ...]) -> _CompiledBag:
    if swaps is normalized_swaps():
        return _compile_normalized_bag(bag_key)
    return _compile_cached_bag(bag_key, swaps)


def _compile_elements(
    elements: list[str | Counter] | tuple[str | Counter, ...],
    swaps: tuple[tuple[str, str], ...],
) -> tuple[_CompiledElement, ...]:
    """Compile ordered element candidates and their lengths for repeated verification."""
    return tuple(
        _compile_anchor(element, swaps)
        if isinstance(element, str)
        else _compile_bag(tuple(sorted(element.items())), swaps)
        for element in elements
    )


def _counter_matches(window: Counter, expected: tuple[tuple[str, int], ...]) -> bool:
    return len(window) == len(expected) and all(window[aa] == count for aa, count in expected)


def _verify_compiled_pattern(  # noqa: C901
    elements: tuple[_CompiledElement, ...],
    seq: str,
    start: int,
    element_idx: int = 0,
) -> int | None:
    """Verify compiled elements left-to-right in candidate order without element slicing."""
    if element_idx == len(elements):
        return start

    element = elements[element_idx]
    next_idx = element_idx + 1
    if isinstance(element, _CompiledAnchor):
        for length, variant in element.candidates:
            end = start + length
            if end <= len(seq) and seq[start:end] == variant:
                resolved = _verify_compiled_pattern(elements, seq, end, next_idx)
                if resolved is not None:
                    return resolved
        return None

    windows: dict[int, Counter] = {}
    for length, expected in element.candidates:
        end = start + length
        if end > len(seq):
            continue
        window = windows.get(length)
        if window is None:
            window = Counter(seq[start:end])
            windows[length] = window
        if _counter_matches(window, expected):
            resolved = _verify_compiled_pattern(elements, seq, end, next_idx)
            if resolved is not None:
                return resolved
    return None


def _verify_compiled_prefix_backward(  # noqa: C901
    elements: tuple[_CompiledElement, ...],
    seq: str,
    end: int,
    element_idx: int | None = None,
) -> int | None:
    """Verify compiled elements right-to-left without element slicing."""
    if element_idx is None:
        element_idx = len(elements)
    if element_idx == 0:
        return end

    previous_idx = element_idx - 1
    element = elements[previous_idx]
    if isinstance(element, _CompiledAnchor):
        for length, variant in element.candidates:
            start = end - length
            if start >= 0 and seq[start:end] == variant:
                resolved = _verify_compiled_prefix_backward(elements, seq, start, previous_idx)
                if resolved is not None:
                    return resolved
        return None

    windows: dict[int, Counter] = {}
    for length, expected in element.candidates:
        start = end - length
        if start < 0:
            continue
        window = windows.get(length)
        if window is None:
            window = Counter(seq[start:end])
            windows[length] = window
        if _counter_matches(window, expected):
            resolved = _verify_compiled_prefix_backward(elements, seq, start, previous_idx)
            if resolved is not None:
                return resolved
    return None


def verify_pattern(
    elements: list[str | Counter], seq: str, start: int, swaps: tuple[tuple[str, str], ...]
) -> int | None:
    """End index of the first full match of ``elements`` at ``start`` in ``seq`` (I/L-normalized).

    Anchors and bags accept a single mass-equivalent substitution per element, including
    variable-length replacements. Matching backtracks because a later element can rule out
    an earlier length choice.
    """
    return _verify_compiled_pattern(_compile_elements(elements, swaps), seq, start)


def verify_prefix_backward(
    elements: list[str | Counter], seq: str, end: int, swaps: tuple[tuple[str, str], ...]
) -> int | None:
    """Start index of the first full match of ``elements`` ending at ``end`` in ``seq``.

    This mirrors :func:`verify_pattern` while consuming elements right-to-left.
    """
    return _verify_compiled_prefix_backward(_compile_elements(elements, swaps), seq, end)


@dataclass(frozen=True)
class PeptideMatch:
    """A peptide query matched within an amino-acid sequence."""

    peptide: str
    start: int
    match_len: int
    resolved_seq: str


class ExactPeptideSearcher:
    """Search ordinary peptide strings with all supported isobaric substitutions.

    Parameters
    ----------
    peptides : Iterable[str] | Mapping[str, str]
        Unmodified amino-acid sequences, or ``{label: sequence}`` pairs when
        matches must retain labels distinct from the searched sequence.
    isobaric : bool, optional
        Expand all substitutions from
        :func:`alphanovo.utils.mass_equivalent.build_swap_table`, including I/L
        normalization. The default is ``True``.
    """

    def __init__(self, peptides: Iterable[str] | Mapping[str, str], *, isobaric: bool = True) -> None:
        swaps = list(normalized_swaps()) if isobaric else []
        entries: dict[str, set[str]] = {}
        labels: set[str] = set()
        queries = peptides.items() if isinstance(peptides, Mapping) else ((peptide, peptide) for peptide in peptides)
        for label, peptide in queries:
            labels.add(label)
            normalized = normalize_il(peptide)
            variants = {normalized}
            if isobaric:
                variants.update(normalize_il(variant) for variant in generate_variants(normalized, swaps))
            for variant in variants:
                entries.setdefault(variant, set()).add(label)
        self._query_count = len(labels)

        self._auto = ahocorasick.Automaton()
        for variant, queries in entries.items():
            self._auto.add_word(variant, (len(variant), tuple(sorted(queries))))
        self._auto.make_automaton()

    def search(self, sequence: str) -> list[PeptideMatch]:
        """Return every query occurrence in ``sequence``."""
        matches: list[PeptideMatch] = []
        normalized = normalize_il(sequence)
        for end_idx, (match_len, peptides) in self._auto.iter(normalized):
            start = end_idx - match_len + 1
            resolved = sequence[start : end_idx + 1]
            matches.extend(PeptideMatch(peptide, start, match_len, resolved) for peptide in peptides)
        return matches

    def matched_peptides(self, sequence: str) -> set[str]:
        """Return query labels with at least one hit, without retaining occurrences."""
        matched: set[str] = set()
        for _end_idx, (_match_len, peptides) in self._auto.iter(normalize_il(sequence)):
            matched.update(peptides)
            if len(matched) == self._query_count:
                break
        return matched


MatchMode = Literal["resolved_sequence", "bag_resolved"]


@dataclass(frozen=True)
class SearchSummary:
    """Pattern classification and exact-key counts for one searcher."""

    no_bag_patterns: int
    bag_eligible_patterns: int
    bag_skipped_by_threshold_patterns: int
    structurally_subfloor_patterns: int
    bag_resolved_sequence_keys: int


@dataclass(frozen=True)
class Hit:
    pattern: str
    query_sequence: str
    orf: Orf
    aa_start: int
    match_len: int
    resolved_seq: str
    match_mode: MatchMode


@dataclass(frozen=True)
class _Exact:
    pattern: str
    query_sequence: str
    klen: int


@dataclass(frozen=True)
class _Seed:
    pattern: str
    query_sequences: tuple[str, ...]
    anchor_len: int
    seed_idx: int
    elements: tuple[_CompiledElement, ...]


class PeptideSearcher:
    """Search resolved peptide queries and optional anchor-bag realizations.

    Parameters
    ----------
    pattern_sequences : Mapping[str, Collection[str]]
        Every de novo pattern mapped to all resolved source sequences associated with it.
        Each source sequence is always searched exactly after I/L normalization and optional
        mass-equivalent expansion.
    isobaric : bool, optional
        Expand mass-equivalent variants (default ``True``); ``False`` matches exact only.
    bag_min_seed : int, optional
        Minimum exact anchor length for additional bag-order verification. ``3`` enables the
        matcher's broadest supported spaced-anchor behavior. Values below 3 are invalid. The
        default is 6.
    """

    def __init__(  # noqa: C901, PLR0915
        self,
        pattern_sequences: Mapping[str, Collection[str]],
        *,
        isobaric: bool = True,
        bag_min_seed: int = 6,
    ) -> None:
        if bag_min_seed < 3:
            raise ValueError(f"bag_min_seed must be at least 3, got {bag_min_seed}")

        string_swaps = build_swap_table() if isobaric else []
        self._swaps = normalized_swaps() if isobaric else ()
        entries: dict[str, list] = {}
        min_realized_len: int | None = None
        max_realized_len: int | None = None
        queries = {
            pattern: tuple(sorted({normalize_il(sequence) for sequence in sequences}))
            for pattern, sequences in pattern_sequences.items()
        }
        empty_patterns = sorted(pattern for pattern, sequences in queries.items() if not sequences)
        if empty_patterns:
            raise ValueError(f"patterns must have at least one source sequence: {empty_patterns}")

        def include_bounds(lower: int, upper: int) -> None:
            nonlocal min_realized_len, max_realized_len
            min_realized_len = lower if min_realized_len is None else min(min_realized_len, lower)
            max_realized_len = upper if max_realized_len is None else max(max_realized_len, upper)

        def include_seeded_bounds(elements: tuple[_CompiledElement, ...]) -> None:
            lower = 0
            upper = 0
            for element in elements:
                lengths = tuple(length for length, _candidate in element.candidates)
                lower += min(lengths)
                upper += max(lengths)
            include_bounds(lower, upper)

        bag_exact_keys: set[tuple[str, str, str]] = set()

        def add_exact(literal: str, pattern: str, query_sequence: str, *, bagged: bool) -> None:
            norm = normalize_il(literal)
            keys = {norm}
            if isobaric:
                keys |= {normalize_il(variant) for variant in generate_variants(norm, string_swaps)}
            include_bounds(min(map(len, keys)), max(map(len, keys)))
            for key in keys:
                entries.setdefault(key, []).append(_Exact(pattern, query_sequence, len(key)))
                if bagged:
                    bag_exact_keys.add((key, pattern, query_sequence))

        no_bag_patterns = 0
        bag_eligible_patterns = 0
        bag_skipped_by_threshold_patterns = 0
        structurally_subfloor_patterns = 0

        for pattern, source_sequences in queries.items():
            elements = parse_pattern(pattern)
            has_bag = any(isinstance(element, Counter) for element in elements)

            for query_sequence in source_sequences:
                add_exact(query_sequence, pattern, query_sequence, bagged=has_bag)

            if not has_bag:
                no_bag_patterns += 1
                continue
            if not is_searchable_pattern(pattern):
                structurally_subfloor_patterns += 1
                continue

            longest_anchor = max((len(element) for element in elements if isinstance(element, str)), default=0)
            if bag_min_seed > 3 and longest_anchor < bag_min_seed:
                bag_skipped_by_threshold_patterns += 1
                continue

            bag_eligible_patterns += 1
            compiled_elements = _compile_elements(elements, self._swaps)
            lengths = _compute_element_lengths(elements)
            seed = _select_seed_anchor(elements)
            if seed is not None:
                seed_idx, anchor = seed
            else:
                seed_idx, anchor, _offset = _select_seed_anchors_spaced(elements, lengths)[0]
            include_seeded_bounds(compiled_elements)
            key = normalize_il(anchor)
            for variant in _anchor_variants(key, self._swaps):
                entries.setdefault(variant, []).append(
                    _Seed(pattern, source_sequences, len(variant), seed_idx, compiled_elements)
                )

        self._auto = ahocorasick.Automaton()
        for key, value in entries.items():
            self._auto.add_word(key, value)
        self._auto.make_automaton()
        self._min_realized_len = min_realized_len if min_realized_len is not None else 0
        self._max_realized_len = max_realized_len if max_realized_len is not None else 0
        self._summary = SearchSummary(
            no_bag_patterns=no_bag_patterns,
            bag_eligible_patterns=bag_eligible_patterns,
            bag_skipped_by_threshold_patterns=bag_skipped_by_threshold_patterns,
            structurally_subfloor_patterns=structurally_subfloor_patterns,
            bag_resolved_sequence_keys=len(bag_exact_keys),
        )

    @property
    def min_realized_len(self) -> int:
        """Minimum residue length any registered query can realize."""
        return self._min_realized_len

    @property
    def max_realized_len(self) -> int:
        """Maximum residue length any registered query can realize."""
        return self._max_realized_len

    @property
    def summary(self) -> SearchSummary:
        """Return deterministic pattern-classification and exact-key counts."""
        return self._summary

    def search(self, orfs: Iterable[Orf]) -> list[Hit]:
        """Return all query hits in translated ORFs."""
        hits: list[Hit] = []
        for orf in orfs:
            text = normalize_il(orf.seq)
            for end_idx, value in self._auto.iter(text):
                for entry in value:
                    if isinstance(entry, _Exact):
                        start = end_idx - entry.klen + 1
                        hits.append(
                            Hit(
                                pattern=entry.pattern,
                                query_sequence=entry.query_sequence,
                                orf=orf,
                                aa_start=start,
                                match_len=entry.klen,
                                resolved_seq=orf.seq[start : start + entry.klen],
                                match_mode="resolved_sequence",
                            )
                        )
                        continue

                    seed_start = end_idx - entry.anchor_len + 1
                    end = _verify_compiled_pattern(entry.elements, text, seed_start, entry.seed_idx)
                    if end is None:
                        continue
                    start = _verify_compiled_prefix_backward(entry.elements, text, seed_start, entry.seed_idx)
                    if start is None:
                        continue
                    hits.extend(
                        Hit(
                            pattern=entry.pattern,
                            query_sequence=query_sequence,
                            orf=orf,
                            aa_start=start,
                            match_len=end - start,
                            resolved_seq=orf.seq[start:end],
                            match_mode="bag_resolved",
                        )
                        for query_sequence in entry.query_sequences
                    )
        return hits
