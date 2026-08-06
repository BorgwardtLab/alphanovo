"""Aho-Corasick search of anchor-bag patterns against translated ORFs.

Every source prediction is searched exactly after I/L normalization. Its
fragment-derived pattern is searched separately: resolved anchors remain exact,
while configured single mass-equivalent substitutions and residue reordering
apply only inside bracketed bags. ``bag_min_seed`` controls expanded bag-order
verification; an identity realization of each bracket pattern remains searchable.
Bag-seeded realizations can additionally preserve query-specific counts for
residue types carrying modification tokens.
"""

from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping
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
from alphanovo.utils.mass_equivalent import AA_MASS, MASS_TOL, build_swap_table
from kaleidoscope.orf import Orf

__all__ = [
    "Hit",
    "PeptideSearcher",
    "SearchSummary",
    "bag_variants",
    "isobaric_variant_upper_bound",
    "normalize_il",
    "normalized_swaps",
    "verify_pattern",
    "verify_prefix_backward",
]


def _peptide_mass(sequence: str) -> float:
    try:
        return sum(AA_MASS[residue] for residue in sequence)
    except KeyError as error:
        raise ValueError(f"unsupported amino acid in peptide sequence {sequence!r}") from error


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
    seen = {tuple(sorted(bag.items()))}
    for need, replacement in _counter_swaps(swaps):
        if all(bag[aa] >= count for aa, count in need.items()):
            variant = bag.copy()
            variant.subtract(need)
            variant += replacement
            key = tuple(sorted((amino_acid, count) for amino_acid, count in variant.items() if count))
            if key not in seen:
                seen.add(key)
                variants.append(+variant)
    return variants


def _matches_identity_elements(elements: list[str | Counter], sequence: str) -> bool:
    """Return whether a source sequence realizes a bracket pattern without substitutions."""
    normalized_sequence = normalize_il(sequence)
    position = 0
    for element in elements:
        if isinstance(element, str):
            anchor = normalize_il(element)
            if not normalized_sequence.startswith(anchor, position):
                return False
            position += len(anchor)
            continue
        length = sum(element.values())
        realized = Counter(normalized_sequence[position : position + length])
        normalized_bag = Counter()
        for amino_acid, count in element.items():
            normalized_bag[normalize_il(amino_acid)] += count
        if realized != normalized_bag:
            return False
        position += length
    return position == len(normalized_sequence)


@dataclass(frozen=True, slots=True)
class _CompiledAnchor:
    candidates: tuple[tuple[int, str], ...]


@dataclass(frozen=True, slots=True)
class _CompiledBag:
    candidates: tuple[tuple[int, tuple[tuple[str, int], ...], int], ...]


_CompiledElement = _CompiledAnchor | _CompiledBag


def _build_compiled_anchor(anchor: str, _swaps: tuple[tuple[str, str], ...]) -> _CompiledAnchor:
    return _CompiledAnchor(((len(anchor), anchor),))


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
                int(index > 0),
            )
            for index, variant in enumerate(bag_variants(bag, swaps))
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


def _verify_compiled_pattern(  # noqa: C901, PLR0913
    elements: tuple[_CompiledElement, ...],
    seq: str,
    start: int,
    element_idx: int = 0,
    substitutions: int = 0,
    max_substitutions: int = 1,
) -> tuple[int, int] | None:
    """Verify compiled elements left-to-right under one peptide-wide swap budget."""
    if element_idx == len(elements):
        return start, substitutions

    element = elements[element_idx]
    next_idx = element_idx + 1
    if isinstance(element, _CompiledAnchor):
        for length, variant in element.candidates:
            end = start + length
            if end <= len(seq) and seq[start:end] == variant:
                resolved = _verify_compiled_pattern(
                    elements,
                    seq,
                    end,
                    next_idx,
                    substitutions,
                    max_substitutions,
                )
                if resolved is not None:
                    return resolved
        return None

    windows: dict[int, Counter] = {}
    for length, expected, cost in element.candidates:
        if substitutions + cost > max_substitutions:
            continue
        end = start + length
        if end > len(seq):
            continue
        window = windows.get(length)
        if window is None:
            window = Counter(seq[start:end])
            windows[length] = window
        if _counter_matches(window, expected):
            resolved = _verify_compiled_pattern(
                elements,
                seq,
                end,
                next_idx,
                substitutions + cost,
                max_substitutions,
            )
            if resolved is not None:
                return resolved
    return None


def _verify_compiled_prefix_backward(  # noqa: C901, PLR0913
    elements: tuple[_CompiledElement, ...],
    seq: str,
    end: int,
    element_idx: int | None = None,
    substitutions: int = 0,
    max_substitutions: int = 1,
) -> tuple[int, int] | None:
    """Verify compiled elements right-to-left under one peptide-wide swap budget."""
    if element_idx is None:
        element_idx = len(elements)
    if element_idx == 0:
        return end, substitutions

    previous_idx = element_idx - 1
    element = elements[previous_idx]
    if isinstance(element, _CompiledAnchor):
        for length, variant in element.candidates:
            start = end - length
            if start >= 0 and seq[start:end] == variant:
                resolved = _verify_compiled_prefix_backward(
                    elements,
                    seq,
                    start,
                    previous_idx,
                    substitutions,
                    max_substitutions,
                )
                if resolved is not None:
                    return resolved
        return None

    windows: dict[int, Counter] = {}
    for length, expected, cost in element.candidates:
        if substitutions + cost > max_substitutions:
            continue
        start = end - length
        if start < 0:
            continue
        window = windows.get(length)
        if window is None:
            window = Counter(seq[start:end])
            windows[length] = window
        if _counter_matches(window, expected):
            resolved = _verify_compiled_prefix_backward(
                elements,
                seq,
                start,
                previous_idx,
                substitutions + cost,
                max_substitutions,
            )
            if resolved is not None:
                return resolved
    return None


def verify_pattern(
    elements: list[str | Counter], seq: str, start: int, swaps: tuple[tuple[str, str], ...]
) -> int | None:
    """End index of the first full match of ``elements`` at ``start`` in ``seq`` (I/L-normalized).

    Anchors are exact after I/L normalization. Bags collectively accept at most
    one mass-equivalent substitution across the whole peptide, including
    variable-length replacements. Matching backtracks because a later element
    can rule out an earlier bag-length choice.
    """
    resolved = _verify_compiled_pattern(_compile_elements(elements, swaps), seq, start)
    return resolved[0] if resolved is not None else None


def verify_prefix_backward(
    elements: list[str | Counter], seq: str, end: int, swaps: tuple[tuple[str, str], ...]
) -> int | None:
    """Start index of the first full match of ``elements`` ending at ``end`` in ``seq``.

    This mirrors :func:`verify_pattern` while consuming elements right-to-left.
    """
    resolved = _verify_compiled_prefix_backward(_compile_elements(elements, swaps), seq, end)
    return resolved[0] if resolved is not None else None


MatchMode = Literal["resolved_sequence", "bag_resolved", "both"]
SearchRoute = Literal["source_exact", "fragment_exact", "bag_seeded"]
_BAG_SEEDED_ROUTES: frozenset[SearchRoute] = frozenset({"bag_seeded"})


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
    search_routes: frozenset[SearchRoute] = frozenset()


@dataclass(frozen=True)
class _Exact:
    pattern: str
    query_sequence: str
    klen: int
    match_mode: MatchMode
    search_routes: frozenset[SearchRoute]


@dataclass(frozen=True)
class _Seed:
    pattern: str
    query_sequences: tuple[str, ...]
    query_masses: tuple[float, ...]
    anchor_len: int
    seed_idx: int
    elements: tuple[_CompiledElement, ...]
    query_protected_counts: tuple[tuple[tuple[str, int], ...], ...]


class PeptideSearcher:
    """Search resolved peptide queries and optional anchor-bag realizations.

    Parameters
    ----------
    pattern_sequences : Mapping[str, Collection[str]]
        Every de novo pattern mapped to all source sequences associated with it.
        Source sequences are searched exactly after I/L canonicalization. The
        fragment-derived pattern is searched separately.
    fragment_sequences : Mapping[tuple[str, str], Collection[str]] or None, optional
        Exact fragment-derived realizations for each ``(pattern, source
        sequence)`` pair. These are registered before bag seed gating. When
        omitted, identity realizations are inferred from the pattern and source.
    protected_residues : Mapping[tuple[str, str], Collection[str]] or None, optional
        Residue types whose total counts bag-seeded realizations must preserve
        for each ``(pattern, source sequence)`` pair. Keys must cover exactly
        the registered pairs when supplied. Exact source and fragment routes
        are unaffected.
    isobaric : bool, optional
        Apply configured mass-equivalent substitutions inside bracketed bags.
        Resolved anchors remain exact. The default is ``True``.
    bag_min_seed : int, optional
        Minimum exact anchor length for additional bag-order verification. ``3`` enables the
        matcher's broadest supported spaced-anchor behavior. Values below 3 are invalid. The
        default is 6.
    """

    def __init__(  # noqa: C901, PLR0912, PLR0915
        self,
        pattern_sequences: Mapping[str, Collection[str]],
        *,
        fragment_sequences: Mapping[tuple[str, str], Collection[str]] | None = None,
        protected_residues: Mapping[tuple[str, str], Collection[str]] | None = None,
        isobaric: bool = True,
        bag_min_seed: int = 6,
    ) -> None:
        if bag_min_seed < 3:
            raise ValueError(f"bag_min_seed must be at least 3, got {bag_min_seed}")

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

        expected_pairs = {(pattern, sequence) for pattern, sequences in queries.items() for sequence in sequences}
        fragment_queries: dict[tuple[str, str], tuple[str, ...]] | None = None
        if fragment_sequences is not None:
            normalized_fragments: dict[tuple[str, str], tuple[str, ...]] = {}
            for (pattern, source_sequence), fragments in fragment_sequences.items():
                if isinstance(fragments, str):
                    raise TypeError("fragment sequence values must be collections, not strings")
                key = (pattern, normalize_il(source_sequence))
                values = tuple(sorted({normalize_il(fragment) for fragment in fragments}))
                if not values:
                    raise ValueError(f"fragment sequence collection must not be empty: {key}")
                normalized_fragments[key] = values
            if set(normalized_fragments) != expected_pairs:
                missing = sorted(expected_pairs - set(normalized_fragments))
                extra = sorted(set(normalized_fragments) - expected_pairs)
                raise ValueError(
                    f"fragment sequence keys must match pattern/source pairs; missing={missing}, extra={extra}"
                )
            fragment_queries = normalized_fragments
        protected_queries: dict[tuple[str, str], frozenset[str]]
        if protected_residues is None:
            protected_queries = {pair: frozenset() for pair in expected_pairs}
        else:
            normalized_protections: dict[tuple[str, str], set[str]] = {}
            for (pattern, source_sequence), residues in protected_residues.items():
                if isinstance(residues, str) or not isinstance(residues, Collection):
                    raise TypeError("protected residue values must be collections, not strings")
                key = (pattern, normalize_il(source_sequence))
                values = normalized_protections.setdefault(key, set())
                for residue in residues:
                    if not isinstance(residue, str):
                        raise TypeError(f"protected residues must be strings: {key}")
                    normalized_residue = normalize_il(residue)
                    if len(normalized_residue) != 1 or normalized_residue not in AA_MASS:
                        raise ValueError(f"unsupported protected residue {residue!r}: {key}")
                    values.add(normalized_residue)
            if set(normalized_protections) != expected_pairs:
                missing = sorted(expected_pairs - set(normalized_protections))
                extra = sorted(set(normalized_protections) - expected_pairs)
                raise ValueError(
                    f"protected residue keys must match pattern/source pairs; missing={missing}, extra={extra}"
                )
            protected_queries = {key: frozenset(residues) for key, residues in normalized_protections.items()}
            for key, residues in protected_queries.items():
                absent = sorted(residue for residue in residues if residue not in key[1])
                if absent:
                    raise ValueError(f"protected residues must occur in source sequence {key[1]!r}: {absent}")

        def include_bounds(lower: int, upper: int) -> None:
            nonlocal min_realized_len, max_realized_len
            min_realized_len = lower if min_realized_len is None else min(min_realized_len, lower)
            max_realized_len = upper if max_realized_len is None else max(max_realized_len, upper)

        def include_seeded_bounds(elements: tuple[_CompiledElement, ...]) -> None:
            lower = 0
            upper = 0
            for element in elements:
                lengths = tuple(candidate[0] for candidate in element.candidates)
                lower += min(lengths)
                upper += max(lengths)
            include_bounds(lower, upper)

        bag_exact_keys: set[tuple[str, str, str]] = set()

        def add_exact(
            literal: str,
            pattern: str,
            query_sequence: str,
            search_route: SearchRoute,
            *,
            bagged: bool = False,
        ) -> None:
            match_mode: MatchMode = "resolved_sequence" if search_route == "source_exact" else "bag_resolved"
            key = normalize_il(literal)
            include_bounds(len(key), len(key))
            exact = _Exact(pattern, query_sequence, len(key), match_mode, frozenset({search_route}))
            key_entries = entries.setdefault(key, [])
            for index, entry in enumerate(key_entries):
                if (
                    isinstance(entry, _Exact)
                    and entry.pattern == pattern
                    and entry.query_sequence == query_sequence
                    and entry.klen == len(key)
                ):
                    combined_mode = entry.match_mode if entry.match_mode == match_mode else "both"
                    key_entries[index] = _Exact(
                        pattern,
                        query_sequence,
                        len(key),
                        combined_mode,
                        entry.search_routes | exact.search_routes,
                    )
                    break
            else:
                key_entries.append(exact)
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
                add_exact(
                    query_sequence,
                    pattern,
                    query_sequence,
                    "source_exact",
                )
                if fragment_queries is None:
                    fragment_literals = (
                        (pattern,)
                        if not has_bag
                        else ((query_sequence,) if _matches_identity_elements(elements, query_sequence) else ())
                    )
                else:
                    fragment_literals = fragment_queries[(pattern, query_sequence)]
                for literal in fragment_literals:
                    if not _matches_identity_elements(elements, literal):
                        raise ValueError(f"fragment realization {literal!r} does not satisfy pattern {pattern!r}")
                    if abs(_peptide_mass(literal) - _peptide_mass(query_sequence)) >= MASS_TOL:
                        raise ValueError(
                            f"fragment realization {literal!r} is not mass-equivalent "
                            f"to source sequence {query_sequence!r}"
                        )
                    add_exact(
                        literal,
                        pattern,
                        query_sequence,
                        "fragment_exact",
                        bagged=has_bag,
                    )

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
                # `is_searchable_pattern` above already rejected every pattern with no spaced
                # seed, so this cannot be None or empty. The guarantee crosses a function
                # boundary, which is why it is stated rather than left to the reader.
                spaced = _select_seed_anchors_spaced(elements, lengths)
                assert spaced is not None, "is_searchable_pattern guarantees a spaced seed"
                assert spaced, "is_searchable_pattern guarantees at least one spaced anchor"
                seed_idx, anchor, _offset = spaced[0]
            include_seeded_bounds(compiled_elements)
            key = normalize_il(anchor)
            entries.setdefault(key, []).append(
                _Seed(
                    pattern,
                    source_sequences,
                    tuple(_peptide_mass(sequence) for sequence in source_sequences),
                    len(key),
                    seed_idx,
                    compiled_elements,
                    tuple(
                        tuple(
                            (residue, sequence.count(residue))
                            for residue in sorted(protected_queries[(pattern, sequence)])
                        )
                        for sequence in source_sequences
                    ),
                )
            )

        # Each pattern takes exactly one of the four branches above, so the classes partition the
        # query set by construction. SearchSummary is published into the run manifest, so a future
        # `continue` added without a counter would silently under-report the search population.
        assert (
            no_bag_patterns + structurally_subfloor_patterns + bag_skipped_by_threshold_patterns + bag_eligible_patterns
            == len(queries)
        ), "every query must land in exactly one pattern class"
        self._auto = ahocorasick.Automaton()
        for key, value in entries.items():
            self._auto.add_word(key, value)
        self._auto.make_automaton()
        # Every path that adds an entry records its bounds first, so unset bounds mean an empty
        # searcher, which is legitimate operating state for a sample whose predictions all
        # screened out, not a programmer error. The zero default is only ever read in that case; the implication
        # is asserted so a future entry path that skips include_bounds cannot silently yield
        # min_realized_len = 0, which would make iter_six_frame_orfs emit every inter-stop chunk.
        assert not entries or min_realized_len is not None, "a registered entry must have recorded a lower bound"
        assert not entries or max_realized_len is not None, "a registered entry must have recorded an upper bound"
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

    def iter_search(self, orfs: Iterable[Orf]) -> Iterator[Hit]:  # noqa: C901
        """Yield query hits in translated ORFs in discovery order.

        Parameters
        ----------
        orfs : Iterable[Orf]
            Translated open reading frames to search.

        Yields
        ------
        Hit
            Each exact or bag-resolved query match.
        """
        if len(self._auto) == 0:
            return
        for orf in orfs:
            text = normalize_il(orf.seq)
            for end_idx, value in self._auto.iter(text):
                for entry in value:
                    if isinstance(entry, _Exact):
                        start = end_idx - entry.klen + 1
                        yield Hit(
                            pattern=entry.pattern,
                            query_sequence=entry.query_sequence,
                            orf=orf,
                            aa_start=start,
                            match_len=entry.klen,
                            resolved_seq=orf.seq[start : start + entry.klen],
                            match_mode=entry.match_mode,
                            search_routes=entry.search_routes,
                        )
                        continue

                    seed_start = end_idx - entry.anchor_len + 1
                    forward = _verify_compiled_pattern(entry.elements, text, seed_start, entry.seed_idx)
                    if forward is None:
                        continue
                    end, forward_substitutions = forward
                    backward = _verify_compiled_prefix_backward(
                        entry.elements,
                        text,
                        seed_start,
                        entry.seed_idx,
                        max_substitutions=1 - forward_substitutions,
                    )
                    if backward is None:
                        continue
                    start, _backward_substitutions = backward
                    resolved_sequence = orf.seq[start:end]
                    resolved_mass = _peptide_mass(text[start:end])
                    resolved_counts = Counter(text[start:end]) if any(entry.query_protected_counts) else None
                    for query_sequence, query_mass, protected_counts in zip(
                        entry.query_sequences,
                        entry.query_masses,
                        entry.query_protected_counts,
                        strict=True,
                    ):
                        within_mass_tolerance = abs(resolved_mass - query_mass) < MASS_TOL
                        if not within_mass_tolerance:
                            continue
                        if protected_counts and (
                            resolved_counts is None
                            or any(
                                resolved_counts[residue] != expected_count
                                for residue, expected_count in protected_counts
                            )
                        ):
                            continue
                        yield Hit(
                            pattern=entry.pattern,
                            query_sequence=query_sequence,
                            orf=orf,
                            aa_start=start,
                            match_len=end - start,
                            resolved_seq=resolved_sequence,
                            match_mode="bag_resolved",
                            search_routes=_BAG_SEEDED_ROUTES,
                        )

    def search(self, orfs: Iterable[Orf]) -> list[Hit]:
        """Return all query hits in translated ORFs."""
        return list(self.iter_search(orfs))
