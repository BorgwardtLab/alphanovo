"""Aho-Corasick search of anchor-bag patterns against translated ORFs.

A de novo model reads a peptide off its spectrum. Where fragment ions break the
peptide, the residue order is pinned down; where they do not, only the total mass of
the run is known, so its composition is determined but its order is not. Such a run is
written as a bracketed **bag** -- an unordered multiset of residues, ``PE[IPT]DE`` --
and the pinned-down runs between bags are **anchors**. A bag is therefore an explicit
statement that the measurement did not resolve this region, which is why it is the only
place a mass-equivalent substitution is allowed.

Two residue strings are **isobaric** (mass-equivalent) when they weigh the same and the
spectrum therefore cannot tell them apart -- ``N`` against ``GG``, ``Q`` against ``AG``,
and about 880 further two-residue swaps enumerated by
:func:`~alphanovo.utils.mass_equivalent.build_swap_table`.

Each source prediction is searched exactly after I/L normalization. Its
fragment-derived pattern is searched separately: anchors stay exact, while
mass-equivalent substitutions and residue reordering apply only inside
bracketed bags. ``bag_min_seed`` gates the extra bag-order verification; the
plain realization of each bracket pattern stays searchable either way.
Bag-seeded realizations can also be required to keep the query's counts of
residues that carry modification tokens.
"""

from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Literal

import ahocorasick

from alphanovo.utils.anchor_bag_matcher import parse_pattern, select_seed_anchor
from alphanovo.utils.mass_equivalent import (
    AA_MASS,
    SWAP_TOLERANCE_PPM,
    WATER_MASS,
    build_swap_table,
    normalize_il,
)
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


def _peptide_mass_tolerance(residue_mass: float) -> float:
    return (residue_mass + WATER_MASS) * SWAP_TOLERANCE_PPM * 1e-6


@cache
def normalized_swaps() -> tuple[tuple[str, str], ...]:
    """Return the full two-residue mass-equivalent swap table, I/L-normalized.

    Returns
    -------
    tuple[tuple[str, str], ...]
        Each element is ``(orig, repl)``, both normalized by
        :func:`~alphanovo.utils.mass_equivalent.normalize_il`.
    """
    return tuple((normalize_il(orig), normalize_il(repl)) for orig, repl in build_swap_table())


def isobaric_variant_upper_bound(peptide: str) -> int:
    """Return an upper bound on how many isobaric variants ``peptide`` has."""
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
    """Return each swap fragment as residue counts, cached per swap table."""
    if swaps is normalized_swaps():
        return _normalized_counter_swaps()
    return _cached_counter_swaps(swaps)


def bag_variants(bag: Counter, swaps: tuple[tuple[str, str], ...]) -> list[Counter]:
    """Return the bag itself plus every one-swap mass-equivalent version of it.

    A swap ``(orig, repl)`` applies when the bag holds every residue of ``orig``; the
    variant is ``bag - Counter(orig) + Counter(repl)``. Allowing only one swap per bag
    keeps the fan-out small.

    Parameters
    ----------
    bag : Counter
        Residue counts of a single bag element.
    swaps : tuple[tuple[str, str], ...]
        Mass-equivalent swap table from :func:`normalized_swaps`.

    Returns
    -------
    list[Counter]
        The unchanged bag first, then one entry per applicable swap.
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
    """Return whether a sequence matches a bracket pattern with no swaps."""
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
    """One bag's candidate realizations, as ``(length, residue counts, swap cost)`` triples.

    ``length`` is always the sum of the candidate's residue counts, so a window of exactly
    ``length`` characters that holds each named residue exactly ``count`` times has no room
    left for any unnamed residue. The verifiers rely on that to test a candidate with bounded
    ``str.count`` calls instead of materializing the window.
    """

    candidates: tuple[tuple[int, tuple[tuple[str, int], ...], int], ...]


_CompiledElement = _CompiledAnchor | _CompiledBag


@cache
def _compile_anchor(anchor: str) -> _CompiledAnchor:
    """Compile an anchor to its single exact candidate.

    Anchors are matched exactly, so the swap table is irrelevant here; only bags
    expand into mass-equivalent variants. See ``_compile_bag``.
    """
    return _CompiledAnchor(((len(anchor), anchor),))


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
    """Compile each element's candidates once so verification can reuse them."""
    return tuple(
        _compile_anchor(element) if isinstance(element, str) else _compile_bag(tuple(sorted(element.items())), swaps)
        for element in elements
    )


def _verify_compiled_pattern(  # noqa: C901, PLR0913
    elements: tuple[_CompiledElement, ...],
    seq: str,
    start: int,
    element_idx: int = 0,
    substitutions: int = 0,
    max_substitutions: int = 1,
) -> tuple[int, int] | None:
    """Match compiled elements left to right, on one swap budget for the whole peptide."""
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

    for length, expected, cost in element.candidates:
        if substitutions + cost > max_substitutions:
            continue
        end = start + length
        if end > len(seq):
            continue
        if all(seq.count(residue, start, end) == count for residue, count in expected):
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
    """Match compiled elements right to left, on one swap budget for the whole peptide."""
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

    for length, expected, cost in element.candidates:
        if substitutions + cost > max_substitutions:
            continue
        start = end - length
        if start < 0:
            continue
        if all(seq.count(residue, start, end) == count for residue, count in expected):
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

    Anchors match exactly after I/L normalization. The bags together allow at
    most one mass-equivalent substitution across the whole peptide, and it may
    change the length. Matching backtracks because a later element can rule out
    an earlier bag length.
    """
    resolved = _verify_compiled_pattern(_compile_elements(elements, swaps), seq, start)
    return resolved[0] if resolved is not None else None


def verify_prefix_backward(
    elements: list[str | Counter], seq: str, end: int, swaps: tuple[tuple[str, str], ...]
) -> int | None:
    """Start index of the first full match of ``elements`` ending at ``end`` in ``seq``.

    Same as :func:`verify_pattern`, but consumes elements right to left.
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
    query_mass_tolerances: tuple[float, ...]
    anchor_len: int
    seed_idx: int
    elements: tuple[_CompiledElement, ...]
    query_protected_counts: tuple[tuple[tuple[str, int], ...], ...]


_PatternClass = Literal[
    "no_bag_patterns",
    "bag_eligible_patterns",
    "bag_skipped_by_threshold_patterns",
    "structurally_subfloor_patterns",
]


@dataclass(frozen=True)
class _NormalizedQueries:
    """The searcher's queries after I/L normalization and validation.

    ``fragments`` is ``None`` when the caller supplied no fragment table, which means the
    fragment realizations are inferred from the pattern and the source sequence instead.
    """

    sources: dict[str, tuple[str, ...]]
    fragments: dict[tuple[str, str], tuple[str, ...]] | None
    protected: dict[tuple[str, str], frozenset[str]]


def _normalize_queries(pattern_sequences: Mapping[str, Collection[str]]) -> dict[str, tuple[str, ...]]:
    """Return each pattern's source sequences, I/L-normalized, deduplicated and sorted.

    Parameters
    ----------
    pattern_sequences : Mapping[str, Collection[str]]
        Each de novo pattern mapped to its source sequences.

    Returns
    -------
    dict[str, tuple[str, ...]]
        The same patterns, each with at least one normalized source sequence.
    """
    queries = {
        pattern: tuple(sorted({normalize_il(sequence) for sequence in sequences}))
        for pattern, sequences in pattern_sequences.items()
    }
    empty_patterns = sorted(pattern for pattern, sequences in queries.items() if not sequences)
    if empty_patterns:
        raise ValueError(f"patterns must have at least one source sequence: {empty_patterns}")
    return queries


def _normalize_fragment_queries(
    fragment_sequences: Mapping[tuple[str, str], Collection[str]] | None,
    expected_pairs: set[tuple[str, str]],
) -> dict[tuple[str, str], tuple[str, ...]] | None:
    """Return the caller's fragment realizations, normalized and checked against the query pairs.

    Parameters
    ----------
    fragment_sequences : Mapping[tuple[str, str], Collection[str]] or None
        Exact fragment-derived realizations per ``(pattern, source sequence)`` pair.
    expected_pairs : set[tuple[str, str]]
        Every ``(pattern, normalized source sequence)`` pair the searcher registers.

    Returns
    -------
    dict[tuple[str, str], tuple[str, ...]] or None
        ``None`` when the caller supplied no table, so realizations are inferred instead.
    """
    if fragment_sequences is None:
        return None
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
        raise ValueError(f"fragment sequence keys must match pattern/source pairs; missing={missing}, extra={extra}")
    return normalized_fragments


def _normalize_protected_residues(residues: Collection[str], key: tuple[str, str]) -> set[str]:
    """Return one pair's protected residues as single normalized amino acids.

    Parameters
    ----------
    residues : Collection[str]
        Residues whose counts a bag-seeded realization must keep.
    key : tuple[str, str]
        The ``(pattern, normalized source sequence)`` pair, quoted in error messages.

    Returns
    -------
    set[str]
        One normalized single-character residue per input residue.
    """
    normalized: set[str] = set()
    for residue in residues:
        if not isinstance(residue, str):
            raise TypeError(f"protected residues must be strings: {key}")
        normalized_residue = normalize_il(residue)
        if len(normalized_residue) != 1 or normalized_residue not in AA_MASS:
            raise ValueError(f"unsupported protected residue {residue!r}: {key}")
        normalized.add(normalized_residue)
    return normalized


def _normalize_protected_queries(
    protected_residues: Mapping[tuple[str, str], Collection[str]] | None,
    expected_pairs: set[tuple[str, str]],
) -> dict[tuple[str, str], frozenset[str]]:
    """Return the protected residues per query pair, checked against the query pairs.

    Parameters
    ----------
    protected_residues : Mapping[tuple[str, str], Collection[str]] or None
        Residues whose counts a bag-seeded realization must keep, per pair. ``None``
        protects nothing.
    expected_pairs : set[tuple[str, str]]
        Every ``(pattern, normalized source sequence)`` pair the searcher registers.

    Returns
    -------
    dict[tuple[str, str], frozenset[str]]
        One entry per expected pair.
    """
    if protected_residues is None:
        return {pair: frozenset() for pair in expected_pairs}

    normalized_protections: dict[tuple[str, str], set[str]] = {}
    for (pattern, source_sequence), residues in protected_residues.items():
        if isinstance(residues, str) or not isinstance(residues, Collection):
            raise TypeError("protected residue values must be collections, not strings")
        key = (pattern, normalize_il(source_sequence))
        normalized_protections.setdefault(key, set()).update(_normalize_protected_residues(residues, key))
    if set(normalized_protections) != expected_pairs:
        missing = sorted(expected_pairs - set(normalized_protections))
        extra = sorted(set(normalized_protections) - expected_pairs)
        raise ValueError(f"protected residue keys must match pattern/source pairs; missing={missing}, extra={extra}")

    protected_queries = {key: frozenset(residues) for key, residues in normalized_protections.items()}
    for key, residues in protected_queries.items():
        absent = sorted(residue for residue in residues if residue not in key[1])
        if absent:
            raise ValueError(f"protected residues must occur in source sequence {key[1]!r}: {absent}")
    return protected_queries


class _EntryTable:
    """Automaton keys under construction, with the realized lengths they imply.

    ``entries`` maps an I/L-normalized literal to the queries that key on it, in insertion
    order, which is the order the automaton is then built in. ``min_len``/``max_len`` bound
    the residue length any registered query can realize; they stay ``None`` while the table
    is empty.
    """

    def __init__(self) -> None:
        self.entries: dict[str, list[_Exact | _Seed]] = {}
        self.min_len: int | None = None
        self.max_len: int | None = None
        self.bag_exact_keys: set[tuple[str, str, str]] = set()

    def include_bounds(self, lower: int, upper: int) -> None:
        """Widen the realized-length bounds to cover ``lower`` through ``upper``."""
        self.min_len = lower if self.min_len is None else min(self.min_len, lower)
        self.max_len = upper if self.max_len is None else max(self.max_len, upper)

    def include_seeded_bounds(self, elements: tuple[_CompiledElement, ...]) -> None:
        """Widen the bounds by the shortest and longest realization of a compiled pattern."""
        lower = 0
        upper = 0
        for element in elements:
            lengths = tuple(candidate[0] for candidate in element.candidates)
            lower += min(lengths)
            upper += max(lengths)
        self.include_bounds(lower, upper)

    def add_exact(
        self,
        literal: str,
        pattern: str,
        query_sequence: str,
        search_route: SearchRoute,
        *,
        bagged: bool = False,
    ) -> None:
        """Register ``literal`` as an exact key, merging it into an equal entry if one exists.

        Two routes reaching the same literal for the same query are one entry whose match
        mode is promoted to ``"both"`` and whose routes are unioned. This is the only place
        match-mode evidence is merged at registration time.
        """
        match_mode: MatchMode = "resolved_sequence" if search_route == "source_exact" else "bag_resolved"
        key = normalize_il(literal)
        self.include_bounds(len(key), len(key))
        exact = _Exact(pattern, query_sequence, len(key), match_mode, frozenset({search_route}))
        key_entries = self.entries.setdefault(key, [])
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
            self.bag_exact_keys.add((key, pattern, query_sequence))

    def add_seed(self, key: str, seed: _Seed) -> None:
        """Register a bag pattern under the anchor key an automaton pass will hit."""
        self.entries.setdefault(key, []).append(seed)


def _default_fragment_literals(
    pattern: str,
    elements: list[str | Counter],
    query_sequence: str,
    *,
    has_bag: bool,
) -> tuple[str, ...]:
    """Return the fragment realizations to register when the caller gave no fragment table.

    A bag-free pattern is already a literal, so it is its own realization. A bag pattern
    contributes the source sequence only when that sequence already satisfies the bracket
    layout with no swap; otherwise there is no exact fragment realization to register.
    """
    if not has_bag:
        return (pattern,)
    if _matches_identity_elements(elements, query_sequence):
        return (query_sequence,)
    return ()


def _check_fragment_realization(
    pattern: str,
    elements: list[str | Counter],
    literal: str,
    query_sequence: str,
) -> None:
    """Raise unless ``literal`` satisfies the pattern exactly and weighs the same as the source."""
    if not _matches_identity_elements(elements, literal):
        raise ValueError(f"fragment realization {literal!r} does not satisfy pattern {pattern!r}")
    query_mass = _peptide_mass(query_sequence)
    if abs(_peptide_mass(literal) - query_mass) > _peptide_mass_tolerance(query_mass):
        raise ValueError(
            f"fragment realization {literal!r} is not mass-equivalent to source sequence {query_sequence!r}"
        )


def _register_pattern(
    pattern: str,
    queries: _NormalizedQueries,
    table: _EntryTable,
    swaps: tuple[tuple[str, str], ...],
    bag_min_seed: int,
) -> _PatternClass:
    """Register one pattern's keys into ``table`` and return the class it falls into.

    Every source sequence and every exact fragment realization is registered first, whatever
    the class. Only a bag pattern that survives both gates -- enough exact sequence to seed a
    search at all, and an anchor at least ``bag_min_seed`` long -- also gets a seed entry for
    the extra bag-order verification.

    Returns
    -------
    _PatternClass
        The ``SearchSummary`` field this pattern counts towards.
    """
    elements = parse_pattern(pattern)
    source_sequences = queries.sources[pattern]
    has_bag = any(isinstance(element, Counter) for element in elements)

    for query_sequence in source_sequences:
        table.add_exact(query_sequence, pattern, query_sequence, "source_exact")
        if queries.fragments is None:
            fragment_literals = _default_fragment_literals(pattern, elements, query_sequence, has_bag=has_bag)
        else:
            fragment_literals = queries.fragments[(pattern, query_sequence)]
        for literal in fragment_literals:
            _check_fragment_realization(pattern, elements, literal, query_sequence)
            table.add_exact(literal, pattern, query_sequence, "fragment_exact", bagged=has_bag)

    if not has_bag:
        return "no_bag_patterns"
    seed = select_seed_anchor(elements)
    if seed is None:
        return "structurally_subfloor_patterns"

    longest_anchor = max((len(element) for element in elements if isinstance(element, str)), default=0)
    if bag_min_seed > 3 and longest_anchor < bag_min_seed:
        return "bag_skipped_by_threshold_patterns"

    seed_idx, anchor = seed
    compiled_elements = _compile_elements(elements, swaps)
    table.include_seeded_bounds(compiled_elements)
    key = normalize_il(anchor)
    query_masses = tuple(_peptide_mass(sequence) for sequence in source_sequences)
    table.add_seed(
        key,
        _Seed(
            pattern,
            source_sequences,
            query_masses,
            tuple(_peptide_mass_tolerance(mass) for mass in query_masses),
            len(key),
            seed_idx,
            compiled_elements,
            tuple(
                tuple((residue, sequence.count(residue)) for residue in sorted(queries.protected[(pattern, sequence)]))
                for sequence in source_sequences
            ),
        ),
    )
    return "bag_eligible_patterns"


def _build_automaton(entries: Mapping[str, list[_Exact | _Seed]]) -> ahocorasick.Automaton:
    """Return a finalized Aho-Corasick automaton over the registered keys."""
    automaton = ahocorasick.Automaton()
    for key, value in entries.items():
        automaton.add_word(key, value)
    automaton.make_automaton()
    return automaton


class PeptideSearcher:
    """Search resolved peptide queries and optional anchor-bag realizations.

    I/L is collapsed everywhere; every other mass-equivalent degeneracy applies only inside
    bags. That asymmetry is deliberate. I/L is unresolvable at any resolving power and at every
    position, so collapsing it is free and lossless. `N`/`GG`, `Q`/`AG` and the other ~880 swaps
    are resolvable whenever the spectrum covers the fragment ion between the residues, so a bag
    is the caller's own statement that this region was not resolved and is the only place a swap
    is licensed. A bag-free source is therefore matched as a literal and never expanded: doing
    otherwise would assert a degeneracy the caller said the evidence had already resolved.

    Parameters
    ----------
    pattern_sequences : Mapping[str, Collection[str]]
        Each de novo pattern mapped to its source sequences. Source sequences
        are searched exactly after I/L normalization; the fragment-derived
        pattern is searched separately.
    fragment_sequences : Mapping[tuple[str, str], Collection[str]] or None, optional
        Exact fragment-derived realizations per ``(pattern, source sequence)``
        pair, registered before bag seed gating. If omitted, inferred from the
        pattern and the source.
    protected_residues : Mapping[tuple[str, str], Collection[str]] or None, optional
        Residues whose counts a bag-seeded realization must keep, per
        ``(pattern, source sequence)`` pair. If given, the keys must be exactly
        the registered pairs. Exact source and fragment routes ignore this.
    isobaric : bool, optional
        Apply mass-equivalent substitutions inside bracketed bags. Anchors stay
        exact. The default is ``True``.
    bag_min_seed : int, optional
        Minimum exact anchor length for the extra bag-order verification. ``3``, the default,
        gives the matcher's widest spaced-anchor behaviour. Below 3 is invalid. Measured on the
        mleb_05396 plasma subset: raising it to 6 skips 4,673 of 23,129 bag patterns and loses 26
        mapped PSMs, saving four minutes of a five-minute search.
    """

    def __init__(
        self,
        pattern_sequences: Mapping[str, Collection[str]],
        *,
        fragment_sequences: Mapping[tuple[str, str], Collection[str]] | None = None,
        protected_residues: Mapping[tuple[str, str], Collection[str]] | None = None,
        isobaric: bool = True,
        bag_min_seed: int = 3,
    ) -> None:
        if bag_min_seed < 3:
            raise ValueError(f"bag_min_seed must be at least 3, got {bag_min_seed}")

        self._swaps = normalized_swaps() if isobaric else ()
        sources = _normalize_queries(pattern_sequences)
        expected_pairs = {(pattern, sequence) for pattern, sequences in sources.items() for sequence in sequences}
        queries = _NormalizedQueries(
            sources=sources,
            fragments=_normalize_fragment_queries(fragment_sequences, expected_pairs),
            protected=_normalize_protected_queries(protected_residues, expected_pairs),
        )

        table = _EntryTable()
        pattern_classes: Counter[_PatternClass] = Counter()
        for pattern in queries.sources:
            pattern_classes[_register_pattern(pattern, queries, table, self._swaps, bag_min_seed)] += 1

        # Each pattern returns exactly one of the four classes, so the counts cover the whole
        # query set. SearchSummary reaches the published mapping summary and the embedded result
        # contract, so a future early return added without a class would silently under-report
        # the search population.
        assert sum(pattern_classes.values()) == len(queries.sources), (
            "every query must land in exactly one pattern class"
        )
        self._auto = _build_automaton(table.entries)
        # Every path that adds an entry records its bounds first, so unset bounds mean an empty
        # searcher. That is normal for a sample whose predictions all screened out, not a bug, and
        # the zero default is only read then. The assert stops a future entry path that skips
        # include_bounds from silently leaving min_realized_len = 0, which would make
        # iter_six_frame_orfs emit every inter-stop chunk.
        assert not table.entries or table.min_len is not None, "a registered entry must have recorded a lower bound"
        assert not table.entries or table.max_len is not None, "a registered entry must have recorded an upper bound"
        self._min_realized_len = table.min_len if table.min_len is not None else 0
        self._max_realized_len = table.max_len if table.max_len is not None else 0
        self._summary = SearchSummary(
            no_bag_patterns=pattern_classes["no_bag_patterns"],
            bag_eligible_patterns=pattern_classes["bag_eligible_patterns"],
            bag_skipped_by_threshold_patterns=pattern_classes["bag_skipped_by_threshold_patterns"],
            structurally_subfloor_patterns=pattern_classes["structurally_subfloor_patterns"],
            bag_resolved_sequence_keys=len(table.bag_exact_keys),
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
        """Return the pattern-classification and exact-key counts."""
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
                    for query_sequence, query_mass, query_mass_tolerance, protected_counts in zip(
                        entry.query_sequences,
                        entry.query_masses,
                        entry.query_mass_tolerances,
                        entry.query_protected_counts,
                        strict=True,
                    ):
                        within_mass_tolerance = abs(resolved_mass - query_mass) <= query_mass_tolerance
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
