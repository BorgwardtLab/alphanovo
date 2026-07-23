"""Aho-Corasick search of anchor-bag patterns against translated ORFs.

Isobaric matching reuses `alphanovo`'s equivalence definitions as the source of truth:
``alphanovo.utils.anchor_bag_matcher.normalize_il`` (I/L collapse, canonical residue ``I``)
and ``alphanovo.utils.mass_equivalent`` (mass-equivalent substitutions, e.g. ``N<->GG``,
``Q<->AG``). Each pattern is classified and searched as one of three types:

- **no-bag** (no ``[...]``): exact I/L-normalized string plus every full-swap-table
  mass-equivalent variant; ``resolved_seq`` is set from ``orf.seq``.
- **searchable-bag**: the longest anchor is used as the AC seed; on hit the full pattern
  is verified with :func:`verify_pattern`; ``resolved_seq`` reflects genome order.
- **sub-floor** (anchors too short to seed reliably): bracket-stripped literal is registered
  as exact variants, ``order_unverified=True`` on every hit.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache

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

__all__ = [  # TODO: remove maybe?
    "ExactPeptideSearcher",
    "Hit",
    "PeptideMatch",
    "PeptideSearcher",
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
    for orig, repl in swaps:
        need = Counter(orig)
        if all(bag[a] >= n for a, n in need.items()):
            v = bag.copy()
            v.subtract(need)
            v += Counter(repl)
            variants.append(+v)  # drop zero/negative counts
    return variants


def verify_pattern(
    elements: list[str | Counter], seq: str, start: int, swaps: tuple[tuple[str, str], ...]
) -> int | None:
    """End index of the first full match of ``elements`` at ``start`` in ``seq`` (I/L-normalized).

    Anchors and bags accept a single mass-equivalent substitution per element, including
    variable-length replacements. Matching backtracks because a later element can rule out
    an earlier length choice.

    Parameters
    ----------
    elements : list[str | Counter]
        Pattern elements (anchors as strings, bags as Counters) to match in order.
    seq : str
        The I/L-normalized ORF sequence to search within.
    start : int
        Position in ``seq`` where matching should begin.
    swaps : tuple[tuple[str, str], ...]
        The mass-equivalent swap table from :func:`normalized_swaps`.

    Returns
    -------
    int | None
        The exclusive end index of the match, or ``None`` if no match begins at ``start``.
    """
    if not elements:
        return start
    elem, rest = elements[0], elements[1:]
    if isinstance(elem, str):
        for variant in _anchor_variants(elem, swaps):
            end = start + len(variant)
            if end <= len(seq) and seq[start:end] == variant:
                resolved = verify_pattern(rest, seq, end, swaps)
                if resolved is not None:
                    return resolved
        return None
    for variant in bag_variants(elem, swaps):
        end = start + sum(variant.values())
        if end <= len(seq) and Counter(seq[start:end]) == variant:
            resolved = verify_pattern(rest, seq, end, swaps)
            if resolved is not None:
                return resolved
    return None


def verify_prefix_backward(
    elements: list[str | Counter], seq: str, end: int, swaps: tuple[tuple[str, str], ...]
) -> int | None:
    """Start index of the first full match of ``elements`` ENDING at ``end`` in ``seq``.

    Mirror of :func:`verify_pattern` consuming elements right-to-left. Variable-length
    isobaric substitutions in anchors or bags before the seed are matched at their realized
    lengths, with backtracking across length choices.

    Parameters
    ----------
    elements : list[str | Counter]
        The pattern elements that precede the seed anchor, in forward order.
    seq : str
        The I/L-normalized ORF sequence.
    end : int
        The position the prefix must end at (the seed anchor's start).
    swaps : tuple[tuple[str, str], ...]
        The mass-equivalent swap table from :func:`normalized_swaps`.

    Returns
    -------
    int | None
        The start index of the matched prefix, or ``None`` if no match ends at ``end``.
    """
    if not elements:
        return end
    elem, rest = elements[-1], elements[:-1]
    if isinstance(elem, str):
        for variant in _anchor_variants(elem, swaps):
            start = end - len(variant)
            if start >= 0 and seq[start:end] == variant:
                resolved = verify_prefix_backward(rest, seq, start, swaps)
                if resolved is not None:
                    return resolved
        return None
    for variant in bag_variants(elem, swaps):
        start = end - sum(variant.values())
        if start >= 0 and Counter(seq[start:end]) == variant:
            resolved = verify_prefix_backward(rest, seq, start, swaps)
            if resolved is not None:
                return resolved
    return None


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


@dataclass(frozen=True)
class Hit:
    pattern: str  # the de novo Pattern (sequence_with_bags key) that matched
    orf: Orf
    aa_start: int
    match_len: int  # residues matched in the ORF (the realized window length)
    resolved_seq: str = ""  # orf.seq[aa_start : aa_start + match_len] — the genome-supported ordering
    order_unverified: bool = False  # True for sub-floor fallback patterns (literal order only)


@dataclass(frozen=True)
class _Exact:
    pattern: str
    klen: int
    order_unverified: bool


@dataclass(frozen=True)
class _Seed:
    pattern: str
    anchor_len: int
    seed_idx: int
    elements: tuple


class PeptideSearcher:
    """Aho-Corasick matcher over anchor-bag patterns with full-swap-table isobaric expansion.

    Three pattern classes share one automaton:

    - **no-bag** (no ``[...]``): registered as exact I/L-normalized strings plus every
      full-swap-table mass-equivalent variant — identical to the pre-anchor-bag behavior.
    - **searchable bagged**: the longest anchor (>= 4, or >= 3 spaced) is the AC seed; each
      seed hit triggers :func:`verify_pattern` over the candidate window.
    - **sub-floor bagged** (anchors too short to seed): the bracket-stripped literal ordering
      is registered as exact variants, tagged ``order_unverified``.

    Parameters
    ----------
    patterns : set[str]
        De novo patterns (``sequence_with_bags`` values; a no-bag pattern is just the sequence).
    isobaric : bool, optional
        Expand mass-equivalent variants (default ``True``); ``False`` matches exact only.
    min_seed : int | None, optional
        Minimum length of the seed anchor a bagged pattern needs to get genome-order
        resolution. ``None`` (default) keeps the matcher's built-in floors (longest anchor
        >= 4, or spaced primary >= 3). Set higher (e.g. 6) for genome-scale search: a longer
        seed matches the 6-frame genome far less often, so the per-window ``verify_pattern``
        cost drops by orders of magnitude. Bagged patterns whose longest anchor is below
        ``min_seed`` fall to the literal-order + isobaric fallback (tagged ``order_unverified``);
        no spectrum is dropped, only its bag order goes unverified.
    """

    def __init__(self, patterns: set[str], *, isobaric: bool = True, min_seed: int | None = None) -> None:  # noqa: C901, PLR0915
        string_swaps = build_swap_table() if isobaric else []
        self._swaps = tuple((normalize_il(orig), normalize_il(repl)) for orig, repl in string_swaps)
        entries: dict[str, list] = {}
        min_realized_len: int | None = None
        max_realized_len: int | None = None

        def include_bounds(lower: int, upper: int) -> None:
            nonlocal min_realized_len, max_realized_len
            min_realized_len = lower if min_realized_len is None else min(min_realized_len, lower)
            max_realized_len = upper if max_realized_len is None else max(max_realized_len, upper)

        def include_seeded_bounds(elements: list) -> None:
            lower = 0
            upper = 0
            for element in elements:
                if isinstance(element, str):
                    lengths = tuple(len(variant) for variant in _anchor_variants(element, self._swaps))
                else:
                    lengths = tuple(sum(variant.values()) for variant in bag_variants(element, self._swaps))
                lower += min(lengths)
                upper += max(lengths)
            include_bounds(lower, upper)

        def add_exact(literal: str, pattern: str, *, order_unverified: bool) -> None:
            norm = normalize_il(literal)
            keys = {norm}
            if isobaric:
                keys |= {normalize_il(v) for v in generate_variants(norm, string_swaps)}
            include_bounds(min(map(len, keys)), max(map(len, keys)))
            for k in keys:
                entries.setdefault(k, []).append(_Exact(pattern, len(k), order_unverified))

        def seedable(pat: str, elements: list) -> bool:
            if not is_searchable_pattern(pat):
                return False
            if min_seed is None:
                return True
            # genome-scale floor: only seed on a long-enough exact anchor; shorter-anchor
            # bagged patterns drop to the literal-order fallback below (order_unverified).
            longest = max((len(e) for e in elements if isinstance(e, str)), default=0)
            return longest >= min_seed

        for pat in patterns:
            elements = parse_pattern(pat)
            has_bag = any(isinstance(e, Counter) for e in elements)
            if not has_bag:
                add_exact(pat, pat, order_unverified=False)
            elif seedable(pat, elements):
                lengths = _compute_element_lengths(elements)
                seed = _select_seed_anchor(elements)
                if seed is not None:
                    seed_idx, anchor = seed
                else:
                    seed_idx, anchor, _offset = _select_seed_anchors_spaced(elements, lengths)[0]
                include_seeded_bounds(elements)
                key = normalize_il(anchor)
                for variant in _anchor_variants(key, self._swaps):
                    entries.setdefault(variant, []).append(_Seed(pat, len(variant), seed_idx, tuple(elements)))
            else:
                add_exact(pat.replace("[", "").replace("]", ""), pat, order_unverified=True)

        self._auto = ahocorasick.Automaton()
        for key, value in entries.items():
            self._auto.add_word(key, value)
        self._auto.make_automaton()
        self._min_realized_len = min_realized_len if min_realized_len is not None else 0
        self._max_realized_len = max_realized_len if max_realized_len is not None else 0

    @property
    def min_realized_len(self) -> int:
        """Minimum residue length any registered pattern can realize."""
        return self._min_realized_len

    @property
    def max_realized_len(self) -> int:
        """Maximum residue length any registered pattern can realize."""
        return self._max_realized_len

    def search(self, orfs: Iterable[Orf]) -> list[Hit]:
        hits: list[Hit] = []
        for orf in orfs:
            text = normalize_il(orf.seq)
            for end_idx, value in self._auto.iter(text):
                for entry in value:
                    if isinstance(entry, _Exact):
                        start = end_idx - entry.klen + 1
                        hits.append(
                            Hit(
                                entry.pattern,
                                orf,
                                start,
                                entry.klen,
                                orf.seq[start : start + entry.klen],
                                entry.order_unverified,
                            )
                        )
                    else:
                        seed_start = end_idx - entry.anchor_len + 1
                        elements = list(entry.elements)
                        end = verify_pattern(elements[entry.seed_idx :], text, seed_start, self._swaps)
                        if end is None:
                            continue
                        start = verify_prefix_backward(elements[: entry.seed_idx], text, seed_start, self._swaps)
                        if start is None:
                            continue
                        hits.append(
                            Hit(entry.pattern, orf, start, end - start, orf.seq[start:end], order_unverified=False)
                        )
        return hits
