"""Anchor-bag FASTA pattern matching.

Match partially-ordered peptide patterns against protein sequences.
Patterns use the anchor-bag representation where anchors are exact
sequences and bags are unordered multisets of amino acids.

Example
-------
>>> from pyprojroot import here
>>> from alphanovo.utils.anchor_bag_matcher import anchor_bag_search
>>> from alphanovo.utils.fasta_mapping import parse_fasta
>>> fasta = parse_fasta(here() / "tests/test_data/toy_proteome.fasta")
>>> not_found, p2prot, _ = anchor_bag_search(["PEPTIDE", "NOTFOUND"], fasta)
>>> sorted(not_found)
['NOTFOUND']
>>> sorted(p2prot.keys())
['PEPTIDE']
"""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from alphanovo.utils.fasta_mapping import scan_protein_slices
from alphanovo.utils.peptides import normalize_peptide_sequence

MASS_EQUIVALENCES: list[tuple[str, str]] = [
    ("N", "GG"),  # Asparagine <-> Gly-Gly (114.04 Da)
    ("Q", "AG"),  # Glutamine <-> Ala-Gly (128.06 Da)
]

SINGLE_TO_BAG: dict[str, Counter] = {aa: Counter(bag) for aa, bag in MASS_EQUIVALENCES}
BAG_TO_SINGLE: dict[frozenset[tuple[str, int]], str] = {
    frozenset(Counter(bag).items()): aa for aa, bag in MASS_EQUIVALENCES
}

MIN_ANCHOR_LENGTH = 4
MIN_SPACED_ANCHOR_LENGTH = 3

SEPARATOR = "|"
VERIFY_CHUNK_SIZE = 1 << 16
MAX_REFERENCE_RESIDUES = 100_000_000


type ExpansionType = Literal["original", "bag_collapsed", "anchor_expanded"]


@dataclass(frozen=True)
class PatternVariant:
    """A pattern variant with expansion tracking.

    Attributes:
        original_pattern: The original pattern string before expansion
        elements: Parsed pattern elements (tuple of str | Counter)
        expansion_type: Type of expansion applied
    """

    original_pattern: str
    elements: tuple  # tuple[str | Counter, ...]
    expansion_type: ExpansionType


def _flush_anchor(
    current_anchor: list[str],
    elements: list[str | Counter],
    normalizer: Callable[[str], str],
) -> None:
    """Flush accumulated anchor characters to elements list.

    Example:
        >>> anchor = ['P', 'E', 'P']
        >>> elements = []
        >>> _flush_anchor(anchor, elements, str.upper)
        >>> elements
        ['PEP']
        >>> anchor  # cleared after flush
        []
    """
    if current_anchor:
        anchor = normalizer("".join(current_anchor))
        elements.append(anchor)
        current_anchor.clear()


def parse_pattern(
    pattern: str,
    normalizer: Callable[[str], str] = normalize_peptide_sequence,
) -> list[str | Counter]:
    """Parse an anchor-bag pattern string into elements.

    Args:
        pattern: String like "[FL]ELIQQ[AM]" where brackets denote bags
                 (unordered multisets) and other characters are anchors
                 (exact sequences).
        normalizer: Function to normalize characters (default: I/L collapsing).
                    Applied to both anchor strings and bag characters.

    Returns:
        List of str (anchors) or Counter (bags).

    Raises:
        ValueError: If pattern has invalid syntax (unmatched brackets, nested brackets).

    Examples:
        >>> parse_pattern("[FL]ELIQQ[AM]")
        [Counter({'F': 1, 'I': 1}), 'EIIQQ', Counter({'A': 1, 'M': 1})]
        >>> parse_pattern("PEPTIDE")
        ['PEPTIDE']
        >>> parse_pattern("[ABC]")
        [Counter({'A': 1, 'B': 1, 'C': 1})]
    """
    if not pattern:
        return []

    elements: list[str | Counter] = []
    current_anchor: list[str] = []
    in_bag = False
    bag_chars: list[str] = []

    for char in pattern:
        if char == "[":
            if in_bag:
                raise ValueError("Nested brackets not allowed")
            _flush_anchor(current_anchor, elements, normalizer)
            in_bag = True
            bag_chars = []
        elif char == "]":
            if not in_bag:
                raise ValueError("Unmatched closing bracket")
            # Normalize bag characters before creating Counter
            normalized_bag_chars = [normalizer(c) for c in bag_chars]
            elements.append(Counter(normalized_bag_chars))
            in_bag = False
        elif in_bag:
            bag_chars.append(char)
        else:
            current_anchor.append(char)

    if in_bag:
        raise ValueError("Unmatched opening bracket")

    _flush_anchor(current_anchor, elements, normalizer)
    return elements


def render_pattern(elements: Iterable[str | Counter]) -> str:
    """Serialize a parsed pattern with the residues of each unordered bag sorted."""
    return "".join(part if isinstance(part, str) else "[" + "".join(sorted(part.elements())) + "]" for part in elements)


def element_width(element: str | Counter) -> int:
    """Count the residues of one ordered anchor or unordered bag.

    Example
    -------
    >>> from collections import Counter
    >>> from alphanovo.utils.anchor_bag_matcher import element_width
    >>> element_width("PEP"), element_width(Counter("GG"))
    (3, 2)
    """
    return len(element) if isinstance(element, str) else element.total()


def pattern_width(elements: Iterable[str | Counter]) -> int:
    """Count residues across ordered anchors and unordered bags."""
    return sum(map(element_width, elements))


def whole_pattern_match(elements: Iterable[str | Counter], sequence: str) -> bool:
    """Return whether the entire sequence matches the ordered anchors and bags.

    Example
    -------
    >>> from alphanovo.utils.anchor_bag_matcher import parse_pattern, whole_pattern_match
    >>> elements = parse_pattern("PE[TP]IDE")
    >>> whole_pattern_match(elements, "PETPIDE"), whole_pattern_match(elements, "PEAPIDE")
    (True, False)
    """
    offset = 0
    for element in elements:
        length = element_width(element)
        piece = sequence[offset : offset + length]
        if (piece if isinstance(element, str) else Counter(piece)) != element:
            return False
        offset += length
    return offset == len(sequence)


def _merge_adjacent_anchors(elements: list) -> list:
    """Merge adjacent string anchors into single anchors.

    After bag collapse, we might have ['PE', 'N', 'TIDE'] which should
    become ['PENTIDE'] for proper anchor-based matching.

    Args:
        elements: List of str (anchors) or Counter (bags)

    Returns:
        New list with adjacent strings merged

    Examples:
        >>> _merge_adjacent_anchors(['PE', 'N', 'TIDE'])
        ['PENTIDE']
        >>> _merge_adjacent_anchors(['AB', Counter({'X': 1}), 'CD', 'EF'])
        ['AB', Counter({'X': 1}), 'CDEF']
        >>> _merge_adjacent_anchors([Counter({'A': 1}), Counter({'B': 1})])
        [Counter({'A': 1}), Counter({'B': 1})]
    """
    if not elements:
        return elements

    merged: list = []
    current_anchor_parts: list[str] = []

    for elem in elements:
        if isinstance(elem, str):
            current_anchor_parts.append(elem)
        else:
            if current_anchor_parts:
                merged.append("".join(current_anchor_parts))
                current_anchor_parts = []
            merged.append(elem)

    if current_anchor_parts:
        merged.append("".join(current_anchor_parts))

    return merged


def expand_pattern_variants(
    original_pattern: str,
    elements: list,
) -> list[PatternVariant]:
    """Expand a parsed pattern into all mass-equivalent variants.

    Generates variants by:
    1. Collapsing bags that match mass equivalences: [GG] -> N, [AG] -> Q
    2. Expanding anchor positions that match: N -> [GG], Q -> [AG]

    Args:
        original_pattern: Original pattern string
        elements: Parsed elements from parse_pattern()

    Returns:
        List of PatternVariant objects, always including the original.

    Examples:
        >>> elems = parse_pattern("PE[GG]TIDE")
        >>> variants = expand_pattern_variants("PE[GG]TIDE", elems)
        >>> len(variants)  # Original + collapsed
        2
        >>> elems = parse_pattern("PENTIDE")
        >>> variants = expand_pattern_variants("PENTIDE", elems)
        >>> len(variants)  # Original + expanded
        2
    """
    variants: list[PatternVariant] = []

    # Always include original
    variants.append(
        PatternVariant(
            original_pattern=original_pattern,
            elements=tuple(elements),
            expansion_type="original",
        )
    )

    # Generate single-substitution variants
    for elem_idx, elem in enumerate(elements):
        if isinstance(elem, Counter):
            # Bag collapse: [GG] -> N, [AG] -> Q
            bag_key = frozenset(elem.items())
            if bag_key not in BAG_TO_SINGLE:
                continue
            single_aa = BAG_TO_SINGLE[bag_key]

            # Build new elements with bag replaced by single AA
            new_elements = [*elements[:elem_idx], single_aa, *elements[elem_idx + 1 :]]
            # Merge adjacent anchors
            new_elements = _merge_adjacent_anchors(new_elements)

            variants.append(
                PatternVariant(
                    original_pattern=original_pattern,
                    elements=tuple(new_elements),
                    expansion_type="bag_collapsed",
                )
            )
        else:
            # Anchor expansion: N -> [GG], Q -> [AG]
            anchor = elem
            for pos, char in enumerate(anchor):
                if char not in SINGLE_TO_BAG:
                    continue
                bag = SINGLE_TO_BAG[char]

                # Split anchor (already normalized from parse_pattern)
                before = anchor[:pos] if pos > 0 else None
                after = anchor[pos + 1 :] if pos + 1 < len(anchor) else None

                # Build new elements fragment
                new_elem_fragment: list = []
                if before:
                    new_elem_fragment.append(before)
                new_elem_fragment.append(bag)
                if after:
                    new_elem_fragment.append(after)

                new_elements = elements[:elem_idx] + new_elem_fragment + elements[elem_idx + 1 :]

                variants.append(
                    PatternVariant(
                        original_pattern=original_pattern,
                        elements=tuple(new_elements),
                        expansion_type="anchor_expanded",
                    )
                )

    return variants


@dataclass(frozen=True, slots=True)
class PatternMatch:
    """A match of an anchor-bag pattern in a protein."""

    protein_id: str
    start: int
    end: int


def pattern_element_lengths(elements: list[str | Counter]) -> list[int]:
    """Return the residue count of each ordered anchor or unordered bag in a pattern."""
    return [element_width(element) for element in elements]


def _select_seed_anchor(elements: list[str | Counter]) -> tuple[int, str] | None:
    """Select the longest anchor >= MIN_ANCHOR_LENGTH as seed for matching.

    Returns:
        Tuple of (element_index, anchor_string) or None if no valid anchor
    """
    best_idx: int | None = None
    best_anchor: str | None = None
    best_len = 0

    for i, elem in enumerate(elements):
        if isinstance(elem, str) and len(elem) > best_len:
            best_idx = i
            best_anchor = elem
            best_len = len(elem)

    # Require anchor >= MIN_ANCHOR_LENGTH
    if best_len < MIN_ANCHOR_LENGTH or best_idx is None or best_anchor is None:
        return None

    return (best_idx, best_anchor)


def _select_seed_anchors_spaced(
    elements: list[str | Counter],
    lengths: list[int],
) -> list[tuple[int, str, int]] | None:
    """Select anchors for spaced matching when no single anchor >= MIN_ANCHOR_LENGTH.

    For patterns where total resolved positions >= MIN_ANCHOR_LENGTH but no single
    anchor meets the threshold, this function extracts all anchors with their
    offsets for multi-seed matching.

    Args:
        elements: Parsed pattern (list of str anchors or Counter bags)
        lengths: Pre-computed lengths of each element

    Returns:
        List of (element_index, anchor_string, offset_from_start) sorted by
        anchor length (longest first), or None if requirements not met.

    Requirements:
        - Total resolved positions >= MIN_ANCHOR_LENGTH (4)
        - Primary (longest) anchor length >= MIN_SPACED_ANCHOR_LENGTH (3)
    """
    anchors: list[tuple[int, str, int]] = []
    offset = 0

    for i, elem in enumerate(elements):
        if isinstance(elem, str):
            anchors.append((i, elem, offset))
        offset += lengths[i]

    # Check total resolved positions
    total_resolved = sum(len(a[1]) for a in anchors)
    if total_resolved < MIN_ANCHOR_LENGTH:
        return None

    # Sort by length (longest first) for primary seed selection
    anchors.sort(key=lambda x: -len(x[1]))

    # Require primary anchor >= MIN_SPACED_ANCHOR_LENGTH
    if len(anchors[0][1]) < MIN_SPACED_ANCHOR_LENGTH:
        return None

    return anchors


def is_searchable_pattern(
    pattern: str,
    normalizer: Callable[[str], str] = normalize_peptide_sequence,
) -> bool:
    """Check if a pattern has sufficient anchor length to be searchable.

    A pattern is searchable if it has either:
    - A single anchor >= MIN_ANCHOR_LENGTH (4), or
    - Total resolved >= MIN_ANCHOR_LENGTH (4) AND longest anchor >= MIN_SPACED_ANCHOR_LENGTH (3)

    Args:
        pattern: Anchor-bag pattern string like "PE[IPT]DE"
        normalizer: Function to normalize characters (default: I/L collapsing)

    Returns:
        True if pattern can be searched, False otherwise
    """
    elements = parse_pattern(pattern, normalizer)
    if not elements:
        return False

    # Check for standard matching (single anchor >= 4)
    if _select_seed_anchor(elements) is not None:
        return True

    # Check for spaced matching (multiple anchors with longest >= 3)
    lengths = pattern_element_lengths(elements)
    return _select_seed_anchors_spaced(elements, lengths) is not None


@dataclass(slots=True)
class FlatProteome:
    """Every protein concatenated into one uint8 buffer, separated by ``|``.

    ``|`` is not an amino acid, so no anchor or bag can match across a protein
    boundary and any candidate window straddling one fails on the separator byte.
    The buffer ends with ``pad + 1`` separators, so a window of up to ``pad``
    bytes starting at any residue can be read without a bounds check;
    ``find_anchor_positions`` and ``match_pattern`` assert that ``pad`` covers
    their longest anchor or pattern. Global offsets ascend in FASTA order and
    within each protein, so ``match_pattern`` with ``find_any`` returns the
    first match in FASTA order.

    Attributes
    ----------
    buffer : numpy.ndarray
        uint8 view of every normalized sequence joined by ``|``, ending with
        ``pad + 1`` separators.
    protein_ids : list[str]
        Protein IDs in FASTA order.
    protein_starts : numpy.ndarray
        Global offset of each protein's first residue, ascending.
    residue_counts : numpy.ndarray
        Occurrence count per byte value over the buffer (length 256).
    pad : int
        Number of extra trailing separators; the longest pattern this
        proteome can be searched for.
    """

    buffer: np.ndarray
    protein_ids: list[str]
    protein_starts: np.ndarray
    residue_counts: np.ndarray
    pad: int


def build_flat_proteome(
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_peptide_sequence,
    *,
    pad: int,
) -> FlatProteome:
    """Flatten a FASTA into a separator-delimited uint8 buffer.

    Parameters
    ----------
    fasta : dict[str, str]
        Mapping of protein ID to sequence.
    normalizer : Callable[[str], str], optional
        Applied to each sequence before concatenation.
    pad : int
        Extra separators appended after the terminating one, so the buffer
        ends with ``pad + 1`` separators. Must be at least the longest pattern
        length so verification never reads past the end;
        ``find_anchor_positions`` and ``match_pattern`` assert this.

    Returns
    -------
    FlatProteome
        Buffer, protein IDs in FASTA order, each protein's start offset,
        per-byte residue counts, and the stored ``pad``.
    """
    sequences = [normalizer(seq) for seq in fasta.values()]
    spans = np.fromiter((len(seq) + 1 for seq in sequences), dtype=np.int64, count=len(sequences))
    protein_starts = np.concatenate(([0], np.cumsum(spans)[:-1])) if sequences else np.zeros(0, dtype=np.int64)
    text = SEPARATOR.join(sequences) + SEPARATOR * (pad + 1)
    buffer = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    return FlatProteome(buffer, list(fasta), protein_starts, np.bincount(buffer, minlength=256), pad)


def _split_by_char(starts: np.ndarray, chars: np.ndarray, needed: list[int]) -> list[tuple[int, np.ndarray]]:
    """Partition ``starts`` by ``chars``, preserving ascending order.

    One stable argsort plus contiguous slices. numpy's stable sort on uint8
    keys is a radix sort, so the cost is O(n) rather than the O(n * children)
    of one comparison pass per child.
    """
    order = np.argsort(chars, kind="stable")
    sorted_chars = chars[order]
    wanted = np.asarray(needed, dtype=np.uint8)
    lows = np.searchsorted(sorted_chars, wanted, side="left")
    highs = np.searchsorted(sorted_chars, wanted, side="right")
    return [
        (ch, starts[order[lo:hi]]) for ch, lo, hi in zip(needed, lows.tolist(), highs.tolist(), strict=True) if hi > lo
    ]


def find_anchor_positions(anchors: list[str], flat: FlatProteome) -> dict[str, np.ndarray]:
    """Locate every anchor by refining candidate positions one byte at a time.

    Anchors are grouped by shared prefix (an implicit prefix trie — none is
    built), so anchors sharing a prefix share each refinement step. Only depth
    0 reads the whole proteome; every deeper step touches just that group's
    surviving candidates. Every split is a stable partition of an ascending
    array, so the returned position arrays are ascending.

    Parameters
    ----------
    anchors : list[str]
        Anchor strings to locate.
    flat : FlatProteome
        Flattened proteome to search.

    Returns
    -------
    dict[str, numpy.ndarray]
        Anchor to ascending array of global start offsets. Anchors that do not
        occur are absent.
    """
    if not anchors:
        return {}

    buffer = flat.buffer
    anchor_length_max = max(len(anchor) for anchor in anchors)
    assert flat.pad >= anchor_length_max, f"pad {flat.pad} < longest anchor length {anchor_length_max}"
    assert buffer.size - anchor_length_max <= np.iinfo(np.int32).max, (
        f"proteome buffer ({buffer.size} bytes) exceeds int32 candidate index; arange would wrap silently"
    )
    positions: dict[str, np.ndarray] = {}
    stack: list[tuple[np.ndarray, list[str], int]] = [
        (np.arange(buffer.size - anchor_length_max, dtype=np.int32), list(anchors), 0)
    ]

    while stack:
        candidates, group, depth = stack.pop()
        longer: list[str] = []
        for anchor in group:
            if len(anchor) > depth:
                longer.append(anchor)
            elif candidates.size:
                positions[anchor] = candidates
        if not longer or candidates.size == 0:
            continue

        by_next: dict[int, list[str]] = {}
        for anchor in longer:
            by_next.setdefault(ord(anchor[depth]), []).append(anchor)

        chars = buffer[candidates + depth]
        for char, subset in _split_by_char(candidates, chars, list(by_next)):
            if subset.size:
                stack.append((subset, by_next[char], depth + 1))

    return positions


@dataclass(slots=True)
class PreparedPattern:
    """A pattern reduced to the steps needed to verify it with numpy.

    The seed element is skipped during verification: its occurrences came from
    ``find_anchor_positions``, so it is known to match. Every other exact residue
    becomes a single byte comparison against the flat buffer, ordered by
    increasing proteome frequency so the most selective residue prunes first.
    Bags come last, the only step that reads more than one byte per candidate.
    """

    total_length: int
    seed_anchor: str
    seed_offset: int
    residue_steps: list[tuple[int, int]]
    bag_steps: list[tuple[int, int, np.ndarray]]


def select_seed(elements: list[str | Counter], lengths: list[int]) -> tuple[int, str, int] | None:
    """Return ``(element_index, anchor, offset_from_pattern_start)`` for the seed.

    The seed is the anchor whose occurrences are looked up via
    ``find_anchor_positions``; every other resolved residue is verified
    directly against the buffer.

    Parameters
    ----------
    elements : list[str | Counter]
        Parsed pattern from :func:`parse_pattern`.
    lengths : list[int]
        Residue length of each element, aligned with ``elements``.

    Returns
    -------
    tuple[int, str, int] | None
        ``None`` when the pattern is not searchable (see
        :func:`is_searchable_pattern`).
    """
    seed = _select_seed_anchor(elements)
    if seed is not None:
        index = seed[0]
        return index, seed[1], sum(lengths[:index])
    spaced = _select_seed_anchors_spaced(elements, lengths)
    if spaced is None:
        return None
    index, anchor, offset = spaced[0]
    return index, anchor, offset


def prepare_pattern(elements: list[str | Counter], residue_counts: np.ndarray) -> PreparedPattern | None:
    """Choose a seed anchor and reduce the remaining elements to numpy steps.

    Parameters
    ----------
    elements : list[str | Counter]
        Parsed pattern from :func:`parse_pattern`.
    residue_counts : numpy.ndarray
        Occurrence count per byte value, from :attr:`FlatProteome.residue_counts`,
        used to check the rarest residue first.

    Returns
    -------
    PreparedPattern | None
        ``None`` when the pattern is not searchable (see
        :func:`is_searchable_pattern`).
    """
    lengths = pattern_element_lengths(elements)
    seed = select_seed(elements, lengths)
    if seed is None:
        return None
    seed_index, seed_anchor, seed_offset = seed

    residue_steps: list[tuple[int, int]] = []
    bag_steps: list[tuple[int, int, np.ndarray]] = []
    offset = 0
    for index, (element, length) in enumerate(zip(elements, lengths, strict=True)):
        if index == seed_index:
            pass
        elif isinstance(element, str):
            residue_steps.extend((offset + position, ord(residue)) for position, residue in enumerate(element))
        else:
            bag = "".join(sorted(element.elements()))
            bag_steps.append((offset, length, np.frombuffer(bag.encode("ascii"), dtype=np.uint8)))
        offset += length

    residue_steps.sort(key=lambda step: residue_counts[step[1]])
    return PreparedPattern(sum(lengths), seed_anchor, seed_offset, residue_steps, bag_steps)


def _candidate_starts(prepared: PreparedPattern, positions: dict[str, np.ndarray]) -> np.ndarray:
    """Pattern-start offsets implied by the seed anchor's occurrences."""
    seed_positions = positions.get(prepared.seed_anchor)
    if seed_positions is None:
        return np.empty(0, dtype=np.int32)
    starts = seed_positions - prepared.seed_offset
    return starts[starts >= 0]


def _verify(prepared: PreparedPattern, starts: np.ndarray, buffer: np.ndarray) -> np.ndarray:
    """Reduce candidate starts to those where the whole pattern matches.

    Residues are checked one at a time with the candidate array pruned after
    each, rarest first, so later comparisons typically touch far fewer
    candidates.
    """
    for offset, residue in prepared.residue_steps:
        if starts.size == 0:
            return starts
        starts = starts[buffer[starts + offset] == residue]

    for offset, length, bag in prepared.bag_steps:
        if starts.size == 0:
            return starts
        window = buffer[starts[:, None] + (offset + np.arange(length))]
        window.sort(axis=1)
        starts = starts[(window == bag).all(axis=1)]

    return starts


def match_pattern(
    elements: list[str | Counter],
    positions: dict[str, np.ndarray],
    flat: FlatProteome,
    *,
    find_any: bool = False,
) -> list[PatternMatch]:
    """Match an anchor-bag pattern against a flattened proteome.

    Parameters
    ----------
    elements : list[str | Counter]
        Parsed pattern from :func:`parse_pattern`.
    positions : dict[str, numpy.ndarray]
        Anchor positions from :func:`find_anchor_positions`.
    flat : FlatProteome
        Flattened proteome to search.
    find_any : bool, optional
        Stop at the first match. Candidates are consumed in ascending order, so
        the match returned is the first one in FASTA order.

    Returns
    -------
    list[PatternMatch]
        One entry per match, ordered by protein then position.
    """
    prepared = prepare_pattern(elements, flat.residue_counts) if elements else None
    if prepared is None:
        return []
    assert prepared.total_length <= flat.pad, f"pad {flat.pad} < pattern length {prepared.total_length}"

    starts = _candidate_starts(prepared, positions)
    if starts.size == 0:
        return []

    survivors: list[np.ndarray] = []
    for lo in range(0, starts.size, VERIFY_CHUNK_SIZE):
        chunk = _verify(prepared, starts[lo : lo + VERIFY_CHUNK_SIZE], flat.buffer)
        if chunk.size:
            survivors.append(chunk[:1] if find_any else chunk)
            if find_any:
                break
    if not survivors:
        return []
    starts = np.concatenate(survivors)

    protein_index = np.searchsorted(flat.protein_starts, starts, side="right") - 1
    return [
        PatternMatch(
            flat.protein_ids[index],
            start - int(flat.protein_starts[index]),
            start - int(flat.protein_starts[index]) + prepared.total_length,
        )
        for start, index in zip(starts.tolist(), protein_index.tolist(), strict=True)
    ]


def _build_patterns_to_match(
    parsed: dict[str, list],
    *,
    expand: bool,
) -> list[tuple[str, list]]:
    """Build list of (original_pattern, elements) tuples to match."""
    if not expand:
        return list(parsed.items())

    patterns_to_match: list[tuple[str, list]] = []
    for pattern_str, elements in parsed.items():
        variants = expand_pattern_variants(pattern_str, elements)
        patterns_to_match.extend((v.original_pattern, list(v.elements)) for v in variants)
    return patterns_to_match


def _collect_seed_anchors(patterns_to_match: Iterable[tuple[object, list]]) -> set[str]:
    """The anchors needing indexed positions: one seed per searchable pattern.

    Only seeds are indexed. Every other resolved residue is a known byte at a
    known offset, so it is cheaper to read it from the buffer than to intersect
    occurrence arrays.
    """
    seeds: set[str] = set()
    for _pattern, elements in patterns_to_match:
        seed = select_seed(elements, pattern_element_lengths(elements))
        if seed is not None:
            seeds.add(seed[1])
    return seeds


def prepare_pattern_search[K](
    patterns: Sequence[tuple[K, list[str | Counter]]], *, find_any: bool = False
) -> Callable[[dict[str, str]], Iterator[tuple[K, list[PatternMatch]]]]:
    """Prepare parsed patterns once for searching several reference chunks.

    Seed anchors and the buffer padding depend only on the patterns, so they are
    derived here and reused for every chunk, including chunks searched by forked
    worker processes.

    Parameters
    ----------
    patterns : Sequence[tuple[K, list[str | Counter]]]
        A caller-chosen key and the elements from :func:`parse_pattern` per pattern.
    find_any : bool, optional
        Stop at the first match of each pattern in a chunk.

    Returns
    -------
    Callable
        Takes the proteins of one chunk, IDs mapped to normalized sequences, and
        yields ``(key, matches)`` for every pattern in input order. ``matches`` is
        empty when the chunk does not contain the pattern.

    Example
    -------
    >>> from alphanovo.utils.anchor_bag_matcher import parse_pattern, prepare_pattern_search
    >>> search = prepare_pattern_search([(7, parse_pattern("P[EP]TIDE"))])
    >>> [(key, [match.protein_id for match in matches]) for key, matches in search({"P1": "MPEPTIDEK"})]
    [(7, ['P1'])]
    >>> list(search({"P2": "MKWWWK"}))
    [(7, [])]
    """
    seeds = sorted(_collect_seed_anchors(patterns))
    pad = max((sum(pattern_element_lengths(elements)) for _key, elements in patterns), default=0)

    def search(proteins: dict[str, str]) -> Iterator[tuple[K, list[PatternMatch]]]:
        flat = build_flat_proteome(proteins, str, pad=pad)
        positions = find_anchor_positions(seeds, flat)
        for key, elements in patterns:
            yield key, match_pattern(elements, positions, flat, find_any=find_any)

    return search


def _reference_chunks(
    fasta: dict[str, str], max_reference_residues: int, normalizer: Callable[[str], str]
) -> Iterator[dict[str, str]]:
    """Split the reference at protein boundaries, accounting for separator bytes."""
    chunk: dict[str, str] = {}
    chunk_size = 0
    for protein_id, sequence in fasta.items():
        normalized_sequence = normalizer(sequence)
        protein_size = len(normalized_sequence) + 1
        if protein_size > max_reference_residues:
            raise ValueError(f"Protein {protein_id!r} exceeds max_reference_residues={max_reference_residues}")
        if chunk_size + protein_size > max_reference_residues:
            yield chunk
            chunk, chunk_size = {}, 0

        chunk[protein_id] = normalized_sequence
        chunk_size += protein_size

    if chunk:
        yield chunk


def anchor_bag_search(  # noqa: PLR0913 -- separate matching options from the reference-memory limit
    patterns: Iterable[str],
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_peptide_sequence,
    *,
    expand_mass_equivalents: bool = False,
    find_any: bool = False,
    max_reference_residues: int = MAX_REFERENCE_RESIDUES,
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
    """Search anchor-bag patterns in a FASTA.

    Parameters
    ----------
    patterns : Iterable[str]
        Anchor-bag patterns such as ``[FL]ELIQQ[AM]``.
    fasta : dict[str, str]
        Protein IDs mapped to sequences, in reference order.
    normalizer : Callable[[str], str], optional
        Applied to patterns and proteins; default collapses I/L. Pass ``str``
        to preserve sequence characters.
    expand_mass_equivalents : bool, optional
        Expand GG/N and AG/Q alternatives within patterns.
    find_any : bool, optional
        Return only the first matching protein per expanded pattern variant.
    max_reference_residues : int, optional
        Positive maximum reference chunk size, counting normalized residues and
        one separator per protein. Proteins remain intact; a protein exceeding
        this limit raises ``ValueError``. Every required chunk is searched.

    Returns
    -------
    tuple[set[str], dict[str, set[str]], dict[str, set[str]]]
        Unmatched patterns, pattern-to-protein matches and protein-to-pattern
        matches, preserving the same matching rules across reference chunks.
    """
    patterns_list = list(patterns)
    if not patterns_list:
        return set(), {}, {}

    pattern_to_proteins: dict[str, set[str]] = {}
    protein_to_patterns: dict[str, set[str]] = {}
    for original_pattern, matches in _pattern_matches(
        patterns_list,
        fasta,
        normalizer,
        expand=expand_mass_equivalents,
        find_any=find_any,
        max_reference_residues=max_reference_residues,
    ):
        matched_proteins = {m.protein_id for m in matches}
        pattern_to_proteins.setdefault(original_pattern, set()).update(matched_proteins)
        for prot_id in matched_proteins:
            protein_to_patterns.setdefault(prot_id, set()).add(original_pattern)

    not_found = set(patterns_list) - set(pattern_to_proteins)
    return not_found, pattern_to_proteins, protein_to_patterns


def anchor_bag_locations(
    patterns: Iterable[str],
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_peptide_sequence,
) -> dict[str, list[PatternMatch]]:
    """Every match of each anchor-bag pattern, with its protein and position.

    Answers where :func:`anchor_bag_search` finds each pattern. Positions index the
    protein sequence, so the normalizer must keep sequence lengths.

    Parameters
    ----------
    patterns : Iterable[str]
        Anchor-bag patterns such as ``[FL]ELIQQ[AM]``.
    fasta : dict[str, str]
        Protein IDs mapped to sequences, in reference order.
    normalizer : Callable[[str], str], optional
        Applied to patterns and proteins; default collapses I/L.

    Returns
    -------
    dict[str, list[PatternMatch]]
        Matched patterns mapped to their matches in reference order, then by position.

    Example
    -------
    >>> from alphanovo.utils.anchor_bag_matcher import anchor_bag_locations
    >>> anchor_bag_locations(["P[EP]TIDE", "W[AW]W"], {"P1": "MPEPTIDEK", "P2": "MKPPETIDE"})
    {'P[EP]TIDE': [PatternMatch(protein_id='P1', start=1, end=8), PatternMatch(protein_id='P2', start=2, end=9)]}
    """
    patterns_list = list(dict.fromkeys(patterns))
    if not patterns_list:
        return {}
    locations: dict[str, list[PatternMatch]] = {}
    for original_pattern, matches in _pattern_matches(
        patterns_list, fasta, normalizer, expand=False, find_any=False, max_reference_residues=MAX_REFERENCE_RESIDUES
    ):
        locations.setdefault(original_pattern, []).extend(matches)
    return locations


def _pattern_matches(  # noqa: PLR0913 -- the matching options of anchor_bag_search
    patterns: list[str],
    fasta: dict[str, str],
    normalizer: Callable[[str], str],
    *,
    expand: bool,
    find_any: bool,
    max_reference_residues: int,
) -> Iterator[tuple[str, list[PatternMatch]]]:
    """Yield each pattern's matches per reference chunk; with ``find_any`` a matched pattern leaves the search."""
    parsed = {p: parse_pattern(p, normalizer) for p in patterns}
    patterns_to_match = _build_patterns_to_match(parsed, expand=expand)
    pattern_length_max = max(sum(pattern_element_lengths(elements)) for _pattern, elements in patterns_to_match)
    if max_reference_residues + pattern_length_max > np.iinfo(np.int32).max:
        raise ValueError("Reference chunk size and pattern padding exceed the int32 position index")

    for chunk in _reference_chunks(fasta, max_reference_residues, normalizer):
        search = prepare_pattern_search(patterns_to_match, find_any=find_any)
        pending = []
        for (original_pattern, elements), (_, matches) in zip(patterns_to_match, search(chunk), strict=True):
            if not matches or not find_any:
                pending.append((original_pattern, elements))
            if matches:
                yield original_pattern, matches

        patterns_to_match = pending
        if not patterns_to_match:
            break


def anchor_bag_matches(
    patterns: Iterable[str],
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_peptide_sequence,
    workers: int = 1,
) -> set[str]:
    """Return the anchor-bag patterns that match any protein.

    Answers the membership question of :func:`anchor_bag_search` and splits the
    reference across forked processes; a pattern matches when any slice matches.

    Parameters
    ----------
    patterns : Iterable[str]
        Anchor-bag patterns such as ``[FL]ELIQQ[AM]``.
    fasta : dict[str, str]
        Protein IDs mapped to sequences.
    normalizer : Callable[[str], str], optional
        Applied to patterns and proteins; default collapses I/L.
    workers : int, optional
        Processes searching disjoint slices of the reference.

    Returns
    -------
    set[str]
        Patterns with at least one match.

    Example
    -------
    >>> from alphanovo.utils.anchor_bag_matcher import anchor_bag_matches
    >>> sorted(anchor_bag_matches(["P[EP]TIDE", "W[AW]W"], {"P1": "MPEPTIDEK", "P2": "MPPETIDE"}, workers=2))
    ['P[EP]TIDE']
    """
    patterns_list = list(dict.fromkeys(patterns))
    if not patterns_list or not fasta:
        return set()

    def matched_patterns(proteins: list[tuple[str, str]]) -> set[str]:
        _, pattern_to_proteins, _ = anchor_bag_search(patterns_list, dict(proteins), normalizer, find_any=True)
        return set(pattern_to_proteins)

    return set().union(*scan_protein_slices(matched_patterns, list(fasta.items()), workers))
