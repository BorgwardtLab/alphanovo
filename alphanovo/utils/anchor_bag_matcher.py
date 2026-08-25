"""Anchor-bag pattern primitives shared by the fixed-mass matcher.

Parses anchor-bag patterns (anchors are exact sequences, brackets are unordered
multisets), decides pattern searchability, and locates exact anchor strings in a
flattened proteome via a prefix-trie descent.

Example
-------
>>> from alphanovo.utils.anchor_bag_matcher import build_flat_proteome, find_anchor_positions
>>> flat = build_flat_proteome({"P1": "XYZPEPTIDE"})
>>> find_anchor_positions(["PEPTIDE"], flat)["PEPTIDE"].tolist()
[3]
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from alphanovo.utils.peptides import normalize_peptide_sequence

MIN_ANCHOR_LENGTH = 4
MIN_SPACED_ANCHOR_LENGTH = 3

SEPARATOR = "|"


def normalize_il(s: str) -> str:
    """Normalize peptide by trimming, uppercasing, and collapsing I/L.

    I/L are indistinguishable by mass spectrometry, so this enables
    I/L-agnostic matching of peptide sequences.
    """
    return normalize_peptide_sequence(s, il_canonical="I")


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
    normalizer: Callable[[str], str] = normalize_il,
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


def _compute_element_lengths(elements: list[str | Counter]) -> list[int]:
    """Compute length of each element (anchor length or bag size)."""
    lengths = []
    for elem in elements:
        if isinstance(elem, str):
            lengths.append(len(elem))
        else:  # Counter
            lengths.append(sum(elem.values()))
    return lengths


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
    normalizer: Callable[[str], str] = normalize_il,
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
    lengths = _compute_element_lengths(elements)
    return _select_seed_anchors_spaced(elements, lengths) is not None


@dataclass(slots=True)
class FlatProteome:
    """Every protein concatenated into one uint8 buffer, separated by ``|``.

    ``|`` is not an amino acid, so no anchor or bag can match across a protein
    boundary and any candidate window straddling one fails on the separator byte.
    The buffer is padded at the end so a window starting at the last residue can
    be read without a bounds check. Global offsets ascend in FASTA order and
    within each protein, which is what makes ``find_any`` deterministic.
    """

    buffer: np.ndarray
    protein_ids: list[str]
    protein_starts: np.ndarray
    residue_frequency: np.ndarray


def build_flat_proteome(
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_il,
    pad: int = 0,
) -> FlatProteome:
    """Flatten a FASTA into a separator-delimited uint8 buffer.

    Parameters
    ----------
    fasta : dict[str, str]
        Mapping of protein ID to sequence.
    normalizer : Callable[[str], str]
        Applied to each sequence before concatenation.
    pad : int
        Number of trailing separators, which must be at least the longest
        pattern length so verification never reads past the end.

    Returns
    -------
    FlatProteome
        Buffer, protein IDs in FASTA order, and each protein's start offset.
    """
    sequences = [normalizer(seq) for seq in fasta.values()]
    spans = np.fromiter((len(seq) + 1 for seq in sequences), dtype=np.int64, count=len(sequences))
    protein_starts = np.concatenate(([0], np.cumsum(spans)[:-1])) if sequences else np.zeros(0, dtype=np.int64)
    text = SEPARATOR.join(sequences) + SEPARATOR * (pad + 1)
    buffer = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    return FlatProteome(buffer, list(fasta), protein_starts, np.bincount(buffer, minlength=256))


def _split_by_char(positions: np.ndarray, chars: np.ndarray, needed: list[int]) -> list[tuple[int, np.ndarray]]:
    """Partition ``positions`` by ``chars``, preserving ascending order.

    One stable argsort plus contiguous slices, so the cost is O(n) rather than
    the O(n * children) of one comparison pass per child.
    """
    order = np.argsort(chars, kind="stable")
    sorted_chars = chars[order]
    wanted = np.asarray(needed, dtype=np.uint8)
    lows = np.searchsorted(sorted_chars, wanted)
    highs = np.searchsorted(sorted_chars, wanted, side="right")
    return [
        (ch, positions[order[lo:hi]])
        for ch, lo, hi in zip(needed, lows.tolist(), highs.tolist(), strict=True)
        if hi > lo
    ]


def find_anchor_positions(anchors: list[str], flat: FlatProteome) -> dict[str, np.ndarray]:
    """Locate every anchor in the proteome by descending a prefix trie with numpy.

    Anchors sharing a prefix share the descent, so the whole set costs a few
    passes over the proteome instead of one Python iteration per occurrence.
    Every split is a stable partition of an ascending array, so the returned
    position arrays are ascending.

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
    longest = max(len(anchor) for anchor in anchors)
    positions: dict[str, np.ndarray] = {}
    stack: list[tuple[np.ndarray, list[str], int]] = [
        (np.arange(buffer.size - longest, dtype=np.int32), list(anchors), 0)
    ]

    while stack:
        candidates, group, depth = stack.pop()
        longer: list[str] = []
        for anchor in group:
            if len(anchor) != depth:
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
