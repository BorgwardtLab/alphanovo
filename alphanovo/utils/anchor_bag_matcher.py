"""Anchor-bag FASTA pattern matching.

Match partially-ordered peptide patterns against protein sequences.
Patterns use the anchor-bag representation where anchors are exact
sequences and bags are unordered multisets of amino acids.

Example
-------
>>> from alphanovo.utils.anchor_bag_matcher import anchor_bag_search
>>> patterns = ["[FL]ELIQQ[AM]", "PEPTIDE"]
>>> not_found, p2prot, prot2p = anchor_bag_search(patterns, "proteome.fasta")
>>> print(f"Found {len(p2prot)} patterns in proteins")
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import ahocorasick

from alphanovo.utils.fasta_mapping import parse_fasta


def _identity(s: str) -> str:
    """Identity function for normalization."""
    return s


def normalize_il(s: str) -> str:
    """Normalize peptide by trimming, uppercasing, and collapsing I/L.

    I/L are indistinguishable by mass spectrometry, so this enables
    I/L-agnostic matching of peptide sequences.
    """
    return s.strip().upper().replace("L", "I")


def _flush_anchor(
    current_anchor: list[str],
    elements: list[str | Counter],
    normalizer: Callable[[str], str],
) -> None:
    """Flush accumulated anchor characters to elements list."""
    if current_anchor:
        anchor = normalizer("".join(current_anchor))
        elements.append(anchor)
        current_anchor.clear()


def parse_pattern(
    pattern: str,
    normalizer: Callable[[str], str] | None = None,
) -> list[str | Counter]:
    """Parse an anchor-bag pattern string into elements.

    Args:
        pattern: String like "[FL]ELIQQ[AM]" where brackets denote bags
                 (unordered multisets) and other characters are anchors
                 (exact sequences).
        normalizer: Optional function to normalize characters (e.g., I/L collapsing).
                    Applied to both anchor strings and bag characters.

    Returns:
        List of str (anchors) or Counter (bags).

    Raises:
        ValueError: If pattern has invalid syntax (unmatched brackets, nested brackets).

    Examples:
        >>> parse_pattern("[FL]ELIQQ[AM]")
        [Counter({'F': 1, 'L': 1}), 'ELIQQ', Counter({'A': 1, 'M': 1})]
        >>> parse_pattern("PEPTIDE")
        ['PEPTIDE']
        >>> parse_pattern("[ABC]")
        [Counter({'A': 1, 'B': 1, 'C': 1})]
    """
    if normalizer is None:
        normalizer = _identity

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


@dataclass
class ProteinIndex:
    """Prefix-sum amino acid counts for O(1) window composition queries.

    Attributes:
        protein_id: Identifier from FASTA
        sequence: Protein sequence string
        prefix_sums: Dict mapping AA -> list of cumulative counts.
                     prefix_sums[aa][i] = count of aa in sequence[:i]
    """

    protein_id: str
    sequence: str
    prefix_sums: dict[str, list[int]] = field(default_factory=dict)

    def window_counts(self, start: int, end: int) -> Counter:
        """Get amino acid counts for sequence[start:end] in O(alphabet_size).

        Args:
            start: Start position (inclusive)
            end: End position (exclusive)

        Returns:
            Counter with AA counts in the window
        """
        counts: Counter = Counter()
        for aa, sums in self.prefix_sums.items():
            count = sums[end] - sums[start]
            if count > 0:
                counts[aa] = count
        return counts

    def matches_bag(self, start: int, end: int, bag: Counter) -> bool:
        """Check if window composition matches bag (Parikh vector comparison).

        Args:
            start: Start position (inclusive)
            end: End position (exclusive)
            bag: Counter representing the bag composition

        Returns:
            True if window composition equals bag
        """
        return self.window_counts(start, end) == bag


def build_protein_index(protein_id: str, sequence: str) -> ProteinIndex:
    """Build prefix-sum index for a single protein.

    Args:
        protein_id: Identifier string
        sequence: Amino acid sequence

    Returns:
        ProteinIndex with prefix_sums for each unique AA in sequence
    """
    # Get unique AAs in this sequence
    unique_aas = set(sequence)

    prefix_sums: dict[str, list[int]] = {}
    for aa in unique_aas:
        sums = [0] * (len(sequence) + 1)
        count = 0
        for i, char in enumerate(sequence):
            if char == aa:
                count += 1
            sums[i + 1] = count
        prefix_sums[aa] = sums

    return ProteinIndex(protein_id, sequence, prefix_sums)


def find_anchor_occurrences(
    anchors: list[str],
    protein_indices: dict[str, ProteinIndex],
) -> dict[str, dict[str, list[int]]]:
    """Find all anchor occurrences in all proteins using Aho-Corasick.

    Args:
        anchors: List of anchor strings to search for
        protein_indices: Dict of protein_id -> ProteinIndex

    Returns:
        Nested dict: protein_id -> anchor -> list of start positions
    """
    if not anchors:
        return {}

    # Build Aho-Corasick automaton
    automaton = ahocorasick.Automaton()
    for anchor in anchors:
        automaton.add_word(anchor, anchor)
    automaton.make_automaton()

    result: dict[str, dict[str, list[int]]] = {}

    for prot_id, idx in protein_indices.items():
        prot_matches: dict[str, list[int]] = defaultdict(list)
        for end_idx, anchor in automaton.iter(idx.sequence):
            start_idx = end_idx - len(anchor) + 1
            prot_matches[anchor].append(start_idx)
        if prot_matches:
            result[prot_id] = dict(prot_matches)

    return result


@dataclass
class PatternMatch:
    """A match of an anchor-bag pattern in a protein."""

    protein_id: str
    start: int
    end: int
    matched_substring: str = ""


# Minimum anchor length to use as seed (skip patterns without longer anchors)
MIN_ANCHOR_LENGTH = 4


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


def _verify_pattern_at_position(
    elements: list[str | Counter],
    protein_idx: ProteinIndex,
    start: int,
) -> int | None:
    """Verify if pattern matches at given start position.

    Returns:
        End position if match, None otherwise
    """
    pos = start
    seq = protein_idx.sequence

    for elem in elements:
        if isinstance(elem, str):
            # Anchor: exact match
            end = pos + len(elem)
            if end > len(seq) or seq[pos:end] != elem:
                return None
            pos = end
        else:
            # Bag: composition match
            bag_len = sum(elem.values())
            end = pos + bag_len
            if end > len(seq):
                return None
            if not protein_idx.matches_bag(pos, end, elem):
                return None
            pos = end

    return pos


def match_pattern(
    elements: list[str | Counter],
    protein_indices: dict[str, ProteinIndex],
    anchor_occurrences: dict[str, dict[str, list[int]]] | None = None,
) -> list[PatternMatch]:
    """Match an anchor-bag pattern against proteins.

    Args:
        elements: Parsed pattern (list of str anchors or Counter bags)
        protein_indices: Dict of protein_id -> ProteinIndex
        anchor_occurrences: Pre-computed anchor positions (optional)

    Returns:
        List of PatternMatch objects
    """
    if not elements:
        return []

    lengths = _compute_element_lengths(elements)

    seed_info = _select_seed_anchor(elements)

    if seed_info is None:
        # No anchor >= MIN_ANCHOR_LENGTH, skip pattern
        return []

    seed_idx, seed_anchor = seed_info

    # Compute offset from pattern start to seed anchor
    offset_to_seed = sum(lengths[:seed_idx])

    # Get anchor occurrences if not provided
    if anchor_occurrences is None:
        anchors = [e for e in elements if isinstance(e, str)]
        anchor_occurrences = find_anchor_occurrences(anchors, protein_indices)

    matches = []

    for prot_id, anchor_positions in anchor_occurrences.items():
        if seed_anchor not in anchor_positions:
            continue

        protein_idx = protein_indices[prot_id]

        for seed_pos in anchor_positions[seed_anchor]:
            # Compute pattern start position
            pattern_start = seed_pos - offset_to_seed
            if pattern_start < 0:
                continue

            # Verify full pattern
            end_pos = _verify_pattern_at_position(elements, protein_idx, pattern_start)
            if end_pos is not None:
                matched_substring = protein_idx.sequence[pattern_start:end_pos]
                matches.append(PatternMatch(prot_id, pattern_start, end_pos, matched_substring))

    return matches


def build_fasta_index(
    fasta_path: str | Path,
    normalizer: Callable[[str], str] | None = None,
) -> dict[str, ProteinIndex]:
    """Build prefix-sum indices for all proteins in a FASTA file.

    Args:
        fasta_path: Path to FASTA file
        normalizer: Optional function to normalize sequences (e.g., I/L collapsing).

    Returns:
        Dict mapping protein_id -> ProteinIndex
    """
    if normalizer is None:
        normalizer = _identity
    fasta = parse_fasta(fasta_path)
    return {prot_id: build_protein_index(prot_id, normalizer(seq)) for prot_id, seq in fasta.items()}


def anchor_bag_search(
    patterns: Iterable[str],
    fasta_path: str | Path,
    normalizer: Callable[[str], str] | None = normalize_il,
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
    """Search anchor-bag patterns in a FASTA file.

    Similar interface to peptide_search from fasta_mapping.py.

    Args:
        patterns: Iterable of pattern strings like "[FL]ELIQQ[AM]"
        fasta_path: Path to FASTA file
        normalizer: Function to normalize sequences (default: I/L collapsing).
                    Applied to both patterns and FASTA sequences.
                    Pass None for no normalization.

    Returns:
        Tuple of:
        - not_found: Patterns that matched no proteins (or were skipped)
        - pattern_to_proteins: Dict[pattern_str, set[protein_id]]
        - protein_to_patterns: Dict[protein_id, set[pattern_str]]
    """
    if normalizer is None:
        normalizer = _identity

    patterns_list = list(patterns)
    if not patterns_list:
        return set(), {}, {}

    # Build index with normalized sequences
    protein_indices = build_fasta_index(fasta_path, normalizer)

    # Parse all patterns with normalization
    parsed = {p: parse_pattern(p, normalizer) for p in patterns_list}

    # Collect all anchors >= MIN_ANCHOR_LENGTH for batch search
    all_anchors: set[str] = set()
    for elements in parsed.values():
        for elem in elements:
            if isinstance(elem, str) and len(elem) >= MIN_ANCHOR_LENGTH:
                all_anchors.add(elem)

    # Find all anchor occurrences once
    anchor_occurrences = find_anchor_occurrences(list(all_anchors), protein_indices)

    # Match each pattern
    pattern_to_proteins: dict[str, set[str]] = {}
    protein_to_patterns: dict[str, set[str]] = defaultdict(set)

    for pattern_str, elements in parsed.items():
        matches = match_pattern(elements, protein_indices, anchor_occurrences)

        matched_proteins = {m.protein_id for m in matches}
        if matched_proteins:
            pattern_to_proteins[pattern_str] = matched_proteins
            for prot_id in matched_proteins:
                protein_to_patterns[prot_id].add(pattern_str)

    not_found = set(patterns_list) - set(pattern_to_proteins.keys())

    return not_found, pattern_to_proteins, dict(protein_to_patterns)
