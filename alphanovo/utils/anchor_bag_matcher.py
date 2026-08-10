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

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import cache
from typing import Literal

import ahocorasick

from alphanovo.utils import mass_equivalent
from alphanovo.utils.mass_equivalent import normalize_il

MIN_ANCHOR_LENGTH = 4
MIN_SPACED_ANCHOR_LENGTH = 3


type ExpansionType = Literal["original", "bag_collapsed", "anchor_expanded"]
type BagKey = tuple[tuple[str, int], ...]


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


def _bag_key(fragment: str | Counter) -> BagKey:
    """Return a normalized, hashable multiset key for an amino-acid bag."""
    if isinstance(fragment, str):
        return tuple(sorted(Counter(normalize_il(fragment)).items()))

    normalized = Counter()
    for amino_acid, count in fragment.items():
        normalized.update({normalize_il(amino_acid): count})
    return tuple(sorted(normalized.items()))


@cache
def _mass_equivalence_mappings() -> tuple[dict[str, tuple[BagKey, ...]], dict[BagKey, tuple[str, ...]]]:
    """Build the directed single/bag mappings used by pattern expansion."""

    single_to_bags: defaultdict[str, list[BagKey]] = defaultdict(list)
    bag_to_singles: defaultdict[BagKey, list[str]] = defaultdict(list)

    for raw_source, raw_replacement in mass_equivalent.build_swap_table():
        source = normalize_il(raw_source)
        replacement = normalize_il(raw_replacement)
        if len(source) == 1 and len(replacement) == 2:
            bag = _bag_key(replacement)
            if bag not in single_to_bags[source]:
                single_to_bags[source].append(bag)
        elif len(source) == 2 and len(replacement) == 1:
            bag = _bag_key(source)
            if replacement not in bag_to_singles[bag]:
                bag_to_singles[bag].append(replacement)

    return (
        {single: tuple(bags) for single, bags in single_to_bags.items()},
        {bag: tuple(singles) for bag, singles in bag_to_singles.items()},
    )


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


def iter_distinct_orderings(bag: Counter) -> Iterator[str]:
    """Yield every distinct ordering of one bag once, in ascending order.

    A bag is a multiset, so repeated residues collapse orderings that spell the same string:
    ``AAG`` has three orderings and not six. This is a next-permutation walk seeded with the
    bag's smallest arrangement, and it is lazy: it holds one ordering at a time, so a caller
    that has already capped the count pays for what it takes rather than for the whole bag.

    Parameters
    ----------
    bag : collections.Counter
        Residue counts for one unresolved region.

    Yields
    ------
    str
        Each distinct ordering of the bag, ascending. An empty bag yields one empty string.

    Example
    -------
    >>> from collections import Counter
    >>> from alphanovo.utils.anchor_bag_matcher import iter_distinct_orderings
    >>> list(iter_distinct_orderings(Counter("AAG")))
    ['AAG', 'AGA', 'GAA']
    """
    assert all(count > 0 for count in bag.values()), "a bag residue count must be positive"
    residues = sorted(bag.elements())
    while True:
        yield "".join(residues)
        pivot = len(residues) - 2
        while pivot >= 0 and residues[pivot] >= residues[pivot + 1]:
            pivot -= 1
        if pivot < 0:
            return
        successor = len(residues) - 1
        while residues[successor] <= residues[pivot]:
            successor -= 1
        residues[pivot], residues[successor] = residues[successor], residues[pivot]
        residues[pivot + 1 :] = reversed(residues[pivot + 1 :])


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
    """Expand a parsed pattern into all configured mass-equivalent variants.

    Generates variants by collapsing two-residue bags to single residues and
    expanding single-residue anchor positions to two-residue bags.

    Args:
        original_pattern: Original pattern string
        elements: Parsed elements from parse_pattern()

    Returns:
        List of PatternVariant objects, always including the original.
    """
    variants: list[PatternVariant] = []
    single_to_bags, bag_to_singles = _mass_equivalence_mappings()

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
            bag_key = _bag_key(elem)
            for single_aa in bag_to_singles.get(bag_key, ()):
                new_elements = [*elements[:elem_idx], single_aa, *elements[elem_idx + 1 :]]
                new_elements = _merge_adjacent_anchors(new_elements)

                variants.append(
                    PatternVariant(
                        original_pattern=original_pattern,
                        elements=tuple(new_elements),
                        expansion_type="bag_collapsed",
                    )
                )
        else:
            anchor = elem
            for pos, char in enumerate(anchor):
                for bag_key in single_to_bags.get(char, ()):
                    before = anchor[:pos] if pos > 0 else None
                    after = anchor[pos + 1 :] if pos + 1 < len(anchor) else None

                    new_elem_fragment: list = []
                    if before:
                        new_elem_fragment.append(before)
                    new_elem_fragment.append(Counter(dict(bag_key)))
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


@dataclass
class ProteinIndex:
    """Prefix-sum amino acid counts for O(1) window composition queries.

    Enables efficient bag matching by pre-computing cumulative AA counts,
    allowing O(1) composition queries for any sequence window.

    Attributes:
        protein_id: Identifier from FASTA
        sequence: Protein sequence string
        prefix_sums: Dict mapping AA -> list of cumulative counts.
                     prefix_sums[aa][i] = count of aa in sequence[:i]

    Example:
        >>> idx = build_protein_index("P001", "PEPTIDE")
        >>> idx.window_counts(0, 3) == Counter({'P': 2, 'E': 1})  # "PEP"
        True
        >>> idx.window_counts(3, 7) == Counter({'T': 1, 'I': 1, 'D': 1, 'E': 1})  # "TIDE"
        True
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


def select_seed_anchor(elements: list[str | Counter]) -> tuple[int, str] | None:
    """Return the (element index, anchor) an Aho-Corasick pass should key on.

    Prefers the longest exact anchor of at least MIN_ANCHOR_LENGTH residues. When no
    anchor is that long, falls back to the longest of several shorter anchors, which is
    allowed only when the anchors jointly resolve MIN_ANCHOR_LENGTH residues and the
    longest reaches MIN_SPACED_ANCHOR_LENGTH.

    Args:
        elements: Parsed pattern (list of str anchors or Counter bags)

    Returns:
        Tuple of (element_index, anchor_string), or None when the pattern carries too
        little exact sequence to seed a search at all.
    """
    seed = _select_seed_anchor(elements)
    if seed is not None:
        return seed

    spaced = _select_seed_anchors_spaced(elements, _compute_element_lengths(elements))
    if spaced is None:
        return None
    index, anchor, _offset = spaced[0]
    return index, anchor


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
    return select_seed_anchor(parse_pattern(pattern, normalizer)) is not None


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


def _match_pattern_spaced(
    elements: list[str | Counter],
    seed_anchors: list[tuple[int, str, int]],
    protein_indices: dict[str, ProteinIndex],
    anchor_occurrences: dict[str, dict[str, list[int]]],
    *,
    find_any: bool = False,
) -> list[PatternMatch]:
    """Match pattern using spaced anchors (multi-seed approach).

    Args:
        elements: Parsed pattern (list of str anchors or Counter bags)
        seed_anchors: List of (element_index, anchor, offset) from _select_seed_anchors_spaced
        protein_indices: Dict of protein_id -> ProteinIndex
        anchor_occurrences: Pre-computed anchor positions
        find_any: If True, return after first match

    Returns:
        List of PatternMatch objects
    """
    _primary_idx, primary_anchor, primary_offset = seed_anchors[0]
    secondary_anchors = seed_anchors[1:]

    matches: list[PatternMatch] = []

    for prot_id, anchor_positions in anchor_occurrences.items():
        if primary_anchor not in anchor_positions:
            continue

        protein_idx = protein_indices[prot_id]

        secondary_position_sets: dict[str, set[int]] = {
            anchor: set(anchor_positions.get(anchor, [])) for _idx, anchor, _offset in secondary_anchors
        }

        for primary_pos in anchor_positions[primary_anchor]:
            pattern_start = primary_pos - primary_offset
            if pattern_start < 0:
                continue

            all_secondary_match = True
            for _idx, sec_anchor, sec_offset in secondary_anchors:
                expected_pos = pattern_start + sec_offset
                if expected_pos not in secondary_position_sets[sec_anchor]:
                    all_secondary_match = False
                    break

            if not all_secondary_match:
                continue

            end_pos = _verify_pattern_at_position(elements, protein_idx, pattern_start)
            if end_pos is not None:
                matched_substring = protein_idx.sequence[pattern_start:end_pos]
                matches.append(PatternMatch(prot_id, pattern_start, end_pos, matched_substring))
                if find_any:
                    return matches

    return matches


def _match_pattern_standard(  # noqa: PLR0913
    elements: list[str | Counter],
    seed_info: tuple[int, str],
    lengths: list[int],
    protein_indices: dict[str, ProteinIndex],
    anchor_occurrences: dict[str, dict[str, list[int]]],
    *,
    find_any: bool = False,
) -> list[PatternMatch]:
    """Match pattern using standard single-seed approach.

    Args:
        find_any: If True, return after first match.

    Returns:
        List of PatternMatch objects
    """
    seed_idx, seed_anchor = seed_info
    offset_to_seed = sum(lengths[:seed_idx])

    matches: list[PatternMatch] = []

    for prot_id, anchor_positions in anchor_occurrences.items():
        if seed_anchor not in anchor_positions:
            continue

        protein_idx = protein_indices[prot_id]

        for seed_pos in anchor_positions[seed_anchor]:
            pattern_start = seed_pos - offset_to_seed
            if pattern_start < 0:
                continue

            end_pos = _verify_pattern_at_position(elements, protein_idx, pattern_start)
            if end_pos is not None:
                matched_substring = protein_idx.sequence[pattern_start:end_pos]
                matches.append(PatternMatch(prot_id, pattern_start, end_pos, matched_substring))
                if find_any:
                    return matches

    return matches


def match_pattern(
    elements: list[str | Counter],
    protein_indices: dict[str, ProteinIndex],
    anchor_occurrences: dict[str, dict[str, list[int]]],
    *,
    find_any: bool = False,
) -> list[PatternMatch]:
    """Match an anchor-bag pattern against proteins.

    Args:
        elements: Parsed pattern (list of str anchors or Counter bags)
        protein_indices: Dict of protein_id -> ProteinIndex
        anchor_occurrences: Pre-computed anchor positions from find_anchor_occurrences
        find_any: If True, return after first match

    Returns:
        List of PatternMatch objects
    """
    if not elements:
        return []

    lengths = _compute_element_lengths(elements)
    seed_info = _select_seed_anchor(elements)

    if seed_info is not None:
        return _match_pattern_standard(
            elements, seed_info, lengths, protein_indices, anchor_occurrences, find_any=find_any
        )

    seed_anchors = _select_seed_anchors_spaced(elements, lengths)
    if seed_anchors is not None:
        return _match_pattern_spaced(elements, seed_anchors, protein_indices, anchor_occurrences, find_any=find_any)

    return []


def build_fasta_index(
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_il,
) -> dict[str, ProteinIndex]:
    """Build prefix-sum indices for all proteins in a FASTA.

    Args:
        fasta: Dict mapping protein IDs to sequences (from parse_fasta).
        normalizer: Function to normalize sequences (default: I/L collapsing).

    Returns:
        Dict mapping protein_id -> ProteinIndex
    """
    return {prot_id: build_protein_index(prot_id, normalizer(seq)) for prot_id, seq in fasta.items()}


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


def _collect_anchors(patterns_to_match: list[tuple[str, list]]) -> set[str]:
    """Collect anchors for batch search.

    For standard patterns (anchor >= 4): collect only anchors >= 4
    For spaced patterns (no anchor >= 4): collect ALL anchors (including secondary 1-2 char)
    """
    anchors: set[str] = set()

    for _, elements in patterns_to_match:
        if _select_seed_anchor(elements) is None:
            # Spaced pattern: collect all anchors for secondary anchor verification
            anchors.update(e for e in elements if isinstance(e, str))
        else:
            # Standard pattern: only need the seed anchor (>= 4)
            anchors.update(e for e in elements if isinstance(e, str) and len(e) >= MIN_ANCHOR_LENGTH)

    return anchors


def anchor_bag_search(
    patterns: Iterable[str],
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = normalize_il,
    *,
    expand_mass_equivalents: bool = False,
    find_any: bool = False,
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
    """Search anchor-bag patterns in a FASTA.

    Similar interface to peptide_search from fasta_mapping.py.

    Args:
        patterns: Iterable of pattern strings like "[FL]ELIQQ[AM]"
        fasta: Dict mapping protein IDs to sequences (from parse_fasta).
        normalizer: Function to normalize sequences (default: I/L collapsing).
                    Applied to both patterns and FASTA sequences.
                    Pass str for no normalization.
        expand_mass_equivalents: If True, expand patterns to include mass-equivalent
                    variants (GG<->N, AG<->Q). Default False.
        find_any: If True, stop after first match per pattern (faster for presence check).

    Returns:
        Tuple of:
        - not_found: Patterns that matched no proteins (or were skipped)
        - pattern_to_proteins: Dict[pattern_str, set[protein_id]]
        - protein_to_patterns: Dict[protein_id, set[pattern_str]]
    """
    patterns_list = list(patterns)
    if not patterns_list:
        return set(), {}, {}

    protein_indices = build_fasta_index(fasta, normalizer)
    parsed = {p: parse_pattern(p, normalizer) for p in patterns_list}
    patterns_to_match = _build_patterns_to_match(parsed, expand=expand_mass_equivalents)
    all_anchors = _collect_anchors(patterns_to_match)
    anchor_occurrences = find_anchor_occurrences(list(all_anchors), protein_indices)

    pattern_to_proteins: dict[str, set[str]] = {}
    protein_to_patterns: dict[str, set[str]] = defaultdict(set)

    for original_pattern, elements in patterns_to_match:
        matches = match_pattern(elements, protein_indices, anchor_occurrences, find_any=find_any)
        if matches:
            matched_proteins = {m.protein_id for m in matches}
            pattern_to_proteins.setdefault(original_pattern, set()).update(matched_proteins)
            for prot_id in matched_proteins:
                protein_to_patterns[prot_id].add(original_pattern)

    not_found = set(patterns_list) - set(pattern_to_proteins)
    return not_found, pattern_to_proteins, dict(protein_to_patterns)
