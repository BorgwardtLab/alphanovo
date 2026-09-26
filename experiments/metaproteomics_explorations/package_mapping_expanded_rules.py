"""Compose the package's sequence and anchor-bag rewrites to minimal depth three."""

from collections import Counter
from collections.abc import Iterable, Iterator

from alphanovo.utils.anchor_bag_matcher import expand_pattern_variants, is_searchable_pattern, parse_pattern
from alphanovo.utils.mass_equivalent import AA_MASS, build_swap_table, generate_variants
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.package_mapping_queries import POLICY as BASE_POLICY

MODEL = "expanded_package_sequence_composition/v1"
POLICY = {
    **BASE_POLICY,
    "unmodified_swap_depth": 3,
    "bag_expand_mass_equivalents": True,
    "bag_rewrite_depth": 3,
    "bag_rewrites": "package expand_pattern_variants: N/[GG] and Q/[AG], composed breadth-first",
    "variant_depth": "minimal rewrite depth; cycles and duplicate paths deduplicated per source",
    "baseline_union": "unchanged exact/depth-one sequence, original bag, and CAM observations",
    "sequence_attribution": "expanded sequence aliases belong only to their generating normalized peptide",
    "unsearchable_bag_variants": "retained; any reachable unsearchable variant makes that owner's search incomplete",
}
MAX_SOURCE_ID = (1 << 31) - 1
ORDINAL_LIMIT = 1 << 30


def encode_query_id(source_id: int, depth: int, ordinal: int) -> int:
    """Encode one expanded alias into a positive signed 64-bit query identifier.

    Parameters
    ----------
    source_id : int
        One-based source identifier, at most ``2**31 - 1``.
    depth : int
        Minimal rewrite depth, one through three.
    ordinal : int
        Zero-based lexical variant ordinal within this source and depth, below
        ``2**30``.

    Returns
    -------
    int
        ``(source_id << 32) | (depth << 30) | ordinal``.

    Raises
    ------
    ValueError
        An argument is not an integer or lies outside its allotted bit range.
    """
    if type(source_id) is not int or not 1 <= source_id <= MAX_SOURCE_ID:
        raise ValueError("source_id must fit the positive 31-bit source field")
    if type(depth) is not int or not 1 <= depth <= 3:
        raise ValueError("depth must be one, two, or three")
    if type(ordinal) is not int or not 0 <= ordinal < ORDINAL_LIMIT:
        raise ValueError("ordinal must fit the unsigned 30-bit ordinal field")
    return (source_id << 32) | (depth << 30) | ordinal


def decode_query_id(query_id: int) -> tuple[int, int, int]:
    """Decode and validate an expanded query identifier.

    Parameters
    ----------
    query_id : int
        Positive signed 64-bit identifier produced by :func:`encode_query_id`.

    Returns
    -------
    tuple[int, int, int]
        Source identifier, minimal rewrite depth, and lexical ordinal.

    Raises
    ------
    ValueError
        The identifier has an invalid source, depth, integer type, or sign.
    """
    if type(query_id) is not int or not 0 < query_id < (1 << 63):
        raise ValueError("query_id must be a positive signed 64-bit integer")
    result = query_id >> 32, (query_id >> 30) & 3, query_id & (ORDINAL_LIMIT - 1)
    encode_query_id(*result)
    return result


def canonical_pattern(elements: Iterable[str | Counter]) -> str:
    """Serialize package pattern elements without merging neighboring bags.

    Parameters
    ----------
    elements : iterable of str or collections.Counter
        Normalized anchor strings and nonempty residue multisets returned by
        the package parser or expansion primitive. Adjacent anchors concatenate;
        each bag retains its own bracket boundary.

    Returns
    -------
    str
        Canonical pattern with lexically ordered residues inside each bag.

    Raises
    ------
    ValueError
        An element is empty, unnormalized, or contains invalid residues/counts.
    """
    parts = []
    for element in elements:
        if isinstance(element, str):
            if not element or set(element) - AA_MASS.keys() or normalize_peptide_sequence(element) != element:
                raise ValueError("Pattern anchors must contain normalized package residues")
            parts.append(element)
        elif isinstance(element, Counter):
            if not element or any(
                residue not in AA_MASS or residue == "L" or type(count) is not int or count <= 0
                for residue, count in element.items()
            ):
                raise ValueError("Pattern bags must contain positive normalized residue counts")
            parts.append("[" + "".join(sorted(element.elements())) + "]")
        else:
            raise TypeError("Unknown package pattern element")
    if not parts:
        raise ValueError("A pattern cannot be empty")
    return "".join(parts)


def sequence_variants(
    peptide: str, swap_table: dict[str, tuple[str, ...]] | None = None, max_depth: int = 3
) -> Iterator[tuple[int, str]]:
    """Yield new sequence aliases in minimal-depth and lexical order.

    Parameters
    ----------
    peptide : str
        Nonempty normalized unmodified peptide.
    swap_table : dict[str, tuple[str, ...]], optional
        Existing package swap table. Constructed once if omitted.
    max_depth : int, default=3
        Maximum composed depth, one through three. Depth-one aliases and the
        original are deliberately not emitted because the baseline covers them.

    Yields
    ------
    tuple[int, str]
        Minimal depth (two or three) and sequence. Only the package's public
        ``generate_variants(..., max_substitutions=1)`` supplies rewrite edges.

    Raises
    ------
    ValueError
        The peptide or requested depth is invalid.
    """
    if type(max_depth) is not int or not 1 <= max_depth <= 3:
        raise ValueError("max_depth must be one, two, or three")
    if not peptide or set(peptide) - AA_MASS.keys() or normalize_peptide_sequence(peptide) != peptide:
        raise ValueError("Expected a nonempty normalized package peptide")
    table = build_swap_table() if swap_table is None else swap_table
    seen, frontier = {peptide}, {peptide}
    for depth in range(1, max_depth + 1):
        following = set()
        for current in frontier:
            following.update(generate_variants(current, table, max_substitutions=1))
        following.difference_update(seen)
        if not following:
            break
        if depth >= 2:
            for variant in sorted(following):
                yield depth, variant
        seen.update(following)
        frontier = following


def bag_variants(pattern: str, max_depth: int = 3) -> Iterator[tuple[int, str, bool]]:
    """Yield canonical package bag rewrites, retaining unsearchable aliases.

    Parameters
    ----------
    pattern : str
        Original package anchor-bag pattern. I/L normalization and bag ordering
        follow the existing parser; separate bags remain separate.
    max_depth : int, default=3
        Maximum composed rewrite depth, one through three.

    Yields
    ------
    tuple[int, str, bool]
        Minimal depth, canonical pattern, and package searchability. The original
        and revisits through inverse rewrite cycles are excluded. A fully
        collapsed pattern remains a bag-mode alias for scientific attribution.

    Raises
    ------
    ValueError
        The pattern or requested depth is invalid.
    """
    if type(max_depth) is not int or not 1 <= max_depth <= 3:
        raise ValueError("max_depth must be one, two, or three")
    original = canonical_pattern(parse_pattern(pattern))
    seen, frontier = {original}, {original}
    for depth in range(1, max_depth + 1):
        following = set()
        for current in frontier:
            for variant in expand_pattern_variants(current, parse_pattern(current)):
                following.add(canonical_pattern(variant.elements))
        following.difference_update(seen)
        if not following:
            break
        for variant in sorted(following):
            yield depth, variant, is_searchable_pattern(variant)
        seen.update(following)
        frontier = following
