"""Project prediction evidence onto the span of a reported peptide in its AlphaNovo FASTA entry.

Each anchor-bag pattern of the prediction is placed through every single-substitution variant. A
projection is rejected, with its reason, when the span cuts an anchor that a variant expanded into a
bag or splits a bag in a way the variant cannot describe. Each placement is kept as a coordinate
witness. The coordinate graphs align a prediction with its ordered mass-equivalent variants, so
length-changing isobaric substitutions (N/GG) keep their residue correspondence when
``framework_support`` carries residue support onto them.
"""

import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache, lru_cache
from heapq import heappop, heappush
from typing import NamedTuple

from alphanovo.utils.anchor_bag_matcher import (
    element_width,
    expand_pattern_variants,
    parse_pattern,
    pattern_width,
    render_pattern,
    whole_pattern_match,
)
from alphanovo.utils.mass_equivalent import (
    build_swap_table,
    generate_variants,
    modified_token_residue,
)
from alphanovo.utils.peptides import normalize_peptide_sequence


@dataclass(frozen=True, order=True)
class Projection:
    """A projected query and its zero-based, half-open parent witness."""

    sequence_or_pattern: str
    method: str
    peptide_start: int
    peptide_stop: int
    parent_evidence_start: int
    parent_evidence_stop: int
    original: str
    source_evidence: str
    matched_evidence: str


@dataclass(frozen=True, order=True)
class RejectedProjection:
    """An overlapping witness whose atomic boundaries cannot be projected."""

    peptide_start: int
    peptide_stop: int
    parent_evidence_start: int
    parent_evidence_stop: int
    original: str
    source_evidence: str
    reason: str


@dataclass(frozen=True)
class ProjectionResult:
    """All compatible witnesses and explicitly incompatible boundary witnesses."""

    projections: tuple[Projection, ...]
    rejected: tuple[RejectedProjection, ...]


def placements(needle: str, sequence: str) -> Iterable[int]:
    """Yield every start of the needle in the sequence, including overlapping occurrences.

    Example
    -------
    >>> from experiments.plasma.provenance.peptide_projection import placements
    >>> list(placements("AA", "AAAB"))
    [0, 1]
    """
    offset = sequence.find(needle)
    while offset >= 0:
        yield offset
        offset = sequence.find(needle, offset + 1)


@cache
def _swap_table() -> dict[str, tuple[str, ...]]:
    return build_swap_table()


@lru_cache(maxsize=4096)
def _atomic_variants(fragment: str, substitutions: int) -> frozenset[str]:
    return frozenset(generate_variants(fragment, _swap_table(), substitutions))


def mass_alignment_steps(  # noqa: PLR0913
    original: str, variant: str, i: int, j: int, remaining: int, *, cam_sites: frozenset[int] = frozenset()
) -> set[tuple[int, int, int]]:
    """Return reachable source and target coordinates with their remaining substitution budgets."""
    result = set()
    if i < len(original) and j < len(variant) and original[i] == variant[j]:
        result.add((i + 1, j + 1, remaining))
    if i in cam_sites and variant[j : j + 2] in {"CG", "GC"}:
        result.add((i + 1, j + 2, remaining))
    for cost in range(1, remaining + 1):
        for width in range(1, min(cost + 1, len(original) - i) + 1):
            fragment = original[i : i + width]
            for target_width in range(1, min(width + cost, len(variant) - j) + 1):
                target = variant[j : j + target_width]
                if fragment != target and target in _atomic_variants(fragment, cost):
                    result.add((i + width, j + target_width, remaining - cost))
    return result


def carbamidomethyl_sites(original: str, modified: str) -> frozenset[int]:
    """Return zero-based positions of carbamidomethylated cysteines in the recorded prediction."""
    elements = re.findall(r"\[[^\]]+\]|[A-Z]", modified)
    if "".join(elements) != modified:
        raise ValueError(f"Invalid recorded modified peptide: {modified}")
    residues, sites = [], set()
    for element in elements:
        aa = modified_token_residue(element[1:-1]) if element.startswith("[") else element
        if element == "[Carbamidomethyl@C]":
            sites.add(len(residues))
        residues.extend(aa)
    if normalize_peptide_sequence("".join(residues)) != original:
        raise ValueError("Recorded modified peptide does not match its original sequence")
    return frozenset(sites)


def cam_profile_steps(original: str, target: str, state: tuple, sites: frozenset[int]) -> set:
    """Advance by a literal residue or a required expansion at a carbamidomethylated site."""
    i, j, remaining = state
    if i in sites:
        return {(i + 1, j + 2, remaining)} if target[j : j + 2] in {"CG", "GC"} else set()
    if i < len(original) and j < len(target) and original[i] == target[j]:
        return {(i + 1, j + 1, remaining)}
    return set()


def build_coordinate_graph(
    original: str,
    variant: str,
    budget: int,
    *,
    cam_sites: frozenset[int] = frozenset(),
    modified_profile: bool = False,
) -> tuple:
    """Retain reachable atomic transitions without materializing complete paths."""
    pending = [(0, 0, budget)]
    discovered = set(pending)
    graph = []
    complete = False
    while pending:
        state = heappop(pending)
        i, j, remaining = state
        terminal = i == len(original) and j == len(variant)
        complete |= terminal
        successors = (
            ()
            if terminal
            else tuple(
                sorted(
                    cam_profile_steps(original, variant, state, cam_sites)
                    if modified_profile
                    else mass_alignment_steps(original, variant, i, j, remaining, cam_sites=cam_sites)
                )
            )
        )
        graph.append((state, successors))
        for successor in successors:
            if successor not in discovered:
                discovered.add(successor)
                heappush(pending, successor)
    if not complete:
        raise ValueError(f"Cannot trace recorded mass variant {original!r} -> {variant!r} with budget {budget}")
    return tuple(graph)


cached_coordinate_graph = lru_cache(maxsize=2048)(build_coordinate_graph)


@lru_cache(maxsize=512)
def ordered_mass_variants(peptide: str, budget: int) -> frozenset[str]:
    """Return the peptide and its ordered mass-equivalent variants within the substitution budget."""
    return frozenset({peptide, *generate_variants(peptide, _swap_table(), budget)})


def match_pattern_spans(elements: tuple, parent: str) -> Iterable[tuple[int, int]]:
    """Yield half-open parent spans that match every ordered anchor and unordered bag."""
    length = pattern_width(elements)
    for start in range(len(parent) - length + 1):
        if whole_pattern_match(elements, parent[start : start + length]):
            yield start, start + length


def _bag_units(elements: Iterable[str | Counter[str]]) -> tuple[str | Counter[str], ...]:
    return tuple(unit for element in elements for unit in (tuple(element) if isinstance(element, str) else (element,)))


def parse_bag_units(pattern: str) -> tuple[str | Counter[str], ...]:
    """Split an anchor-bag pattern into individual anchor residues and unordered bags."""
    return _bag_units(parse_pattern(pattern))


def bag_unit_variants(units: tuple) -> tuple[tuple, ...]:
    """Return the original units and each single anchor expansion or bag collapse.

    Every variant keeps one unit per anchor residue or bag, so unit positions align across variants.
    """
    return tuple(_bag_units(variant.elements) for variant in expand_pattern_variants("", list(units)))


class PatternWalk(NamedTuple):
    """One placement of an anchor-bag pattern variant in a parent sequence.

    ``base`` and ``variants`` hold the pattern and its single-substitution variants as aligned units,
    ``witness`` is the variant found at the half-open parent span ``left`` to ``right``.
    """

    pattern: str
    base: tuple
    variants: tuple[tuple, ...]
    witness: tuple
    left: int
    right: int


def pattern_walks(patterns: Iterable[str], parent: str) -> Iterator[PatternWalk]:
    """Place every single-substitution variant of each anchor-bag pattern in a parent sequence."""
    for pattern in patterns:
        base = parse_bag_units(pattern)
        variants = bag_unit_variants(base)
        for witness in variants:
            for left, right in match_pattern_spans(witness, parent):
                yield PatternWalk(pattern, base, variants, witness, left, right)


@dataclass(frozen=True)
class _BagSlice:
    unit_index: int
    retained: int
    whole: bool
    outside: Counter[str]


def slice_bag_units(  # noqa: PLR0913
    base: tuple,
    witness: tuple,
    parent: str,
    left: int,
    lo: int,
    hi: int,
) -> tuple[tuple[_BagSlice, ...], str | None]:
    """Intersect a witness with the reported span and flag boundaries that split an expanded anchor."""
    slices = []
    position = left
    for index, unit in enumerate(witness):
        width = element_width(unit)
        a, b = max(lo, position), min(hi, position + width)
        if a < b:
            whole = a == position and b == position + width
            if not whole and isinstance(base[index], str):
                return (), "reported_boundary_cuts_expanded_anchor"
            outside = Counter(parent[position:a] + parent[b : position + width])
            slices.append(_BagSlice(index, b - a, whole, outside))
        position += width
    return tuple(slices), None


def project_bag_segments(slices: tuple[_BagSlice, ...], target: tuple) -> tuple[str, ...] | None:
    """Render the retained slices in a target bag variant when their residue counts are compatible."""
    parts = []
    for retained in slices:
        unit = target[retained.unit_index]
        if retained.whole:
            parts.append(render_pattern((unit,)))
        elif isinstance(unit, str):
            return None
        else:
            if not retained.outside <= unit:
                return None
            part = unit - retained.outside
            if part.total() != retained.retained:
                return None
            parts.append(render_pattern((part,)))
    return ("".join(parts),)


def _bag_projections(
    peptide: str,
    parent: str,
    patterns: tuple[str, ...],
    start: int,
) -> tuple[set[Projection], set[RejectedProjection]]:
    stop = start + len(peptide)
    result: set[Projection] = set()
    rejected: set[RejectedProjection] = set()
    for pattern, base, variants, witness, left, right in pattern_walks(patterns, parent):
        lo, hi = max(start, left), min(stop, right)
        if lo >= hi:
            continue
        slices, failure = slice_bag_units(base, witness, parent, left, lo, hi)
        if failure:
            rejected.add(RejectedProjection(start, stop, left, right, parent, pattern, failure))
            continue
        for target in variants:
            segments = project_bag_segments(slices, target)
            if segments is None:
                rejected.add(
                    RejectedProjection(
                        start,
                        stop,
                        left,
                        right,
                        parent,
                        render_pattern(target),
                        "alternative_boundary_cuts_collapsed_bag",
                    )
                )
                continue
            for segment in segments:
                projected = parent[start:lo] + segment + parent[hi:stop]
                result.add(
                    Projection(
                        projected, "anchor_bag", start, stop, left, right, parent, pattern, render_pattern(witness)
                    )
                )
    return result, rejected


def project_peptide_evidence(peptide: str, parent: str, anchor_patterns: Iterable[str]) -> ProjectionResult:
    """Project the anchor-bag evidence of a prediction onto every placement of a reported peptide in it.

    Parameters
    ----------
    peptide : str
        Reported unmodified peptide sequence.
    parent : str
        AlphaNovo prediction whose FASTA entry the report names; it owns the supplied evidence.
    anchor_patterns : Iterable[str]
        Recorded anchor/bag patterns of that prediction.

    Returns
    -------
    ProjectionResult
        Distinct compatible coordinate witnesses and incompatible atomic cuts.
        Returned anchor-bag patterns already contain every allowed source
        expansion and must be searched directly without further expansion.

    Raises
    ------
    ValueError
        Inputs are empty or the reported peptide is absent from its parent.
    """
    peptide, parent = map(normalize_peptide_sequence, (peptide, parent))
    if not (peptide and parent):
        raise ValueError("Nonempty sequences required")
    starts = tuple(placements(peptide, parent))
    if not starts:
        raise ValueError("Reported peptide is absent from its named parent")
    patterns = tuple(sorted(set(anchor_patterns)))
    projections: set[Projection] = set()
    rejected: set[RejectedProjection] = set()
    for start in starts:
        bags, failures = _bag_projections(peptide, parent, patterns, start)
        projections.update(bags)
        rejected.update(failures)
    return ProjectionResult(tuple(sorted(projections)), tuple(sorted(rejected)))
