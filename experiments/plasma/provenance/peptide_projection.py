"""Project recorded prediction evidence onto reported peptide coordinates.

A DIA peptide is reported as a stretch of an AlphaNovo FASTA entry, its parent, which comes from one
or more original predictions. Each prediction carries the evidence recorded when the database was
extended: ordered mass-equivalent variants (``alphanovo.utils.mass_equivalent``) and anchor-bag
patterns (``alphanovo.utils.anchor_bag_matcher``). This module cuts that evidence to the peptide's
span in the parent.

Ordered variants are aligned to the parent through a coordinate graph, so substitutions that change
length, such as N to GG, keep their residue correspondence. Anchor-bag patterns are placed through
every single-substitution variant. A projection is rejected, with its reason, when the span would cut
an anchor that a variant expanded into a bag, or when an alternative variant cannot describe the
retained residues. Results keep each placement as a coordinate witness.
"""

import re
from collections import Counter, defaultdict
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
    generate_modified_mass_equivalent_variants,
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


@lru_cache(maxsize=2048)
def _boundary_pairs(  # noqa: PLR0913
    original: str, variant: str, budget: int, lo: int, hi: int, axis: int, *, profile: frozenset[int] | None
) -> frozenset[tuple[int, int]]:
    """Propagate only paired cuts that coexist along a complete atomic path."""
    graph = cached_coordinate_graph(
        original, variant, budget, cam_sites=profile or frozenset(), modified_profile=profile is not None
    )
    labels = {(0, 0, budget): {(-1, -1)}}
    result = set()
    for state, successors in graph:
        pairs = labels.pop(state, set())
        coordinate, opposite = state[axis], state[1 - axis]
        if coordinate == lo:
            pairs = {(opposite, right) for _, right in pairs}
        if coordinate == hi:
            pairs = {(left, opposite) for left, _ in pairs}
        if state[0] == len(original) and state[1] == len(variant):
            result.update((left, right) for left, right in pairs if left >= 0 and right >= 0)
        for successor in successors:
            labels.setdefault(successor, set()).update(pairs)
    return frozenset(result)


@lru_cache(maxsize=512)
def ordered_mass_variants(peptide: str, budget: int) -> frozenset[str]:
    """Return the peptide and its ordered mass-equivalent variants within the substitution budget."""
    return frozenset({peptide, *generate_variants(peptide, _swap_table(), budget)})


def _compatible_sequence(peptide: str, projected: str, budget: int, profiles: Iterable[frozenset[int]]) -> bool:
    if projected in ordered_mass_variants(peptide, budget):
        return True
    for sites in profiles:
        try:
            cached_coordinate_graph(peptide, projected, budget, cam_sites=sites)
        except ValueError:
            continue
        return True
    return False


def _source_intervals(  # noqa: PLR0913
    original: str, witness: str, lo: int, hi: int, budget: int, *, profile: frozenset[int] | None
) -> set[tuple[int, int]]:
    if lo == 0 and hi == len(witness):
        return {(0, len(original))}
    return set(_boundary_pairs(original, witness, budget, lo, hi, 1, profile=profile))


def _segments(
    original: str, alternative: str, intervals: set[tuple[int, int]], budget: int, *, profile: frozenset[int] | None
) -> set[str]:
    if intervals == {(0, len(original))}:
        return {alternative}
    return {
        alternative[left:right]
        for lo, hi in intervals
        for left, right in _boundary_pairs(original, alternative, budget, lo, hi, 0, profile=profile)
    }


def _local_cam_profiles(  # noqa: PLR0913
    original: str,
    witness: str,
    budget: int,
    lo: int,
    hi: int,
    witness_profile: frozenset[int] | None,
    sites: frozenset[int],
) -> dict[tuple[int, int], set[frozenset[int]]]:
    """Keep site positions and both cuts correlated along each complete path."""
    graph = cached_coordinate_graph(
        original,
        witness,
        budget,
        cam_sites=witness_profile or frozenset(),
        modified_profile=witness_profile is not None,
    )
    labels = {(0, 0, budget): {(-1, -1, frozenset())}}
    result = defaultdict(set)
    for state, successors in graph:
        current = labels.pop(state, set())
        i, j, _remaining = state
        if j == lo:
            current = {(i, right, profile) for _left, right, profile in current}
        if j == hi:
            current = {(left, i, profile) for left, _right, profile in current}
        if state[:2] == (len(original), len(witness)):
            for left, right, profile in current:
                if left >= 0 and right >= 0:
                    result[left, right].add(profile)
        for successor in successors:
            retained = i in sites and lo <= j < hi and successor[:2] == (i + 1, j + 1) and witness[j] == "C"
            mapped = frozenset({j - lo}) if retained else frozenset()
            labels.setdefault(successor, set()).update(
                (left, right, profile | mapped) for left, right, profile in current
            )
    return dict(result)


def _mass_projections(  # noqa: PLR0913
    peptide: str,
    parent: str,
    original: str,
    variants: tuple[str, ...],
    start: int,
    budget: int,
    profiles: dict[str, tuple[frozenset[int] | None, ...]],
) -> tuple[set[Projection], set[RejectedProjection]]:
    stop = start + len(peptide)
    projections: set[Projection] = set()
    rejected: set[RejectedProjection] = set()
    for witness in variants:
        for left, witness_profile in (
            (left, profile) for left in placements(witness, parent) for profile in profiles[witness]
        ):
            right = left + len(witness)
            lo, hi = max(start, left), min(stop, right)
            if lo >= hi:
                continue
            intervals = _source_intervals(original, witness, lo - left, hi - left, budget, profile=witness_profile)
            if not intervals:
                rejected.add(
                    RejectedProjection(
                        start, stop, left, right, original, witness, "reported_boundary_cuts_atomic_substitution"
                    )
                )
                continue
            for alternative, profile in ((value, profile) for value in variants for profile in profiles[value]):
                segments = _profiled_segments(
                    original, witness, alternative, intervals, budget, lo - left, hi - left, witness_profile, profile
                )
                if not segments:
                    rejected.add(
                        RejectedProjection(
                            start,
                            stop,
                            left,
                            right,
                            original,
                            alternative,
                            "alternative_boundary_cuts_atomic_substitution",
                        )
                    )
                for segment, local_profiles in segments:
                    projected = parent[start:lo] + segment + parent[hi:stop]
                    shifted = (frozenset(site + lo - start for site in sites) for sites in local_profiles)
                    if not _compatible_sequence(peptide, projected, budget, shifted):
                        rejected.add(
                            RejectedProjection(
                                start,
                                stop,
                                left,
                                right,
                                original,
                                alternative,
                                "projected_sequence_has_no_directed_mass_relation",
                            )
                        )
                        continue
                    projections.add(
                        Projection(
                            projected, "mass_equivalent", start, stop, left, right, original, alternative, witness
                        )
                    )
    return projections, rejected


def _profiled_segments(  # noqa: PLR0913
    original: str,
    witness: str,
    alternative: str,
    intervals: set[tuple[int, int]],
    budget: int,
    lo: int,
    hi: int,
    witness_profile: frozenset[int] | None,
    profile: frozenset[int] | None,
) -> list[tuple[str, set[frozenset[int]]]]:
    local = (
        _local_cam_profiles(original, witness, budget, lo, hi, witness_profile, profile) if profile is not None else {}
    )
    return [
        (segment, local.get(interval, set()))
        for interval in intervals
        for segment in _segments(original, alternative, {interval}, budget, profile=profile)
    ]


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
    original: str,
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
            rejected.add(RejectedProjection(start, stop, left, right, original, pattern, failure))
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
                        original,
                        render_pattern(target),
                        "alternative_boundary_cuts_collapsed_bag",
                    )
                )
                continue
            for segment in segments:
                projected = parent[start:lo] + segment + parent[hi:stop]
                result.add(
                    Projection(
                        projected, "anchor_bag", start, stop, left, right, original, pattern, render_pattern(witness)
                    )
                )
    return result, rejected


def _variant_profiles(
    original: str, variants: tuple[str, ...], modified_predictions: Iterable[str], budget: int
) -> dict[str, tuple[frozenset[int] | None, ...]]:
    permitted = ordered_mass_variants(original, budget)
    profiles: dict[str, set[frozenset[int] | None]] = defaultdict(set)
    for variant in variants:
        if variant in permitted:
            profiles[variant].add(None)
    for modified in modified_predictions:
        sites = carbamidomethyl_sites(original, modified)
        for variant in generate_modified_mass_equivalent_variants(modified):
            normalized = normalize_peptide_sequence(variant)
            if normalized in variants:
                profiles[normalized].add(sites)
    for variant in variants:
        if not profiles[variant]:
            raise ValueError(f"Cannot trace recorded mass variant {original!r} -> {variant!r}")
    return {
        variant: tuple(sorted(values, key=lambda profile: (profile is not None, tuple(sorted(profile or ())))))
        for variant, values in profiles.items()
    }


def project_peptide_evidence(  # noqa: PLR0913
    peptide: str,
    parent: str,
    original: str,
    anchor_patterns: Iterable[str],
    mass_variants: Iterable[str],
    max_substitutions: int = 2,
    modified_predictions: Iterable[str] = (),
) -> ProjectionResult:
    """Project all overlapping recorded evidence, preserving fixed parent flanks.

    Parameters
    ----------
    peptide : str
        Reported unmodified peptide sequence.
    parent : str
        AlphaNovo FASTA entry identified by the report.
    original : str
        Original prediction owning the supplied evidence.
    anchor_patterns : Iterable[str]
        Recorded anchor/bag patterns belonging to the original prediction.
    mass_variants : Iterable[str]
        Prevalidated ordered mass/modification variants of that prediction.
    max_substitutions : int
        Existing ordered mass-substitution budget used to generate the variants.

    modified_predictions : Iterable[str]
        Recorded modified prediction strings. Each observation authorizes CAM
        expansion only at its own residue sites; profiles remain separate.

    Returns
    -------
    ProjectionResult
        Distinct compatible coordinate witnesses and incompatible atomic cuts.
        Returned anchor-bag patterns already contain every allowed source
        expansion and must be searched directly without further expansion.

    Raises
    ------
    ValueError
        Inputs are empty, the reported peptide is absent from its parent, or a
        supplied variant cannot be traced with the configured transformations.
    """
    peptide, parent, original = map(normalize_peptide_sequence, (peptide, parent, original))
    if not all((peptide, parent, original)) or max_substitutions < 1:
        raise ValueError("Nonempty sequences and positive substitution budget required")
    starts = tuple(placements(peptide, parent))
    if not starts:
        raise ValueError("Reported peptide is absent from its named parent")
    variants = tuple(sorted({original, *(normalize_peptide_sequence(value) for value in mass_variants)}))
    if any(not variant for variant in variants):
        raise ValueError("Empty recorded mass variant")
    profiles = _variant_profiles(original, variants, modified_predictions, max_substitutions)
    patterns = tuple(sorted(set(anchor_patterns)))
    projections: set[Projection] = set()
    rejected: set[RejectedProjection] = set()
    for start in starts:
        mass, failures = _mass_projections(peptide, parent, original, variants, start, max_substitutions, profiles)
        projections.update(mass)
        rejected.update(failures)
        bags, bag_failures = _bag_projections(peptide, parent, original, patterns, start)
        projections.update(bags)
        rejected.update(bag_failures)
    return ProjectionResult(tuple(sorted(projections)), tuple(sorted(rejected)))
