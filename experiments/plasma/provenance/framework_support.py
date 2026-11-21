"""Recover which residues of each peptide query the original prediction resolved in order.

An accepted peptide is a stretch of one or more AlphaNovo predictions, its parents. Each parent
recorded an anchor-bag pattern (``alphanovo.utils.anchor_bag_matcher``): anchors are residues it
resolved in order, bags are residues it fixed only by composition. For every ordered variant and
anchor-bag query of a peptide, this module follows the parent's anchors onto the query and returns
support masks, integers whose set bits mark resolved query residues. Residues reached through a
recorded mass-equivalent substitution count when their source residues were resolved.

Alternative masks of one query stay separate, so ``framework_matching`` never combines support from
incompatible readings of a parent. The inputs are the mapping evidence and the canonical manifest
that names the raw prediction files; the masks stay in memory.
"""

import json
from collections import defaultdict
from functools import lru_cache
from itertools import batched, islice
from pathlib import Path
from typing import ClassVar

from loguru import logger

from alphanovo.cli.extend_fasta import FilterOptions, load_filtered_peptides
from alphanovo.utils.anchor_bag_matcher import element_width, parse_pattern, render_pattern, whole_pattern_match
from alphanovo.utils.fasta_mapping import fork_pool
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.provenance.peptide_projection import (
    PatternWalk,
    build_coordinate_graph,
    cached_coordinate_graph,
    cam_profile_steps,
    carbamidomethyl_sites,
    mass_alignment_steps,
    ordered_mass_variants,
    pattern_walks,
    placements,
    project_bag_segments,
    slice_bag_units,
)
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence
from experiments.plasma.provenance.sequence_relation import resolved_bag_variants


def _normalized_pattern(pattern: str) -> str:
    elements = parse_pattern(pattern, normalizer=normalize_peptide_sequence)
    if not elements or any(not element for element in elements):
        raise ValueError(f"Invalid raw model pattern: {pattern}")
    return render_pattern(elements)


def _raw_sources(manifest: dict, wanted: set[str]) -> tuple[dict, dict, list[str]]:
    options = FilterOptions(score_min=manifest["score_min"], use_anchor_bags=True, use_mass_equiv=True)
    patterns, modified = defaultdict(set), defaultdict(set)
    paths = sorted(Path(path) for path in manifest["inputs"] if path.endswith("_predictions.csv"))
    if not paths:
        raise ValueError("Canonical configuration contains no raw prediction CSV inputs")
    for path in paths:
        originals, bags, modifications, *_counts = load_filtered_peptides(path, options)
        for index, (original, pattern) in enumerate(zip(originals, bags, strict=True)):
            if original not in wanted:
                continue
            if modifications and "[Carbamidomethyl@C]" in modifications[index]:
                modified[original].add(carbamidomethyl_sites(original, modifications[index]))
            if pattern in {"", "nan"}:
                continue
            normalized = _normalized_pattern(pattern)
            _resolved_mask(normalized, original)
            patterns[original].add(normalized)
        logger.info("Loaded raw resolved-source evidence from {}", path)
    return dict(patterns), dict(modified), [str(path) for path in paths]


def _resolved_mask(pattern: str, original: str) -> tuple[bool, ...]:
    elements = parse_pattern(pattern, normalizer=str)
    if not whole_pattern_match(elements, original):
        raise ValueError(f"Raw model pattern does not describe its original sequence: {pattern}")
    return tuple(
        value
        for element in elements
        for value in ([True] * len(element) if isinstance(element, str) else [False] * element.total())
    )


def _source_steps(original: str, target: str, state: tuple, sites: frozenset) -> set:
    if sites:
        return cam_profile_steps(original, target, state, sites)
    return mass_alignment_steps(original, target, *state)


def _ordered_windows(original: str, parent: str, budget: int, sites: frozenset) -> tuple:
    matches = set()
    for left in range(len(parent)):
        pending = [(0, left, budget)]
        seen = set(pending)
        while pending:
            i, j, remaining = pending.pop()
            if i == len(original):
                matches.add((left, j))
                continue
            for successor in _source_steps(original, parent, (i, j, remaining), sites):
                if successor not in seen:
                    seen.add(successor)
                    pending.append(successor)
    return tuple(sorted(matches))


def _bag_walks(patterns: set[str], parent: str) -> tuple[PatternWalk, ...]:
    return tuple(pattern_walks(sorted(pattern for pattern in patterns if "[" in pattern), parent))


def _source_placements(original: str, parent: str, patterns: set[str], budget: int, profiles: set) -> tuple:
    graphs = []
    for profile in [None, *sorted(profiles, key=lambda values: tuple(sorted(values)))]:
        sites = profile or frozenset()
        for left, right in _ordered_windows(original, parent, budget, sites):
            graph = build_coordinate_graph(
                original, parent[left:right], budget, cam_sites=sites, modified_profile=bool(sites)
            )
            graphs.append((left, right, graph, profile))
    return tuple(graphs), _bag_walks(patterns, parent)


def _unit_mask(base: tuple, target: tuple) -> int:
    mask, position = 0, 0
    for source, unit in zip(base, target, strict=True):
        width = element_width(unit)
        if isinstance(source, str):
            mask |= ((1 << width) - 1) << position
        position += width
    return mask


def _graph_profile_masks(  # noqa: PLR0913
    graph: tuple, source_mask: int, lo: int, hi: int, sites: frozenset[int], target: str
) -> set[tuple[int, frozenset[int]]]:
    """Keep coherent complete atomic paths, including both retained boundary cuts."""
    initial = graph[0][0]
    labels = {initial: {(0, 0, frozenset())}}
    result = set()
    terminal = max((state[0], state[1]) for state, _ in graph)
    for state, successors in graph:
        current = labels.pop(state, set())
        cuts = (1 if state[1] == lo else 0) | (2 if state[1] == hi else 0)
        current = {(mask, seen | cuts, profile) for mask, seen, profile in current}
        if state[:2] == terminal:
            result.update(
                ((mask >> lo) & ((1 << (hi - lo)) - 1), profile) for mask, seen, profile in current if seen == 3
            )
        for successor in successors:
            source_width = successor[0] - state[0]
            resolved = (source_mask >> state[0]) & ((1 << source_width) - 1) == (1 << source_width) - 1
            added = (((1 << (successor[1] - state[1])) - 1) << state[1]) if resolved else 0
            retained_site = (
                state[0] in sites
                and lo <= state[1] < hi
                and successor[:2] == (state[0] + 1, state[1] + 1)
                and target[state[1]] == "C"
            )
            mapped = frozenset({state[1] - lo}) if retained_site else frozenset()
            labels.setdefault(successor, set()).update(
                (mask | added, seen, profile | mapped) for mask, seen, profile in current
            )
    return result


def _whole_graph_masks(graph: tuple, source_masks: set[int]) -> set[int]:
    terminal = max(state[:2] for state, _ in graph)
    target_length = terminal[1]
    target_bits = (1 << target_length) - 1
    # Retain the original mask above the target bits so alternative sources
    # traverse the graph together without unioning their residue support.
    labels = {graph[0][0]: {mask << target_length for mask in source_masks}}
    result = set()
    for state, successors in graph:
        current = labels.pop(state, set())
        if state[:2] == terminal:
            result.update(value & target_bits for value in current)
        for successor in successors:
            required = ((1 << (successor[0] - state[0])) - 1) << (target_length + state[0])
            added = ((1 << (successor[1] - state[1])) - 1) << state[1]
            labels.setdefault(successor, set()).update(
                value | added if value & required == required else value for value in current
            )
    return result


def _ordered_queries(peptide: str, evidence: PeptideMappingEvidence) -> tuple[str, ...]:
    return tuple(
        sorted({normalize_peptide_sequence(peptide), *map(normalize_peptide_sequence, evidence.mass_equivalents)})
    )


def _map_ordered_masks(
    source: str,
    queries: tuple[str, ...],
    masks: set[int],
    budget: int,
    *,
    cam_sites: frozenset[int] = frozenset(),
) -> dict[str, set[int]]:
    result = defaultdict(set)
    masks = masks - {0}
    if not masks:
        return result
    full_mask = (1 << len(source)) - 1
    ordinary = ordered_mass_variants(source, budget) if full_mask in masks else frozenset()
    for query in queries:
        if query == source:
            result[query].update(masks)
            continue
        if query in ordinary:
            result[query].add((1 << len(query)) - 1)
            continue
        try:
            graph = cached_coordinate_graph(source, query, budget, cam_sites=cam_sites)
        except ValueError:
            continue
        result[query].update(_whole_graph_masks(graph, masks))
    return result


def _retained_mask(base: tuple, slices: tuple, target: tuple) -> int:
    """Mark the retained residues that come from ordered anchors of the original pattern."""
    mask, position = 0, 0
    for retained in slices:
        width = element_width(target[retained.unit_index]) if retained.whole else retained.retained
        if isinstance(base[retained.unit_index], str):
            mask |= ((1 << width) - 1) << position
        position += width
    return mask


def _projected_bag_masks(
    parent: str, start: int, stop: int, patterns: set[str], wanted: set[str]
) -> dict[str, set[int]]:
    """Map each wanted bag query projected from the parent's patterns onto one peptide span to its masks."""
    result = defaultdict(set)
    for _pattern, base, variants, witness, left, right in pattern_walks(patterns, parent):
        lo, hi = max(start, left), min(stop, right)
        if lo >= hi:
            continue
        slices, failure = slice_bag_units(base, witness, parent, left, lo, hi)
        if failure:
            continue
        for target in variants:
            segments = project_bag_segments(slices, target)
            if segments is None:
                continue
            projected = parent[start:lo] + segments[0] + parent[hi:stop]
            if projected in wanted:
                result[projected].add(_retained_mask(base, slices, target) << (lo - start))
    return result


def _parent_masks(original: str, parent: str, patterns: set[str], modified: set, budget: int) -> tuple:
    graphs, walks = _source_placements(original, parent, patterns, budget, modified)
    masks = {
        sum(int(value) << index for index, value in enumerate(_resolved_mask(pattern, original)))
        for pattern in patterns
    }
    return graphs, walks, masks


def _peptide_masks(start: int, stop: int, placement: tuple, profiles: set, parent: str) -> dict:
    graphs, walks, masks = placement
    result = defaultdict(set)
    for left, right, graph, generating_profile in graphs:
        lo, hi = max(start, left), min(stop, right)
        if lo >= hi:
            continue
        compatible_profiles = {frozenset(), *profiles} if generating_profile is None else {generating_profile}
        for mask in masks:
            for sites in compatible_profiles:
                for value, local_sites in _graph_profile_masks(
                    graph, mask, lo - left, hi - left, sites, parent[left:right]
                ):
                    shifted = frozenset(site + lo - start for site in local_sites)
                    result[shifted].add(value << (lo - start))
    result[frozenset()].update(_bag_peptide_masks(start, stop, walks))
    return result


def _bag_peptide_masks(start: int, stop: int, walks: tuple) -> set[int]:
    result = set()
    for _pattern, base, _variants, witness, left, right in walks:
        lo, hi = max(start, left), min(stop, right)
        if lo >= hi:
            continue
        # Atomic expanded anchors cannot be cut; unordered source bags remain zero.
        position, valid = left, True
        for source, target in zip(base, witness, strict=True):
            end = position + element_width(target)
            if isinstance(source, str) and (position < lo < end or position < hi < end):
                valid = False
                break
            position = end
        if valid:
            mask = _unit_mask(base, witness)
            result.add(((mask >> (lo - left)) & ((1 << (hi - lo)) - 1)) << (lo - start))
    return result


class _SupportState:
    evidence: ClassVar[dict[str, PeptideMappingEvidence]] = {}
    raw: ClassVar[dict] = {}
    modified: ClassVar[dict] = {}
    budget = 0


@lru_cache(maxsize=128)
def _cached_parent_masks(original: str, parent: str) -> tuple:
    return _parent_masks(
        original,
        parent,
        _SupportState.raw[original],
        _SupportState.modified.get(original, set()),
        _SupportState.budget,
    )


def _freeze_support(peptide: str, item: PeptideMappingEvidence, support: dict) -> dict:
    queries = set(_ordered_queries(peptide, item))
    queries.update(
        render_pattern(variant.elements)
        for pattern in item.anchor_bags
        for variant in resolved_bag_variants(item, pattern)
    )
    return {query: tuple(sorted(support.get(query, ()))) for query in sorted(queries)}


def _recover_peptide(peptide: str) -> dict:
    """Recover one peptide with all its original parent links kept together."""
    item = _SupportState.evidence[peptide]
    normalized = normalize_peptide_sequence(peptide)
    queries = _ordered_queries(peptide, item)
    bags = {
        render_pattern(variant.elements)
        for pattern in item.anchor_bags
        for variant in resolved_bag_variants(item, pattern)
    }
    support, ordered_masks = defaultdict(set), defaultdict(set)
    for parent in item.alpha_representatives:
        patterns = _SupportState.raw[parent]
        modified = _SupportState.modified.get(parent, set())
        placement = _cached_parent_masks(parent, parent)
        for start in placements(normalized, parent):
            stop = start + len(normalized)
            for sites, masks in _peptide_masks(start, stop, placement, modified, parent).items():
                ordered_masks[sites].update(masks)
            for query, mapped in _projected_bag_masks(parent, start, stop, patterns, bags).items():
                support[query].update(mapped)
    for sites, masks in ordered_masks.items():
        for query, mapped in _map_ordered_masks(
            normalized, queries, masks, _SupportState.budget, cam_sites=sites
        ).items():
            support[query].update(mapped)
    return _freeze_support(peptide, item, support)


def _recover_chunk(peptides: tuple[str, ...]) -> dict:
    return {peptide: _recover_peptide(peptide) for peptide in peptides}


def framework_support(path: Path, evidence: dict[str, PeptideMappingEvidence], *, workers: int) -> dict:
    """Return coherent alternative source masks and their configured input paths.

    Multiple workers share the read-only canonical inputs. Coherent alternative
    masks remain separate during framework matching.
    """
    manifest = json.loads((path.parent / "01_provenance_manifest.json").read_text())
    wanted = {parent for item in evidence.values() for parent in item.alpha_representatives}
    raw, modified, _ = _raw_sources(manifest, wanted)
    if missing := wanted - raw.keys():
        raise ValueError(f"Missing raw patterns for framework support: {sorted(missing)[:5]}")
    _SupportState.evidence, _SupportState.raw, _SupportState.modified = evidence, raw, modified
    _SupportState.budget = manifest["mass_equiv_max_substitutions"]
    _cached_parent_masks.cache_clear()
    try:
        result = {}
        chunks = batched(evidence, max(1, min(4, len(evidence) // (8 * workers))), strict=False)
        with fork_pool(workers) as pool:
            while batch := list(islice(chunks, workers * 2)):
                for rows in map(_recover_chunk, batch) if pool is None else pool.map(_recover_chunk, batch):
                    result.update(rows)
        return result
    finally:
        _SupportState.evidence, _SupportState.raw, _SupportState.modified = {}, {}, {}
        _cached_parent_masks.cache_clear()
