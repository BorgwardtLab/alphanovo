"""Locate original predictions in their FASTA parents and identify resolved residue positions."""

import csv
import json
from collections import defaultdict
from pathlib import Path

from loguru import logger

from alphanovo.cli.extend_fasta import FilterOptions, load_filtered_peptides
from alphanovo.utils.anchor_bag_matcher import parse_pattern
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.provenance.peptide_projection import (
    _bag_units,
    _build_coordinate_graph,
    _cam_sites,
    _pattern_matches,
    _profile_steps,
    _steps,
    _unit_variants,
)


def _load_links(path: Path, peptides: set[str]) -> dict:
    result = {}
    csv.field_size_limit(max(csv.field_size_limit(), path.stat().st_size))
    with path.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["peptide"] in peptides:
                result[row["peptide"]] = json.loads(row["parent_prediction_links"])
    if result.keys() != peptides:
        raise ValueError("Mapping evidence does not cover every residual peptide")
    return result


def _normalized_pattern(pattern: str) -> str:
    elements = parse_pattern(pattern, normalizer=normalize_peptide_sequence)
    if not elements or any(not element for element in elements):
        raise ValueError(f"Invalid raw model pattern: {pattern}")
    return "".join(
        element if isinstance(element, str) else "[" + "".join(sorted(element.elements())) + "]" for element in elements
    )


def _raw_sources(manifest: dict, wanted: set[str]) -> tuple[dict, dict, list[str]]:
    options = FilterOptions(score_min=manifest["score_min"], use_anchor_bags=True, use_mass_equiv=True)
    patterns, modified = defaultdict(set), defaultdict(set)
    paths = sorted(Path(path) for path in manifest["inputs"] if path.endswith("_predictions.csv"))
    if not paths:
        raise ValueError("Canonical configuration contains no raw prediction CSV inputs")
    for path in paths:
        originals, bags, modifications, *_counts = load_filtered_peptides(path, options, normalize_peptide_sequence)
        for index, (original, pattern) in enumerate(zip(originals, bags, strict=True)):
            if original not in wanted:
                continue
            if modifications and "[Carbamidomethyl@C]" in modifications[index]:
                modified[original].add(_cam_sites(original, modifications[index]))
            if pattern in {"", "nan"}:
                continue
            normalized = _normalized_pattern(pattern)
            _resolved_mask(normalized, original)
            patterns[original].add(normalized)
        logger.info("Loaded raw resolved-source evidence from {}", path)
    return dict(patterns), dict(modified), [str(path) for path in paths]


def _resolved_mask(pattern: str, original: str) -> tuple[bool, ...]:
    elements = parse_pattern(pattern, normalizer=str)
    if (0, len(original)) not in _pattern_matches(tuple(elements), original):
        raise ValueError(f"Raw model pattern does not describe its original sequence: {pattern}")
    return tuple(
        value
        for element in elements
        for value in ([True] * len(element) if isinstance(element, str) else [False] * element.total())
    )


def _source_steps(original: str, target: str, state: tuple, sites: frozenset) -> set:
    if sites:
        return _profile_steps(original, target, state, sites)
    return _steps(original, target, *state)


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


def _bag_walks(patterns: set[str], parent: str) -> tuple:
    result = []
    for pattern in sorted(patterns):
        if "[" not in pattern:
            continue
        base = _bag_units(pattern)
        for witness in _unit_variants(base):
            for left, right in _pattern_matches(witness, parent):
                result.append((base, witness, left, right))
    return tuple(result)


def _placements(original: str, parent: str, patterns: set[str], budget: int, profiles: set) -> tuple:
    graphs = []
    for profile in [None, *sorted(profiles, key=lambda values: tuple(sorted(values)))]:
        sites = profile or frozenset()
        for left, right in _ordered_windows(original, parent, budget, sites):
            graph = _build_coordinate_graph(
                original, parent[left:right], budget, cam_sites=sites, modified_profile=bool(sites)
            )
            graphs.append((left, right, graph, profile))
    return tuple(graphs), _bag_walks(patterns, parent)


def _peptide_starts(peptide: str, parent: str) -> tuple[int, ...]:
    positions, start = [], parent.find(peptide)
    while start >= 0:
        positions.append(start)
        start = parent.find(peptide, start + 1)
    if not positions:
        raise ValueError("Recorded peptide is absent from its named parent")
    return tuple(positions)
