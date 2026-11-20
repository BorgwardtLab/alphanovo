"""Recover framework-support coordinates without resolving original unordered bags."""

import gc
import json
import multiprocessing
import os
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from itertools import islice
from pathlib import Path
from time import monotonic
from typing import ClassVar

from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.provenance.peptide_projection import (
    _bag_slices,
    _bag_units,
    _candidate_variants,
    _coordinate_graph,
    _pattern_matches,
    _pattern_text,
    _target_bag_segments,
    _unit_variants,
)
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence
from experiments.plasma.provenance.resolved_query_evidence import (
    _load_links,
    _peptide_starts,
    _placements,
    _raw_sources,
    _resolved_mask,
)
from experiments.plasma.provenance.sequence_relation import resolved_bag_variants


def _width(unit: str | Counter) -> int:
    return len(unit) if isinstance(unit, str) else unit.total()


def _unit_mask(base: tuple, target: tuple) -> int:
    mask, position = 0, 0
    for source, unit in zip(base, target, strict=True):
        width = _width(unit)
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
    ordinary = _candidate_variants(source, budget) if full_mask in masks else frozenset()
    for query in queries:
        if query == source:
            result[query].update(masks)
            continue
        if query in ordinary:
            result[query].add((1 << len(query)) - 1)
            continue
        try:
            graph = _coordinate_graph(source, query, budget, cam_sites=cam_sites)
        except ValueError:
            continue
        result[query].update(_whole_graph_masks(graph, masks))
    return result


def _raw_support(peptide: str, evidence: PeptideMappingEvidence) -> dict[str, set[int]]:
    queries = _ordered_queries(peptide, evidence)
    result = defaultdict(set)
    if not evidence.anchor_bags:
        for query in queries:
            result[query].add((1 << len(query)) - 1)
        return result
    seeds = defaultdict(set)
    for pattern in evidence.anchor_bags:
        base = _bag_units(pattern)
        for target in _unit_variants(base):
            mask = _unit_mask(base, target)
            result[_pattern_text(target)].add(mask)
            length = sum(map(_width, target))
            for query in queries:
                if (0, len(query)) in _pattern_matches(target, query):
                    seeds[query].add(mask)
            if length == 0:
                raise ValueError(f"Empty raw framework evidence for {peptide}")
    for source, masks in seeds.items():
        for query, mapped in _map_ordered_masks(source, queries, masks, 2).items():
            result[query].update(mapped)
    return result


def _projected_bag_masks(parent: str, start: int, stop: int, patterns: set[str], wanted: set[str]) -> dict:  # noqa: C901
    result = defaultdict(set)
    for pattern in patterns:
        base = _bag_units(pattern)
        variants = _unit_variants(base)
        for witness in variants:
            for left, right in _pattern_matches(witness, parent):
                lo, hi = max(start, left), min(stop, right)
                if lo >= hi:
                    continue
                slices, failure = _bag_slices(base, witness, parent, left, lo, hi)
                if failure:
                    continue
                for target in variants:
                    segments = _target_bag_segments(slices, target)
                    if segments is None:
                        continue
                    projected = parent[start:lo] + segments[0] + parent[hi:stop]
                    if projected not in wanted:
                        continue
                    position, mask = lo - start, 0
                    for retained in slices:
                        unit = target[retained.unit_index]
                        width = _width(unit) if retained.whole else retained.retained
                        if isinstance(base[retained.unit_index], str):
                            mask |= ((1 << width) - 1) << position
                        position += width
                    result[projected].add(mask)
    return result


def _parent_masks(original: str, parent: str, patterns: set[str], modified: set, budget: int) -> tuple:
    graphs, walks = _placements(original, parent, patterns, budget, modified)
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
    for base, witness, left, right in walks:
        lo, hi = max(start, left), min(stop, right)
        if lo >= hi:
            continue
        # Atomic expanded anchors cannot be cut; unordered source bags remain zero.
        position, valid = left, True
        for source, target in zip(base, witness, strict=True):
            end = position + _width(target)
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
    links: ClassVar[dict] = {}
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
        _pattern_text(variant.elements)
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
        _pattern_text(variant.elements)
        for pattern in item.anchor_bags
        for variant in resolved_bag_variants(item, pattern)
    }
    support, ordered_masks = defaultdict(set), defaultdict(set)
    for parent, originals in _SupportState.links[peptide].items():
        for original in originals:
            patterns = _SupportState.raw[original]
            modified = _SupportState.modified.get(original, set())
            placement = _cached_parent_masks(original, parent)
            for start in _peptide_starts(normalized, parent):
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


def _recover_chunk(peptides: tuple[str, ...]) -> tuple:
    return os.getpid(), [(peptide, _recover_peptide(peptide)) for peptide in peptides]


def _canonical_support(path: Path, evidence: dict, manifest: dict, *, workers: int) -> tuple[dict, dict]:  # noqa: C901, PLR0912, PLR0915
    links = _load_links(path, set(evidence))
    for peptide, parents in links.items():
        if not parents or any(not originals for originals in parents.values()):
            raise ValueError(f"Framework non-bagged provenance missing full parent_prediction_links for {peptide}")
    wanted = {original for parents in links.values() for originals in parents.values() for original in originals}
    raw, modified, _inputs = _raw_sources(manifest, wanted)
    missing = sorted(wanted - raw.keys())
    if missing:
        raise ValueError(
            f"Framework non-bagged provenance missing raw model patterns for {len(missing)} originals: {missing[:5]}"
        )
    result, pids = {}, set()
    started = last_log = monotonic()
    chunk_size = max(1, min(4, len(evidence) // (workers * 8)))
    peptides = iter(evidence)
    chunks = iter(lambda: tuple(islice(peptides, chunk_size)), ())
    _cached_parent_masks.cache_clear()
    _SupportState.evidence, _SupportState.links = evidence, links
    _SupportState.raw, _SupportState.modified = raw, modified
    _SupportState.budget = manifest["mass_equiv_max_substitutions"]
    froze = False
    logger.info("recovering non-bagged support for {:,} peptides with {} workers", len(links), workers)

    def accept(completed: tuple) -> None:
        nonlocal last_log
        pid, rows = completed
        pids.add(pid)
        result.update(rows)
        now = monotonic()
        if now - last_log >= 60:
            logger.info(
                "support recovery: {:,}/{:,} peptides, {} executing processes, {:.1f}s elapsed",
                len(result),
                len(evidence),
                len(pids),
                now - started,
            )
            last_log = now

    try:
        if workers == 1:
            for chunk in chunks:
                accept(_recover_chunk(chunk))
        else:
            gc.collect()
            if not gc.get_freeze_count():
                gc.freeze()
                froze = True
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
                pending = {pool.submit(_recover_chunk, chunk) for chunk in islice(chunks, workers * 2)}
                while pending:
                    done, pending = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
                    now = monotonic()
                    if not done and now - last_log >= 60:
                        logger.info(
                            "support recovery: {:,}/{:,} peptides, {:,} chunks pending, {:.1f}s elapsed",
                            len(result),
                            len(evidence),
                            len(pending),
                            now - started,
                        )
                        last_log = now
                    for future in done:
                        accept(future.result())
                    done.clear()
                    for chunk in islice(chunks, workers * 2 - len(pending)):
                        pending.add(pool.submit(_recover_chunk, chunk))
    finally:
        _cached_parent_masks.cache_clear()
        _SupportState.evidence = {}
        _SupportState.links = {}
        _SupportState.raw = {}
        _SupportState.modified = {}
        _SupportState.budget = 0
        if froze:
            gc.unfreeze()
    elapsed = monotonic() - started
    logger.info("support recovery complete: {:,} peptides in {:.1f}s", len(result), elapsed)
    return result, {
        "mode": "serial" if workers == 1 else "fork",
        "requested_workers": workers,
        "worker_pids": sorted(pids),
        "executing_processes": len(pids),
        "peptides": len(result),
        "chunk_size": chunk_size,
        "max_pending_chunks": workers * 2 if workers > 1 else 1,
        "elapsed_seconds": elapsed,
    }


def _support_inputs(path: Path, *, projected: bool) -> tuple[list[str], dict]:
    if not projected:
        return [str(path.resolve())], {}
    manifest_path = path.parent / "01_provenance_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    raw = [name for name in manifest["inputs"] if name.endswith("_predictions.csv")]
    if not raw:
        raise ValueError("Canonical configuration contains no raw prediction CSV inputs")
    return [str(path.resolve()), str(manifest_path.resolve()), *raw], manifest


def framework_support(path: Path, evidence: dict[str, PeptideMappingEvidence], *, workers: int) -> tuple[dict, dict]:
    """Return coherent alternative source masks and their configured input paths.

    Multiple workers share the read-only canonical inputs. Coherent alternative
    masks remain separate during framework matching.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    projected = {
        peptide: item for peptide, item in evidence.items() if item.anchor_bag_representation == "projected_complete"
    }
    inputs, manifest = _support_inputs(path, projected=bool(projected))
    if projected:
        support, recovery = _canonical_support(path, projected, manifest, workers=workers)
    else:
        support, recovery = (
            {},
            {
                "mode": "serial",
                "requested_workers": workers,
                "executing_processes": int(bool(evidence)),
                "worker_pids": [os.getpid()] if evidence else [],
                "peptides": len(evidence),
            },
        )
    for peptide, item in evidence.items():
        if item.anchor_bag_representation == "raw":
            support[peptide] = _freeze_support(peptide, item, _raw_support(peptide, item))
    unsupported = [
        {"peptide": peptide, "query": query}
        for peptide in sorted(support)
        for query, masks in sorted(support[peptide].items())
        if not masks
    ]
    if unsupported:
        logger.warning(
            "{} framework queries have no recoverable non-bagged source support; examples: {}",
            len(unsupported),
            unsupported[:5],
        )
    logger.info("framework support ready: {:,} peptides, {:,} unsupported queries", len(support), len(unsupported))
    return support, {
        "inputs": inputs,
        "queries_without_source_support": len(unsupported),
        "unsupported_queries": unsupported,
        "alternative_source_masks": "kept_separate_not_residuewise_unioned",
        "execution": recovery,
    }
