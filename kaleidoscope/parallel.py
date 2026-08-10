"""Exact peptide search over bounded work units.

Reference windows, single transcripts, and variant-anchor groups are independent units.
Workers inherit the reference, annotation, and Aho-Corasick automaton through a copy-on-write
fork pool, and the parent merges every unit result into one global row identity, so worker
count and completion order cannot change the output.

Every unit returns its own duration and hit count in a ``_UnitResult``, and every run logs how well
the planner's estimate predicted the truth. The parent's merge is bounded, so a result set larger
than any real one fails with a named row instead of an OOM kill after hours of search.
"""

import bisect
import gc
import math
import multiprocessing as mp
import operator
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from heapq import heappush, heappushpop
from itertools import chain
from multiprocessing.pool import Pool
from pathlib import Path
from time import monotonic
from types import ModuleType
from typing import NamedTuple, cast, get_args

import pandas as pd
from loguru import logger

import alphanovo.utils.anchor_bag_matcher as anchor_bag_matcher_module
import alphanovo.utils.mass_equivalent as mass_equivalent_module
import kaleidoscope.annotate as annotate_module
import kaleidoscope.competition as competition_module
import kaleidoscope.complexity as complexity_module
import kaleidoscope.coordinate_map as coordinate_map_module
import kaleidoscope.deliverables as deliverables_module
import kaleidoscope.fdr as fdr_module
import kaleidoscope.ig as ig_module
import kaleidoscope.orf as orf_module
import kaleidoscope.prediction_validation as prediction_validation_module
import kaleidoscope.search as search_module
import kaleidoscope.transcriptome as transcriptome_module
import kaleidoscope.translate as translate_module
import kaleidoscope.variant_paths as variant_paths_module
import kaleidoscope.variant_preparation as variant_preparation_module
import kaleidoscope.variants as variants_module
import kaleidoscope.work_units as work_units_module
from kaleidoscope.annotate import GtfIndex
from kaleidoscope.coordinate_map import CoordinateMap, CoordinateView, RefPos, overlapping_variant_ids
from kaleidoscope.deliverables import (
    PROVENANCE_COLUMNS,
    REALIZATION_COLUMNS,
    _HitProjection,
    _project_hit,
    _provenance_row,
    _realization_row,
    _resolve_hit_positions,
)
from kaleidoscope.orf import iter_six_frame_orfs
from kaleidoscope.search import Hit, MatchMode, PeptideSearcher
from kaleidoscope.transcriptome import Exon, build_transcript_orfs, iter_variant_transcript_orfs
from kaleidoscope.translate import is_mitochondrial_contig
from kaleidoscope.variant_paths import enumerate_variant_paths, genome_sequence_variants
from kaleidoscope.variants import SmallVariant, variant_sort_key
from kaleidoscope.work_units import (
    WINDOW_SIZE_DEFAULT,
    _Unit,
    _UnitKind,
    build_shared_paths,
    build_work_units,
    source_implementation_identity,
)

# Read-only state shared with fork-pool workers, set in the parent before the pool starts.
_STATE: dict = {}
_PROGRESS_LOG_INTERVAL_SECONDS = 60.0
# Named in the end-of-run cost-model line, so the ten worst offenders are on the record without an
# operator having to reconstruct them from log timestamps.
_SLOWEST_UNITS_REPORTED = 10
# A real transcript batch holds hundreds of IDs. Three plus a dropped count identifies the batch
# (batching is deterministic) and keeps one log line readable.
_UNIT_LABEL_TRANSCRIPTS_MAX = 3
_SEARCH_IMPLEMENTATION_DEPENDENCIES: tuple[ModuleType, ...] = (
    anchor_bag_matcher_module,
    mass_equivalent_module,
    annotate_module,
    competition_module,
    complexity_module,
    coordinate_map_module,
    deliverables_module,
    fdr_module,
    ig_module,
    orf_module,
    prediction_validation_module,
    search_module,
    transcriptome_module,
    translate_module,
    variant_paths_module,
    variant_preparation_module,
    variants_module,
    work_units_module,
)
# "both" means one row identity was reached by both of the other two modes, so the bit of every
# mode seen for an identity is OR-ed together and mapped back through the inverse table.
_MATCH_MODE_BITS: dict[MatchMode, int] = {"resolved_sequence": 1, "bag_resolved": 2, "both": 3}
assert len(set(_MATCH_MODE_BITS.values())) == len(_MATCH_MODE_BITS), "every match mode needs unique bits"
_MATCH_MODE_FROM_BITS: dict[int, MatchMode] = {bits: mode for mode, bits in _MATCH_MODE_BITS.items()}
assert set(_MATCH_MODE_BITS) == set(get_args(MatchMode)), "the bit table must cover every match mode"
_MISSING_SCORE = object()
_CompactRow = tuple[object, ...]
# `_merge` holds every distinct output row in the parent, so this is the one term in the pipeline
# that scales with the answer rather than with the input, and nothing bounded it. Measured with
# tracemalloc over a real 200,000-row merge of 25-column provenance rows carrying realistic unique
# `segments` strings: 1,071 bytes of peak and 16.5 us of serial parent time per row.
_ROW_PEAK_BYTES = 1_071
# Five million rows is therefore 5.36 GB of peak and 82 s of merge -- 11x the largest real output
# ever observed (455,717 target mappings for one plasma sample) and survivable on the machines this
# runs on, whereas twenty million would be 21.4 GB, i.e. an OOM kill in the parent after the entire
# multi-hour search has finished and before anything is written. A realization row is 10 columns
# with no per-row unique string, so the same count bounds a strictly smaller footprint there.
PROVENANCE_ROWS_MAX = 5_000_000
REALIZATION_ROWS_MAX = 5_000_000
_PROVENANCE_MODE_INDEX = PROVENANCE_COLUMNS.index("match_mode")
_REALIZATION_MODE_INDEX = REALIZATION_COLUMNS.index("match_mode")
_PROVENANCE_SCORE_INDEX = PROVENANCE_COLUMNS.index("max_source_score")
_PROVENANCE_SCORE_IDENTITY_INDEX = _PROVENANCE_SCORE_INDEX - (_PROVENANCE_MODE_INDEX < _PROVENANCE_SCORE_INDEX)


@dataclass(frozen=True)
class _RowTable:
    """One output table's compact-row layout, and the bound its accumulation may not cross."""

    name: str
    columns: tuple[str, ...]
    mode_index: int
    row_limit: int
    missing_identity_index: int | None = None


_PROVENANCE_TABLE = _RowTable(
    "provenance",
    tuple(PROVENANCE_COLUMNS),
    _PROVENANCE_MODE_INDEX,
    PROVENANCE_ROWS_MAX,
    _PROVENANCE_SCORE_IDENTITY_INDEX,
)
_REALIZATION_TABLE = _RowTable(
    "realization",
    tuple(REALIZATION_COLUMNS),
    _REALIZATION_MODE_INDEX,
    REALIZATION_ROWS_MAX,
)


class _UnitResult(NamedTuple):
    """One completed work unit: what it was, what it cost, and what it found.

    ``elapsed_seconds`` and ``hit_count`` exist so a run reports its own scheduling behaviour.
    Without them a slow run and a stuck run log identically, and the only way to learn that the
    last 10% of units were taking 74-78% of search wall time was to diff timestamps in a SLURM log.
    """

    unit: _Unit
    elapsed_seconds: float
    hit_count: int
    provenance_rows: list[_CompactRow]
    realization_rows: list[_CompactRow]


# What a unit handler returns: hits projected, then the two deduplicated row lists. `_run_unit`
# times the handler and turns this into a `_UnitResult`.
_UnitReduction = tuple[int, list[_CompactRow], list[_CompactRow]]


class _RowAccumulator:
    """Deduplicate compact rows while retaining all match-mode evidence."""

    __slots__ = ("_provenance", "_realizations")

    def __init__(self) -> None:
        self._provenance: dict[_CompactRow, int] = {}
        self._realizations: dict[_CompactRow, int] = {}

    @staticmethod
    def _add(rows: dict[_CompactRow, int], row: _CompactRow, table: _RowTable) -> None:
        mode_index = table.mode_index
        mode = row[mode_index]
        if not isinstance(mode, str) or mode not in _MATCH_MODE_BITS:
            raise ValueError(f"unknown match mode: {mode}")
        identity = row[:mode_index] + row[mode_index + 1 :]
        # The score is always a Python float (`deliverables.py` fills it with `float(...)`), so
        # `math.isnan` is exactly equivalent to `pd.isna` here and 2.6x faster (96 ns vs 249 ns) on
        # the millions of provenance rows this merges. A non-float now raises instead of silently
        # answering False.
        missing_index = table.missing_identity_index
        if missing_index is not None and math.isnan(cast("float", identity[missing_index])):
            identity = (*identity[:missing_index], _MISSING_SCORE, *identity[missing_index + 1 :])
        previous = rows.get(identity)
        rows[identity] = _MATCH_MODE_BITS[mode] if previous is None else previous | _MATCH_MODE_BITS[mode]
        # Only a new identity can cross the bound, so a deduplicated row skips the check entirely
        # and a new one pays one integer comparison, ~20 ns against the 16.5 us this row already
        # costs. A promiscuous query set is a real input, not a bug, so this reports the offending
        # row instead of truncating: an OOM kill here lands after the whole search has finished.
        if previous is None and len(rows) > table.row_limit:
            raise RuntimeError(
                f"the parent merge accumulated more than {table.row_limit} distinct {table.name} "
                f"rows, about {table.row_limit * _ROW_PEAK_BYTES / 1e9:.2f} GB of peak memory; "
                f"the row that crossed the bound is {dict(zip(table.columns, row, strict=True))}"
            )

    @staticmethod
    def _drain(rows: dict[_CompactRow, int], table: _RowTable) -> list[_CompactRow]:
        # `popitem()` in a loop rather than a comprehension over `rows.items()`: this frees each
        # dict entry as the list grows, so peak memory holds one copy of the rows and not two. At
        # `_ROW_PEAK_BYTES` per provenance row that is 5.36 GB against 10.7 GB at the bound above.
        # `popitem` is LIFO, so the `reverse()` restores insertion order.
        mode_index = table.mode_index
        missing_index = table.missing_identity_index
        compact_rows: list[_CompactRow] = []
        while rows:
            identity, mode_bits = rows.popitem()
            if missing_index is not None and identity[missing_index] is _MISSING_SCORE:
                identity = (*identity[:missing_index], float("nan"), *identity[missing_index + 1 :])
            compact_rows.append((*identity[:mode_index], _MATCH_MODE_FROM_BITS[mode_bits], *identity[mode_index:]))
        compact_rows.reverse()
        return compact_rows

    def add_provenance(self, row: _CompactRow) -> None:
        self._add(self._provenance, row, _PROVENANCE_TABLE)

    def add_realization(self, row: _CompactRow) -> None:
        self._add(self._realizations, row, _REALIZATION_TABLE)

    def extend(
        self,
        provenance_rows: Iterable[_CompactRow],
        realization_rows: Iterable[_CompactRow],
    ) -> None:
        for row in provenance_rows:
            self.add_provenance(row)
        for row in realization_rows:
            self.add_realization(row)

    def drain_provenance(self) -> list[_CompactRow]:
        return self._drain(self._provenance, _PROVENANCE_TABLE)

    def drain_realizations(self) -> list[_CompactRow]:
        return self._drain(self._realizations, _REALIZATION_TABLE)

    def drain(self) -> tuple[list[_CompactRow], list[_CompactRow]]:
        return self.drain_provenance(), self.drain_realizations()


def _project_hits(hits: Iterable[Hit]) -> Iterator[_HitProjection]:
    """Project hits lazily so every hit is resolved and categorized exactly once."""
    gtf: GtfIndex = _STATE["gtf"]
    for hit in hits:
        yield _project_hit(hit, gtf)


def _reduce(projections: Iterable[_HitProjection], rows: _RowAccumulator) -> int:
    """Reduce projected hits into compact rows, and return how many hits were projected.

    The count is the unit's own measure of how much post-search work it did. One hit costs 639 us
    of projection, measured, so a unit's hit count explains far more of its runtime than its
    published row count does after deduplication.
    """
    query_scores = _STATE["query_scores"]
    ref = _STATE["ref"]
    sample = _STATE["sample"]
    hit_count = 0
    for projection in projections:
        hit_count += 1
        if not projection.hit.orf.locus.is_decoy:
            rows.add_provenance(_provenance_row(projection, query_scores, ref, sample))
        rows.add_realization(_realization_row(projection))
    return hit_count


def _genome_unit(unit: _Unit) -> _UnitReduction:
    paths: dict[tuple[str, str], tuple[str, CoordinateMap]] = _STATE["paths"]
    searcher: PeptideSearcher = _STATE["searcher"]
    min_len: int = _STATE["min_realized_len"]
    overlap: int = _STATE["overlap"]
    mitochondrial = is_mitochondrial_contig(unit.chrom)
    sequence, coordinate_map = paths[(unit.chrom, unit.allele_path)]
    rows = _RowAccumulator()
    start, owned_end = unit.start, unit.end
    search_end = min(owned_end + overlap, len(sequence))

    target_seq = sequence[start:search_end]
    target_map = CoordinateView(coordinate_map, start, len(target_seq))
    target_orfs = iter_six_frame_orfs(
        target_seq,
        target_map,
        min_len,
        axis_start=start,
        axis_length=len(sequence),
        mitochondrial=mitochondrial,
    )

    decoy_source_start = len(sequence) - search_end
    decoy_seq = sequence[decoy_source_start : len(sequence) - start][::-1]
    decoy_map = CoordinateView(
        coordinate_map,
        decoy_source_start,
        len(decoy_seq),
        reverse=True,
    )
    decoy_orfs = iter_six_frame_orfs(
        decoy_seq,
        decoy_map,
        min_len,
        is_decoy=True,
        axis_start=start,
        axis_length=len(sequence),
        mapping_reversed=True,
        mitochondrial=mitochondrial,
    )
    hits = searcher.iter_search(chain(target_orfs, decoy_orfs))
    hit_count = _reduce(_project_hits(hits), rows)
    provenance_rows, realization_rows = rows.drain()
    return hit_count, provenance_rows, realization_rows


def _anchor_hits(hits: Iterable[Hit], anchor_id: str) -> Iterator[_HitProjection]:
    """Resolve candidates once and fully project only hits owned by a variant anchor."""
    gtf: GtfIndex = _STATE["gtf"]
    for hit in hits:
        resolved_positions = _resolve_hit_positions(hit)
        variant_ids = overlapping_variant_ids(resolved_positions)
        if anchor_id not in variant_ids:
            continue
        yield _project_hit(
            hit,
            gtf,
            resolved_positions=resolved_positions,
            variant_ids=variant_ids,
        )


def _variant_genome_unit(unit: _Unit) -> _UnitReduction:
    sequence: str = _STATE["ref"][unit.chrom]
    variants: list[SmallVariant] = _STATE["variants"].get(unit.chrom, [])
    variant_positions: list[int] = _STATE["variant_positions"].get(unit.chrom, [])
    searcher: PeptideSearcher = _STATE["searcher"]
    min_len: int = _STATE["min_realized_len"]
    overlap: int = _STATE["overlap"]
    mitochondrial = is_mitochondrial_contig(unit.chrom)
    first = bisect.bisect_left(variant_positions, unit.start)
    last_owned = (
        bisect.bisect_right(variant_positions, unit.end)
        if unit.end == len(sequence)
        else bisect.bisect_left(variant_positions, unit.end)
    )
    reach = min(len(sequence), unit.end + overlap)
    for variant in variants[first:last_owned]:
        reach = max(reach, min(len(sequence), variant.pos + len(variant.ref) + overlap))
    last = last_owned
    while last < len(variants) and variants[last].pos < reach:
        variant = variants[last]
        reach = max(reach, min(len(sequence), variant.pos + len(variant.ref) + overlap))
        last += 1
    candidates = genome_sequence_variants(unit.chrom, variants[first:last])

    rows = _RowAccumulator()
    hit_count = 0

    def position_at(position: int) -> RefPos:
        return RefPos(unit.chrom, position, None, is_inserted=False)

    for path in enumerate_variant_paths(
        sequence,
        candidates,
        overlap,
        position_at,
        owned_start=unit.start,
        owned_end=unit.end,
    ):
        target_orfs = iter_six_frame_orfs(
            path.sequence,
            path.coordinate_map,
            min_len,
            axis_start=path.axis_start,
            axis_length=path.axis_length,
            mitochondrial=mitochondrial,
        )
        decoy_sequence, decoy_map, decoy_axis_start = path.reversed_axis()
        decoy_orfs = iter_six_frame_orfs(
            decoy_sequence,
            decoy_map,
            min_len,
            axis_start=decoy_axis_start,
            axis_length=path.axis_length,
            is_decoy=True,
            mapping_reversed=True,
            mitochondrial=mitochondrial,
        )
        hits = searcher.iter_search(chain(target_orfs, decoy_orfs))
        hit_count += _reduce(_anchor_hits(hits, path.anchor_id), rows)
    provenance_rows, realization_rows = rows.drain()
    return hit_count, provenance_rows, realization_rows


def _transcript_unit(unit: _Unit) -> _UnitReduction:
    paths: dict[tuple[str, str], tuple[str, CoordinateMap]] = _STATE["paths"]
    exons = {transcript_id: _STATE["exons"][transcript_id] for transcript_id in unit.transcript_ids}
    searcher: PeptideSearcher = _STATE["searcher"]
    min_len: int = _STATE["min_realized_len"]
    sequence, coordinate_map = paths[(unit.chrom, unit.allele_path)]
    rows = _RowAccumulator()
    orfs = build_transcript_orfs(
        exons,
        {unit.chrom: (sequence, coordinate_map)},
        min_len,
        include_decoys=True,
    )
    hit_count = _reduce(_project_hits(searcher.iter_search(orfs)), rows)
    provenance_rows, realization_rows = rows.drain()
    return hit_count, provenance_rows, realization_rows


def _variant_transcript_unit(unit: _Unit) -> _UnitReduction:
    exons = {transcript_id: _STATE["exons"][transcript_id] for transcript_id in unit.transcript_ids}
    searcher: PeptideSearcher = _STATE["searcher"]
    rows = _RowAccumulator()
    hit_count = 0
    for anchor_id, orfs in iter_variant_transcript_orfs(
        exons,
        _STATE["ref"],
        {unit.chrom: _STATE["variants"].get(unit.chrom, [])},
        _STATE["variant_positions"],
        _STATE["min_realized_len"],
        _STATE["overlap"],
    ):
        hit_count += _reduce(_anchor_hits(searcher.iter_search(orfs), anchor_id), rows)
    provenance_rows, realization_rows = rows.drain()
    return hit_count, provenance_rows, realization_rows


_UNIT_HANDLERS: dict[_UnitKind, Callable[[_Unit], _UnitReduction]] = {
    "genome": _genome_unit,
    "transcript": _transcript_unit,
    "variant_genome": _variant_genome_unit,
    "variant_transcript": _variant_transcript_unit,
}


def _run_unit(unit: _Unit) -> _UnitResult:
    """Search one work unit in a pool worker and time it.

    The clock is the whole instrumentation cost: ``monotonic()`` is 81.6 ns measured, and a 36,000
    unit plan makes 72,000 calls, so 5.9 ms per run against a search that has been observed to run
    for 283 minutes.
    """
    started = monotonic()
    hit_count, provenance_rows, realization_rows = _UNIT_HANDLERS[unit.kind](unit)
    return _UnitResult(unit, monotonic() - started, hit_count, provenance_rows, realization_rows)


def _unit_label(unit: _Unit) -> str:
    """Name one work unit so a log line points an operator at the offender."""
    if unit.transcript_ids:
        shown = ",".join(unit.transcript_ids[:_UNIT_LABEL_TRANSCRIPTS_MAX])
        dropped = len(unit.transcript_ids) - _UNIT_LABEL_TRANSCRIPTS_MAX
        return f"{unit.kind}:{unit.chrom}:{shown}" + (f"+{dropped}" if dropped > 0 else "")
    return f"{unit.kind}:{unit.chrom}:{unit.start}-{unit.end}"


def _log_cost_model(estimates: list[int], seconds: list[float], slowest: list[tuple[float, int, str]]) -> None:
    """Log how well ``estimated_cost`` predicted real unit time, once, at the end of the search.

    Descending-cost dispatch is only as good as the correlation between the estimate and the truth,
    and that correlation was invisible until a unit carried its own duration. One line per run
    keeps it permanently on the record instead of requiring a log-timestamp reconstruction.
    """
    assert len(estimates) == len(seconds)
    assert len(slowest) <= _SLOWEST_UNITS_REPORTED
    # A rank correlation needs spread on both sides. A plan of identically sized reference windows
    # over one contig has none and is a legitimate input, so say so instead of logging a NaN.
    ranked = len(set(estimates)) > 1 and len(set(seconds)) > 1
    correlation = (
        f"{pd.Series(estimates).corr(pd.Series(seconds), method='spearman'):.3f}" if ranked else "undefined, no spread"
    )
    logger.info(
        "work-unit cost model: Spearman(estimated_cost, seconds) = {} over {} units, "
        "{:.1f} worker-min of search; slowest units: {}",
        correlation,
        len(seconds),
        sum(seconds) / 60,
        ", ".join(f"{label} {elapsed:.1f}s" for elapsed, _order, label in sorted(slowest, reverse=True)),
    )


def _progress_results(
    results: Iterable[_UnitResult],
    units: list[_Unit],
    worker_count: int,
) -> Iterator[_UnitResult]:
    """Yield unit results while reporting parent-side work-unit completion.

    Beyond the completion count, every report names the slowest unit seen so far and, once fewer
    units are outstanding than there are workers, exactly which ones the run is still waiting on.
    A run that is merely slow and a run that is wedged on one unit log identically without that,
    which is how four production runs spent 74-78% of their wall time in an invisible tail.
    """
    total = len(units)
    assert total >= 1
    assert worker_count >= 1
    kind_counts = Counter(unit.kind for unit in units)
    kind_summary = ", ".join(f"{kind}={kind_counts[kind]}" for kind in sorted(kind_counts))
    logger.info(
        "scheduled {} search work units across {} workers: {}",
        total,
        worker_count,
        kind_summary,
    )

    # Units are equal-comparable frozen dataclasses, so a multiset is the honest structure: two
    # units of one contig could in principle carry identical fields.
    outstanding: Counter[_Unit] = Counter(units)
    estimates: list[int] = []
    seconds: list[float] = []
    slowest: list[tuple[float, int, str]] = []
    slowest_seconds = 0.0
    slowest_label = "none"
    hits_total = 0
    started = monotonic()
    last_report = started
    for completed, result in enumerate(results, start=1):
        estimates.append(result.unit.estimated_cost)
        seconds.append(result.elapsed_seconds)
        hits_total += result.hit_count
        label = _unit_label(result.unit)
        if result.elapsed_seconds > slowest_seconds:
            slowest_seconds, slowest_label = result.elapsed_seconds, label
        # The completion order keeps the heap key unique, so two equally slow units never force a
        # comparison of `_Unit`, which is unordered.
        entry = (result.elapsed_seconds, completed, label)
        if len(slowest) < _SLOWEST_UNITS_REPORTED:
            heappush(slowest, entry)
        else:
            heappushpop(slowest, entry)
        outstanding[result.unit] -= 1
        if not outstanding[result.unit]:
            del outstanding[result.unit]
        now = monotonic()
        if completed == total or now - last_report >= _PROGRESS_LOG_INTERVAL_SECONDS:
            logger.info(
                "search progress: {}/{} work units ({:.1f}%) completed after {:.1f} min; "
                "{} hits so far; slowest unit {} at {:.1f} s",
                completed,
                total,
                100 * completed / total,
                (now - started) / 60,
                hits_total,
                slowest_label,
                slowest_seconds,
            )
            # Nothing outstanding is the normal final state, not an underused pool, so say nothing.
            if 0 < len(outstanding) < worker_count:
                logger.info(
                    "search is waiting on {} work units, fewer than its {} workers: {}",
                    len(outstanding),
                    worker_count,
                    ", ".join(_unit_label(unit) for unit in outstanding),
                )
            last_report = now
        yield result
    # Every dispatched unit returns exactly once, so a leftover means the returned `_Unit` stopped
    # comparing equal to the planned one across the fork boundary and the "waiting on" report has
    # been silently naming the wrong set. An abandoned generator never reaches here.
    assert not outstanding, "every planned work unit must be accounted for at completion"
    _log_cost_model(estimates, seconds, slowest)


def _pool_results(pool: Pool, units: list[_Unit], worker_count: int) -> Iterator[_UnitResult]:
    """Yield unit results as they complete, with no batch barriers.

    Most expensive units go first: the run ends when the last-started unit finishes, so that
    unit has to be cheap. This only holds while the work-unit planner ranks units the way workers
    experience them, so every run logs the rank correlation between estimate and duration.
    """
    assert units
    assert worker_count >= 1
    dispatch_order = sorted(units, key=operator.attrgetter("estimated_cost"), reverse=True)
    assert len(dispatch_order) == len(units)
    results = pool.imap_unordered(_run_unit, dispatch_order, chunksize=1)
    yield from _progress_results(results, units, worker_count)


def search_implementation_identity() -> dict[str, object]:
    """Return a deterministic identity for the loaded search implementation.

    Returns
    -------
    dict[str, object]
        Module inventory and SHA-256 digest of the loaded source implementation.
    """
    return source_implementation_identity(
        _SEARCH_IMPLEMENTATION_DEPENDENCIES,
        (
            ("kaleidoscope.pipeline", Path(__file__).with_name("pipeline.py")),
            ("kaleidoscope.parallel", Path(__file__)),
        ),
    )


def _merge(results: Iterable[_UnitResult]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Incrementally merge unit reductions into exact global row identities.

    Each unit's lists are cleared as they are absorbed so the parent holds the accumulator and one
    unit's rows, never the accumulator and the whole plan's rows. The accumulator itself is bounded
    by ``PROVENANCE_ROWS_MAX`` and ``REALIZATION_ROWS_MAX``.
    """
    rows = _RowAccumulator()
    for result in results:
        rows.extend(result.provenance_rows, result.realization_rows)
        result.provenance_rows.clear()
        result.realization_rows.clear()

    prov_rows = rows.drain_provenance()
    prov = pd.DataFrame(prov_rows, columns=PROVENANCE_COLUMNS)
    del prov_rows
    provenance_grain = [column for column in PROVENANCE_COLUMNS if column != "match_mode"]
    if len(prov):
        prov = prov.sort_values(provenance_grain, kind="stable").reset_index(drop=True)

    real_rows = rows.drain_realizations()
    realizations = pd.DataFrame(real_rows, columns=REALIZATION_COLUMNS)
    del real_rows
    if len(realizations):
        realization_grain = [column for column in REALIZATION_COLUMNS if column != "match_mode"]
        realizations = realizations.sort_values(realization_grain, kind="stable").reset_index(drop=True)
    return prov, realizations


def _pooled_search(units: list[_Unit], n_workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Size one fork pool to the plan, search every unit, and reduce to global row identities."""
    assert units
    assert n_workers >= 1
    worker_count = min(n_workers, len(units))
    assert worker_count >= 1
    assert worker_count <= n_workers
    # Workers inherit the reference, GTF index, exons and variants by copy-on-write, but CPython
    # dirties a page whenever it touches an object's refcount and the cyclic collector walks all
    # tracked objects. Together they privatise ~1.4 GB of the ~7.3 M shared records per worker,
    # the historical OOM signature here. Freezing moves everything allocated so far into a
    # permanent generation the collector never scans, so the pages stay shared.
    gc.freeze()
    try:
        pool = mp.get_context("fork").Pool(worker_count)
        try:
            merged = _merge(_pool_results(pool, units, worker_count))
        except BaseException:
            pool.terminate()
            pool.join()
            raise
        pool.close()
        pool.join()
    finally:
        # `gc.freeze()` is permanent until reversed, so a process that calls `map_peptides` more
        # than once (the test suite does, ~20 times) would never collect cyclic garbage again.
        # The pool has joined by here, so copy-on-write sharing no longer needs the protection.
        gc.unfreeze()
    assert list(merged[0].columns) == list(PROVENANCE_COLUMNS)
    assert list(merged[1].columns) == list(REALIZATION_COLUMNS)
    return merged


def map_peptides(  # noqa: PLR0913
    ref: dict[str, str],
    variants: dict[str, list[SmallVariant]],
    exons: dict[str, list[Exon]],
    gtf: GtfIndex,
    searcher: PeptideSearcher,
    query_scores: dict[tuple[str, str], float],
    sample: str,
    *,
    window_size: int = WINDOW_SIZE_DEFAULT,
    n_workers: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Search every work unit in one in-memory fork pool.

    Parameters
    ----------
    ref, variants, exons, gtf, searcher, query_scores, sample
        Reference genome, per-chromosome small variants, exons by transcript, GTF index,
        the Aho-Corasick searcher, maximum scores keyed by ``(pattern, query_sequence)``,
        and the sample label.
    window_size : int
        Genomic bases per canonical reference work unit.
    n_workers : int or None
        Bounded local worker processes; ``None`` runs one worker.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Final provenance and realization tables.
    """
    if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 1:
        raise ValueError("window_size must be a positive integer")
    if n_workers is None:
        n_workers = 1
    elif not isinstance(n_workers, int) or isinstance(n_workers, bool) or n_workers < 1:
        raise ValueError("n_workers must be a positive integer or None")
    unknown_contigs = set(variants) - set(ref)
    if unknown_contigs:
        raise ValueError(f"small-variant contigs are absent from the reference FASTA: {sorted(unknown_contigs)}")
    ordered_variants = {
        chrom: sorted(chrom_variants, key=variant_sort_key) for chrom, chrom_variants in variants.items()
    }
    variant_positions = {
        chrom: [variant.pos for variant in chrom_variants] for chrom, chrom_variants in ordered_variants.items()
    }
    # An empty searcher is valid, not a bug: a sample whose predictions are all filtered out
    # still publishes empty tables with a stable schema.
    overlap = searcher.max_realized_len * 3 + 2
    assert overlap >= 2
    paths = build_shared_paths(ref)
    units = build_work_units(ref, ordered_variants, exons, window_size, overlap)
    assert units, "every searchable reference yields at least one work unit"
    _STATE.clear()
    _STATE.update(
        ref=ref,
        paths=paths,
        variants=ordered_variants,
        variant_positions=variant_positions,
        exons=exons,
        gtf=gtf,
        searcher=searcher,
        query_scores=query_scores,
        sample=sample,
        min_realized_len=searcher.min_realized_len,
        overlap=overlap,
    )
    # `_STATE` is module level and pins the reference genome, GTF index, exon table, searcher and
    # score map. Left set it holds roughly 4.5 GB through the single-threaded second half of the
    # run, where the parent already peaks near 8 GB, and it defeats the caller's own `del`.
    try:
        return _pooled_search(units, n_workers)
    finally:
        _STATE.clear()


def default_workers() -> int:
    """SLURM-aware default worker count (``$SLURM_CPUS_PER_TASK`` else local CPU count)."""
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit():
        return max(1, int(slurm))
    return os.cpu_count() or 1
