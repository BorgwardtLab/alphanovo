"""Exact peptide search over bounded work units.

Reference windows, single transcripts, and variant-anchor groups are independent units.
Workers inherit the reference, annotation, and Aho-Corasick automaton through a copy-on-write
fork pool, and the parent merges every unit result into one global row identity, so worker
count and completion order cannot change the output.

Three things make that schedule trustworthy rather than hopeful.  ``_unit_cost`` prices every kind
of unit in one measured currency so the pool can start the expensive work first.  Every unit
returns its own duration and hit count in a ``_UnitResult``, and every run logs how well the price
predicted the truth.  The parent's merge is bounded, so a result set larger than any real one fails
with a named row instead of an OOM kill after hours of search.
"""

import bisect
import gc
import hashlib
import importlib.util
import math
import multiprocessing as mp
import operator
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from heapq import heappush, heappushpop
from itertools import chain
from multiprocessing.pool import Pool
from pathlib import Path
from time import monotonic
from typing import Literal, NamedTuple, cast, get_args

import pandas as pd
from loguru import logger

from kaleidoscope.annotate import GtfIndex
from kaleidoscope.coordinate_map import (
    Block,
    CoordinateMap,
    CoordinateView,
    RefPos,
    overlapping_variant_ids,
)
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
from kaleidoscope.transcriptome import (
    Exon,
    _project_variant_to_transcript,
    build_transcript_orfs,
    iter_variant_transcript_orfs,
)
from kaleidoscope.translate import is_mitochondrial_contig
from kaleidoscope.variant_paths import (
    PATHS_PER_ANCHOR_MAX,
    SequenceVariant,
    enumerate_variant_paths,
    genome_sequence_variants,
)
from kaleidoscope.variants import SmallVariant

# Read-only state shared with fork-pool workers, set in the parent before the pool starts.
_STATE: dict = {}
# Unit size only affects scheduling, never results: ownership is by anchor and by transcript
# (the window/worker invariance tests check this). It keeps the parent's serial dispatch cost
# well under worker compute. One unit per transcript and four anchors per unit gave 1,051,133
# tasks at ~25 us of parent time each, ~26 s of serial coordination that capped scaling near
# 137 workers. These values give ~16k tasks and ~0.4 s.
WINDOW_SIZE_DEFAULT = 375_000
# Transcripts are batched by cost, not by count, so every unit kind is priced like one
# reference window and none dominates the tail. A fixed 128-transcript batch left two of
# 16,595 units running 72 s alone at the end of a real run.
TARGET_UNIT_COST = WINDOW_SIZE_DEFAULT
# Fixed cost of one search invocation -- enumerate or project one path, build its ORFs target and
# decoy, and run one `iter_search` over them -- expressed like every other cost in translated
# bases of a reference window. A 245-base variant path can never amortise that setup the way a
# 375,000-base window does, and pricing paths only by the bases they cover is what left the whole
# variant-genome track underpriced. See `_unit_cost` for the measurement.
SEARCH_INVOCATION_COST = 77
# `iter_variant_transcript_orfs` tries a projection for every transcript it is handed, building the
# spliced sequence and its coordinate map before it can search anything, so a transcript with zero
# ALT cost is still not free. Measured on a real plan (chr1/chr11/chr18, GENCODE, 81,031 PASS
# variants, 39,142 real prediction patterns): 0.1714 s per unit over 235 transcripts, i.e. 729 us
# each, which is 174 reference-window bases at the 4,182.8 ns per base that plan measures. The
# previous 1,500 came from a searcher costing 0.8 us per base, five times cheaper than a production
# query set, so it overpriced this track nine-fold and dragged every ALT transcript unit to the
# front of the queue. Without a floor at all the batcher packed ~1,450 zero-priced transcripts into
# one unit, collapsing this track to 174 units over 48 workers.
TRANSCRIPT_FLOOR_COST = 174
# Spliced coding sequence costs less per translated base than raw genome: it carries far fewer stop
# codons, so its ORFs are longer and each translated residue pays the per-ORF setup less often.
# Measured 2,372.3 ns per estimated base against 4,182.8 for a reference window on the same real
# plan, i.e. 0.567. An independent synthetic run put it at 0.803; the real plan wins because it
# carries the real query set and the real hit rate.
_SPLICED_BASE_COST_PER_MILLE = 567
VARIANT_ANCHORS_PER_UNIT = 512
# `enumerate_variant_paths` stops at PATHS_PER_ANCHOR_MAX paths per anchor, so the estimate
# saturates there and can never exceed the work done. On the production callset (2,083,523 PASS
# variants, flank 122) 84.5% of anchors have no reachable downstream variant and the maximum
# genome wide is three, i.e. eight paths, so the ceiling never fires.
_BRANCH_EXPONENT_MAX = PATHS_PER_ANCHOR_MAX.bit_length() - 1
# `estimated_cost` is a heuristic in translated bases. A unit this close to the signed 64-bit
# ceiling means the estimator ran away, not that the unit is that expensive, so refuse to plan it.
_ESTIMATED_COST_MAX = 1 << 62
_PROGRESS_LOG_INTERVAL_SECONDS = 60.0
# Named in the end-of-run cost-model line, so the ten worst offenders are on the record without an
# operator having to reconstruct them from log timestamps.
_SLOWEST_UNITS_REPORTED = 10
# A real transcript batch holds hundreds of IDs. Three plus a dropped count identifies the batch
# (batching is deterministic) and keeps one log line readable.
_UNIT_LABEL_TRANSCRIPTS_MAX = 3
_SEARCH_IMPLEMENTATION_MODULES = (
    "alphanovo.utils.anchor_bag_matcher",
    "alphanovo.utils.mass_equivalent",
    "kaleidoscope.annotate",
    "kaleidoscope.cli",
    "kaleidoscope.competition",
    "kaleidoscope.complexity",
    "kaleidoscope.coordinate_map",
    "kaleidoscope.deliverables",
    "kaleidoscope.fdr",
    "kaleidoscope.ig",
    "kaleidoscope.orf",
    "kaleidoscope.parallel",
    "kaleidoscope.prediction_validation",
    "kaleidoscope.search",
    "kaleidoscope.transcriptome",
    "kaleidoscope.translate",
    "kaleidoscope.variant_paths",
    "kaleidoscope.variant_preparation",
    "kaleidoscope.variants",
)
# "both" means one row identity was reached by both of the other two modes, so the bit of every
# mode seen for an identity is OR-ed together and mapped back through the inverse table.
_MATCH_MODE_BITS: dict[MatchMode, int] = {"resolved_sequence": 1, "bag_resolved": 2, "both": 3}
_MATCH_MODE_FROM_BITS: dict[int, MatchMode] = {1: "resolved_sequence", 2: "bag_resolved", 3: "both"}
assert set(_MATCH_MODE_BITS) == set(get_args(MatchMode)), "the bit table must cover every match mode"
_MISSING_SCORE = object()
_CompactRow = tuple[object, ...]
_UnitKind = Literal["genome", "transcript", "variant_genome", "variant_transcript"]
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
class _Unit:
    kind: _UnitKind
    chrom: str
    allele_path: str
    start: int = 0
    end: int = 0
    transcript_ids: tuple[str, ...] = ()
    estimated_cost: int = 1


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
    unit has to be cheap.  That only holds while ``_unit_cost`` ranks units the way the workers
    experience them, which is why every run logs the rank correlation between the two.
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
        Versioned module inventory and SHA-256 digest of the loaded source
        implementation.
    """
    digest = hashlib.sha256()
    for module_name in _SEARCH_IMPLEMENTATION_MODULES:
        spec = importlib.util.find_spec(module_name)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"cannot locate search implementation module: {module_name}")
        source = Path(spec.origin).read_bytes()
        digest.update(module_name.encode())
        digest.update(b"\0")
        digest.update(source)
        digest.update(b"\0")
    return {
        "version": 1,
        "sha256": digest.hexdigest(),
        "modules": list(_SEARCH_IMPLEMENTATION_MODULES),
    }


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


def _tiles_exactly(units: Sequence[_Unit], sequence_length: int) -> bool:
    """Report whether ``units`` tile ``[0, sequence_length]`` contiguously and without overlap."""
    assert units
    assert sequence_length >= 0
    cursor = 0
    for unit in units:
        if unit.start != cursor:
            return False
        cursor = unit.end
    return cursor == sequence_length


def _unit_cost(translated_bases: int, search_invocations: int) -> int:
    """Price work in reference-window base equivalents: bases searched, plus setup per invocation.

    One cost unit is the work of translating and searching one base of a reference window, target
    strand and decoy, including the Aho-Corasick scan and the seed verifier.  Every work unit is
    priced in the same currency, so ``TARGET_UNIT_COST`` means the same amount of real work
    whichever kind of unit reaches it, and descending-cost dispatch orders units by true cost.

    The measurement, on a real plan -- chr1/chr11/chr18 reference, full GENCODE annotation, 81,031
    real PASS variants, and one plasma sample's 39,142 AlphaNovo prediction patterns, at most 150
    units of each kind timed in-process.  "ns per estimated base" is real seconds divided by
    ``estimated_cost``, so a perfect model gives one column of identical numbers:

    ====================  ===================  ==================
    unit kind             flat per-base model  this model
    ====================  ===================  ==================
    genome window                     4,182.8             4,177.5
    reference transcript              2,372.3             3,930.8
    variant genome                    4,972.5             4,189.9
    variant transcript                  459.5             2,676.3
    spread across kinds                 10.8x               1.57x
    Spearman, all kinds                -0.577              +0.490
    ====================  ===================  ==================

    Confirmed on the whole plan, both models run back to back through a real 16-worker fork pool:
    rank correlation over all 1,552 units went from **-0.414** to **+0.209**, and the flat model
    ended its run waiting on eight units of which all eight were variant-genome, while the refitted
    one ended waiting on five of mixed kind.  (Both whole-plan figures are lower than the sampled
    ones above because 1,240 genome windows tie at one cost, and a tie block carries no rank
    information.)  Wall clock was unchanged at 153 s, which it should be: on a plan whose slowest
    unit is 2.8 s the tail is one unit long whatever the order.  Both runs published byte-identical
    tables, 2,781 provenance and 3,148 realization rows.

    The flat model ordered the plan **backwards**: it priced every kind at one rate per translated
    base, so a variant-genome unit came to 512 anchors x ~1 path x (2 x 203 + 1) = 229,400 while
    every genome window and every transcript batch sat at ``TARGET_UNIT_COST`` = 375,000.  All 3,917
    variant-genome units therefore sorted last, and on four completed 32-worker production runs
    (``logs/kaleidoscope_5503827_{1,2,4,6}.out``) the last 10% of units consumed **74-78% of search
    wall time** -- a 4-point spread across independent runs, so the effect is 19x the run-to-run
    variance.  In run ``_6`` that is 3,457 units in 221.1 min against 32,461 in 61.6 min.  A
    128-worker run (``kaleidoscope_5514782_5.out``) decelerated from 278 units/min to 2-10 and was
    killed at 7.7 hours, 98.9% complete.

    What the flat rate missed is *not* the seed verifier: measured separately, search costs 103 ns
    per translated residue on a reference window against 113 ns on a variant path, 1.10x, so scan
    and verification are both per-residue and both already priced.  What it missed is the fixed
    setup every separate invocation pays -- enumerate or project one path, build its ORFs over a
    segmented personalized coordinate map, and start one search.  Fitting ``true_seconds = rate x
    bases + fixed x paths`` on two independent runs gives 321 us and 238 us per path, and 321 us is
    ``SEARCH_INVOCATION_COST`` = 77 bases at this plan's 4,182.8 ns per base.

    Hit count is instrumented but deliberately not priced, because measurement says it is noise here.
    One hit costs 639 us of projection (TigerPerf 3.3), i.e. 153 base equivalents, and this plan
    projects 1.72 hits per genome unit, 58.36 per reference-transcript unit, 0.12 per variant-genome
    unit and 0.19 per variant-transcript unit -- 0.07%, 2.6%, 0.007% and 0.012% of those units'
    measured cost.  A plan-time hit estimate is not available anyway: a real sample's genomic hits
    are 43% CDS against 52% intronic, intergenic or antisense, so exon overlap does not predict them.
    ``_UnitResult.hit_count`` and the end-of-run cost-model line exist so a future refit can use
    measured hits per unit instead of a guess.

    Two residuals are on the record rather than fitted away.  Reference-transcript units land at
    0.94 and variant-transcript units at 0.64 of a genome window, the latter because a spliced ALT
    path is cheaper than a genomic one and ``_variant_axis_cost`` counts branches optimistically.
    Both are inside 1.6x, against the 9.1x the flat model carried, and both are one dataset's
    residual -- the per-run cost-model line is what should close them.

    ``SEARCH_INVOCATION_COST`` and ``TRANSCRIPT_FLOOR_COST`` are base equivalents, so they are
    calibrated against a production-scale query set (39,142 patterns, 890,417 automaton keys).  A
    smaller query set makes a base cheaper and the fixed terms relatively larger, i.e. underweighted
    here -- which only shrinks the correction, never inverts it.

    Parameters
    ----------
    translated_bases : int
        Bases this work searches, already at the rate its sequence axis costs.
    search_invocations : int
        Separate ORF-generation and search calls the work performs.

    Returns
    -------
    int
        Cost in reference-window base equivalents.
    """
    assert translated_bases >= 0
    assert search_invocations >= 0
    return translated_bases + search_invocations * SEARCH_INVOCATION_COST


def _variant_axis_cost(
    positions: Sequence[int],
    anchors: Sequence[SmallVariant] | Sequence[SequenceVariant],
    first: int,
    overlap: int,
) -> int:
    """Price the paths ``anchors`` make ``enumerate_variant_paths`` search, via ``_unit_cost``.

    Each anchor emits one path family; every path carries at most ``overlap`` bases either side
    of its ALT event and branches REF/ALT on each downstream variant still in reach, so work is
    anchors x branches x flank, plus one search invocation per path.  Distance to the next unit
    buys no work, which is why a span-based estimate ranks the schedule backwards.  Real callsets
    barely branch (1.16 paths per anchor genome wide) and branching stops at
    ``PATHS_PER_ANCHOR_MAX``, so the value cannot run away.

    Parameters
    ----------
    positions : Sequence[int]
        Every variant position on this sequence axis, ascending, used to count branch points.
    anchors : Sequence[SmallVariant] or Sequence[SequenceVariant]
        The ``positions`` slice this unit owns and anchors paths on.
    first : int
        Index of ``anchors[0]`` within ``positions``.
    overlap : int
        Maximum peptide-sized flank emitted either side of an ALT event.

    Returns
    -------
    int
        Cost in reference-window base equivalents, zero when the unit owns no anchor.
    """
    assert overlap >= 1
    assert first >= 0
    assert first + len(anchors) <= len(positions)
    total = 0
    for index, anchor in enumerate(anchors, start=first):
        cursor = anchor.pos + len(anchor.ref)
        branch_first = max(index + 1, bisect.bisect_left(positions, cursor))
        reachable = max(0, bisect.bisect_left(positions, cursor + overlap) - branch_first)
        paths = min(1 << min(reachable, _BRANCH_EXPONENT_MAX), PATHS_PER_ANCHOR_MAX)
        total += _unit_cost(paths * (2 * overlap + len(anchor.alt)), paths)
    assert total < _ESTIMATED_COST_MAX
    return total


def _variant_genome_ranges(
    sequence_length: int,
    variants: list[SmallVariant],
) -> Iterator[tuple[int, int, int, int]]:
    """Partition ``VARIANT_ANCHORS_PER_UNIT`` anchors per unit without splitting a position.

    Parameters
    ----------
    sequence_length : int
        Length of the contig being partitioned.
    variants : list[SmallVariant]
        That contig's variants, ascending by position.

    Yields
    ------
    tuple[int, int, int, int]
        Half-open sequence range plus the ``variants`` index slice it owns.  The slice is yielded
        rather than re-derived by bisection because cost is priced from exactly those anchors.
    """
    assert sequence_length >= 0
    assert VARIANT_ANCHORS_PER_UNIT >= 1
    start = 0
    index = 0
    while index < len(variants):
        next_index = index
        for _anchor in range(VARIANT_ANCHORS_PER_UNIT):
            if next_index >= len(variants):
                break
            anchor_position = variants[next_index].pos
            while next_index < len(variants) and variants[next_index].pos == anchor_position:
                next_index += 1
        end = variants[next_index].pos if next_index < len(variants) else sequence_length
        assert next_index > index
        assert end >= start  # equal only for a terminal insertion owned at ``sequence_length``
        yield start, end, index, next_index
        start = end
        index = next_index


def _variant_genome_units(
    chrom: str,
    sequence_length: int,
    chrom_variants: list[SmallVariant],
    overlap: int,
) -> list[_Unit]:
    """Build one contig's variant-anchor units, priced by the anchors each one owns."""
    assert sequence_length >= 0
    assert overlap >= 1
    if not chrom_variants:
        return []
    positions = [variant.pos for variant in chrom_variants]
    units = [
        _Unit(
            "variant_genome",
            chrom,
            "alternate",
            start,
            end,
            estimated_cost=max(1, _variant_axis_cost(positions, chrom_variants[first:last], first, overlap)),
        )
        for start, end, first, last in _variant_genome_ranges(sequence_length, chrom_variants)
    ]
    assert all(unit.estimated_cost >= 1 for unit in units)
    assert _tiles_exactly(units, sequence_length)
    return units


def _genome_units(chrom: str, sequence_length: int, window_size: int) -> list[_Unit]:
    """Tile one contig into reference windows priced by the bases they translate.

    A reference window is the yardstick ``_unit_cost`` is calibrated against: its bases cost par,
    and it pays for exactly one search invocation however wide it is.
    """
    assert sequence_length >= 0
    assert window_size >= 1
    units = [
        _Unit(
            "genome",
            chrom,
            "reference",
            start,
            min(start + window_size, sequence_length),
            estimated_cost=max(1, _unit_cost(min(window_size, sequence_length - start), 1)),
        )
        for start in range(0, max(sequence_length, 1), window_size)
    ]
    assert all(unit.estimated_cost >= 1 for unit in units)
    assert _tiles_exactly(units, sequence_length)
    return units


def _variant_transcript_cost(
    transcript_exons: list[Exon],
    chrom_variants: list[SmallVariant],
    positions: Sequence[int],
    overlap: int,
) -> int:
    """Price one transcript's ALT paths, via ``_variant_axis_cost``.

    ``iter_variant_transcript_orfs`` anchors a path family on every variant it can project into
    spliced coordinates, so exon length alone buys no ALT work: a long variant-free transcript
    searches nothing here, while a short exon with a variant cluster searches many paths.  Reach
    is measured on the spliced axis because splicing can put two variants an intron apart next
    to each other.
    """
    assert overlap >= 1
    assert len(positions) == len(chrom_variants)
    if not transcript_exons:
        return 0
    transcript_length = sum(exon.end - exon.start for exon in transcript_exons)
    first = bisect.bisect_left(positions, transcript_exons[0].start)
    last = bisect.bisect_left(positions, transcript_exons[-1].end)
    projected = sorted(
        (
            spliced
            for variant in chrom_variants[first:last]
            if (spliced := _project_variant_to_transcript(variant, transcript_exons, transcript_length)) is not None
        ),
        key=lambda spliced: spliced.pos,
    )
    return _variant_axis_cost([spliced.pos for spliced in projected], projected, 0, overlap)


def _reference_transcript_cost(transcript_exons: list[Exon]) -> int:
    """Price one transcript's reference ORFs: its spliced bases, at the spliced rate, searched once.

    ``build_transcript_orfs`` translates the whole spliced sequence target and decoy, so cost is
    exonic length -- but a spliced base is cheaper than a genomic one, see
    ``_SPLICED_BASE_COST_PER_MILLE``.
    """
    spliced_bases = sum(exon.end - exon.start for exon in transcript_exons)
    return _unit_cost(spliced_bases * _SPLICED_BASE_COST_PER_MILLE // 1_000, 1)


def _cost_batched(items: list[tuple[str, int]], target: int) -> Iterator[tuple[tuple[str, ...], int]]:
    """Group items into batches whose summed cost reaches ``target``.

    Transcript cost ranges from a few hundred spliced bases to over a hundred thousand, so a
    fixed 128-transcript batch can be a hundred times the median. On a real run two of 16,595
    units took 72 s after everything else had finished, 28% of search wall time on 46 idle
    cores. Batching by cost bounds a unit at ``target`` plus one item.

    Parameters
    ----------
    items : list[tuple[str, int]]
        ``(transcript_id, cost)`` pairs in the order they should be grouped.
    target : int
        Cost at which a batch closes.

    Yields
    ------
    tuple[tuple[str, ...], int]
        Each batch's transcript IDs and its summed cost.
    """
    assert target >= 1
    batch: list[str] = []
    accumulated = 0
    for transcript_id, cost in items:
        assert cost >= 0
        batch.append(transcript_id)
        accumulated += cost
        if accumulated >= target:
            yield tuple(batch), accumulated
            batch = []
            accumulated = 0
    if batch:
        yield tuple(batch), accumulated


def _transcript_units(
    chrom: str,
    transcript_ids: list[str],
    exons: dict[str, list[Exon]],
    chrom_variants: list[SmallVariant],
    overlap: int,
) -> list[_Unit]:
    """Build the reference and ALT transcript units for one contig's transcripts.

    The two tracks are batched separately because their costs are unrelated: a long variant-free
    transcript is expensive to translate but searches no ALT paths, and a short exon with a
    variant cluster is the reverse. Batching each by its own cost keeps both kinds near
    ``TARGET_UNIT_COST``.
    """
    assert overlap >= 1
    assert all(transcript_id in exons for transcript_id in transcript_ids)
    positions = [variant.pos for variant in chrom_variants]
    ordered = sorted(transcript_ids)
    units: list[_Unit] = []

    if chrom_variants:
        alternate_costs = [
            (
                transcript_id,
                TRANSCRIPT_FLOOR_COST
                + _variant_transcript_cost(exons[transcript_id], chrom_variants, positions, overlap),
            )
            for transcript_id in ordered
        ]
        units.extend(
            _Unit("variant_transcript", chrom, "alternate", transcript_ids=batch, estimated_cost=max(1, cost))
            for batch, cost in _cost_batched(alternate_costs, TARGET_UNIT_COST)
        )

    reference_costs = [(transcript_id, _reference_transcript_cost(exons[transcript_id])) for transcript_id in ordered]
    units.extend(
        _Unit("transcript", chrom, "reference", transcript_ids=batch, estimated_cost=max(1, cost))
        for batch, cost in _cost_batched(reference_costs, TARGET_UNIT_COST)
    )

    assert all(unit.estimated_cost >= 1 for unit in units)
    searched = [transcript_id for unit in units if unit.kind == "transcript" for transcript_id in unit.transcript_ids]
    assert sorted(searched) == sorted(transcript_ids)
    alternate_searched = [
        transcript_id for unit in units if unit.kind == "variant_transcript" for transcript_id in unit.transcript_ids
    ]
    assert not chrom_variants or sorted(alternate_searched) == sorted(transcript_ids)
    return units


def _build_work_units(
    ref: dict[str, str],
    variants: dict[str, list[SmallVariant]],
    exons: dict[str, list[Exon]],
    window_size: int,
    overlap: int,
) -> tuple[dict[tuple[str, str], tuple[str, CoordinateMap]], list[_Unit]]:
    """Build shared reference paths and bounded search units.

    Every ``estimated_cost`` comes from ``_unit_cost``, in reference-window base equivalents, so
    descending dispatch starts the genuinely expensive work first.  A reference window costs its
    span plus one search invocation.  A reference transcript costs its spliced bases at the cheaper
    spliced rate, also searched once.  A variant unit costs anchors x branches x flank plus one
    invocation per path, since it only searches a peptide-sized window around each ALT event but
    pays full setup for every one of them.  Pricing a variant unit by its span looks obvious but is
    backwards: it pays for the empty gap between clusters, so sparse regions go first and the dense
    clusters that dominate runtime are left for the tail.

    Parameters
    ----------
    ref : dict[str, str]
        Reference contig sequences.
    variants : dict[str, list[SmallVariant]]
        Ascending small variants keyed by contig.
    exons : dict[str, list[Exon]]
        Exons keyed by transcript.
    window_size : int
        Genomic bases per canonical reference work unit.
    overlap : int
        Maximum peptide-sized flank emitted either side of an ALT event.

    Returns
    -------
    tuple[dict, list[_Unit]]
        Shared reference paths and every work unit.
    """
    assert window_size >= 1
    assert overlap >= 1
    paths: dict[tuple[str, str], tuple[str, CoordinateMap]] = {}
    for chrom, sequence in ref.items():
        paths[(chrom, "reference")] = (
            sequence,
            CoordinateMap(
                chrom,
                [Block(0, len(sequence), chrom, 0, "match", None)] if sequence else [],
                reference_length=len(sequence),
            ),
        )

    transcript_ids_by_chrom: dict[str, list[str]] = {}
    for transcript_id, transcript_exons in exons.items():
        if transcript_exons and transcript_exons[0].chrom in ref:
            transcript_ids_by_chrom.setdefault(transcript_exons[0].chrom, []).append(transcript_id)

    units: list[_Unit] = []
    for chrom in sorted(transcript_ids_by_chrom):
        units.extend(_transcript_units(chrom, transcript_ids_by_chrom[chrom], exons, variants.get(chrom, []), overlap))
    for chrom, sequence in ref.items():
        units.extend(_variant_genome_units(chrom, len(sequence), variants.get(chrom, []), overlap))
        units.extend(_genome_units(chrom, len(sequence), window_size))
    assert all(unit.estimated_cost >= 1 for unit in units)
    assert all(unit.estimated_cost < _ESTIMATED_COST_MAX for unit in units)
    return paths, units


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
        chrom: sorted(chrom_variants, key=lambda variant: (variant.pos, variant.event_id))
        for chrom, chrom_variants in variants.items()
    }
    variant_positions = {
        chrom: [variant.pos for variant in chrom_variants] for chrom, chrom_variants in ordered_variants.items()
    }
    # An empty searcher is valid, not a bug: a sample whose predictions are all filtered out
    # still publishes empty tables with a stable schema.
    overlap = searcher.max_realized_len * 3 + 2
    assert overlap >= 2
    paths, units = _build_work_units(ref, ordered_variants, exons, window_size, overlap)
    assert len(paths) == len(ref)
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
