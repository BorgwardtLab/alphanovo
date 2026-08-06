"""Exact peptide search over canonical bounded work units.

Reference windows, single transcripts, and positional variant-anchor groups
remain independent scientific boundaries. Worker processes inherit the
reference, annotation, and Aho-Corasick automaton through a copy-on-write fork
pool, and the parent reduces every unit result into one global row identity, so
worker count and completion order cannot change final outputs.
"""

import bisect
import gc
import hashlib
import importlib.util
import multiprocessing as mp
import operator
import os
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import chain
from multiprocessing.pool import Pool
from pathlib import Path
from time import monotonic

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
from kaleidoscope.search import Hit, PeptideSearcher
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

# Read-only state shared with fork-pool workers (set in the parent before the pool is created).
_STATE: dict = {}
# Unit granularity is a pure scheduling knob: ownership is by anchor and by transcript, so
# result identity is independent of it (asserted by the window/worker invariance tests).
# It exists to keep the parent's serialized dispatch cost far below worker compute. At one
# unit per transcript and four anchors per unit the plan was 1,051,133 tasks at ~25 us of
# GIL-bound parent time each, roughly 26 s of strictly serial coordination that capped useful
# scaling near 137 workers. These values give ~16k tasks and ~0.4 s.
WINDOW_SIZE_DEFAULT = 375_000
# Transcripts are batched to this cost rather than to a fixed count, so every unit kind is
# priced in the same currency as one reference window and none can dominate the tail. A fixed
# 128-transcript batch left two of 16,595 units running 72 s alone at the end of a real run.
TARGET_UNIT_COST = WINDOW_SIZE_DEFAULT
# `iter_variant_transcript_orfs` bisects and attempts a projection for every transcript it is
# handed, whether or not any variant projects into it, so a transcript whose ALT cost is zero
# is not free to carry. Measured at 0.1521 s for 128 transcripts on chr21, that floor is
# ~1.2 ms each; expressed in the translated-base currency the cost model uses (a 375,000-base
# reference window runs in ~0.3 s) it is about 1,500. Omitting it let the batcher pack ~1,450
# zero-priced transcripts into one unit, collapsing this track to 174 units over 48 workers.
TRANSCRIPT_FLOOR_COST = 1_500
VARIANT_ANCHORS_PER_UNIT = 512
# `enumerate_variant_paths` stops at PATHS_PER_ANCHOR_MAX emitted paths per anchor, so the
# schedule saturates on exactly that bound and estimated work can never outrun enforced work.
# Measured on the production callset (2,083,523 PASS variants, flank 122) 84.5% of anchors have
# no reachable downstream variant and the genome-wide maximum is three, i.e. eight paths; the
# ceiling is a never-fires safety net against a pathological cluster, not the common case.
_BRANCH_EXPONENT_MAX = PATHS_PER_ANCHOR_MAX.bit_length() - 1
# `estimated_cost` is a heuristic in translated bases. A unit within two binary orders of
# magnitude of the signed 64-bit ceiling means the estimator has run away, not that the unit is
# genuinely that expensive, so refuse to plan it.
_ESTIMATED_COST_MAX = 1 << 62
_PROGRESS_LOG_INTERVAL_SECONDS = 60.0
_SEARCH_IMPLEMENTATION_MODULES = (
    "alphanovo.utils.anchor_bag_matcher",
    "alphanovo.utils.mass_equivalent",
    "kaleidoscope.annotate",
    "kaleidoscope.cli",
    "kaleidoscope.coordinate_map",
    "kaleidoscope.deliverables",
    "kaleidoscope.orf",
    "kaleidoscope.parallel",
    "kaleidoscope.search",
    "kaleidoscope.transcriptome",
    "kaleidoscope.translate",
    "kaleidoscope.variant_paths",
    "kaleidoscope.variant_preparation",
    "kaleidoscope.variants",
)
_MATCH_MODE_BITS = {"resolved_sequence": 1, "bag_resolved": 2, "both": 3}
_MATCH_MODE_FROM_BITS = {1: "resolved_sequence", 2: "bag_resolved", 3: "both"}
_MISSING_SCORE = object()
_CompactRow = tuple[object, ...]
_UnitResult = tuple[list[_CompactRow], list[_CompactRow]]
_PROVENANCE_MODE_INDEX = PROVENANCE_COLUMNS.index("match_mode")
_REALIZATION_MODE_INDEX = REALIZATION_COLUMNS.index("match_mode")
_PROVENANCE_SCORE_INDEX = PROVENANCE_COLUMNS.index("max_source_score")
_PROVENANCE_SCORE_IDENTITY_INDEX = _PROVENANCE_SCORE_INDEX - (_PROVENANCE_MODE_INDEX < _PROVENANCE_SCORE_INDEX)


@dataclass(frozen=True)
class _Unit:
    kind: str  # "genome" | "transcript" | "variant_genome" | "variant_transcript"
    chrom: str
    allele_path: str
    start: int = 0
    end: int = 0
    transcript_ids: tuple[str, ...] = ()
    estimated_cost: int = 1


class _RowAccumulator:
    """Deduplicate compact rows while retaining all match-mode evidence."""

    __slots__ = ("_provenance", "_realizations")

    def __init__(self) -> None:
        self._provenance: dict[_CompactRow, int] = {}
        self._realizations: dict[_CompactRow, int] = {}

    @staticmethod
    def _add(
        rows: dict[_CompactRow, int],
        row: _CompactRow,
        mode_index: int,
        missing_identity_index: int | None = None,
    ) -> None:
        mode = row[mode_index]
        if not isinstance(mode, str) or mode not in _MATCH_MODE_BITS:
            raise ValueError(f"unknown match mode: {mode}")
        identity = row[:mode_index] + row[mode_index + 1 :]
        if missing_identity_index is not None and pd.isna(identity[missing_identity_index]):
            identity = (*identity[:missing_identity_index], _MISSING_SCORE, *identity[missing_identity_index + 1 :])
        previous = rows.get(identity)
        rows[identity] = _MATCH_MODE_BITS[mode] if previous is None else previous | _MATCH_MODE_BITS[mode]

    @staticmethod
    def _drain(
        rows: dict[_CompactRow, int],
        mode_index: int,
        missing_identity_index: int | None = None,
    ) -> list[_CompactRow]:
        compact_rows: list[_CompactRow] = []
        while rows:
            identity, mode_bits = rows.popitem()
            if missing_identity_index is not None and identity[missing_identity_index] is _MISSING_SCORE:
                identity = (*identity[:missing_identity_index], float("nan"), *identity[missing_identity_index + 1 :])
            compact_rows.append((*identity[:mode_index], _MATCH_MODE_FROM_BITS[mode_bits], *identity[mode_index:]))
        compact_rows.reverse()
        return compact_rows

    def add_provenance(self, row: _CompactRow) -> None:
        self._add(
            self._provenance,
            row,
            _PROVENANCE_MODE_INDEX,
            _PROVENANCE_SCORE_IDENTITY_INDEX,
        )

    def add_realization(self, row: _CompactRow) -> None:
        self._add(self._realizations, row, _REALIZATION_MODE_INDEX)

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
        return self._drain(
            self._provenance,
            _PROVENANCE_MODE_INDEX,
            _PROVENANCE_SCORE_IDENTITY_INDEX,
        )

    def drain_realizations(self) -> list[_CompactRow]:
        return self._drain(self._realizations, _REALIZATION_MODE_INDEX)

    def drain(self) -> _UnitResult:
        return self.drain_provenance(), self.drain_realizations()


def _project_hits(hits: Iterable[Hit]) -> Iterator[_HitProjection]:
    """Project hits lazily so every hit is resolved and categorized exactly once."""
    gtf: GtfIndex = _STATE["gtf"]
    for hit in hits:
        yield _project_hit(hit, gtf)


def _reduce(projections: Iterable[_HitProjection], rows: _RowAccumulator) -> None:
    """Reduce projected hits directly into compact provenance and realization rows."""
    query_scores = _STATE["query_scores"]
    ref = _STATE["ref"]
    sample = _STATE["sample"]
    for projection in projections:
        if not projection.hit.orf.locus.is_decoy:
            rows.add_provenance(_provenance_row(projection, query_scores, ref, sample))
        rows.add_realization(_realization_row(projection))


def _genome_unit(unit: _Unit) -> _UnitResult:
    paths: dict[tuple[str, str], tuple[str, CoordinateMap]] = _STATE["paths"]
    searcher: PeptideSearcher = _STATE["searcher"]
    min_len: int = _STATE["min_realized_len"]
    overlap: int = _STATE["overlap"]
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
        mitochondrial=is_mitochondrial_contig(unit.chrom),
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
        mitochondrial=is_mitochondrial_contig(unit.chrom),
    )
    hits = searcher.iter_search(chain(target_orfs, decoy_orfs))
    _reduce(_project_hits(hits), rows)
    return rows.drain()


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


def _variant_genome_unit(unit: _Unit) -> _UnitResult:
    sequence: str = _STATE["ref"][unit.chrom]
    variants: list[SmallVariant] = _STATE["variants"].get(unit.chrom, [])
    variant_positions: list[int] = _STATE["variant_positions"].get(unit.chrom, [])
    searcher: PeptideSearcher = _STATE["searcher"]
    min_len: int = _STATE["min_realized_len"]
    overlap: int = _STATE["overlap"]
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
            mitochondrial=is_mitochondrial_contig(unit.chrom),
        )
        decoy_map = path.coordinate_map.reversed()
        decoy_orfs = iter_six_frame_orfs(
            path.sequence[::-1],
            decoy_map,
            min_len,
            axis_start=max(0, path.axis_length - path.axis_start - len(path.sequence)),
            axis_length=path.axis_length,
            is_decoy=True,
            mapping_reversed=True,
            mitochondrial=is_mitochondrial_contig(unit.chrom),
        )
        hits = searcher.iter_search(chain(target_orfs, decoy_orfs))
        _reduce(_anchor_hits(hits, path.anchor_id), rows)
    return rows.drain()


def _transcript_unit(unit: _Unit) -> _UnitResult:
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
    _reduce(_project_hits(searcher.iter_search(orfs)), rows)
    return rows.drain()


def _variant_transcript_unit(unit: _Unit) -> _UnitResult:
    exons = {transcript_id: _STATE["exons"][transcript_id] for transcript_id in unit.transcript_ids}
    searcher: PeptideSearcher = _STATE["searcher"]
    rows = _RowAccumulator()
    for anchor_id, orfs in iter_variant_transcript_orfs(
        exons,
        _STATE["ref"],
        {unit.chrom: _STATE["variants"].get(unit.chrom, [])},
        _STATE["variant_positions"],
        _STATE["min_realized_len"],
        _STATE["overlap"],
    ):
        _reduce(_anchor_hits(searcher.iter_search(orfs), anchor_id), rows)
    return rows.drain()


def _run_unit(unit: _Unit) -> _UnitResult:
    handlers = {
        "genome": _genome_unit,
        "transcript": _transcript_unit,
        "variant_genome": _variant_genome_unit,
        "variant_transcript": _variant_transcript_unit,
    }
    return handlers[unit.kind](unit)


def _progress_results(
    results: Iterable[_UnitResult],
    units: list[_Unit],
    worker_count: int,
) -> Iterator[_UnitResult]:
    """Yield unit results while reporting parent-side work-unit completion."""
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

    started = monotonic()
    last_report = started
    for completed, result in enumerate(results, start=1):
        now = monotonic()
        if completed == total or now - last_report >= _PROGRESS_LOG_INTERVAL_SECONDS:
            logger.info(
                "search progress: {}/{} work units ({:.1f}%) completed after {:.1f} min",
                completed,
                total,
                100 * completed / total,
                (now - started) / 60,
            )
            last_report = now
        yield result


def _pool_results(pool: Pool, units: list[_Unit], worker_count: int) -> Iterator[_UnitResult]:
    """Yield unit results as they complete, without worker-batch barriers.

    Units are dispatched most-expensive first because an unordered pool's makespan is bounded
    by whichever unit starts last; the cost model exists to keep that unit cheap.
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
    """Incrementally merge unit reductions into exact global row identities."""
    rows = _RowAccumulator()
    for provenance_rows, realization_rows in results:
        rows.extend(provenance_rows, realization_rows)
        provenance_rows.clear()
        realization_rows.clear()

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


def _variant_axis_cost(
    positions: Sequence[int],
    anchors: Sequence[SmallVariant] | Sequence[SequenceVariant],
    first: int,
    overlap: int,
) -> int:
    """Estimate the translated bases ``anchors`` make ``enumerate_variant_paths`` search.

    The enumerator emits one path family per anchor; every path carries at most ``overlap``
    bases either side of the owning ALT event and branches REF/ALT on each downstream variant
    still reachable within that emitted-base budget.  Work is therefore anchors x branches x
    flank.  Reference distance to the next unit buys no work whatsoever, which is why a
    span-based estimate ranks the schedule backwards.  Real callsets branch barely at all (1.16
    paths per anchor measured genome wide), and branching saturates at ``PATHS_PER_ANCHOR_MAX``,
    the enumerator's own hard stop, so the value cannot run away even on a pathological cluster.

    Parameters
    ----------
    positions : Sequence[int]
        Every variant position on this sequence axis, ascending, used to count branch points.
    anchors : Sequence[SmallVariant] or Sequence[SequenceVariant]
        The contiguous ``positions`` slice this unit owns and will anchor paths on.
    first : int
        Index of ``anchors[0]`` within ``positions``.
    overlap : int
        Maximum peptide-sized flank emitted either side of an ALT event.

    Returns
    -------
    int
        Estimated translated bases, zero when the unit owns no anchor.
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
        total += paths * (2 * overlap + len(anchor.alt))
    assert total >= 2 * overlap * len(anchors)
    assert total < _ESTIMATED_COST_MAX
    return total


def _variant_genome_ranges(
    sequence_length: int,
    variants: list[SmallVariant],
) -> Iterator[tuple[int, int, int, int]]:
    """Partition four positional anchors per unit without splitting one position.

    Parameters
    ----------
    sequence_length : int
        Length of the contig being partitioned.
    variants : list[SmallVariant]
        That contig's variants, ascending by position.

    Yields
    ------
    tuple[int, int, int, int]
        Half-open sequence range plus the half-open ``variants`` index slice it owns.  The
        slice is yielded instead of being re-derived by bisection because it is exactly the
        anchor set the unit will search, and cost has to be priced from those anchors.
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
    """Tile one contig into reference windows priced by the bases they translate."""
    assert sequence_length >= 0
    assert window_size >= 1
    units = [
        _Unit(
            "genome",
            chrom,
            "reference",
            start,
            min(start + window_size, sequence_length),
            estimated_cost=max(1, min(window_size, sequence_length - start)),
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
    """Estimate the translated bases one transcript's ALT paths search.

    ``iter_variant_transcript_orfs`` anchors a path family on every variant it can project into
    spliced coordinates, so exon length buys no ALT work by itself: a long variant-free
    transcript searches nothing on this track while a short exon carrying a variant cluster
    searches combinatorially many paths.  Reachability is measured on the spliced axis because
    splicing can make two variants a whole intron apart adjacent to each other.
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


def _cost_batched(items: list[tuple[str, int]], target: int) -> Iterator[tuple[tuple[str, ...], int]]:
    """Group items into batches whose summed cost reaches ``target``.

    Fixed-count batching ignores cost, and transcript cost spans three orders of magnitude
    (a few hundred spliced bases to over a hundred thousand), so a fixed 128-transcript batch
    can be a hundred times the median. On a real run two of 16,595 units took 72 s after every
    other unit had finished, which is 28% of search wall spent on 46 idle cores. Batching by
    cost bounds a unit at ``target`` plus one item, so no unit can dominate the tail.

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

    The two tracks are batched independently because their costs are unrelated: a long
    variant-free transcript is expensive to translate but searches no ALT paths, while a short
    exon carrying a variant cluster is the reverse. Batching each by its own cost keeps both
    unit kinds near ``TARGET_UNIT_COST`` instead of letting one track's shape distort the other.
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

    reference_costs = [
        (transcript_id, sum(exon.end - exon.start for exon in exons[transcript_id])) for transcript_id in ordered
    ]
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
    """Build shared reference paths and canonical bounded search units.

    Every ``estimated_cost`` is stated in translated bases so the fork pool's descending
    dispatch order starts the genuinely expensive work first.  Reference units cost their span
    because they translate it end to end.  Variant units cost anchors x branches x flank
    instead, because the variant tracks only ever search a peptide-sized window around each ALT
    event.  Pricing a variant unit by its span is the intuitive answer and it is backwards: it
    pays for the empty reference gap between clusters, so sparse regions are claimed first and
    dense clusters, which dominate real runtime, are left for the tail.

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
        Shared reference paths and every canonical work unit.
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
    # Every worker inherits the reference, GTF index, exons and variants by copy-on-write, but
    # CPython dirties an object's page whenever it touches its refcount, and the cyclic
    # collector walks all tracked objects periodically. Those two together privatise ~1.4 GB
    # of the ~7.3 M shared records per worker, which is the historical OOM signature on this
    # job. Freezing moves everything allocated so far into a permanent generation the collector
    # never scans or writes to, so the pages stay shared.
    gc.freeze()
    pool = mp.get_context("fork").Pool(worker_count)
    try:
        merged = _merge(_pool_results(pool, units, worker_count))
    except BaseException:
        pool.terminate()
        pool.join()
        raise
    pool.close()
    pool.join()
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
    """Search every canonical work unit in one in-memory fork pool.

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
    # An empty searcher is legitimate operating state, not a programmer error: a sample whose
    # predictions are all filtered out still has to publish empty tables with a stable schema.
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
    # `_STATE` is module level and pins the reference genome, the GTF index, the exon table, the
    # searcher and the score map. Left set, it holds roughly 4.5 GB through the single-threaded
    # second half of the run, where the parent already peaks near 8 GB, and it silently defeats
    # the caller's own `del` of those same names.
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
