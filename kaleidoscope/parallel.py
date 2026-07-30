"""Parallel peptide search that scales to hardware via a copy-on-write fork pool.

Work is split into independent units — fixed genomic windows, variant-count-bounded genomic
batches, and bounded transcript batches — and processed by a ``multiprocessing`` fork pool.
This lets a single large chromosome run across workers without leaving dense variant windows
as end-of-run stragglers. The reference genome, annotation, and the
Aho-Corasick automaton are loaded once in the parent and inherited read-only by every worker
(copy-on-write), so memory stays ~constant in the worker count rather than multiplying.

Each worker reduces its unit to lightweight per-locus records and realization annotations; the
parent merges them into a per-locus provenance table and a deduped realizations frame. Because
per-locus rows are deduplicated on the (peptide, resolved_seq, locus) grain, the merged result
is identical to a single-threaded pass regardless of how the genome is windowed or how many
workers run.
"""

import bisect
import multiprocessing as mp
import os
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import batched
from multiprocessing.pool import Pool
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
    build_provenance_table,
)
from kaleidoscope.orf import six_frame_orfs
from kaleidoscope.search import Hit, PeptideSearcher, normalize_il
from kaleidoscope.transcriptome import (
    Exon,
    build_transcript_orfs,
    iter_variant_transcript_orfs,
)
from kaleidoscope.translate import is_mitochondrial_contig
from kaleidoscope.variant_paths import (
    PositionMap,
    enumerate_variant_paths,
    genome_sequence_variants,
)
from kaleidoscope.variants import SmallVariant

# Read-only state shared with fork-pool workers (set in the parent before the pool is created).
_STATE: dict = {}
_TRANSCRIPT_BATCH_SIZE = 256
_VARIANT_GENOME_BATCH_SIZE = 512
_PROGRESS_LOG_INTERVAL_SECONDS = 60.0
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


def _reduce(hits: list[Hit], rows: _RowAccumulator) -> None:
    """Reduce hits into compact, deduplicated provenance and realization rows."""
    gtf: GtfIndex = _STATE["gtf"]
    by_pat: dict[str, list[Hit]] = {}
    for h in hits:
        by_pat.setdefault(h.pattern, []).append(h)
    provenance = build_provenance_table(
        by_pat,
        _STATE["query_scores"],
        gtf,
        _STATE["ref"],
        _STATE["sample"],
    )
    for record in provenance.itertuples(index=False, name=None):
        rows.add_provenance(record)
    del provenance, by_pat
    for h in hits:
        abs_start = h.orf.aa_offset + h.aa_start
        ref_positions = h.orf.locus.resolve(abs_start, h.match_len)
        gstrand = h.orf.locus.genomic_strand or h.orf.locus.strand
        rows.add_realization(
            (
                h.pattern,
                h.query_sequence,
                normalize_il(h.resolved_seq),
                h.match_mode,
                "fragment_exact" in h.search_routes,
                "bag_seeded" in h.search_routes,
                gtf.categorize_path(ref_positions, gstrand),
                h.orf.locus.is_decoy,
                h.orf.locus.track,
                "alternate" if overlapping_variant_ids(ref_positions) else "reference",
            )
        )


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
    target_orfs = six_frame_orfs(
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
    decoy_orfs = six_frame_orfs(
        decoy_seq,
        decoy_map,
        min_len,
        is_decoy=True,
        axis_start=start,
        axis_length=len(sequence),
        mapping_reversed=True,
        mitochondrial=is_mitochondrial_contig(unit.chrom),
    )
    _reduce(searcher.search(target_orfs) + searcher.search(decoy_orfs), rows)
    return rows.drain()


def _anchor_hits(hits: list[Hit], anchor_id: str) -> list[Hit]:
    retained: list[Hit] = []
    for hit in hits:
        start = hit.orf.aa_offset + hit.aa_start
        ref_positions = hit.orf.locus.resolve(start, hit.match_len)
        if anchor_id in overlapping_variant_ids(ref_positions):
            retained.append(hit)
    return retained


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
        target_orfs = six_frame_orfs(
            path.sequence,
            path.coordinate_map,
            min_len,
            axis_start=path.axis_start,
            axis_length=path.axis_length,
            mitochondrial=is_mitochondrial_contig(unit.chrom),
        )
        decoy_map = PositionMap(path.coordinate_map.positions[::-1])
        decoy_orfs = six_frame_orfs(
            path.sequence[::-1],
            decoy_map,
            min_len,
            axis_start=max(0, path.axis_length - path.axis_start - len(path.sequence)),
            axis_length=path.axis_length,
            is_decoy=True,
            mapping_reversed=True,
            mitochondrial=is_mitochondrial_contig(unit.chrom),
        )
        hits = _anchor_hits(searcher.search(target_orfs) + searcher.search(decoy_orfs), path.anchor_id)
        if not hits:
            continue
        _reduce(hits, rows)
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
    _reduce(searcher.search(orfs), rows)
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
        hits = _anchor_hits(searcher.search(orfs), anchor_id)
        if not hits:
            continue
        _reduce(hits, rows)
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
    """Yield results while reporting parent-side work-unit completion."""
    total = len(units)
    kind_counts = Counter(unit.kind for unit in units)
    kind_summary = ", ".join(f"{kind}={kind_counts[kind]}" for kind in sorted(kind_counts))
    logger.info(
        "scheduled {} search work units across {} workers: {}",
        total,
        worker_count,
        kind_summary or "none",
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
    """Yield results as units complete, without barriers between worker-sized batches."""
    results = pool.imap_unordered(_run_unit, units, chunksize=1)
    yield from _progress_results(results, units, worker_count)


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
    provenance_grain = [
        "peptide",
        "pattern",
        "resolved_seq",
        "segments",
        "strand",
        "locus_type",
        "allele_path",
        "variant_ids",
    ]
    if len(prov):
        prov = prov.sort_values(provenance_grain, kind="stable").reset_index(drop=True)

    real_rows = rows.drain_realizations()
    realizations = pd.DataFrame(real_rows, columns=REALIZATION_COLUMNS)
    del real_rows
    if len(realizations):
        realization_grain = [column for column in REALIZATION_COLUMNS if column != "match_mode"]
        realizations = realizations.sort_values(realization_grain, kind="stable").reset_index(drop=True)
    return prov, realizations


def _variant_genome_ranges(
    sequence_length: int,
    variants: list[SmallVariant],
) -> Iterator[tuple[int, int]]:
    """Partition variant ownership without splitting records at one position."""
    start = 0
    index = 0
    while index < len(variants):
        next_index = min(index + _VARIANT_GENOME_BATCH_SIZE, len(variants))
        while next_index < len(variants) and variants[next_index].pos == variants[next_index - 1].pos:
            next_index += 1
        end = variants[next_index].pos if next_index < len(variants) else sequence_length
        yield start, end
        start = end
        index = next_index


def _build_work_units(
    ref: dict[str, str],
    variants: dict[str, list[SmallVariant]],
    exons: dict[str, list[Exon]],
    window_size: int,
) -> tuple[dict[tuple[str, str], tuple[str, CoordinateMap]], list[_Unit]]:
    """Build shared reference paths and bounded search units, expensive tracks first."""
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
        for transcript_batch in batched(sorted(transcript_ids_by_chrom[chrom]), _TRANSCRIPT_BATCH_SIZE, strict=False):
            transcript_ids = tuple(transcript_batch)
            if variants.get(chrom):
                units.append(_Unit("variant_transcript", chrom, "alternate", transcript_ids=transcript_ids))
            units.append(_Unit("transcript", chrom, "reference", transcript_ids=transcript_ids))

    for chrom, sequence in ref.items():
        chrom_variants = variants.get(chrom, [])
        units.extend(
            _Unit("variant_genome", chrom, "alternate", start, end)
            for start, end in _variant_genome_ranges(len(sequence), chrom_variants)
        )
        units.extend(
            _Unit("genome", chrom, "reference", start, min(start + window_size, len(sequence)))
            for start in range(0, max(len(sequence), 1), window_size)
        )
    return paths, units


def map_peptides(  # noqa: PLR0913  (search entry point: one parameter per data source)
    ref: dict[str, str],
    variants: dict[str, list[SmallVariant]],
    exons: dict[str, list[Exon]],
    gtf: GtfIndex,
    searcher: PeptideSearcher,
    query_scores: dict[tuple[str, str], float],
    sample: str,
    *,
    min_len: int = 8,
    max_len: int = 40,
    window_size: int = 20_000_000,
    n_workers: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Search all peptides against every track in parallel and merge to per-locus results.

    Parameters
    ----------
    ref, variants, exons, gtf, searcher, query_scores, sample
        Reference genome, per-chromosome small variants, exons by transcript, GTF index,
        the Aho-Corasick searcher, maximum scores keyed by ``(pattern, query_sequence)``,
        and the sample label.
    min_len, max_len : int
        Input peptide length bounds used before searcher construction.
    window_size : int
        Genomic window size (bp) per work unit; smaller windows give finer within-chromosome
        parallelism at the cost of more overlap recomputation.
    n_workers : int | None
        Worker processes, capped at the number of work units; ``None`` or 1 runs serially in-process.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (per-locus provenance table of target peptides,
         realization records for every target and decoy hit, deduplicated by
         pattern, query sequence, resolved sequence, category, track, and allele path).
    """
    n_workers = n_workers or 1
    unknown_variant_contigs = set(variants) - set(ref)
    if unknown_variant_contigs:
        raise ValueError(
            f"small-variant contigs are absent from the reference FASTA: {sorted(unknown_variant_contigs)}"
        )
    ordered_variants = {
        chrom: sorted(chrom_variants, key=lambda variant: (variant.pos, variant.event_id))
        for chrom, chrom_variants in variants.items()
    }
    paths, units = _build_work_units(ref, ordered_variants, exons, window_size)

    _STATE.clear()
    _STATE.update(
        ref=ref,
        paths=paths,
        variants=ordered_variants,
        variant_positions={
            chrom: [variant.pos for variant in chrom_variants] for chrom, chrom_variants in ordered_variants.items()
        },
        exons=exons,
        gtf=gtf,
        searcher=searcher,
        query_scores=query_scores,
        sample=sample,
        min_realized_len=searcher.min_realized_len,
        overlap=searcher.max_realized_len * 3 + 2,
    )
    worker_count = max(1, min(n_workers, len(units)))
    if worker_count == 1:
        return _merge(_progress_results(map(_run_unit, units), units, worker_count))
    with mp.get_context("fork").Pool(worker_count) as pool:
        return _merge(_pool_results(pool, units, worker_count))


def default_workers() -> int:
    """SLURM-aware default worker count (``$SLURM_CPUS_PER_TASK`` else local CPU count)."""
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit():
        return max(1, int(slurm))
    return os.cpu_count() or 1
