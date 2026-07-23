"""Parallel peptide search that scales to hardware via a copy-on-write fork pool.

Work is split into independent units — genomic windows (so a single large chromosome is
parallelized *within* itself) and one transcript unit per contig — and processed by a
``multiprocessing`` fork pool. The reference genome, annotation, and the
Aho-Corasick automaton are loaded once in the parent and inherited read-only by every worker
(copy-on-write), so memory stays ~constant in the worker count rather than multiplying.

Each worker reduces its unit to lightweight per-locus records and realization annotations; the
parent merges them into a per-locus provenance table and a deduped realizations frame. Because
per-locus rows are deduplicated on the (peptide, resolved_seq, locus) grain, the merged result
is identical to a single-threaded pass regardless of how the genome is windowed or how many
workers run.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass
from itertools import batched

import pandas as pd

from kaleidoscope.annotate import GtfIndex
from kaleidoscope.coordinate_map import (
    Block,
    CoordinateMap,
    CoordinateView,
    build_personalized_chromosome,
    overlapping_variant_ids,
)
from kaleidoscope.deliverables import PROVENANCE_COLUMNS, build_provenance_table
from kaleidoscope.orf import six_frame_orfs
from kaleidoscope.search import Hit, PeptideSearcher, normalize_il
from kaleidoscope.transcriptome import Exon, build_transcript_orfs
from kaleidoscope.variants import SmallVariant

# Read-only state shared with fork-pool workers (set in the parent before the pool is created).
_STATE: dict = {}
_TRANSCRIPT_BATCH_SIZE = 256


@dataclass(frozen=True)
class _Unit:
    kind: str  # "genome" | "transcript"
    chrom: str
    allele_path: str
    start: int = 0
    end: int = 0


def _reduce(hits: list[Hit]) -> tuple[list[dict], list[dict]]:
    """Reduce a unit's hits to (per-locus target provenance records, realization records)."""
    gtf: GtfIndex = _STATE["gtf"]
    by_pat: dict[str, list[Hit]] = {}
    for h in hits:
        by_pat.setdefault(h.pattern, []).append(h)
    records = build_provenance_table(
        by_pat, _STATE["scores"], _STATE["seqmap"], gtf, _STATE["ref"], _STATE["sample"]
    ).to_dict("records")
    realizations: list[dict] = []
    for h in hits:
        abs_start = h.orf.aa_offset + h.aa_start
        ref_positions = h.orf.locus.resolve(abs_start, h.match_len)
        first = next((ref_pos for ref_pos in ref_positions if ref_pos.pos >= 0), ref_positions[0])
        gstrand = h.orf.locus.genomic_strand or h.orf.locus.strand
        realizations.append(
            {
                "pattern": h.pattern,
                "resolved_seq": normalize_il(h.resolved_seq),
                "category": gtf.categorize_locus(first, gstrand),
                "is_decoy": h.orf.locus.is_decoy,
                "locus_type": h.orf.locus.track,
                "allele_path": "alternate" if overlapping_variant_ids(ref_positions) else "reference",
            }
        )
    return records, realizations


def _genome_unit(unit: _Unit) -> tuple[list[dict], list[dict]]:
    paths: dict[tuple[str, str], tuple[str, CoordinateMap]] = _STATE["paths"]
    searcher: PeptideSearcher = _STATE["searcher"]
    min_len: int = _STATE["min_realized_len"]
    overlap: int = _STATE["overlap"]
    sequence, coordinate_map = paths[(unit.chrom, unit.allele_path)]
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
    )
    return _reduce(searcher.search(target_orfs) + searcher.search(decoy_orfs))


def _transcript_unit(unit: _Unit) -> tuple[list[dict], list[dict]]:
    paths: dict[tuple[str, str], tuple[str, CoordinateMap]] = _STATE["paths"]
    exons: dict[str, list[Exon]] = _STATE["exons"]
    searcher: PeptideSearcher = _STATE["searcher"]
    min_len: int = _STATE["min_realized_len"]
    sequence, coordinate_map = paths[(unit.chrom, unit.allele_path)]
    transcript_items = (
        (transcript_id, transcript_exons)
        for transcript_id, transcript_exons in exons.items()
        if transcript_exons and transcript_exons[0].chrom == unit.chrom
    )
    records: list[dict] = []
    realizations: list[dict] = []
    for batch in batched(transcript_items, _TRANSCRIPT_BATCH_SIZE, strict=False):
        orfs = build_transcript_orfs(
            dict(batch),
            {unit.chrom: (sequence, coordinate_map)},
            min_len,
            include_decoys=True,
        )
        batch_records, batch_realizations = _reduce(searcher.search(orfs))
        records.extend(batch_records)
        realizations.extend(batch_realizations)
    return records, realizations


def _run_unit(unit: _Unit) -> tuple[list[dict], list[dict]]:
    return {"genome": _genome_unit, "transcript": _transcript_unit}[unit.kind](unit)


def _merge(results: list[tuple[list[dict], list[dict]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine per-unit reductions into deduplicated provenance and realization tables."""
    prov_rows: list[dict] = []
    real_rows: list[dict] = []
    for records, realizations in results:
        prov_rows.extend(records)
        real_rows.extend(realizations)
    prov = pd.DataFrame(prov_rows, columns=PROVENANCE_COLUMNS)
    grain = ["peptide", "resolved_seq", "segments", "strand", "locus_type", "allele_path"]
    if len(prov):
        prov = (
            prov.sort_values(
                ["score", "order_unverified", "pattern"],
                ascending=[False, True, True],
                na_position="last",
                kind="stable",
            )
            .drop_duplicates(subset=grain)
            .sort_values(grain, kind="stable")
            .reset_index(drop=True)
        )
    realization_columns = ["pattern", "resolved_seq", "category", "is_decoy", "locus_type", "allele_path"]
    realizations = pd.DataFrame(real_rows, columns=realization_columns)
    if len(realizations):
        realizations = (
            realizations.drop_duplicates(subset=realization_columns)
            .sort_values(realization_columns, kind="stable")
            .reset_index(drop=True)
        )
    return prov, realizations


def map_peptides(  # noqa: PLR0913  (search entry point: one parameter per data source)
    ref: dict[str, str],
    variants: dict[str, list[SmallVariant]],
    exons: dict[str, list[Exon]],
    gtf: GtfIndex,
    searcher: PeptideSearcher,
    scores: dict[str, float],
    seqmap: dict[str, str],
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
    ref, variants, exons, gtf, searcher, scores, seqmap, sample
        Reference genome, per-chromosome small variants, exons by transcript, GTF index,
        the Aho-Corasick searcher, per-pattern scores, pattern-to-sequence map, and sample label.
    min_len, max_len : int
        Input peptide length bounds used before searcher construction.
    window_size : int
        Genomic window size (bp) per work unit; smaller windows give finer within-chromosome
        parallelism at the cost of more overlap recomputation.
    n_workers : int | None
        Worker processes; ``None`` or 1 runs serially in-process, otherwise a fork pool.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (per-locus provenance table of target peptides,
         realization records for every target and decoy hit, deduplicated by
         pattern, resolved sequence, category, track, and allele path).
    """
    n_workers = n_workers or 1
    paths: dict[tuple[str, str], tuple[str, CoordinateMap]] = {}
    for chrom, sequence in ref.items():
        reference_map = CoordinateMap(
            chrom,
            [Block(0, len(sequence), chrom, 0, "match", None)] if sequence else [],
            reference_length=len(sequence),
        )
        paths[(chrom, "reference")] = (sequence, reference_map)
        if variants.get(chrom):
            paths[(chrom, "alternate")] = build_personalized_chromosome(chrom, sequence, variants[chrom])

    units = [
        _Unit("genome", chrom, allele_path, start, min(start + window_size, len(sequence)))
        for (chrom, allele_path), (sequence, _) in paths.items()
        for start in range(0, max(len(sequence), 1), window_size)
    ]
    transcript_chroms = {exs[0].chrom for exs in exons.values() if exs}
    units.extend(_Unit("transcript", chrom, allele_path) for chrom, allele_path in paths if chrom in transcript_chroms)

    _STATE.clear()
    _STATE.update(
        ref=ref,
        paths=paths,
        exons=exons,
        gtf=gtf,
        searcher=searcher,
        scores=scores,
        seqmap=seqmap,
        sample=sample,
        min_realized_len=searcher.min_realized_len,
        overlap=searcher.max_realized_len * 3 + 2,
    )
    if n_workers == 1:
        results = [_run_unit(u) for u in units]
    else:
        with mp.get_context("fork").Pool(n_workers) as pool:
            results = pool.map(_run_unit, units)
    return _merge(results)


def default_workers() -> int:
    """SLURM-aware default worker count (``$SLURM_CPUS_PER_TASK`` else local CPU count)."""
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit():
        return max(1, int(slurm))
    return os.cpu_count() or 1
