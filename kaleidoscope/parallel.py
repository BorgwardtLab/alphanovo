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

import bisect
import multiprocessing as mp
import os
from dataclasses import dataclass, replace
from itertools import batched

import pandas as pd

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
    collapse_match_modes,
)
from kaleidoscope.orf import six_frame_orfs
from kaleidoscope.search import Hit, PeptideSearcher, normalize_il
from kaleidoscope.sv_junctions import (
    JunctionPath,
    StructuralVariant,
    build_junction_paths,
    enumerate_junction_variant_paths,
)
from kaleidoscope.transcriptome import (
    Exon,
    build_transcript_orfs,
    iter_variant_transcript_orfs,
)
from kaleidoscope.variant_paths import (
    PositionMap,
    enumerate_variant_paths,
    genome_sequence_variants,
)
from kaleidoscope.variants import SmallVariant

# Read-only state shared with fork-pool workers (set in the parent before the pool is created).
_STATE: dict = {}
_TRANSCRIPT_BATCH_SIZE = 256


@dataclass(frozen=True)
class _Unit:
    kind: str  # "genome" | "transcript" | "variant_genome" | "variant_transcript" | "sv"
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
    records = build_provenance_table(by_pat, _STATE["query_scores"], gtf, _STATE["ref"], _STATE["sample"]).to_dict(
        "records"
    )
    realizations: list[dict] = []
    for h in hits:
        abs_start = h.orf.aa_offset + h.aa_start
        ref_positions = h.orf.locus.resolve(abs_start, h.match_len)
        first = next((ref_pos for ref_pos in ref_positions if ref_pos.pos >= 0), ref_positions[0])
        gstrand = h.orf.locus.genomic_strand or h.orf.locus.strand
        realizations.append(
            {
                "pattern": h.pattern,
                "query_sequence": h.query_sequence,
                "resolved_seq": normalize_il(h.resolved_seq),
                "match_mode": h.match_mode,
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


def _anchor_hits(hits: list[Hit], anchor_id: str) -> list[Hit]:
    retained: list[Hit] = []
    for hit in hits:
        start = hit.orf.aa_offset + hit.aa_start
        ref_positions = hit.orf.locus.resolve(start, hit.match_len)
        if anchor_id in overlapping_variant_ids(ref_positions):
            retained.append(hit)
    return retained


def _variant_genome_unit(unit: _Unit) -> tuple[list[dict], list[dict]]:
    sequence: str = _STATE["ref"][unit.chrom]
    variants: list[SmallVariant] = _STATE["variants"].get(unit.chrom, [])
    variant_positions: list[int] = _STATE["variant_positions"].get(unit.chrom, [])
    searcher: PeptideSearcher = _STATE["searcher"]
    min_len: int = _STATE["min_realized_len"]
    overlap: int = _STATE["overlap"]
    first = bisect.bisect_left(variant_positions, unit.start)
    last_owned = bisect.bisect_left(variant_positions, unit.end)
    reach = min(len(sequence), unit.end + overlap)
    for variant in variants[first:last_owned]:
        reach = max(reach, min(len(sequence), variant.pos + len(variant.ref) + overlap))
    last = last_owned
    while last < len(variants) and variants[last].pos < reach:
        variant = variants[last]
        reach = max(reach, min(len(sequence), variant.pos + len(variant.ref) + overlap))
        last += 1
    candidates = genome_sequence_variants(unit.chrom, variants[first:last])

    records: list[dict] = []
    realizations: list[dict] = []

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
        target_orfs = six_frame_orfs(path.sequence, path.coordinate_map, min_len)
        decoy_map = PositionMap(path.coordinate_map.positions[::-1])
        decoy_orfs = six_frame_orfs(
            path.sequence[::-1],
            decoy_map,
            min_len,
            is_decoy=True,
            mapping_reversed=True,
        )
        hits = _anchor_hits(searcher.search(target_orfs) + searcher.search(decoy_orfs), path.anchor_id)
        if not hits:
            continue
        path_records, path_realizations = _reduce(hits)
        records.extend(path_records)
        realizations.extend(path_realizations)
    return records, realizations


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


def _variant_transcript_unit(unit: _Unit) -> tuple[list[dict], list[dict]]:
    exons = {
        transcript_id: transcript_exons
        for transcript_id, transcript_exons in _STATE["exons"].items()
        if transcript_exons and transcript_exons[0].chrom == unit.chrom
    }
    searcher: PeptideSearcher = _STATE["searcher"]
    records: list[dict] = []
    realizations: list[dict] = []
    for anchor_id, orfs in iter_variant_transcript_orfs(
        exons,
        _STATE["ref"],
        {unit.chrom: _STATE["variants"].get(unit.chrom, [])},
        _STATE["min_realized_len"],
        _STATE["overlap"],
    ):
        hits = _anchor_hits(searcher.search(orfs), anchor_id)
        if not hits:
            continue
        path_records, path_realizations = _reduce(hits)
        records.extend(path_records)
        realizations.extend(path_realizations)
    return records, realizations


def _junction_hits(hits: list[Hit], path: JunctionPath) -> list[Hit]:
    retained: list[Hit] = []
    for hit in hits:
        aa_start = hit.orf.aa_offset + hit.aa_start
        axis_positions = hit.orf.locus.axis_positions(aa_start, hit.match_len)
        low = min(axis_positions)
        high = max(axis_positions)
        overlaps_inserted = any(position in path.inserted_indices for position in axis_positions)
        crosses_breakpoint = any(low < boundary <= high for boundary in path.breakpoints)
        if overlaps_inserted or crosses_breakpoint:
            retained.append(hit)
    return retained


def _junction_orfs(path: JunctionPath, min_len: int, *, is_decoy: bool) -> list:
    orfs = six_frame_orfs(
        path.sequence,
        path.coordinate_map,
        min_len,
        is_decoy=is_decoy,
        mapping_reversed=is_decoy,
    )
    return [replace(orf, locus=replace(orf.locus, track="junction")) for orf in orfs]


def _reverse_junction(path: JunctionPath) -> JunctionPath:
    length = len(path.sequence)
    return JunctionPath(
        sequence=path.sequence[::-1],
        coordinate_map=PositionMap(path.coordinate_map.positions[::-1]),
        sv_id=path.sv_id,
        svtype=path.svtype,
        breakpoints=tuple(length - boundary for boundary in reversed(path.breakpoints)),
        inserted_indices=frozenset(length - 1 - index for index in path.inserted_indices),
    )


def _sv_unit(_unit: _Unit) -> tuple[list[dict], list[dict]]:
    searcher: PeptideSearcher = _STATE["searcher"]
    min_len: int = _STATE["min_realized_len"]
    records: list[dict] = []
    realizations: list[dict] = []
    base_paths = build_junction_paths(_STATE["structural_variants"], _STATE["ref"], _STATE["overlap"])
    paths = [expanded for path in base_paths for expanded in enumerate_junction_variant_paths(path, _STATE["variants"])]
    for path in paths:
        target_hits = _junction_hits(searcher.search(_junction_orfs(path, min_len, is_decoy=False)), path)
        decoy_path = _reverse_junction(path)
        decoy_hits = _junction_hits(
            searcher.search(_junction_orfs(decoy_path, min_len, is_decoy=True)),
            decoy_path,
        )
        hits = target_hits + decoy_hits
        if not hits:
            continue
        path_records, path_realizations = _reduce(hits)
        records.extend(path_records)
        realizations.extend(path_realizations)
    return records, realizations


def _run_unit(unit: _Unit) -> tuple[list[dict], list[dict]]:
    handlers = {
        "genome": _genome_unit,
        "transcript": _transcript_unit,
        "variant_genome": _variant_genome_unit,
        "variant_transcript": _variant_transcript_unit,
        "sv": _sv_unit,
    }
    return handlers[unit.kind](unit)


def _merge(results: list[tuple[list[dict], list[dict]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine per-unit reductions into deduplicated provenance and realization tables."""
    prov_rows: list[dict] = []
    real_rows: list[dict] = []
    for records, realizations in results:
        prov_rows.extend(records)
        real_rows.extend(realizations)
    prov = collapse_match_modes(pd.DataFrame(prov_rows, columns=PROVENANCE_COLUMNS))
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
    realizations = collapse_match_modes(pd.DataFrame(real_rows, columns=REALIZATION_COLUMNS))
    if len(realizations):
        realization_grain = [column for column in REALIZATION_COLUMNS if column != "match_mode"]
        realizations = realizations.sort_values(realization_grain, kind="stable").reset_index(drop=True)
    return prov, realizations


def map_peptides(  # noqa: PLR0913  (search entry point: one parameter per data source)
    ref: dict[str, str],
    variants: dict[str, list[SmallVariant]],
    exons: dict[str, list[Exon]],
    gtf: GtfIndex,
    searcher: PeptideSearcher,
    query_scores: dict[tuple[str, str], float],
    sample: str,
    *,
    structural_variants: list[StructuralVariant] | None = None,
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
    structural_variants : list[StructuralVariant] | None
        Optional canonical Manta events searched as local structural-ALT junction paths.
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
    ordered_variants = {
        chrom: sorted(chrom_variants, key=lambda variant: (variant.pos, variant.vid))
        for chrom, chrom_variants in variants.items()
    }
    paths: dict[tuple[str, str], tuple[str, CoordinateMap]] = {}
    units: list[_Unit] = []
    for chrom, sequence in ref.items():
        reference_map = CoordinateMap(
            chrom,
            [Block(0, len(sequence), chrom, 0, "match", None)] if sequence else [],
            reference_length=len(sequence),
        )
        paths[(chrom, "reference")] = (sequence, reference_map)
        for start in range(0, max(len(sequence), 1), window_size):
            end = min(start + window_size, len(sequence))
            units.append(_Unit("genome", chrom, "reference", start, end))
            if ordered_variants.get(chrom):
                units.append(_Unit("variant_genome", chrom, "alternate", start, end))

    transcript_chroms = {exs[0].chrom for exs in exons.values() if exs}
    for chrom in sorted(transcript_chroms & ref.keys()):
        units.append(_Unit("transcript", chrom, "reference"))
        if ordered_variants.get(chrom):
            units.append(_Unit("variant_transcript", chrom, "alternate"))
    if structural_variants:
        units.append(_Unit("sv", "", "alternate"))

    _STATE.clear()
    _STATE.update(
        ref=ref,
        paths=paths,
        variants=ordered_variants,
        variant_positions={
            chrom: [variant.pos for variant in chrom_variants] for chrom, chrom_variants in ordered_variants.items()
        },
        structural_variants=structural_variants or [],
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
        results = [_run_unit(unit) for unit in units]
    else:
        with mp.get_context("fork").Pool(worker_count) as pool:
            results = pool.map(_run_unit, units)
    return _merge(results)


def default_workers() -> int:
    """SLURM-aware default worker count (``$SLURM_CPUS_PER_TASK`` else local CPU count)."""
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit():
        return max(1, int(slurm))
    return os.cpu_count() or 1
