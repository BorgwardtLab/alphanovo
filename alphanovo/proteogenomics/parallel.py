"""Parallel peptide search that scales to hardware via a copy-on-write fork pool.

Work is split into independent units — genomic windows (so a single large chromosome is
parallelized *within* itself), one transcript unit per contig, and one SV-junction unit — and
processed by a ``multiprocessing`` fork pool. The reference genome, annotation, and the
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

import pandas as pd

from alphanovo.proteogenomics.annotate import GtfIndex
from alphanovo.proteogenomics.coordinate_map import Block, CoordinateMap, build_personalized_chromosome
from alphanovo.proteogenomics.decoy import reverse_sequence
from alphanovo.proteogenomics.deliverables import PROVENANCE_COLUMNS, build_provenance_table
from alphanovo.proteogenomics.orf import six_frame_orfs
from alphanovo.proteogenomics.search import Hit, PeptideSearcher, normalize_il
from alphanovo.proteogenomics.sv_junctions import StructuralVariant, build_junction_orfs
from alphanovo.proteogenomics.transcriptome import Exon, build_transcript_orfs
from alphanovo.proteogenomics.variants import SmallVariant

# Read-only state shared with fork-pool workers (set in the parent before the pool is created).
_STATE: dict = {}


@dataclass(frozen=True)
class _Unit:
    kind: str  # "genome" | "transcript" | "sv"
    chrom: str
    start: int = 0
    end: int = 0


def _shift_map_to_global(local_map: CoordinateMap, offset: int) -> CoordinateMap:
    """Re-base a window-local coordinate map so ``resolve`` yields global reference positions."""
    blocks = [
        Block(b.p_start, b.length, b.ref_chrom, b.ref_start + offset if b.kind == "match" else -1, b.kind, b.variant_id)
        for b in local_map.blocks
    ]
    return CoordinateMap(local_map.chrom, blocks)


def _lo(hit: Hit) -> int | None:
    """Lowest reference position a hit covers (``None`` if it touches only inserted bases)."""
    rp = hit.orf.locus.resolve(hit.orf.aa_offset + hit.aa_start, hit.matched_len())
    valid = [r.pos for r in rp if not r.is_inserted and r.pos >= 0]
    return min(valid) if valid else None


def _reduce(hits: list[Hit]) -> tuple[list[dict], list[dict]]:
    """Reduce a unit's hits to (per-locus target provenance records, realization records)."""
    gtf: GtfIndex = _STATE["gtf"]
    by_pat: dict[str, list[Hit]] = {}
    for h in hits:
        by_pat.setdefault(h.pattern, []).append(h)
    records = build_provenance_table(
        by_pat, _STATE["scores"], _STATE["seqmap"], gtf, _STATE["ref"], _STATE["donor"]
    ).to_dict("records")
    realizations: list[dict] = []
    for h in hits:
        abs_start = h.orf.aa_offset + h.aa_start
        first = h.orf.locus.resolve(abs_start, h.matched_len())[0]
        gstrand = h.orf.locus.extra.get("genomic_strand", h.orf.locus.strand)
        realizations.append(
            {
                "pattern": h.pattern,
                "resolved_seq": normalize_il(h.resolved_seq),
                "category": gtf.categorize_locus(first, gstrand, h.orf.locus.track),
                "is_decoy": h.orf.locus.is_decoy,
            }
        )
    return records, realizations


def _genome_unit(unit: _Unit) -> tuple[list[dict], list[dict]]:
    ref: dict[str, str] = _STATE["ref"]
    variants: dict[str, list[SmallVariant]] = _STATE["variants"]
    searcher: PeptideSearcher = _STATE["searcher"]
    min_len: int = _STATE["min_len"]
    overlap: int = _STATE["overlap"]
    chrom, a, b = unit.chrom, unit.start, unit.end
    # Read one window plus a 3'-overlap so any peptide whose lowest base is in [a, b) is fully
    # translated here; ownership (lowest base in [a, b)) then makes every peptide counted exactly once.
    sub = ref[chrom][a : b + overlap]
    win_vars = [
        SmallVariant(chrom, v.pos - a, v.ref, v.alt, v.vid) for v in variants.get(chrom, []) if a <= v.pos < b + overlap
    ]
    subseq, local_map = build_personalized_chromosome(chrom, sub, win_vars)
    gmap = _shift_map_to_global(local_map, a)
    hits = searcher.search(six_frame_orfs(chrom, subseq, gmap, min_len))
    decoy_map = CoordinateMap(chrom, [Block(0, len(subseq), chrom, a, "match", None)])
    hits += searcher.search(six_frame_orfs(chrom, reverse_sequence(subseq), decoy_map, min_len, is_decoy=True))
    owned = []
    for h in hits:
        lo = _lo(h)
        if lo is None or a <= lo < b:
            owned.append(h)
    return _reduce(owned)


def _transcript_unit(unit: _Unit) -> tuple[list[dict], list[dict]]:
    ref: dict[str, str] = _STATE["ref"]
    variants: dict[str, list[SmallVariant]] = _STATE["variants"]
    exons: dict[str, list[Exon]] = _STATE["exons"]
    searcher: PeptideSearcher = _STATE["searcher"]
    min_len: int = _STATE["min_len"]
    chrom = unit.chrom
    subseq, gmap = build_personalized_chromosome(chrom, ref[chrom], variants.get(chrom, []))
    tx = {tid: exs for tid, exs in exons.items() if exs and exs[0].chrom == chrom}
    hits = searcher.search(build_transcript_orfs(tx, {chrom: (subseq, gmap)}, min_len))
    return _reduce(hits)


def _sv_unit(unit: _Unit) -> tuple[list[dict], list[dict]]:
    svs: list[StructuralVariant] = _STATE["svs"]
    searcher: PeptideSearcher = _STATE["searcher"]
    hits = searcher.search(build_junction_orfs(svs, _STATE["ref"], _STATE["sv_window"], _STATE["min_len"]))
    return _reduce(hits)


def _run_unit(unit: _Unit) -> tuple[list[dict], list[dict]]:
    return {"genome": _genome_unit, "transcript": _transcript_unit, "sv": _sv_unit}[unit.kind](unit)


def _merge(results: list[tuple[list[dict], list[dict]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine per-unit reductions: deduped per-locus provenance + deduped realizations.

    Provenance rows are deduped on (peptide, resolved_seq, locus) so genome-window/cross-track
    overlap does not double-count (decision 6). ``maps_ig``/``maps_nonig`` are OR-ed across units
    per de novo peptide and broadcast; ``bcr_unique`` = Ig and no non-Ig locus.
    """
    prov_rows: list[dict] = []
    real_rows: list[dict] = []
    for records, realizations in results:
        prov_rows.extend(records)
        real_rows.extend(realizations)
    prov = pd.DataFrame(prov_rows, columns=PROVENANCE_COLUMNS)
    grain = ["peptide", "resolved_seq", "chrom", "start", "end", "strand", "frame", "locus_type"]
    if len(prov):
        ig_any = prov.groupby("peptide")["maps_ig"].transform("any")
        nonig_any = prov.groupby("peptide")["maps_nonig"].transform("any")
        prov["maps_ig"] = ig_any
        prov["maps_nonig"] = nonig_any
        prov["bcr_unique"] = ig_any & ~nonig_any
        prov = prov.drop_duplicates(subset=grain).reset_index(drop=True)
    else:
        prov["bcr_unique"] = pd.Series(dtype=bool)
    realizations = pd.DataFrame(real_rows, columns=["pattern", "resolved_seq", "category", "is_decoy"])
    if len(realizations):
        realizations = realizations.drop_duplicates(
            subset=["pattern", "resolved_seq", "category", "is_decoy"]
        ).reset_index(drop=True)
    return prov, realizations


def map_peptides(  # noqa: PLR0913  (search entry point: one parameter per data source)
    ref: dict[str, str],
    variants: dict[str, list[SmallVariant]],
    exons: dict[str, list[Exon]],
    svs: list[StructuralVariant],
    gtf: GtfIndex,
    searcher: PeptideSearcher,
    scores: dict[str, float],
    seqmap: dict[str, str],
    donor: str,
    *,
    min_len: int = 8,
    max_len: int = 40,
    sv_window: int = 120,
    window_size: int = 20_000_000,
    n_workers: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Search all peptides against every track in parallel and merge to per-locus results.

    Parameters
    ----------
    ref, variants, exons, svs, gtf, searcher, scores, seqmap, donor
        Reference genome, per-chrom small variants, exons by transcript, structural variants,
        GTF index, the Aho-Corasick searcher, per-peptide scores, pattern-to-sequence map,
        and the donor label.
    min_len, max_len : int
        Peptide length bounds; ``max_len`` sets the window overlap (``max_len * 3`` nt).
    sv_window : int
        SV-junction flank window in nucleotides.
    window_size : int
        Genomic window size (bp) per work unit; smaller windows give finer within-chromosome
        parallelism at the cost of more overlap recomputation.
    n_workers : int | None
        Worker processes; ``None`` or 1 runs serially in-process, otherwise a fork pool.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (per-locus provenance table of target peptides,
         realization records with columns [pattern, resolved_seq, category, is_decoy]
         covering every hit — target and decoy — deduped).
    """
    n_workers = n_workers or 1
    units: list[_Unit] = [
        _Unit("genome", chrom, a, min(a + window_size, len(seq)))
        for chrom, seq in ref.items()
        for a in range(0, max(len(seq), 1), window_size)
    ]
    units.extend(
        _Unit("transcript", chrom) for chrom in {exs[0].chrom for exs in exons.values() if exs} if chrom in ref
    )
    if svs:
        units.append(_Unit("sv", ""))

    _STATE.update(
        ref=ref,
        variants=variants,
        exons=exons,
        svs=svs,
        gtf=gtf,
        searcher=searcher,
        scores=scores,
        seqmap=seqmap,
        donor=donor,
        min_len=min_len,
        overlap=max_len * 3,
        sv_window=sv_window,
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
