"""Parallel peptide search that scales to hardware via a copy-on-write fork pool.

Work is split into independent units — genomic windows (so a single large chromosome is
parallelized *within* itself), one transcript unit per contig, and one SV-junction unit — and
processed by a ``multiprocessing`` fork pool. The reference genome, annotation, and the
Aho-Corasick automaton are loaded once in the parent and inherited read-only by every worker
(copy-on-write), so memory stays ~constant in the worker count rather than multiplying.

Each worker reduces its unit to lightweight per-peptide records (best target locus, decoy-locus
category, target/decoy presence); the parent merges them. Because "best of per-unit bests" equals
the global best under the total category-priority order, the merged result is identical to a
single-threaded pass regardless of how the genome is windowed or how many workers run.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass

import pandas as pd

from alphanovo.proteogenomics.annotate import CATEGORY_PRIORITY, GtfIndex
from alphanovo.proteogenomics.coordinate_map import Block, CoordinateMap, build_personalized_chromosome
from alphanovo.proteogenomics.decoy import reverse_sequence
from alphanovo.proteogenomics.deliverables import PROVENANCE_COLUMNS, best_category, build_provenance_table
from alphanovo.proteogenomics.orf import six_frame_orfs
from alphanovo.proteogenomics.search import Hit, PeptideSearcher
from alphanovo.proteogenomics.sv_junctions import StructuralVariant, build_junction_orfs
from alphanovo.proteogenomics.transcriptome import Exon, build_transcript_orfs
from alphanovo.proteogenomics.variants import SmallVariant

_RANK = {c: i for i, c in enumerate(CATEGORY_PRIORITY)}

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


def _reduce(hits: list[Hit]) -> tuple[list[dict], dict[str, str], list[str]]:
    """Reduce a unit's hits to (target provenance records, decoy-locus categories, target peptides)."""
    gtf: GtfIndex = _STATE["gtf"]
    by_pep: dict[str, list[Hit]] = {}
    for h in hits:
        by_pep.setdefault(h.peptide, []).append(h)
    records = build_provenance_table(by_pep, _STATE["scores"], gtf, _STATE["ref"], _STATE["donor"]).to_dict("records")
    decoy_cats: dict[str, str] = {}
    with_target: list[str] = []
    for pep, hs in by_pep.items():
        if any(not h.orf.locus.is_decoy for h in hs):
            with_target.append(pep)
        decoy_hits = [h for h in hs if h.orf.locus.is_decoy]
        if decoy_hits:
            decoy_cats[pep] = best_category(decoy_hits, gtf)
    return records, decoy_cats, with_target


def _genome_unit(unit: _Unit) -> tuple[list[dict], dict[str, str], list[str]]:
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


def _transcript_unit(unit: _Unit) -> tuple[list[dict], dict[str, str], list[str]]:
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


def _sv_unit(unit: _Unit) -> tuple[list[dict], dict[str, str], list[str]]:
    svs: list[StructuralVariant] = _STATE["svs"]
    searcher: PeptideSearcher = _STATE["searcher"]
    hits = searcher.search(build_junction_orfs(svs, _STATE["ref"], _STATE["sv_window"], _STATE["min_len"]))
    return _reduce(hits)


def _run_unit(unit: _Unit) -> tuple[list[dict], dict[str, str], list[str]]:
    return {"genome": _genome_unit, "transcript": _transcript_unit, "sv": _sv_unit}[unit.kind](unit)


def _merge(
    results: list[tuple[list[dict], dict[str, str], list[str]]],
) -> tuple[pd.DataFrame, dict[str, tuple[str, str]], dict[str, str]]:
    """Combine per-unit reductions: best target locus per peptide, FDR annotation, decoy class."""
    best: dict[str, dict] = {}
    decoy_cat: dict[str, str] = {}
    ig_any: dict[str, bool] = {}
    nonig_any: dict[str, bool] = {}
    for records, decoy_cats, _with_target in results:
        for rec in records:
            pep = rec["peptide"]
            ig_any[pep] = ig_any.get(pep, False) or bool(rec["maps_ig"])
            nonig_any[pep] = nonig_any.get(pep, False) or bool(rec["maps_nonig"])
            if pep not in best or _RANK[rec["category"]] < _RANK[best[pep]["category"]]:
                best[pep] = rec
        for pep, cat in decoy_cats.items():
            if pep not in decoy_cat or _RANK[cat] < _RANK[decoy_cat[pep]]:
                decoy_cat[pep] = cat
    for pep, rec in best.items():  # OR Ig flags across units; "uniquely BCR" = Ig and no non-Ig locus
        rec["maps_ig"] = ig_any[pep]
        rec["maps_nonig"] = nonig_any[pep]
        rec["bcr_unique"] = ig_any[pep] and not nonig_any[pep]
    provenance = pd.DataFrame(list(best.values()), columns=[*PROVENANCE_COLUMNS, "bcr_unique"])
    fdr_annotation: dict[str, tuple[str, str]] = {pep: (best[pep]["category"], "T") for pep in best}
    for pep, cat in decoy_cat.items():
        if pep not in best:  # decoy-only peptide -> a decoy row for the FDR null
            fdr_annotation[pep] = (cat, "D")
    decoy_class_by_pep = {pep: ("B" if pep in decoy_cat else "T") for pep in best}
    return provenance, fdr_annotation, decoy_class_by_pep


def map_peptides(  # noqa: PLR0913  (search entry point: one parameter per data source)
    ref: dict[str, str],
    variants: dict[str, list[SmallVariant]],
    exons: dict[str, list[Exon]],
    svs: list[StructuralVariant],
    gtf: GtfIndex,
    searcher: PeptideSearcher,
    scores: dict[str, float],
    donor: str,
    *,
    min_len: int = 8,
    max_len: int = 40,
    sv_window: int = 120,
    window_size: int = 20_000_000,
    n_workers: int | None = None,
) -> tuple[pd.DataFrame, dict[str, tuple[str, str]], dict[str, str]]:
    """Search all peptides against every track in parallel and merge to per-peptide results.

    Parameters
    ----------
    ref, variants, exons, svs, gtf, searcher, scores, donor
        Reference genome, per-chrom small variants, exons by transcript, structural variants,
        GTF index, the Aho-Corasick searcher, per-peptide scores, and the donor label.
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
    tuple[pd.DataFrame, dict[str, tuple[str, str]], dict[str, str]]
        (provenance table of target peptides, FDR annotation ``peptide -> (category, "T"|"D")``
        for every mapped peptide, decoy-class ``peptide -> "T"|"B"`` for target peptides).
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
