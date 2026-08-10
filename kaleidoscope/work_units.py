"""Bounded search-work planning, cost estimation, and source identities."""

import bisect
import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Literal

from kaleidoscope.coordinate_map import Block, CoordinateMap
from kaleidoscope.transcriptome import Exon, _project_variant_to_transcript
from kaleidoscope.variant_paths import PATHS_PER_ANCHOR_MAX, SequenceVariant
from kaleidoscope.variants import SmallVariant, variant_sort_key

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
# Projection itself has a fixed per-transcript cost when a transcript has at least one ALT path.
# Planning proves and omits zero-projecting transcripts, while positive projections retain the
# measured floor so batching still models their setup work.
TRANSCRIPT_FLOOR_COST = 174
# Spliced coding sequence costs less per translated base than raw genome: it carries far fewer stop
# codons, so its ORFs are longer and each translated residue pays the per-ORF setup less often.
# Measured 2,372.3 ns per estimated base against 4,182.8 for a reference window on the same real
# plan, i.e. 0.567. An independent synthetic run put it at 0.803; the real plan wins because it
# carries the real query set and the real hit rate.
_SPLICED_BASE_COST_PER_MILLE = 567
VARIANT_ANCHORS_PER_UNIT = 512
# `enumerate_variant_paths` stops at PATHS_PER_ANCHOR_MAX paths per anchor, so the estimate
# saturates there. Same-position alleles are priced as alternatives; overlaps and ALT-length
# effects can only make the real traversal cheaper. On the production callset (2,083,523 PASS
# variants, flank 122), 84.5% of anchors have no reachable downstream variant and the maximum
# genome-wide reachable count is three, so the ceiling never fires.
# `estimated_cost` is a heuristic in translated bases. A unit this close to the signed 64-bit
# ceiling means the estimator ran away, not that the unit is that expensive, so refuse to plan it.
_ESTIMATED_COST_MAX = 1 << 62

_UnitKind = Literal["genome", "transcript", "variant_genome", "variant_transcript"]


@dataclass(frozen=True)
class _Unit:
    kind: _UnitKind
    chrom: str
    allele_path: str
    start: int = 0
    end: int = 0
    transcript_ids: tuple[str, ...] = ()
    estimated_cost: int = 1


def source_implementation_identity(
    modules: Sequence[ModuleType],
    extra_sources: Sequence[tuple[str, Path]],
) -> dict[str, object]:
    """Digest a deterministic inventory of loaded implementation sources.

    Parameters
    ----------
    modules : Sequence[ModuleType]
        Loaded modules whose source files define the implementation.
    extra_sources : Sequence[tuple[str, Path]]
        Additional module names and source paths.

    Returns
    -------
    dict[str, object]
        Sorted module inventory and canonical SHA-256 source digest.
    """
    sources = list(extra_sources)
    for module in modules:
        if module.__file__ is None:
            raise RuntimeError(f"implementation module has no source file: {module.__name__}")
        sources.append((module.__name__, Path(module.__file__)))
    sources.sort(key=lambda item: item[0])
    module_names = [module_name for module_name, _path in sources]
    assert len(module_names) == len(set(module_names)), "implementation modules must be unique"

    digest = hashlib.sha256()
    for module_name, path in sources:
        digest.update(module_name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {"sha256": digest.hexdigest(), "modules": module_names}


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


def _bounded_branch_count(
    variants: Sequence[SmallVariant] | Sequence[SequenceVariant],
    first: int,
    last: int,
) -> int:
    """Upper-bound path choices while treating same-position alleles as alternatives."""
    assert 0 <= first <= last <= len(variants)
    paths = 1
    index = first
    while index < last:
        position = variants[index].pos
        insertion_count = 0
        reference_consuming_count = 0
        while index < last and variants[index].pos == position:
            if variants[index].ref:
                reference_consuming_count += 1
            else:
                insertion_count += 1
            index += 1
        paths *= (insertion_count + 1) * (reference_consuming_count + 1)
        if paths >= PATHS_PER_ANCHOR_MAX:
            return PATHS_PER_ANCHOR_MAX
    return paths


def _variant_axis_cost(
    positions: Sequence[int],
    variants: Sequence[SmallVariant] | Sequence[SequenceVariant],
    first: int,
    last: int,
    overlap: int,
) -> int:
    """Price the paths an anchor range makes ``enumerate_variant_paths`` search.

    Each anchor emits one path family. Every path carries at most ``overlap`` bases either side
    of its ALT event and branches on downstream variants still in reach. Alleles at one boundary
    are alternatives rather than independent binary choices: one insertion can combine with one
    reference-consuming allele, but two insertions or two reference-consuming alleles cannot
    stack. Branching stops at ``PATHS_PER_ANCHOR_MAX``, so pathological clusters remain bounded.

    Parameters
    ----------
    positions : Sequence[int]
        Every variant position on this sequence axis, ascending.
    variants : Sequence[SmallVariant] or Sequence[SequenceVariant]
        Every variant on the same axis, in canonical order.
    first, last : int
        Half-open anchor range owned by this unit.
    overlap : int
        Maximum peptide-sized flank emitted either side of an ALT event.

    Returns
    -------
    int
        Cost in reference-window base equivalents, zero when the unit owns no anchor.
    """
    assert overlap >= 1
    assert len(positions) == len(variants)
    assert 0 <= first <= last <= len(variants)
    total = 0
    for index in range(first, last):
        anchor = variants[index]
        cursor = anchor.pos + len(anchor.ref)
        branch_first = max(index + 1, bisect.bisect_left(positions, cursor))
        if not anchor.ref:
            while (
                branch_first < len(variants)
                and variants[branch_first].pos == anchor.pos
                and not variants[branch_first].ref
            ):
                branch_first += 1
        branch_last = bisect.bisect_left(positions, cursor + overlap)
        paths = _bounded_branch_count(variants, branch_first, branch_last)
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
            estimated_cost=max(1, _variant_axis_cost(positions, chrom_variants, first, last, overlap)),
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
        key=variant_sort_key,
    )
    return _variant_axis_cost(
        [spliced.pos for spliced in projected],
        projected,
        0,
        len(projected),
        overlap,
    )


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

    alternate_transcript_ids: list[str] = []
    if chrom_variants:
        alternate_costs: list[tuple[str, int]] = []
        for transcript_id in ordered:
            projection_cost = _variant_transcript_cost(
                exons[transcript_id],
                chrom_variants,
                positions,
                overlap,
            )
            if projection_cost == 0:
                continue
            alternate_transcript_ids.append(transcript_id)
            alternate_costs.append((transcript_id, TRANSCRIPT_FLOOR_COST + projection_cost))
        units.extend(
            _Unit("variant_transcript", chrom, "alternate", transcript_ids=batch, estimated_cost=cost)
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
    assert sorted(alternate_searched) == alternate_transcript_ids
    return units


def build_shared_paths(ref: dict[str, str]) -> dict[tuple[str, str], tuple[str, CoordinateMap]]:
    """Build immutable reference paths shared by search workers.

    Parameters
    ----------
    ref : dict[str, str]
        Reference contig sequences.

    Returns
    -------
    dict[tuple[str, str], tuple[str, CoordinateMap]]
        Reference sequences and coordinate maps keyed by contig and allele path.
    """
    paths: dict[tuple[str, str], tuple[str, CoordinateMap]] = {}
    for chrom, sequence in ref.items():
        blocks = [Block(0, len(sequence), chrom, 0, "match", None)] if sequence else []
        paths[(chrom, "reference")] = (
            sequence,
            CoordinateMap(chrom, blocks, reference_length=len(sequence)),
        )
    assert len(paths) == len(ref)
    return paths


def build_work_units(
    ref: dict[str, str],
    variants: dict[str, list[SmallVariant]],
    exons: dict[str, list[Exon]],
    window_size: int,
    overlap: int,
) -> list[_Unit]:
    """Plan bounded reference and alternate search units.

    Every ``estimated_cost`` uses reference-window base equivalents, so descending dispatch starts
    the expensive work first. Variant work prices the paths searched rather than empty genomic
    distance. Transcripts proven to project no ALT variants are absent from alternate units.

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
    list[_Unit]
        Complete bounded execution plan.
    """
    assert window_size >= 1
    assert overlap >= 1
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
    return units
