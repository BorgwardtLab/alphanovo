"""Assign a genomic category to a locus from a GTF, and collapse several categories to the most informative one.

A **GTF** is the reference genome's feature table: one line per gene, exon or coding segment (CDS), each carrying a
chromosome, a half-open interval, a strand (``+`` or ``-``) and, for coding segments, a reading phase. A *locus* here
is one nucleotide position read on one strand, and it is categorised by which features cover it.

The nine categories, in the priority order of :data:`CATEGORY_PRIORITY`:

- ``CDS`` -- inside a protein-coding segment *and* in the same reading frame as that segment, so the reference genome
  already predicts this peptide.
- ``IG`` -- inside an immunoglobulin (antibody) gene segment. Assigned by the AIRR pipeline in ``ig.py``, never by
  this module, because immunoglobulin genes are rearranged per individual and a reference GTF cannot describe them.
- ``5'UTR`` -- inside a transcribed but untranslated region before the coding segment.
- ``3'UTR`` -- inside a transcribed but untranslated region after the coding segment.
- ``off-frame-CDS`` -- inside a protein-coding segment but read in a *different* reading frame than the reference
  uses. Codons are three bases wide, so any stretch of DNA can be read starting at three different offsets; ``CDS``
  means the peptide's codon boundaries line up with the annotated ones, ``off-frame-CDS`` means they are shifted by
  one or two bases and the same DNA therefore spells a peptide that is not the annotated protein.
- ``ncRNA`` -- inside a transcript of a gene that has no protein product.
- ``intronic`` -- inside a gene but outside every transcribed exon.
- ``intergenic`` -- outside every gene.
- ``antisense`` -- outside every gene on the strand this peptide was read from, but inside a gene on the opposite
  strand. DNA is double-stranded and a gene is annotated on exactly one of the two strands; reading the *other*
  strand of that same span is ``antisense`` rather than ``CDS``, because the reference predicts nothing there.

``CATEGORY_PRIORITY`` orders these by how completely they explain the peptide, not by how probable they are: a locus
that is already an annotated protein is the least surprising explanation and wins, and an antisense locus is the most
surprising and loses.
"""

import json
import re
from bisect import bisect_left
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from itertools import pairwise

from kaleidoscope.coordinate_map import RefPos

# Reordering this list changes every published origin column and the FDR stratification anchor.
CATEGORY_PRIORITY = ["CDS", "IG", "5'UTR", "3'UTR", "off-frame-CDS", "ncRNA", "intronic", "intergenic", "antisense"]
CATEGORY_RANK = {category: position for position, category in enumerate(CATEGORY_PRIORITY)}
_UNRANKED_CATEGORY = len(CATEGORY_PRIORITY)
_BIOTYPE = re.compile(r'gene_biotype "([^"]+)"')
_TXID = re.compile(r'transcript_id "([^"]+)"')
_CODING = {"protein_coding"}


@dataclass
class _Feat:
    start: int
    end: int
    strand: str
    coding: bool
    frame: int = 0  # GTF phase, CDS only
    transcript_id: str | None = None


@dataclass(slots=True)
class _IntervalTree:
    """Start-ordered interval tree where each node also holds the largest end below it.

    Nodes split index ranges, not value ranges, so the tree is always balanced: depth is
    ceil(log2(N + 1)), which is 18 for the ~180k features on chr1 and 30 at a billion, well
    under CPython's 1000-frame limit. The three recursions below therefore need no explicit
    worklist and no GTF can degenerate them.
    """

    features: list[_Feat]
    max_end: list[int]

    @classmethod
    def build(cls, features: list[_Feat]) -> "_IntervalTree":
        # Both collectors prune on a start above the query (`> pos`, `> hi`) and then search only
        # the left half, which is sound only if starts ascend. GtfIndex.from_file sorts first.
        assert all(earlier.start <= later.start for earlier, later in pairwise(features)), (
            "an interval tree is built over start-sorted features"
        )
        tree = cls(features, [0] * len(features))
        tree._augment(0, len(features))
        return tree

    def _augment(self, lo: int, hi: int) -> int:
        if lo >= hi:
            return -1
        mid = (lo + hi) // 2
        subtree_max = max(
            self.features[mid].end,
            self._augment(lo, mid),
            self._augment(mid + 1, hi),
        )
        self.max_end[mid] = subtree_max
        return subtree_max

    def overlaps(self, pos: int) -> list[_Feat]:
        hits: list[_Feat] = []
        self._collect_overlaps(0, len(self.features), pos, hits)
        return hits

    def _collect_overlaps(self, lo: int, hi: int, pos: int, hits: list[_Feat]) -> None:
        if lo >= hi:
            return
        mid = (lo + hi) // 2
        if self.max_end[mid] <= pos:
            return
        feature = self.features[mid]
        if feature.start > pos:
            self._collect_overlaps(lo, mid, pos, hits)
            return
        # Reverse in-order traversal returns hits in reverse start order, duplicate starts in reverse input order.
        self._collect_overlaps(mid + 1, hi, pos, hits)
        if feature.end > pos:
            hits.append(feature)
        self._collect_overlaps(lo, mid, pos, hits)

    def overlaps_range(self, lo: int, hi: int) -> list[_Feat]:
        """Features overlapping the closed span ``[lo, hi]``, in the order ``overlaps`` emits them.

        Same traversal as `_collect_overlaps` with the point split into its two ends: the prune is
        ``max_end <= lo`` instead of ``max_end <= pos`` and the left-only branch is taken on
        ``feature.start > hi`` instead of ``feature.start > pos``. Both are weaker for every ``pos``
        in ``[lo, hi]``, so this walks a superset of that point query's nodes in the same order.
        """
        hits: list[_Feat] = []
        self._collect_range_overlaps(0, len(self.features), lo, hi, hits)
        return hits

    def _collect_range_overlaps(self, lo_idx: int, hi_idx: int, lo: int, hi: int, hits: list[_Feat]) -> None:
        if lo_idx >= hi_idx:
            return
        mid = (lo_idx + hi_idx) // 2
        if self.max_end[mid] <= lo:
            return
        feature = self.features[mid]
        if feature.start > hi:
            self._collect_range_overlaps(lo_idx, mid, lo, hi, hits)
            return
        self._collect_range_overlaps(mid + 1, hi_idx, lo, hi, hits)
        if feature.end > lo:
            hits.append(feature)
        self._collect_range_overlaps(lo_idx, mid, lo, hi, hits)


@dataclass(slots=True)
class _IntervalIndex:
    """Interval index over one chromosome's features, split by strand.

    Answers point queries (which features cover this nucleotide?) and range queries (which features
    touch this span?) over the same trees. ``all_features`` exists only on the gene index, the sole
    index ever queried without a strand: ``_categorize_at`` asks "is any gene here, on either
    strand?" to tell antisense from intergenic. The two strand trees already partition the same
    features, so building it for the exon and CDS indexes would double their cost -- of the order of
    2.5M redundant feature slots and 90 MB of resident memory on a human GTF, inherited by every
    worker -- for a tree nothing reads.
    """

    all_features: _IntervalTree | None
    by_strand: dict[str, _IntervalTree]

    @classmethod
    def build(cls, features: list[_Feat], *, unstranded: bool) -> "_IntervalIndex":
        strand_features = {
            strand: [feature for feature in features if feature.strand == strand] for strand in ("+", "-")
        }
        return cls(
            all_features=_IntervalTree.build(features) if unstranded else None,
            by_strand={
                strand: _IntervalTree.build(selected) for strand, selected in strand_features.items() if selected
            },
        )

    def overlaps(self, pos: int, strand: str | None) -> list[_Feat]:
        tree = self._tree(strand)
        return tree.overlaps(pos) if tree is not None else []

    def overlaps_range(self, lo: int, hi: int, strand: str | None) -> list[_Feat]:
        tree = self._tree(strand)
        return tree.overlaps_range(lo, hi) if tree is not None else []

    def _tree(self, strand: str | None) -> _IntervalTree | None:
        if strand is None:
            assert self.all_features is not None, "only an index built with unstranded=True answers strandless queries"
            return self.all_features
        return self.by_strand.get(strand)


@dataclass(slots=True, frozen=True)
class _SpanWindow:
    """Every feature that can cover any nucleotide of one peptide path, on one chromosome.

    A path is a few dozen consecutive bases; genes and exons are thousands of bases wide, so one
    feature usually covers the whole path. Four range queries collect the features once, and
    `_covering` then answers each individual position out of these lists instead of descending the
    trees again. The lists are short: a 36-base window returns a mean of 0.07 exon features on a
    chr1-density index, maximum 4 (`.context/tiger/TigerPerf/bench_range_query.py`).
    """

    chrom: str
    genes_on_strand: list[_Feat]
    genes_either_strand: list[_Feat]
    cds_on_strand: list[_Feat]
    exons_on_strand: list[_Feat]


def _covering(window: list[_Feat], pos: int) -> list[_Feat]:
    """Features of a span window that cover ``pos``, in the window's order.

    ``start <= pos < end`` is the admission test `_IntervalTree._collect_overlaps` applies at every
    node it visits, so filtering a span window with it reproduces the point query's result list.
    """
    return [feature for feature in window if feature.start <= pos < feature.end]


def _spans_by_chromosome(ref_positions: list[RefPos]) -> dict[str, tuple[int, int]]:
    """Lowest and highest mapped position of a path, per chromosome the path touches.

    An unmapped position carries ``pos < 0``, is categorised ``intergenic`` without any lookup, and
    therefore takes no part in the span.
    """
    spans: dict[str, tuple[int, int]] = {}
    for position in ref_positions:
        if position.pos < 0:
            continue
        low, high = spans.get(position.chrom, (position.pos, position.pos))
        spans[position.chrom] = (min(low, position.pos), max(high, position.pos))
    return spans


def _build_indexes(features_by_chromosome: dict[str, list[_Feat]], *, unstranded: bool) -> dict[str, _IntervalIndex]:
    return {
        chromosome: _IntervalIndex.build(features, unstranded=unstranded)
        for chromosome, features in features_by_chromosome.items()
    }


def _cds_extents_by_transcript(cds_by_transcript: dict[str, list[_Feat]]) -> dict[str, tuple[int, int]]:
    """Map each transcript to the lowest start and the highest end of its coding segments.

    ``_utr_category`` needs only those two numbers, and a transcript's CDS list never changes after parsing, so
    aggregating here turns two passes per nucleotide of every hit into one pass over ~0.9M records at startup.
    """
    return {
        transcript_id: (
            min(feature.start for feature in features),
            max(feature.end for feature in features),
        )
        for transcript_id, features in cds_by_transcript.items()
    }


def _feature_start(feature: _Feat) -> int:
    return feature.start


def _cds_extents_by_gene(
    genes_by_chromosome: dict[str, list[_Feat]],
    cds_by_chromosome: dict[str, list[_Feat]],
) -> dict[tuple[str, str, int, int], tuple[int, int]]:
    """Map each coding gene's span to the extent of the coding segments lying inside it.

    Keyed by ``(chromosome, strand, gene start, gene end)``, which fully determines the set of coding segments
    ``_utr_category`` used to select by hand. Doing it there was a linear scan over every CDS on the chromosome --
    tens of thousands, and seven times worse whole-genome -- inside a function called once per nucleotide of every
    hit. Here the start-sorted CDS list makes each gene a bisection, so the whole table costs one pass over all CDS
    records.

    Built eagerly rather than memoised on demand: a lazy cache would be filled independently inside each forked
    worker and would dirty the shared pages that ``gc.freeze()`` in ``parallel.py`` exists to protect.
    """
    extents: dict[tuple[str, str, int, int], tuple[int, int]] = {}
    for chromosome, genes in genes_by_chromosome.items():
        chromosome_cds = cds_by_chromosome.get(chromosome)
        if not chromosome_cds:
            continue
        for gene in genes:
            key = (chromosome, gene.strand, gene.start, gene.end)
            if not gene.coding or key in extents:
                continue
            first = bisect_left(chromosome_cds, gene.start, key=_feature_start)
            past = bisect_left(chromosome_cds, gene.end, key=_feature_start)
            inside = [feature for feature in chromosome_cds[first:past] if feature.strand == gene.strand]
            if inside:
                extents[key] = (
                    min(feature.start for feature in inside),
                    max(feature.end for feature in inside),
                )
    return extents


def _utr_side(pos: int, cds_extent: tuple[int, int], strand: str) -> str | None:
    """Return which UTR ``pos`` falls in relative to a coding extent, or ``None`` if it falls inside that extent.

    Transcription runs left to right on ``+`` and right to left on ``-``, so the side of the coding region that a
    position sits on means the opposite UTR on the two strands.
    """
    cds_start, cds_end = cds_extent
    if pos < cds_start:
        return "5'UTR" if strand == "+" else "3'UTR"
    if pos >= cds_end:
        return "3'UTR" if strand == "+" else "5'UTR"
    return None


@dataclass
class GtfIndex:
    genes: dict[str, list[_Feat]] = field(default_factory=dict)
    exons: dict[str, list[_Feat]] = field(default_factory=dict)
    cds: dict[str, list[_Feat]] = field(default_factory=dict)
    cds_by_tx: dict[str, list[_Feat]] = field(default_factory=dict)
    _gene_indexes: dict[str, _IntervalIndex] = field(default_factory=dict, init=False, repr=False, compare=False)
    _exon_indexes: dict[str, _IntervalIndex] = field(default_factory=dict, init=False, repr=False, compare=False)
    _cds_indexes: dict[str, _IntervalIndex] = field(default_factory=dict, init=False, repr=False, compare=False)
    _cds_extent_by_tx: dict[str, tuple[int, int]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _cds_extent_by_gene: dict[tuple[str, str, int, int], tuple[int, int]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self._rebuild_indexes()

    def _rebuild_indexes(self) -> None:
        self._gene_indexes = _build_indexes(self.genes, unstranded=True)
        self._exon_indexes = _build_indexes(self.exons, unstranded=False)
        self._cds_indexes = _build_indexes(self.cds, unstranded=False)
        self._cds_extent_by_tx = _cds_extents_by_transcript(self.cds_by_tx)
        self._cds_extent_by_gene = _cds_extents_by_gene(self.genes, self.cds)

    @classmethod
    def from_file(cls, path: str) -> "GtfIndex":  # noqa: C901, PLR0912
        idx = cls()
        transcript_axes: dict[str, tuple[str, str]] = {}
        buckets = {"gene": idx.genes, "exon": idx.exons, "CDS": idx.cds}
        with open(path) as fh:
            for line_number, line in enumerate(fh, start=1):
                if line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 3 or fields[2] not in buckets:
                    continue
                if len(fields) < 9:
                    raise ValueError(f"GTF {fields[2]} at line {line_number} has fewer than nine fields")
                if fields[6] not in {"+", "-"}:
                    raise ValueError(f"GTF {fields[2]} at line {line_number} has invalid strand {fields[6]!r}")
                try:
                    start, end = int(fields[3]) - 1, int(fields[4])
                except ValueError as error:
                    raise ValueError(f"GTF {fields[2]} at line {line_number} has invalid coordinates") from error
                if start < 0 or end <= start:
                    raise ValueError(f"GTF {fields[2]} at line {line_number} has invalid coordinates")
                biotype_match = _BIOTYPE.search(fields[8])
                biotype = biotype_match.group(1) if biotype_match else ""
                coding = biotype in _CODING
                transcript_match = _TXID.search(fields[8])
                transcript_id = transcript_match.group(1) if transcript_match else None
                if fields[2] in {"exon", "CDS"} and transcript_id is None:
                    raise ValueError(f"GTF {fields[2]} at line {line_number} has no transcript_id")
                if fields[2] == "CDS" and fields[7] not in {"0", "1", "2"}:
                    raise ValueError(f"GTF CDS at line {line_number} has invalid phase {fields[7]!r}")
                frame = int(fields[7]) if fields[2] == "CDS" else 0
                if transcript_id is not None:
                    axis = (fields[0], fields[6])
                    previous_axis = transcript_axes.setdefault(transcript_id, axis)
                    if previous_axis != axis:
                        raise ValueError(
                            f"transcript {transcript_id!r} spans multiple contigs or strands: "
                            f"{previous_axis} and {axis}"
                        )
                feature = _Feat(start, end, fields[6], coding, frame, transcript_id)
                buckets[fields[2]].setdefault(fields[0], []).append(feature)
        for features_by_chromosome in (idx.genes, idx.exons, idx.cds):
            for chromosome in features_by_chromosome:
                features_by_chromosome[chromosome].sort(key=lambda feature: feature.start)
        for chromosome_cds in idx.cds.values():
            for feature in chromosome_cds:
                assert feature.transcript_id is not None
                idx.cds_by_tx.setdefault(feature.transcript_id, []).append(feature)
        idx._rebuild_indexes()
        return idx

    @staticmethod
    def _overlaps_range(index: _IntervalIndex | None, lo: int, hi: int, strand: str | None) -> list[_Feat]:
        return index.overlaps_range(lo, hi, strand) if index is not None else []

    @staticmethod
    def _in_cds_frame(cds_feats: list[_Feat], codon_start: int, strand: str) -> bool:
        # Ensembl-110 GTF "frame" f is the offset in bases (5'->3') into the feature of the first
        # codon boundary. Phase-chaining 4 real transcripts confirms frame == (3 - (preceding_CDS_len % 3)) % 3
        # exactly, so the formula below uses f directly, NOT (3 - f) % 3. A non-3-multiple indel between the
        # feature start and the hit shifts the personalized frame away from the genomic distance used here, but
        # this only keeps off-frame hits out of the FDR CDS anchor, so that rare case is second order.
        for c in cds_feats:
            offset = codon_start - c.start - c.frame if strand == "+" else c.end - 1 - codon_start - c.frame
            if offset % 3 == 0:
                return True
        return False

    def _span_window(self, chrom: str, lo: int, hi: int, strand: str) -> _SpanWindow:
        """Collect every gene, CDS and exon feature overlapping ``[lo, hi]``: one tree descent per index."""
        gene_index = self._gene_indexes.get(chrom)
        return _SpanWindow(
            chrom=chrom,
            genes_on_strand=self._overlaps_range(gene_index, lo, hi, strand),
            genes_either_strand=self._overlaps_range(gene_index, lo, hi, None),
            cds_on_strand=self._overlaps_range(self._cds_indexes.get(chrom), lo, hi, strand),
            exons_on_strand=self._overlaps_range(self._exon_indexes.get(chrom), lo, hi, strand),
        )

    def categorize(self, chrom: str, pos: int, strand: str, *, codon_start: int | None = None) -> str:
        """Categorize a single nucleotide position read on one strand."""
        if pos < 0:
            return "intergenic"
        # A one-base window is exactly the point queries it replaces, at the cost of always fetching
        # all four lists where the cascade below reads at most three. Only this entry point pays
        # that; `categorize_path` amortizes one window over every position of a hit.
        return self._categorize_at(self._span_window(chrom, pos, pos, strand), pos, strand, codon_start)

    def _categorize_at(self, window: _SpanWindow, pos: int, strand: str, codon_start: int | None) -> str:
        # Return order is CATEGORY_PRIORITY order; reordering these branches changes the published category.
        same_genes = _covering(window.genes_on_strand, pos)
        if not same_genes:
            return "antisense" if _covering(window.genes_either_strand, pos) else "intergenic"
        in_cds = _covering(window.cds_on_strand, pos)
        if in_cds:
            if codon_start is not None and not self._in_cds_frame(in_cds, codon_start, strand):
                return "off-frame-CDS"
            return "CDS"
        in_exon = _covering(window.exons_on_strand, pos)
        if in_exon:
            if not any(g.coding for g in same_genes):
                return "ncRNA"
            return self._utr_category(window.chrom, pos, strand, in_exon, same_genes)
        return "intronic"

    def _utr_category(self, chrom: str, pos: int, strand: str, exon_hits: list[_Feat], same_genes: list[_Feat]) -> str:
        """Decide 5'/3'UTR from the containing transcript's CDS extent.

        Uses the CDS extent of the first coding transcript among the exons overlapping ``pos``, so a
        non-coding or nested gene's CDS cannot mislabel the locus. Falls back to the smallest coding
        gene's CDS span when features carry no ``transcript_id`` (minimal GTFs). A position inside a
        transcript's coding extent tells us nothing, so it falls through to the next overlapping exon.
        """
        for ex in exon_hits:
            extent = self._cds_extent_by_tx.get(ex.transcript_id) if ex.transcript_id else None
            if extent is None:
                continue
            side = _utr_side(pos, extent, strand)
            if side is not None:
                return side
        coding_genes = [g for g in same_genes if g.coding]
        if coding_genes:
            gene = min(coding_genes, key=lambda g: g.end - g.start)
            # `same_genes` came from a stranded query, so `gene.strand == strand` and this key always exists
            # in `_cds_extent_by_gene` whenever the gene contains any coding segment.
            gene_extent = self._cds_extent_by_gene.get((chrom, strand, gene.start, gene.end))
            if gene_extent is not None:
                side = _utr_side(pos, gene_extent, strand)
                if side is not None:
                    return side
        return "3'UTR" if strand == "+" else "5'UTR"

    def categorize_locus(self, refpos: RefPos, strand: str, window: _SpanWindow | None = None) -> str:
        """Categorize one resolved reference position; ``window`` is its path's features, already fetched.

        Callers annotating a whole path pass the window so the position costs a list filter instead
        of a tree descent. Callers holding a single position leave it out and get a one-base window.
        """
        if refpos.pos < 0:
            return "intergenic"
        if window is None:
            window = self._span_window(refpos.chrom, refpos.pos, refpos.pos, strand)
        # Insertions use their reference event position, so a peptide starting in inserted
        # sequence keeps the surrounding genomic annotation.
        return self._categorize_at(window, refpos.pos, strand, refpos.pos)

    def categorize_path(self, ref_positions: list[RefPos], strand: str) -> str:  # noqa: C901, PLR0912
        """Categorize a whole translated peptide path conservatively.

        Returns one category for the peptide as a whole. The peptide is ``CDS`` only when every
        codon is covered in frame by one transcript that covers all of them. Otherwise the
        highest-priority non-CDS category present at any of its nucleotides wins, and
        ``off-frame-CDS`` is the answer when every nucleotide is coding but the codon boundaries do
        not line up with the annotated ones.

        Three steps. First fetch, once per chromosome the path touches, every gene, CDS and exon
        feature overlapping the path's whole genomic span. Then walk the codons against those
        features, intersecting the transcript sets and stopping at the first codon not covered in
        frame. If that walk fails, categorize every nucleotide against the same features and
        collapse the results with :data:`CATEGORY_PRIORITY`.

        The span fetch is one interval-tree descent per index where the obvious code does one per
        nucleotide, and both give the same answer. A point query at ``pos`` prunes a subtree when
        ``max_end <= pos`` and takes only its left half when ``feature.start > pos``. A range query
        over ``[lo, hi]`` with ``lo <= pos <= hi`` prunes on ``max_end <= lo`` and branches on
        ``feature.start > hi``, both weaker, so it walks a superset of the point query's nodes in
        the same relative order. Every extra feature it collects fails ``start <= pos < end``, so
        filtering the span's features with that test reproduces the point query's list element for
        element, order included.

        Parameters
        ----------
        ref_positions : list[RefPos]
            Nucleotide positions in translated 5' to 3' order.
        strand : str
            Genomic translation strand.

        Returns
        -------
        str
            One category from :data:`CATEGORY_PRIORITY`.
        """
        if not ref_positions:
            return "intergenic"

        # Measured on a synthetic chr1-density index, harnesses in `.context/tiger/TigerPerf/`.
        # Tree work alone, 15.8x: three trees x 36 point descents cost 471.7 us/hit against 29.9
        # us/hit for three trees x 1 range descent plus 36 list filters (bench_range_query.py).
        # End to end, `categorize_path` on a 12-residue hit falls from 472.2 to 69.5 us/hit inside
        # a gene and from 408.8 to 64.4 us/hit at a random locus (bench_annotate.py), taking the
        # whole per-hit projection from 639.2 to 162.2 us, 477 CPU-seconds per million hits
        # (bench_project_hit.py). The 108 descents a hit used to issue all returned the same
        # answer: mean 1.00 distinct gene-overlap answers across a hit's 36 positions, max 1,
        # over 200 hits.
        # Order equivalence is the safety condition, and it is load-bearing twice: `_utr_category`
        # takes the first coding transcript among the exon hits, and CATEGORY_PRIORITY decides
        # which category a multi-category hit publishes, so a reordering silently changes published
        # output. The argument is in the docstring above; it is checked element for element on
        # 108,000 (tree, position) pairs by bench_range_query.py and by
        # `test_range_query_returns_the_point_query_list_element_for_element`.
        windows = {
            chrom: self._span_window(chrom, low, high, strand)
            for chrom, (low, high) in _spans_by_chromosome(ref_positions).items()
        }

        coherent_transcripts: set[str] | None = None
        fully_coding = len(ref_positions) % 3 == 0
        for codon_offset in range(0, len(ref_positions), 3):
            codon = ref_positions[codon_offset : codon_offset + 3]
            concrete = [position for position in codon if position.pos >= 0]
            if len(codon) != 3 or not concrete:
                fully_coding = False
                break
            codon_start = concrete[0]
            codon_transcripts: set[str] | None = None
            for position_index, position in enumerate(concrete):
                features = _covering(windows[position.chrom].cds_on_strand, position.pos)
                if position_index == 0:
                    features = [
                        feature for feature in features if self._in_cds_frame([feature], codon_start.pos, strand)
                    ]
                if not features:
                    fully_coding = False
                    break
                feature_transcripts = {
                    feature.transcript_id for feature in features if feature.transcript_id is not None
                }
                if feature_transcripts:
                    codon_transcripts = (
                        feature_transcripts if codon_transcripts is None else codon_transcripts & feature_transcripts
                    )
                    if not codon_transcripts:
                        fully_coding = False
                        break
            if not fully_coding:
                break
            if codon_transcripts is not None:
                coherent_transcripts = (
                    codon_transcripts if coherent_transcripts is None else coherent_transcripts & codon_transcripts
                )
                if not coherent_transcripts:
                    fully_coding = False
                    break

        if fully_coding:
            return "CDS"
        non_cds: set[str] = set()
        for position in ref_positions:
            category = self.categorize_locus(position, strand, windows.get(position.chrom))
            if category != "CDS":
                non_cds.add(category)
        return collapse_priority(non_cds) if non_cds else "off-frame-CDS"


def collapse_priority(categories: Iterable[str]) -> str:
    """Return the highest-priority category present; raise ``KeyError`` on an unknown one."""
    return min(categories, key=lambda c: CATEGORY_RANK[c])  # fail loudly on an unknown category


def ordered_origins_json(categories: Collection[object]) -> str:
    """Serialise distinct origin categories as a JSON array in annotation-priority order.

    Consumers compare origin sets as strings, so the encoding must not depend on iteration order. An unrecognised
    category sorts last, then alphabetically. This is the single encoder for every published origin column, so that
    ``deliverables`` can compare the strings ``competition`` wrote without the two agreeing by coincidence.

    Parameters
    ----------
    categories : Collection[object]
        Distinct genomic categories. Typed loosely because callers read them out of pandas object columns.

    Returns
    -------
    str
        JSON array of the categories, most informative first.
    """
    ordered = sorted(categories, key=lambda value: (CATEGORY_RANK.get(value, _UNRANKED_CATEGORY), value))
    assert len(ordered) == len(set(categories)), "ordering must not drop a category"
    return json.dumps(ordered)
