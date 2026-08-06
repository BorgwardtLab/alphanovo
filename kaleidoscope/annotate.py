"""Assign a genomic category to a locus from a GTF and collapse to top priority."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import pairwise

from kaleidoscope.coordinate_map import RefPos

CATEGORY_PRIORITY = ["CDS", "IG", "5'UTR", "3'UTR", "off-frame-CDS", "ncRNA", "intronic", "intergenic", "antisense"]
_RANK = {c: i for i, c in enumerate(CATEGORY_PRIORITY)}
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
    """Balanced start-ordered interval tree augmented with subtree maximum ends.

    The tree is implicit: a node is the midpoint of an index range, never a value range, so both
    halves are always within one element of each other and the depth is ceil(log2(N + 1)) for any
    input. That is 18 for the ~180k features on chr1 and 30 at a billion, against CPython's
    1000-frame limit. The recursion below is therefore bounded without an explicit worklist, and no
    adversarial GTF can degenerate it.
    """

    features: list[_Feat]
    max_end: list[int]

    @classmethod
    def build(cls, features: list[_Feat]) -> "_IntervalTree":
        # `_collect_overlaps` prunes on `feature.start > pos` and then searches only the left
        # half. That is sound only when starts ascend, because it assumes every index at or after
        # `mid` also starts past `pos`. GtfIndex.from_file sorts before building.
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
        # Reverse in-order traversal preserves the established reverse-start order,
        # including the reverse input order of duplicate starts.
        self._collect_overlaps(mid + 1, hi, pos, hits)
        if feature.end > pos:
            hits.append(feature)
        self._collect_overlaps(lo, mid, pos, hits)


@dataclass(slots=True)
class _PointIntervalIndex:
    all_features: _IntervalTree
    by_strand: dict[str, _IntervalTree]

    @classmethod
    def build(cls, features: list[_Feat]) -> "_PointIntervalIndex":
        strand_features = {
            strand: [feature for feature in features if feature.strand == strand] for strand in ("+", "-")
        }
        return cls(
            all_features=_IntervalTree.build(features),
            by_strand={
                strand: _IntervalTree.build(selected) for strand, selected in strand_features.items() if selected
            },
        )

    def overlaps(self, pos: int, strand: str | None) -> list[_Feat]:
        tree = self.all_features if strand is None else self.by_strand.get(strand)
        return tree.overlaps(pos) if tree is not None else []


def _build_indexes(features_by_chromosome: dict[str, list[_Feat]]) -> dict[str, _PointIntervalIndex]:
    return {chromosome: _PointIntervalIndex.build(features) for chromosome, features in features_by_chromosome.items()}


@dataclass
class GtfIndex:
    genes: dict[str, list[_Feat]] = field(default_factory=dict)
    exons: dict[str, list[_Feat]] = field(default_factory=dict)
    cds: dict[str, list[_Feat]] = field(default_factory=dict)
    cds_by_tx: dict[str, list[_Feat]] = field(default_factory=dict)
    _gene_indexes: dict[str, _PointIntervalIndex] = field(default_factory=dict, init=False, repr=False, compare=False)
    _exon_indexes: dict[str, _PointIntervalIndex] = field(default_factory=dict, init=False, repr=False, compare=False)
    _cds_indexes: dict[str, _PointIntervalIndex] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._rebuild_indexes()

    def _rebuild_indexes(self) -> None:
        self._gene_indexes = _build_indexes(self.genes)
        self._exon_indexes = _build_indexes(self.exons)
        self._cds_indexes = _build_indexes(self.cds)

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
    def _overlaps(index: _PointIntervalIndex | None, pos: int, strand: str | None) -> list[_Feat]:
        return index.overlaps(pos, strand) if index is not None else []

    @staticmethod
    def _in_cds_frame(cds_feats: list[_Feat], codon_start: int, strand: str) -> bool:
        # Ensembl-110 GTF "frame" f = offset (bases into the feature, 5'->3') of the first
        # codon boundary. Confirmed against the real GTF via phase-chaining on 4 transcripts:
        # frame == (3 - (preceding_CDS_len % 3)) % 3 holds exactly, so the formula below is
        # used directly (NOT (3 - f) % 3). Residual approximation: a non-3-multiple indel
        # between the feature start and the hit shifts the personalized reading frame vs the
        # genomic distance used here (rare). Used only to keep off-frame hits out of the FDR
        # CDS anchor, so exact-boundary precision is second order.
        for c in cds_feats:
            offset = codon_start - c.start - c.frame if strand == "+" else c.end - 1 - codon_start - c.frame
            if offset % 3 == 0:
                return True
        return False

    def categorize(self, chrom: str, pos: int, strand: str, *, codon_start: int | None = None) -> str:  # noqa: PLR0911
        # Early returns keep the genomic-category priority cascade explicit.
        if pos < 0:
            return "intergenic"
        same_genes = self._overlaps(self._gene_indexes.get(chrom), pos, strand)
        if not same_genes:
            anti = self._overlaps(self._gene_indexes.get(chrom), pos, None)
            return "antisense" if anti else "intergenic"
        in_cds = self._overlaps(self._cds_indexes.get(chrom), pos, strand)
        if in_cds:
            if codon_start is not None and not self._in_cds_frame(in_cds, codon_start, strand):
                return "off-frame-CDS"
            return "CDS"
        in_exon = self._overlaps(self._exon_indexes.get(chrom), pos, strand)
        if in_exon:
            if not any(g.coding for g in same_genes):
                return "ncRNA"
            return self._utr_category(chrom, pos, strand, in_exon, same_genes)
        return "intronic"

    def _utr_category(self, chrom: str, pos: int, strand: str, exon_hits: list[_Feat], same_genes: list[_Feat]) -> str:
        """Decide 5'/3'UTR against the containing transcript's CDS extent (plan P1 fix #6).

        Iterates the exons overlapping ``pos`` and uses the CDS extent of the first coding
        transcript among them, so a non-coding or nested gene's CDS cannot mislabel the locus.
        Falls back to the tightest *coding* gene's CDS span only when features carry no
        ``transcript_id`` (minimal GTFs).
        """
        for ex in exon_hits:
            tcds = self.cds_by_tx.get(ex.transcript_id) if ex.transcript_id else None
            if not tcds:
                continue
            if pos < min(c.start for c in tcds):
                return "5'UTR" if strand == "+" else "3'UTR"
            if pos >= max(c.end for c in tcds):
                return "3'UTR" if strand == "+" else "5'UTR"
        coding_genes = [g for g in same_genes if g.coding]
        if coding_genes:
            gene = min(coding_genes, key=lambda g: g.end - g.start)
            gene_cds = [c for c in self.cds.get(chrom, []) if c.strand == strand and gene.start <= c.start < gene.end]
            if gene_cds:
                if pos < min(c.start for c in gene_cds):
                    return "5'UTR" if strand == "+" else "3'UTR"
                if pos >= max(c.end for c in gene_cds):
                    return "3'UTR" if strand == "+" else "5'UTR"
        return "3'UTR" if strand == "+" else "5'UTR"

    def categorize_locus(self, refpos: RefPos, strand: str) -> str:
        if refpos.pos < 0:
            return "intergenic"
        # Insertions use their reference event position, so a peptide beginning in
        # inserted sequence retains the surrounding genomic annotation.
        return self.categorize(refpos.chrom, refpos.pos, strand, codon_start=refpos.pos)

    def categorize_path(self, ref_positions: list[RefPos], strand: str) -> str:  # noqa: C901, PLR0912
        """Categorize a complete translated peptide path conservatively.

        A path is ``CDS`` only when every translated codon is covered in frame
        by one coherent annotated transcript. Boundary-spanning and incoherent
        paths fall back to the highest-priority non-CDS category present.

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
                features = self._overlaps(self._cds_indexes.get(position.chrom), position.pos, strand)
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
            category = self.categorize_locus(position, strand)
            if category != "CDS":
                non_cds.add(category)
        return collapse_priority(non_cds) if non_cds else "off-frame-CDS"


def collapse_priority(categories: Iterable[str]) -> str:
    """Return the highest-priority category present; raise ``KeyError`` on an unknown one."""
    return min(categories, key=lambda c: _RANK[c])  # fail loudly on an unknown category
