"""Assign a genomic category to a locus from a GTF and collapse to top priority."""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from alphanovo.proteogenomics.coordinate_map import RefPos

CATEGORY_PRIORITY = ["CDS", "5'UTR", "3'UTR", "off-frame-CDS", "ncRNA", "intronic", "intergenic", "antisense", "fusion"]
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


@dataclass
class GtfIndex:
    genes: dict[str, list[_Feat]] = field(default_factory=dict)
    exons: dict[str, list[_Feat]] = field(default_factory=dict)
    cds: dict[str, list[_Feat]] = field(default_factory=dict)
    cds_by_tx: dict[str, list[_Feat]] = field(default_factory=dict)
    ig: dict[str, list[_Feat]] = field(default_factory=dict)  # immunoglobulin (IG_*) gene spans

    @classmethod
    def from_file(cls, path: str) -> GtfIndex:
        idx = cls()
        buckets = {"gene": idx.genes, "exon": idx.exons, "CDS": idx.cds}
        with open(path) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.rstrip("\n").split("\t")
                if len(f) < 9 or f[2] not in buckets:
                    continue
                bt = _BIOTYPE.search(f[8])
                biotype = bt.group(1) if bt else ""
                coding = biotype in _CODING
                frame = int(f[7]) if f[2] == "CDS" and f[7] in {"0", "1", "2"} else 0
                tid = _TXID.search(f[8])
                feat = _Feat(int(f[3]) - 1, int(f[4]), f[6], coding, frame, tid.group(1) if tid else None)
                buckets[f[2]].setdefault(f[0], []).append(feat)
                if f[2] == "gene" and biotype.startswith("IG_"):
                    idx.ig.setdefault(f[0], []).append(feat)
        for d in (idx.genes, idx.exons, idx.cds, idx.ig):
            for chrom in d:
                d[chrom].sort(key=lambda x: x.start)
        for chrom_cds in idx.cds.values():
            for c in chrom_cds:
                if c.transcript_id:
                    idx.cds_by_tx.setdefault(c.transcript_id, []).append(c)
        return idx

    @staticmethod
    def _overlaps(feats: list[_Feat], pos: int, strand: str | None) -> list[_Feat]:
        starts = [f.start for f in feats]
        i = bisect.bisect_right(starts, pos)
        hit = []
        for f in feats[:i][::-1]:
            if f.end <= pos:
                continue
            if strand is None or f.strand == strand:
                hit.append(f)
        return hit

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
        # genomic-category cascade: many early returns are clearer than nesting (cf. plasma_bcr).
        if pos < 0:
            return "intergenic"
        same_genes = self._overlaps(self.genes.get(chrom, []), pos, strand)
        if not same_genes:
            anti = self._overlaps(self.genes.get(chrom, []), pos, None)
            return "antisense" if anti else "intergenic"
        in_cds = self._overlaps(self.cds.get(chrom, []), pos, strand)
        if in_cds:
            if codon_start is not None and not self._in_cds_frame(in_cds, codon_start, strand):
                return "off-frame-CDS"
            return "CDS"
        in_exon = self._overlaps(self.exons.get(chrom, []), pos, strand)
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

    def is_ig(self, chrom: str, pos: int, strand: str) -> bool:
        """True if ``pos`` falls in an immunoglobulin (IG_*) gene on the same strand (BCR locus)."""
        if pos < 0:
            return False
        return bool(self._overlaps(self.ig.get(chrom, []), pos, strand))

    def categorize_locus(self, refpos: RefPos, strand: str, track: str) -> str:
        if track == "junction":
            return "fusion"
        if refpos.is_inserted or refpos.pos < 0:
            return "intergenic"
        # refpos is the peptide's first nucleotide, i.e. a codon start in the hit's frame
        return self.categorize(refpos.chrom, refpos.pos, strand, codon_start=refpos.pos)


def collapse_priority(categories: Iterable[str]) -> str:
    """Return the highest-priority category present; raise ``KeyError`` on an unknown one."""
    return min(categories, key=lambda c: _RANK[c])  # fail loudly on an unknown category
