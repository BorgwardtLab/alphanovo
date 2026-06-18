"""Assemble per-peptide provenance, category summaries, and a Sankey figure."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go

from alphanovo.proteogenomics.annotate import GtfIndex, collapse_priority
from alphanovo.proteogenomics.coordinate_map import RefPos
from alphanovo.proteogenomics.search import Hit, normalize_il
from alphanovo.proteogenomics.translate import CODON_TABLE

_COMP = str.maketrans("ACGTN", "TGCAN")

PROVENANCE_COLUMNS = [
    "donor",
    "peptide",
    "length",
    "score",
    "locus_type",
    "chrom",
    "start",
    "end",
    "strand",
    "frame",
    "category",
    "variant_ids",
    "sv_id",
    "variant_supported",
]


def _best_locus(hits: list[Hit], gtf: GtfIndex) -> tuple[str, Hit, list[RefPos]]:
    scored: list[tuple[str, Hit, list[RefPos]]] = []
    for h in hits:
        abs_start = h.orf.aa_offset + h.aa_start
        rp = h.orf.locus.resolve(abs_start, h.matched_len())
        first = rp[0]
        gstrand = h.orf.locus.extra.get("genomic_strand", h.orf.locus.strand)
        cat = gtf.categorize_locus(first, gstrand, h.orf.locus.track)
        scored.append((cat, h, rp))
    best_cat = collapse_priority(c for c, _, _ in scored)
    return next(t for t in scored if t[0] == best_cat)


def best_category(hits: list[Hit], gtf: GtfIndex) -> str:
    """Top-priority genomic category over a list of hits (works for target or decoy loci).

    Used by the FDR input builder to label decoy-only peptides with a category so the
    target-decoy competition (including the CDS-decoy subtraction) has decoy rows.
    """
    cats: list[str] = []
    for h in hits:
        abs_start = h.orf.aa_offset + h.aa_start
        first = h.orf.locus.resolve(abs_start, h.matched_len())[0]
        gstrand = h.orf.locus.extra.get("genomic_strand", h.orf.locus.strand)
        cats.append(gtf.categorize_locus(first, gstrand, h.orf.locus.track))
    return collapse_priority(cats)


def _variant_supported(matched_aa: str, rp: list[RefPos], ref: dict[str, str], gstrand: str, track: str) -> bool:
    """Spec §6: True iff the personalized translation differs from the reference here.

    Compares the reference-allele translation over these codons to the matched **personalized**
    ORF residues (``matched_aa``), both I/L-normalized — so an isobaric reading of a reference
    residue is not counted as variant-supported, only a genuine personalized != reference change.
    Junctions and any inserted/frameshift base (no reference codon) are variant-supported by
    construction. ``rp`` is in 5'->3' read order, so a minus strand needs the bases complemented.
    """
    if track == "junction":
        return True
    bases: list[str] = []
    for r in rp:
        if r.is_inserted or r.pos < 0:
            return True
        bases.append(ref[r.chrom][r.pos])
    nt = "".join(bases)
    if gstrand == "-":
        nt = nt.translate(_COMP)
    ref_aa = "".join(CODON_TABLE.get(nt[i : i + 3], "X") for i in range(0, len(nt) - len(nt) % 3, 3))
    return normalize_il(ref_aa) != normalize_il(matched_aa)


def build_provenance_table(
    hits_by_peptide: dict[str, list[Hit]],
    scores: dict[str, float],
    gtf: GtfIndex,
    ref: dict[str, str],
    donor: str,
) -> pd.DataFrame:
    """Build the §6 per-peptide provenance table (one row per peptide, top-priority locus)."""
    rows = []
    for pep, hits in hits_by_peptide.items():
        target_hits = [h for h in hits if not h.orf.locus.is_decoy]
        if not target_hits:
            continue
        cat, h, rp = _best_locus(target_hits, gtf)
        matched_aa = h.orf.seq[h.aa_start : h.aa_start + h.matched_len()]
        variant_ids = sorted({r.variant_id for r in rp if r.variant_id})
        gstrand = h.orf.locus.extra.get("genomic_strand", h.orf.locus.strand)
        # For a cross-chromosome BND fusion, rp mixes coordinates from two chromosomes; restrict
        # start/end to the reported chrom (rp[0].chrom) so they form a real genomic interval.
        ref_chrom = rp[0].chrom
        valid = [r.pos for r in rp if not r.is_inserted and r.pos >= 0 and r.chrom == ref_chrom]
        rows.append(
            {
                "donor": donor,
                "peptide": pep,
                "length": len(pep),
                "score": scores.get(pep, float("nan")),
                "locus_type": h.orf.locus.track,
                "chrom": rp[0].chrom,
                "start": min(valid) if valid else -1,
                "end": max(valid) if valid else -1,
                "strand": gstrand,
                "frame": h.orf.locus.frame,
                "category": cat,
                "variant_ids": ";".join(variant_ids),
                "sv_id": h.orf.locus.extra.get("sv_id", ""),
                "variant_supported": _variant_supported(matched_aa, rp, ref, gstrand, h.orf.locus.track),
            }
        )
    # keep the schema even with zero mapped peptides so downstream column access never KeyErrors
    return pd.DataFrame(rows, columns=PROVENANCE_COLUMNS)


def category_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Count peptides per ``category`` x ``variant_supported``."""
    return table.groupby(["category", "variant_supported"]).size().reset_index(name="count")


def sankey(table: pd.DataFrame, out_html: str) -> None:
    """Write a standalone Sankey HTML with link width proportional to sqrt(peptides)."""
    summ = category_summary(table)
    labels = ["all", *sorted(summ["category"].unique())]
    idx = {lab: i for i, lab in enumerate(labels)}
    src, dst, val = [], [], []
    for cat, grp in summ.groupby("category"):
        src.append(idx["all"])
        dst.append(idx[cat])
        val.append(math.sqrt(int(grp["count"].sum())))
    fig = go.Figure(go.Sankey(node={"label": labels}, link={"source": src, "target": dst, "value": val}))
    fig.write_html(out_html)
