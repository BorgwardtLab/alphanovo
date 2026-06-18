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
    "maps_ig",
    "maps_nonig",
]


def _best_locus(hits: list[Hit], gtf: GtfIndex) -> tuple[str, Hit, list[RefPos], bool, bool]:
    """Return (best category, hit, refpos) plus whether the peptide maps to any Ig / any non-Ig locus.

    ``maps_ig``/``maps_nonig`` are over *all* the peptide's target hits, so a caller can decide
    "uniquely BCR" = ``maps_ig and not maps_nonig`` after OR-ing across search units.
    """
    scored: list[tuple[str, Hit, list[RefPos]]] = []
    maps_ig = maps_nonig = False
    for h in hits:
        abs_start = h.orf.aa_offset + h.aa_start
        rp = h.orf.locus.resolve(abs_start, h.matched_len())
        first = rp[0]
        gstrand = h.orf.locus.extra.get("genomic_strand", h.orf.locus.strand)
        cat = gtf.categorize_locus(first, gstrand, h.orf.locus.track)
        if not first.is_inserted and first.pos >= 0 and gtf.is_ig(first.chrom, first.pos, gstrand):
            maps_ig = True
        else:
            maps_nonig = True
        scored.append((cat, h, rp))
    best_cat = collapse_priority(c for c, _, _ in scored)
    cat, h, rp = next(t for t in scored if t[0] == best_cat)
    return cat, h, rp, maps_ig, maps_nonig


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
        cat, h, rp, maps_ig, maps_nonig = _best_locus(target_hits, gtf)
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
                "maps_ig": maps_ig,
                "maps_nonig": maps_nonig,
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


def sankey_funnel(edges: list[tuple[str, str, float]], out_html: str, *, title: str = "") -> None:
    """Write a multi-stage Sankey from ``(source, target, count)`` edges (linear widths).

    Node order follows first appearance in ``edges`` (list them in funnel order: acquired ->
    QC gate -> search gate -> origins). Zero-count edges are dropped.
    """
    edges = [(s, t, c) for s, t, c in edges if c > 0]
    labels: list[str] = []
    idx: dict[str, int] = {}
    for s, t, _ in edges:
        for lab in (s, t):
            if lab not in idx:
                idx[lab] = len(labels)
                labels.append(lab)
    link = {
        "source": [idx[s] for s, _, _ in edges],
        "target": [idx[t] for _, t, _ in edges],
        "value": [int(c) for _, _, c in edges],
    }
    fig = go.Figure(go.Sankey(node={"label": labels}, link=link))
    if title:
        fig.update_layout(title_text=title)
    fig.write_html(out_html)


def spectrum_funnel_edges(
    psms: pd.DataFrame, prov: pd.DataFrame, raw_n: int, q_cutoff: float
) -> list[tuple[str, str, int]]:
    """Per-donor spectrum funnel: acquired -> QC gate -> search gate -> origin.

    ``raw_n`` is all acquired spectra; ``psms`` are the QC-passing (length-valid) spectra; ``prov``
    is the per-peptide provenance carrying ``Q``, ``category`` and ``bcr_unique``. Origins are the
    genomic categories with immunoglobulin pulled out as a dedicated ``BCR`` origin (a confident
    spectrum is ``BCR`` iff its peptide is Ig-exclusive). Counts are spectra (PSMs).
    """
    qc_pass = len(psms)
    ann = prov.set_index("peptide")
    seq = psms["Sequence"]
    mapped = seq.isin(ann.index)
    q = seq.map(ann["Q"]) if "Q" in ann.columns else pd.Series(float("nan"), index=seq.index)
    bu = seq.map(ann["bcr_unique"]).fillna(value=False) if "bcr_unique" in ann.columns else False
    catg = seq.map(ann["category"]) if "category" in ann.columns else seq
    conf = mapped & (q <= q_cutoff)
    edges: list[tuple[str, str, int]] = [
        ("acquired", "QC pass", qc_pass),
        ("acquired", "QC filtered", max(raw_n - qc_pass, 0)),
        ("QC pass", "search hit", int(conf.sum())),
        ("QC pass", "unmapped", int((~mapped).sum())),
        ("QC pass", "FDR filtered", int((mapped & ~conf).sum())),
    ]
    origin = catg.where(~bu, "BCR")
    edges.extend(("search hit", str(o), int(n)) for o, n in origin[conf].value_counts().items())
    return edges


def bcr_peptide_counts(psms: pd.DataFrame, prov: pd.DataFrame, q_cutoff: float) -> pd.DataFrame:
    """Confident BCR-unique peptides and their acquired-spectrum counts (for the cohort split).

    Written per donor so the cohort step can decide public (peptide in >=2 donors) vs private
    (single donor) and re-split the BCR spectra accordingly.
    """
    if "bcr_unique" not in prov.columns or len(prov) == 0:
        return pd.DataFrame(columns=["peptide", "n_spectra"])
    bcr = prov.loc[prov["bcr_unique"].fillna(value=False) & (prov["Q"] <= q_cutoff), "peptide"]
    counts = psms["Sequence"].value_counts()
    return pd.DataFrame({"peptide": bcr.to_numpy(), "n_spectra": [int(counts.get(p, 0)) for p in bcr]})


def cohort_funnel_edges(funnels: list[pd.DataFrame], bcr_tables: list[pd.DataFrame]) -> list[tuple[str, str, int]]:
    """Sum per-donor funnels and split the BCR origin into public/private spectra.

    A BCR-unique peptide is *public* if it is a confident BCR hit in >=2 donors, else *private*;
    each donor's spectra for that peptide flow to the matching node. Spectra are donor-private,
    so summing the non-BCR funnel edges across donors is exact.
    """
    summed = pd.concat(funnels, ignore_index=True).groupby(["source", "target"], sort=False)["count"].sum()
    edges = [(s, t, int(c)) for (s, t), c in summed.items() if not (s == "search hit" and t == "BCR")]
    tagged = [tab.assign(donor=i) for i, tab in enumerate(bcr_tables) if len(tab)]
    if tagged:
        allb = pd.concat(tagged, ignore_index=True)
        is_public = allb["peptide"].map(allb.groupby("peptide")["donor"].nunique()) >= 2
        private = int(allb.loc[~is_public, "n_spectra"].sum())
        public = int(allb.loc[is_public, "n_spectra"].sum())
        if private:
            edges.append(("search hit", "BCR private", private))
        if public:
            edges.append(("search hit", "BCR public", public))
    return edges
