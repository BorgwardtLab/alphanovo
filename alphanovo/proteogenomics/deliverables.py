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
    "pattern",
    "resolved_seq",
    "order_unverified",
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


def build_provenance_table(  # noqa: PLR0913
    hits_by_pattern: dict[str, list[Hit]],
    scores: dict[str, float],
    seqmap: dict[str, str],
    gtf: GtfIndex,
    ref: dict[str, str],
    donor: str,
) -> pd.DataFrame:
    """Per-locus provenance: one row per target hit, no best-category collapse (spec §6 + decision 6).

    ``maps_ig``/``maps_nonig`` are computed over all of a pattern's target hits and broadcast to
    every row of that pattern; ``bcr_unique`` is added later in ``parallel._merge`` after OR-ing
    flags across search units. ``seqmap`` maps the search ``pattern`` to the de novo ``Sequence``
    used as the ``peptide`` key.
    """
    rows = []
    for pat, hits in hits_by_pattern.items():
        target_hits = [h for h in hits if not h.orf.locus.is_decoy]
        if not target_hits:
            continue
        maps_ig = maps_nonig = False
        per_locus: list[dict] = []
        for h in target_hits:
            abs_start = h.orf.aa_offset + h.aa_start
            rp = h.orf.locus.resolve(abs_start, h.matched_len())
            first = rp[0]
            gstrand = h.orf.locus.extra.get("genomic_strand", h.orf.locus.strand)
            cat = gtf.categorize_locus(first, gstrand, h.orf.locus.track)
            if not first.is_inserted and first.pos >= 0 and gtf.is_ig(first.chrom, first.pos, gstrand):
                maps_ig = True
            else:
                maps_nonig = True
            matched_aa = h.orf.seq[h.aa_start : h.aa_start + h.matched_len()]
            variant_ids = sorted({r.variant_id for r in rp if r.variant_id})
            ref_chrom = first.chrom
            valid = [r.pos for r in rp if not r.is_inserted and r.pos >= 0 and r.chrom == ref_chrom]
            per_locus.append(
                {
                    "donor": donor,
                    "peptide": seqmap.get(pat, normalize_il(h.resolved_seq)),
                    "pattern": pat,
                    # I/L-canonical so this is a stable Q_realization join key consistent with parallel._reduce.
                    "resolved_seq": normalize_il(h.resolved_seq),
                    "order_unverified": h.order_unverified,
                    "length": len(h.resolved_seq),
                    "score": scores.get(pat, float("nan")),
                    "locus_type": h.orf.locus.track,
                    "chrom": first.chrom,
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
        for row in per_locus:
            row["maps_ig"] = maps_ig
            row["maps_nonig"] = maps_nonig
        rows.extend(per_locus)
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
    psms: pd.DataFrame, prov: pd.DataFrame, raw_n: int, q_cutoff: float, *, q_col: str = "Q_realization"
) -> list[tuple[str, str, int]]:
    """Per-donor spectrum funnel: acquired -> QC gate -> search gate -> origin.

    ``prov`` is the per-locus provenance (duplicate ``peptide`` rows allowed); it is collapsed to
    one row per de novo ``peptide`` here — best (min) ``q_col`` and top-priority ``category`` —
    before each QC-passing spectrum is joined on ``Sequence``. Counts are spectra (PSMs); a peptide
    with several loci is therefore counted once. ``q_col`` selects which FDR gate drives the funnel.
    """
    qc_pass = len(psms)
    if len(prov) and q_col not in prov.columns:
        raise KeyError(f"provenance is missing the FDR column {q_col!r}")
    per_pep = (
        prov.groupby("peptide").agg(
            Q=(q_col, "min"),
            category=("category", collapse_priority),
            bcr_unique=("bcr_unique", "any"),
        )
        if len(prov)
        else pd.DataFrame(columns=["Q", "category", "bcr_unique"])
    )
    seq = psms["Sequence"]
    mapped = seq.isin(per_pep.index)
    q = seq.map(per_pep["Q"]) if len(per_pep) else pd.Series(float("nan"), index=seq.index)
    bu = seq.isin(per_pep.index[per_pep["bcr_unique"]]) if len(per_pep) else pd.Series(data=False, index=seq.index)
    catg = seq.map(per_pep["category"]) if len(per_pep) else seq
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


def bcr_peptide_counts(
    psms: pd.DataFrame, prov: pd.DataFrame, q_cutoff: float, *, q_col: str = "Q_realization"
) -> pd.DataFrame:
    """Confident BCR-unique de novo peptides and their acquired-spectrum counts.

    Written per donor so the cohort step can decide public (peptide in >=2 donors) vs
    private (single donor) and re-split the BCR spectra accordingly.
    """
    if "bcr_unique" not in prov.columns or len(prov) == 0:
        return pd.DataFrame(columns=["peptide", "n_spectra"])
    per_pep = prov.groupby("peptide").agg(bcr_unique=("bcr_unique", "any"), Q=(q_col, "min"))
    bcr = per_pep.index[per_pep["bcr_unique"].fillna(value=False) & (per_pep["Q"] <= q_cutoff)]
    counts = psms["Sequence"].value_counts()
    return pd.DataFrame({"peptide": list(bcr), "n_spectra": [int(counts.get(p, 0)) for p in bcr]})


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
