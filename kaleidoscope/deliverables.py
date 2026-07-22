"""Assemble per-peptide provenance, category summaries, and a Sankey figure."""

from __future__ import annotations

import pandas as pd
import plotly.colors as pcolors
import plotly.graph_objects as go

from kaleidoscope.annotate import GtfIndex, collapse_priority
from kaleidoscope.coordinate_map import RefPos
from kaleidoscope.search import Hit, normalize_il
from kaleidoscope.translate import translate_frame

# Fixed colors keep the IG sharing fork distinct from the green CDS origin regardless of node ordering;
# other nodes draw from _NODE_PALETTE by index.
_NODE_COLOR_OVERRIDE = {"shared peptides": "#1f77b4", "sample-exclusive peptides": "#ff7f0e"}

# Distinct node colors, deduped and order-preserving so the default Plotly colorway no longer wraps
# (which made unrelated nodes share the same green). First entries match the prior default. Greys
# (read as disabled) and override colors are excluded from the rotating palette.
_NODE_PALETTE = [
    c
    for c in dict.fromkeys(
        pcolors.qualitative.Plotly + pcolors.qualitative.D3 + pcolors.qualitative.G10 + pcolors.qualitative.T10
    )
    if c.upper() not in {"#7F7F7F", "#999999", "#BAB0AC"}
    and c.lower() not in {v.lower() for v in _NODE_COLOR_OVERRIDE.values()}
]

# Spell-out display names for terse origin categories shown on the Sankey (data values are unchanged).
_LABEL_DISPLAY = {"CDS": "CDS (coding sequence)"}

_COMP = str.maketrans("ACGTN", "TGCAN")

PROVENANCE_COLUMNS = [
    "sample",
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
    "variant_supported",
    "maps_ig",
    "maps_nonig",
]


def _variant_supported(matched_aa: str, rp: list[RefPos], ref: dict[str, str], gstrand: str) -> bool:
    """Spec §6: True iff the personalized translation differs from the reference here.

    Compares the reference-allele translation over these codons to the matched **personalized**
    ORF residues (``matched_aa``), both I/L-normalized — so an isobaric reading of a reference
    residue is not counted as variant-supported, only a genuine personalized != reference change.
    Any inserted or frameshift base without a reference codon is variant-supported. ``rp`` is in
    5'->3' read order, so a minus strand needs the bases complemented.
    """
    bases: list[str] = []
    for r in rp:
        if r.is_inserted or r.pos < 0:
            return True
        bases.append(ref[r.chrom][r.pos])
    nt = "".join(bases)
    if gstrand == "-":
        nt = nt.translate(_COMP)
    ref_aa = translate_frame(nt, 0)
    return normalize_il(ref_aa) != normalize_il(matched_aa)


def build_provenance_table(  # noqa: PLR0913
    hits_by_pattern: dict[str, list[Hit]],
    scores: dict[str, float],
    seqmap: dict[str, str],
    gtf: GtfIndex,
    ref: dict[str, str],
    sample: str,
) -> pd.DataFrame:
    """Per-locus provenance: one row per target hit, no best-category collapse (spec §6 + decision 6).

    ``maps_ig``/``maps_nonig`` are computed over all of a pattern's target hits and broadcast to
    every row of that pattern; ``ig_exclusive`` is added later in ``parallel._merge`` after OR-ing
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
            rp = h.orf.locus.resolve(abs_start, h.match_len)
            first = rp[0]
            gstrand = h.orf.locus.genomic_strand or h.orf.locus.strand
            cat = gtf.categorize_locus(first, gstrand)
            if not first.is_inserted and first.pos >= 0 and gtf.is_ig(first.chrom, first.pos, gstrand):
                maps_ig = True
            else:
                maps_nonig = True
            matched_aa = h.orf.seq[h.aa_start : h.aa_start + h.match_len]
            variant_ids = sorted({r.variant_id for r in rp if r.variant_id})
            ref_chrom = first.chrom
            valid = [r.pos for r in rp if not r.is_inserted and r.pos >= 0 and r.chrom == ref_chrom]
            per_locus.append(
                {
                    "sample": sample,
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
                    "variant_supported": _variant_supported(matched_aa, rp, ref, gstrand),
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
    """Count provenance rows (per locus) per category x ``variant_supported``."""
    return table.groupby(["category", "variant_supported"]).size().reset_index(name="count")


def _longest_path_depths(n: int, children: dict[int, list[int]], indeg: list[int]) -> list[int]:
    """Longest-path (Kahn topological) depth per node, so a terminal branch keeps its own stage x."""
    depth = [0] * n
    pending = indeg[:]
    queue = [i for i in range(n) if pending[i] == 0]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in children.get(u, []):
            depth[v] = max(depth[v], depth[u] + 1)
            pending[v] -= 1
            if pending[v] == 0:
                queue.append(v)
    return depth


def _node_label_text(
    edges: list[tuple[str, str, float]], labels: list[str], idx: dict[str, int], value: list[float]
) -> list[str]:
    """Per-node ``"name  count"`` labels. A forked parent (source of a public/personal edge) uses its
    bare name so its label fits the gap to its tucked children (the children carry the category name);
    every other node gets the :data:`_LABEL_DISPLAY` spell-out."""
    fork_parents = {idx[s] for s, t, _ in edges if t.endswith((" public", " personal"))}
    return [
        f"{labels[i] if i in fork_parents else _LABEL_DISPLAY.get(labels[i], labels[i])}  {int(value[i]):,}"
        for i in range(len(labels))
    ]


def _funnel_layout(
    edges: list[tuple[str, str, float]], labels: list[str], idx: dict[str, int]
) -> tuple[list[float], list[float], list[str]]:
    """Node ``(x, y, label-with-count)`` for a funnel DAG.

    ``x`` is pinned to the funnel stage (longest-path depth from a source) so a terminal
    branch such as ``length filtered`` stops at its own stage instead of being snapped to the
    right edge; ``y`` stacks each stage column by node value; the label carries the count.
    """
    n = len(labels)
    incoming = [0.0] * n
    outgoing = [0.0] * n
    children: dict[int, list[int]] = {}
    indeg = [0] * n
    for s, t, c in edges:
        si, ti = idx[s], idx[t]
        outgoing[si] += c
        incoming[ti] += c
        children.setdefault(si, []).append(ti)
        indeg[ti] += 1
    value = [incoming[i] if incoming[i] > 0 else outgoing[i] for i in range(n)]

    depth = _longest_path_depths(n, children, indeg)
    max_depth = max(depth) or 1

    columns: dict[int, list[int]] = {}
    for i in range(n):
        columns.setdefault(depth[i], []).append(i)

    parents: dict[int, list[int]] = {}
    for s, t, _ in edges:
        parents.setdefault(idx[t], []).append(idx[s])
    # The origin fan-out node. Pin it by label ("accepted" feeds the origin categories) rather than by
    # max out-degree: pass-through stages can otherwise tie or beat "accepted" when a sample has
    # at most two origin categories, which would misplace the origin column.
    # Falls back to maximum out-degree if there is no "accepted" node.
    out_degree = [len(children.get(i, [])) for i in range(n)]
    hub = idx["accepted"] if "accepted" in idx else (max(range(n), key=lambda i: out_degree[i]) if n else 0)

    pad = 0.04
    xs = [0.0] * n
    ys = [0.0] * n
    col_scale: dict[int, float] = {}
    for d in sorted(columns):
        nodes = columns[d]
        total = sum(value[i] for i in nodes) or 1.0
        avail = max(1.0 - pad * (len(nodes) + 1), 0.1)
        col_scale[d] = avail / total
        node_parents = {p for i in nodes for p in parents.get(i, [])}
        # A terminal sub-level (origin -> public/personal or IG -> shared/sample-exclusive peptides)
        # hangs off origin nodes rather than the fan-out hub. Draw each fork at its parent
        # column's value scale and tuck it just right of, and vertically centered on, ITS OWN parent,
        # so every fork reads as a compact branch instead of long diagonals to the far edge.
        is_sub = d == max_depth and d >= 2 and node_parents and hub not in node_parents
        if is_sub:
            scale = col_scale.get(d - 1, avail / total)
            by_parent: dict[int, list[int]] = {}
            for i in nodes:
                ps = parents.get(i, [])
                by_parent.setdefault(ps[0] if ps else -1, []).append(i)
            for p, kids in by_parent.items():
                px = xs[p] if p >= 0 else d / max_depth
                py = ys[p] if p >= 0 else 0.5
                # gap fraction toward the right edge: enough that the parent's left-anchored label
                # clears the child column (a dominant child sits at ~the parent's y).
                x_col = px + (1.0 - px) * 0.65
                bands = {i: value[i] * scale for i in kids}
                cursor = py - (sum(bands.values()) + pad * (len(kids) - 1)) / 2
                for i in kids:
                    xs[i] = min(0.985, max(0.015, x_col))
                    ys[i] = min(0.985, max(0.015, cursor + bands[i] / 2))
                    cursor += bands[i] + pad
        else:
            cursor = pad
            for i in nodes:
                band = avail * (value[i] / total)
                xs[i] = min(0.985, max(0.015, d / max_depth))
                ys[i] = min(0.985, max(0.015, cursor + band / 2))
                cursor += band + pad
    return xs, ys, _node_label_text(edges, labels, idx, value)


def sankey_figure(
    edges: list[tuple[str, str, float]],
    *,
    title: str = "",
    font_size: int = 12,
    width: int | None = None,
    height: int | None = None,
) -> go.Figure:
    """Funnel Sankey from ``(source, target, count)`` edges (linear widths).

    Node x is pinned to the funnel stage so terminal branches stop where they end. Labels are
    drawn as right-anchored annotations rather than Plotly's built-in node labels so every count
    sits to the *right* of its box consistently — Plotly otherwise flips the rightmost column's
    labels to the left and leaves the rest on the right. ``arrangement="fixed"`` keeps the node
    y from ``_funnel_layout`` so the annotations line up. Node order follows first appearance;
    zero-count edges are dropped.

    Tunables are keyword-only: ``font_size`` controls count-label text size, while
    ``width``/``height`` set the figure size in pixels. Widening increases horizontal
    spacing between stages; increasing height spreads nodes vertically. ``None`` keeps
    the corresponding dimension responsive.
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
    xs, ys, text = _funnel_layout(edges, labels, idx)
    node_color = [_NODE_COLOR_OVERRIDE.get(lab, _NODE_PALETTE[i % len(_NODE_PALETTE)]) for i, lab in enumerate(labels)]
    fig = go.Figure(
        go.Sankey(
            arrangement="fixed",
            node={
                "label": [""] * len(labels),
                "x": xs,
                "y": ys,
                "pad": 16,
                "thickness": 16,
                "color": node_color,
            },
            link=link,
        )
    )
    for i, lab in enumerate(text):
        # paper y is bottom-up, Sankey node y is top-down -> flip; xshift clears the box right edge.
        fig.add_annotation(
            x=xs[i],
            y=1 - ys[i],
            xref="paper",
            yref="paper",
            text=lab,
            showarrow=False,
            xanchor="left",
            yanchor="middle",
            xshift=12,
            font={"size": font_size},
        )
    # Reserve space for right-anchored labels, scaling with the configured font size.
    layout: dict = {"margin": {"l": 30, "r": round(150 * font_size / 12), "t": 60, "b": 25}}
    if width is not None:
        layout["width"] = width
    if height is not None:
        layout["height"] = height
    fig.update_layout(**layout)
    if title:
        fig.update_layout(title_text=title)
    return fig


def _per_peptide(prov: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-locus provenance to one row per de novo ``peptide``.

    Columns: ``Q`` (min over loci), ``category`` (top-priority), ``ig_exclusive`` (any), and two
    "differs from the canonical genome at the DNA level" flags over the peptide's realizations, each
    based on whether a realization overlaps a called small variant in ``variant_ids`` from the
    sample's VCF:

    - ``personal_strict`` — True iff *every* realization carries a variant (the peptide has no
      variant-free/canonical mapping; it cannot be produced from the reference). Drives the Sankey fork.
    - ``personal_inclusive`` — True iff *at least one* realization carries a variant (the peptide can
      arise from a variant locus, even if it also maps canonically elsewhere).

    Shared by the funnel and the category split so the two cannot disagree.
    """
    if len(prov) == 0:
        return pd.DataFrame(columns=["Q", "category", "ig_exclusive", "personal_strict", "personal_inclusive"])
    has_variant = prov["variant_ids"].astype(str).ne("")
    return (
        prov.assign(_has_variant=has_variant)
        .groupby("peptide")
        .agg(
            Q=("Q_realization", "min"),
            category=("category", collapse_priority),
            ig_exclusive=("ig_exclusive", "any"),
            personal_strict=("_has_variant", "all"),
            personal_inclusive=("_has_variant", "any"),
        )
    )


PEPTIDE_CANDIDATE_COLUMNS = [
    "peptide",
    "n_spectra",
    "max_score",
    "mapped",
    "accepted",
    "min_q_realization",
    "ig_exclusive",
]


def peptide_candidates(psms: pd.DataFrame, prov: pd.DataFrame) -> pd.DataFrame:
    """Build the stable peptide-level handoff table for downstream database searches.

    Every length-valid normalized prediction is retained, including peptides with no genomic match.
    Genomic mapping, acceptance, and IG-exclusivity are annotations only; downstream repertoire or
    other custom-database searches can apply their own target-decoy model without altering this one.

    Parameters
    ----------
    psms : pandas.DataFrame
        PSM-level predictions with ``Sequence`` and ``Score`` columns.
    prov : pandas.DataFrame
        Per-locus provenance after genomic FDR and acceptance have been assigned.

    Returns
    -------
    pandas.DataFrame
        One row per normalized peptide with spectrum count, maximum score, and genomic status.
    """
    candidates = (
        psms.groupby("Sequence", sort=False)
        .agg(n_spectra=("Sequence", "size"), max_score=("Score", "max"))
        .rename_axis("peptide")
        .reset_index()
    )
    if candidates.empty:
        return pd.DataFrame(columns=PEPTIDE_CANDIDATE_COLUMNS)

    status = prov.groupby("peptide").agg(
        min_q_realization=("Q_realization", "min"),
        accepted=("accepted", "any"),
        ig_exclusive=("ig_exclusive", "any"),
    )
    candidates["mapped"] = candidates["peptide"].isin(status.index)
    candidates = candidates.join(status, on="peptide")
    candidates["accepted"] = candidates["accepted"].astype("boolean").fillna(value=False)
    candidates["ig_exclusive"] = candidates["ig_exclusive"].astype("boolean").fillna(value=False)
    return candidates[PEPTIDE_CANDIDATE_COLUMNS]


def spectrum_funnel_edges(  # noqa: PLR0913
    psms: pd.DataFrame,
    prov: pd.DataFrame,
    raw_n: int,
    q_cutoff: float,
    min_len: int,
    max_len: int,
    *,
    min_score: float = 0.0,
) -> list[tuple[str, str, int]]:
    """Per-sample spectrum funnel: acquired -> length -> [score] -> map -> FDR -> origin.

    The length-pass node splits into ``mapped`` (the de novo pattern matched a personalized
    genome or transcript locus) and ``unmapped``. Mapped spectra then split directly into
    ``accepted`` (``Q_realization`` <= cutoff) and ``FDR filtered``; accepted spectra flow
    on to their genomic origins.

    The length gate keeps only predictions whose de novo ``Sequence`` length is within the
    ``[min_len, max_len]`` window applied in ``load_psms``; it is not a de novo quality filter — de novo
    confidence is gated by the separate ``score`` gate shown right after it (see below).
    ``min_len``/``max_len`` are shown in the length-pass node label so the cutoff is visible on the
    Sankey and carried into ``funnel.csv`` (and thus the cohort Sankey).

    The **score** gate (``min_score > 0``) is a QC step shown right after the length gate: the length-pass
    node splits into ``score pass (>=min_score)`` and ``low score (<min_score)``, and only score-passing
    spectra flow on to map/FDR. It does **not** threshold the FDR or its decoy null — the null and
    ``Q_realization`` is computed upstream over *all* peptides (full null); this gate only restricts
    the displayed downstream flow and accepted set (Q <= cutoff AND ``Score`` >= ``min_score``).
    With ``min_score == 0`` the gate is omitted (behaviour unchanged).
    ``prov`` is the per-locus provenance (duplicate ``peptide`` rows allowed); it is collapsed to
    one row per de novo ``peptide`` here — best (minimum) ``Q_realization`` and top-priority
    ``category`` — before each length-passing spectrum is joined on ``Sequence``. Counts are
    spectra (PSMs), so a peptide with several loci is counted once.
    """
    length_pass = len(psms)
    len_pass = f"length pass ({min_len}-{max_len} aa)"
    if len(prov) and "Q_realization" not in prov.columns:
        raise KeyError("provenance is missing the FDR column 'Q_realization'")
    per_pep = _per_peptide(prov)
    seq = psms["Sequence"]
    mapped_raw = seq.isin(per_pep.index)
    q = seq.map(per_pep["Q"]) if len(per_pep) else pd.Series(float("nan"), index=seq.index)
    is_ig_exclusive = (
        seq.isin(per_pep.index[per_pep["ig_exclusive"]]) if len(per_pep) else pd.Series(data=False, index=seq.index)
    )
    catg = seq.map(per_pep["category"]) if len(per_pep) else seq
    # the Sankey fork uses the strict definition; the category_split table reports both strict and inclusive.
    personal = seq.map(per_pep["personal_strict"]) if len(per_pep) else pd.Series(data=False, index=seq.index)
    # score gate (QC, shown alongside length): low-confidence spectra drop out up front. This does NOT
    # threshold the FDR/decoy null — the null and Q are computed upstream over *all* peptides (full null);
    # the gate only restricts the displayed downstream flow and the accepted set to score-passing spectra.
    score_ok = psms["Score"] >= min_score if min_score > 0 else pd.Series(data=True, index=seq.index)
    mapped = mapped_raw & score_ok
    q_ok = q <= q_cutoff
    accepted = mapped & q_ok
    edges: list[tuple[str, str, int]] = [
        ("acquired", len_pass, length_pass),
        ("acquired", "length filtered", max(raw_n - length_pass, 0)),
    ]
    map_src = len_pass
    if min_score > 0:
        score_node = f"score pass (>={min_score:g})"
        edges.append((len_pass, score_node, int(score_ok.sum())))
        edges.append((len_pass, f"low score (<{min_score:g})", int((~score_ok).sum())))
        map_src = score_node
    edges += [
        (map_src, "mapped", int(mapped.sum())),
        (map_src, "unmapped", int((score_ok & ~mapped_raw).sum())),
        ("mapped", "accepted", int(accepted.sum())),
        ("mapped", "FDR filtered", int((mapped & ~q_ok).sum())),
    ]
    origin = catg.where(~is_ig_exclusive, "IG")
    edges.extend(("accepted", str(label), int(count)) for label, count in origin[accepted].value_counts().items())
    # Non-IG origins fan out one more level into public (canonical genome) vs personal (differs from
    # canonical at the DNA level). Both edges are emitted, even when one class is zero, so per-sample
    # funnels remain fully partitioned and summable. Redundant single-class forks are collapsed only
    # for display. IG instead gets a cohort-level shared/sample-exclusive peptide split.
    # Accepted spectra are all mapped, so personal is defined (no NaN) for this subset.
    selected = pd.DataFrame({"origin": origin[accepted], "personal": personal[accepted].astype(bool)})
    non_ig = selected[selected["origin"] != "IG"]
    for cat, sub in non_ig.groupby("origin"):
        n_personal = int(sub["personal"].sum())
        edges.append((str(cat), f"{cat} public", int(len(sub) - n_personal)))
        edges.append((str(cat), f"{cat} personal", n_personal))
    return edges


def collapse_single_class_forks(edges: list[tuple[str, str, int]]) -> list[tuple[str, str, int]]:
    """Drop the public/personal fork of any category with <2 non-zero classes so it renders as a single
    leaf instead of a redundant duplicate node.

    Display-only: the input edges stay fully partitioned and conserved. The IG
    shared/sample-exclusive fork is left untouched.
    """
    kids: dict[str, list[tuple[str, int]]] = {}
    for s, t, c in edges:
        if t.endswith((" public", " personal")):
            kids.setdefault(s, []).append((t, c))
    drop = {(cat, t) for cat, ks in kids.items() if sum(c > 0 for _, c in ks) < 2 for t, _ in ks}
    return [(s, t, c) for s, t, c in edges if (s, t) not in drop]


def ig_peptide_counts(
    psms: pd.DataFrame, prov: pd.DataFrame, q_cutoff: float, *, min_score: float = 0.0
) -> pd.DataFrame:
    """Return accepted IG-exclusive peptides and their accepted-spectrum counts.

    Written per sample so the cohort step can split IG-exclusive peptides into shared (present in at
    least two samples) and sample-exclusive groups. ``min_score`` must match the funnel's score floor,
    keeping the per-sample IG total equal to the funnel's ``accepted -> IG`` edge.
    """
    if "ig_exclusive" not in prov.columns or len(prov) == 0:
        return pd.DataFrame(columns=["peptide", "n_spectra"])
    per_pep = prov.groupby("peptide").agg(ig_exclusive=("ig_exclusive", "any"), Q=("Q_realization", "min"))
    ig = set(per_pep.index[per_pep["ig_exclusive"] & (per_pep["Q"] <= q_cutoff)])
    accepted_spectra = psms[psms["Sequence"].isin(ig) & (psms["Score"] >= min_score)]
    counts = accepted_spectra["Sequence"].value_counts()
    return pd.DataFrame({"peptide": counts.index.tolist(), "n_spectra": counts.to_numpy().astype(int)})


CATEGORY_SPLIT_COLUMNS = [
    "category",
    "n_spectra",
    "n_peptides",
    "personal_strict_spectra",
    "personal_strict_peptides",
    "personal_inclusive_spectra",
    "personal_inclusive_peptides",
]


def category_public_personal(psms: pd.DataFrame, prov: pd.DataFrame, q_cutoff: float) -> pd.DataFrame:
    """Accepted spectra & peptides per origin category, with the personal count under BOTH definitions.

    Reports, per category, the totals plus the *personal* count (spectra and peptides) under both the
    strict (every realization carries a VCF variant; no canonical mapping) and inclusive (any realization
    carries a variant) DNA-level definitions; public counts are ``n_spectra/peptides`` minus the personal
    ones. The Sankey fork uses the strict definition. IG is reported here on this canonical/variant axis;
    the cohort Sankey separately splits IG-exclusive peptides by sample sharing. Columns:
    :data:`CATEGORY_SPLIT_COLUMNS`.
    """
    per_pep = _per_peptide(prov)
    acc = per_pep[per_pep["Q"] <= q_cutoff]
    if acc.empty:
        return pd.DataFrame(columns=CATEGORY_SPLIT_COLUMNS)
    counts = psms["Sequence"].value_counts()
    acc = acc.assign(
        category=acc["category"].where(~acc["ig_exclusive"], "IG"),
        n_spectra=[int(counts.get(p, 0)) for p in acc.index],
    )
    acc = acc.assign(
        _ps_spec=acc["n_spectra"].where(acc["personal_strict"], 0),
        _pi_spec=acc["n_spectra"].where(acc["personal_inclusive"], 0),
    )
    g = (
        acc.groupby("category")
        .agg(
            n_spectra=("n_spectra", "sum"),
            n_peptides=("n_spectra", "size"),
            personal_strict_spectra=("_ps_spec", "sum"),
            personal_strict_peptides=("personal_strict", "sum"),
            personal_inclusive_spectra=("_pi_spec", "sum"),
            personal_inclusive_peptides=("personal_inclusive", "sum"),
        )
        .reset_index()
    )
    return g[CATEGORY_SPLIT_COLUMNS].astype({c: int for c in CATEGORY_SPLIT_COLUMNS if c != "category"})


def cohort_funnel_edges(funnels: list[pd.DataFrame], ig_tables: list[pd.DataFrame]) -> list[tuple[str, str, int]]:
    """Sum per-sample funnels and split IG-exclusive peptides by sample sharing.

    The IG origin gets its own stage: ``accepted -> IG -> {shared peptides,
    sample-exclusive peptides}``. An IG-exclusive peptide is shared when it is accepted in at least
    two samples; otherwise it is sample-exclusive. A PSM belongs to one sample, so summing non-IG
    funnel edges across samples is exact. Without per-sample IG tables, the merged ``accepted -> IG``
    leaf is retained.
    """
    summed = pd.concat(funnels, ignore_index=True).groupby(["source", "target"], sort=False)["count"].sum()
    edges = [(s, t, int(c)) for (s, t), c in summed.items() if not (s == "accepted" and t == "IG")]
    ig_total = int(summed.get(("accepted", "IG"), 0))
    tagged = [tab.assign(sample=i) for i, tab in enumerate(ig_tables) if len(tab)]
    if tagged:
        all_ig = pd.concat(tagged, ignore_index=True)
        is_shared = all_ig["peptide"].map(all_ig.groupby("peptide")["sample"].nunique()) >= 2
        sample_exclusive = int(all_ig.loc[~is_shared, "n_spectra"].sum())
        shared = int(all_ig.loc[is_shared, "n_spectra"].sum())
        # This sub-level only re-splits the funnel-summed IG total; both count paths must agree.
        if shared + sample_exclusive != ig_total:
            raise ValueError(
                f"IG spectra mismatch: funnel-summed accepted->IG = {ig_total}, but IG tables "
                f"shared+sample-exclusive = {shared + sample_exclusive}."
            )
        edges.append(("accepted", "IG", ig_total))
        if sample_exclusive:
            edges.append(("IG", "sample-exclusive peptides", sample_exclusive))
        if shared:
            edges.append(("IG", "shared peptides", shared))
    elif ig_total:
        edges.append(("accepted", "IG", ig_total))
    return edges
