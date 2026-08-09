"""Aggregate Peptide-PRISM output into the A375 dark-proteome breakdown and render
the Fig. 2a Sankey.

The dark-proteome story is the *cryptic* (non-canonical genomic origin) HLA-I
ligands: peptides PRISM resolves to a non-coding stratum (5'/3' UTR, off-frame,
ncRNA, intronic, intergenic) rather than the canonical CDS proteome. Each peptide
carries one resolved ``Annotation`` (PRISM's priority pick, CDS first), so distinct
``Sequence`` per annotation is a clean partition of the FDR-passing ligand set.

``Substitution``/``Frameshift`` are deliberately *excluded* here: in a reference
run they are 1-mismatch-to-CDS coding hits (not cryptic loci), and the personalized
variant axis (Fig. 3a) is built from the WGS ``-var`` run via :mod:`variant_peptides`
logic in ``build_deliverables``. This module is intentionally self-contained (its own
style + Sankey primitives) so the draw function ports verbatim into the logo-branch
``plot_reference_binder_counts.py`` Fig. 2 assembly, which cannot import
``plasma_bcr.panels``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import typer
from loguru import logger
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from parse_prism_output import load_identifications

app = typer.Typer(add_completion=False)

CANONICAL = "CDS"

# Display group -> (label, [PRISM annotations], hex). Order is top-to-bottom in the
# Sankey's non-canonical column. Palette is Paul Tol "bright" (config.BRIGHT_PALETTE).
DARK_GROUPS: list[tuple[str, list[str], str]] = [
    ("5′ UTR", ["UTR5"], "#4477AA"),  # noqa: RUF001  prime is standard 5-prime/3-prime notation
    ("3′ UTR", ["UTR3"], "#66CCEE"),  # noqa: RUF001
    ("Off-frame", ["OffFrame"], "#EE6677"),
    ("ncRNA", ["ncRNA"], "#228833"),
    ("Intronic", ["Intronic", "CDSintoIntron", "OtherIntoIntron"], "#CCBB44"),
    ("Intergenic", ["Intergenic"], "#AA3377"),
]
VARIANT_ANNOTATIONS = ("Substitution", "Frameshift")
CANONICAL_COLOR = "#9aa7b1"
DARK_TRUNK_COLOR = "#5a6b78"
TOTAL_COLOR = "#3f3f3f"

# Annotation priority for assigning a single category to a sequence seen in several
# PSMs (CDS first, then the cryptic strata; variants last). Mirrors PRISM's own pick.
_PRIORITY = [CANONICAL] + [c for _, cats, _ in DARK_GROUPS for c in cats] + list(VARIANT_ANNOTATIONS)


def _apply_style() -> None:
    """Apply the paper panel style (DejaVu Sans, ~6.8 pt, embedded TrueType fonts)."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 6.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.color": "#3f3f3f",
            "axes.labelcolor": "#3f3f3f",
            "savefig.dpi": 300,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
        }
    )


def _partition_counts(ids: pd.DataFrame) -> pd.DataFrame:
    """Partition distinct ``Sequence`` to its highest-priority ``category`` and count.

    A peptide seen under several annotations across files is assigned once, to the
    highest-priority category (CDS first), so the per-category counts sum to the
    total distinct-ligand count.
    """
    rank = {c: i for i, c in enumerate(_PRIORITY)}
    ids = ids.copy()
    ids["rank"] = ids["category"].map(lambda c: rank.get(c, len(_PRIORITY)))
    best = ids.sort_values("rank").drop_duplicates("Sequence", keep="first")
    counts = best.groupby("category").size().reset_index(name="n_peptides")
    counts = counts.rename(columns={"category": "annotation"})
    return counts.sort_values("n_peptides", ascending=False).reset_index(drop=True)


def empirical_fdr_gate(psms: pd.DataFrame, fdr: float = 0.01) -> pd.DataFrame:
    """Per-category target-decoy cutoff: keep target PSMs down to ``fdr`` empirical FDR.

    PRISM's per-PSM ``Q`` (stratified mixture model) is mis-calibrated in the huge
    non-coding search space, so an annotation like Intergenic can pass ``Q<=0.01``
    while carrying ~25% decoys. This re-estimates FDR directly from the reverse
    decoys: within each annotation, PSMs are ranked by ``Q`` and the cutoff is the
    deepest rank whose cumulative decoy/target ratio is ``<= fdr``. Target peptides
    above that cutoff are kept. Decoys are ``Decoy == 'D'``; targets ``Decoy == 'T'``
    (ambiguous ``B``/``U`` are dropped from both the estimate and the kept set).

    Parameters
    ----------
    psms : pd.DataFrame
        PSM rows with ``Annotation``, ``Decoy``, ``Q``, ``Sequence`` (targets + decoys).
    fdr : float
        Target-decoy empirical FDR ceiling per annotation.

    Returns
    -------
    pd.DataFrame
        Kept target rows with columns ``Sequence`` and ``category``.

    Examples
    --------
    >>> import pandas as pd
    >>> from dark_proteome import empirical_fdr_gate
    >>> psms = pd.DataFrame({
    ...     "Annotation": ["X", "X", "X", "X"],
    ...     "Decoy": ["T", "T", "D", "T"],
    ...     "Q": [0.001, 0.002, 0.003, 0.004],
    ...     "Sequence": ["A", "B", "decoy", "C"],
    ... })
    >>> sorted(empirical_fdr_gate(psms, fdr=0.01)["Sequence"])
    ['A', 'B']
    """
    kept: list[pd.DataFrame] = []
    for cat, grp in psms.groupby("Annotation"):
        c = grp[grp["Decoy"].isin(["T", "D"])].sort_values("Q", kind="stable")
        if c.empty:
            continue
        is_decoy = c["Decoy"].to_numpy() == "D"
        cum_d = np.cumsum(is_decoy)
        cum_t = np.cumsum(~is_decoy)
        emp = cum_d / np.maximum(cum_t, 1)
        ok = np.where(emp <= fdr)[0]
        if ok.size == 0:
            continue
        keep = c.iloc[: ok.max() + 1]
        keep = keep[keep["Decoy"] == "T"].copy()
        keep["category"] = cat
        kept.append(keep[["Sequence", "category"]])
    if not kept:
        return pd.DataFrame(columns=["Sequence", "category"])
    return pd.concat(kept, ignore_index=True)


def aggregate(prism_out: Path, q: float = 0.01, empirical_fdr: float | None = None) -> pd.DataFrame:
    """Aggregate all ``*.pep.csv.gz`` under a PRISM output dir into per-category
    distinct-peptide counts.

    Parameters
    ----------
    prism_out : Path
        Directory holding one cohort's ``*.pep.csv.gz`` PRISM outputs.
    q : float
        Per-PSM q-value threshold (keep ``Q <= q``). Used when ``empirical_fdr`` is
        ``None``.
    empirical_fdr : float or None
        If set, ignore ``q`` and instead apply :func:`empirical_fdr_gate` — a
        per-category target-decoy cutoff at this FDR. Use this for the defensible
        dark-proteome headline (PRISM's per-PSM ``Q`` under-controls FDR in the
        non-coding search space).

    Returns
    -------
    pd.DataFrame
        Columns ``annotation, n_peptides`` (distinct ``Sequence`` per resolved
        annotation, partitioned by priority), sorted by descending count.

    Raises
    ------
    FileNotFoundError
        If no ``*.pep.csv.gz`` files are found under ``prism_out``.
    """
    pep_files = sorted(Path(prism_out).glob("*.pep.csv.gz"))
    if not pep_files:
        raise FileNotFoundError(f"No *.pep.csv.gz under {prism_out}")
    if empirical_fdr is None:
        frames = [load_identifications(pd.read_csv(p), q=q)[["Sequence", "category"]] for p in pep_files]
        ids = pd.concat(frames, ignore_index=True)
    else:
        cols = ["Annotation", "Decoy", "Q", "Sequence"]
        raw = pd.concat([pd.read_csv(p)[cols] for p in pep_files], ignore_index=True)
        raw = raw[raw["Annotation"] != "Unknown"]
        ids = empirical_fdr_gate(raw, fdr=empirical_fdr)
    return _partition_counts(ids)


def aggregate_annotated(annotated_csv_gz: Path) -> pd.DataFrame:
    """Resolve each peptide in a PRISM ``*.annotated.csv.gz`` to its priority genomic
    category, with reverse-decoy correction.

    For input that is *already* identification-FDR-controlled (e.g. DIA-NN search
    results), PRISM's de-novo mixture-model FDR is inappropriate — it expects a score
    that separates correct from incorrect de novo calls. Instead each confirmed
    peptide is assigned its highest-priority genomic origin (CDS first, so a peptide
    that maps anywhere to CDS is canonical), and the reverse-decoy matches estimate
    the per-category chance-assignment rate: a short peptide hits many intronic /
    intergenic loci by coincidence, and the decoys quantify that. The reported count
    per category is ``max(0, distinct_targets - distinct_decoys)``.

    Parameters
    ----------
    annotated_csv_gz : Path
        A PRISM per-location ``*.annotated.csv.gz`` (needs ``Peptide``, ``Decoy``,
        ``Category``).

    Returns
    -------
    pd.DataFrame
        Columns ``annotation, n_peptides, targets, decoys`` sorted by priority;
        ``n_peptides`` is the decoy-corrected distinct-peptide count.
    """
    df = pd.read_csv(annotated_csv_gz, usecols=["Peptide", "Decoy", "Category"])
    rank = {c: i for i, c in enumerate(_PRIORITY)}
    df["rank"] = df["Category"].map(lambda c: rank.get(c, len(_PRIORITY)))
    best = df.sort_values("rank").drop_duplicates(["Peptide", "Decoy"], keep="first")
    targets = best.loc[best["Decoy"] == "T", "Category"].value_counts()
    decoys = best.loc[best["Decoy"] == "D", "Category"].value_counts()
    cats = sorted(set(targets.index) | set(decoys.index), key=lambda c: rank.get(c, len(_PRIORITY)))
    rows = [
        {
            "annotation": cat,
            "n_peptides": max(0, int(targets.get(cat, 0)) - int(decoys.get(cat, 0))),
            "targets": int(targets.get(cat, 0)),
            "decoys": int(decoys.get(cat, 0)),
        }
        for cat in cats
    ]
    return pd.DataFrame(rows)


@dataclass
class DarkProteomeBreakdown:
    """Grouped dark-proteome counts derived from a per-annotation aggregate."""

    canonical: int
    groups: list[tuple[str, int, str]]  # (label, distinct peptides, color)
    variant: int = 0
    per_annotation: dict[str, int] = field(default_factory=dict)

    @property
    def non_canonical(self) -> int:
        """Total distinct cryptic (non-canonical, non-variant) ligands."""
        return sum(n for _, n, _ in self.groups)

    @property
    def total(self) -> int:
        """All distinct FDR-passing ligands (canonical + cryptic + variant)."""
        return self.canonical + self.non_canonical + self.variant


def build_breakdown(counts: pd.DataFrame) -> DarkProteomeBreakdown:
    """Group a per-annotation aggregate into canonical / cryptic-strata / variant.

    Parameters
    ----------
    counts : pd.DataFrame
        Output of :func:`aggregate` (``annotation, n_peptides``).

    Returns
    -------
    DarkProteomeBreakdown
        Canonical (CDS) count, the ordered cryptic strata with colors, and the
        variant (Substitution/Frameshift) total reported separately.

    Examples
    --------
    >>> import pandas as pd
    >>> from dark_proteome import build_breakdown
    >>> counts = pd.DataFrame(
    ...     {"annotation": ["CDS", "UTR5", "Intronic", "Substitution"],
    ...      "n_peptides": [1000, 30, 12, 5]}
    ... )
    >>> b = build_breakdown(counts)
    >>> b.canonical, b.non_canonical, b.variant
    (1000, 42, 5)
    """
    per = dict(zip(counts["annotation"], counts["n_peptides"], strict=True))
    canonical = int(per.get(CANONICAL, 0))
    groups = [(label, int(sum(per.get(c, 0) for c in cats)), color) for label, cats, color in DARK_GROUPS]
    variant = int(sum(per.get(c, 0) for c in VARIANT_ANNOTATIONS))
    return DarkProteomeBreakdown(canonical=canonical, groups=groups, variant=variant, per_annotation=per)


def _ribbon(ax: mpl.axes.Axes, p0: tuple[float, float], p1: tuple[float, float], width: float, color: str) -> None:
    """Draw one cubic-Bezier Sankey ribbon of constant vertical thickness ``width``."""
    (x0, y0), (x1, y1) = p0, p1
    t = np.linspace(0.0, 1.0, 80)
    c0 = x0 + (x1 - x0) * 0.5
    xs = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t**2 * c0 + t**3 * x1
    ys = (1 - t) ** 3 * y0 + 3 * (1 - t) ** 2 * t * y0 + 3 * (1 - t) * t**2 * y1 + t**3 * y1
    ax.fill_between(xs, ys - width / 2, ys + width / 2, color=color, alpha=0.32, linewidth=0, zorder=1)


def _node(ax: mpl.axes.Axes, box: tuple[float, float, float, float], color: str, count: int, label: str) -> None:
    """Draw one rounded node box (``box`` = center x, center y, width, height)."""
    x, y, w, h = box
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.006,rounding_size=0.02",
            facecolor=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
    )
    ax.text(
        x,
        y + h * 0.16,
        f"{count:,}",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color="white",
        zorder=4,
    )
    ax.text(x, y - h * 0.26, label, ha="center", va="center", fontsize=5.8, color="white", linespacing=0.9, zorder=4)


def draw_sankey(ax: mpl.axes.Axes, breakdown: DarkProteomeBreakdown, title: str = "Dark-proteome HLA ligands") -> None:
    """Render the three-column dark-proteome Sankey into ``ax``.

    Column 0: all FDR-passing ligands. Column 1: canonical (CDS) vs dark proteome
    (non-canonical). Column 2: the cryptic strata, ribbon-width proportional to the
    distinct-peptide count.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes (configured here as a [0,1]x[0,1] canvas, ticks off).
    breakdown : DarkProteomeBreakdown
        Grouped counts from :func:`build_breakdown`.
    title : str
        Panel title (left-aligned).
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=7.4, fontweight="semibold", pad=3)

    # The panel depicts canonical (CDS) vs cryptic only; Substitution/Frameshift are
    # excluded (de-novo 1-mismatch dominated in a reference run; the personalized
    # variant axis is its own panel), so the trunk equals its two visible children.
    total = max(breakdown.canonical + breakdown.non_canonical, 1)
    non_canon = breakdown.non_canonical
    x_total, x_split, x_strata = 0.10, 0.42, 0.80
    nw, nh = 0.16, 0.13

    # vertical span available for ribbons
    span = 0.80
    y_top, y_bot = 0.90, 0.90 - span

    # column 1 node centers, sized by share of total
    canon_frac = breakdown.canonical / total
    canon_h = max(0.10, span * canon_frac)
    dark_h = max(0.10, span * (non_canon / total))
    y_canon = y_top - canon_h / 2
    y_dark = y_bot + dark_h / 2

    # ribbons: total -> canonical, total -> dark
    _ribbon(ax, (x_total + nw / 2, 0.50), (x_split - nw / 2, y_canon), max(0.02, span * canon_frac), CANONICAL_COLOR)
    _ribbon(
        ax,
        (x_total + nw / 2, 0.50),
        (x_split - nw / 2, y_dark),
        max(0.02, span * (non_canon / total)),
        DARK_TRUNK_COLOR,
    )

    # ribbons fan from the dark node to evenly-spaced label anchors on the right
    # (anchors are evenly spaced so thin strata never collide; thickness ∝ count).
    n_groups = len(breakdown.groups)
    label_top, label_bot = 0.88, 0.08
    label_ys = np.linspace(label_top, label_bot, n_groups) if n_groups > 1 else [0.5]
    for (_label, n, color), y_a in zip(breakdown.groups, label_ys, strict=True):
        thick = max(0.012, dark_h * (n / max(non_canon, 1)))
        _ribbon(ax, (x_split + nw / 2, y_dark), (x_strata - 0.075, y_a), thick, color)

    # nodes
    _node(ax, (x_total, 0.50, nw, nh), TOTAL_COLOR, total, "Mapped ligands\n(1% FDR)")
    _node(ax, (x_split, y_canon, nw, max(nh, canon_h)), CANONICAL_COLOR, breakdown.canonical, "Canonical\n(CDS)")
    _node(ax, (x_split, y_dark, nw, max(nh, dark_h)), DARK_TRUNK_COLOR, non_canon, "Dark\nproteome")

    # stratum labels (right), with a small swatch and the distinct-peptide count
    for (label, n, color), y_a in zip(breakdown.groups, label_ys, strict=True):
        ax.add_patch(
            mpl.patches.Rectangle(
                (x_strata - 0.055, y_a - 0.013), 0.026, 0.026, facecolor=color, edgecolor="none", zorder=3
            )
        )
        ax.text(x_strata - 0.018, y_a, f"{label}", ha="left", va="center", fontsize=6.0, color="#3f3f3f", zorder=4)
        ax.text(0.995, y_a, f"{n:,}", ha="right", va="center", fontsize=6.0, fontweight="bold", color=color, zorder=4)


@app.command()
def aggregate_cmd(
    prism_out: Path = typer.Option(..., "--prism-out", help="Dir with a cohort's *.pep.csv.gz."),
    out_tsv: Path = typer.Option(..., "--out-tsv", help="Output per-annotation breakdown TSV (the figure bridge)."),
    q: float = typer.Option(0.01, "--q", help="Per-PSM q-value threshold (used when --empirical-fdr is unset)."),
    empirical_fdr: float | None = typer.Option(
        None, "--empirical-fdr", help="Apply a per-category target-decoy FDR gate at this level instead of --q."
    ),
) -> None:
    """Aggregate PRISM output into the dark-proteome breakdown TSV."""
    counts = aggregate(prism_out, q=q, empirical_fdr=empirical_fdr)
    b = build_breakdown(counts)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out_tsv, sep="\t", index=False)
    logger.info("Wrote {} ({} annotations)", out_tsv, len(counts))
    logger.info(
        "total={:,} canonical(CDS)={:,} dark={:,} variant={:,}",
        b.total,
        b.canonical,
        b.non_canonical,
        b.variant,
    )
    for label, n, _ in b.groups:
        logger.info("  {:<12} {:,}", label, n)


@app.command()
def aggregate_annotated_cmd(
    annotated: Path = typer.Option(..., "--annotated", help="A PRISM *.annotated.csv.gz (per-location)."),
    out_tsv: Path = typer.Option(..., "--out-tsv", help="Output decoy-corrected per-annotation breakdown TSV."),
) -> None:
    """Aggregate an already-FDR'd cohort by priority category + reverse-decoy correction.

    Use for DIA-NN identifications (no de-novo FDR): each confirmed peptide is assigned
    its priority genomic origin, with reverse decoys subtracting chance assignments.
    """
    counts = aggregate_annotated(annotated)
    b = build_breakdown(counts)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out_tsv, sep="\t", index=False)
    logger.info("Wrote {} ({} annotations)", out_tsv, len(counts))
    logger.info("canonical(CDS)={:,} dark={:,} variant={:,}", b.canonical, b.non_canonical, b.variant)
    for label, n, _ in b.groups:
        logger.info("  {:<12} {:,}", label, n)


@app.command()
def render(
    breakdown_tsv: Path = typer.Option(..., "--breakdown-tsv", help="Per-annotation breakdown TSV from aggregate."),
    out_prefix: Path = typer.Option(..., "--out-prefix", help="Output path prefix (writes .pdf/.png/.svg)."),
    title: str = typer.Option("Dark-proteome HLA ligands", "--title"),
) -> None:
    """Render a standalone dark-proteome Sankey panel (preview / supplement)."""
    _apply_style()
    counts = pd.read_csv(breakdown_tsv, sep="\t")
    b = build_breakdown(counts)
    fig = plt.figure(figsize=(3.2, 2.4))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    draw_sankey(ax, b, title=title)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png", "svg"):
        fig.savefig(out_prefix.with_suffix(f".{fmt}"))
    plt.close(fig)
    logger.info("Wrote {}.{{pdf,png,svg}}", out_prefix)


def _rgba(hex_color: str, alpha: float) -> str:
    """Return an ``rgba(r,g,b,a)`` string for a ``#rrggbb`` color."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def build_plotly_sankey(  # noqa: ANN201
    breakdown: DarkProteomeBreakdown, title: str, *, sqrt_thickness: bool = True, width: int = 560, height: int = 440
):
    """Build a plotly dark-proteome Sankey: source -> canonical + cryptic strata.

    Link width uses ``sqrt(count)`` (default) so a small stratum (e.g. intergenic)
    stays visible next to CDS; the exact distinct-peptide counts live in the node
    labels, so quantitation is unaffected by the visual transform. A flat
    source -> leaf fan keeps plotly's flow conservation valid under the sqrt
    transform (a 3-tier diagram would unbalance the intermediate node).

    Parameters
    ----------
    breakdown : DarkProteomeBreakdown
        Grouped counts from :func:`build_breakdown`.
    title : str
        Panel title.
    sqrt_thickness : bool
        Use ``sqrt(count)`` link widths (default) instead of linear.

    Returns
    -------
    plotly.graph_objects.Figure
        The Sankey figure (export via ``write_image``).
    """
    total = breakdown.canonical + breakdown.non_canonical
    nodes = [("Canonical (CDS)", breakdown.canonical, CANONICAL_COLOR)]
    nodes += [(label, n, color) for label, n, color in breakdown.groups if n > 0]
    labels = ["All ligands"] + [f"{label}  {n:,}" for label, n, _ in nodes]
    node_colors = [TOTAL_COLOR] + [color for _, _, color in nodes]

    def link_width(n: int) -> float:
        return float(np.sqrt(n)) if sqrt_thickness else float(n)

    src = [0] * len(nodes)
    tgt = list(range(1, len(nodes) + 1))
    val = [link_width(n) for _, n, _ in nodes]
    link_colors = [_rgba(color, 0.45) for _, _, color in nodes]

    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node={
                "label": labels,
                "color": node_colors,
                "pad": 18,
                "thickness": 16,
                "line": {"color": "white", "width": 0.6},
            },
            link={"source": src, "target": tgt, "value": val, "color": link_colors},
        )
    )
    pct = 100 * breakdown.non_canonical / max(total, 1)
    transform = "sqrt(peptides)" if sqrt_thickness else "peptides"
    fig.update_layout(
        title={
            "text": f"{title}<br><sup>dark proteome {breakdown.non_canonical:,} / {total:,} ({pct:.0f}%); link width = {transform}</sup>",
            "font": {"size": 14},
            "x": 0.01,
        },
        font={"family": "DejaVu Sans, Arial", "size": 12, "color": "#3f3f3f"},
        width=width,
        height=height,
        margin={"l": 10, "r": 10, "t": 64, "b": 10},
        paper_bgcolor="white",
    )
    return fig


@app.command()
def render_plotly(  # noqa: PLR0913
    breakdown_tsv: Path = typer.Option(..., "--breakdown-tsv", help="Per-annotation breakdown TSV from aggregate."),
    out_prefix: Path = typer.Option(..., "--out-prefix", help="Output path prefix (writes .pdf/.svg/.png/.html)."),
    title: str = typer.Option("Dark-proteome HLA ligands", "--title"),
    sqrt_thickness: bool = typer.Option(True, "--sqrt/--linear", help="sqrt link width (default) vs linear count."),  # noqa: FBT001, FBT003
    width: int = typer.Option(560, "--width", help="Figure width in px."),
    height: int = typer.Option(440, "--height", help="Figure height in px."),
    scale: float = typer.Option(2.0, "--scale", help="Raster (png) export scale for crisp embedding."),
) -> None:
    """Render the dark-proteome Sankey with plotly (static pdf/svg/png + html)."""
    counts = pd.read_csv(breakdown_tsv, sep="\t")
    b = build_breakdown(counts)
    fig = build_plotly_sankey(b, title, sqrt_thickness=sqrt_thickness, width=width, height=height)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.write_image(str(out_prefix.with_suffix(f".{ext}")), scale=scale if ext == "png" else None)
    fig.write_html(str(out_prefix.with_suffix(".html")))
    logger.info("Wrote {}.{{pdf,svg,png,html}}", out_prefix)


if __name__ == "__main__":
    app()
