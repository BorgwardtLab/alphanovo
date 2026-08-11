"""Render the plasma cohort's peptide-origin Sankey panel.

18 plasma donors, 41,355 peptides accepted at 1% DIA-NN identification FDR. Every
peptide is attributed to the *first* origin that can explain it, canonical first:
SwissProt reference CDS, then genome CDS outside SwissProt, then a variant residue in
that donor's personalized proteome, then that donor's IG antibody repertoire, then a
cryptic genomic frame; peptides no database explains stay unassigned. The panel is the
three-column view of that waterfall: all accepted peptides -> explained vs unexplained
-> the seven explained strata.

Ribbon thickness is proportional to peptide count, with one deliberate exception: the
four small strata (4, 8, 9 and 70 peptides) are 0.03-0.5% of the explained trunk and
would render thinner than a hairline next to the 6,377-peptide canonical ribbon, so
every ribbon is clamped to a minimum visible thickness. Areas are therefore *not*
comparable below ~150 peptides; the exact count is printed on every node so the true
numbers are never lost.

    uv run python experiments/peptide_prism/plasma_sankey.py --help
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch

app = typer.Typer(add_completion=False)

DATA_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dia_search/lab_cohort_holdout")

UNEXPLAINED_STRATUM = "unexplained (not in genome, any frame)"

# Explained strata in waterfall (assignment-priority) order, top to bottom:
# TSV ``stratum`` -> (two-line display label, hex). Palette is Paul Tol "bright" plus
# the two neutrals dark_proteome.py uses for canonical (#9aa7b1) and cryptic (#5a6b78),
# so the canonical and dark-proteome strata keep the same colour across panels.
STRATA: list[tuple[str, str, str]] = [
    ("human canonical (SwissProt reference)", "Human canonical\n(SwissProt reference)", "#9aa7b1"),
    ("human canonical (genome CDS, not in SwissProt)", "Human canonical\n(genome CDS, not SwissProt)", "#66CCEE"),
    ("human variant - public", "Human variant\npublic", "#228833"),
    ("human variant - private", "Human variant\nprivate", "#CCBB44"),
    ("IG public", "IG repertoire\npublic", "#EE6677"),
    ("IG private", "IG repertoire\nprivate", "#AA3377"),
    ("dark proteome (cryptic genomic)", "Dark proteome\n(cryptic genomic)", "#5a6b78"),
]
TOTAL_COLOR = "#3f3f3f"
EXPLAINED_COLOR = "#4477AA"
UNEXPLAINED_COLOR = "#BBBBBB"

# Smallest ribbon/node thickness in axes fraction. Four strata (4, 8, 9, 70 peptides)
# fall below a hairline at true scale, so they are clamped up to stay visible.
MIN_THICKNESS = 0.013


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
        }
    )


def load_division(tsv: Path) -> tuple[list[tuple[str, int, str]], int]:
    """Read ``cohort_division.tsv`` into the explained strata and the unexplained count.

    Parameters
    ----------
    tsv : pathlib.Path
        Path to ``cohort_division.tsv`` (columns ``stratum``, ``peptides``, ``%``).

    Returns
    -------
    strata : list of (str, int, str)
        ``(display label, peptides, hex colour)`` for the explained strata, in
        assignment-priority order.
    unexplained : int
        Peptides no searched database explains.

    Raises
    ------
    KeyError
        If the file lacks a stratum the panel depicts, which would silently drop
        peptides from a figure whose whole point is that the parts sum to the whole.
    """
    df = pd.read_csv(tsv, sep="\t")
    counts = {str(k).strip(): int(v) for k, v in zip(df["stratum"], df["peptides"], strict=True)}
    expected = [key for key, _, _ in STRATA] + [UNEXPLAINED_STRATUM]
    missing = [key for key in expected if key not in counts]
    if missing:
        msg = f"{tsv} is missing stratum/strata {missing}"
        raise KeyError(msg)
    strata = [(label, counts[key], color) for key, label, color in STRATA]
    return strata, counts[UNEXPLAINED_STRATUM]


def ribbon(ax: mpl.axes.Axes, p0: tuple[float, float], p1: tuple[float, float], thickness: float, color: str) -> None:
    """Draw one cubic-Bezier Sankey ribbon of constant vertical thickness.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes, assumed to be a unit canvas.
    p0, p1 : tuple of float
        Ribbon centre-line start and end, ``(x, y)``.
    thickness : float
        Vertical extent in axes fraction.
    color : str
        Fill colour.
    """
    (x0, y0), (x1, y1) = p0, p1
    t = np.linspace(0.0, 1.0, 96)
    # Both control points sit at the horizontal midpoint, so the curve leaves and
    # arrives horizontally and the constant-thickness fill reads as a flat ribbon.
    cx = x0 + (x1 - x0) * 0.5
    xs = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * cx + 3 * (1 - t) * t**2 * cx + t**3 * x1
    ys = (1 - t) ** 3 * y0 + 3 * (1 - t) ** 2 * t * y0 + 3 * (1 - t) * t**2 * y1 + t**3 * y1
    ax.fill_between(xs, ys - thickness / 2, ys + thickness / 2, color=color, alpha=0.38, linewidth=0, zorder=1)


def node(ax: mpl.axes.Axes, box: tuple[float, float, float, float], color: str) -> None:
    """Draw one rounded node box (``box`` = centre x, centre y, width, height)."""
    x, y, w, h = box
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
    )


def draw_sankey(ax: mpl.axes.Axes, strata: list[tuple[str, int, str]], unexplained: int) -> None:
    """Render the plasma peptide-origin Sankey into ``ax``.

    Column 0 is every accepted peptide, column 1 splits explained from unexplained, and
    column 2 fans the explained trunk into its seven strata. Ribbon thickness tracks the
    peptide count but is clamped at :data:`MIN_THICKNESS`, so the four sub-100-peptide
    strata are legible rather than area-accurate; every node carries its exact count.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes, reconfigured here as a ``[0, 1] x [0, 1]`` canvas with ticks off.
    strata : list of (str, int, str)
        Explained strata as ``(display label, peptides, hex colour)``, top to bottom.
    unexplained : int
        Peptides no searched database explains.
    """
    # The canvas stops just past the count column: nothing is drawn to the right of it,
    # and a full unit of x would leave a dead margin bbox_inches="tight" cannot crop.
    ax.set_xlim(0, 0.865)
    ax.set_ylim(0, 1)
    ax.axis("off")

    explained = sum(n for _, n, _ in strata)
    total = explained + unexplained

    x_total, x_split, x_strata = 0.040, 0.235, 0.480
    w_total, w_split, w_strata = 0.072, 0.145, 0.026
    # Terminal labels form a two-column table: name left-aligned, count in a fixed
    # column, so the eye reads down the counts instead of across a leader gap.
    x_label, x_count = x_strata + 0.032, 0.800

    # Columns 0 and 1 share one height budget so the trunk visually conserves peptides;
    # the gap between the two column-1 nodes is carved out of that stack only.
    y_top, y_bot = 0.955, 0.075
    budget = y_top - y_bot
    gap = 0.035
    stack = budget - gap
    h_exp = stack * explained / total
    h_unexp = stack * unexplained / total
    y_exp = y_top - h_exp / 2
    y_unexp = y_bot + h_unexp / 2

    # Un-gapped slice centres of the column-0 node: each ribbon leaves the total at the
    # vertical centre of the flow it carries.
    y_total_exp = y_top - budget * explained / total / 2
    y_total_unexp = y_bot + budget * unexplained / total / 2

    ribbon(ax, (x_total + w_total / 2, y_total_exp), (x_split - w_split / 2, y_exp), h_exp, EXPLAINED_COLOR)
    ribbon(ax, (x_total + w_total / 2, y_total_unexp), (x_split - w_split / 2, y_unexp), h_unexp, UNEXPLAINED_COLOR)

    # Terminal anchors are evenly spaced rather than stacked by size: at true stacking
    # the four tiny strata would collide with their neighbours' two-line labels.
    anchors = np.linspace(y_top - MIN_THICKNESS, y_bot + MIN_THICKNESS, len(strata))
    thicknesses = [max(MIN_THICKNESS, h_exp * n / explained) for _, n, _ in strata]
    # Peptide count at which the clamp starts to lie about area, stated on the figure.
    clamped_below = int(np.ceil(MIN_THICKNESS / h_exp * explained))
    for (_label, _n, color), y_a, thick in zip(strata, anchors, thicknesses, strict=True):
        ribbon(ax, (x_split + w_split / 2, y_exp), (x_strata - w_strata / 2, y_a), thick, color)

    node(ax, (x_total, (y_top + y_bot) / 2, w_total, budget), TOTAL_COLOR)
    node(ax, (x_split, y_exp, w_split, h_exp), EXPLAINED_COLOR)
    node(ax, (x_split, y_unexp, w_split, h_unexp), UNEXPLAINED_COLOR)

    y_mid = (y_top + y_bot) / 2
    ax.text(
        x_total - 0.011,
        y_mid,
        f"{total:,}",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.6,
        fontweight="bold",
        color="white",
        zorder=4,
    )
    ax.text(
        x_total + 0.017,
        y_mid,
        "accepted peptides, 18 donors (1% FDR)",
        ha="center",
        va="center",
        rotation=90,
        fontsize=5.7,
        color="white",
        zorder=4,
    )

    for y_c, h_c, count, label in (
        (y_exp, h_exp, explained, "Explained\nby a database"),
        (y_unexp, h_unexp, unexplained, "Unexplained\n(not in genome)"),
    ):
        ax.text(
            x_split,
            y_c + h_c * 0.13,
            f"{count:,}",
            ha="center",
            va="center",
            fontsize=7.4,
            fontweight="bold",
            color="white",
            zorder=4,
        )
        ax.text(
            x_split,
            y_c - h_c * 0.20,
            label,
            ha="center",
            va="center",
            fontsize=5.4,
            color="white",
            linespacing=1.05,
            zorder=4,
        )

    for (label, n, color), y_a, thick in zip(strata, anchors, thicknesses, strict=True):
        node(ax, (x_strata, y_a, w_strata, thick), color)
        ax.text(x_label, y_a, label, ha="left", va="center", fontsize=6.0, linespacing=1.05, zorder=4)
        ax.text(x_count, y_a, f"{n:,}", ha="left", va="center", fontsize=6.6, fontweight="bold", color=color, zorder=4)

    ax.text(
        0.0,
        0.006,
        f"Ribbon width ∝ peptides, clamped to a floor: strata below {clamped_below:,} peptides are drawn\n"
        "wider than scale so they stay visible. Node counts are exact.",
        ha="left",
        va="bottom",
        fontsize=5.0,
        color="#7a7a7a",
        linespacing=1.15,
        zorder=4,
    )


@app.command()
def render(
    data_root: Path = typer.Option(DATA_ROOT, help="Cohort figure-data root holding cohort_division.tsv."),
    out_dir: Path = typer.Option(None, help="Output directory (default: <data-root>/panels)."),
    width: float = typer.Option(4.9, help="Figure width in inches."),
    height: float = typer.Option(3.3, help="Figure height in inches."),
) -> None:
    """Render the plasma peptide-origin Sankey to ``plasma_sankey.{pdf,png}``."""
    strata, unexplained = load_division(data_root / "cohort_division.tsv")
    out_dir = out_dir or data_root / "panels"
    out_dir.mkdir(parents=True, exist_ok=True)

    _apply_style()
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_sankey(ax, strata, unexplained)

    stem = out_dir / "plasma_sankey"
    for suffix, dpi in ((".pdf", 300), (".png", 400)):
        fig.savefig(stem.with_suffix(suffix), dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    explained = sum(n for _, n, _ in strata)
    logger.info("explained {:,} + unexplained {:,} = {:,}", explained, unexplained, explained + unexplained)
    logger.info("Wrote {}.{{pdf,png}}", stem)


# Level-1 groups in reading order: coding sequence, immunoglobulin, dark, unknown. Children
# are (label, data key, hex); counts come from the data at render time.
#
# Variant peptides sit under CDS rather than beside it. They are coding sequence, differing
# from the reference at one residue because the donor carries it, so splitting CDS into
# canonical and variant asks the question a reader actually has: is this the reference
# protein, or this donor's version of it.
GROUPS: list[tuple[str, str, list[tuple[str, str, str]]]] = [
    (
        "Coding sequence",
        "#9aa7b1",
        [
            ("SwissProt", "CDS/shared_reference", "#9aa7b1"),
            ("not in SwissProt", "dark/CDS", "#c3ccd3"),
            ("variant public", "CDS_variant/public", "#228833"),
            ("variant private", "CDS_variant/private", "#66CCAA"),
        ],
    ),
    (
        "Immunoglobulin",
        "#EE6677",
        [("public", "IG/public", "#EE6677"), ("private", "IG/private", "#AA3377")],
    ),
    (
        "Dark",
        "#5a6b78",
        [
            ("non-coding RNA", "dark/ncRNA", "#66CCEE"),
            ("3\u2032 untranslated region", "dark/UTR3", "#4477AA"),
        ],
    ),
    ("Unknown", "#BBBBBB", []),
]


def load_validated(data_root: Path) -> tuple[list[tuple[str, str, list[tuple[str, int, str]]]], int]:
    """Read search-validated peptides into level-1 groups with their level-2 children.

    Counts come from ``personal_origins/peptide_origins.tsv``, one row per peptide accepted
    at 1% identification FDR, rather than from the prediction set: a prediction is a claim,
    an accepted peptide is a measurement. The genomic sub-strata that PRISM resolved out of
    the unassigned pool are added from ``prism_dark/dark_categories.tsv``.

    Returns
    -------
    tuple[list[tuple[str, str, list[tuple[str, int, str]]]], int]
        Groups as ``(label, hex, [(child_label, count, hex), ...])`` and the total.
    """
    origins = pd.read_csv(data_root / "personal_origins" / "peptide_origins.tsv", sep="\t")
    total = len(origins)
    counts = {f"{o}/{s}": int(n) for (o, s), n in origins.groupby(["origin", "sharing"]).size().items()}

    dark = pd.read_csv(data_root / "prism_dark" / "dark_categories.tsv", sep="\t")
    counts.update({f"dark/{row.annotation}": int(row.n_peptides) for row in dark.itertuples()})
    # PRISM resolves part of the unassigned pool; whatever it cannot place stays unexplained.
    placed = sum(v for k, v in counts.items() if k.startswith("dark/"))
    counts["unexplained"] = counts.get("unassigned/none", 0) - placed

    groups = []
    for label, colour, children in GROUPS:
        if not children:
            groups.append((label, colour, [(label, counts["unexplained"], colour)]))
            continue
        resolved = [(name, counts.get(key, 0), hexc) for name, key, hexc in children]
        # A stratum with no peptides is dropped rather than drawn as a zero-width ribbon,
        # which would read as a category that was searched and found empty when several
        # were never populated at all.
        resolved = [c for c in resolved if c[1] > 0]
        if resolved:
            groups.append((label, colour, resolved))
    return groups, total


def draw_grouped(ax: mpl.axes.Axes, groups: list[tuple[str, str, list[tuple[str, int, str]]]], total: int) -> None:
    """Render the three-level Sankey: all peptides, origin class, then subdivision."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    leaves = [(g_label, c_label, n, c_hex) for g_label, _, kids in groups for c_label, n, c_hex in kids]
    gap = 0.012
    span = 1.0 - gap * (len(leaves) + len(groups) - 1)
    scale = span / total
    # Same clamp as the flat panel: strata of 2-70 peptides vanish beside 27,020.
    heights = [max(MIN_THICKNESS, n * scale) for _, _, n, _ in leaves]
    heights = [h * span / sum(heights) if sum(heights) > span else h for h in heights]

    x_total, x_group, x_leaf = 0.045, 0.34, 0.62
    node(ax, (x_total, 0.5, 0.055, 0.92), TOTAL_COLOR)
    ax.text(
        x_total,
        0.5,
        f"{total:,}",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="white",
        zorder=4,
    )

    # Each group leaves the source node from its own band, ordered as the targets are.
    # Emitting every ribbon from the source's centre makes the largest group sweep across
    # all the others, which reads as flow between categories that never mix.
    source_top, source_bottom = 0.96, 0.04
    source_y = source_top
    y = 1.0
    leaf_index = 0
    for g_label, g_hex, kids in groups:
        g_heights = heights[leaf_index : leaf_index + len(kids)]
        g_height = sum(g_heights) + gap * (len(kids) - 1)
        g_centre = y - g_height / 2
        source_share = (source_top - source_bottom) * g_height
        source_centre = source_y - source_share / 2

        node(ax, (x_group, g_centre, 0.05, g_height), g_hex)
        ribbon(ax, (x_total + 0.028, source_centre), (x_group - 0.025, g_centre), g_height, g_hex)
        ax.text(x_group - 0.04, g_centre, g_label, ha="right", va="center", fontsize=6.4, color="#222222")

        child_y = y
        for (c_label, n, c_hex), h in zip(kids, g_heights, strict=True):
            centre = child_y - h / 2
            node(ax, (x_leaf, centre, 0.045, h), c_hex)
            ribbon(ax, (x_group + 0.025, g_centre), (x_leaf - 0.022, centre), h, c_hex)
            shown = c_label if len(kids) > 1 or c_label != g_label else "not in the genome"
            ax.text(x_leaf + 0.032, centre, shown, ha="left", va="center", fontsize=6.2, color="#222222")
            ax.text(0.995, centre, f"{n:,}", ha="right", va="center", fontsize=6.6, fontweight="bold", color=c_hex)
            child_y -= h + gap
        leaf_index += len(kids)
        y -= g_height + gap * 2
        source_y -= source_share


@app.command("render-grouped")
def render_grouped(
    data_root: Path = typer.Option(DATA_ROOT, help="Cohort figure-data root."),
    out_dir: Path = typer.Option(None, help="Output directory (default: <data-root>/panels)."),
    width: float = typer.Option(5.2, help="Figure width in inches."),
    height: float = typer.Option(3.6, help="Figure height in inches."),
) -> None:
    """Render the grouped origin Sankey to ``plasma_sankey_grouped.{pdf,png}``."""
    groups, total = load_validated(data_root)
    out_dir = out_dir or data_root / "panels"
    out_dir.mkdir(parents=True, exist_ok=True)

    _apply_style()
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_grouped(ax, groups, total)

    stem = out_dir / "plasma_sankey_grouped"
    for suffix, dpi in ((".pdf", 300), (".png", 400)):
        fig.savefig(stem.with_suffix(suffix), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    drawn = sum(n for _, _, kids in groups for _, n, _ in kids)
    logger.info("drew {:,} of {:,} accepted peptides across {} groups", drawn, total, len(groups))
    logger.info("Wrote {}.{{pdf,png}}", stem)


if __name__ == "__main__":
    app()
