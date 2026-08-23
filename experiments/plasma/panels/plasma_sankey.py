"""Render the plasma cohort's peptide-origin Sankey panel.

For the 18-donor plasma cohort, every peptide accepted at 1% DIA-NN identification FDR is
attributed to the *first* origin that can explain it, canonical first: the SwissProt reference
CDS, then a germline-variant residue in that donor's personalized proteome, then that donor's IG
repertoire, public sharing before private. Peptides no searched database explains stay
unassigned. The panel is the three-column view of that waterfall: all accepted peptides ->
explained versus unexplained -> the explained strata of
:data:`experiments.plasma.panels.plasma_panel_data.STRATA`.

Ribbon thickness is proportional to peptide count, with one deliberate exception:
sub-100-peptide strata would render thinner than a hairline next to the largest ribbons, so every
ribbon is clamped to :data:`MIN_THICKNESS`. Areas are therefore not comparable below about 150
peptides; the exact count is printed on every node so the true numbers are never lost.

    uv run python -m experiments.plasma.panels.plasma_sankey --help
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    DEFAULT_OUT_DIR,
    IG_PUBLIC_COLOR,
    MUTED_TEXT_COLOR,
    TEXT_COLOR,
    UNEXPLAINED_COLOR,
)
from experiments.plasma.panels.plasma_panel_data import (
    DEFAULT_DATA_ROOT,
    OriginGroup,
    load_division,
    load_grouped_origins,
)

mpl.use("Agg")

app = typer.Typer(add_completion=False)


FONT_SMALL = plot_settings.font_sizes["small"]
FONT_MEDIUM = plot_settings.font_sizes["medium"]
FONT_LARGE = plot_settings.font_sizes["large"]
LINE_LARGE = plot_settings.linewidths["large"]


# Smallest ribbon/node thickness, in axes fraction.
MIN_THICKNESS = 0.013


def ribbon(ax: Axes, p0: tuple[float, float], p1: tuple[float, float], thickness: float, color: str) -> None:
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


def node(ax: Axes, box: tuple[float, float, float, float], color: str) -> None:
    """Draw one rounded Sankey node.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    box : tuple[float, float, float, float]
        Centre x, centre y, width, and height in axes coordinates.
    color : str
        Node fill colour.
    """
    x, y, w, h = box
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=color,
            edgecolor="white",
            linewidth=LINE_LARGE,
            zorder=3,
        )
    )


def _centres(heights: list[float], top: float, gap: float = 0.0) -> list[float]:
    centres = []
    cursor = top
    for height in heights:
        centres.append(cursor - height / 2)
        cursor -= height + gap
    return centres


def draw_sankey(ax: Axes, strata: list[tuple[str, int, str]], unexplained: int) -> None:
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
    # The canvas stops just past the count column so the fixed-size export does
    # not carry unused space to its right.
    ax.set_xlim(0, 0.865)
    ax.set_ylim(0, 1)
    ax.axis("off")

    explained = sum(n for _, n, _ in strata)
    total = explained + unexplained

    x_total, x_split, x_strata = 0.048, 0.235, 0.480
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

    ribbon(ax, (x_total + w_total / 2, y_total_exp), (x_split - w_split / 2, y_exp), h_exp, IG_PUBLIC_COLOR)
    ribbon(ax, (x_total + w_total / 2, y_total_unexp), (x_split - w_split / 2, y_unexp), h_unexp, UNEXPLAINED_COLOR)

    # Terminal anchors are evenly spaced rather than stacked by size: at true stacking
    # the four tiny strata would collide with their neighbours' two-line labels.
    thicknesses = [max(MIN_THICKNESS, h_exp * n / explained) for _, n, _ in strata]
    anchors = np.linspace(y_top - thicknesses[0] / 2, y_bot + thicknesses[-1] / 2, len(strata))
    # Peptide count at which the clamp starts to lie about area, stated on the figure.
    clamped_below = int(np.ceil(MIN_THICKNESS / h_exp * explained))
    for (_label, _n, color), y_a, thick in zip(strata, anchors, thicknesses, strict=True):
        ribbon(ax, (x_split + w_split / 2, y_exp), (x_strata - w_strata / 2, y_a), thick, color)

    node(ax, (x_total, (y_top + y_bot) / 2, w_total, budget), TEXT_COLOR)
    node(ax, (x_split, y_exp, w_split, h_exp), IG_PUBLIC_COLOR)
    node(ax, (x_split, y_unexp, w_split, h_unexp), UNEXPLAINED_COLOR)

    y_mid = (y_top + y_bot) / 2
    ax.text(
        x_total - 0.011,
        y_mid,
        f"{total:,}",
        ha="center",
        va="center",
        rotation=90,
        fontsize=FONT_LARGE,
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
        fontsize=FONT_MEDIUM,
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
            fontsize=FONT_LARGE,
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
            fontsize=FONT_SMALL,
            color="white",
            linespacing=1.3,
            zorder=4,
        )

    for (label, n, color), y_a, thick in zip(strata, anchors, thicknesses, strict=True):
        node(ax, (x_strata, y_a, w_strata, thick), color)
        ax.text(x_label, y_a, label, ha="left", va="center", fontsize=FONT_MEDIUM, linespacing=1.3, zorder=4)
        ax.text(
            x_count,
            y_a,
            f"{n:,}",
            ha="left",
            va="center",
            fontsize=FONT_LARGE,
            fontweight="bold",
            color=color,
            zorder=4,
        )

    ax.text(
        0.005,
        0.006,
        f"Ribbon width follows peptide count, clamped to a floor: strata below {clamped_below:,} peptides are drawn\n"
        "wider than scale so they stay visible. Node counts are exact.",
        ha="left",
        va="bottom",
        fontsize=FONT_SMALL,
        color=MUTED_TEXT_COLOR,
        linespacing=1.3,
        zorder=4,
    )


@app.command()
def render(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data root holding cohort_division.tsv."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render the flat plasma peptide-origin Sankey.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root containing ``cohort_division.tsv``.
    out_dir : Path
        Panel output directory.
    """
    strata, unexplained = load_division(data_root / "cohort_division.tsv")

    fig, axm = create_figure(figsize=("one_and_half", "0.4"), subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_sankey(ax, strata, unexplained)

    save_panel(fig, out_dir, "plasma_sankey")

    explained = sum(n for _, n, _ in strata)
    logger.info("explained {:,} + unexplained {:,} = {:,}", explained, unexplained, explained + unexplained)


def draw_grouped(ax: Axes, groups: list[OriginGroup], total: int) -> None:
    """Render the grouped three-level Sankey.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    groups : list[tuple[str, str, list[tuple[str, int, str]]]]
        Ordered origin groups and their children.
    total : int
        Accepted peptide count represented by the source node.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    leaf_counts = [count for _, _, kids in groups for _, count, _ in kids]
    gap = 0.02
    source_top, source_bottom = 0.96, 0.04
    span = source_top - source_bottom - gap * (len(leaf_counts) + len(groups) - 1)
    scale = span / total
    # Same clamp as the flat panel: small strata vanish beside the five-digit Unknown group.
    heights = [max(MIN_THICKNESS, count * scale) for count in leaf_counts]
    total_height = sum(heights)
    if total_height > span:
        heights = [height * span / total_height for height in heights]

    x_total, x_group, x_leaf = 0.045, 0.34, 0.62
    node(ax, (x_total, 0.5, 0.055, 0.92), TEXT_COLOR)
    ax.text(
        x_total,
        0.5,
        f"{total:,}",
        rotation=90,
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color="white",
        zorder=4,
    )

    # Each group leaves the source node from its own band, ordered as the targets are.
    # Emitting every ribbon from the source's centre makes the largest group sweep across
    # all the others, which reads as flow between categories that never mix.
    # Source and target columns share the same vertical bounds.
    source_scale = (source_top - source_bottom) / (total_height + gap * (len(leaf_counts) - len(groups)))
    source_y = source_top
    y = source_top
    leaf_index = 0
    for g_label, g_hex, kids in groups:
        g_heights = heights[leaf_index : leaf_index + len(kids)]
        g_height = sum(g_heights) + gap * (len(kids) - 1)
        g_centre = y - g_height / 2
        source_share = g_height * source_scale
        source_centre = source_y - source_share / 2

        node(ax, (x_group, g_centre, 0.05, g_height), g_hex)
        ribbon(ax, (x_total + 0.028, source_centre), (x_group - 0.025, g_centre), source_share, g_hex)
        ax.text(x_group - 0.04, g_centre, g_label, ha="right", va="center", fontsize=FONT_MEDIUM, color=TEXT_COLOR)

        child_y = y
        for (c_label, n, c_hex), h in zip(kids, g_heights, strict=True):
            centre = child_y - h / 2
            node(ax, (x_leaf, centre, 0.045, h), c_hex)
            ribbon(ax, (x_group + 0.025, g_centre), (x_leaf - 0.022, centre), h, c_hex)
            shown = c_label if len(kids) > 1 or c_label != g_label else "not in the genome"
            ax.text(x_leaf + 0.032, centre, shown, ha="left", va="center", fontsize=FONT_SMALL, color=TEXT_COLOR)
            ax.text(
                0.995,
                centre,
                f"{n:,}",
                ha="right",
                va="center",
                fontsize=FONT_MEDIUM,
                fontweight="bold",
                color=c_hex,
            )
            child_y -= h + gap
        leaf_index += len(kids)
        y -= g_height + gap * 2
        source_y -= source_share


@app.command("render-grouped")
def render_grouped(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data root."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render the grouped plasma peptide-origin Sankey.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.
    out_dir : Path
        Panel output directory.
    """
    groups, total = load_grouped_origins(data_root)

    fig, axm = create_figure(figsize=("one_and_half", "0.4"), subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_grouped(ax, groups, total)

    save_panel(fig, out_dir, "plasma_sankey_grouped")
    drawn = sum(n for _, _, kids in groups for _, n, _ in kids)
    logger.info("drew {:,} of {:,} accepted peptides across {} groups", drawn, total, len(groups))


if __name__ == "__main__":
    app()
