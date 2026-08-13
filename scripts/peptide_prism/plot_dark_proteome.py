"""Render a dark-proteome category panel from aggregated Peptide-PRISM counts."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch, Rectangle

from alphanovo.peptide_prism.aggregation import DarkProteomeBreakdown, build_breakdown

CANONICAL_COLOR = "#9aa7b1"
DARK_TRUNK_COLOR = "#5a6b78"
TOTAL_COLOR = "#3f3f3f"

app = typer.Typer(add_completion=False)


def _apply_style() -> None:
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


def _ribbon(
    axes: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    width: float,
    color: str,
) -> None:
    """Draw one constant-width cubic Bézier ribbon."""
    (x_start, y_start), (x_end, y_end) = start, end
    position = np.linspace(0.0, 1.0, 80)
    control_x = x_start + (x_end - x_start) * 0.5
    x = (
        (1 - position) ** 3 * x_start
        + 3 * (1 - position) ** 2 * position * control_x
        + 3 * (1 - position) * position**2 * control_x
        + position**3 * x_end
    )
    y = (
        (1 - position) ** 3 * y_start
        + 3 * (1 - position) ** 2 * position * y_start
        + 3 * (1 - position) * position**2 * y_end
        + position**3 * y_end
    )
    axes.fill_between(y1=y - width / 2, y2=y + width / 2, x=x, color=color, alpha=0.32, linewidth=0, zorder=1)


def _node(
    axes: Axes,
    box: tuple[float, float, float, float],
    color: str,
    count: int,
    label: str,
) -> None:
    """Draw one rounded count node."""
    x, y, width, height = box
    axes.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.006,rounding_size=0.02",
            facecolor=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
    )
    axes.text(
        x,
        y + height * 0.16,
        f"{count:,}",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color="white",
        zorder=4,
    )
    axes.text(
        x,
        y - height * 0.26,
        label,
        ha="center",
        va="center",
        fontsize=5.8,
        color="white",
        linespacing=0.9,
        zorder=4,
    )


def _draw_strata(
    axes: Axes,
    breakdown: DarkProteomeBreakdown,
    source: tuple[float, float],
    source_height: float,
    x_anchor: float,
) -> None:
    label_y = np.linspace(0.88, 0.08, len(breakdown.groups))
    denominator = max(breakdown.non_canonical, 1)
    for (label, count, color), y_anchor in zip(breakdown.groups, label_y, strict=True):
        thickness = max(0.012, source_height * count / denominator)
        _ribbon(axes, source, (x_anchor - 0.075, y_anchor), thickness, color)
        axes.add_patch(
            Rectangle(
                (x_anchor - 0.055, y_anchor - 0.013),
                0.026,
                0.026,
                facecolor=color,
                edgecolor="none",
                zorder=3,
            )
        )
        axes.text(x_anchor - 0.018, y_anchor, label, ha="left", va="center", fontsize=6.0, color="#3f3f3f", zorder=4)
        axes.text(
            0.995,
            y_anchor,
            f"{count:,}",
            ha="right",
            va="center",
            fontsize=6.0,
            fontweight="bold",
            color=color,
            zorder=4,
        )


def draw_sankey(
    axes: Axes,
    breakdown: DarkProteomeBreakdown,
    title: str,
) -> None:
    """Render the canonical-to-non-canonical flow into an axes.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Target axes.
    breakdown : DarkProteomeBreakdown
        Grouped Peptide-PRISM counts.
    title : str
        Left-aligned panel title.
    """
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.axis("off")
    axes.set_title(title, loc="left", fontsize=7.4, fontweight="semibold", pad=3)

    flow_total = breakdown.canonical + breakdown.non_canonical
    denominator = max(flow_total, 1)
    non_canonical = breakdown.non_canonical
    x_total, x_split, x_strata = 0.15, 0.42, 0.80
    node_width, node_height = 0.16, 0.13
    span = 0.80
    canonical_fraction = breakdown.canonical / denominator
    canonical_height = max(0.10, span * canonical_fraction)
    dark_height = max(0.10, span * non_canonical / denominator)
    canonical_y = 0.90 - canonical_height / 2
    dark_y = 0.10 + dark_height / 2

    _ribbon(
        axes,
        (x_total + node_width / 2, 0.50),
        (x_split - node_width / 2, canonical_y),
        max(0.02, span * canonical_fraction),
        CANONICAL_COLOR,
    )
    _ribbon(
        axes,
        (x_total + node_width / 2, 0.50),
        (x_split - node_width / 2, dark_y),
        max(0.02, span * non_canonical / denominator),
        DARK_TRUNK_COLOR,
    )
    _draw_strata(
        axes,
        breakdown,
        source=(x_split + node_width / 2, dark_y),
        source_height=dark_height,
        x_anchor=x_strata,
    )
    _node(axes, (x_total, 0.50, node_width, node_height), TOTAL_COLOR, flow_total, "FDR-passed\npeptides")
    _node(
        axes,
        (x_split, canonical_y, node_width, max(node_height, canonical_height)),
        CANONICAL_COLOR,
        breakdown.canonical,
        "Canonical\n(CDS)",
    )
    _node(
        axes,
        (x_split, dark_y, node_width, max(node_height, dark_height)),
        DARK_TRUNK_COLOR,
        non_canonical,
        "Dark\nproteome",
    )


@app.command()
def render(
    breakdown_tsv: Path = typer.Option(..., "--breakdown-tsv", exists=True, dir_okay=False),
    output_prefix: Path = typer.Option(..., "--output-prefix"),
    title: str = typer.Option("Dark-proteome HLA ligands", "--title"),
) -> None:
    """Render PDF, PNG, and SVG panels from an aggregate table."""
    _apply_style()
    counts = pd.read_csv(breakdown_tsv, sep="\t")
    figure = plt.figure(figsize=(3.2, 2.4))
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    draw_sankey(axes, build_breakdown(counts), title=title)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png", "svg"):
        figure.savefig(output_prefix.with_suffix(f".{extension}"))
    plt.close(figure)
    logger.info("Wrote {}.{{pdf,png,svg}}", output_prefix)


if __name__ == "__main__":
    app()
