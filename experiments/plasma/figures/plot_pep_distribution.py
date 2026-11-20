"""Overlay accepted DIA-hit PEP distributions for Figure 4 provenance groups."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from alphanovo.utils.figures.plasma_palette import CATEGORY_COLORS
from experiments.plasma.figures.prepare_pep_distribution import GROUPS
from experiments.plasma.figures.search_yield import _fit_axis_to_canvas


def draw_distribution(
    axis: plt.Axes, histogram: pd.DataFrame, summary: pd.DataFrame, example_pep: float | None = None
) -> None:
    """Draw shared-bin accepted-hit PEP histogram overlays.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Destination axis, including one placed in a composite.
    histogram, summary : pandas.DataFrame
        Per-category bin counts, percentages and accepted-hit denominators.
    example_pep : float, optional
        PEP of the exact accepted DIA hit displayed in panel e.
    """
    for category, label in GROUPS.items():
        values = histogram.loc[histogram.category.eq(category)].sort_values("left")
        total = int(summary.set_index("category").loc[category, "hits"])
        color = CATEGORY_COLORS[category]
        edges = np.r_[values.left.to_numpy(), values.right.iloc[-1]]
        axis.stairs(values.percent, edges, fill=True, color=color, alpha=0.10, linewidth=0)
        axis.stairs(
            values.percent,
            edges,
            color=color,
            linewidth=plot_settings.linewidths["large"],
            label=f"{label} (n={total:,})",
        )
    axis.set_xlabel("PEP ↓ (lower is better)", fontsize=plot_settings.font_sizes["medium"])
    axis.set_ylabel("Accepted hits per category (%)", fontsize=plot_settings.font_sizes["medium"])
    axis.set_xlim(0, 0.01)
    axis.set_ylim(bottom=0)
    axis.tick_params(labelsize=plot_settings.font_sizes["medium"])
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(visible=False)
    axis.legend(
        frameon=False, fontsize=plot_settings.font_sizes["medium"], borderpad=0, loc="upper right", handlelength=1.5
    )
    if example_pep is not None:
        _mark_example(axis, histogram, example_pep)


def _mark_example(axis: plt.Axes, histogram: pd.DataFrame, example_pep: float) -> None:
    if not np.isfinite(example_pep) or not 0 <= example_pep <= 0.01:
        raise ValueError("Example PEP must lie within the plotted PEP domain")
    direct = histogram.loc[histogram.category.eq("airr")].sort_values("left")
    edges = np.r_[direct.left.to_numpy(), direct.right.iloc[-1]]
    index = min(np.searchsorted(edges, example_pep, side="right") - 1, len(direct) - 1)
    height = direct.percent.iloc[index]
    color = CATEGORY_COLORS["airr"]
    axis.plot(example_pep, height, "o", color=color, markersize=plot_settings.font_sizes["small"] * 0.6)
    axis.annotate(
        f"Example e\nPEP = {example_pep:.4g}",
        xy=(example_pep, height),
        xytext=(0.62, 0.68),
        textcoords="axes fraction",
        ha="left",
        va="top",
        fontsize=plot_settings.font_sizes["medium"],
        color=color,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2},
        arrowprops={"arrowstyle": "-", "color": color, "linewidth": plot_settings.linewidths["small"]},
    )


def _draw(histogram: pd.DataFrame, summary: pd.DataFrame, example_pep: float | None = None) -> plt.Figure:
    figure, axes = create_figure(figsize=("0.33", "0.25"), subplots_kwargs={"constrained_layout": False})
    draw_distribution(axes[0], histogram, summary, example_pep)
    _fit_axis_to_canvas(figure, axes[0])
    return figure


def load_distribution(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read the prepared shared-bin histogram and category populations.

    Parameters
    ----------
    directory : pathlib.Path
        PEP preparation directory containing histogram.tsv and summary.tsv.

    Returns
    -------
    tuple
        Shared-bin histogram, category summary and input paths.
    """
    histogram = directory / "histogram.tsv"
    summary = directory / "summary.tsv"
    return (
        pd.read_csv(histogram, sep="\t", float_precision="round_trip"),
        pd.read_csv(summary, sep="\t", float_precision="round_trip"),
        {"histogram": str(histogram.resolve()), "summary": str(summary.resolve())},
    )
