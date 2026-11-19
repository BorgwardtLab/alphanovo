"""Render the own-donor framework shuffle comparison from its threshold summary.

The three panels count observed and shuffled peptide-donor matches across
minimum support thresholds, using the pooled occurrence rows and their
pointwise shuffle intervals.

From the repository root, pass the completed summary and a fresh output directory::

    uv run python experiments/plasma/scripts/06_paper_figures/render_framework_null.py \
        output/plasma/dia_861759_beam10_ret20_20261113/analysis/framework_null/threshold_summary.tsv \
        output/plasma/framework_null_redraw
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from alphanovo.utils.figures.colors import BLUE, INK
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.layout import (
    TILE_GAP_PT,
    decorations_pt,
    page_rect,
    page_size_pt,
    save_artwork,
    settle_layout,
)
from alphanovo.utils.figures.units import MM_PER_INCH

PANELS = {"overall": "Overall", "bridge": "Bridges", "single_flank_only": "Single-flank only"}


def main(summary_path: Path, output_dir: Path) -> None:
    """Draw the three manuscript curves and their shuffle intervals.

    Parameters
    ----------
    summary_path : Path
        Framework-null threshold summary from the completed shuffle analysis.
    output_dir : Path
        Destination for the editable PDF and PNG preview.
    """
    pdf_path = output_dir / "framework_null.pdf"
    if pdf_path.exists() or pdf_path.with_suffix(".png").exists():
        raise typer.BadParameter(f"Framework-null output already exists in {output_dir}")
    summary = pd.read_csv(summary_path, sep="\t")
    counts = summary.loc[summary.scope.eq("peptide_donor_occurrences")]
    if counts.duplicated(["threshold", "category"]).any() or set(counts.category) != set(PANELS):
        raise ValueError("Expected cohort counts by minimum threshold for all three framework match categories")

    apply_panel_style()
    figure, axes = plt.subplots(
        1,
        len(PANELS),
        sharey=True,
        figsize=(plot_settings.preset_sizes["double"] / MM_PER_INCH, 65 / MM_PER_INCH),
        dpi=plot_settings.export["dpi"],
    )
    for axis, (category, title) in zip(axes, PANELS.items(), strict=True):
        rows = counts.loc[counts.category.eq(category)].sort_values("threshold")
        axis.plot(rows.threshold, rows.observed_count, color=INK, label="Observed")
        axis.plot(rows.threshold, rows.null_mean_count, color=BLUE, linestyle="--", label="Null mean")
        axis.fill_between(
            rows.threshold,
            rows.null_count_lower_95,
            rows.null_count_upper_95,
            color=BLUE,
            alpha=0.25,
            linewidth=0,
            label="95% null interval",
        )
        axis.set_title(title)
        axis.set_xlabel("Minimum supported residues")
        axis.set_yscale("symlog", linthresh=1)
        axis.set_ylim(bottom=0)
        axis.set_xlim(rows.threshold.min(), rows.threshold.max())
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        axis.set_yticks([0, 1, 10, 100, 1000, 10000], ["0", "1", "10", "100", "1,000", "10,000"])
    axes[0].set_ylabel("Peptide-donor occurrences")
    axes[0].legend(loc="upper right")
    settle_layout(figure, lambda: _place_axes(figure, list(axes)))
    save_artwork(figure, pdf_path)
    plt.close(figure)


def _place_axes(figure: Figure, axes: list[Axes]) -> list[float]:
    width, height = page_size_pt(figure)
    padding = plot_settings.font_sizes["small"] / 5
    decorations = [decorations_pt(axis) for axis in axes]
    top = max(values[1] for values in decorations) + padding
    bottom = max(values[3] for values in decorations) + padding
    decorations_width = sum(before + after for before, _, after, _ in decorations)
    plot_width = (width - decorations_width - (len(axes) - 1) * TILE_GAP_PT - 2 * padding) / len(axes)
    left = padding
    positions = []
    for axis, (before, _, after, _) in zip(axes, decorations, strict=True):
        rectangle = (left + before, top, plot_width, height - top - bottom)
        axis.set_position(page_rect(figure, *rectangle))
        positions.extend(rectangle)
        left += before + plot_width + after + TILE_GAP_PT
    return positions


if __name__ == "__main__":
    typer.run(main)
