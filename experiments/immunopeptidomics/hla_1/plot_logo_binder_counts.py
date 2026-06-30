"""Render the per-allele reference sequence logos with per-model binder-count tables.

One standalone figure: a 2x3 grid over the A375 alleles. Each cell shows the NetMHCpan/DTU
reference motif logo on top and a small per-model "binders (ratio)" table beneath, with model
identity keyed by colour to a shared legend.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from matplotlib.patches import Patch, Rectangle

from alphanovo.utils.figures.config import EDGE_COLORS, apply_style

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))

from logo import plot_logo
from reference_binder_counts_data import (
    A375_ALLELES,
    DEFAULT_MODELS,
    FIGURE_DATA_DIR,
    REFERENCE_DIR,
    display_allele,
    reference_information_matrix,
)

app = typer.Typer()


def plot_counts_table(ax: plt.Axes, counts: pd.DataFrame, models: list[str], table_fs: float = 7.0) -> None:
    """Render the per-allele binder-count table beneath one logo.

    Model identity is a colour swatch (keyed to the shared legend) instead of a wide name
    column; the best per-allele binder count is bold and the runner-up italic.
    """
    ordered = counts.set_index("model").loc[models].reset_index()
    binder_counts = ordered["n_binders"].astype(int)
    best_count_idx = binder_counts.idxmax()
    runner_up_count_idx = binder_counts.drop(best_count_idx).idxmax()

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    n_rows = len(ordered)
    top, bottom = 0.78, 0.22
    row_ys = [top - (top - bottom) * i / (n_rows - 1) for i in range(n_rows)] if n_rows > 1 else [0.5]
    swatch_h = (top - bottom) / n_rows * 0.55
    swatch_x, swatch_w = 0.03, 0.10
    x_text = 0.18
    for i, row in enumerate(ordered.itertuples(index=False)):
        y = row_ys[i]
        ax.add_patch(
            Rectangle(
                (swatch_x, y - swatch_h / 2), swatch_w, swatch_h, facecolor=EDGE_COLORS[row.model], edgecolor="none"
            )
        )
        ax.text(
            x_text,
            y,
            f"{int(row.n_binders):,} ({row.binder_ratio:.1%})",
            ha="left",
            va="center",
            fontsize=table_fs,
            fontweight="bold" if i == best_count_idx else "normal",
            fontstyle="italic" if i == runner_up_count_idx else "normal",
        )


@app.command()
def main(
    counts_input: Path = typer.Option(
        FIGURE_DATA_DIR / "reference_binder_counts_unfiltered.tsv",
        "--counts-input",
        help="Combined per-allele binder-count TSV (allele, model, n_binders, binder_ratio).",
    ),
    reference_dir: Path = typer.Option(
        REFERENCE_DIR, "--reference-dir", help="Directory with DTU reference .mat files."
    ),
    output_dir: Path = typer.Option(
        FIGURE_DATA_DIR / "figures" / "panels", "--output-dir", help="Output directory (figures/panels)."
    ),
    formats: str = typer.Option("pdf,png", "--formats", help="Comma-separated output formats."),
) -> None:
    """Render the reference-logo + binder-count-table grid as a single figure."""
    apply_style()
    models = list(DEFAULT_MODELS)
    counts = pd.read_csv(counts_input, sep="\t")

    fig = plt.figure(figsize=(5.4, 3.2))
    sf_grid, sf_legend = fig.subfigures(2, 1, height_ratios=[0.94, 0.06])
    logo_x, logo_w = 0.16, 0.82
    cells = sf_grid.subfigures(2, 3, wspace=0.01, hspace=0.0)
    for idx, allele in enumerate(A375_ALLELES):
        block, col = divmod(idx, 3)
        cell = cells[block, col]
        logo_ax = cell.add_axes((logo_x, 0.52, logo_w, 0.40))
        table_ax = cell.add_axes((logo_x, 0.06, logo_w, 0.40))
        logo_ax.set_title(display_allele(allele), fontsize=7, weight="bold", pad=1.5)
        plot_logo(
            logo_ax, reference_information_matrix(allele, reference_dir), show_ylabel=(col == 0), label_fs=6, tick_fs=5
        )
        plot_counts_table(table_ax, counts[counts["allele"] == allele], models)

    sf_legend.legend(
        handles=[Patch(facecolor=EDGE_COLORS[m], edgecolor="none", label=m) for m in models],
        loc="center",
        ncol=len(models),
        frameon=False,
        fontsize=7.5,
        handlelength=1.2,
        handletextpad=0.5,
        columnspacing=1.8,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in (f.strip().lstrip(".") for f in formats.split(",") if f.strip()):
        out_path = output_dir / f"logo_binder_counts.{fmt}"
        fig.savefig(out_path, dpi=400, bbox_inches="tight", pad_inches=0.02)
        logger.info(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    app()
