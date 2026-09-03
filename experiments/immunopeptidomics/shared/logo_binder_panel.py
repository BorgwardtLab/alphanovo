"""Shared reference-logo + per-model binder-count panel for the HLA-I figures (A375 and PXD006939).

One consistent layout across datasets: alleles stacked one locus per row (A row, B row, C row), each cell
a reference sequence-logo (top) tightly over a per-model binder-count table (bottom). Model identity is a
marker keyed to a shared legend; the best binder RATE is bold and the runner-up italic (rate, not raw
count, since count tracks a model's output volume rather than binding quality).
"""

import os
import sys
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared.panel_style import MODEL_DISPLAY, model_color, model_marker

sys.path.insert(0, os.path.dirname(__file__))
from logo import plot_logo


def _locus(allele: str) -> str:
    """Locus letter for grouping: ``A*02:01`` / ``HLA-A02:01`` / ``HLA-A*02:01`` -> ``A``."""
    return allele.replace("HLA-", "")[0]


def counts_table(
    ax: plt.Axes, sub: pd.DataFrame, model_keys: list[str], data_names: dict[str, str], table_fs: float = 7.0
) -> None:
    """Per-model marker + ``N (X%)`` rows beneath a logo; best binder RATE bold, runner-up italic."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    by = sub.set_index("model")
    rows = {k: (by.loc[data_names[k]] if data_names[k] in by.index else None) for k in model_keys}
    ranked = sorted(
        (k for k in model_keys if rows[k] is not None and pd.notna(rows[k]["binder_ratio"])),
        key=lambda k: -rows[k]["binder_ratio"],
    )
    best = ranked[0] if ranked else None
    runner = ranked[1] if len(ranked) > 1 else None
    n = len(model_keys)
    top, bottom = 0.84, 0.16
    ys = [top - (top - bottom) * i / (n - 1) for i in range(n)] if n > 1 else [0.5]
    for i, k in enumerate(model_keys):
        y = ys[i]
        ax.scatter(0.05, y, s=26, color=model_color(k), marker=model_marker(k), edgecolor="none", zorder=3)
        row = rows[k]
        if row is None:
            continue
        ax.text(
            0.15,
            y,
            f"{int(row['n_binders']):,} ({row['binder_ratio']:.1%})",
            ha="left",
            va="center",
            fontsize=table_fs,
            fontweight="bold" if k == best else "normal",
            fontstyle="italic" if k == runner else "normal",
        )


def render_locus_panel(  # noqa: PLR0913
    alleles: list[str],
    counts: pd.DataFrame,
    info_fn: Callable[[str], pd.DataFrame],
    title_fn: Callable[[str], str],
    model_keys: list[str],
    data_names: dict[str, str],
    *,
    suptitle: str | None = None,
    table_fs: float = 7.0,
    col_w: float = 2.6,
    row_h: float = 2.0,
) -> plt.Figure:
    """Render the reference-logo + binder-count grid, one locus (A/B/C) per row. Returns the figure."""
    groups = [g for locus in ("A", "B", "C") if (g := [a for a in alleles if _locus(a) == locus])]
    nrows, ncols = len(groups), max(len(g) for g in groups)
    th = 0.4 if suptitle else 0.001
    # The row height is a preference, not a promise: three loci at the default ran the figure to 175 mm,
    # past Nature's 170 mm ceiling, and this grid cannot be split into stacks because the locus rows are
    # the point of it. Shrink the rows to fit instead, and only when they would otherwise overflow.
    fixed_in = 0.5 + th
    row_h = min(row_h, (plot_settings.max_figure_height_mm / 25.4 - fixed_in) / nrows)
    fig = plt.figure(figsize=(col_w * ncols + 0.3, row_h * nrows + fixed_in))
    sf_top, sf_grid, sf_leg = fig.subfigures(3, 1, height_ratios=[th, row_h * nrows, 0.45])
    if suptitle:
        sf_top.suptitle(suptitle, fontsize=plot_settings.axes["title_size"], weight="bold")
    cells = np.array(sf_grid.subfigures(nrows, ncols, wspace=0.02, hspace=0.06)).reshape(nrows, ncols)
    logo_x, logo_w = 0.17, 0.80
    for r, g in enumerate(groups):
        for c in range(ncols):
            cell = cells[r, c]
            if c >= len(g):
                cell.set_visible(False)
                continue
            allele = g[c]
            logo_ax = cell.add_axes((logo_x, 0.54, logo_w, 0.38))
            table_ax = cell.add_axes((logo_x, 0.05, logo_w, 0.44))
            logo_ax.set_title(title_fn(allele), fontsize=plot_settings.axes["title_size"], weight="bold", pad=2)
            plot_logo(logo_ax, info_fn(allele), show_ylabel=(c == 0), label_fs=6, tick_fs=5)
            counts_table(table_ax, counts[counts["allele"] == allele], model_keys, data_names, table_fs=table_fs)
    sf_leg.legend(
        handles=[
            plt.Line2D(
                [],
                [],
                marker=model_marker(k),
                color=model_color(k),
                linestyle="none",
                markersize=7,
                label=MODEL_DISPLAY[k],
            )
            for k in model_keys
        ],
        loc="center",
        ncol=len(model_keys),
        frameon=False,
        fontsize=plot_settings.axes["title_size"],
        handletextpad=0.4,
        columnspacing=1.6,
    )
    return fig
