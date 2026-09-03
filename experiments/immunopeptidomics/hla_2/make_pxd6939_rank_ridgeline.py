"""Per-DRB1 NetMHCIIpan %Rank_EL distributions for PXD006939 (ridgeline grid).

Shows the *whole* binder-strength distribution per allele, GT vs each de novo model, rather than a
single "% below 5" count. Two models with the same binder percentage can have very different
distributions (strong binders piled near 0.5 vs everything grazing the 5 cutoff); the ridgeline makes
that visible. Reads the materialized table from ``materialize_nmii_cores.py``.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_rank_ridgeline
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared.panel_style import (
    DBL_W,
    MODEL_DISPLAY,
    MODEL_ORDER,
    apply_panel_style,
    height_stacks,
    model_color,
    save_tile,
)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
CORES = f"{IMMUNO}/pxd6939_bench/nmii_cores.parquet"
BINDER_RANK = 5.0

# Fixed set order and identity; GT is the neutral reference, models keep their repo colour.
SET_ORDER = ["GT", *MODEL_ORDER]
SET_DISPLAY = {"GT": "GT (search)", **MODEL_DISPLAY}
SET_COLOR = {key: model_color(key) for key in SET_ORDER}
LOG_MIN, LOG_MAX = -2.0, 2.0  # log10(%Rank_EL) plotting window: 0.01 .. 100.

# A ridge row carries one ridge per set, so its height is set by the set count rather than by the page.
# These reproduce the proportions the figure had when it was one 7-row block at DBL_W x 1.3, which is
# what keeps a split stack looking like the original rather than a squashed version of it.
ROW_IN = DBL_W * 1.3 / 7
HEADER_IN = 0.6  # suptitle plus the shared x label


def _pretty(allele: str) -> str:
    return allele  # already DRB1*11:01


def _density(log_ranks: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Gaussian-KDE density on the log10 grid, normalized to unit peak; empty-safe."""
    log_ranks = log_ranks[np.isfinite(log_ranks)]
    if len(log_ranks) < 5 or np.ptp(log_ranks) < 1e-6:
        return np.zeros_like(grid)
    dens = gaussian_kde(log_ranks)(grid)
    peak = dens.max()
    return dens / peak if peak > 0 else dens


def main() -> None:
    apply_panel_style()
    df = pd.read_parquet(CORES)
    alleles = sorted(df["allele"].unique())
    grid = np.linspace(LOG_MIN, LOG_MAX, 256)

    # One ridge row keeps the proportions the whole figure used to have at seven rows; the stack count
    # then follows the allele count instead of the figure growing past the page.
    ncols = 2
    stacks = height_stacks(alleles, per_row_in=ROW_IN, ncols=ncols, extra_in=HEADER_IN)

    for index, chunk in enumerate(stacks, start=1):
        nrows = (len(chunk) + 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(DBL_W, nrows * ROW_IN + HEADER_IN), sharex=True, squeeze=False)
        axes = axes.ravel()
        row_gap = 0.85  # vertical spacing between ridges (peaks are height 1, so <1 overlaps).

        for ax, allele in zip(axes, chunk, strict=False):
            sub = df[df["allele"] == allele]
            present = [s for s in SET_ORDER if s in set(sub["set"])]
            for row, set_name in enumerate(present):
                base = (len(present) - 1 - row) * row_gap
                ranks = sub.loc[sub["set"] == set_name, "rank_el"].to_numpy()
                log_ranks = np.log10(np.clip(ranks, 10**LOG_MIN, 10**LOG_MAX))
                dens = _density(log_ranks, grid)
                color = SET_COLOR[set_name]
                ax.fill_between(grid, base, base + dens, color=color, alpha=0.55, linewidth=0)
                ax.plot(grid, base + dens, color=color, linewidth=1.0)
                pct = float((ranks <= BINDER_RANK).mean() * 100)
                label_size = plot_settings.font_sizes["medium"]
                ax.text(
                    LOG_MIN - 0.05,
                    base + 0.15,
                    SET_DISPLAY[set_name],
                    ha="right",
                    va="bottom",
                    fontsize=label_size,
                    color=color,
                )
                ax.text(
                    LOG_MAX + 0.05, base + 0.15, f"{pct:.0f}%", ha="left", va="bottom", fontsize=label_size, color=color
                )
            ax.axvline(np.log10(BINDER_RANK), color="#888888", linewidth=0.8, linestyle="--", zorder=0)
            ax.set_title(_pretty(allele))
            ax.set_yticks([])
            ax.set_xlim(LOG_MIN - 0.9, LOG_MAX + 0.5)
            ax.set_xticks([-2, -1, 0, 1, 2])
            ax.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
            for spine in ("top", "right", "left"):
                ax.spines[spine].set_visible(False)
            ax.tick_params(axis="y", length=0)

        for ax in axes[len(chunk) :]:
            ax.set_visible(False)
        for ax in axes:
            if ax.get_visible() and not ax.get_subplotspec().is_last_row():
                ax.tick_params(labelbottom=False)
        fig.supxlabel(
            "NetMHCIIpan-4.3 %Rank_EL (log scale) — dashed line = binder threshold (5)",
            fontsize=plot_settings.axes["label_size"],
        )
        fig.suptitle("PXD006939 HLA-II per-DRB1 binder-strength distributions (GT vs de novo)")
        fig.tight_layout(rect=(0, 0, 1, 0.99))

        stem = "pxd6939_hla2_rank_ridgeline" if len(stacks) == 1 else f"pxd6939_hla2_rank_ridgeline_stack{index}"
        png_path = save_tile(fig, stem)
        plt.close(fig)
        print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
