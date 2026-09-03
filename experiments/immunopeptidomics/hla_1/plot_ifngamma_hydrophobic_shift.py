"""IFN-gamma hydrophobic-residue shift at peptide termini: AlphaNovo-only vs Reference peptides.

Reads the cached ``ifngamma_hydrophobic.tsv`` (``aa_class_shift`` = treated-minus-baseline
hydrophobic-residue content per cell-line pair, from build_ifngamma_panel_data) and shows the shift
for both subsets (Reference = ``no_alphanovo``, AlphaNovo = ``alphanovo_only``) at the N- and
C-terminus, tested against zero with a one-sample Wilcoxon signed-rank test. Fast; reads only the
cached TSV. Mirrors plot_ifngamma_grid conventions.
"""

import os
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.patches import Patch
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))

from reference_binder_counts_data import FIGURE_DATA_DIR

from alphanovo.utils.figures.config import apply_style

app = typer.Typer()

TERMINI = [("N", "N-terminus"), ("C", "C-terminus")]
SUBSETS = [("no_alphanovo", "Reference", "#9e9e9e"), ("alphanovo", "AlphaNovo-specific", "#2a9d8f")]


def significance(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


@app.command()
def main(
    input_tsv: Path = typer.Option(
        FIGURE_DATA_DIR / "data" / "ifngamma_hydrophobic.tsv", "--input", help="Cached IFN-gamma hydrophobic TSV."
    ),
    output_dir: Path = typer.Option(
        FIGURE_DATA_DIR / "figures" / "hla_1" / "a375", "--output-dir", help="Output directory."
    ),
    output_stem: str = typer.Option("ifngamma_hydrophobic_shift", "--output-stem", help="Output filename stem."),
) -> None:
    """Grouped box plot of the terminal hydrophobic-residue shift, Reference vs AlphaNovo, tested vs zero."""
    apply_style()
    df = pd.read_csv(input_tsv, sep="\t")

    fig, ax = plt.subplots(figsize=(4.8, 4.1))
    ax.axhline(0.0, color="#888888", lw=0.8, ls="--", zorder=1)
    rng = np.random.default_rng(0)
    width, gap = 0.36, 0.42
    all_y: list[np.ndarray] = []
    centers = []
    for gi, (term, term_label) in enumerate(TERMINI):
        center = 1.0 + gi * 1.7
        centers.append((center, term_label))
        for si, (row, _, color) in enumerate(SUBSETS):
            pos = center + (si - 0.5) * gap
            y = df.loc[(df["row"] == row) & (df["terminus"] == term), "aa_class_shift"].to_numpy()
            all_y.append(y)
            bp = ax.boxplot(
                [y],
                positions=[pos],
                widths=width,
                showfliers=False,
                patch_artist=True,
                medianprops={"color": "#2e3440", "linewidth": 1.2},
                whiskerprops={"color": "#666666"},
                capprops={"color": "#666666"},
            )
            bp["boxes"][0].set_facecolor(color)
            bp["boxes"][0].set_alpha(0.35)
            bp["boxes"][0].set_edgecolor(color)
            ax.scatter(
                pos + (rng.random(len(y)) - 0.5) * width * 0.7,
                y,
                s=11,
                color=color,
                edgecolor="white",
                linewidth=0.3,
                zorder=3,
            )
            p = float(wilcoxon(y).pvalue)
            plabel = "p<0.001" if p < 0.001 else f"p={p:.3f}"
            ax.text(
                pos, y.max(), f"{np.median(y):+.1f}\n{plabel}\n{significance(p)}", ha="center", va="bottom", fontsize=6
            )
            logger.info(f"{row}/{term}: median {np.median(y):+.2f}, wilcoxon p(vs 0)={p:.4g} (n={len(y)})")

    lo = min(y.min() for y in all_y)
    hi = max(y.max() for y in all_y)
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.40 * (hi - lo))
    ax.set_xticks([c for c, _ in centers])
    ax.set_xticklabels([lbl for _, lbl in centers], fontsize=10)
    ax.set_ylabel("hydrophobic-residue shift\n(treated minus baseline)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title("IFN-γ hydrophobic shift by terminus (n=28 pairs)", fontweight="bold", fontsize=9)  # noqa: RUF001
    ax.legend(
        handles=[Patch(facecolor=c, alpha=0.55, edgecolor=c, label=lbl) for _, lbl, c in SUBSETS],
        loc="upper left",
        frameon=False,
        fontsize=7.5,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        out = output_dir / f"{output_stem}.{fmt}"
        fig.savefig(out, dpi=300 if fmt == "png" else None, bbox_inches="tight")
        logger.info(f"saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    app()
