"""IFN-gamma reshaping as a per-cell-line paired slope (a clearer alternative to panel_jaccard).

Same fact as the Jaccard strip panel -- IFN-gamma reshapes the presented repertoire more than technical
noise does -- but made explicit: one line per cell line from its within-condition **technical** peptide
overlap to its baseline-vs-IFN-gamma **case-control** overlap. Almost every line slopes down, which is
exactly what the paired sign-flip permutation test measures. Reads the cached paired-summary TSV written
by plot_reference_binder_counts.py; renders a standalone panel next to (not replacing) panel_jaccard.
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from scipy.stats import ttest_1samp

from alphanovo.utils.figures.config import apply_style
from alphanovo.utils.figures.stats import format_p_value

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
from logo import FONT_LABEL, FONT_TICK, style_axes
from reference_binder_counts_data import FIGURE_DATA_DIR

app = typer.Typer()

DEFAULT_INPUT = (
    FIGURE_DATA_DIR / "data" / "ifngamma_alphanovo_only_all_diann_technical_vs_case_control_pool_b_paired_summary.tsv"
)
TEAL, TEAL_DARK, GREY, FLAG = "#308b95", "#1f5f66", "#9aa0a3", "#cc7a30"


@app.command()
def main(
    input_tsv: Path = typer.Option(DEFAULT_INPUT, "--input", help="Cached paired-summary Jaccard TSV."),
    output_dir: Path = typer.Option(
        FIGURE_DATA_DIR / "figures" / "hla_1" / "a375", "--output-dir", help="Output directory."
    ),
    formats: str = typer.Option("pdf,png", "--formats", help="Comma-separated output formats."),
) -> None:
    """Render the paired technical -> case-control Jaccard slope panel."""
    apply_style()
    df = pd.read_csv(input_tsv, sep="\t").dropna(subset=["technical_mean_jaccard", "case_control_mean_jaccard"])
    tech = df["technical_mean_jaccard"].to_numpy()
    cc = df["case_control_mean_jaccard"].to_numpy()
    delta = df["delta_technical_minus_case_control"].to_numpy()
    # paired t-test on the per-cell-line differences: magnitude-based, unlike the sign/rank tests which
    # all floor at 1/2^n here because every difference is positive.
    t_result = ttest_1samp(delta, 0.0, alternative="greater")

    fig, ax = plt.subplots(figsize=(2.35, 2.15))
    for t, c, d in zip(tech, cc, delta, strict=True):
        # grey where the peptidome reshapes (technical > case-control); flag the rare line that rises
        colour = GREY if d > 0 else FLAG
        ax.plot([0, 1], [t, c], color=colour, lw=0.6, alpha=0.55, zorder=1)
        ax.plot([0, 1], [t, c], marker="o", color=colour, ms=2.2, lw=0, alpha=0.7, zorder=1)
    # mean trajectory across cell lines
    ax.plot([0, 1], [tech.mean(), cc.mean()], color=TEAL_DARK, lw=2.2, zorder=3, solid_capstyle="round")
    for x, y in ((0, tech.mean()), (1, cc.mean())):
        ax.plot(x, y, marker="o", color=TEAL_DARK, ms=5, zorder=4)

    y_hi = max(tech.max(), cc.max())
    ax.text(
        0.5,
        y_hi + 0.06,
        f"paired t-test  t={t_result.statistic:.1f}, {format_p_value(t_result.pvalue)}",
        ha="center",
        va="bottom",
        fontsize=FONT_TICK,
        color="#555555",
    )

    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0, y_hi + 0.16)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Technical\nreplicates", "Case-control\n(± IFN-$\\gamma$)"])
    ax.set_ylabel("Pairwise Jaccard\n(peptide-set overlap)", fontsize=FONT_LABEL)
    ax.set_title("IFN-$\\gamma$ reshapes the repertoire\nbeyond technical noise", fontsize=7, weight="bold", pad=3)
    style_axes(ax)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.2)
    for fmt in (f.strip().lstrip(".") for f in formats.split(",") if f.strip()):
        out = output_dir / f"panel_jaccard_slope.{fmt}"
        fig.savefig(out, dpi=400, bbox_inches="tight", pad_inches=0.02)
        logger.info(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    app()
