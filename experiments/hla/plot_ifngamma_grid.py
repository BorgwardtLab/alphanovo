"""Render the four IFN-gamma hydrophobic-shift panels as one shared-axis seaborn grid.

Rows are the peptide source (reference vs AlphaNovo), columns are the terminus (N vs C).
The grid shares both axes and uses minimal inter-panel spacing.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import typer
from loguru import logger
from matplotlib.text import Text
from reference_binder_counts_data import FIGURE_DATA_DIR
from scipy.stats import pearsonr

from alphanovo.utils.figures.config import apply_style
from alphanovo.utils.figures.stats import format_p_value

app = typer.Typer()

ROW_ORDER = ("Reference", "AlphaNovo")
COL_ORDER = ("N", "C")
PALETTE = {"Reference": "#b4bbbf", "AlphaNovo": "#67B7C0"}
EDGE = {"Reference": "#7c8589", "AlphaNovo": "#3E8F97"}
FONT = 8  # uniform size for axis labels, ticks, and titles


@app.command()
def main(
    data: Path = typer.Option(
        FIGURE_DATA_DIR / "data" / "ifngamma_hydrophobic.tsv",
        "--data",
        help="Long-form IFN-gamma hydrophobic-shift TSV.",
    ),
    output_dir: Path = typer.Option(
        FIGURE_DATA_DIR / "figures" / "panels",
        "--output-dir",
        help="Output directory (figures/panels).",
    ),
    formats: str = typer.Option("pdf,png", "--formats", help="Comma-separated output formats."),
) -> None:
    """Render the IFN-gamma 2x2 grid into a single combined figure."""
    apply_style()
    # apply_style sets poster-scale fonts; force a single small size for ticks, axis labels,
    # and titles on this compact grid.
    plt.rcParams.update(
        {"axes.labelsize": FONT, "axes.titlesize": FONT, "xtick.labelsize": FONT, "ytick.labelsize": FONT}
    )
    df = pd.read_csv(data, sep="\t")
    df["row_label"] = df["row_label"].str.removesuffix(" peptides")

    grid = sns.FacetGrid(
        df,
        row="row_label",
        col="terminus",
        row_order=list(ROW_ORDER),
        col_order=list(COL_ORDER),
        hue="row_label",
        hue_order=list(ROW_ORDER),
        palette=PALETTE,
        height=1.5,
        aspect=1.15,
        sharex=True,
        sharey=True,
        margin_titles=True,
        gridspec_kws={"wspace": 0.08, "hspace": 0.08},
    )
    grid.map_dataframe(
        sns.regplot,
        x="hla_upregulation",
        y="aa_class_shift",
        ci=None,
        scatter_kws={"s": 16, "alpha": 0.85},
        line_kws={"linewidth": 1.3, "color": "#555555"},
    )
    for (row_label, terminus), ax in grid.axes_dict.items():
        for collection in ax.collections:
            collection.set_edgecolor(EDGE[row_label])
            collection.set_linewidth(0.3)
        facet = df[(df["row_label"] == row_label) & (df["terminus"] == terminus)]
        result = pearsonr(
            facet["hla_upregulation"].to_numpy(dtype=float), facet["aa_class_shift"].to_numpy(dtype=float)
        )
        ax.text(
            0.04,
            0.96,
            f"r = {float(result.statistic):.2f}\n{format_p_value(float(result.pvalue))}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=FONT,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.2},
        )
    grid.set_titles(col_template="{col_name}-terminus", row_template="{row_name}", size=FONT)
    # colour the row titles to match their points so the titles double as the source legend
    for text_obj in grid.figure.findobj(Text):
        if text_obj.get_text() in EDGE:
            text_obj.set_color(EDGE[text_obj.get_text()])
    grid.set(xlim=(-0.15, 2.50), ylim=(-12.0, 20.0))
    # colour each row's y-axis tick labels to match its source (left column carries the shared y ticks)
    for (row_label, terminus), ax in grid.axes_dict.items():
        if terminus == COL_ORDER[0]:
            ax.tick_params(axis="y", labelcolor=EDGE[row_label])
    for ax in grid.axes.flat:
        ax.set_xlabel("")
        ax.set_ylabel("")
    grid.figure.supxlabel("HLA upregulation (log2 FC)", fontsize=FONT, y=0.03)
    grid.figure.supylabel("Hydrophobic-residue shift \n (treated minus baseline)", fontsize=FONT, x=-0.05)
    grid.figure.subplots_adjust(left=0.12, bottom=0.14, top=0.92, right=0.97)

    output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in (f.strip().lstrip(".") for f in formats.split(",") if f.strip()):
        out_path = output_dir / f"ifngamma_grid.{fmt}"
        grid.savefig(out_path, dpi=400)
        logger.info(f"Saved {out_path}")
    plt.close(grid.figure)


if __name__ == "__main__":
    app()
