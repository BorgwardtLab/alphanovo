"""Render the four IFN-gamma hydrophobic-shift panels as one shared-axis seaborn grid.

Rows are the peptide source (reference vs AlphaNovo), columns are the terminus (N vs C).
The grid shares both axes and uses zero inter-panel spacing.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import typer
from loguru import logger
from reference_binder_counts_data import FIGURE_DATA_DIR

from alphanovo.utils.figures.config import apply_style

app = typer.Typer()

ROW_ORDER = ("Reference", "AlphaNovo")
COL_ORDER = ("N", "C")
PALETTE = {"Reference": "#b4bbbf", "AlphaNovo": "#67B7C0"}
EDGE = {"Reference": "#7c8589", "AlphaNovo": "#3E8F97"}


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
    df = pd.read_csv(data, sep="\t")
    df["row_label"] = df["row_label"].str.removesuffix(" peptides")

    grid = sns.lmplot(
        data=df,
        x="hla_upregulation",
        y="aa_class_shift",
        row="row_label",
        col="terminus",
        row_order=list(ROW_ORDER),
        col_order=list(COL_ORDER),
        hue="row_label",
        hue_order=list(ROW_ORDER),
        palette=PALETTE,
        height=2.1,
        aspect=1.15,
        legend=False,
        ci=None,
        scatter_kws={"s": 16, "alpha": 0.85},
        line_kws={"linewidth": 1.3, "color": "#555555"},
        facet_kws={
            "sharex": True,
            "sharey": True,
            "margin_titles": True,
            "gridspec_kws": {"wspace": 0.0, "hspace": 0.0},
        },
    )
    for (row_label, _terminus), ax in grid.axes_dict.items():
        for collection in ax.collections:
            collection.set_edgecolor(EDGE[row_label])
            collection.set_linewidth(0.3)
    grid.set_titles(col_template="{col_name}-terminus", row_template="{row_name}", size=9)
    grid.set(xlim=(-0.15, 2.50), ylim=(-12.0, 20.0))
    for ax in grid.axes.flat:
        ax.set_xlabel("")
        ax.set_ylabel("")
    grid.figure.supxlabel("HLA upregulation (log2 FC)", fontsize=9)
    grid.figure.supylabel("Hydrophobic-residue shift (treated minus baseline)", fontsize=9)

    output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in (f.strip().lstrip(".") for f in formats.split(",") if f.strip()):
        out_path = output_dir / f"ifngamma_grid.{fmt}"
        grid.savefig(out_path, dpi=400)
        logger.info(f"Saved {out_path}")
    plt.close(grid.figure)


if __name__ == "__main__":
    app()
