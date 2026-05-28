"""Create a normal Matplotlib/logomaker HLA motif-count figure.

This intentionally avoids hand-written TikZ sequence logos. It uses logomaker for
motifs and Matplotlib for layout, then writes an A4 PDF with the same text-block
margins as ``papers/alphanovo_paper``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from plot_reference_binder_counts import (
    A375_ALLELES,
    BINDER_RECOVERY_DIR,
    DEFAULT_DATASETS,
    DEFAULT_MODELS,
    FIGURE_DATA_DIR,
    MODEL_COLORS,
    PAPER_BOTTOM_MARGIN_PT,
    PAPER_HEIGHT_PT,
    PAPER_LEFT_MARGIN_PT,
    PAPER_RIGHT_MARGIN_PT,
    PAPER_TOP_MARGIN_PT,
    PAPER_WIDTH_PT,
    REFERENCE_DIR,
    display_allele,
    load_binder_counts,
    plot_reference_logo,
)

app = typer.Typer()


def style_logo_axis(ax: plt.Axes, allele: str) -> None:
    """Apply compact paper-panel styling to a logomaker logo axis."""
    ax.set_title(display_allele(allele), fontsize=6, weight="bold", pad=1)
    ax.set_ylabel("bits", fontsize=4, labelpad=1)
    ax.set_xlabel("")
    ax.set_ylim(0, 4.4)
    ax.set_yticks([0, 2, 4])
    ax.tick_params(axis="both", labelsize=4, length=1.5, pad=1)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.35)
        ax.spines[spine].set_color("#555555")


def add_counts_table(ax: plt.Axes, counts: pd.DataFrame, models: list[str]) -> None:
    """Add a compact model/count/ratio table below a logo."""
    ax.axis("off")
    ordered = counts.set_index("model").loc[models].reset_index()
    best_count = max(ordered["n_binders"])
    best_ratio = max(ordered["binder_ratio"])
    rows = [["Model", "Binders", "Ratio"]]
    rows.extend(
        [row.model, f"{int(row.n_binders):,}", f"{row.binder_ratio:.1%}"] for row in ordered.itertuples(index=False)
    )
    table = ax.table(cellText=rows, cellLoc="left", colLoc="left", bbox=(0, 0.02, 1, 0.95))
    table.auto_set_font_size(False)  # noqa: FBT003
    table.set_fontsize(5)
    for (row_i, col_i), cell in table.get_celld().items():
        cell.PAD = 0.02
        cell.set_linewidth(0)
        if row_i == 0:
            cell.set_text_props(weight="bold", color="black")
            cell.visible_edges = "B"
            cell.set_linewidth(0.35)
            continue
        model = rows[row_i][0]
        if col_i == 0:
            cell.set_text_props(color=MODEL_COLORS[model])
        elif (col_i == 1 and ordered.iloc[row_i - 1]["n_binders"] == best_count) or (
            col_i == 2 and ordered.iloc[row_i - 1]["binder_ratio"] == best_ratio
        ):
            cell.set_text_props(weight="bold")
    for col_i in range(3):
        cell = table[(len(rows) - 1, col_i)]
        cell.visible_edges = "B"
        cell.set_linewidth(0.35)


def add_paper_margin_guide(fig: plt.Figure) -> tuple[float, float, float, float]:
    """Draw the paper text block on an A4 page and return figure coords."""
    left = PAPER_LEFT_MARGIN_PT / PAPER_WIDTH_PT
    right = 1 - PAPER_RIGHT_MARGIN_PT / PAPER_WIDTH_PT
    top = 1 - PAPER_TOP_MARGIN_PT / PAPER_HEIGHT_PT
    bottom = PAPER_BOTTOM_MARGIN_PT / PAPER_HEIGHT_PT
    fig.patch.set_facecolor("#fdeaea")
    text_rect = plt.Rectangle(
        (left, bottom),
        right - left,
        top - bottom,
        transform=fig.transFigure,
        facecolor="white",
        edgecolor="red",
        linestyle=(0, (4, 3)),
        linewidth=0.8,
        zorder=-1,
    )
    fig.add_artist(text_rect)
    fig.text(left, top + 0.004, "paper text block", color="red", fontsize=5, ha="left", va="bottom")
    return left, right, top, bottom


@app.command()
def main(  # noqa: PLR0913
    output: Path = typer.Option(
        FIGURE_DATA_DIR / "reference_binder_counts_unfiltered.pdf",
        "--output",
        "-o",
        help="Output PDF path.",
    ),
    counts_output: Path | None = typer.Option(None, "--counts-output", help="Optional counts TSV path."),
    root: Path = typer.Option(BINDER_RECOVERY_DIR, "--root", help="Root directory with per-model binder outputs."),
    reference_dir: Path = typer.Option(
        REFERENCE_DIR, "--reference-dir", help="Directory with DTU reference .mat files."
    ),
    dataset: list[str] | None = typer.Option(None, "--dataset", help="Dataset(s) to include."),
    model: list[str] | None = typer.Option(None, "--model", help="Model(s) to include."),
) -> None:
    """Write a normal logomaker-based PDF figure."""
    datasets = dataset or list(DEFAULT_DATASETS)
    models = model or list(DEFAULT_MODELS)
    counts = load_binder_counts(root, models, datasets, A375_ALLELES, None)

    output.parent.mkdir(parents=True, exist_ok=True)
    counts_path = counts_output or output.with_suffix(".tsv")
    counts.to_csv(counts_path, sep="\t", index=False)

    fig = plt.figure(figsize=(PAPER_WIDTH_PT / 72.27, PAPER_HEIGHT_PT / 72.27))
    left, _right, top, _bottom = add_paper_margin_guide(fig)

    outer = GridSpec(
        3,
        2,
        figure=fig,
        left=left + 0.045,
        right=left + 0.50,
        top=top - 0.010,
        bottom=top - 0.295,
        hspace=0.33,
        wspace=0.28,
    )

    for index, allele in enumerate(A375_ALLELES):
        inner = GridSpecFromSubplotSpec(
            2,
            1,
            subplot_spec=outer[index // 2, index % 2],
            height_ratios=(1.0, 0.82),
            hspace=0.06,
        )
        logo_ax = fig.add_subplot(inner[0])
        table_ax = fig.add_subplot(inner[1])
        plot_reference_logo(logo_ax, allele, reference_dir, title=False)
        style_logo_axis(logo_ax, allele)
        add_counts_table(table_ax, counts[counts["allele"] == allele], models)

    with PdfPages(output) as pdf:
        pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    app()
