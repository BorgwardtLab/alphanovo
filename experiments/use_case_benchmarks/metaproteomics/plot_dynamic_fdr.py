from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger
from pyprojroot import here

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, label_axes, save_figure

STATIC_FORMATS = ("pdf", "svg", "png")


def _save_static_bundle(fig: plt.Figure, stem: str, output_dir: Path) -> None:
    for extension in STATIC_FORMATS:
        save_figure(fig, f"{stem}.{extension}", str(output_dir), dpi=300)


def plot_dynamic_fdr(set_sizes_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot peptide-set fractions across FDR thresholds.

    Parameters
    ----------
    set_sizes_df : pd.DataFrame
        Dynamic-FDR output containing the FDR threshold and normalized sizes
        of the seven mutually exclusive peptide-set intersections.
    output_dir : Path
        Directory in which to save the PDF, SVG, and PNG exports.
    """
    neutral = "0.45"
    panel_series = (
        (
            "Individual methods only",
            (
                ("only_sage", "Sage only", "o", neutral),
                ("only_alphanovo", "AlphaNovo only", "s", BASELINE_COLORS["AlphaNovo"]),
                ("only_instanovo", "InstaNovo only", "^", BASELINE_COLORS["InstaNovo"]),
            ),
        ),
        (
            "Pairwise intersections",
            (
                ("sage_and_alphanovo", "Sage + AlphaNovo", "o", BASELINE_COLORS["AlphaNovo"]),
                ("sage_and_instanovo", "Sage + InstaNovo", "s", BASELINE_COLORS["InstaNovo"]),
                ("alphanovo_and_instanovo", "AlphaNovo + InstaNovo", "^", neutral),
            ),
        ),
        (
            "All three methods",
            (("all_three", "All three", "o", neutral),),
        ),
    )

    fig, axm = create_figure(nrows=1, ncols=3, figsize=("1", "0.5"))
    handles = []
    labels = []
    for panel_idx, (title, series) in enumerate(panel_series):
        ax = axm.next()
        for column, label, marker, color in series:
            (handle,) = ax.plot(
                set_sizes_df["fdr"],
                set_sizes_df[column],
                label=label,
                marker=marker,
                color=color,
                linewidth=plot_settings.linewidths["large"],
                markersize=plot_settings.marker_sizes["small"],
            )
            handles.append(handle)
            labels.append(label)
        label_axes(
            ax,
            xlabel="FDR",
            ylabel="Fraction of peptide union" if panel_idx == 0 else None,
            title=title,
        )

    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=plot_settings.legend["font_size"],
    )
    _save_static_bundle(fig, "dynamic_fdr_comparison", output_dir)
    plt.close(fig)


def main() -> None:
    output_dir = here() / "data" / "metaproteomics" / "sample_fdr"
    set_sizes_df = pd.read_csv(output_dir / "set_sizes_df.csv")

    plot_dynamic_fdr(set_sizes_df, output_dir=output_dir)
    logger.info("Saved dynamic-FDR comparison figure bundle to {}", output_dir)


if __name__ == "__main__":
    main()
