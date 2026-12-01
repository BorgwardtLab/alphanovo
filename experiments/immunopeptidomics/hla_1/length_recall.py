"""HLA-I reference peptide lengths and Figure 2 accuracy panels."""

import matplotlib.pyplot as plt
import pandas as pd

from alphanovo.utils.figures.baselines import BASELINE_COLORS, BASELINE_MARKERS
from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared.novor import LengthBins
from experiments.immunopeptidomics.shared.panel_style import count_backdrop, draw_order

LENGTH_BINS = LengthBins(edges=(7, 8, 9, 10, 11), labels=pd.Index(range(8, 12), name="nAA"), include_empty=True)


def draw_length_metric(
    ax: plt.Axes, frames: dict[str, pd.DataFrame], metric_col: str, title: str, counts: pd.Series
) -> None:
    """Plot one metric against exact peptide length, one line per model, over the bin-population backdrop.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    frames : dict[str, pd.DataFrame]
        Length metrics per model, in the reference bin order.
    metric_col : str
        Column to plot, either ``novor_recall`` or ``novor_precision``.
    title : str
        Panel title.
    counts : pd.Series
        Reference PSM population per length, indexed by length in plot order. Doubles as the x order.
    """
    count_backdrop(ax, counts.to_numpy())
    xs = range(len(counts))
    # AlphaNovo paints last so it stays legible where the top models converge.
    for model_key in draw_order(frames):
        ax.plot(
            xs,
            frames[model_key].set_index("nAA")[metric_col].reindex(counts.index),
            color=BASELINE_COLORS[model_key],
            marker=BASELINE_MARKERS[model_key],
            clip_on=False,
        )
    ax.set_xticks(list(xs), [str(v) for v in counts.index])
    ax.set_title(title)
    ax.set_xlabel("peptide length (aa)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)
