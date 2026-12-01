"""HLA-II reference peptide length bins and Figure 2 accuracy panels."""

import matplotlib.pyplot as plt
import pandas as pd

from alphanovo.utils.figures.baselines import BASELINE_COLORS, BASELINE_MARKERS
from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared.novor import LengthBins
from experiments.immunopeptidomics.shared.panel_style import count_backdrop, draw_order

_LENGTH_LABELS = ["<=12", "13-15", "16-18", "19-21", ">=22"]
LENGTH_BINS = LengthBins(
    edges=(0, 12, 15, 18, 21, float("inf")),
    labels=pd.CategoricalIndex(_LENGTH_LABELS, categories=_LENGTH_LABELS, ordered=True, name="len_bin"),
    include_empty=False,
)
# These two bins reach the upper model lines, so their counts sit inside the bars.
INSIDE_COUNT_LABEL_BINS = ("13-15", "16-18")


def draw_length_metric(
    ax: plt.Axes, frames: dict[str, pd.DataFrame], metric_col: str, title: str, counts: pd.Series
) -> None:
    """Plot accuracy over reference PSM counts in each length bin.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    frames : dict[str, pd.DataFrame]
        Length metrics per model.
    metric_col : str
        Column to plot, either ``novor_recall`` or ``novor_precision``.
    title : str
        Panel title.
    counts : pd.Series
        Reference PSM counts indexed by length bin in plot order.
    """
    count_backdrop(
        ax,
        counts.to_numpy(),
        label_rotation=90,
        inside_label_bins={counts.index.get_loc(length_bin) for length_bin in INSIDE_COUNT_LABEL_BINS},
    )
    xs = range(len(counts))
    # AlphaNovo paints last so it stays legible where the top models converge.
    for model_key in draw_order(frames):
        ax.plot(
            xs,
            frames[model_key].set_index("len_bin")[metric_col].reindex(counts.index),
            color=BASELINE_COLORS[model_key],
            marker=BASELINE_MARKERS[model_key],
            clip_on=False,
        )
    # Six ragged bin labels collide head-on at single-column width; rotation is cheaper than dropping labels.
    ax.set_xticks(list(xs), [str(v) for v in counts.index], rotation=45, ha="right")
    ax.set_title(title)
    ax.set_xlabel("peptide length (aa)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)
