"""Reference-backbone recovery bars for the HLA panels."""

import pandas as pd
from matplotlib.axes import Axes

from alphanovo.utils.figures.baselines import BASELINE_COLORS


def draw_recovery_counts(ax: Axes, recovery: pd.DataFrame, *, annotation_size_pt: float) -> None:
    """Draw each model's reference-backbone recall and label it as a percentage.

    Parameters
    ----------
    ax : Axes
        Recovery panel.
    recovery : pd.DataFrame
        Backbone counts and recall indexed by model in display order.
    annotation_size_pt : float
        Size of the percentage labels in points.
    """
    fractions = recovery["reference_backbone_recall"]
    colors = [BASELINE_COLORS[model] for model in fractions.index]
    ax.barh(range(len(fractions)), fractions.to_numpy(), color=colors, height=0.68, zorder=3)
    for y, fraction in enumerate(fractions):
        ax.text(fraction + 0.015, y, f"{fraction:.1%}", va="center", fontsize=annotation_size_pt)
