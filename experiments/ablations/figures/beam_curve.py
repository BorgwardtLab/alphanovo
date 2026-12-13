"""Baseline recall against the number of beams per decoder, one line per dataset."""

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

from alphanovo.utils.figures.colors import BLUE
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure

# Rows of the baseline checkpoint that differ only in beams per decoder; both
# decoders always run, so the total beam count is twice this value.
BEAMS_PER_DECODER = {"no_beam_search": 1, "joint_beams_2": 2, "baseline": 10, "joint_beams_20": 20}


def render_beam_curve(intervals: pd.DataFrame) -> Figure:
    """Draw recall and its interval at each beam budget.

    Parameters
    ----------
    intervals : pandas.DataFrame
        Output of :func:`experiments.ablations.figures.recall.recall_intervals`.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per dataset with a logarithmic beam axis.
    """
    beams = intervals[intervals["row"].isin(BEAMS_PER_DECODER)].assign(
        beams=lambda frame: frame["row"].map(BEAMS_PER_DECODER)
    )
    datasets = list(dict.fromkeys(beams["dataset"]))
    fig, axes = create_figure(
        ncols=len(datasets),
        figsize=(plot_settings.preset_sizes["single"] / 25.4, 45 / 25.4),
        subplots_kwargs={"sharey": True, "squeeze": False},
    )
    for ax, dataset in zip(axes.axs.ravel(), datasets, strict=True):
        curve = beams[beams["dataset"] == dataset].sort_values("beams")
        ax.fill_between(curve["beams"], curve["lower"], curve["upper"], color=BLUE, alpha=0.2, linewidth=0)
        ax.plot(curve["beams"], curve["recall"], "o-", color=BLUE, markersize=2.5)
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(list(BEAMS_PER_DECODER.values()), [str(value) for value in BEAMS_PER_DECODER.values()])
        # Genus and species on separate lines fit the narrow single-column panels.
        ax.set_title(dataset.replace("_", "\n"))
    panels = axes.axs.ravel()
    panels[0].set_ylabel("Peptide recall")
    panels[len(panels) // 2].set_xlabel("Beams per decoder")
    return fig
