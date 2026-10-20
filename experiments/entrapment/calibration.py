"""Entrapment calibration tiles shared by Figure 3b-e and the DDA supplementary figure.

A tile plots the Wen et al. lower-bound, combined and paired FDP estimates against the
FDR threshold the search was filtered at, on a square axis with the equality diagonal and
the 1 % working point marked. Both figures draw the tile from here so the estimator
colours, dash patterns, annotation placement and axis furniture stay identical.
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from alphanovo.utils.figures.colors import BLUE, INK, MUTED, ORANGE, TEAL
from alphanovo.utils.figures.defaults import plot_settings

ESTIMATOR_STYLE = {
    "lower_bound": (ORANGE, ":", "lower bound"),
    "combined": (BLUE, "-", "combined"),
    "paired": (TEAL, "--", "paired"),
}
CALIBRATION_AXIS_MAX = 2.0
WORKING_LEVEL = 0.01
TILE_GAP_PT = 12.0
CALIBRATION_TILES = (
    ("foreign", ("lower_bound", "combined"), "none"),
    ("shuffled", ("lower_bound", "combined", "paired"), "none"),
    ("foreign", ("lower_bound", "combined"), "accept_list"),
    ("shuffled", ("lower_bound", "combined", "paired"), "accept_list"),
)


def square_percent_axes(ax: plt.Axes) -> None:
    """Square the tile and label both axes in percent from 0 to the calibration maximum."""
    ticks = [0, CALIBRATION_AXIS_MAX / 2, CALIBRATION_AXIS_MAX]
    ax.set_box_aspect(1)
    ax.set_xlim(0, CALIBRATION_AXIS_MAX)
    ax.set_ylim(0, CALIBRATION_AXIS_MAX)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:g}%")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}%")
    ax.set_xlabel("FDR threshold")
    ax.set_ylabel("estimated FDP")


def calibration_tile(  # noqa: PLR0913
    ax: plt.Axes,
    sweep: pd.DataFrame,
    arm: str,
    estimators: list[str],
    evidence_filter: str,
    level_column: str,
) -> None:
    """Draw the mean estimator curves of one entrapment construction and annotate the 1 % values.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    sweep : pd.DataFrame
        One row per target, level and evidence filter, with ``arm``, ``target``,
        ``evidence_filter``, ``level_column`` and one column per estimator.
    arm : str
        Entrapment construction, ``"foreign"`` or ``"shuffled"``.
    estimators : list[str]
        Keys of :data:`ESTIMATOR_STYLE` to draw.
    evidence_filter : str
        Value of the ``evidence_filter`` column to plot.
    level_column : str
        Column holding the FDR threshold as a fraction (``q_cut`` for the DIA sweep,
        ``fdr_level`` for the DDA sweep).

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> import pandas as pd
    >>> from experiments.entrapment.calibration import calibration_tile
    >>> sweep = pd.DataFrame(
    ...     {
    ...         "target": ["a", "a", "b", "b"],
    ...         "arm": "foreign",
    ...         "evidence_filter": "none",
    ...         "q_cut": [0.005, 0.01, 0.005, 0.01],
    ...         "combined": [0.4, 0.8, 0.6, 1.2],
    ...     }
    ... )
    >>> fig, ax = plt.subplots()
    >>> calibration_tile(ax, sweep, "foreign", ["combined"], "none", "q_cut")
    >>> [text.get_text() for text in ax.texts]
    ['1.00% at 1%']
    """
    widths = plot_settings.linewidths
    small = plot_settings.font_sizes["small"]
    subset = sweep[(sweep.arm == arm) & (sweep.evidence_filter == evidence_filter)]
    ax.plot(
        [0, CALIBRATION_AXIS_MAX],
        [0, CALIBRATION_AXIS_MAX],
        color=INK,
        linestyle="--",
        linewidth=widths["small"],
        zorder=2,
    )
    ax.axvline(WORKING_LEVEL * 100, color=MUTED, linestyle=":", linewidth=widths["small"], zorder=1)
    values = []
    for estimator in estimators:
        color, linestyle, _ = ESTIMATOR_STYLE[estimator]
        mean = subset.groupby(level_column)[estimator].mean()
        at_working = mean.loc[min(mean.index, key=lambda level: abs(level - WORKING_LEVEL))]
        ax.plot(mean.index * 100, mean.values, color=color, linestyle=linestyle, linewidth=widths["large"], zorder=3)
        values.append((float(at_working), color))
    for row, (at_working, color) in enumerate(sorted(values)):
        ax.annotate(
            f"{at_working:.2f}% at 1%",
            (0.15, 0.92 - 0.105 * row),
            xycoords="axes fraction",
            ha="left",
            fontsize=small,
            color=color,
        )
    square_percent_axes(ax)


def tile_title(arm: str, evidence_filter: str, per_peptide_filter: str, *, wrap: bool = False) -> str:
    """Title of one tile: the entrapment construction, then the per-peptide filter when it applies."""
    title = f"{arm.capitalize()} entrapment"
    if evidence_filter == "accept_list":
        title += "\nper-peptide filter" + ("\n" if wrap else " ") + f"({per_peptide_filter})"
    return title


def estimator_legend(fig: plt.Figure, center: tuple[float, float]) -> Legend:
    """One-row figure legend of every estimator in :data:`ESTIMATOR_STYLE`, centred at ``center``."""
    handles = [
        Line2D([], [], color=color, linestyle=linestyle, linewidth=plot_settings.linewidths["large"], label=label)
        for color, linestyle, label in ESTIMATOR_STYLE.values()
    ]
    return fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="center",
        bbox_to_anchor=center,
    )
