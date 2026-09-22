"""Entrapment calibration tiles shared by Figure 3b-e and the DDA supplementary figure.

A tile plots the Wen et al. lower-bound, combined and paired FDP estimates against the
FDR threshold the search was filtered at, on a square axis with the equality diagonal and
the 1 % working point marked. Both figures draw the tile from here so the estimator
colours, dash patterns, annotation placement and axis furniture stay identical.
"""

import matplotlib.pyplot as plt
import pandas as pd

from alphanovo.utils.figures.defaults import plot_settings

INK = "#1E2530"
MUTED = "#8A93A1"
ESTIMATOR_STYLE = {
    "lower_bound": ("#EE6445", ":", "lower bound"),
    "combined": ("#3682BA", "-", "combined"),
    "paired": ("#5CB7AA", "--", "paired"),
}
CALIBRATION_AXIS_MAX = 2.0
WORKING_LEVEL = 0.01
# Figure 3 draws its calibration tiles with matplotlib's default face and axis furniture;
# only the PDF text embedding is set so labels stay editable.
FIGURE3_RCPARAMS = {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "DejaVu Sans"}


def square_percent_axes(ax: plt.Axes) -> None:
    """Square the tile and label both axes in percent from 0 to the calibration maximum."""
    small = plot_settings.font_sizes["small"]
    ticks = [0, CALIBRATION_AXIS_MAX / 2, CALIBRATION_AXIS_MAX]
    ax.set_box_aspect(1)
    ax.set_xlim(0, CALIBRATION_AXIS_MAX)
    ax.set_ylim(0, CALIBRATION_AXIS_MAX)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:g}%")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}%")
    ax.set_xlabel("FDR threshold", fontsize=small)
    ax.set_ylabel("estimated FDP", fontsize=small)
    ax.tick_params(labelsize=small)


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
    >>> from alphanovo.utils.figures.calibration import calibration_tile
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
