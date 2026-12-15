"""Forest plot of ablation recall, one column per evaluated dataset.

Rows that fall far below the others, typically MassIVE-KB training, get their
own segment left of a broken x-axis so the remaining rows keep a readable scale.
"""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from alphanovo.utils.figures.colors import BLUE, INK, MUTED
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure

ROW_HEIGHT_MM = 3.2
HEADER_MM = 14.0
# Break the axis when the outlying rows sit further from the rest than the rest span.
BREAK_GAP_FACTOR = 1.0


def _x_ranges(intervals: pd.DataFrame) -> list[tuple[float, float]]:
    """Return one recall range, or two when low outliers would compress the rest."""
    lows = intervals[["recall", "lower"]].min(axis=1).to_numpy()
    order = np.argsort(lows)
    lows = lows[order]
    # Running maximum: the upper end reached by all rows at or below each position.
    highs = np.maximum.accumulate(intervals[["recall", "upper"]].max(axis=1).to_numpy()[order])
    ranges = [(lows[0], highs[-1])]
    if len(lows) > 1:
        split = int(np.argmax(lows[1:] - highs[:-1])) + 1
        gap, main_span = lows[split] - highs[split - 1], highs[-1] - lows[split]
        if gap > BREAK_GAP_FACTOR * main_span:
            ranges = [(lows[0], highs[split - 1]), (lows[split], highs[-1])]
    pad = 0.05 * max(high - low for low, high in ranges) or 0.01
    return [(low - pad, high + pad) for low, high in ranges]


def _draw_rows(ax: Axes, intervals: pd.DataFrame, y: dict[str, float], baseline: float) -> None:
    ax.axvline(baseline, color=MUTED, linewidth=plot_settings.linewidths["small"], zorder=0)
    for record in intervals.itertuples():
        color = INK if record.row == "baseline" else BLUE
        if record.interval_status == "estimable":
            ax.plot([record.lower, record.upper], [y[record.row]] * 2, color=color)
        ax.plot(record.recall, y[record.row], "o", color=color, markersize=2.5)


def render_forest(intervals: pd.DataFrame) -> Figure:
    """Draw recall and its interval for every row, grouped as training and inference.

    Parameters
    ----------
    intervals : pandas.DataFrame
        Output of :func:`experiments.ablations.figures.recall.recall_intervals`.

    Returns
    -------
    matplotlib.figure.Figure
        Figure at double-column width.
    """
    datasets = list(dict.fromkeys(intervals["dataset"]))
    # Within each group, order rows by mean absolute recall difference from the
    # baseline across datasets, largest first; the baseline stays on top.
    baseline = intervals.loc[intervals["row"] == "baseline"].set_index("dataset")["recall"]
    difference = (intervals["recall"] - intervals["dataset"].map(baseline)).abs()
    order = difference.groupby(intervals["row"]).mean().drop("baseline")
    order = pd.concat([pd.Series({"baseline": np.inf}), order])
    rows = intervals.drop_duplicates("row")
    rows = rows.assign(order=rows["row"].map(order)).sort_values("order", ascending=False, kind="stable")
    rows = pd.concat([rows.loc[rows["group"] == group] for group in dict.fromkeys(intervals["group"])])
    labels, y, position = [], {}, 0.0
    for group, members in rows.groupby("group", sort=False):
        labels.append((position, group, "bold"))
        position += 1
        for record in members.itertuples():
            y[record.row] = position
            labels.append((position, record.label, "normal"))
            position += 1
    ranges = {dataset: _x_ranges(intervals[intervals["dataset"] == dataset]) for dataset in datasets}
    widths = [ratio for dataset in datasets for ratio in ([1, 4] if len(ranges[dataset]) == 2 else [5])]
    height_mm = HEADER_MM + ROW_HEIGHT_MM * position
    fig, axes = create_figure(
        ncols=len(widths),
        figsize=(plot_settings.preset_sizes["double"] / 25.4, height_mm / 25.4),
        width_ratios=widths,
        subplots_kwargs={"sharey": True},
    )
    axes = list(np.ravel(axes.axs))
    for dataset in datasets:
        subset = intervals[intervals["dataset"] == dataset]
        baseline = float(subset.loc[subset["row"] == "baseline", "recall"].iloc[0])
        segments = [axes.pop(0) for _ in ranges[dataset]]
        for ax, limits in zip(segments, ranges[dataset], strict=True):
            _draw_rows(ax, subset, y, baseline)
            ax.set_xlim(*limits)
            ax.tick_params(axis="y", length=0)
        # Left-aligned so long names stay on the page when a broken axis narrows the last segment.
        segments[0].set_title(f"{dataset.replace('_', ' ')}\nn = {subset['n_spectra'].iloc[0]:,}", loc="left")
        segments[-1].set_xlabel("Peptide recall")
        if len(segments) == 2:
            segments[0].spines["right"].set_visible(False)
            segments[1].spines["left"].set_visible(False)
            # The narrow outlier segment has room for one tick label.
            segments[0].set_xticks([round(sum(ranges[dataset][0]) / 2, 2)])
            for ax, x in ((segments[0], 1), (segments[1], 0)):
                ax.plot(
                    [x, x],
                    [0, 0],
                    transform=ax.transAxes,
                    marker=[(-1, -1), (1, 1)],
                    markersize=3,
                    color=INK,
                    clip_on=False,
                )
    first = fig.axes[0]
    first.set_ylim(position - 0.5, -0.5)
    first.set_yticks([value for value, _, _ in labels], [text for _, text, _ in labels])
    for tick, (_, _, weight) in zip(first.get_yticklabels(), labels, strict=True):
        tick.set_fontweight(weight)
    return fig
