"""Draw a reference-only search beside its AlphaNovo-expanded search as stacked bars.

Each search is one bar of hits, stacked by source: hits the reference supports first, hits that
only the expanded search space explains last. Every segment carries its count in a chosen unit,
inside the segment, past the bar end for the last segment of a bar too thin to hold it, or
beside the column for a column segment too thin to hold it. The
expanded search's bar ends with its change from the reference-only search. Figure 5 draws
horizontal bars, the reference-only search above the expanded one; Figure 4 draws vertical
bars, the reference-only search to the left.
"""

import math
from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.colors import same_color
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox, offset_copy

from alphanovo.utils.figures import layout
from alphanovo.utils.figures.colors import BLUE, INK, MUTED
from alphanovo.utils.figures.units import PT_PER_INCH

SOURCES = (("reference", MUTED), ("AlphaNovo", BLUE))
SEARCHES = ("reference-only", "expanded")
SEARCH_LIMITS = (-0.5, 1.5)


def draw_search_yield(  # noqa: PLR0913
    ax: Axes,
    searches: Sequence[Sequence[float]],
    unit: float,
    suffix: str,
    *,
    sources: Sequence[tuple[str, str]] = SOURCES,
    vertical: bool = False,
) -> list[tuple[Rectangle, Text]]:
    """Stack each search's hits by source and mark the expanded search's change.

    Parameters
    ----------
    ax : Axes
        Destination.
    searches : sequence of sequence of float
        Hit counts of the reference-only search, then of the expanded search, one per source.
    unit : float
        Hits per displayed unit, such as ``1e3``.
    suffix : str
        Unit suffix of each segment label, such as ``"k"``.
    sources : sequence of tuple of (str, str)
        Label and colour of each source, stacked in this order from the axis.
    vertical : bool
        Draw columns from left to right instead of bars from top to bottom.

    Returns
    -------
    list of tuple of (Rectangle, Text)
        Each drawn segment with its label, for :func:`fit_search_yield`.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.search_yield import draw_search_yield
    >>> fig, ax = plt.subplots()
    >>> labelled = draw_search_yield(ax, [[4000, 0], [4100, 900]], 1e3, "k", vertical=True)
    >>> [label.get_text() for _, label in labelled], ax.texts[-1].get_text()
    (['4.00k', '4.10k', '0.90k'], '+25.0%')
    >>> [label.get_text() for label in ax.get_xticklabels()]
    ['reference-only', 'expanded']
    >>> plt.close(fig)
    """
    positions = (0, 1) if vertical else (1, 0)
    draw = ax.bar if vertical else ax.barh
    labelled = []
    for position, counts in zip(positions, searches, strict=True):
        start = 0.0
        for count, (_, color) in zip(counts, sources, strict=True):
            value = count / unit
            if not value:
                continue
            (bar,) = draw(position, value, layout.BAR_HEIGHT, start, color=color)
            text = f"{value:.2f}{suffix}"
            style = {"ha": "center", "va": "center", "color": "white" if color == BLUE else INK}
            if vertical:
                label = ax.text(position, start + value / 2, text, **style)
            else:
                # An offset annotation, so fit_search_yield can queue a label moved past the bar end.
                label = ax.annotate(
                    text, (start + value / 2, position), xytext=(0, 0), textcoords="offset points", **style
                )
            labelled.append((bar, label))
            start += value
    before, after = (sum(counts) for counts in searches)
    change = "undefined" if before == 0 else f"{100 * (after / before - 1):+.1f}%"
    if vertical:
        end, offset, alignment = (
            (positions[1], after / unit),
            (0, layout.BAR_LABEL_PAD_PT),
            {"ha": "center", "va": "bottom"},
        )
    else:
        end, offset, alignment = (after / unit, positions[1]), (layout.BAR_LABEL_PAD_PT, 0), {"va": "center"}
    ax.annotate(change, end, xytext=offset, textcoords="offset points", **alignment)
    longest = max(before, after) / unit
    value_axis, search_axis = (ax.yaxis, ax.xaxis) if vertical else (ax.xaxis, ax.yaxis)
    value_axis.set_ticks([tick for tick in MaxNLocator(3).tick_values(0, longest) if tick <= longest])
    search_axis.set_ticks(positions, list(SEARCHES))
    (ax.set_xlim if vertical else ax.set_ylim)(*SEARCH_LIMITS)
    return labelled


def fit_search_yield(ax: Axes, labelled: list[tuple[Rectangle, Text]], *, vertical: bool = False) -> None:
    """Fit the value axis to the change label, then place every segment label.

    A segment label sits inside its segment when it fits there with its padding. Bars lie end to
    end, so only the last label of a bar can leave its segment: it moves past the bar end, takes
    its segment's colour and precedes the change label of its row, and the value axis widens to
    hold both. Any other bar label that does not fit raises. On columns, such a label moves beside
    its segment, right of the column, and the search axis widens to hold it inside the axes. The
    change label of columns also stays below an axes key that spans it or its column.

    Parameters
    ----------
    ax : Axes
        Placed axes drawn by :func:`draw_search_yield`.
    labelled : list of tuple of (Rectangle, Text)
        Segments with their labels, as :func:`draw_search_yield` returns them.
    vertical : bool
        The bars are columns, so labels must also fit the segment heights.

    Raises
    ------
    ValueError
        If a bar label that is not the last of its bar is wider than its segment with its padding,
        a column label left inside no longer fits, or a label moved beside a column overlaps
        another artist.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.search_yield import draw_search_yield, fit_search_yield
    >>> fig = plt.figure(figsize=(3.0, 3.0))
    >>> ax = fig.add_axes([0.2, 0.1, 0.6, 0.8])
    >>> labelled = draw_search_yield(ax, [[6000, 0], [6000, 100]], 1e3, "k", vertical=True)
    >>> fig.canvas.draw()
    >>> fit_search_yield(ax, labelled, vertical=True)
    >>> [label.get_horizontalalignment() for _, label in labelled]
    ['center', 'center', 'left']
    >>> bool(ax.get_xlim()[1] > 1.5)
    True
    >>> plt.close(fig)
    """
    renderer = ax.figure.canvas.get_renderer()
    padding = layout.BAR_LABEL_PAD_PT * ax.figure.dpi / PT_PER_INCH
    change = next(text for text in ax.texts if text not in {label for _, label in labelled})
    if not vertical:
        _fit_bars(ax, labelled, change, renderer, padding)
        return
    key = ax.get_legend()
    keys = [] if key is None else [key.get_window_extent(renderer)]
    low, high = SEARCH_LIMITS
    ax.set_xlim(low, high)
    _hold_change_label(ax, change, [bar for bar, _ in labelled], keys, renderer)
    beside = offset_copy(ax.transData, fig=ax.figure, x=layout.BAR_LABEL_PAD_PT, units="points")
    moved = []
    for bar, label in labelled:
        inside = "white" if same_color(bar.get_facecolor(), BLUE) else INK
        label.set(x=bar.get_x() + bar.get_width() / 2, ha="center", color=inside, transform=ax.transData)
        if not _fits(bar, label, renderer, padding, vertical=True):
            label.set(x=bar.get_x() + bar.get_width(), ha="left", color=INK, transform=beside)
            moved.append(label)
    ends = [
        low + layout.label_room_limit(ax, bar.get_x() + bar.get_width() - low, label)
        for bar, label in labelled
        if label in moved
    ]
    ax.set_xlim(low, max([high, *ends]))
    _hold_change_label(ax, change, [bar for bar, _ in labelled], keys, renderer)
    others = [artist.get_window_extent(renderer) for pair in labelled for artist in pair]
    others += [change.get_window_extent(renderer), *keys]
    for bar, label in labelled:
        if label not in moved and not _fits(bar, label, renderer, padding, vertical=True):
            raise ValueError(f"Search-yield label {label.get_text()} no longer fits its column")
        if label in moved and sum(label.get_window_extent(renderer).overlaps(other) for other in others) > 1:
            raise ValueError(f"Search-yield label {label.get_text()} beside its column overlaps another")


def _fit_bars(
    ax: Axes, labelled: list[tuple[Rectangle, Text]], change: Text, renderer: RendererBase, padding: float
) -> None:
    """Place bar labels inside their segments and queue a bar's last label that does not fit past the bar end."""
    px_per_pt = ax.figure.dpi / PT_PER_INCH
    row_ends: dict[float, float] = {}
    for bar, label in labelled:
        row = label.xy[1]
        row_ends[row] = max(row_ends.get(row, 0.0), bar.get_x() + bar.get_width())
        label.xy = (bar.get_x() + bar.get_width() / 2, row)
        label.xyann = (0, 0)
        label.set(ha="center", color="white" if same_color(bar.get_facecolor(), BLUE) else INK)
    outside: dict[float, Text] = {}
    while True:
        limit = 0.0
        for row, end in row_ends.items():
            after = [text for text in (outside.get(row), change if change.xy[1] == row else None) if text is not None]
            offset = padding
            for text in after:
                text.xyann = (offset / px_per_pt, 0)
                offset += text.get_window_extent(renderer).width + padding
            limit = max(limit, end / (1 - offset / ax.bbox.width))
        ax.set_xlim(0, limit)
        crowded = [
            (bar, label)
            for bar, label in labelled
            if label not in outside.values() and not _fits(bar, label, renderer, padding, vertical=False)
        ]
        if not crowded:
            return
        for bar, label in crowded:
            row = label.xy[1]
            if row in outside or bar.get_x() + bar.get_width() < row_ends[row]:
                raise ValueError(f"Search-yield label {label.get_text()} does not fit its bar")
            label.xy = (row_ends[row], row)
            label.set(ha="left", color=bar.get_facecolor())
            outside[row] = label


def column_label_room_pt(ax: Axes, labelled: list[tuple[Rectangle, Text]]) -> float:
    """Return how much taller the axes must grow for every column label to fit inside its segment.

    The columns hang from a top that :func:`fit_search_yield` holds a fixed distance below the
    axes top, so growing the axes grows the tallest column by the same height and every segment
    in proportion. Call it after :func:`fit_search_yield`.

    Parameters
    ----------
    ax : Axes
        Axes fitted by :func:`fit_search_yield` with ``vertical=True``.
    labelled : list of tuple of (Rectangle, Text)
        Segments with their labels, as :func:`draw_search_yield` returns them.

    Returns
    -------
    float
        Height in points to add to the axes, rounded up to a whole display pixel, zero when every
        label already fits.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.search_yield import column_label_room_pt, draw_search_yield, fit_search_yield
    >>> fig = plt.figure(figsize=(3.0, 3.0))
    >>> ax = fig.add_axes([0.2, 0.1, 0.6, 0.8])
    >>> labelled = draw_search_yield(ax, [[6000, 0], [6000, 100]], 1e3, "k", vertical=True)
    >>> fig.canvas.draw()
    >>> fit_search_yield(ax, labelled, vertical=True)
    >>> bool(column_label_room_pt(ax, labelled) > 0)
    True
    >>> plt.close(fig)
    """
    renderer = ax.figure.canvas.get_renderer()
    padding = layout.BAR_LABEL_PAD_PT * ax.figure.dpi / PT_PER_INCH
    ratio = max(
        (label.get_window_extent(renderer).height + 2 * padding) / bar.get_window_extent(renderer).height
        for bar, label in labelled
    )
    tallest = max(bar.get_window_extent(renderer).y1 for bar, _ in labelled) - ax.bbox.y0
    return max(0, math.ceil(tallest * (ratio - 1))) * PT_PER_INCH / ax.figure.dpi


def _fits(bar: Rectangle, label: Text, renderer: RendererBase, padding: float, *, vertical: bool) -> bool:
    """Return whether a padded label fits inside its segment, across bars and also along columns."""
    text, segment = label.get_window_extent(renderer), bar.get_window_extent(renderer)
    return text.width + 2 * padding <= segment.width and (not vertical or text.height + 2 * padding <= segment.height)


def _hold_change_label(ax: Axes, change: Text, bars: list[Rectangle], keys: list[Bbox], renderer: RendererBase) -> None:
    """Set the column limit that holds the change label below the axes top and any key above it.

    A key is above the change label when it comes within the label padding of the label or of the
    column under it, so the key also clears the top segment of that column.
    """
    padding = layout.BAR_LABEL_PAD_PT * ax.figure.dpi / PT_PER_INCH
    column = [
        bar.get_window_extent(renderer) for bar in bars if bar.get_x() <= change.xy[0] <= bar.get_x() + bar.get_width()
    ]
    across = Bbox.union([change.get_window_extent(renderer), *column])
    depth = max(
        (ax.bbox.y1 - box.y0 for box in keys if box.x1 + padding > across.x0 and across.x1 + padding > box.x0),
        default=0.0,
    )
    ax.set_ylim(0, layout.label_room_limit(ax, change.xy[1], change, vertical=True, occupied_px=depth))
