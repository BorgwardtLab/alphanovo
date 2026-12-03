"""Draw a reference-only search beside its AlphaNovo-expanded search as stacked bars.

Each search is one bar of hits, stacked by source: hits the reference supports, then hits that
only the expanded search space explains. Every segment carries its count in a chosen unit, and
the expanded search's bar ends with its change from the reference-only search. Figure 5 draws
horizontal bars, the reference-only search above the expanded one; Figure 4 draws vertical
bars, the reference-only search to the left.
"""

from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator

from alphanovo.utils.figures import layout
from alphanovo.utils.figures.colors import BLUE, INK, MUTED
from alphanovo.utils.figures.units import PT_PER_INCH

SOURCES = (("reference", MUTED), ("AlphaNovo", BLUE))
SEARCHES = ("reference-only", "expanded")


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
            centre = (position, start + value / 2) if vertical else (start + value / 2, position)
            label = ax.text(
                *centre,
                f"{value:.2f}{suffix}",
                ha="center",
                va="center",
                color="white" if color == BLUE else INK,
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
    (ax.set_xlim if vertical else ax.set_ylim)(-0.5, 1.5)
    return labelled


def fit_search_yield(ax: Axes, labelled: list[tuple[Rectangle, Text]], *, vertical: bool = False) -> None:
    """Extend the value axis to hold the change label, then require every segment label to fit its bar.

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
        If a segment label and its padding are wider, or for columns taller, than the segment.
    """
    renderer = ax.figure.canvas.get_renderer()
    change = next(text for text in ax.texts if text not in {label for _, label in labelled})
    if vertical:
        ax.set_ylim(0, layout.label_room_limit(ax, change.xy[1], change, vertical=True))
    else:
        ax.set_xlim(0, layout.label_room_limit(ax, change.xy[0], change))
    padding = layout.BAR_LABEL_PAD_PT * ax.figure.dpi / PT_PER_INCH
    for bar, label in labelled:
        text, segment = label.get_window_extent(renderer), bar.get_window_extent(renderer)
        fits = text.width + 2 * padding <= segment.width
        if vertical:
            fits = fits and text.height + 2 * padding <= segment.height
        if not fits:
            raise ValueError(f"Search-yield label {label.get_text()} does not fit its bar")
