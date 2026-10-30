"""Stroke and uniform tick-label checks for benchmark composites.

Normalizers adjust artists to the shared settings; validators report violations.
General text-size and canvas checks live in ``layout.check_artwork``.
"""

import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import Collection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from alphanovo.utils.figures.defaults import (
    MAX_LINEWIDTH_PT,
    MIN_FONT_PT,
    MIN_LINEWIDTH_PT,
    plot_settings,
)

# Matplotlib spells "no stroke" and "no marker" several ways, and an invisible artist has
# no width to hold to the band.
NO_STROKE_STYLE = ("", " ", "None", "none", None)


def _clamp_stroke(width: float) -> float | None:
    """Return a configured replacement width if the stroke is outside the allowed range."""
    if width < MIN_LINEWIDTH_PT:
        return plot_settings.linewidths["small"]
    if width > MAX_LINEWIDTH_PT:
        return plot_settings.linewidths["large"]
    return None


def _normalize_line_stroke(line: Line2D) -> None:
    """Clamp a line's stroke and marker edge into the band, ignoring absent ones."""
    if line.get_linestyle() not in NO_STROKE_STYLE:
        clamped = _clamp_stroke(line.get_linewidth())
        if clamped is not None:
            line.set_linewidth(clamped)
    if line.get_marker() not in NO_STROKE_STYLE:
        clamped = _clamp_stroke(line.get_markeredgewidth())
        if clamped is not None:
            line.set_markeredgewidth(clamped)


def normalize_figure_strokes(fig: Figure) -> None:
    """Normalize line, tick, grid, and figure-legend strokes.

    Ticks and gridlines use the smallest configured width. Line strokes and
    marker edges outside the allowed range use a configured replacement width.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to normalize in place.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.bands import normalize_figure_strokes
    >>> fig, ax = plt.subplots()
    >>> line, = ax.plot([0, 1], [0, 1], linewidth=4.0)
    >>> normalize_figure_strokes(fig)
    >>> line.get_linewidth()
    0.83
    >>> plt.close(fig)
    """
    for ax in fig.axes:
        ax.tick_params(axis="both", which="both", width=plot_settings.linewidths["small"])
        for gridline in (*ax.get_xgridlines(), *ax.get_ygridlines()):
            gridline.set_linewidth(plot_settings.linewidths["small"])
        for line in ax.lines:
            _normalize_line_stroke(line)
    for legend in fig.legends:
        for line in legend.get_lines():
            _normalize_line_stroke(line)


def normalize_tick_label_sizes(fig: Figure, size_pt: float = MIN_FONT_PT) -> None:
    """Set every tick label on a figure to one point size.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to normalize in place.
    size_pt : float, optional
        Point size for major and minor tick labels on both axes. Defaults to 5 pt.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.bands import normalize_tick_label_sizes
    >>> fig, ax = plt.subplots()
    >>> normalize_tick_label_sizes(fig)
    >>> {label.get_fontsize() for label in ax.get_xticklabels()}
    {5.0}
    >>> plt.close(fig)
    """
    for ax in fig.axes:
        ax.tick_params(axis="both", which="both", labelsize=size_pt)


def artist_stroke_widths(artist: Artist) -> list[tuple[str, float]]:
    """Report nonzero line, marker, patch, and collection stroke widths.

    Absent line styles, absent markers, and fully transparent patch or collection
    edges are excluded.

    Parameters
    ----------
    artist : matplotlib.artist.Artist
        Artist to inspect.

    Returns
    -------
    list of tuple of (str, float)
        ``(kind, width_pt)`` pairs, where ``kind`` is ``line``, ``marker``, ``patch``
        or ``collection``. Empty for artists that paint no stroke.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.bands import artist_stroke_widths
    >>> fig, ax = plt.subplots()
    >>> line, = ax.plot([0, 1], [0, 1], linewidth=0.5, linestyle="none")
    >>> artist_stroke_widths(line)
    []
    >>> plt.close(fig)
    """
    if isinstance(artist, Line2D):
        widths = []
        if artist.get_linestyle() not in NO_STROKE_STYLE and artist.get_linewidth() > 0:
            widths.append(("line", float(artist.get_linewidth())))
        if artist.get_marker() not in NO_STROKE_STYLE and artist.get_markeredgewidth() > 0:
            widths.append(("marker", float(artist.get_markeredgewidth())))
        return widths
    if isinstance(artist, Patch):
        edgecolor = np.asarray(artist.get_edgecolor())
        if edgecolor.size == 4 and edgecolor[-1] > 0 and artist.get_linewidth() > 0:
            return [("patch", float(artist.get_linewidth()))]
    if isinstance(artist, Collection):
        edgecolors = np.asarray(artist.get_edgecolors())
        if edgecolors.size and np.any(edgecolors[:, -1] > 0):
            return [("collection", float(width)) for width in artist.get_linewidths() if width > 0]
    return []


def validate_stroke_widths(fig: Figure) -> None:
    """Raise unless every visible stroke on a figure sits in the 0.25-1 pt band.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered figure to check.

    Raises
    ------
    AssertionError
        If any visible artist paints a stroke outside the band. The message names the
        first ten offenders with their artist type, stroke kind and width.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.bands import validate_stroke_widths
    >>> fig, ax = plt.subplots()
    >>> _ = ax.plot([0, 1], [0, 1], linewidth=4.0)
    >>> try:
    ...     validate_stroke_widths(fig)
    ... except AssertionError as error:
    ...     print(str(error).split(":")[0])
    strokes outside the 0.25-1 pt range
    >>> plt.close(fig)
    """
    violations = []
    for artist in fig.findobj():
        if not artist.get_visible():
            continue
        for kind, width in artist_stroke_widths(artist):
            if width < MIN_LINEWIDTH_PT or width > MAX_LINEWIDTH_PT:
                label = artist.get_label() if hasattr(artist, "get_label") else ""
                violations.append((type(artist).__name__, kind, label, width))
    if violations:
        raise AssertionError(f"strokes outside the 0.25-1 pt range: {violations[:10]}")


def validate_tick_label_sizes(fig: Figure, size_pt: float = MIN_FONT_PT) -> None:
    """Raise unless every visible tick label on a figure uses one point size.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered figure to check.
    size_pt : float, optional
        The single size every tick label must use. Defaults to the 5 pt floor.

    Raises
    ------
    AssertionError
        If the visible tick labels use any other size, or more than one size.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.bands import normalize_tick_label_sizes, validate_tick_label_sizes
    >>> fig, ax = plt.subplots()
    >>> _ = ax.plot([0, 1], [0, 1])
    >>> normalize_tick_label_sizes(fig)
    >>> validate_tick_label_sizes(fig)
    >>> plt.close(fig)
    """
    tick_sizes = {
        float(label.get_fontsize())
        for ax in fig.axes
        for axis in (ax.xaxis, ax.yaxis)
        for minor in (False, True)
        for label in axis.get_ticklabels(minor=minor)
        if label.get_visible() and label.get_text()
    }
    if tick_sizes != {float(size_pt)}:
        raise AssertionError(f"cell tick labels are not uniformly {size_pt} pt: {sorted(tick_sizes)}")
