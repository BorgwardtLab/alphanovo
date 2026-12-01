"""Stroke and uniform tick-label checks for benchmark composites.

General text-size and canvas checks live in ``layout.check_artwork``.
"""

from matplotlib.figure import Figure

from alphanovo.utils.figures.defaults import MAX_LINEWIDTH_PT, MIN_FONT_PT, MIN_LINEWIDTH_PT
from alphanovo.utils.figures.layout import artist_stroke_widths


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
