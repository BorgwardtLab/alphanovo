"""Place figure content in absolute points on a fixed page.

A composite manuscript figure is a page whose cells have to line up with cells drawn by
other scripts, so its geometry is absolute: a cell that must match another figure's cell
is a size in points, not a fraction of whatever canvas it landed on. Matplotlib places
everything in figure fractions, so every such placement is the same division by the page
size. These helpers do that division once, reading the page from the figure itself, so a
compositor never carries page-size globals into its geometry.

Point coordinates are measured from the bottom-left of the page, matching matplotlib's
figure fractions rather than a top-left origin.
"""

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

from alphanovo.utils.figures.defaults import plot_settings

POINTS_PER_INCH = 72.0


def page_size_pt(fig: Figure) -> tuple[float, float]:
    """Return a figure's width and height in points.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to measure.

    Returns
    -------
    tuple of (float, float)
        Width and height in points.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import page_size_pt
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> page_size_pt(fig)
    (144.0, 72.0)
    >>> plt.close(fig)
    """
    width_in, height_in = fig.get_size_inches()
    return float(width_in) * POINTS_PER_INCH, float(height_in) * POINTS_PER_INCH


def rect_pt(fig: Figure, x: float, y: float, width: float, height: float) -> list[float]:
    """Convert a point-space rectangle to the figure fractions matplotlib wants.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure supplying the page size.
    x, y : float
        Left and bottom edge, in points from the page's bottom-left corner.
    width, height : float
        Rectangle size in points.

    Returns
    -------
    list of float
        ``[x, y, width, height]`` in figure fractions.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import rect_pt
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> rect_pt(fig, 36.0, 18.0, 72.0, 36.0)
    [0.25, 0.25, 0.5, 0.5]
    >>> plt.close(fig)
    """
    page_width_pt, page_height_pt = page_size_pt(fig)
    return [x / page_width_pt, y / page_height_pt, width / page_width_pt, height / page_height_pt]


def add_axes_pt(fig: Figure, x: float, y: float, width: float, height: float) -> Axes:
    """Add an axes whose box is pinned in points.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to add the axes to.
    x, y : float
        Left and bottom edge of the axes box, in points from the page's bottom-left.
    width, height : float
        Axes box size in points.

    Returns
    -------
    matplotlib.axes.Axes
        The new axes.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import add_axes_pt
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> ax = add_axes_pt(fig, 36.0, 18.0, 72.0, 36.0)
    >>> tuple(float(bound) for bound in ax.get_position().bounds)
    (0.25, 0.25, 0.5, 0.5)
    >>> plt.close(fig)
    """
    return fig.add_axes(rect_pt(fig, x, y, width, height))


def set_axes_rect_pt(ax: Axes, x: float, y: float, width: float, height: float) -> None:
    """Move an existing axes onto a point-space rectangle.

    Used to pull axes created by a grid helper onto an absolute cell grid, so a
    composite's cells match the standalone panels they sit beside.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to reposition in place.
    x, y : float
        Left and bottom edge of the axes box, in points from the page's bottom-left.
    width, height : float
        Axes box size in points.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import set_axes_rect_pt
    >>> fig, ax = plt.subplots(figsize=(2.0, 1.0))
    >>> set_axes_rect_pt(ax, 36.0, 18.0, 72.0, 36.0)
    >>> tuple(float(bound) for bound in ax.get_position().bounds)
    (0.25, 0.25, 0.5, 0.5)
    >>> plt.close(fig)
    """
    ax.set_position(rect_pt(ax.get_figure(), x, y, width, height))


def set_axis_xlabel_bottom(fig: Figure, ax: Axes, y: float) -> None:
    """Pin an axes' x label to a shared baseline, centred under its axes box.

    Matplotlib places an x label relative to its own axes, so labels under cells of
    different depths land at different heights. Anchoring them all to one figure-space
    baseline is what makes a row of panels read as a row.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure supplying the coordinate transform.
    ax : matplotlib.axes.Axes
        Axes whose x label moves.
    y : float
        Baseline in figure fractions; the label's bottom edge is placed there.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import set_axis_xlabel_bottom
    >>> fig, ax = plt.subplots()
    >>> _ = ax.set_xlabel("Peptide length")
    >>> set_axis_xlabel_bottom(fig, ax, 0.05)
    >>> ax.xaxis.label.get_verticalalignment()
    'bottom'
    >>> plt.close(fig)
    """
    position = ax.get_position()
    ax.xaxis.set_label_coords(position.x0 + position.width / 2, y, transform=fig.transFigure)
    ax.xaxis.label.set_verticalalignment("bottom")


def set_text_bottom(fig: Figure, text: Text, y: float) -> None:
    """Pin a text's bottom edge to a figure-space baseline, keeping its x position.

    The companion to :func:`set_axis_xlabel_bottom` for labels that are free text rather
    than axis labels, so a hand-placed group label lines up with the axis labels beside it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure supplying the coordinate transform.
    text : matplotlib.text.Text
        Text to move in place. Its transform is rebound to figure fractions.
    y : float
        Baseline in figure fractions.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import set_text_bottom
    >>> fig, ax = plt.subplots()
    >>> label = ax.text(0.5, 0.5, "HLA-I")
    >>> set_text_bottom(fig, label, 0.05)
    >>> label.get_position()[1]
    0.05
    >>> plt.close(fig)
    """
    anchor = text.get_transform().transform(text.get_position())
    x = float(fig.transFigure.inverted().transform(anchor)[0])
    text.set_transform(fig.transFigure)
    text.set_position((x, y))
    text.set_verticalalignment("bottom")


def draw_panel_label(fig: Figure, label: str, x: float, y: float, *, gid: str | None = None) -> Text:
    """Stamp one panel label at a point-space position, in the panel-label style.

    Panel labels are the one element allowed above the 7 pt text ceiling, and the
    style comes from :data:`~alphanovo.utils.figures.defaults.plot_settings` so every
    lettered figure in a paper letters the same way. Panel scripts do not letter
    themselves: this is for the assembly step, which is the only place that knows how the
    panels were finally ordered.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to draw on.
    label : str
        Label text, typically a single letter.
    x, y : float
        Top-left corner of the label, in points from the page's bottom-left.
    gid : str, optional
        Artist GID, so a validator can find the label again after drawing.

    Returns
    -------
    matplotlib.text.Text
        The label.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import draw_panel_label
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> label = draw_panel_label(fig, "a", 2.0, 70.0, gid="panel-label-a")
    >>> label.get_fontsize(), label.get_gid()
    (8.0, 'panel-label-a')
    >>> plt.close(fig)
    """
    page_width_pt, page_height_pt = page_size_pt(fig)
    text = fig.text(
        x / page_width_pt,
        y / page_height_pt,
        label,
        ha="left",
        va="top",
        fontsize=plot_settings.panel_label["size"],
        fontweight=plot_settings.panel_label["weight"],
        fontstyle=plot_settings.panel_label["style"],
    )
    if gid is not None:
        text.set_gid(gid)
    return text
