"""Measure drawn artwork and place it in points on a fixed page.

Positions are in points from the page's top-left corner, the direction in which titles,
letters and rows are stacked. A figure is placed by drawing it, measuring the room its
ticks, labels and titles take, and resizing the axes until those decorations fit.
"""

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from matplotlib.textpath import text_to_path

from alphanovo.utils.figures.defaults import MAX_FONT_PT, MIN_FONT_PT, plot_settings
from alphanovo.utils.figures.units import PT_PER_INCH

ROW_GAP_PT = 8.0
LEGEND_GAP_PT = 4.0
TILE_GAP_PT = 12.0
LAYOUT_TOLERANCE_PT = 0.01
LAYOUT_PASSES = 8


def text_width(text: str, size: float) -> float:
    """Return the advance width of a single line of text in the current font.

    Parameters
    ----------
    text : str
        Text to measure.
    size : float
        Font size in points.

    Returns
    -------
    float
        Width in points; 0 for an empty string.

    Example
    -------
    >>> from alphanovo.utils.figures.layout import text_width
    >>> text_width("", 6)
    0.0
    >>> text_width("ab", 6) > text_width("a", 6) > 0
    True
    """
    if not text:
        return 0.0
    return text_to_path.get_text_width_height_descent(text, FontProperties(size=size), ismath=False)[0]


def page_size_pt(fig: Figure) -> tuple[float, float]:
    """Return a figure's width and height in points.

    Parameters
    ----------
    fig : Figure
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
    return float(width_in) * PT_PER_INCH, float(height_in) * PT_PER_INCH


def page_point(fig: Figure, x: float, y: float) -> tuple[float, float]:
    """Convert a point from page points to figure fractions.

    Parameters
    ----------
    fig : Figure
        Figure supplying the page size.
    x, y : float
        Distance in points from the page's left and top edges.

    Returns
    -------
    tuple of (float, float)
        The point in figure fractions.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import page_point
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> page_point(fig, 36.0, 18.0)
    (0.25, 0.75)
    >>> plt.close(fig)
    """
    page_w, page_h = page_size_pt(fig)
    return x / page_w, 1 - y / page_h


def page_rect(fig: Figure, left: float, top: float, width: float, height: float) -> list[float]:
    """Convert a box from page points to a figure-fraction ``[x0, y0, width, height]``.

    Parameters
    ----------
    fig : Figure
        Figure supplying the page size.
    left, top : float
        Distance in points from the page's left and top edges to the box.
    width, height : float
        Box size in points.

    Returns
    -------
    list of float
        The box in figure fractions, as ``Figure.add_axes`` and ``Axes.set_position`` take it.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import page_rect
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> page_rect(fig, 36.0, 18.0, 72.0, 36.0)
    [0.25, 0.25, 0.5, 0.5]
    >>> plt.close(fig)
    """
    page_w, page_h = page_size_pt(fig)
    return [left / page_w, 1 - (top + height) / page_h, width / page_w, height / page_h]


def extent_pt(fig: Figure, artists: Sequence[Artist]) -> tuple[float, float, float, float]:
    """Return the union of drawn artists' tight bounding boxes in page points.

    Parameters
    ----------
    fig : Figure
        Figure whose canvas has been drawn.
    artists : sequence of Artist
        Artists to measure.

    Returns
    -------
    tuple of float
        Left, top, right and bottom edges in points from the page's top-left corner.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import extent_pt
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> ax = fig.add_axes([0.25, 0.25, 0.5, 0.5])
    >>> ax.set_axis_off()
    >>> fig.canvas.draw()
    >>> [round(value, 6) for value in extent_pt(fig, [ax])]
    [36.0, 18.0, 108.0, 54.0]
    >>> plt.close(fig)
    """
    renderer = fig.canvas.get_renderer()
    boxes = [artist.get_tightbbox(renderer) for artist in artists]
    scale = PT_PER_INCH / fig.dpi
    _, page_h = page_size_pt(fig)
    return (
        float(min(box.x0 for box in boxes)) * scale,
        page_h - float(max(box.y1 for box in boxes)) * scale,
        float(max(box.x1 for box in boxes)) * scale,
        page_h - float(min(box.y0 for box in boxes)) * scale,
    )


def decorations_pt(ax: Axes) -> tuple[float, float, float, float]:
    """Return the room a drawn axes' ticks, labels, title and texts take beyond its box.

    Parameters
    ----------
    ax : Axes
        Axes on a drawn canvas.

    Returns
    -------
    tuple of float
        Points beyond the left, top, right and bottom edges of the axes box.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import decorations_pt
    >>> fig = plt.figure(figsize=(2.0, 2.0))
    >>> ax = fig.add_axes([0.25, 0.25, 0.5, 0.5])
    >>> _ = ax.set_title("title")
    >>> fig.canvas.draw()
    >>> left, top, right, bottom = decorations_pt(ax)
    >>> top > 0 and left > 0
    True
    >>> plt.close(fig)
    """
    left, top, right, bottom = extent_pt(ax.figure, [ax])
    x0, y0, x1, y1 = (float(value) for value in ax.get_position().extents)
    page_w, page_h = page_size_pt(ax.figure)
    return x0 * page_w - left, (1 - y1) * page_h - top, right - x1 * page_w, bottom - (1 - y0) * page_h


def line_ascent(fig: Figure, size: float) -> float:
    """Return the height from a text line's baseline to the top of its layout box.

    Parameters
    ----------
    fig : Figure
        Figure whose renderer measures the line.
    size : float
        Font size in points.

    Returns
    -------
    float
        Height in points.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import line_ascent
    >>> fig = plt.figure()
    >>> line_ascent(fig, 7) > line_ascent(fig, 6) > 0
    True
    >>> plt.close(fig)
    """
    _, height, descent = fig.canvas.get_renderer().get_text_width_height_descent(
        "lp", FontProperties(size=size), ismath=False
    )
    return (height - descent) * PT_PER_INCH / fig.dpi


def title_baseline_pt(ax: Axes) -> float:
    """Return the first baseline of a drawn axes title.

    Parameters
    ----------
    ax : Axes
        Axes on a drawn canvas, with a title.

    Returns
    -------
    float
        Points below the page top.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import title_baseline_pt
    >>> fig = plt.figure(figsize=(2.0, 2.0))
    >>> ax = fig.add_axes([0.25, 0.25, 0.5, 0.5])
    >>> _ = ax.set_title("title")
    >>> fig.canvas.draw()
    >>> 0 < title_baseline_pt(ax) < 36
    True
    >>> plt.close(fig)
    """
    return extent_pt(ax.figure, [ax.title])[1] + line_ascent(ax.figure, ax.title.get_fontsize())


def letter_lead(fig: Figure) -> float:
    """Return how far a panel letter's line rises above a title line it shares a baseline with.

    Parameters
    ----------
    fig : Figure
        Figure whose renderer measures the lines.

    Returns
    -------
    float
        Height in points.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import letter_lead
    >>> fig = plt.figure()
    >>> letter_lead(fig) > 0
    True
    >>> plt.close(fig)
    """
    return line_ascent(fig, plot_settings.panel_label["size"]) - line_ascent(fig, plot_settings.font_sizes["medium"])


def panel_letter(fig: Figure, left: float, baseline: float, letter: str) -> Text:
    """Write a panel letter in the shared panel-label style.

    Parameters
    ----------
    fig : Figure
        Figure to write on.
    left : float
        Points from the page's left edge to the letter.
    baseline : float
        Points from the page top to the letter's baseline.
    letter : str
        Panel letter.

    Returns
    -------
    Text
        The letter.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import panel_letter
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> text = panel_letter(fig, 0.0, 7.0, "a")
    >>> text.get_text(), text.get_fontweight()
    ('a', 'bold')
    >>> plt.close(fig)
    """
    return fig.text(*page_point(fig, left, baseline), letter, ha="left", va="baseline", **plot_settings.panel_label)


def settle_layout(fig: Figure, place: Callable[[], Sequence[float]]) -> None:
    """Draw and re-place a figure until its placement stops moving, leaving it drawn.

    Parameters
    ----------
    fig : Figure
        Figure to settle.
    place : callable
        Places the artists from the current drawing and returns the placed coordinates in points.

    Raises
    ------
    ValueError
        If ``place`` returns no coordinates.
    RuntimeError
        If the placement still moves by ``LAYOUT_TOLERANCE_PT`` after ``LAYOUT_PASSES`` passes.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import page_rect, settle_layout
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> ax = fig.add_axes([0, 0, 1, 1])
    >>> def place():
    ...     ax.set_position(page_rect(fig, 36.0, 18.0, 72.0, 36.0))
    ...     return [36.0, 18.0, 72.0, 36.0]
    >>> settle_layout(fig, place)
    >>> [round(float(value), 6) for value in ax.get_position().bounds]
    [0.25, 0.25, 0.5, 0.5]
    >>> plt.close(fig)
    """
    previous = None
    for _ in range(LAYOUT_PASSES):
        fig.canvas.draw()
        current = place()
        if not current:
            raise ValueError("place() returned no coordinates to settle")
        if previous is not None and max(abs(new - old) for new, old in zip(current, previous, strict=True)) < (
            LAYOUT_TOLERANCE_PT
        ):
            fig.canvas.draw()
            return
        previous = current
    raise RuntimeError(f"the layout did not settle in {LAYOUT_PASSES} passes")


def _drawn_texts(artist: Artist) -> Iterator[Text]:
    if not artist.get_visible():
        return
    if isinstance(artist, Text) and artist.get_text().strip():
        yield artist
    for child in artist.get_children():
        if isinstance(artist, Axes) and not artist.axison and isinstance(child, Axis):
            continue
        yield from _drawn_texts(child)


def check_artwork(fig: Figure) -> None:
    """Raise when drawn text leaves the 5-7 pt band or any ink leaves the page.

    Parameters
    ----------
    fig : Figure
        Figure whose canvas has been drawn.

    Raises
    ------
    ValueError
        If the figure draws no text, a drawn text is outside ``MIN_FONT_PT``-``MAX_FONT_PT``,
        or the ink extends beyond the page by more than half a pixel.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import check_artwork
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> _ = fig.text(0.5, 0.5, "label", fontsize=6)
    >>> fig.canvas.draw()
    >>> check_artwork(fig)
    >>> _ = fig.text(0.5, 0.2, "large", fontsize=9)
    >>> fig.canvas.draw()
    >>> check_artwork(fig)
    Traceback (most recent call last):
    ValueError: text sizes [6.0, 9.0] leave the 5-7 pt band
    >>> plt.close(fig)
    """
    sizes = sorted({float(text.get_fontsize()) for text in _drawn_texts(fig)})
    if not sizes:
        raise ValueError("the figure draws no text")
    if sizes[0] < MIN_FONT_PT or sizes[-1] > MAX_FONT_PT:
        raise ValueError(f"text sizes {sizes} leave the {MIN_FONT_PT}-{MAX_FONT_PT} pt band")
    ink = fig.get_tightbbox(fig.canvas.get_renderer())
    page_w, page_h = page_size_pt(fig)
    tolerance = 0.5 * PT_PER_INCH / fig.dpi
    left, bottom, right, top = (value * PT_PER_INCH for value in ink.extents)
    if min(left, bottom) < -tolerance or right > page_w + tolerance or top > page_h + tolerance:
        raise ValueError(
            f"ink spans x {left:.2f} to {right:.2f} and y {bottom:.2f} to {top:.2f} pt "
            f"on a {page_w:.2f} x {page_h:.2f} pt page"
        )


def save_artwork(fig: Figure, pdf_path: Path) -> None:
    """Check a figure with :func:`check_artwork`, then write it as a PDF and a PNG preview.

    Parameters
    ----------
    fig : Figure
        Figure to save at its own size.
    pdf_path : Path
        PDF destination; the PNG is written beside it at the export resolution.

    Example
    -------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import save_artwork
    >>> fig = plt.figure(figsize=(1.0, 1.0))
    >>> _ = fig.text(0.5, 0.5, "label", fontsize=6)
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     save_artwork(fig, Path(directory) / "panel.pdf")
    ...     sorted(path.name for path in Path(directory).iterdir())
    ['panel.pdf', 'panel.png']
    >>> plt.close(fig)
    """
    fig.canvas.draw()
    check_artwork(fig)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(pdf_path.with_suffix(".png"), dpi=plot_settings.export["dpi"])
