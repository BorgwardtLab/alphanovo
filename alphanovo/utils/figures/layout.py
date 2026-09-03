"""Measure drawn artwork and place it in points on a fixed page.

Positions are in points from the page's top-left corner, the direction in which titles,
letters and rows are stacked. A figure is placed by drawing it, measuring the room its
ticks, labels and titles take, and resizing the axes until those decorations fit.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.axis import Axis, Tick
from matplotlib.collections import Collection
from matplotlib.colors import to_rgba_array
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.spines import Spine
from matplotlib.text import Text
from matplotlib.textpath import text_to_path
from matplotlib.transforms import Bbox, ScaledTranslation, Transform

from alphanovo.utils.figures.defaults import MAX_FONT_PT, MIN_FONT_PT, plot_settings
from alphanovo.utils.figures.units import PT_PER_INCH

ROW_GAP_PT = 8.0
LEGEND_GAP_PT = 4.0
TILE_GAP_PT = 12.0
BAR_LABEL_PAD_PT = plot_settings.font_sizes["medium"] / 3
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
    """Return the room a drawn axes' ticks, labels, title, texts and spine strokes take beyond its box.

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
    spines = [spine.get_linewidth() / 2 for spine in ax.spines.values() if ax.axison and spine.get_visible()]
    stroke = max(spines, default=0.0)
    return (
        max(x0 * page_w - left, stroke),
        max((1 - y1) * page_h - top, stroke),
        max(right - x1 * page_w, stroke),
        max(bottom - (1 - y0) * page_h, stroke),
    )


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


def key_transform(ax: Axes) -> Transform:
    """Return axes coordinates shifted one legend gap right, so a key anchored at x = 0 clears the y axis.

    Parameters
    ----------
    ax : Axes
        Axes whose key is anchored in axes coordinates.

    Returns
    -------
    Transform
        Pass as ``bbox_transform`` with ``bbox_to_anchor=(0, 1)`` and ``loc="upper left"``.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import LEGEND_GAP_PT, key_transform
    >>> fig = plt.figure(figsize=(2.0, 1.0), dpi=72)
    >>> ax = fig.add_axes([0.25, 0.25, 0.5, 0.5])
    >>> x, _ = key_transform(ax).transform((0, 1))
    >>> round(float(x - ax.bbox.x0), 6) == LEGEND_GAP_PT
    True
    >>> plt.close(fig)
    """
    return ax.transAxes + ScaledTranslation(LEGEND_GAP_PT / PT_PER_INCH, 0, ax.figure.dpi_scale_trans)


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


def write_panel_letters(
    fig: Figure,
    axes: Mapping[str, Axes],
    letters: Mapping[str, float],
    rows: Sequence[tuple[str, str]],
) -> None:
    """Write each row of panel letters on the title baseline of the row's reference axes.

    Parameters
    ----------
    fig : Figure
        Figure to write on.
    axes : mapping of str to Axes
        Axes by panel name.
    letters : mapping of str to float
        Points from the page's left edge to each letter.
    rows : sequence of tuple
        The letters of one row and the name of the axes whose title sets their baseline.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import write_panel_letters
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> ax = fig.add_axes([0.2, 0.2, 0.6, 0.5])
    >>> _ = ax.set_title("title")
    >>> fig.canvas.draw()
    >>> write_panel_letters(fig, {"left": ax}, {"a": 0.0, "b": 72.0}, [("ab", "left")])
    >>> sorted(text.get_text() for text in fig.texts)
    ['a', 'b']
    >>> plt.close(fig)
    """
    for row, reference in rows:
        baseline = title_baseline_pt(axes[reference])
        for letter in row:
            panel_letter(fig, letters[letter], baseline, letter)


def place_axes(fig: Figure, axes: Mapping[str, Axes], boxes: Mapping[str, Sequence[float]]) -> list[float]:
    """Move every axes into its box and return the coordinates of all boxes for :func:`settle_layout`.

    Parameters
    ----------
    fig : Figure
        Figure holding the axes.
    axes : mapping of str to Axes
        Axes by panel name. Every axes needs a box.
    boxes : mapping of str to sequence of float
        Left, top, width and height in points by panel name. A box without axes, such as room
        kept for a schematic placed later, is returned but not filled.

    Returns
    -------
    list of float
        The coordinates of every box, in box order.
    """
    for name, ax in axes.items():
        ax.set_position(page_rect(fig, *boxes[name]))
    return [value for box in boxes.values() for value in box]


def columns(
    width: float, gap: float, cells: Sequence[tuple[float, float, float | None, float]]
) -> list[tuple[float, float, float]]:
    """Split a row into cells that each hold their measured room around a fixed or weighted box.

    Parameters
    ----------
    width : float
        Row width in points.
    gap : float
        Points between neighbouring cells.
    cells : sequence of tuple
        For each cell: the room its decorations take left and right of its box, a fixed box
        width or ``None``, and the weight that shares the remaining width among unfixed boxes.

    Returns
    -------
    list of tuple of (float, float, float)
        For each cell: its left edge, its box's left edge and its box width, in points.

    Example
    -------
    >>> from alphanovo.utils.figures.layout import columns
    >>> columns(100.0, 10.0, [(5.0, 0.0, None, 1.0), (0.0, 0.0, 20.0, 0.0)])
    [(0.0, 5.0, 65.0), (80.0, 80.0, 20.0)]
    """
    rooms = sum(left + right for left, right, _, _ in cells) + gap * (len(cells) - 1)
    fixed = sum(box for _, _, box, _ in cells if box is not None)
    unit = (width - rooms - fixed) / sum(weight for _, _, box, weight in cells if box is None)
    placed, cursor = [], 0.0
    for left, right, box, weight in cells:
        box_width = box if box is not None else weight * unit
        placed.append((cursor, cursor + left, box_width))
        cursor += left + box_width + right + gap
    return placed


def label_room_limit(ax: Axes, end: float, label: Text) -> float:
    """Return the x-axis upper limit from zero that leaves room for a label after a bar end.

    Parameters
    ----------
    ax : Axes
        Axes at its final size.
    end : float
        Bar end in data units.
    label : Text
        Label drawn after the bar end, padded by ``BAR_LABEL_PAD_PT`` on both sides.

    Returns
    -------
    float
        Upper x limit at which the padded label ends at the right edge of the axes.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import label_room_limit
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
    >>> label = ax.text(40, 0, "40")
    >>> fig.canvas.draw()
    >>> bool(label_room_limit(ax, 40, label) > 40)
    True
    >>> plt.close(fig)
    """
    padding = BAR_LABEL_PAD_PT * ax.figure.dpi / PT_PER_INCH
    width = label.get_window_extent(ax.figure.canvas.get_renderer()).width
    return end / (1 - (width + 2 * padding) / ax.bbox.width)


def fit_bar_labels(ax: Axes) -> None:
    """Widen a horizontal bar chart from zero until every bar-end label fits inside the axes.

    Parameters
    ----------
    ax : Axes
        Axes at its final size whose patches are the bars and whose texts are their labels,
        in the same order, as ``Axes.bar_label`` with ``BAR_LABEL_PAD_PT`` padding leaves them.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.layout import BAR_LABEL_PAD_PT, fit_bar_labels
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
    >>> _ = ax.bar_label(ax.barh([0, 1], [10, 40]), fmt="%d", padding=BAR_LABEL_PAD_PT)
    >>> fit_bar_labels(ax)
    >>> bool(ax.get_xlim()[1] > 40)
    True
    >>> plt.close(fig)
    """
    ax.figure.canvas.draw()
    right = max(label_room_limit(ax, bar.get_width(), label) for bar, label in zip(ax.patches, ax.texts, strict=True))
    ax.set_xlim(0, right)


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


def _drawn(artist: Artist) -> Iterator[Artist]:
    """Yield ``artist`` and its drawn descendants.

    Axes turned off draw no axis or spines, and an axis draws only the ticks inside its view interval.
    """
    if not artist.get_visible():
        return
    yield artist
    if isinstance(artist, Axis):
        low, high = sorted(artist.get_view_interval())
    for child in artist.get_children():
        if isinstance(artist, Axes) and not artist.axison and isinstance(child, Axis | Spine):
            continue
        if isinstance(artist, Axis) and isinstance(child, Tick) and not low <= child.get_loc() <= high:
            continue
        yield from _drawn(child)


def _stroke_width(artist: Artist) -> float:
    """Widest stroke an artist draws, in points; 0 for fills, invisible edges and unstroked artists."""
    if isinstance(artist, Line2D):
        line = artist.get_linewidth() if artist.get_linestyle() not in {"None", "none", "", " "} else 0.0
        marker = artist.get_markeredgewidth() if artist.get_marker() not in {"None", "none", "", " ", None} else 0.0
        return max(line, marker)
    if isinstance(artist, Patch | Collection):
        edges = to_rgba_array(artist.get_edgecolor())
        widths = np.atleast_1d(artist.get_linewidth())
        if not len(edges) or not edges[:, 3].any():
            return 0.0
        return float(widths.max(initial=0.0))
    return 0.0


def _strokes(fig: Figure) -> list[tuple[float, Bbox]]:
    """Draw the figure and return each stroked artist's widest line and its clipped extent, in pixels.

    Bounding boxes measure patches, lines and collections by their paths, so a border centred on the
    page edge measures as inside while half of its width is cut. Each extent is therefore padded by
    half the artist's widest stroke.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    strokes = []
    for artist in _drawn(fig):
        width = _stroke_width(artist)
        if width <= 0:
            continue
        extent = artist.get_tightbbox(renderer)
        if extent is not None:
            strokes.append((width, extent.padded(renderer.points_to_pixels(width) / 2)))
    return strokes


def check_artwork(fig: Figure) -> None:
    """Draw a figure and raise when text leaves the 5-7 pt band or any ink or stroke leaves the page.

    Parameters
    ----------
    fig : Figure
        Figure to draw and check.

    Raises
    ------
    ValueError
        If the figure draws no text, a drawn text is outside ``MIN_FONT_PT``-``MAX_FONT_PT``,
        the ink extends beyond the page by more than half a pixel, or a stroke, including half
        its line width, runs past the page edge.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from matplotlib.patches import Rectangle
    >>> from alphanovo.utils.figures.layout import check_artwork
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> _ = fig.text(0.5, 0.5, "label", fontsize=6)
    >>> check_artwork(fig)
    >>> _ = fig.text(0.5, 0.2, "large", fontsize=9)
    >>> check_artwork(fig)
    Traceback (most recent call last):
    ValueError: text sizes [6.0, 9.0] leave the 5-7 pt band
    >>> plt.close(fig)
    >>> fig = plt.figure(figsize=(2.0, 1.0))
    >>> _ = fig.text(0.5, 0.5, "label", fontsize=6)
    >>> border = Rectangle((0, 0), 0.5, 0.5, fill=False, edgecolor="black", linewidth=0.5, transform=fig.transFigure)
    >>> _ = fig.add_artist(border)
    >>> check_artwork(fig)
    Traceback (most recent call last):
    ValueError: a 0.50 pt stroke spans x -0.25 to 72.25 and y -0.25 to 36.25 pt on a 144.00 x 72.00 pt page
    >>> plt.close(fig)
    """
    strokes = _strokes(fig)
    sizes = sorted(
        {
            float(artist.get_fontsize())
            for artist in _drawn(fig)
            if isinstance(artist, Text) and artist.get_text().strip()
        }
    )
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
    for width, extent in strokes:
        left, bottom, right, top = (value * PT_PER_INCH / fig.dpi for value in extent.extents)
        if (
            min(left, bottom) < -LAYOUT_TOLERANCE_PT
            or right > page_w + LAYOUT_TOLERANCE_PT
            or top > page_h + LAYOUT_TOLERANCE_PT
        ):
            raise ValueError(
                f"a {width:.2f} pt stroke spans x {left:.2f} to {right:.2f} and y {bottom:.2f} to {top:.2f} pt "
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
    check_artwork(fig)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(pdf_path.with_suffix(".png"), dpi=plot_settings.export["dpi"])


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
