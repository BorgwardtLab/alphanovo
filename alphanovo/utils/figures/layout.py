"""Measure and place fixed-canvas manuscript artwork in points."""

from collections.abc import Callable, Sequence
from pathlib import Path

from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from matplotlib.textpath import text_to_path
from matplotlib.transforms import Affine2D, ScaledTranslation, Transform

from alphanovo.utils.figures.defaults import MAX_FONT_PT, MIN_FONT_PT, plot_settings

LETTER_SIZE = plot_settings.font_sizes["large"]
ROW_GAP_PT = 8.0
LEGEND_GAP_PT = 4.0
TILE_GAP_PT = 12.0
LAYOUT_TOLERANCE_PT = 0.01
LAYOUT_PASSES = 8
PAGE_TOLERANCE_PT = 0.5 * 72 / plot_settings.resolution["dpi"]


def text_width(text: str, size: float) -> float:
    """Advance width of ``text`` in points at ``size``, in the current font."""
    if not text:
        return 0.0
    return text_to_path.get_text_width_height_descent(text, FontProperties(size=size), ismath=False)[0]


def _page_pt(fig: Figure) -> tuple[float, float]:
    return float(fig.get_figwidth()) * 72, float(fig.get_figheight()) * 72


def page_point(fig: Figure, x: float, y: float) -> tuple[float, float]:
    """Figure-fraction coordinates of a point given in points from the page's top-left corner."""
    page_w, page_h = _page_pt(fig)
    return x / page_w, 1 - y / page_h


def page_rect(fig: Figure, left: float, top: float, width: float, height: float) -> list[float]:
    """Figure-fraction rectangle of a box given in points from the page's top-left corner."""
    page_w, page_h = _page_pt(fig)
    return [left / page_w, 1 - (top + height) / page_h, width / page_w, height / page_h]


def extent_pt(fig: Figure, artists: list[Artist]) -> tuple[float, float, float, float]:
    """Union bounding box of drawn artists as left, top, right, bottom in points from the page's top left."""
    renderer = fig.canvas.get_renderer()
    boxes = [artist.get_tightbbox(renderer) for artist in artists]
    scale = 72 / fig.dpi
    _, height = _page_pt(fig)
    return (
        float(min(box.x0 for box in boxes)) * scale,
        height - float(max(box.y1 for box in boxes)) * scale,
        float(max(box.x1 for box in boxes)) * scale,
        height - float(min(box.y0 for box in boxes)) * scale,
    )


def decorations_pt(ax: Axes) -> tuple[float, float, float, float]:
    """Room the drawn axes' ticks, labels, title and texts take beyond its box: left, top, right, bottom, in points."""
    left, top, right, bottom = extent_pt(ax.figure, [ax])
    x0, y0, x1, y1 = (float(value) for value in ax.get_position().extents)
    page_w, page_h = _page_pt(ax.figure)
    return x0 * page_w - left, (1 - y1) * page_h - top, right - x1 * page_w, bottom - (1 - y0) * page_h


def line_ascent(fig: Figure, size: float) -> float:
    """Height in points from a text line's baseline to the top of its layout box."""
    _, height, descent = fig.canvas.get_renderer().get_text_width_height_descent(
        "lp", FontProperties(size=size), ismath=False
    )
    return (height - descent) * 72 / fig.dpi


def title_baseline_pt(ax: Axes) -> float:
    """First baseline of the axes title in points below the page top, once the canvas is drawn."""
    return extent_pt(ax.figure, [ax.title])[1] + line_ascent(ax.figure, ax.title.get_fontsize())


def letter_lead(fig: Figure) -> float:
    """Height in points a panel letter's line rises above the first title line it is level with."""
    return line_ascent(fig, LETTER_SIZE) - line_ascent(fig, plot_settings.font_sizes["medium"])


def panel_letter(fig: Figure, left: float, baseline: float, letter: str) -> Text:
    """Write a bold panel letter from ``left`` points on a baseline ``baseline`` points below the page top."""
    return fig.text(
        *page_point(fig, left, baseline),
        letter,
        fontsize=LETTER_SIZE,
        fontweight=plot_settings.panel_label["weight"],
        ha="left",
        va="baseline",
    )


def points_transform(ax: Axes, x: float = 0.0, y: float = 0.0) -> Transform:
    """Coordinates in points from the axes-fraction anchor ``(x, y)``, following the axes and the dpi."""
    return Affine2D().scale(1 / 72) + ax.figure.dpi_scale_trans + ScaledTranslation(x, y, ax.transAxes)


def settle_layout(fig: Figure, place: Callable[[], Sequence[float]]) -> None:
    """Draw the figure and re-place its artists until the layout moves less than LAYOUT_TOLERANCE_PT."""
    previous = None
    for _ in range(LAYOUT_PASSES):
        fig.canvas.draw()
        current = place()
        if previous is not None and max(abs(new - old) for new, old in zip(current, previous, strict=True)) < (
            LAYOUT_TOLERANCE_PT
        ):
            return
        previous = current
    raise RuntimeError(f"the layout did not settle in {LAYOUT_PASSES} passes")


def check_artwork(fig: Figure) -> None:
    """Raise when a drawn text leaves the 5-7 pt band or any ink leaves the page."""
    sizes = sorted(
        {float(text.get_fontsize()) for text in fig.findobj(Text) if text.get_visible() and text.get_text().strip()}
    )
    if sizes[0] < MIN_FONT_PT or sizes[-1] > MAX_FONT_PT:
        raise ValueError(f"text sizes {sizes} leave the {MIN_FONT_PT}-{MAX_FONT_PT} pt band")
    ink = fig.get_tightbbox(fig.canvas.get_renderer())
    page_w, page_h = _page_pt(fig)
    left, bottom, right, top = (value * 72 for value in ink.extents)
    if min(left, bottom) < -PAGE_TOLERANCE_PT or right > page_w + PAGE_TOLERANCE_PT or top > page_h + PAGE_TOLERANCE_PT:
        raise ValueError(
            f"ink spans x {left:.2f} to {right:.2f} and y {bottom:.2f} to {top:.2f} pt "
            f"on a {page_w:.2f} x {page_h:.2f} pt page"
        )


def save_artwork(fig: Figure, pdf_path: Path) -> None:
    """Draw the figure, check it with :func:`check_artwork`, then write it as a PDF and a PNG."""
    fig.canvas.draw()
    check_artwork(fig)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path)
    fig.savefig(pdf_path.with_suffix(".png"), dpi=plot_settings.resolution["dpi"])
