"""Point-space placement for the plasma figure compositor."""

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

from alphanovo.utils.figures.defaults import plot_settings

POINTS_PER_INCH = 72.0


def page_size_pt(fig: Figure) -> tuple[float, float]:
    """Return a figure's width and height in points."""
    width_in, height_in = fig.get_size_inches()
    width_pt = float(width_in) * POINTS_PER_INCH
    height_pt = float(height_in) * POINTS_PER_INCH
    assert width_pt > 0, "a page must have positive width"
    assert height_pt > 0, "a page must have positive height"
    return width_pt, height_pt


def _rect_fraction(fig: Figure, x: float, y: float, width: float, height: float) -> list[float]:
    page_width_pt, page_height_pt = page_size_pt(fig)
    assert width > 0, "an axes must have positive width"
    assert height > 0, "an axes must have positive height"
    return [x / page_width_pt, y / page_height_pt, width / page_width_pt, height / page_height_pt]


def add_axes_pt(fig: Figure, x: float, y: float, width: float, height: float) -> Axes:
    """Add an axes whose box is measured in points from the page's bottom-left."""
    return fig.add_axes(_rect_fraction(fig, x, y, width, height))


def draw_panel_label(fig: Figure, label: str, x: float, y: float, *, gid: str | None = None) -> Text:
    """Stamp one panel label at a point-space position."""
    assert label, "a panel label must contain text"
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
