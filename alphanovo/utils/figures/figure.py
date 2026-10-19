"""Figure creation and styling helpers built on alphapepttools."""

from io import BytesIO
from typing import cast

import matplotlib.pyplot as plt
from alphapepttools.pl.figure import AxisManager, label_axes, save_figure, stylize
from alphapepttools.pl.figure import create_figure as _create_figure
from matplotlib.artist import Artist

from alphanovo.utils.figures.colors import INK
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font

__all__ = [
    "AxisManager",
    "apply_panel_style",
    "create_figure",
    "label_axes",
    "legend_layer",
    "save_figure",
    "stylize",
]


def apply_panel_style() -> None:
    """Apply the fixed-canvas manuscript style, with editable system Arimo text."""
    assert_manuscript_font()
    plt.rcParams.update(MANUSCRIPT_RCPARAMS)
    plt.rcParams.update(
        {
            "font.size": plot_settings.font_sizes["medium"],
            "axes.titlesize": plot_settings.font_sizes["medium"],
            "axes.labelsize": plot_settings.font_sizes["large"],
            "axes.titleweight": "normal",
            "axes.titlecolor": INK,
            "axes.titlepad": 3,
            "axes.labelpad": 2,
            "axes.linewidth": plot_settings.linewidths["medium"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "lines.linewidth": plot_settings.linewidths["large"],
            "patch.linewidth": plot_settings.linewidths["medium"],
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.width": plot_settings.linewidths["medium"],
            "ytick.major.width": plot_settings.linewidths["medium"],
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "legend.frameon": False,
            "legend.handlelength": 1.2,
            "legend.handletextpad": 0.4,
            "legend.columnspacing": 0.8,
            "legend.labelspacing": 0.5,
            "legend.borderpad": 0,
            "legend.borderaxespad": 0,
            "savefig.dpi": plot_settings.resolution["dpi"],
            "savefig.bbox": None,
            "svg.hashsalt": "alphanovo",
            "text.color": INK,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )


def legend_layer(
    handles: list[Artist], size_inches: tuple[float, float], anchor: tuple[float, float], **kwargs
) -> dict[str, BytesIO | bytes]:
    """Render a legend as editable PDF/SVG bytes at its measured physical size.

    Separate layers preserve backend text and marker placement when composed
    into a larger page. Legend spacing uses the active shared panel style.
    """
    fig = plt.figure(figsize=size_inches, dpi=plot_settings.resolution["dpi"])
    fig.patch.set_alpha(0)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=anchor, bbox_transform=fig.transFigure, **kwargs)
    pdf, svg = BytesIO(), BytesIO()
    fig.savefig(pdf, format="pdf", bbox_inches=None, transparent=True)
    fig.savefig(svg, format="svg", bbox_inches=None, transparent=True)
    plt.close(fig)
    return {"pdf": pdf, "svg": svg.getvalue()}


def _parse_figsize(figsize: tuple[float, float] | tuple[str, str] | None = None) -> tuple[float, float]:
    valid_preset_sizes = plot_settings.preset_sizes
    if figsize is None:
        # Widest legal figure; a square at 183 mm would exceed the 170 mm ceiling.
        width_mm = valid_preset_sizes["double"]
        return (width_mm / 25.4, min(width_mm, plot_settings.max_figure_height_mm) / 25.4)
    if isinstance(figsize[0], str) and isinstance(figsize[1], str):
        try:
            return (valid_preset_sizes[figsize[0]] / 25.4, valid_preset_sizes[figsize[1]] / 25.4)
        except KeyError as e:
            raise ValueError(f"Invalid preset keys {figsize[0]!r}, {figsize[1]!r}") from e
    if isinstance(figsize[0], int | float) and isinstance(figsize[1], int | float):
        return (figsize[0], figsize[1])
    raise ValueError("figsize must be a tuple of two preset keys or two numbers")


def create_figure(  # noqa: PLR0913
    nrows: int = 1,
    ncols: int = 1,
    figsize: tuple[float, float] | tuple[str, str] | None = None,
    height_ratios: list[float] | None = None,
    width_ratios: list[float] | None = None,
    subplots_kwargs: dict | None = None,
    gridspec_kwargs: dict | None = None,
) -> tuple[plt.Figure, AxisManager]:
    """Create an auto-styled figure using alphapepttools with manuscript presets."""
    plt.rcParams.update(MANUSCRIPT_RCPARAMS)
    assert_manuscript_font()
    return cast(
        "tuple[plt.Figure, AxisManager]",
        _create_figure(
            nrows=nrows,
            ncols=ncols,
            figsize=_parse_figsize(figsize),
            height_ratios=height_ratios,
            width_ratios=width_ratios,
            subplots_kwargs=subplots_kwargs,
            gridspec_kwargs=gridspec_kwargs,
        ),
    )
