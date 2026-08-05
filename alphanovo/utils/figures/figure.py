"""Figure creation and styling helpers built on alphapepttools."""

from typing import cast

import matplotlib.pyplot as plt
from alphapepttools.pl.figure import AxisManager, label_axes, save_figure, stylize
from alphapepttools.pl.figure import create_figure as _create_figure

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, register_manuscript_fonts

__all__ = ["AxisManager", "create_figure", "label_axes", "save_figure", "stylize"]


def _parse_figsize(figsize: tuple[float, float] | tuple[str, str] | None = None) -> tuple[float, float]:
    """Resolve Nature column-width presets to inches before delegating upstream."""
    valid_preset_sizes = plot_settings.preset_sizes
    if figsize is None:
        # Widest legal figure. The height is the 170 mm ceiling rather than a
        # square, which at the double-column width would run past it.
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
    register_manuscript_fonts()
    plt.rcParams.update(MANUSCRIPT_RCPARAMS)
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
