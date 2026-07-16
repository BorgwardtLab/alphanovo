"""Figure creation, styling, and saving with auto-styled panel iteration.

Ported from MannLabs ``alphapepttools`` ``pl/figure.py`` (whose ``stylize`` is
itself adapted from ``ersilia-os/stylia``):
https://github.com/MannLabs/alphapepttools/blob/main/src/alphapepttools/pl/figure.py

:func:`create_figure` builds a regular grid with journal sizing and editable
vector-text export; :class:`AxisManager` hands out panels sequentially
(``.next()``) or by index (``axm[i]`` / ``axm[i, j]``), styling each on access.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from alphanovo.utils.figures import colors
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, register_manuscript_fonts

config = plot_settings.to_dict()


def stylize(ax: plt.Axes) -> plt.Axes:
    """Apply the house style (palette, grid, ticks) to an axes in place.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to style.

    Returns
    -------
    matplotlib.axes.Axes
        The same axes, styled.
    """
    ax.set_prop_cycle("color", colors.BasePalettes.get("qualitative"))
    ax.grid(visible=True, linewidth=config["linewidths"]["small"])
    ax.xaxis.set_tick_params(width=config["linewidths"]["small"], labelsize=config["axes"]["tick_size"])
    ax.yaxis.set_tick_params(width=config["linewidths"]["small"], labelsize=config["axes"]["tick_size"])
    return ax


def label_axes(  # noqa: PLR0913
    ax: plt.Axes,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    label_parser: Callable | None = None,
    enumeration: str | None = None,
    enumeration_xytext: tuple[float, float] = (-10, 10),
) -> None:
    """Set axis labels/title and an optional top-left panel letter.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to label.
    xlabel, ylabel, title : str, optional
        Labels and title; unchanged when ``None``.
    label_parser : callable, optional
        Applied to each label before setting (e.g. to prettify column names).
    enumeration : str, optional
        Panel letter drawn top-left when given (e.g. ``"A"``).
    enumeration_xytext : tuple of float, optional
        Letter offset in typographic points.

    Example
    -------
    >>> from alphanovo.utils.figures.figure import create_figure, label_axes
    >>> fig, axm = create_figure(figsize=(3, 3))
    >>> label_axes(axm.next(), xlabel="m/z", ylabel="intensity", enumeration="A")
    >>> [t.get_text() for t in fig.axes[0].texts]
    ['A']
    """
    label_parser = label_parser or (lambda x: x)

    if xlabel is not None:
        ax.set_xlabel(label_parser(xlabel), fontsize=config["axes"]["label_size"])
    if ylabel is not None:
        ax.set_ylabel(label_parser(ylabel), fontsize=config["axes"]["label_size"])
    if title is not None:
        ax.set_title(label_parser(title), fontsize=config["axes"]["title_size"])

    if enumeration is not None:
        ax.annotate(
            str(enumeration),
            xy=(0, 1),
            xytext=enumeration_xytext,
            xycoords="axes fraction",
            textcoords="offset points",
            fontsize=config["font_sizes"]["large"],
            ha="right",
        )


def _indexable_axes(axs: plt.Axes | list[plt.Axes] | np.ndarray) -> np.ndarray:
    """Coerce :func:`matplotlib.pyplot.subplots` output to a 2D object array."""
    if not isinstance(axs, plt.Axes | list | np.ndarray):
        raise TypeError("Invalid axes provided")
    if isinstance(axs, plt.Axes):
        axs = np.array([[axs]], dtype=object)
    elif isinstance(axs, list):
        axs = np.array(axs, dtype=object)
    if isinstance(axs, np.ndarray) and axs.ndim == 1:
        axs = np.expand_dims(axs, axis=0)
    return axs


class AxisManager:
    """Iterate and index a regular grid of axes with auto-styling.

    Normalizes the varying return types of :func:`matplotlib.pyplot.subplots`
    into a uniform 2D array and exposes sequential (``.next()``) and random
    (``axm[i]``, ``axm[i, j]``) access; :func:`stylize` runs on every access.

    Example
    -------
    >>> from alphanovo.utils.figures.figure import create_figure
    >>> fig, axm = create_figure(nrows=2, ncols=2, figsize=(4, 4))
    >>> axm.rows, axm.cols
    (2, 2)
    >>> _ = axm.next()
    >>> axm.reset()
    >>> axm.current_i
    0
    """

    def __init__(self, axs: plt.Axes | list[plt.Axes]):
        self.axs = _indexable_axes(axs)
        self.current_i = 0
        self.rows, self.cols = self.axs.shape

    @property
    def _axs_flat(self) -> np.ndarray:
        return self.axs.flatten()

    def __getitem__(self, key: int | tuple[int, int]) -> plt.Axes:
        if isinstance(key, int):
            if key >= len(self._axs_flat):
                raise IndexError(f"Axes index {key} out of bounds")
            ax = self._axs_flat[key]
            self.current_i = key + 1
        else:
            i, j = key
            if i >= self.rows or j >= self.cols:
                raise IndexError(f"Axes index {i}, {j} out of bounds")
            ax = self.axs[i, j]
            self.current_i = i * self.cols + j
        return stylize(ax)

    def reset(self) -> None:
        """Reset the iteration cursor to the first panel."""
        self.current_i = 0

    def next(self) -> plt.Axes:
        """Return the next panel in row-major order, styled.

        Raises
        ------
        StopIteration
            When all panels have been consumed.
        """
        if self.current_i >= len(self._axs_flat):
            raise StopIteration("No more axes available")
        ax = self._axs_flat[self.current_i]
        self.current_i += 1
        return stylize(ax)


def _parse_figsize(figsize: tuple[float, float] | tuple[str, str] | None) -> tuple[float, float]:
    """Resolve ``figsize`` to inches, supporting preset string keys."""
    valid_preset_sizes = config["preset_sizes"]
    if figsize is None:
        return (valid_preset_sizes["1"] / 25.4, valid_preset_sizes["1"] / 25.4)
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
    """Create a regular grid figure with journal sizing and vector-text export.

    Sets ``pdf.fonttype`` / ``ps.fonttype`` to 42 and ``svg.fonttype`` to
    ``"none"`` (editable vector text) and the house line widths, then wraps
    :func:`matplotlib.pyplot.subplots` with ``constrained_layout=True``.
    ``figsize`` string entries resolve to fractions of the manuscript text
    width in millimetres.

    Parameters
    ----------
    nrows, ncols : int, optional
        Grid dimensions.
    figsize : tuple, optional
        ``(width, height)`` in inches, or template-relative preset keys (e.g.
        ``("1", "0.5")``); ``None`` defaults to a full-width square.
    height_ratios, width_ratios : list of float, optional
        Relative row heights / column widths.
    subplots_kwargs, gridspec_kwargs : dict, optional
        Extra arguments for :func:`matplotlib.pyplot.subplots` / gridspec.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    axm : AxisManager
        Manager over the grid's axes.

    Example
    -------
    >>> from alphanovo.utils.figures.figure import create_figure
    >>> fig, axm = create_figure(nrows=1, ncols=3, figsize=("1", "0.5"))
    >>> axm.rows, axm.cols
    (1, 3)
    """
    register_manuscript_fonts()
    plt.rcParams.update(
        {
            **MANUSCRIPT_RCPARAMS,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": config["linewidths"]["medium"],
            "grid.linewidth": config["linewidths"]["small"],
            "xtick.major.width": config["linewidths"]["small"],
            "ytick.major.width": config["linewidths"]["small"],
            "xtick.minor.width": config["linewidths"]["small"],
            "ytick.minor.width": config["linewidths"]["small"],
            "lines.linewidth": config["linewidths"]["medium"],
            "patch.linewidth": config["linewidths"]["medium"],
        }
    )

    figsize = _parse_figsize(figsize)
    subplots_kwargs = {"constrained_layout": True, **(subplots_kwargs or {})}
    gridspec_kwargs = {"width_ratios": width_ratios, "height_ratios": height_ratios, **(gridspec_kwargs or {})}

    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, gridspec_kw=gridspec_kwargs, **subplots_kwargs)
    fig.patch.set_facecolor("white")
    return fig, AxisManager(axs)


def save_figure(
    fig: plt.Figure,
    filename: str,
    output_dir: str | Path,
    dpi: int | None = None,
    transparent: bool = False,  # noqa: FBT001, FBT002
    **kwargs,
) -> None:
    """Save a figure to ``output_dir/filename``, creating the directory.

    Format is inferred from the filename suffix; a ``.pdf`` / ``.svg`` suffix
    yields editable vector output (see :func:`create_figure`). ``dpi`` defaults
    to the configured resolution (300).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    filename : str
        Output filename including extension.
    output_dir : str or pathlib.Path
        Destination directory; created if missing.
    dpi : int, optional
        Raster resolution.
    transparent : bool, optional
        Transparent background.
    **kwargs
        Forwarded to :meth:`matplotlib.figure.Figure.savefig`.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path / filename, dpi=dpi or config["resolution"]["dpi"], transparent=transparent, **kwargs)
