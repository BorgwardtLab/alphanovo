"""Fixed-canvas publication figures using the shared project settings."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from cycler import cycler
from matplotlib import font_manager
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.axis import Axis

from alphanovo.utils.figures.colors import INK, BasePalettes
from alphanovo.utils.figures.defaults import plot_settings

__all__ = [
    "AxisManager",
    "apply_panel_style",
    "create_figure",
    "draw_violins",
    "label_axes",
    "legend_layer",
    "percent_ticks",
    "save_figure",
    "stylize",
    "thousands_ticks",
]

MANUSCRIPT_FONT_FAMILY = "Arimo"
MANUSCRIPT_FONT_URL = "https://fonts.google.com/specimen/Arimo"
VIOLIN_ALPHA = 0.18
VIOLIN_BANDWIDTH_ADJUST = 0.7
VIOLIN_BOX_WIDTH = 0.42
VIOLIN_WHISKER_PERCENTILES = (5, 95)
SWARM_MARKER_PT = 1.5
SWARM_ALPHA = 0.55


def assert_manuscript_font() -> None:
    """Require Matplotlib to resolve bold Arimo labels to a face of weight 600 or greater."""
    for font_path in font_manager.findSystemFonts():
        if Path(font_path).stem.startswith(MANUSCRIPT_FONT_FAMILY):
            font_manager.fontManager.addfont(font_path)
    installed = {font.name for font in font_manager.fontManager.ttflist}
    assert MANUSCRIPT_FONT_FAMILY in installed, (
        f"{MANUSCRIPT_FONT_FAMILY} is not installed. Install it system-wide: {MANUSCRIPT_FONT_URL}"
    )
    bold = font_manager.FontProperties(family=MANUSCRIPT_FONT_FAMILY, style="normal", weight="bold")
    path = font_manager.findfont(bold, fallback_to_default=False)
    face = font_manager.ttfFontProperty(font_manager.get_font(path))
    assert int(face.weight) >= 600, (
        f"Install an upright {MANUSCRIPT_FONT_FAMILY} Bold face of weight 600 or greater. "
        f"Matplotlib selected {path} (style {face.style}, weight {face.weight})."
    )


def _rcparams() -> dict:
    """Resolve active settings at call time rather than at import."""
    axes, legend = plot_settings.axes, plot_settings.legend
    rc = {
        "font.family": "sans-serif",
        # No fallback: missing Arimo must fail instead of silently changing metrics.
        "font.sans-serif": [MANUSCRIPT_FONT_FAMILY],
        # Map every math family to Arimo; stixsans otherwise mixes in STIX/DejaVu faces.
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans",
        "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold",
        "mathtext.cal": "sans:italic",
        "mathtext.sf": "sans",
        "mathtext.tt": "sans",
        "mathtext.default": "regular",
        "font.size": plot_settings.font_sizes["medium"],
        "font.weight": "normal",
        "font.style": "normal",
        "axes.titlesize": axes["title_size"],
        "axes.labelsize": axes["label_size"],
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "axes.titlepad": axes["title_pad"],
        "axes.labelpad": axes["label_pad"],
        "axes.linewidth": axes["linewidth"],
        "axes.spines.top": axes["spines_top"],
        "axes.spines.right": axes["spines_right"],
        "axes.spines.bottom": True,
        "axes.spines.left": True,
        "axes.grid": axes["grid"],
        "axes.prop_cycle": cycler(color=BasePalettes.get("qualitative")),
        "grid.linewidth": plot_settings.linewidths["small"],
        "lines.linewidth": plot_settings.linewidths["large"],
        "patch.linewidth": plot_settings.linewidths["medium"],
        "legend.fontsize": legend["font_size"],
        "legend.title_fontsize": legend["title_size"],
        "savefig.dpi": plot_settings.export["dpi"],
        "savefig.bbox": plot_settings.export["bbox_inches"],
        "pdf.fonttype": plot_settings.export["pdf_fonttype"],
        "ps.fonttype": plot_settings.export["ps_fonttype"],
        "svg.fonttype": plot_settings.export["svg_fonttype"],
        "svg.hashsalt": "alphanovo",
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
    }
    for key in (
        "frameon",
        "handlelength",
        "handletextpad",
        "columnspacing",
        "labelspacing",
        "borderpad",
        "borderaxespad",
    ):
        rc[f"legend.{key}"] = legend[key]
    for axis in ("xtick", "ytick"):
        rc.update(
            {
                f"{axis}.labelsize": axes["tick_size"],
                f"{axis}.color": INK,
                f"{axis}.direction": plot_settings.ticks["direction"],
            }
        )
        for kind in ("major", "minor"):
            for key, value in plot_settings.ticks[kind].items():
                rc[f"{axis}.{kind}.{key}"] = value
    rc.update(
        {
            "xtick.top": False,
            "ytick.right": False,
            "xtick.bottom": True,
            "ytick.left": True,
            "xtick.labeltop": False,
            "ytick.labelright": False,
            "xtick.labelbottom": True,
            "ytick.labelleft": True,
        }
    )
    return rc


def apply_panel_style() -> None:
    """Apply shared publication settings with editable system Arimo text."""
    assert_manuscript_font()
    plt.rcParams.update(_rcparams())


def stylize(ax: Axes) -> Axes:
    """Apply shared styling without changing axes data or limits.

    Parameters
    ----------
    ax : Axes
        Axes to style explicitly. Manager access never reapplies styling.

    Returns
    -------
    Axes
        The same axes with shared typography, ticks, spines and strokes.
    """
    assert_manuscript_font()
    axes = plot_settings.axes
    font = {"family": MANUSCRIPT_FONT_FAMILY, "style": "normal", "weight": "normal"}
    for title in (ax.title, ax._left_title, ax._right_title):
        title.set_fontproperties({**font, "size": axes["title_size"]})
        title.set_color(INK)
    ax.set_title(ax.get_title(), pad=axes["title_pad"], fontproperties={**font, "size": axes["title_size"]})
    for name, spine in ax.spines.items():
        spine.set_linewidth(axes["linewidth"])
        spine.set_edgecolor(INK)
        spine.set_visible(axes[f"spines_{name}"] if name in ("top", "right") else True)
    ax.grid(axes["grid"], which="both", axis="both")
    ax.set_prop_cycle("color", BasePalettes.get("qualitative"))
    for axis in (ax.xaxis, ax.yaxis):
        axis.label.set_fontproperties({**font, "size": axes["label_size"]})
        axis.label.set_color(INK)
        axis.labelpad = axes["label_pad"]
        axis.get_offset_text().set_fontproperties({**font, "size": axes["tick_size"]})
        for kind in ("major", "minor"):
            tick = plot_settings.ticks[kind]
            axis.set_tick_params(
                which=kind,
                direction=plot_settings.ticks["direction"],
                length=tick["size"],
                width=tick["width"],
                pad=tick["pad"],
                labelsize=axes["tick_size"],
                colors=INK,
            )
        for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
            for label in (tick.label1, tick.label2):
                label.set_fontproperties({**font, "size": axes["tick_size"]})
    ax.tick_params(top=False, right=False, bottom=True, left=True, which="both")
    for line in ax.lines:
        line.set_linewidth(plot_settings.linewidths["large"])
    for patch in ax.patches:
        patch.set_linewidth(plot_settings.linewidths["medium"])
    for text in ax.texts:
        text.set_fontproperties({**font, "size": plot_settings.annotation["font_size"]})
    return ax


def label_axes(  # noqa: PLR0913
    ax: Axes,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    label_parser: Callable[[str], str] | None = None,
    enumeration: str | None = None,
    enumeration_xytext: tuple[float, float] = (-10, 10),
) -> None:
    """Set labels and an optional panel letter using shared typography.

    Parameters
    ----------
    ax : Axes
        Target axes.
    xlabel, ylabel, title : str, optional
        Labels to set; omitted labels remain unchanged.
    label_parser : callable, optional
        Transform each supplied label before setting it.
    enumeration : str, optional
        Panel letter, rendered bold and upright.
    enumeration_xytext : tuple of float
        Letter offset in points from the upper left of the axes.
    """
    assert_manuscript_font()
    parse = label_parser if label_parser is not None else str
    axes = plot_settings.axes
    font = {"fontfamily": MANUSCRIPT_FONT_FAMILY, "fontweight": "normal", "fontstyle": "normal", "color": INK}
    if xlabel is not None:
        ax.set_xlabel(parse(xlabel), fontsize=axes["label_size"], labelpad=axes["label_pad"], **font)
    if ylabel is not None:
        ax.set_ylabel(parse(ylabel), fontsize=axes["label_size"], labelpad=axes["label_pad"], **font)
    if title is not None:
        ax.set_title(parse(title), fontsize=axes["title_size"], pad=axes["title_pad"], **font)
    if enumeration is not None:
        ax.annotate(
            str(enumeration),
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=enumeration_xytext,
            textcoords="offset points",
            ha="right",
            va="bottom",
            color=INK,
            fontfamily=MANUSCRIPT_FONT_FAMILY,
            **plot_settings.panel_label,
        )


class AxisManager(Iterator[Axes]):
    """Style axes once, then provide indexed and sequential access.

    Parameters
    ----------
    axs : Axes or array-like of Axes
        Subplot grid or single axes. One-dimensional inputs form one row.

    Attributes
    ----------
    axs : numpy.ndarray
        Two-dimensional subplot grid.
    rows, cols : int
        Grid dimensions.
    current_i : int
        Cursor for sequential access in row-major order.
    """

    def __init__(self, axs: Axes | list[Axes] | np.ndarray):
        self.axs = np.atleast_2d(np.asarray(axs, dtype=object))
        self.rows, self.cols = self.axs.shape
        self.current_i = 0
        for ax in self.axs.flat:
            stylize(ax)

    def __getitem__(self, key: int | tuple[int, int]) -> Axes:
        if isinstance(key, int):
            ax = self.axs.flat[key]
            self.current_i = key + 1
        elif isinstance(key, tuple):
            row, col = key
            ax = self.axs[row, col]
            self.current_i = row * self.cols + col
        else:
            raise TypeError("Axes index must be an integer or a row/column pair")
        return ax

    def __iter__(self) -> "AxisManager":
        return self

    def __next__(self) -> Axes:
        return self.next()

    def reset(self) -> None:
        """Reset sequential access to the first subplot."""
        self.current_i = 0

    def next(self) -> Axes:
        """Return the next subplot; raise StopIteration when exhausted."""
        if self.current_i >= self.axs.size:
            raise StopIteration("No more axes available")
        ax = self.axs.flat[self.current_i]
        self.current_i += 1
        return ax


def _parse_figsize(figsize: tuple[float, float] | tuple[str, str]) -> tuple[float, float]:
    if len(figsize) != 2:
        raise ValueError("figsize must contain a width and height")
    if isinstance(figsize[0], str) and isinstance(figsize[1], str):
        try:
            return (plot_settings.preset_sizes[figsize[0]] / 25.4, plot_settings.preset_sizes[figsize[1]] / 25.4)
        except KeyError as e:
            raise ValueError(f"Invalid preset keys {figsize[0]!r}, {figsize[1]!r}") from e
    if isinstance(figsize[0], int | float) and isinstance(figsize[1], int | float):
        return (figsize[0], figsize[1])
    raise ValueError("figsize must be a tuple of two preset keys or two numbers")


def create_figure(  # noqa: PLR0913
    nrows: int = 1,
    ncols: int = 1,
    *,
    figsize: tuple[float, float] | tuple[str, str],
    height_ratios: list[float] | None = None,
    width_ratios: list[float] | None = None,
    subplots_kwargs: dict | None = None,
    gridspec_kwargs: dict | None = None,
) -> tuple[plt.Figure, AxisManager]:
    """Create styled subplots at an explicitly selected physical size.

    Parameters
    ----------
    nrows, ncols : int
        Subplot grid dimensions.
    figsize : tuple of float or tuple of str
        Required width and height in inches, or shared preset keys in millimetres.
    height_ratios, width_ratios : list of float, optional
        Relative subplot sizes.
    subplots_kwargs : dict, optional
        Additional arguments to ``matplotlib.pyplot.subplots``.
    gridspec_kwargs : dict, optional
        GridSpec arguments, overriding the ratio arguments when supplied.

    Returns
    -------
    Figure
        Matplotlib figure with constrained layout enabled by default.
    AxisManager
        Styled subplots with persistent panel-specific overrides.
    """
    apply_panel_style()
    subplot_options = {"constrained_layout": True, **(subplots_kwargs or {})}
    grid_options = {"width_ratios": width_ratios, "height_ratios": height_ratios, **(gridspec_kwargs or {})}
    fig, axs = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=_parse_figsize(figsize), gridspec_kw=grid_options, **subplot_options
    )
    fig.patch.set_facecolor("white")
    return fig, AxisManager(np.asarray(axs, dtype=object).reshape(nrows, ncols))


def save_figure(
    fig: plt.Figure,
    filename: str,
    output_dir: str | Path,
    dpi: int | None = None,
    transparent: bool = False,  # noqa: FBT001, FBT002
    **kwargs,
) -> None:
    """Save at the authored canvas size using shared export defaults.

    Parameters
    ----------
    fig : Figure
        Figure to export.
    filename : str
        Output filename with a supported extension.
    output_dir : str or Path
        Destination directory, created if needed.
    dpi : int, optional
        Override the shared raster resolution.
    transparent : bool
        Export with a transparent background.
    **kwargs
        Additional savefig arguments; explicit canvas overrides are supported.
    """
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    options = {"bbox_inches": plot_settings.export["bbox_inches"], **kwargs}
    # Matplotlib resolves bbox_inches=None through rcParams, including "tight".
    with plt.rc_context(
        {
            "savefig.bbox": plot_settings.export["bbox_inches"],
            "pdf.fonttype": plot_settings.export["pdf_fonttype"],
            "ps.fonttype": plot_settings.export["ps_fonttype"],
            "svg.fonttype": plot_settings.export["svg_fonttype"],
        }
    ):
        fig.savefig(
            destination / filename,
            dpi=plot_settings.export["dpi"] if dpi is None else dpi,
            transparent=transparent,
            **options,
        )


def percent_ticks(*axes: Axis) -> None:
    """Label the ticks of axes whose values are already percentages.

    Parameters
    ----------
    *axes : Axis
        ``ax.xaxis`` and/or ``ax.yaxis``; each tick reads as its value followed by ``%``.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.figure import percent_ticks
    >>> fig, ax = plt.subplots()
    >>> _ = ax.set_xticks([0, 0.5, 1])
    >>> percent_ticks(ax.xaxis)
    >>> [label.get_text() for label in ax.get_xticklabels()]
    ['0%', '0.5%', '1%']
    >>> plt.close(fig)
    """
    for axis in axes:
        axis.set_major_formatter(lambda value, _: f"{value:g}%")


def thousands_ticks(*axes: Axis) -> None:
    """Label the ticks of count axes as whole numbers with thousands separators.

    Parameters
    ----------
    *axes : Axis
        ``ax.xaxis`` and/or ``ax.yaxis``; each tick reads as its value rounded to a whole number.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.figure import thousands_ticks
    >>> fig, ax = plt.subplots()
    >>> _ = ax.set_yticks([0, 1500, 20000])
    >>> thousands_ticks(ax.yaxis)
    >>> [label.get_text() for label in ax.get_yticklabels()]
    ['0', '1,500', '20,000']
    >>> plt.close(fig)
    """
    for axis in axes:
        axis.set_major_formatter(lambda value, _: f"{value:,.0f}")


def draw_violins(ax: Axes, groups: Mapping[str, np.ndarray], colors: Sequence[str], *, swarm: bool = False) -> None:
    """Draw one violin per group with a black quartile box and percentile whiskers.

    Each violin is a width-normalized kernel density cut at the group's extremes, filled at
    ``VIOLIN_ALPHA``. The box spans the quartiles with the median drawn heavier. Each whisker ends
    at the most extreme value inside the 5th to 95th percentile range. Outliers are not drawn, and
    the optional swarm shows every value instead.

    Parameters
    ----------
    ax : Axes
        Axes to draw on; the groups sit at x positions 0, 1, ... in the given order.
    groups : mapping of str to numpy.ndarray
        Values of each group, in drawing order.
    colors : sequence of str
        Fill colour of each group.
    swarm : bool
        Overlay every value as a point.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from alphanovo.utils.figures.colors import BLUE, MUTED
    >>> from alphanovo.utils.figures.figure import draw_violins
    >>> fig, ax = plt.subplots()
    >>> draw_violins(ax, {"a": np.arange(10.0), "b": np.arange(5.0, 25.0)}, [MUTED, BLUE])
    >>> [float(line.get_ydata()[1]) for line in ax.lines[1:3]]
    [1.0, 8.0]
    >>> plt.close(fig)
    """
    frame = pd.DataFrame(
        {
            "group": np.repeat(list(groups), [len(values) for values in groups.values()]),
            "value": np.concatenate([np.asarray(values, dtype=float) for values in groups.values()]),
        }
    )
    common = {
        "data": frame,
        "x": "group",
        "y": "value",
        "order": list(groups),
        "hue": "group",
        "palette": list(colors),
        "legend": False,
        "orient": "v",
        "ax": ax,
    }
    sns.violinplot(
        **common,
        saturation=1,
        alpha=VIOLIN_ALPHA,
        inner=None,
        cut=0,
        density_norm="width",
        bw_adjust=VIOLIN_BANDWIDTH_ADJUST,
        linewidth=plot_settings.linewidths["small"],
        zorder=1,
    )
    if swarm:
        sns.swarmplot(**common, size=SWARM_MARKER_PT, alpha=SWARM_ALPHA, linewidth=0, warn_thresh=1.0, zorder=2)
    lines = {"color": INK, "linewidth": plot_settings.linewidths["medium"], "zorder": 3}
    ax.boxplot(
        list(groups.values()),
        positions=np.arange(len(groups)),
        widths=VIOLIN_BOX_WIDTH,
        manage_ticks=False,
        showfliers=False,
        whis=VIOLIN_WHISKER_PERCENTILES,
        boxprops=lines,
        whiskerprops=lines,
        capprops=lines,
        medianprops={**lines, "linewidth": plot_settings.linewidths["large"], "zorder": 4},
    )
    ax.set(xlabel="", ylabel="")


def legend_layer(
    handles: list[Artist], size_inches: tuple[float, float], anchor: tuple[float, float], **kwargs
) -> dict[str, BytesIO | bytes]:
    """Render an editable PDF legend at its measured physical size.

    Parameters
    ----------
    handles : list of Artist
        Legend handles with labels.
    size_inches : tuple of float
        Authored canvas width and height.
    anchor : tuple of float
        Upper-left legend anchor in figure coordinates.
    **kwargs
        Additional legend arguments, including explicit compact settings.

    Returns
    -------
    dict
        PDF buffer for composition without rescaling text.
    """
    with plt.rc_context():
        apply_panel_style()
        fig = plt.figure(figsize=size_inches, dpi=plot_settings.export["dpi"])
        fig.patch.set_alpha(0)
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=anchor, bbox_transform=fig.transFigure, **kwargs)
        pdf = BytesIO()
        fig.savefig(pdf, format="pdf", bbox_inches=plot_settings.export["bbox_inches"], transparent=True)
        plt.close(fig)
    return {"pdf": pdf}
