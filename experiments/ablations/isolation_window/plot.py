"""Size isolation-window histogram panels and standalone legends."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.panels import save_tile, text_size


def _fit_panel(fig: Figure, ax: Axes, labels: tuple[str, str]) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    factor = 72 / fig.dpi
    pad = plot_settings.linewidths["large"]
    gap = plot_settings.font_sizes["small"] / 2
    axes_bounds = ax.get_window_extent(renderer)
    bounds = ax.get_tightbbox(renderer)
    left = (axes_bounds.x0 - bounds.x0) * factor + pad
    right = (bounds.x1 - axes_bounds.x1) * factor + pad
    bottom = (axes_bounds.y0 - bounds.y0) * factor + pad
    top = max(0, bounds.y1 - axes_bounds.y1) * factor
    xlabel_width = ax.xaxis.label.get_window_extent(renderer).width * factor
    tick_width = sum(tick.get_window_extent(renderer).width * factor + gap for tick in ax.get_xticklabels())
    title_size = text_size(fig, labels[0], plot_settings.axes["title_size"])
    subtitle_size = text_size(fig, labels[1], plot_settings.font_sizes["small"])
    required_width = max(
        left + right + max(xlabel_width, tick_width), title_size[0] + 2 * pad, subtitle_size[0] + 2 * pad
    )
    widths = sorted(set(plot_settings.preset_sizes.values()))
    selected = next((width for width in widths if width * 72 / 25.4 >= required_width), None)
    if selected is None:
        raise ValueError("Axis labels exceed the manuscript width limit.")
    width = selected * 72 / 25.4
    plot_width = width - left - right
    ylabel_height = ax.yaxis.label.get_window_extent(renderer).height * factor
    plot_height = max(plot_width * 0.75, ylabel_height + gap)
    height = bottom + plot_height + top + title_size[1] + subtitle_size[1] + 2 * gap + pad
    fig.set_size_inches(width / 72, height / 72)
    ax.set_position([left / width, bottom / height, plot_width / width, plot_height / height])
    fig.text(pad / width, 1 - pad / height, labels[0], va="top", fontsize=plot_settings.axes["title_size"])
    fig.text(
        pad / width,
        1 - (pad + title_size[1] + gap) / height,
        labels[1],
        va="top",
        fontsize=plot_settings.font_sizes["small"],
    )


def _render_legend(handles: list[Line2D | Patch], output: Path, name: str) -> dict:
    fig = plt.figure(figsize=(plot_settings.preset_sizes["single"] / 25.4, 1))
    legend = fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0, 1),
        borderaxespad=0,
        borderpad=0,
        fontsize=plot_settings.legend["font_size"],
        handlelength=2,
        handletextpad=0.5,
    )
    fig.canvas.draw()
    bounds = legend.get_window_extent(fig.canvas.get_renderer())
    pad_x, pad_y = plot_settings.linewidths["large"] / 72, plot_settings.linewidths["small"] / 72
    fig.set_size_inches(bounds.width / fig.dpi + 2 * pad_x, bounds.height / fig.dpi + 2 * pad_y)
    legend.set_bbox_to_anchor((pad_x / fig.get_figwidth(), 1 - pad_y / fig.get_figheight()))
    artifacts = save_tile(fig, output, name)
    plt.close(fig)
    return artifacts
