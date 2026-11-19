"""Plot the UniProt reference and AlphaNovo-extended search yield."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from alphanovo.utils.figures.plasma_palette import SEARCH_COLORS

REFERENCE_COLOR = SEARCH_COLORS["reference"]
ALPHANOVO_COLOR = SEARCH_COLORS["alphanovo"]


def _fit_axis_to_canvas(figure: plt.Figure, axis: plt.Axes) -> None:
    """Size the reserved margins from the rendered axis artists."""
    padding_pixels = figure.dpi / 72.0
    for _ in range(3):
        figure.canvas.draw()
        canvas = figure.bbox
        axis_box = axis.get_window_extent()
        tight_box = axis.get_tightbbox(figure.canvas.get_renderer())
        left = (max(0.0, axis_box.x0 - tight_box.x0) + padding_pixels) / canvas.width
        right = 1.0 - (max(0.0, tight_box.x1 - axis_box.x1) + padding_pixels) / canvas.width
        bottom = (max(0.0, axis_box.y0 - tight_box.y0) + padding_pixels) / canvas.height
        top = 1.0 - (max(0.0, tight_box.y1 - axis_box.y1) + padding_pixels) / canvas.height
        if left >= right or bottom >= top:
            raise ValueError("rendered search-space labels do not fit the panel")
        figure.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    figure.canvas.draw()
    tight_box = axis.get_tightbbox(figure.canvas.get_renderer())
    canvas = figure.bbox
    tolerance = 0.5
    if (
        tight_box.x0 < canvas.x0 - tolerance
        or tight_box.y0 < canvas.y0 - tolerance
        or tight_box.x1 > canvas.x1 + tolerance
        or tight_box.y1 > canvas.y1 + tolerance
    ):
        raise ValueError("rendered search-space panel exceeds its fixed canvas")


def _search_yield_values(counts: pd.DataFrame) -> pd.DataFrame:
    if len(counts) != 2 or set(counts.search_space) != {"Reference", "+ AlphaNovo"}:
        raise ValueError("Search yield requires one reference and one extended search")
    if (
        not counts.reference_space.eq(counts.reference_space.iloc[0]).all()
        or not counts.dia_project.eq(counts.dia_project.iloc[0]).all()
    ):
        raise ValueError("Search yield must compare one workflow and one DIA project")
    if not counts.metric.eq("unique_peptide_sequences").all():
        raise ValueError("Search yield panel requires peptide-level counts")
    values = counts.set_index("search_space").loc[["Reference", "+ AlphaNovo"]]
    numbers = values[["reference_or_shared", "alpha_novo_only", "total"]].to_numpy(dtype=float)
    if not np.isfinite(numbers).all() or (numbers < 0).any() or (numbers != np.floor(numbers)).any():
        raise ValueError("Peptide counts must be finite nonnegative integers")
    if not np.array_equal(numbers[:, :2].sum(axis=1), numbers[:, 2]):
        raise ValueError("Search-yield components must sum to each search total")
    return values


def draw_search_yield(axis: plt.Axes, counts: pd.DataFrame) -> None:
    """Draw accepted DIA observations and unique peptides for both searches.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Destination for horizontal AN-/AN+ bars with independent endpoint scales.
    counts : pandas.DataFrame
        Frozen peptide counts and accepted report-hit counts. Repeated accepted
        run/precursor observations contribute to the observation endpoint.
    """
    values = _search_yield_values(counts)
    font = plot_settings.font_sizes["medium"]
    padding = font * 0.2
    bar_height = font * 0.65
    bar_gap = font * 0.6
    header_band = font + 2 * padding
    label_gap = font * 0.4
    label_band = font * 1.2 + label_gap
    tick_band = font + 2 * padding
    section_gap = font * 0.6
    endpoint_height = header_band + 2 * (label_band + bar_height) + bar_gap + padding + tick_band
    body_height = 2 * endpoint_height + section_gap + padding
    endpoints = (
        ("DIA observations", "accepted_reference_or_shared_hits", "accepted_alpha_novo_only_hits", "raw_accepted_hits"),
        ("Peptides", "reference_or_shared", "alpha_novo_only", "total"),
    )
    axis.set(xlim=(-0.18, 1.04), ylim=(0, body_height))
    axis.set_axis_off()
    axis.set_title("Search yield", fontsize=font)
    top = body_height
    for label, reference_column, novo_column, total_column in endpoints:
        reference = values[reference_column].to_numpy(dtype=float)
        novo = values[novo_column].to_numpy(dtype=float)
        total = values[total_column].to_numpy(dtype=float)
        if not np.isfinite(total).all() or (total <= 0).any() or not np.array_equal(reference + novo, total):
            raise ValueError(f"Invalid search-yield components for {label}")
        ticks = MaxNLocator(nbins=2, integer=True).tick_values(0, total.max())
        scale = ticks[-1]
        gain = (total[1] / total[0] - 1) * 100
        axis.text(-0.18, top, f"{label} ({gain:+.2f}%)", fontsize=font, va="top")
        first_row = top - header_band - label_band - bar_height / 2
        rows = (first_row, first_row - bar_height - label_band - bar_gap)
        for index, (name, y) in enumerate(zip(("AN\N{MINUS SIGN}", "AN+"), rows, strict=True)):
            axis.text(-0.025, y, name, ha="right", va="center", fontsize=font)
            previous_label = None
            for column, (count, left, color) in enumerate(
                (
                    (reference[index], 0, REFERENCE_COLOR),
                    (novo[index], reference[index], ALPHANOVO_COLOR),
                )
            ):
                identifier = f"search-count-{reference_column}-{index}-{column}"
                bar = axis.barh(y, count / scale, left=left / scale, height=bar_height, color=color, linewidth=0)[0]
                bar.set_gid(identifier + "-bar")
                text = axis.text(
                    (left + count / 2) / scale,
                    y + bar_height / 2 + label_gap,
                    f"{count:,.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=font,
                    color=ALPHANOVO_COLOR if column == 1 else "black",
                    gid=identifier,
                )
                if count == 0 and previous_label is not None:
                    renderer = axis.figure.canvas.get_renderer()
                    previous_box = previous_label.get_window_extent(renderer)
                    box = text.get_window_extent(renderer)
                    shift = max(0, previous_box.x1 + padding * axis.figure.dpi / 72 - box.x0)
                    position = axis.transData.transform(text.get_position())
                    text.set_x(axis.transData.inverted().transform((position[0] + shift, position[1]))[0])
                previous_label = text
        baseline = rows[-1] - bar_height / 2 - padding
        axis.plot([0, 1], [baseline, baseline], color="black", linewidth=plot_settings.linewidths["small"])
        for tick in ticks:
            x = tick / scale
            axis.plot(
                [x, x], [baseline, baseline - padding / 2], color="black", linewidth=plot_settings.linewidths["small"]
            )
            axis.text(x, baseline - padding, f"{tick / 1000:g}k" if tick else "0", ha="center", va="top", fontsize=font)
        top = baseline - tick_band - section_gap


def search_yield_panel(counts: pd.DataFrame) -> plt.Figure:
    """Return a compact unlettered observation- and peptide-yield panel.

    Parameters
    ----------
    counts : pandas.DataFrame
        One workflow/project's reference and extended unique-peptide counts.

    Returns
    -------
    matplotlib.figure.Figure
        Fixed-size figure with its fitted axis.
    """
    figure, axes = create_figure(figsize=("0.25", "0.2"), subplots_kwargs={"constrained_layout": False})
    axis = axes[0]
    draw_search_yield(axis, counts)
    figure.set_figheight((axis.get_ylim()[1] + 2 * plot_settings.font_sizes["medium"]) / 72)
    _fit_axis_to_canvas(figure, axis)
    return figure
