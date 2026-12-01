"""Headers, model labels and legends shared by the species benchmark figures."""

from collections.abc import Iterable, Sequence
from itertools import pairwise

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.transforms import Bbox

from alphanovo.utils.figures.bands import validate_stroke_widths, validate_tick_label_sizes
from alphanovo.utils.figures.defaults import MIN_FONT_PT, plot_settings
from alphanovo.utils.figures.layout import check_artwork
from experiments.benchmark.compositing.figure_data import RegimeColumn
from experiments.benchmark.gallery_figures import italic
from experiments.benchmark.plotting import DISPLAY_LABELS, MODEL_ABBREVIATIONS, model_legend_handles

FIGURE_TEXT_SIZE_PT = plot_settings.font_sizes["medium"]
CELL_TICK_LABEL_SIZE_PT = FIGURE_TEXT_SIZE_PT
BENCHMARK_SPECIES_SIZE_PT = MIN_FONT_PT
BENCHMARK_SPECIES_GID_PREFIX = "benchmark-header-species-"
BENCHMARK_COUNT_GID_PREFIX = "benchmark-header-count-"
BENCHMARK_HEADER_GAP_PT = 1.0
BAR_MODEL_LABEL_PAD_PT = 0.5
PERFORMANCE_MARKER_SIZE_PT = 3.0
PANEL_LETTER_LEFT_PT = 2.0
LEGEND_BOTTOM_PAD_PT = 1.5
LEGEND_COLUMNS = 6


def benchmark_header(column: RegimeColumn, total: int) -> tuple[str, str, str]:
    """Format the regime title, italic species names and reference PSM count.

    Parameters
    ----------
    column : RegimeColumn
        Benchmark regime with a title and parenthesized species on separate lines.
    total : int
        Number of reference PSMs in the regime.

    Returns
    -------
    tuple of str
        Title, species and count for the three-line header.
    """
    label, _, _ = column
    head, separator, members = label.partition("\n")
    if not separator:
        raise ValueError(f"regime title has no species line: {label!r}")
    if head == "Tryptic, no enrichment":
        head = "Tryptic"
    members = members.strip("()")
    names = members.split(", ")
    if len(names) <= 2:
        species_text = italic(members)
    else:
        midpoint = (len(names) + 1) // 2
        species_text = "\n".join((italic(", ".join(names[:midpoint])), italic(", ".join(names[midpoint:]))))
    return head, species_text, f"$N$ = {total:,} PSMs"


def draw_benchmark_header(ax: Axes, column: RegimeColumn, total: int, header_index: int) -> None:
    """Add the header artists for a benchmark column.

    Parameters
    ----------
    ax : Axes
        Top panel in the column.
    column : RegimeColumn
        Regime and species shown in the column.
    total : int
        Number of reference PSMs in the column.
    header_index : int
        Column index used to identify the header during alignment.
    """
    title, species, count = benchmark_header(column, total)
    ax.set_title(title, fontsize=FIGURE_TEXT_SIZE_PT)
    for content, size, gid_prefix in (
        (species, BENCHMARK_SPECIES_SIZE_PT, BENCHMARK_SPECIES_GID_PREFIX),
        (count, FIGURE_TEXT_SIZE_PT, BENCHMARK_COUNT_GID_PREFIX),
    ):
        text = ax.figure.text(0, 0, content, ha="center", va="top", fontsize=size)
        text.set_gid(f"{gid_prefix}{header_index}")


def gid_texts(fig: Figure) -> dict[str, Text]:
    """Collect tagged figure text for placement and collision checks.

    Parameters
    ----------
    fig : Figure
        Composite containing the labels.

    Returns
    -------
    dict of str to Text
        Figure texts keyed by their artist identifiers.
    """
    return {gid: text for text in fig.texts if (gid := text.get_gid()) is not None}


def _header_artists(fig: Figure, axes: Sequence[Axes]) -> list[tuple[Text, Text, Text]]:
    texts = gid_texts(fig)
    return [
        (axis.title, texts[f"{BENCHMARK_SPECIES_GID_PREFIX}{index}"], texts[f"{BENCHMARK_COUNT_GID_PREFIX}{index}"])
        for index, axis in enumerate(axes)
    ]


def align_benchmark_headers(fig: Figure, axes: Sequence[Axes]) -> None:
    """Center the regime, species and count lines in the reserved header band.

    Parameters
    ----------
    fig : Figure
        Composite with its axes and header text drawn.
    axes : sequence of Axes
        Top panels in header order.
    """
    renderer = fig.canvas.get_renderer()
    headers = _header_artists(fig, axes)
    point_per_pixel = 72.0 / fig.dpi
    title_height, species_height, count_height = (
        max(text.get_window_extent(renderer).height for text in line) * point_per_pixel
        for line in zip(*headers, strict=True)
    )
    block_height = title_height + species_height + count_height + 2 * BENCHMARK_HEADER_GAP_PT
    height_pt = fig.get_figheight() * 72
    available_height = height_pt - axes[0].get_position().y1 * height_pt
    if block_height > available_height:
        raise AssertionError(f"benchmark headers need {block_height:.1f} pt in a {available_height:.1f} pt band")
    block_top = height_pt - (available_height - block_height) / 2
    species_top = block_top - title_height - BENCHMARK_HEADER_GAP_PT
    count_top = species_top - species_height - BENCHMARK_HEADER_GAP_PT
    for axis, (title, species, count) in zip(axes, headers, strict=True):
        bounds = axis.get_position()
        center_x = (bounds.x0 + bounds.x1) / 2
        axis._autotitlepos = False
        title.set_transform(fig.transFigure)
        title.set_position((center_x, block_top / height_pt))
        title.set_verticalalignment("top")
        species.set_position((center_x, species_top / height_pt))
        count.set_position((center_x, count_top / height_pt))


def validate_benchmark_headers(fig: Figure, axes: Sequence[Axes]) -> None:
    """Check clearance between each title, its species and its PSM count.

    Parameters
    ----------
    fig : Figure
        Drawn composite.
    axes : sequence of Axes
        Top panels in header order.
    """
    renderer = fig.canvas.get_renderer()
    for header in _header_artists(fig, axes):
        title, species, count = (text.get_window_extent(renderer) for text in header)
        if species.y1 > title.y0 or count.y1 > species.y0:
            raise AssertionError("benchmark title, species, and count overlap")


def model_abbreviations(models: Sequence[str]) -> tuple[str, ...]:
    """Return one distinct axis label per model.

    Parameters
    ----------
    models : sequence of str
        Models in plotting order.

    Returns
    -------
    tuple of str
        Abbreviated model labels in the supplied order.
    """
    missing = set(models).difference(MODEL_ABBREVIATIONS)
    if missing:
        raise ValueError(f"model abbreviations are missing for {sorted(missing)}")
    abbreviations = tuple(MODEL_ABBREVIATIONS[model] for model in models)
    if len(set(abbreviations)) != len(abbreviations):
        raise AssertionError(f"model abbreviations must be unique: {abbreviations}")
    return abbreviations


def align_bar_model_labels(fig: Figure, axes: Sequence[Axes]) -> None:
    """Align the bottoms of rotated model labels underneath each bar panel.

    Parameters
    ----------
    fig : Figure
        Drawn composite.
    axes : sequence of Axes
        Bar panels with abbreviated model labels.
    """
    renderer = fig.canvas.get_renderer()
    clearance = BAR_MODEL_LABEL_PAD_PT * fig.dpi / 72.0
    for axis in axes:
        labels = axis.get_xticklabels()
        if not labels:
            raise AssertionError("bar panel has no model labels")
        for label in labels:
            label.set_horizontalalignment("left")
        boxes = [label.get_window_extent(renderer) for label in labels]
        target_bottom = axis.get_window_extent(renderer).y0 - clearance - max(box.height for box in boxes)
        for label, box in zip(labels, boxes, strict=True):
            transform = label.get_transform()
            display_x, display_y = transform.transform(label.get_position())
            aligned_y = transform.inverted().transform((display_x, display_y + target_bottom - box.y0))[1]
            label.set_y(aligned_y)


def draw_model_legend(fig: Figure, models: Sequence[str]) -> None:
    """Add the shared two-row legend expanding the bar labels.

    Parameters
    ----------
    fig : Figure
        Composite with space below the plots for the legend.
    models : sequence of str
        Models shown in benchmark order.
    """
    handles = model_legend_handles(models, markers=True)
    assert handles, "the benchmark legend requires at least one model"
    if len(handles) > 2 * LEGEND_COLUMNS:
        raise ValueError(f"{len(handles)} models exceed the two-row legend capacity")
    for model, tag, handle in zip(models, model_abbreviations(models), handles, strict=True):
        handle.set_markersize(PERFORMANCE_MARKER_SIZE_PT)
        handle.set_label(f"{tag}: {DISPLAY_LABELS.get(model, model)}")
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, LEGEND_BOTTOM_PAD_PT / (fig.get_figheight() * 72)),
        frameon=False,
        ncol=min(LEGEND_COLUMNS, len(handles)),
        fontsize=FIGURE_TEXT_SIZE_PT,
        borderaxespad=0,
        borderpad=0,
        columnspacing=0.5,
        handlelength=1.0,
        handletextpad=0.3,
        labelspacing=0,
    )
    for model, text in zip(models, legend.get_texts(), strict=True):
        if model == "AlphaNovo":
            text.set_fontweight("bold")


def validate_composite_layout(
    fig: Figure,
    axes: Sequence[Sequence[Axes]],
    *,
    tick_label_size_pt: float,
    columns: Iterable[Sequence[Axes]] = (),
) -> None:
    """Check panel and legend clearance, text, strokes and canvas coverage.

    Parameters
    ----------
    fig : Figure
        Composite with a single legend below the panels.
    axes : sequence of sequences of Axes
        Panel rows in reading order, with axes ordered from left to right.
    tick_label_size_pt : float
        Required size of the visible tick labels in points.
    columns : iterable of sequences of Axes, optional
        Panels sharing a column, ordered from top to bottom.
    """
    check_artwork(fig)
    validate_stroke_widths(fig)
    validate_tick_label_sizes(fig, tick_label_size_pt)
    renderer = fig.canvas.get_renderer()
    panel_boxes = {axis: axis.get_tightbbox(renderer) for row in axes for axis in row}
    for row_index, row in enumerate(axes):
        for column, (left, right) in enumerate(pairwise(row)):
            if panel_boxes[left].x1 > panel_boxes[right].x0 + 0.5:
                raise AssertionError(f"panels {column} and {column + 1} overlap in row {row_index}")
    for column_index, column_axes in enumerate(columns):
        for upper, lower in pairwise(column_axes):
            if panel_boxes[upper].y0 <= panel_boxes[lower].y1:
                raise AssertionError(f"vertically adjacent panels overlap in column {column_index}")

    assert len(fig.legends) == 1, "the composite requires one shared legend"
    legend = fig.legends[0].get_window_extent(renderer)
    labels = [text.get_window_extent(renderer) for text in fig.texts if text.get_visible() and text.get_text()]
    panels = Bbox.union([*panel_boxes.values(), *labels])
    if panels.y0 < legend.y1 + renderer.points_to_pixels(2.0):
        raise AssertionError("bottom panel labels require 2 pt clearance above the legend")
    ink = Bbox.union([panels, legend])
    coverage = ink.width / fig.bbox.width, ink.height / fig.bbox.height
    if min(coverage) < 0.92:
        raise AssertionError(f"ink bounds fill only {coverage[0]:.1%} x {coverage[1]:.1%} of the canvas")
