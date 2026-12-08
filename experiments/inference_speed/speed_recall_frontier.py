"""Peptide recall against end-to-end throughput for AlphaNovo and the benchmark competitors.

Each species panel plots every model's recall on the held-out ``five_deleaked`` species against
its spectra/s on one GPU type. Every configuration appears at the batch size with the highest timed
throughput. Competitors keep their benchmark decoding settings, so their recall is the scored benchmark
value; AlphaNovo appears once per beam width K, with the expanded lower axes resolving its recall
differences. The dashed step marks the Pareto frontier of throughput and recall in each species.

Throughput is pooled over the four species, so each model has one rate shared by all panels.
``plot_data.csv`` comes from the timing protocol documented with the shared reference.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox
from matplotlib.typing import ColorType

from alphanovo.utils.figures import layout
from alphanovo.utils.figures.baselines import (
    BASELINE_COLORS,
    BASELINE_MARKERS,
    MODEL_DISPLAY,
    bold_alphanovo,
    ordered_models,
)
from alphanovo.utils.figures.colors import INK, LIGHT_GREY, MUTED
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.units import PT_PER_INCH, PT_PER_MM
from alphanovo.utils.logging import configure_logging

REFERENCE_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/speed_frontier")
DEFAULT_OUT_DIR = Path("results/inference_speed")
FIGURE_NAME = "speed_recall_frontier"
SPECIES = {
    "chromera_velia": "Chromera velia",
    "n_crassa": "Neurospora crassa",
    "oryzias_latipes": "Oryzias latipes",
    "phaeodactylum_tricornutum": "Phaeodactylum tricornutum",
}
PAGE_W_PT = plot_settings.preset_sizes["double"] * PT_PER_MM
PAGE_H_PT = 170 * PT_PER_MM
MAIN_TO_DETAIL_HEIGHT = 1.85
LEGEND_COLUMNS = 7
X = "throughput_median"
# RNoVA's rate combines separately timed workflow phases instead of one end-to-end run.
PHASE_ESTIMATE = "RNoVA"

app = typer.Typer(add_completion=False)


def display_name(model: str) -> str:
    return f"{MODEL_DISPLAY[model]}*" if model == PHASE_ESTIMATE else MODEL_DISPLAY[model]


def pareto_frontier(points: pd.DataFrame) -> pd.DataFrame:
    """Points that no other point matches or exceeds on both throughput and recall.

    Parameters
    ----------
    points : pd.DataFrame
        One row per model configuration with ``throughput_median`` and ``recall``.

    Returns
    -------
    pd.DataFrame
        The nondominated rows, sorted by throughput.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.inference_speed.speed_recall_frontier import pareto_frontier
    >>> points = pd.DataFrame({"throughput_median": [10, 20, 30, 15], "recall": [0.6, 0.5, 0.4, 0.4]})
    >>> pareto_frontier(points).throughput_median.tolist()
    [10, 20, 30]
    """
    x = points[X].to_numpy()
    y = points.recall.to_numpy()
    dominated = [((x >= xi) & (y >= yi) & ((x > xi) | (y > yi))).any() for xi, yi in zip(x, y, strict=True)]
    return points.loc[~np.array(dominated)].sort_values([X, "recall"])


def fastest_points(data: pd.DataFrame) -> pd.DataFrame:
    """Timed, scored configurations on one GPU type: one per competitor and one per AlphaNovo beam width.

    Each configuration is a model (and for AlphaNovo a beam width K) at one batch size, the same in every
    species.
    """
    points = data.dropna(subset=[X, "recall"])
    gpus = points.gpu.dropna().unique()
    if len(gpus) != 1:
        raise ValueError(f"Throughput must come from one GPU type; plot data has {list(gpus)}")
    if set(points.species) != set(SPECIES):
        raise ValueError(f"Plot data must cover {sorted(SPECIES)}; found {sorted(set(points.species))}")
    beams = points.K.where(points.model == "AlphaNovo")
    for (model, k), group in points.groupby([points.model, beams], dropna=False):
        configurations = set(group.configuration)
        if len(configurations) != 1 or set(group.species) != set(SPECIES):
            setting = f"{model} K = {k:g}" if model == "AlphaNovo" else model
            raise ValueError(
                f"{setting} needs one timed configuration in every species; found {sorted(configurations)}"
            )
    if points[points.model == "AlphaNovo"].K.isna().any():
        raise ValueError("AlphaNovo rows need their beam width K")
    return points


def marker_edge(marker: str | None, color: ColorType) -> tuple[ColorType, float]:
    """Outline filled markers in ink and draw line-only markers, such as ``x``, in the model colour."""
    if marker is None or MarkerStyle(marker).is_filled():
        return INK, 0.35
    return color, 0.8


def legend_item(label: str, color: ColorType, marker: str | None, *, line: bool = False) -> Line2D:
    edge, edge_width = marker_edge(marker, color)
    return Line2D(
        [],
        [],
        label=label,
        color=color,
        marker=marker,
        markersize=4,
        markeredgewidth=edge_width,
        markeredgecolor=edge,
        lw=0.8,
        linestyle="-" if line else "none",
    )


def frontier_handle() -> Line2D:
    return Line2D(
        [],
        [],
        label="Pareto frontier",
        color=INK,
        lw=0.65,
        ls=(0, (3, 2)),
        marker="o",
        markersize=5,
        markerfacecolor="none",
        markeredgewidth=0.5,
    )


def panels() -> tuple[plt.Figure, dict[str, Axes], dict[str, Axes]]:
    fig = plt.figure(figsize=(PAGE_W_PT / PT_PER_INCH, PAGE_H_PT / PT_PER_INCH), dpi=plot_settings.export["dpi"])
    axes, details = {}, {}
    for species, name in SPECIES.items():
        ax, detail = fig.add_axes((0, 0, 0.1, 0.1)), fig.add_axes((0, 0, 0.1, 0.1))
        axes[species], details[species] = ax, detail
        ax.set_title(name, fontstyle="italic")
        ax.set_ylabel("Peptide recall (%)")
        detail.set_ylabel("AlphaNovo recall (%)")
        detail.set_xlabel("Throughput (spectra/s)")
        for axis in (ax, detail):
            axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4 if axis is ax else 3))
            axis.grid(axis="y", color=LIGHT_GREY, lw=plot_settings.linewidths["small"], zorder=0)
            axis.margins(y=0.13 if axis is ax else 0.3)
    return fig, axes, details


def block_layout(
    fig: plt.Figure, axes: dict[str, Axes], details: dict[str, Axes], legend: Legend
) -> tuple[dict[str, tuple[float, float, float, float]], dict[str, float], float]:
    """Size the species blocks from their drawn decorations so blocks and legend fill the page.

    Parameters
    ----------
    fig : plt.Figure
        Drawn figure.
    axes, details : dict of str to Axes
        Main and AlphaNovo detail axes by species.
    legend : Legend
        Figure legend placed under the blocks.

    Returns
    -------
    tuple
        Left, top, width and height in points by axes name, the left edge of each panel letter,
        and the top of the legend.
    """
    rooms = {ax: layout.decorations_pt(ax) for ax in [*axes.values(), *details.values()]}
    species = list(SPECIES)
    rows = [species[:2], species[2:]]
    cells = layout.columns(
        PAGE_W_PT,
        layout.TILE_GAP_PT,
        [
            (
                max(rooms[ax][0] for name in column for ax in (axes[name], details[name])),
                max(rooms[ax][2] for name in column for ax in (axes[name], details[name])),
                None,
                1.0,
            )
            for column in zip(*rows, strict=True)
        ],
    )
    lead = layout.letter_lead(fig)
    row_rooms = [
        (
            max(rooms[axes[name]][1] for name in row) + lead,
            max(rooms[axes[name]][3] for name in row)
            + layout.ROW_GAP_PT
            + max(rooms[details[name]][1] for name in row),
            max(rooms[details[name]][3] for name in row),
        )
        for row in rows
    ]
    _, legend_top, _, legend_bottom = layout.extent_pt(fig, [legend])
    fixed = sum(map(sum, row_rooms)) + layout.TILE_GAP_PT * (len(rows) - 1) + layout.LEGEND_GAP_PT
    detail_h = (PAGE_H_PT - fixed - (legend_bottom - legend_top)) / (len(rows) * (1 + MAIN_TO_DETAIL_HEIGHT))
    main_h = MAIN_TO_DETAIL_HEIGHT * detail_h
    boxes, letters, top = {}, {}, 0.0
    for row, (above, between, below), letter_row in zip(rows, row_rooms, ("ab", "cd"), strict=True):
        main_top = top + above
        detail_top = main_top + main_h + between
        for name, letter, (cell_left, box_left, box_w) in zip(row, letter_row, cells, strict=True):
            boxes[name] = (box_left, main_top, box_w, main_h)
            boxes[f"{name} detail"] = (box_left, detail_top, box_w, detail_h)
            letters[letter] = cell_left
        top = detail_top + detail_h + below + layout.TILE_GAP_PT
    return boxes, letters, top - layout.TILE_GAP_PT + layout.LEGEND_GAP_PT


def throughput_limits(axis: Axes, rates: pd.Series, *, from_zero: bool) -> None:
    """Pad a linear throughput axis so markers clear its spines; main panels start at zero throughput."""
    low, high = 0.0 if from_zero else rates.min(), rates.max()
    padding = 0.055 * max(high - low, 0.1 * high)
    axis.set_xlim(float(low - padding), float(high + padding))
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))


def draw_interval(ax: Axes, row: pd.Series, color: ColorType, marker: str) -> None:
    """Draw a point with its repeat throughput range and 95% recall interval."""
    x, y = row[X], 100 * row.recall
    edge, edge_width = marker_edge(marker, color)
    ax.plot(x, y, marker=marker, color=color, ms=3.7, mfc=color, mec=edge, mew=edge_width, ls="none", zorder=4)
    if pd.notna(row.throughput_min) and pd.notna(row.throughput_max):
        ax.plot(
            [row.throughput_min, row.throughput_max],
            [y, y],
            color=INK,
            lw=0.45,
            marker="|",
            ms=1.6,
            mew=0.45,
            zorder=4.4,
        )
    ax.plot([x, x], [100 * row.ci_low, 100 * row.ci_high], color=INK, lw=0.45, marker="_", ms=1.6, mew=0.45, zorder=4.4)


def draw_frontier(ax: Axes, points: pd.DataFrame) -> None:
    coordinates = points[[X, "recall"]].drop_duplicates()
    ax.step(coordinates[X], coordinates.recall * 100, where="pre", color=INK, ls=(0, (3, 2)), lw=0.65, zorder=3.35)
    ax.plot(
        coordinates[X],
        coordinates.recall * 100,
        ls="none",
        marker="o",
        ms=6.2,
        mfc="none",
        mec=INK,
        mew=0.5,
        zorder=5,
    )


def label_beam_widths(ax: Axes, labels: list[tuple[float, float, str]]) -> None:
    """Place each K label in free screen space, with a leader line when it sits far from its point."""
    renderer = ax.figure.canvas.get_renderer()
    scale = ax.figure.dpi / 72
    area = ax.get_window_extent(renderer)
    radius_px = 2.4 * scale
    occupied = [
        Bbox.from_extents(px - radius_px, py - radius_px, px + radius_px, py + radius_px)
        for px, py in (ax.transData.transform((x, y)) for x, y, _ in labels)
    ]
    directions = ((0.75, 0.7), (-0.75, 0.7), (0.75, -0.7), (-0.75, -0.7), (0, 1), (0, -1), (1, 0), (-1, 0))
    candidates = [(r * dx, r * dy) for r in (6, 9, 12, 16, 21, 28, 35, 44, 54) for dx, dy in directions]
    for x, y, label in labels:
        text = ax.annotate(
            label,
            (x, y),
            xytext=(0, 0),
            textcoords="offset points",
            va="center",
            ha="center",
            fontsize=plot_settings.font_sizes["small"],
            zorder=8,
        )
        for offset in candidates:
            text.set_position(offset)
            box = text.get_window_extent(renderer=renderer).padded(0.7 * scale)
            if area.contains(*box.p0) and area.contains(*box.p1) and not any(box.overlaps(o) for o in occupied):
                break
        else:
            raise RuntimeError(f"No label placement for K = {label} at {x:g}, {y:g}")
        occupied.append(box)
        if np.hypot(*offset) >= 12:
            ax.annotate(
                "",
                (x, y),
                xytext=offset,
                textcoords="offset points",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.35, "shrinkA": 2.5, "shrinkB": 2.8},
                zorder=4,
            )


def render(points: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Render the four species panels and return each species' frontier members."""
    fig, axes, details = panels()
    alpha_color, alpha_marker = BASELINE_COLORS["AlphaNovo"], BASELINE_MARKERS["AlphaNovo"]
    frontiers, beam_labels = [], {}
    for species, ax in axes.items():
        subset = points[points.species == species]
        for _, row in subset[subset.model != "AlphaNovo"].iterrows():
            draw_interval(ax, row, BASELINE_COLORS[row.model], BASELINE_MARKERS[row.model])
        alpha = subset[subset.model == "AlphaNovo"].sort_values("K")
        detail = details[species]
        ax.plot(alpha[X], 100 * alpha.recall, color=alpha_color, lw=0.9, zorder=3)
        detail.plot(
            alpha[X],
            100 * alpha.recall,
            color=alpha_color,
            lw=0.8,
            marker=alpha_marker,
            ms=3,
            mec=INK,
            mew=0.35,
            zorder=3,
        )
        for _, row in alpha.iterrows():
            draw_interval(ax, row, alpha_color, alpha_marker)
        beam_labels[species] = [(row[X], 100 * row.recall, str(int(row.K))) for _, row in alpha.iterrows()]
        members = pareto_frontier(subset)
        frontiers.append(members)
        draw_frontier(ax, members)
        draw_frontier(detail, members[members.model == "AlphaNovo"])
        throughput_limits(
            ax, pd.concat([subset[X], subset.throughput_min, subset.throughput_max]).dropna(), from_zero=True
        )
        throughput_limits(detail, alpha[X], from_zero=False)
    handles = [
        legend_item(display_name(m), BASELINE_COLORS[m], BASELINE_MARKERS[m], line=m == "AlphaNovo")
        for m in ordered_models(points.model)
    ]
    handles.append(frontier_handle())
    legend = fig.legend(handles=handles, loc="upper center", ncol=LEGEND_COLUMNS, bbox_transform=fig.transFigure)
    bold_alphanovo(legend.get_texts())
    named = {**axes, **{f"{name} detail": detail for name, detail in details.items()}}

    def place() -> list[float]:
        boxes, _, legend_top = block_layout(fig, axes, details, legend)
        legend.set_bbox_to_anchor(layout.page_point(fig, PAGE_W_PT / 2, legend_top), transform=fig.transFigure)
        return [legend_top, *layout.place_axes(fig, named, boxes)]

    layout.settle_layout(fig, place)
    for species, labels in beam_labels.items():
        label_beam_widths(details[species], labels)
    _, letters, _ = block_layout(fig, axes, details, legend)
    layout.write_panel_letters(fig, axes, letters, [("ab", "chromera_velia"), ("cd", "oryzias_latipes")])
    layout.save_artwork(fig, out_dir / f"{FIGURE_NAME}.pdf")
    plt.close(fig)
    return pd.concat(frontiers, ignore_index=True)


@app.command()
def main(
    plot_data: Path = typer.Option(
        REFERENCE_ROOT / "plot_data.csv", help="Per-species throughput and recall table from the timing protocol."
    ),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Destination of the figure and its frontier members table."),
) -> None:
    """Render the recall-throughput frontier and log each species' frontier members."""
    configure_logging()
    apply_panel_style()
    points = fastest_points(pd.read_csv(plot_data))
    for configuration, group in points.groupby("configuration"):
        logger.info("{}: {:.1f} spectra/s", configuration, group[X].iloc[0])
    members = render(points, out_dir)
    members.to_csv(out_dir / "frontier_members.csv", index=False)
    for species, group in members.groupby("species"):
        logger.info("{} frontier: {}", species, ", ".join(group.configuration))
    logger.info("Wrote {}", out_dir / f"{FIGURE_NAME}.pdf")


if __name__ == "__main__":
    app()
