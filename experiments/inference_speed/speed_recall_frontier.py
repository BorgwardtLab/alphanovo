"""Peptide recall against end-to-end throughput for AlphaNovo and the benchmark competitors.

Each species panel plots every model's recall on the held-out ``five_deleaked`` species against
its spectra/s on one H100 SXM GPU type. AlphaNovo appears at its H100 batch preset (B = 256) for
each beam width K, with the expanded lower axes resolving its recall differences. The dashed
step marks the Pareto frontier of throughput and recall in each species.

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
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
from matplotlib.transforms import Bbox
from matplotlib.typing import ColorType

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.colors import INK, LIGHT_GREY, MUTED
from alphanovo.utils.figures.defaults import COLUMN_WIDTHS_MM
from alphanovo.utils.figures.figure import apply_panel_style, save_figure
from alphanovo.utils.figures.units import MM_PER_INCH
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
HEADLINE_BATCH = 256
X = "throughput_median"
MARKERS = {
    "AdaNovo": "h",
    "Casanovo": "o",
    "ContraNovo": "s",
    "InstaNovo": "d",
    "InstaNovo+": "D",
    "ModaNovo": "p",
    "PiPrimeNovo": "P",
    "RefineNovo": "X",
    "RNoVA": "<",
    "XuanjiNovo": ">",
}
# RNoVA's rate combines separately timed workflow phases instead of one end-to-end run.
PHASE_ESTIMATE = "RNoVA"

app = typer.Typer(add_completion=False)


def display_name(model: str) -> str:
    return f"{model}*" if model == PHASE_ESTIMATE else model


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


def headline_points(data: pd.DataFrame) -> pd.DataFrame:
    """Timed, scored competitors and AlphaNovo at its headline batch, all on one GPU type."""
    timed = data.dropna(subset=[X, "recall"])
    gpus = timed.gpu.dropna().unique()
    if len(gpus) != 1:
        raise ValueError(f"Throughput must come from one GPU type; plot data has {list(gpus)}")
    alpha = timed.model == "AlphaNovo"
    points = timed[~alpha | (timed.batch == HEADLINE_BATCH)]
    if set(points.species) != set(SPECIES):
        raise ValueError(f"Plot data must cover {sorted(SPECIES)}; found {sorted(set(points.species))}")
    return points


def reference_note(points: pd.DataFrame) -> str:
    counts = []
    for species in SPECIES:
        observed = points.loc[points.species == species, "n_psms"].unique()
        if len(observed) != 1:
            raise ValueError(f"{species} has inconsistent reference PSM denominators {observed}")
        counts.append(f"{int(observed[0]):,}")
    return (
        "End-to-end H100 SXM rates pool actual inputs across four species. "
        f"Reference PSMs in species order are {' / '.join(counts)}."
    )


def legend_item(label: str, color: ColorType, marker: str | None, *, line: bool = False) -> Line2D:
    return Line2D(
        [],
        [],
        label=label,
        color=color,
        marker=marker,
        markersize=4,
        markeredgewidth=0.35,
        markeredgecolor=INK,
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
    fig = plt.figure(figsize=(COLUMN_WIDTHS_MM["double"] / MM_PER_INCH, 197 / MM_PER_INCH))
    slots = fig.add_gridspec(2, 2, left=0.1, right=0.98, bottom=0.175, top=0.954, wspace=0.26, hspace=0.39)
    axes, details = {}, {}
    for species, letter, slot in zip(SPECIES, "abcd", slots, strict=True):
        pair = slot.subgridspec(2, 1, height_ratios=(1.85, 1), hspace=0.36)
        ax, detail = fig.add_subplot(pair[0]), fig.add_subplot(pair[1])
        axes[species], details[species] = ax, detail
        ax.set_title(SPECIES[species], loc="left", fontstyle="italic", fontsize=7, pad=5)
        ax.text(-0.175, 1.048, letter, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold")
        ax.set_ylabel("Peptide recall (%)")
        detail.set_ylabel("AlphaNovo recall (%)", fontsize=5.8)
        detail.set_xlabel("Throughput (spectra/s)")
        for axis in (ax, detail):
            axis.set_xscale("log")
            axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4 if axis is ax else 3))
            axis.tick_params(labelsize=5.4)
            axis.grid(axis="y", color=LIGHT_GREY, lw=0.4, zorder=0)
            axis.margins(y=0.13 if axis is ax else 0.3)
            for side in ["top", "right"]:
                axis.spines[side].set_visible(False)
    return fig, axes, details


def throughput_limits(axis: Axes, rates: pd.Series) -> None:
    low, high = rates.min(), rates.max()
    padding = max(np.log10(high / low) * 0.055, 0.055)
    axis.set_xlim(float(low / 10**padding), float(high * 10**padding))
    ticks = (1, 1.5, 2, 3, 4, 5, 7) if high / low < 6 else (1, 2, 5)
    axis.xaxis.set_major_locator(LogLocator(base=10, subs=ticks, numticks=12))


def draw_interval(ax: Axes, row: pd.Series, color: ColorType, marker: str) -> None:
    """Draw a point with its repeat throughput range and 95% recall interval."""
    x, y = row[X], 100 * row.recall
    ax.plot(x, y, marker=marker, color=color, ms=3.7, mec=INK, mew=0.35, ls="none", zorder=4)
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
    ax.scatter(
        coordinates[X],
        coordinates.recall * 100,
        marker="o",
        s=38,
        facecolors="none",
        edgecolors=INK,
        linewidths=0.5,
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
            label, (x, y), xytext=(0, 0), textcoords="offset points", va="center", ha="center", fontsize=5.1, zorder=8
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
    alpha_color = BASELINE_COLORS["AlphaNovo"]
    frontiers, beam_labels = [], {}
    for species, ax in axes.items():
        subset = points[points.species == species]
        for _, row in subset[subset.model != "AlphaNovo"].iterrows():
            draw_interval(ax, row, BASELINE_COLORS[row.model], MARKERS[row.model])
        alpha = subset[subset.model == "AlphaNovo"].sort_values("K")
        detail = details[species]
        ax.plot(alpha[X], 100 * alpha.recall, color=alpha_color, lw=0.9, zorder=3)
        detail.plot(
            alpha[X], 100 * alpha.recall, color=alpha_color, lw=0.8, marker="o", ms=3, mec=INK, mew=0.35, zorder=3
        )
        for _, row in alpha.iterrows():
            draw_interval(ax, row, alpha_color, "o")
        beam_labels[species] = [(row[X], 100 * row.recall, str(int(row.K))) for _, row in alpha.iterrows()]
        members = pareto_frontier(subset)
        frontiers.append(members)
        draw_frontier(ax, members)
        draw_frontier(detail, members[members.model == "AlphaNovo"])
        throughput_limits(ax, pd.concat([subset[X], subset.throughput_min, subset.throughput_max]).dropna())
        throughput_limits(detail, alpha[X])
    fig.canvas.draw()
    for species, labels in beam_labels.items():
        label_beam_widths(details[species], labels)
    competitors = sorted(set(points.model) - {"AlphaNovo"})
    handles = [legend_item(f"AlphaNovo B = {HEADLINE_BATCH}", alpha_color, None, line=True)]
    handles += [legend_item(display_name(m), BASELINE_COLORS[m], MARKERS[m]) for m in competitors]
    handles.append(frontier_handle())
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.067),
        ncol=4,
        fontsize=5.5,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.35,
    )
    notes = [
        "Upper bars show throughput range and 95% recall CI. Lower axes expand AlphaNovo estimates "
        f"and label beam width K at B = {HEADLINE_BATCH}.",
        reference_note(points),
    ]
    if PHASE_ESTIMATE in competitors:
        notes.append(f"{display_name(PHASE_ESTIMATE)} combines paired phase timings by summing seconds per spectrum.")
    fig.text(0.095, 0.018, "\n".join(notes), fontsize=5.3, va="bottom", ha="left")
    out_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        save_figure(fig, f"{FIGURE_NAME}.{extension}", out_dir)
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
    points = headline_points(pd.read_csv(plot_data))
    members = render(points, out_dir)
    members.to_csv(out_dir / "frontier_members.csv", index=False)
    for species, group in members.groupby("species"):
        logger.info("{} frontier: {}", species, ", ".join(group.configuration))
    logger.info("Wrote {}", out_dir / f"{FIGURE_NAME}.pdf")


if __name__ == "__main__":
    app()
