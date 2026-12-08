"""Render Figure 4 from prepared search counts, peptide provenance and DIA evidence.

The top row shows search yield, provenance and coverage of the donors' BCR sequences.
The bottom row shows accepted-hit PEP distributions and a selected peptide with its
observed and predicted fragment intensities, mass errors and chromatograms.
"""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from matplotlib.backend_bases import RendererBase
from matplotlib.patches import Rectangle, Wedge
from matplotlib.transforms import Bbox
from scipy.optimize import isotonic_regression

from alphanovo.utils.figures import layout, search_yield, spectra
from alphanovo.utils.figures.colors import HIGHLIGHT_COLORS, MUTED
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.units import MM_PER_INCH, PT_PER_INCH, PT_PER_MM
from experiments.plasma.figures.plasma_palette import (
    CATEGORY_COLORS,
    CDR_COLOR,
    FRAMEWORK_COLOR,
    LOCUS_COLOR,
    SEARCH_COLORS,
)
from experiments.plasma.figures.plot_cdr_evidence import (
    displayed_fragments,
    draw_region_context,
    draw_sequence_zoom,
    link_sequence_zoom,
)
from experiments.plasma.figures.prepare_pep_distribution import GROUPS
from experiments.plasma.imgt import REGIONS
from experiments.plasma.provenance.provenance_common import load_config

IMGT_TICKS = (REGIONS[0][1], *(start for label, start, _ in REGIONS if label.startswith("CDR")), REGIONS[-1][2])
IMGT_LIMITS = (IMGT_TICKS[0] - 0.5, IMGT_TICKS[-1] + 0.5)


RING_SCALE = 0.8
SEARCH_YIELD_SOURCES = (
    search_yield.SOURCES[0],
    ("non-tryptic reference,\nfrom AlphaNovo", HIGHLIGHT_COLORS["high"]),
    search_yield.SOURCES[1],
)
# Width of the provenance ring's tile as a share of the page. The ring's radius scales with it, and
# wider tiles leave the search-yield columns too narrow for their labels.
RING_TILE_WIDTH = 0.58
FRAMEWORK_TIERS = tuple(f"inferred_airr_fr{tier}" for tier in ("5", "6", "7", "8", "9_plus"))
# The framework tiers share one label. Its bracket runs outside the outer ring, in ring radii.
TIER_BRACKET_RADIUS = 1.05
# The connector of the last outer sector leaves along the radius to pass above the bracket.
UNASSIGNED_STUB_RADIUS = 1.13

TITLES = {
    "search": "Search yield",
    "ring": "Peptide provenance",
    "coverage": "Own-donor BCR V-domain coverage",
    "pep": "PEP distributions",
    "track": "Peptide evidence",
    "xic": "DIA fragments",
}
CATEGORY_LABELS = {
    "canonical": "Canonical\nreference",
    "variant_isoform": "Variants and\nisoforms",
    "airr": "\n".join(GROUPS["airr"].rsplit(" ", 1)),
    "no_direct": "No direct evidence",
    "inferred_airr": GROUPS["inferred_airr"],
    "inferred_airr_fr5": "FR: 5",
    "inferred_airr_fr6": "FR: 6",
    "inferred_airr_fr7": "FR: 7",
    "inferred_airr_fr8": "FR: 8",
    "inferred_airr_fr9_plus": "FR: ≥9",
    "ncbi_ig": "NCBI IG",
    "ncbi_other": "Other NCBI proteins",
    "partial_alignment": "Partial alignments",
    "unassigned": "Unassigned",
}


def _draw_rings(axis: plt.Axes, counts: pd.DataFrame) -> None:
    total = int(counts.denominator.iloc[0])
    inner = counts.loc[counts.ring.eq("inner")].set_index("category").peptides
    outer = counts.loc[counts.ring.eq("outer")].set_index("category").peptides
    start = 90
    labels = []
    tiers = {}
    for ring, values, radius, width in (("inner", inner, 0.77, 0.28), ("outer", outer, 1.0, 0.18)):
        angle = start
        for category, count in values.items():
            end = angle - 360 * int(count) / total
            # The outer ring refines only the inner no-direct-evidence sector.
            visible = ring == "inner" or category not in inner.index
            if visible and count:
                # A divider can hide the smallest outer sectors entirely.
                axis.add_patch(
                    Wedge(
                        (0, 0),
                        radius * RING_SCALE,
                        end,
                        angle,
                        width=width * RING_SCALE,
                        facecolor=CATEGORY_COLORS[category],
                        edgecolor="white" if ring == "inner" else "none",
                        linewidth=plot_settings.linewidths["small"],
                    )
                )
                if category in FRAMEWORK_TIERS:
                    tiers[category] = (int(count), angle, end)
                elif category != "no_direct":
                    middle = math.radians((angle + (max(end, -90) if angle > -90 else end)) / 2)
                    anchor = (radius * math.cos(middle), radius * math.sin(middle))
                    labels.append((category, int(count), anchor))
            angle = end
    begin = max(first for _, first, _ in tiers.values())
    stop = min(last for _, _, last in tiers.values())
    middle = math.radians((begin + stop) / 2)
    bracket = np.radians(np.linspace(stop + 1, begin - 1, 64))
    axis.plot(
        TIER_BRACKET_RADIUS * RING_SCALE * np.cos(bracket),
        TIER_BRACKET_RADIUS * RING_SCALE * np.sin(bracket),
        color=MUTED,
        linewidth=plot_settings.linewidths["small"],
        clip_on=False,
    )
    labels.append(
        (
            "inferred_airr",
            sum(count for count, _, _ in tiers.values()),
            (TIER_BRACKET_RADIUS * math.cos(middle), TIER_BRACKET_RADIUS * math.sin(middle)),
        )
    )
    axis.set_axis_off()
    axis.annotate(
        f"{total:,}\nunique\npeptides",
        (0, 0),
        ha="center",
        va="center",
        fontsize=plot_settings.font_sizes["medium"],
    )
    _place_labels(axis, labels, total, tiers)
    axis.set_aspect("equal")


def _place_labels(axis: plt.Axes, labels: list, total: int, tiers: dict[str, tuple[int, float, float]]) -> None:
    font = plot_settings.font_sizes["medium"]
    text_artists = []
    weights = {}
    for category, count, anchor in labels:
        side = -1 if anchor[0] < 0 else 1
        percent = 100 * count / total
        percent_label = "<0.1%" if 0 < percent < 0.1 else f"{percent:.1f}%"
        text = axis.text(
            side * 1.13,
            anchor[1],
            f"{CATEGORY_LABELS[category]}\n{count:,} ({percent_label})",
            ha="right" if side < 0 else "left",
            va="center",
            fontsize=font,
            gid=f"ring_label_{category}",
            linespacing=1.0,
        )
        text_artists.append((text, anchor, side))
        weights[text] = count
    figure = axis.figure
    axis.set_xlim(-1, 1)
    axis.set_ylim(-1, 1)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    groups = {
        side: sorted((entry for entry in text_artists if entry[2] == side), key=lambda entry: entry[1][1])
        for side in (-1, 1)
    }
    minimum_widths = []
    for text, _, _ in text_artists:
        content = text.get_text()
        *paragraphs, count = content.split("\n")
        for token in [count, *" ".join(paragraphs).replace("/", "/ ").split()]:
            text.set_text(token)
            minimum_widths.append(text.get_window_extent(renderer).width)
        text.set_text(content)
    width = axis.get_window_extent(renderer).width
    row_gap = font * figure.dpi / PT_PER_INCH * 0.2
    pad = font * figure.dpi / PT_PER_INCH * 0.2
    key_pitch = font * figure.dpi / PT_PER_INCH * 1.15
    tier_label = next(text for text, _, _ in text_artists if text.get_gid() == "ring_label_inferred_airr")
    room_below = {tier_label: key_pitch * (len(tiers) + 0.2)}
    maximum_radius = width / 2 - max(minimum_widths) - pad - 2 * row_gap
    radius = min(width / 5, maximum_radius)
    gap = min(font * figure.dpi / PT_PER_INCH * 3.2, width / 2 - radius - max(minimum_widths) - pad)
    if radius <= 0 or gap <= 0:
        raise ValueError("Ring labels do not fit the selected panel width")
    ring_bounds = Bbox.union([patch.get_path().get_extents(patch.get_patch_transform()) for patch in axis.patches])
    edges = {-1: ring_bounds.x0 / RING_SCALE, 1: ring_bounds.x1 / RING_SCALE}
    extent_y = radius
    for side, group in groups.items():
        column_width = width / 2 - abs(edges[side]) * radius - gap - pad
        for text, _, _ in group:
            _wrap_ring_label(text, column_width, renderer)
        for text, center, height in _compact_label_centers(group, row_gap, radius, room_below, weights):
            # A label with a key keeps the upper part of its block.
            text_center = center + room_below.get(text, 0) / 2
            text.set_position(
                (edges[side] + side * font * figure.dpi / PT_PER_INCH / (2 * radius), text_center / radius)
            )
            extent_y = max(extent_y, abs(center) + height / 2)
    extent_x = width / (2 * radius)
    axis.set_xlim(-extent_x, extent_x)
    axis.set_ylim(-(extent_y + pad) / radius, (extent_y + pad) / radius)
    line_pad = plot_settings.font_sizes["small"] * figure.dpi / PT_PER_INCH * 0.2
    _draw_label_connectors(axis, text_artists, line_pad / radius)
    _draw_tier_key(axis, tier_label, tiers, key_pitch, radius)


def _draw_tier_key(
    axis: plt.Axes,
    label: plt.Text,
    tiers: dict[str, tuple[int, float, float]],
    pitch: float,
    radius: float,
) -> None:
    """List the framework tiers under their shared label, each with its tint and peptide count.

    ``pitch`` and ``radius`` are in pixels, and ``radius`` is the length of one data unit.
    """
    renderer = axis.figure.canvas.get_renderer()
    font = plot_settings.font_sizes["medium"]
    font_px = font * axis.figure.dpi / PT_PER_INCH
    x, y = label.get_position()
    row = y - (label.get_window_extent(renderer).height / 2 + 0.6 * pitch) / radius
    counts, names = [], []
    for category in FRAMEWORK_TIERS:
        count = tiers[category][0]
        counts.append(axis.text(x, row, f"{count:,}", ha="right", va="center", fontsize=font))
        names.append(axis.text(x, row, CATEGORY_LABELS[category], ha="left", va="center", fontsize=font))
        row -= pitch / radius
    count_width = max(text.get_window_extent(renderer).width for text in counts)
    name_width = max(text.get_window_extent(renderer).width for text in names)
    name_left = x - (count_width + 0.8 * font_px + name_width) / radius
    swatch = 0.8 * font_px / radius
    for category, name in zip(FRAMEWORK_TIERS, names, strict=True):
        name.set_x(name_left)
        axis.add_patch(
            Rectangle(
                (name_left - 0.3 * font_px / radius - swatch, name.get_position()[1] - swatch / 2),
                swatch,
                swatch,
                facecolor=CATEGORY_COLORS[category],
                edgecolor="none",
            )
        )


def _wrap_ring_label(text: plt.Text, width: float, renderer: RendererBase) -> None:
    *paragraphs, count = text.get_text().split("\n")
    lines = []
    for paragraph in paragraphs:
        line = ""
        for word in paragraph.replace("/", "/ ").split():
            candidate = f"{line} {word}".strip()
            text.set_text(candidate)
            if line and text.get_window_extent(renderer).width > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    text.set_text("\n".join([*lines, count]))
    if text.get_window_extent(renderer).width > width + 0.01:
        raise ValueError("Ring annotation cannot fit its measured column width")


def _compact_label_centers(
    group: list, gap: float, radius: float, room_below: dict[plt.Text, float], weights: dict[plt.Text, int]
) -> list[tuple]:
    """Stack the labels of one side without overlap, as close to their sectors as the stack allows.

    Where labels compete for the same height, the label of the larger sector moves less.
    """
    renderer = group[0][0].figure.canvas.get_renderer()
    heights = np.array([text.get_window_extent(renderer).height + room_below.get(text, 0) for text, _, _ in group])
    offsets = np.r_[0, np.cumsum((heights[:-1] + heights[1:]) / 2 + gap)]
    targets = np.array([anchor[1] * radius * 1.02 for _, anchor, _ in group])
    extent = max(radius, (offsets[-1] + (heights[0] + heights[-1]) / 2) / 2)
    lower = -extent + heights[0] / 2
    upper = extent - heights[-1] / 2 - offsets[-1]
    placed = isotonic_regression(targets - offsets, weights=[weights[text] for text, _, _ in group]).x
    centers = np.clip(placed, lower, max(lower, upper)) + offsets
    return [(text, center, height) for (text, _, _), center, height in zip(group, centers, heights, strict=True)]


def _draw_label_connectors(axis: plt.Axes, labels: list, pad: float) -> None:
    for text, anchor, side in labels:
        x, y = text.get_position()
        reaches = (1.02, UNASSIGNED_STUB_RADIUS) if text.get_gid() == "ring_label_unassigned" else (1.02,)
        axis.plot(
            [*(anchor[0] * RING_SCALE * reach for reach in reaches), x - side * 2 * pad, x - side * pad],
            [*(anchor[1] * RING_SCALE * reach for reach in reaches), y, y],
            color=MUTED,
            linewidth=plot_settings.linewidths["small"],
            clip_on=False,
        )


def _draw_own_coverage(axis: plt.Axes, coverage: pd.DataFrame) -> None:
    # One lane per locus fills the lower 78% of the tile, separated by two small-font heights.
    lane_gap = 2 * plot_settings.font_sizes["small"] / _coverage_size()[1]
    lane_height = 0.78 / 3 - lane_gap
    lanes = [axis.inset_axes([0, i * (lane_height + lane_gap), 1, lane_height]) for i in (2, 1, 0)]
    axis.set(xlim=IMGT_LIMITS, ylim=(0, 1))
    axis.set_yticks([])
    axis.set_xticks(IMGT_TICKS)
    axis.tick_params(
        labelsize=plot_settings.font_sizes["medium"], pad=1, length=2, width=plot_settings.linewidths["small"]
    )
    axis.spines[:].set_visible(False)
    axis.set_xlabel("Schematic IMGT V-domain position", fontsize=plot_settings.font_sizes["medium"], labelpad=1)
    axis.set_ylabel("Own-repertoire matches (log)", fontsize=plot_settings.font_sizes["medium"], labelpad=14)
    peak = max(1, int(coverage.donor_peptide_pairs.max())) if len(coverage) else 1
    for lane, locus in zip(lanes, ("IGH", "IGL", "IGK"), strict=True):
        _draw_coverage_lane(lane, coverage, locus, peak)
    for label, start, end in REGIONS:
        color = CDR_COLOR if label.startswith("CDR") else FRAMEWORK_COLOR
        axis.add_patch(
            Rectangle(
                (start - 0.5, 0.83),
                end - start + 1,
                0.15,
                transform=axis.get_xaxis_transform(),
                facecolor=color,
                edgecolor="white",
                linewidth=plot_settings.linewidths["small"],
            )
        )
        axis.text(
            (start + end) / 2,
            0.905,
            label.replace("CDR", "CDR\n"),
            ha="center",
            va="center",
            fontsize=plot_settings.font_sizes["medium"],
            transform=axis.get_xaxis_transform(),
        )


def _draw_coverage_lane(axis: plt.Axes, coverage: pd.DataFrame, locus: str, peak: int) -> None:
    positions = list(range(IMGT_TICKS[0], IMGT_TICKS[-1] + 1))
    counts = coverage.loc[coverage.locus.eq(locus)].set_index("display_position")
    heights = counts.donor_peptide_pairs.reindex(positions, fill_value=0).to_numpy()
    axis.bar(positions, heights, width=1, color=SEARCH_COLORS["AlphaNovo"], linewidth=0)
    axis.set_yscale("log")
    axis.set(xlim=IMGT_LIMITS, ylim=(0.8, 10 ** math.ceil(math.log10(max(peak, 2)))))
    axis.minorticks_off()
    ticks = [10**power for power in range(0, math.floor(math.log10(max(peak, 2))) + 1, 2)]
    axis.set_yticks(ticks, labels=[str(value) for value in ticks])
    axis.set_xticks(IMGT_TICKS, labels=[])
    axis.tick_params(
        labelsize=plot_settings.font_sizes["medium"], pad=1, length=1, width=plot_settings.linewidths["small"]
    )
    for spine in axis.spines.values():
        spine.set_linewidth(plot_settings.linewidths["small"])
    axis.grid(linewidth=plot_settings.linewidths["small"], alpha=0.2)
    _draw_gene_stretches(axis, locus)


def _draw_gene_stretches(axis: plt.Axes, locus: str) -> None:
    axis.figure.canvas.draw()
    strip = plot_settings.font_sizes["small"] * axis.figure.dpi / PT_PER_INCH * 1.4 / axis.bbox.height
    _, cdr3_start, cdr3_end = REGIONS[-2]
    regions = (
        (IMGT_TICKS[0], cdr3_start - 1, f"{locus} - V"),
        (cdr3_start, cdr3_end, "V-D-J" if locus == "IGH" else "V-J"),
        (cdr3_end + 1, IMGT_TICKS[-1], "J"),
    )
    for start, end, label in regions:
        junction = start == cdr3_start
        axis.add_patch(
            Rectangle(
                (start - 0.5, 1 + strip * 0.1),
                end - start + 1,
                strip,
                transform=axis.get_xaxis_transform(),
                facecolor="white" if junction else FRAMEWORK_COLOR,
                edgecolor=LOCUS_COLOR,
                linewidth=plot_settings.linewidths["small"],
                linestyle="--" if junction else "-",
                clip_on=False,
            )
        )
        axis.text(
            (start + end) / 2,
            1 + strip * 0.6,
            label,
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=plot_settings.font_sizes["medium"],
            color=LOCUS_COLOR,
            clip_on=False,
        )


def draw_distribution(
    axis: plt.Axes, histogram: pd.DataFrame, summary: pd.DataFrame, example_pep: float | None = None
) -> None:
    """Draw shared-bin accepted-hit PEP histogram overlays.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Destination axis, including one placed in a composite.
    histogram, summary : pandas.DataFrame
        Per-category bin counts, percentages and accepted-hit denominators.
    example_pep : float, optional
        PEP of the exact accepted DIA hit displayed in panel e.
    """
    for category, label in GROUPS.items():
        values = histogram.loc[histogram.category.eq(category)].sort_values("left")
        total = int(summary.set_index("category").loc[category, "hits"])
        color = CATEGORY_COLORS[category]
        edges = np.r_[values.left.to_numpy(), values.right.iloc[-1]]
        axis.stairs(values.percent, edges, fill=True, color=color, alpha=0.10, linewidth=0)
        axis.stairs(
            values.percent,
            edges,
            color=color,
            linewidth=plot_settings.linewidths["large"],
            label=f"{label} (n={total:,})",
        )
    axis.set_xlabel("PEP ↓ (lower is better)")
    axis.set_ylabel("Accepted hits per category (%)")
    axis.set_xlim(histogram.left.min(), histogram.right.max())
    axis.set_ylim(bottom=0)
    axis.legend(loc="upper right", handlelength=1.5)
    if example_pep is not None:
        _mark_example(axis, histogram, example_pep)


def _mark_example(axis: plt.Axes, histogram: pd.DataFrame, example_pep: float) -> None:
    direct = histogram.loc[histogram.category.eq("airr")].sort_values("left")
    edges = np.r_[direct.left.to_numpy(), direct.right.iloc[-1]]
    index = min(np.searchsorted(edges, example_pep, side="right") - 1, len(direct) - 1)
    height = direct.percent.iloc[index]
    color = CATEGORY_COLORS["airr"]
    axis.plot(example_pep, height, "o", color=color, markersize=plot_settings.font_sizes["small"] * 0.6)
    axis.annotate(
        f"Example e\nPEP = {example_pep:.4g}",
        xy=(example_pep, height),
        xytext=(0.62, 0.68),
        textcoords="axes fraction",
        ha="left",
        va="top",
        fontsize=plot_settings.font_sizes["medium"],
        color=color,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2},
        arrowprops={"arrowstyle": "-", "color": color, "linewidth": plot_settings.linewidths["small"]},
    )


def draw_search_yield(axis: plt.Axes, counts: pd.DataFrame) -> list:
    """Draw the unique peptides of the reference-only and expanded DIA searches as stacked columns.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Destination for one column per search.
    counts : pandas.DataFrame
        Frozen unique literal peptide counts of each search, split into reference/shared,
        reference-form-only and AlphaNovo-only peptides.

    Returns
    -------
    list
        Column segments with their labels, for ``search_yield.fit_search_yield``.
    """
    values = counts.set_index("search_space").loc[
        ["Reference", "+ AlphaNovo"], ["reference_or_shared", "reference_form_only", "alpha_novo_only"]
    ]
    labelled = search_yield.draw_search_yield(
        axis, values.to_numpy(), 1e3, "k", sources=SEARCH_YIELD_SOURCES, vertical=True
    )
    axis.set_ylabel("thousand unique peptides")
    layout.bar_key(axis, SEARCH_YIELD_SOURCES, ncols=1)
    return labelled


def run(config: dict, source: Path, output: Path) -> None:
    """Draw Figure 4 from the prepared figure tables in ``source`` into ``output``."""
    settings = config["figure4"]
    pep = Path(settings["pep_distribution_dir"])
    evidence = Path(settings["cdr_evidence_dir"])
    example = json.loads((evidence / "example.json").read_text())
    fragments, pearson = displayed_fragments(
        pd.read_csv(evidence / "panel_f_dia_fragments.csv"), settings["fragment_mass_error_ppm_max"]
    )
    xic = pd.read_csv(evidence / "panel_f_dia_xic.csv")

    apply_panel_style()
    figure = plt.figure(
        figsize=(
            plot_settings.preset_sizes["double"] / MM_PER_INCH,
            plot_settings.preset_sizes["single"] / MM_PER_INCH,
        ),
        dpi=plot_settings.export["dpi"],
    )
    names = ("search", "ring", "coverage", "pep", "mirror", "xic", "track", "zoom")
    axes = {name: figure.add_axes([0.1, 0.1, 0.3, 0.4], label=name) for name in names}
    axes["ppm"] = figure.add_axes([0.1, 0.1, 0.3, 0.1], sharex=axes["mirror"], label="ppm")
    for name, title in TITLES.items():
        axes[name].set_title(title)
    width, _ = layout.page_size_pt(figure)
    cov_width, cov_height = _coverage_size()
    for name, w, h in (
        ("ring", width * RING_TILE_WIDTH, width * RING_TILE_WIDTH),
        ("coverage", cov_width, cov_height),
        ("pep", width * 0.33, width * 0.25),
        ("search", width * 0.25, width * 0.2),
    ):
        axes[name].set_position(layout.page_rect(figure, 0, 0, w, h))
    _draw_rings(axes["ring"], pd.read_csv(source / "ring_counts.tsv", sep="\t"))
    caption = figure.text(
        0,
        0,
        "Inner: direct mapping\nOuter: partial or possible mapping",
        ha="center",
        va="bottom",
        fontsize=plot_settings.font_sizes["medium"],
    )
    labelled = draw_search_yield(axes["search"], pd.read_csv(settings["search_yield_counts"], sep="\t"))
    _draw_own_coverage(axes["coverage"], pd.read_csv(source / "own_airr_imgt_coverage.tsv", sep="\t"))
    draw_distribution(
        axes["pep"],
        pd.read_csv(pep / "histogram.tsv", sep="\t"),
        pd.read_csv(pep / "summary.tsv", sep="\t"),
        example["dia_pep"],
    )
    draw_region_context(axes["track"], example)
    draw_sequence_zoom(axes["zoom"], example, fragments)
    link_sequence_zoom(axes["track"], axes["zoom"], example)
    spectra.draw_evidence(
        axes,
        fragments,
        xic,
        None,
        f"PEP {example['dia_pep']:.4g}, r = {pearson:.2f}",
        {
            "fragment_label_offsets_pt": settings["fragment_label_offsets_pt"],
            "xic_legend": settings["xic_legend"],
        },
    )
    _place_panels(figure, axes, caption, labelled)
    output.mkdir(parents=True, exist_ok=True)
    try:
        layout.save_artwork(figure, output / "fig4.pdf")
    finally:
        plt.close(figure)


def _measure(figure: plt.Figure, axes: dict[str, plt.Axes], labelled: list) -> dict:
    """Fit the search-yield labels, then measure the chart margins and the ring once at export resolution."""
    figure.canvas.draw()
    # The fitted columns hold their change label, which therefore adds no margin.
    search_yield.fit_search_yield(axes["search"], labelled, vertical=True)
    return {
        "margins": {name: layout.decorations_pt(axes[name]) for name in ("search", "coverage", "pep")},
        "ascent": layout.line_ascent(figure, plot_settings.font_sizes["medium"]),
        "title_height": max(axes[name].title.get_window_extent().height for name in TITLES) * PT_PER_INCH / figure.dpi,
        "ring": _ring_size(axes["ring"]),
    }


def _ring_size(axis: plt.Axes) -> tuple[float, float, float, float]:
    """Fit the axis to the packed labels while retaining the ring diameter and caption center.

    The last value is how far below the axes top the ring, its labels and their connectors reach.
    """
    figure = axis.figure
    left, _, right, _ = layout.extent_pt(figure, axis.texts)
    *_, bottom = layout.extent_pt(figure, [*axis.texts, *axis.patches, *axis.lines])
    scale = figure.dpi / PT_PER_INCH
    box = axis.get_window_extent()
    height = box.height / scale
    depth = bottom - (layout.page_size_pt(figure)[1] - box.y1 / scale)
    axis.set_xlim(axis.transData.inverted().transform([(left * scale, 0), (right * scale, 0)])[:, 0])
    center = -axis.get_xlim()[0] / np.ptp(axis.get_xlim())
    return right - left, height, center, depth


def _evidence_row(figure: plt.Figure, axes: dict[str, plt.Axes], top: float, pep_margin: tuple) -> tuple:
    width, _ = layout.page_size_pt(figure)
    pad = plot_settings.font_sizes["small"] * 0.2
    gap = plot_settings.axes["title_pad"]
    sizes = plot_settings.preset_sizes
    pep_width = sizes["0.33"] * PT_PER_MM
    inset = (width - pep_width - 2 * pad - sizes["0.625"] * PT_PER_MM) / 2
    groups = (("track", "zoom", "mirror", "ppm"), ("xic",))
    dec = {name: layout.decorations_pt(axes[name]) for group in groups for name in group}
    cells = [(pep_margin[0] + pad, pep_margin[2] + pad, pep_width - pep_margin[0] - pep_margin[2] - 2 * pad, 0)]
    cells.extend(
        (max(dec[n][0] for n in group), max(dec[n][2] for n in group), None, weight)
        for group, weight in zip(groups, (0.62, 0.38), strict=True)
    )
    pep, *columns = layout.columns(width - inset - gap, 2 * pad, cells)
    legend_height = axes["pep"].get_legend().get_window_extent().height * PT_PER_INCH / figure.dpi
    overhead = [sum(dec[n][1] + dec[n][3] for n in group) for group in groups]
    body = sizes["0.25"] * PT_PER_MM
    # Reserve seven lines for the sequence and fragment annotations, expanding for taller labels.
    height = body + max(7 * plot_settings.font_sizes["medium"], legend_height, *overhead)
    scale = height / body
    legend_top = top + pad * scale
    pep_top = legend_top + legend_height + 2 * pad
    boxes = {"pep": (inset + pep[1], pep_top, pep[2], top + height - (pad + pep_margin[3]) * scale - pep_top)}
    for group, (_, left, span), margins, weights in zip(
        groups, columns, overhead, ((0.11, 0.35, 0.39, 0.15), (1.0,)), strict=True
    ):
        cursor = top + gap
        room = height - (len(group) + 1) * gap - margins
        for name, weight in zip(group, weights, strict=True):
            cursor += dec[name][1]
            boxes[name] = (inset + left, cursor, span, room * weight)
            cursor += room * weight + dec[name][3] + gap
    edges = [2 * pad, *(inset + c[0] for c in columns)]
    return boxes, edges, (inset + pep[1] + pep[2], legend_top), top + height


def _layout(figure: plt.Figure, axes: dict[str, plt.Axes], caption: plt.Text, measured: dict) -> dict:
    """Return panel boxes, caption and legend anchors, title baselines and letter positions, in page points."""
    width, _ = layout.page_size_pt(figure)
    scale = PT_PER_INCH / figure.dpi
    pad = plot_settings.font_sizes["small"] * 0.2
    gap = 2 * pad
    margins = measured["margins"]
    ring_width, ring_height, ring_center, ring_depth = measured["ring"]
    cov_width, cov_height = _coverage_size()
    title_band = max(float(plot_settings.panel_label["size"]), measured["title_height"])
    top = title_band + gap + pad
    search, provenance, coverage = layout.columns(
        width,
        gap,
        [
            (margins["search"][0] + pad, margins["search"][2] + pad, None, 1),
            (pad, pad, ring_width, 0),
            (margins["coverage"][0] + pad, margins["coverage"][2] + pad, cov_width, 0),
        ],
    )
    caption_height = caption.get_window_extent().height * scale
    caption_bottom = top + ring_depth + plot_settings.font_sizes["small"] * 0.25 + caption_height
    coverage_top = top + measured["ascent"] + gap
    # The coverage and search-yield plot boxes stretch until the coverage axis label ends
    # level with the provenance caption.
    plot_height = max(cov_height, caption_bottom - coverage_top - margins["coverage"][3]) + measured["search_growth"]
    first_bottom = max(caption_bottom, coverage_top + plot_height + margins["coverage"][3]) + pad
    second_baseline = first_bottom + gap + title_band
    boxes, lower_edges, legend_anchor, height = _evidence_row(figure, axes, second_baseline + gap, margins["pep"])
    boxes.update(
        search=(search[1], coverage_top, search[2], plot_height),
        ring=(provenance[1], top, ring_width, ring_height),
        coverage=(coverage[1], coverage_top, cov_width, plot_height),
    )
    return {
        "boxes": boxes,
        "height": height,
        "caption": (provenance[1] + ring_width * ring_center, caption_bottom),
        "legend": legend_anchor,
        "titles": {name: title_band if row < 3 else second_baseline for row, name in enumerate(TITLES)},
        "letters": dict(
            zip("abcdef", [*(c[0] + gap for c in (search, provenance, coverage)), *lower_edges], strict=True)
        ),
    }


def _place_panels(figure: plt.Figure, axes: dict[str, plt.Axes], caption: plt.Text, labelled: list) -> None:
    measured = {**_measure(figure, axes, labelled), "search_growth": 0.0}
    plan = {}

    def place() -> list[float]:
        for name in TITLES:
            axes[name].title.set_visible(False)
        plan.update(_layout(figure, axes, caption, measured))
        figure.set_figheight(plan["height"] / PT_PER_INCH)
        coordinates = layout.place_axes(figure, axes, plan["boxes"])
        search_yield.fit_search_yield(axes["search"], labelled, vertical=True)
        measured["search_growth"] += search_yield.column_label_room_pt(axes["search"], labelled)
        caption.set_position(layout.page_point(figure, *plan["caption"]))
        axes["pep"].get_legend().set_bbox_to_anchor(
            layout.page_point(figure, *plan["legend"]), transform=figure.transFigure
        )
        for name, baseline in plan["titles"].items():
            axes[name].set_title(TITLES[name], pad=plan["boxes"][name][1] - baseline, visible=True)
        return [plan["height"], *coordinates]

    layout.settle_layout(figure, place)
    layout.write_panel_letters(figure, axes, plan["letters"], [("abc", "ring"), ("def", "pep")])


def _coverage_size() -> tuple[float, float]:
    # The IMGT data area occupies these fractions of its nominal manuscript tile.
    sizes = plot_settings.preset_sizes
    tracks = 3 * plot_settings.font_sizes["small"] * 1.4
    return 0.831 * sizes["0.4"] * PT_PER_MM, 0.73 * (sizes["0.2"] * PT_PER_MM + tracks)


def main(
    figure_data_dir: Path = typer.Option(..., exists=True, file_okay=False),
    output_dir: Path = typer.Option(..., file_okay=False),
    config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml")),
) -> None:
    """Render Figure 4 from prepared figure tables and the configured search and DIA evidence."""
    run(load_config(config_path), figure_data_dir, output_dir)


if __name__ == "__main__":
    typer.run(main)
