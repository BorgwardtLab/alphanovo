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
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
from scipy.optimize import isotonic_regression

from alphanovo.constants.imgt import REGIONS
from alphanovo.utils.figures import layout, spectra
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.units import MM_PER_INCH, PT_PER_INCH
from experiments.plasma.figures.plasma_palette import (
    CATEGORY_COLORS,
    CDR_COLORS,
    FRAMEWORK_COLOR,
    LOCUS_COLORS,
    SEARCH_COLORS,
)
from experiments.plasma.figures.plot_cdr_evidence import draw_region_context, draw_sequence_zoom, link_sequence_zoom
from experiments.plasma.figures.prepare_pep_distribution import GROUPS
from experiments.plasma.provenance.provenance_common import load_config

IMGT_TICKS = (REGIONS[0][1], *(start for label, start, _ in REGIONS if label.startswith("CDR")), REGIONS[-1][2])
IMGT_LIMITS = (IMGT_TICKS[0] - 0.5, IMGT_TICKS[-1] + 0.5)


CATEGORY_LABELS = {
    "reference": "Reference",
    "airr": "Direct IG",
    "no_direct": "No direct evidence",
    "inferred_airr_fwr5": "FWR: 5",
    "inferred_airr_fwr6": "FWR: 6",
    "inferred_airr_fwr7": "FWR: 7",
    "inferred_airr_fwr8": "FWR: 8",
    "inferred_airr_fwr9_plus": "FWR: ≥9",
    "ncbi_ig": "NCBI IG evidence",
    "ncbi_other": "NCBI other evidence",
    "partial_alignment": "Partial alignments",
    "unassigned": "Unassigned",
}


def _draw_rings(axis: plt.Axes, counts: pd.DataFrame) -> None:
    total = int(counts.denominator.iloc[0])
    inner = counts.loc[counts.ring.eq("inner")].set_index("category").peptides
    outer = counts.loc[counts.ring.eq("outer")].set_index("category").peptides
    start = 90
    labels = []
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
                        radius,
                        end,
                        angle,
                        width=width,
                        facecolor=CATEGORY_COLORS[category],
                        edgecolor="white" if ring == "inner" else "none",
                        linewidth=plot_settings.linewidths["small"],
                    )
                )
                if category != "no_direct":
                    middle = math.radians((angle + end) / 2)
                    anchor = (radius * math.cos(middle), radius * math.sin(middle))
                    labels.append((category, int(count), anchor))
            angle = end
    axis.set_axis_off()
    axis.annotate(
        f"{total:,}\nunique\npeptides",
        (0, 0),
        ha="center",
        va="center",
        fontsize=plot_settings.font_sizes["medium"],
    )
    _place_labels(axis, labels, total)
    axis.set_aspect("equal")


def _place_labels(axis: plt.Axes, labels: list, total: int) -> None:
    font = plot_settings.font_sizes["medium"]
    text_artists = []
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
    maximum_radius = width / 2 - max(minimum_widths) - pad - 2 * row_gap
    radius = min(width / 5, maximum_radius)
    gap = min(font * figure.dpi / PT_PER_INCH * 3.2, width / 2 - radius - max(minimum_widths) - pad)
    if radius <= 0 or gap <= 0:
        raise ValueError("Ring labels do not fit the selected panel width")
    ring_bounds = Bbox.union([patch.get_path().get_extents(patch.get_patch_transform()) for patch in axis.patches])
    edges = {-1: ring_bounds.x0, 1: ring_bounds.x1}
    extent_y = radius
    for side, group in groups.items():
        column_width = width / 2 - abs(edges[side]) * radius - gap - pad
        for text, _, _ in group:
            _wrap_ring_label(text, column_width, renderer)
        for text, center, height in _compact_label_centers(group, row_gap, renderer, radius):
            text.set_position((edges[side] + side * gap / radius, center / radius))
            extent_y = max(extent_y, abs(center) + height / 2)
    extent_x = width / (2 * radius)
    axis.set_xlim(-extent_x, extent_x)
    axis.set_ylim(-(extent_y + pad) / radius, (extent_y + pad) / radius)
    _draw_label_connectors(axis, text_artists, edges, gap / radius, pad / radius)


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


def _compact_label_centers(group: list, gap: float, renderer: RendererBase, radius: float) -> list[tuple]:
    heights = np.array([text.get_window_extent(renderer).height for text, _, _ in group])
    offsets = np.r_[0, np.cumsum((heights[:-1] + heights[1:]) / 2 + gap)]
    targets = np.array([anchor[1] * radius * 1.02 for _, anchor, _ in group])
    extent = max(radius, (offsets[-1] + (heights[0] + heights[-1]) / 2) / 2)
    lower = -extent + heights[0] / 2
    upper = extent - heights[-1] / 2 - offsets[-1]
    centers = np.clip(isotonic_regression(targets - offsets).x, lower, max(lower, upper)) + offsets
    return [(text, center, height) for (text, _, _), center, height in zip(group, centers, heights, strict=True)]


def _draw_label_connectors(axis: plt.Axes, labels: list, edges: dict, gap: float, pad: float) -> None:
    for text, anchor, side in labels:
        line_end = text.get_position()[0] - side * pad
        elbow = edges[side] + side * (gap - pad) / 2
        axis.plot(
            [anchor[0] * 1.02, elbow, line_end],
            [anchor[1] * 1.02, text.get_position()[1], text.get_position()[1]],
            color="0.4",
            linewidth=plot_settings.linewidths["small"],
            clip_on=False,
        )


def _draw_own_coverage(axis: plt.Axes, coverage: pd.DataFrame, lanes: list[plt.Axes]) -> None:
    assert len(lanes) == 3
    assert coverage.locus.isin(LOCUS_COLORS).all()
    axis.set(xlim=IMGT_LIMITS, ylim=(0, 1))
    axis.set_yticks([])
    axis.set_xticks(IMGT_TICKS)
    axis.tick_params(
        labelsize=plot_settings.font_sizes["medium"], pad=1, length=2, width=plot_settings.linewidths["small"]
    )
    axis.spines[:].set_visible(False)
    axis.set_xlabel("Schematic IMGT V-domain position", fontsize=plot_settings.font_sizes["medium"], labelpad=1)
    axis.set_ylabel("Own-repertoire matches (log)", fontsize=plot_settings.font_sizes["medium"], labelpad=14)
    axis.set_title("Own-donor BCR V-domain coverage", fontsize=plot_settings.font_sizes["medium"], pad=2)
    peak = max(1, int(coverage.donor_peptide_pairs.max())) if len(coverage) else 1
    for lane, locus in zip(lanes, ("IGH", "IGL", "IGK"), strict=True):
        _draw_coverage_lane(lane, coverage, locus, peak)
    for label, start, end in REGIONS:
        color = CDR_COLORS.get(label, FRAMEWORK_COLOR)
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
    axis.bar(positions, heights, width=1, color=SEARCH_COLORS["alphanovo"], linewidth=0)
    axis.set_yscale("log")
    axis.set(xlim=IMGT_LIMITS, ylim=(0.8, 10 ** math.ceil(math.log10(max(peak, 2)))))
    axis.minorticks_off()
    ticks = [10**power for power in range(0, math.floor(math.log10(max(peak, 2))) + 1, 2)]
    axis.set_yticks(ticks, labels=[str(value) for value in ticks])
    axis.set_xticks(IMGT_TICKS, labels=[])
    axis.tick_params(
        labelsize=plot_settings.font_sizes["medium"], pad=1, length=1, width=plot_settings.linewidths["small"]
    )
    axis.spines[["top", "right"]].set_visible(False)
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
                edgecolor=LOCUS_COLORS[locus],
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
            color=LOCUS_COLORS[locus],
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
    axis.set_xlabel("PEP ↓ (lower is better)", fontsize=plot_settings.font_sizes["medium"])
    axis.set_ylabel("Accepted hits per category (%)", fontsize=plot_settings.font_sizes["medium"])
    axis.set_xlim(0, 0.01)
    axis.set_ylim(bottom=0)
    axis.tick_params(labelsize=plot_settings.font_sizes["medium"])
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(visible=False)
    axis.legend(
        frameon=False, fontsize=plot_settings.font_sizes["medium"], borderpad=0, loc="upper right", handlelength=1.5
    )
    if example_pep is not None:
        _mark_example(axis, histogram, example_pep)


def _mark_example(axis: plt.Axes, histogram: pd.DataFrame, example_pep: float) -> None:
    if not np.isfinite(example_pep) or not 0 <= example_pep <= 0.01:
        raise ValueError("Example PEP must lie within the plotted PEP domain")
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
    values = counts.set_index("search_space").loc[["Reference", "+ AlphaNovo"]]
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
                    (reference[index], 0, SEARCH_COLORS["reference"]),
                    (novo[index], reference[index], SEARCH_COLORS["alphanovo"]),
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
                    color=SEARCH_COLORS["alphanovo"] if column == 1 else "black",
                    gid=identifier,
                )
                if count == 0 and previous_label is not None:
                    renderer = axis.figure.canvas.get_renderer()
                    previous_box = previous_label.get_window_extent(renderer)
                    box = text.get_window_extent(renderer)
                    shift = max(0, previous_box.x1 + padding * axis.figure.dpi / PT_PER_INCH - box.x0)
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


def run(config: dict) -> None:
    """Draw Figure 4 from the scientific tables and the selected raw extraction."""
    settings = config["figure4_layout"]
    source = Path(settings["source_dir"])
    pep = Path(settings["pep_distribution_dir"])
    evidence = Path(settings["cdr_evidence_dir"])
    example = json.loads((evidence / "example.json").read_text())
    receipt = json.loads((evidence / "panel_f_dia_evidence_receipt.json").read_text())
    fragments = pd.read_csv(evidence / "panel_f_dia_fragments.csv")
    xic = pd.read_csv(evidence / "panel_f_dia_xic.csv")

    apply_panel_style()
    figure = plt.figure(
        figsize=(plot_settings.preset_sizes["double"] / MM_PER_INCH, 116 / MM_PER_INCH), dpi=plot_settings.export["dpi"]
    )
    names = ("search", "ring", "coverage", "pep", "mirror", "xic", "track", "zoom")
    axes = {name: figure.add_axes([0.1, 0.1, 0.3, 0.4], label=name) for name in names}
    axes["ppm"] = figure.add_axes([0.1, 0.1, 0.3, 0.1], sharex=axes["mirror"], label="ppm")
    lanes = [axes["coverage"].inset_axes([0, bottom, 1, 0.17]) for bottom in (0.55, 0.31, 0.07)]
    # Ring label packing uses the final column width when choosing line breaks.
    axes["ring"].set_position([0.24, 0.55, 0.38, 0.40])
    _draw_rings(axes["ring"], pd.read_csv(source / "ring_counts.tsv", sep="\t"))
    axes["ring"].set_anchor("N")
    axes["ring"].text(
        0.5,
        -0.02,
        "Inner: direct mapping   Outer: partial or possible mapping",
        transform=axes["ring"].transAxes,
        ha="center",
        va="top",
        fontsize=plot_settings.font_sizes["small"],
    )
    draw_search_yield(axes["search"], pd.read_csv(config["figure4"]["search_yield_counts"], sep="\t"))
    _draw_own_coverage(axes["coverage"], pd.read_csv(source / "own_airr_imgt_coverage.tsv", sep="\t"), lanes)
    draw_distribution(
        axes["pep"],
        pd.read_csv(pep / "histogram.tsv", sep="\t"),
        pd.read_csv(pep / "summary.tsv", sep="\t"),
        example["dia_pep"],
    )
    draw_region_context(axes["track"], example)
    draw_sequence_zoom(axes["zoom"], example, fragments)
    link_sequence_zoom(axes["track"], axes["zoom"], example)
    axes["track"].set_title("Peptide evidence")
    axes["ring"].set_title("Peptide provenance")
    axes["pep"].set_title("PEP distributions")
    axes["xic"].set_title("DIA fragments")
    spectra.draw_evidence(
        axes,
        fragments,
        xic,
        example["dia_sequence"],
        f"PEP {example['dia_pep']:.4g}, r = {receipt['mirror_pearson']:.2f}",
        {
            "fragment_label_offsets_pt": settings["fragment_label_offsets_pt"],
            "xic_legend": {"loc": "upper right", "ncols": 2},
        },
    )
    _place_panels(figure, axes)
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    try:
        layout.save_artwork(figure, output / "fig4.pdf")
    finally:
        plt.close(figure)


def _place_panels(figure: plt.Figure, axes: dict[str, plt.Axes]) -> None:
    width, height = layout.page_size_pt(figure)
    gap = plot_settings.axes["title_pad"]
    top_height = 0.42 * height
    letters = {}

    def place() -> list[float]:
        positions = []
        for top, row_height, cells, weights in (
            (gap, top_height, (("search",), ("ring",), ("coverage",)), (0.23, 0.40, 0.37)),
            (
                top_height + 3 * gap,
                height - top_height - 4 * gap,
                (("pep",), ("track", "zoom", "mirror", "ppm"), ("xic",)),
                (0.3, 0.42, 0.28),
            ),
        ):
            margins = {name: layout.decorations_pt(axes[name]) for cell in cells for name in cell}
            cell_widths = [
                (max(margins[name][0] for name in cell), max(margins[name][2] for name in cell), None, weight)
                for cell, weight in zip(cells, weights, strict=True)
            ]
            across = layout.columns(width - 2 * gap, 2 * gap, cell_widths)
            headline = max(margins[cell[0]][1] for cell in cells)
            for cell, (edge, left, span) in zip(cells, across, strict=True):
                heights = [1.0] if len(cell) == 1 else [0.11, 0.24, 0.50, 0.15]
                extra = headline + sum(margins[name][3] for name in cell)
                extra += sum(margins[name][1] + gap for name in cell[1:])
                cursor = top + headline
                for name, fraction in zip(cell, heights, strict=True):
                    if name != cell[0]:
                        cursor += margins[name][1] + gap
                    inner = fraction * (row_height - extra)
                    box = (gap + left, cursor, span, inner)
                    axes[name].set_position(layout.page_rect(figure, *box))
                    positions.extend(box)
                    cursor += inner + margins[name][3]
                letters[cell[0]] = edge + gap
        return positions

    layout.settle_layout(figure, place)
    for letter, (name, left) in zip("abcdef", letters.items(), strict=True):
        axis = axes[name]
        layout.panel_letter(figure, left, layout.title_baseline_pt(axis), letter)
        bounds = axis.get_position()
        axis.title.set_ha("left")
        title_left = left + layout.text_width(letter, plot_settings.panel_label["size"]) + gap
        axis.title.set_x((title_left / width - bounds.x0) / bounds.width)


def main(config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml"))) -> None:
    """Render Figure 4 using the configured search, peptide and DIA evidence tables."""
    run(load_config(config_path))


if __name__ == "__main__":
    typer.run(main)
