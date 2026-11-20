"""Render Figure 4 from prepared search counts, peptide provenance and DIA evidence.

The top row shows search yield, provenance and coverage of the donors' BCR sequences.
The bottom row shows accepted-hit PEP distributions and a selected peptide with its
observed and predicted fragment intensities, mass errors and chromatograms.
"""

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from cdr_example.select_example import validate_example_selection
from loguru import logger
from matplotlib.backend_bases import RendererBase
from matplotlib.patches import Rectangle, Wedge
from matplotlib.transforms import Bbox
from omegaconf import OmegaConf
from scipy.optimize import isotonic_regression

from alphanovo.constants.imgt import REGIONS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from alphanovo.utils.figures.layout import panel_letter, save_artwork
from alphanovo.utils.figures.plasma_palette import (
    CATEGORY_COLORS,
    CDR_COLORS,
    FRAMEWORK_COLOR,
    LOCUS_COLORS,
    SEARCH_COLORS,
)
from experiments.plasma.figures.plot_cdr_evidence import (
    EXPANDED_EVIDENCE_HEIGHT_MM,
    CDREvidence,
    draw_single_example,
    load_cdr_evidence,
    render_cdr_evidence,
)
from experiments.plasma.figures.plot_pep_distribution import _draw as pep_panel
from experiments.plasma.figures.plot_pep_distribution import draw_distribution, load_distribution
from experiments.plasma.figures.search_yield import draw_search_yield, search_yield_panel

COVERAGE_SIZE = ("0.4", "0.2")
COVERAGE_AXES = (0.14, 0.17, 0.831, 0.73)
IMGT_TICKS = (REGIONS[0][1], *(start for label, start, _ in REGIONS if label.startswith("CDR")), REGIONS[-1][2])
IMGT_LIMITS = (IMGT_TICKS[0] - 0.5, IMGT_TICKS[-1] + 0.5)


CATEGORY_LABELS = {
    "reference": "Reference",
    "airr": "Direct IG",
    "no_direct": "No direct evidence",
    "inferred_airr": "Possible IG",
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


PANEL_TITLES = {
    "a": "Search yield",
    "b": "Peptide provenance",
    "c": "Own-donor BCR V-domain coverage",
    "d": "PEP distributions",
    "e": "Peptide evidence",
    "f": "DIA fragments",
}


def main(
    config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml"), exists=True, dir_okay=False),
) -> None:
    """Render Figure 4 using the configured search, peptide and DIA evidence tables."""
    config = OmegaConf.load(config_path).figure4_layout
    render(
        source_dir=Path(config.source_dir),
        output_dir=Path(config.output_dir),
        cdr_evidence_dir=Path(config.cdr_evidence_dir),
        pep_distribution_dir=Path(config.pep_distribution_dir),
    )


def render(source_dir: Path, output_dir: Path, cdr_evidence_dir: Path, pep_distribution_dir: Path) -> None:
    """Draw the six paper panels and export editable artwork.

    Parameters
    ----------
    source_dir : pathlib.Path
        Prepared Figure 4 scientific tables.
    output_dir : pathlib.Path
        Fresh destination for the assembled figure, panels and manifest.
    cdr_evidence_dir, pep_distribution_dir : pathlib.Path
        Selected DIA example with spectra and chromatograms, and the accepted-hit PEP distribution.
    """
    if output_dir.exists():
        raise typer.BadParameter("Figure 4 output directory must not already exist", param_hint="--output-dir")
    evidence = load_cdr_evidence(cdr_evidence_dir)
    example = evidence.example
    selection = validate_example_selection(pep_distribution_dir, example)
    histogram, summary, pep_paths = load_distribution(pep_distribution_dir)
    tables = {
        name: pd.read_csv(source_dir / name, sep="\t")
        for name in ("ring_counts.tsv", "own_airr_imgt_coverage.tsv", "search_yield_counts.tsv")
    }
    project = json.loads((source_dir / "figure_manifest.json").read_text())["project"]
    output_dir.mkdir(parents=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "render.log")
    panel_dir = output_dir / "panels"
    workflow = tables["ring_counts.tsv"].workflow.iloc[0]
    ring = _ring_panel(tables["ring_counts.tsv"])
    coverage = _coverage_panel(tables["own_airr_imgt_coverage.tsv"])
    search = search_yield_panel(tables["search_yield_counts.tsv"])
    pep = pep_panel(histogram, summary, example["dia_pep"])
    try:
        panel_exports = []
        for figure, stem in (
            (search, "plasma_search_yield"),
            (pep, "pep_distribution"),
            (ring, f"{workflow}_{project}_evidence_rings"),
            (coverage, f"{workflow}_own_airr_imgt_coverage"),
        ):
            panel_exports.extend(_save_formats(figure, panel_dir, stem))
        _compact_ring(ring)
        layout = _assemble_top_row([ring, coverage, search], tables)
        _append_cdr_example(ring, layout, evidence, (histogram, summary, pep))
        exports = _save_formats(ring, output_dir, "fig4")
    finally:
        for figure in (ring, coverage, search, pep):
            plt.close(figure)
    render_cdr_evidence(evidence, panel_dir)
    panel_exports.extend(panel_dir / f"cdr_evidence.{suffix}" for suffix in ("pdf", "png"))
    receipt = {
        "source_dir": str(source_dir.resolve()),
        "cdr_evidence_dir": str(cdr_evidence_dir.resolve()),
        "pep_distribution_dir": str(pep_distribution_dir.resolve()),
        "selected_pep_example": selection,
        "outputs": [path.name for path in exports],
        "standalone_outputs": [str(path.relative_to(output_dir)) for path in panel_exports],
        "layout": layout,
        "panel_titles": PANEL_TITLES,
        "panel_spatial_order": [["a", "b", "c"], ["d", "e", "f"]],
        "font_pt": plot_settings.font_sizes["medium"],
        "panel_letter_pt": plot_settings.panel_label["size"],
        "search_yield": {
            "observation_unit": "Accepted DIA report rows, retaining repeated run/precursor observations.",
            "peptide_unit": "Distinct literal Stripped.Sequence",
            "gain_definition": "100 * (extended_total / reference_total - 1)",
            "components": ["Explicit reference/shared report assignments", "AlphaNovo-only"],
        },
        "pep_histogram": {
            "inputs": pep_paths,
            "unit": "Each accepted DIA report hit, retaining repeated run/precursor observations.",
            "normalization": "100 * bin hits / all accepted hits in the category",
            "bin_edges": sorted(set(histogram.left) | {float(histogram.right.max())}),
            "right_endpoint_included": True,
            "category_denominators": summary.set_index("category").hits.to_dict(),
            "example_pep": example["dia_pep"],
            "example_marker_height": "Percentage in the Direct IG bin containing the selected PEP",
        },
    }
    (output_dir / "composite_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Rendered Figure 4 in {}", output_dir)


def _assemble_top_row(figures: list[plt.Figure], tables: dict[str, pd.DataFrame]) -> dict:
    ring, _, search = figures
    search.axes[0].set_title("")
    _tighten_panel(search)
    sizes = [figure.get_size_inches() * 25.4 for figure in figures]
    gap = plot_settings.font_sizes["small"] * 25.4 / 72 * 0.4
    stamp_band = plot_settings.panel_label["size"] * 25.4 / 72 + gap
    width = plot_settings.preset_sizes["1"]
    search_width = width - sizes[0][0] - sizes[1][0] - 2 * gap
    axis = search.axes[0]
    position = axis.get_position().frozen()
    left = position.x0 * search.bbox.width
    right = (1 - position.x1) * search.bbox.width
    search.set_figwidth(search_width / 25.4)
    axis.set_position((left / search.bbox.width, position.y0, 1 - (left + right) / search.bbox.width, position.height))
    sizes[2][0] = search_width
    row_bottom = EXPANDED_EVIDENCE_HEIGHT_MM + stamp_band + gap
    top = row_bottom + max(size[1] for size in sizes)
    page = [width, top + stamp_band]
    panels = [
        [search_width + gap, top - sizes[0][1], *sizes[0]],
        [width - sizes[1][0], top - sizes[1][1], *sizes[1]],
        [0, top - sizes[2][1], *sizes[2]],
    ]
    positions = [[axis.get_position().frozen() for axis in source.axes] for source in figures]
    texts = [(text, text.get_position()) for text in ring.texts]
    ring.set_size_inches(width / 25.4, page[1] / 25.4)
    for axis, position in zip(ring.axes, positions[0], strict=True):
        axis.set_position(_placed_position(position, panels[0], page))
    x0, y0, panel_width, panel_height = panels[0]
    for text, (x, y) in texts:
        text.set_position(((x0 + x * panel_width) / width, (y0 + y * panel_height) / page[1]))
    coverage_axes = [ring.add_axes(_placed_position(position, panels[1], page)) for position in positions[1]]
    _draw_own_coverage(coverage_axes[0], tables["own_airr_imgt_coverage.tsv"], coverage_axes[1:])
    coverage_axes[0].set_title("")
    search_axis = ring.add_axes(_placed_position(positions[2][0], panels[2], page))
    draw_search_yield(search_axis, tables["search_yield_counts.tsv"])
    search_axis.set_title("")
    for label, (x, y, _, height) in zip("bca", panels, strict=True):
        _stamp_panel(ring, label, (x + gap) / width, (y + height + gap) / page[1])
    return {
        "page_mm": page,
        **dict(zip(("ring_panel_mm", "coverage_panel_mm", "search_yield_panel_mm"), panels, strict=True)),
    }


def _append_cdr_example(
    figure: plt.Figure,
    layout: dict,
    evidence: CDREvidence,
    pep: tuple[pd.DataFrame, pd.DataFrame, plt.Figure],
) -> None:
    width, height = layout["page_mm"]
    gap = plot_settings.font_sizes["small"] * 25.4 / 72 * 0.4
    evidence_width = plot_settings.preset_sizes["0.625"]
    pep_width = plot_settings.preset_sizes["0.33"]
    row_left = (width - evidence_width - gap - pep_width) / 2
    bounds = (row_left + pep_width + gap, 0, evidence_width, EXPANDED_EVIDENCE_HEIGHT_MM)
    layout["pep_panel_mm"] = [row_left, 0, pep_width, EXPANDED_EVIDENCE_HEIGHT_MM]
    _append_pep_distribution(figure, layout, pep, evidence.example["dia_pep"])
    evidence_axes = draw_single_example(
        figure,
        bounds,
        evidence,
        locator_above=True,
        sequence_padding_mm=2 * plot_settings.font_sizes["medium"] * 25.4 / 72,
    )
    evidence_axes["xic"].set_title("")
    title_y = (bounds[1] + bounds[3] + gap) / height
    _stamp_panel(figure, "e", (bounds[0] + gap) / width, title_y)
    _stamp_panel(figure, "f", evidence_axes["xic"].get_position().x0 + gap / width, title_y)
    layout["cdr_panels_mm"] = [list(bounds)]


def _append_pep_distribution(
    figure: plt.Figure,
    layout: dict,
    pep: tuple[pd.DataFrame, pd.DataFrame, plt.Figure],
    example_pep: float,
) -> None:
    histogram, summary, source = pep
    panel, page = layout["pep_panel_mm"], layout["page_mm"]
    axis = figure.add_axes(_placed_position(source.axes[0].get_position(), panel, page))
    draw_distribution(axis, histogram, summary, example_pep)
    gap = plot_settings.font_sizes["small"] * 25.4 / 72 * 0.4
    figure.canvas.draw()
    legend = axis.get_legend()
    position = axis.get_position()
    legend_bottom = figure.transFigure.inverted().transform(
        (0, legend.get_window_extent(figure.canvas.get_renderer()).y0)
    )[1]
    legend.set_bbox_to_anchor(position, transform=figure.transFigure)
    axis.set_position([position.x0, position.y0, position.width, legend_bottom - gap / page[1] - position.y0])
    _stamp_panel(figure, "d", gap / page[0], (panel[1] + panel[3] + gap) / page[1])


def _compact_ring(figure: plt.Figure) -> None:
    axis = figure.axes[0]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    pixels_per_point = figure.dpi / 72
    gap = plot_settings.font_sizes["medium"] * pixels_per_point * 0.5
    patches = Bbox.union([patch.get_window_extent(renderer) for patch in axis.patches])
    labels = [text for text in axis.texts if (text.get_gid() or "").startswith("ring_label_")]
    for text in labels:
        side = -1 if text.get_ha() == "right" else 1
        original = axis.transData.transform(text.get_position())
        edge = patches.x0 if side < 0 else patches.x1
        target = edge + side * gap
        moved = axis.transData.inverted().transform((target, original[1]))
        text.set_position(moved)
    box = Bbox.union([patches, *(text.get_window_extent(renderer) for text in axis.texts)])
    padding = plot_settings.font_sizes["small"] * pixels_per_point * 0.2
    left, right = box.x0 - padding, box.x1 + padding
    width = figure.bbox.width
    position = axis.get_position().frozen()
    texts = [(text, text.get_position()) for text in figure.texts]
    figure.set_figwidth((right - left) / figure.dpi)
    axis.set_position(
        (
            (position.x0 * width - left) / (right - left),
            position.y0,
            position.width * width / (right - left),
            position.height,
        )
    )
    for text, (x, y) in texts:
        text.set_position(((x * width - left) / (right - left), y))
    radius_scale = 0.8
    for patch in axis.patches:
        patch.set_radius(patch.r * radius_scale)
        patch.set_width(patch.width * radius_scale)
    padding_data = padding / axis.transData.get_matrix()[0, 0]
    for text, line in zip(labels, axis.lines, strict=True):
        side = -1 if text.get_ha() == "right" else 1
        target_x, target_y = text.get_position()
        end = target_x - side * padding_data
        line.set_data(
            [line.get_xdata()[0] * radius_scale, end - side * padding_data, end],
            [line.get_ydata()[0] * radius_scale, target_y, target_y],
        )


def _stamp_panel(figure: plt.Figure, label: str, x: float, y: float) -> None:
    width, height = figure.get_size_inches() * 72
    letter = panel_letter(figure, x * width, (1 - y) * height, label)
    letter.set_gid(f"panel-{label}-letter")
    renderer = figure.canvas.get_renderer()
    space, _, _ = renderer.get_text_width_height_descent(" ", letter.get_fontproperties(), ismath=False)
    offset = (letter.get_window_extent(renderer).width + space) / figure.bbox.width
    figure.text(
        x + offset,
        y,
        PANEL_TITLES[label],
        ha="left",
        va="baseline",
        fontsize=plot_settings.font_sizes["medium"],
        fontweight="normal",
        gid=f"panel-{label}-title",
    )


def _placed_position(position: Bbox, panel: list[float], page: list[float]) -> tuple:
    x, y, width, height = panel
    return (
        (x + position.x0 * width) / page[0],
        (y + position.y0 * height) / page[1],
        position.width * width / page[0],
        position.height * height / page[1],
    )


def _ring_panel(counts: pd.DataFrame) -> plt.Figure:
    width_mm = plot_settings.preset_sizes["0.5"]
    figure, axes = create_figure(
        figsize=(width_mm / 25.4, width_mm / 25.4), subplots_kwargs={"constrained_layout": False}
    )
    figure.set_dpi(plot_settings.resolution["dpi"])
    axis = axes[0]
    axis.set_position((0, 0, 1, 1))
    _draw_rings(axis, counts)
    caption = "Inner: direct mapping\nOuter: partial or possible mapping"
    subtitle = figure.text(
        0.5,
        0.015,
        caption,
        ha="center",
        va="bottom",
        fontsize=plot_settings.font_sizes["medium"],
    )
    _pack_panel(figure, axis, subtitle)
    _tighten_panel(figure, fixed_width=True)
    return figure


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
    axis.set_aspect("equal")
    axis.set_axis_off()
    axis.annotate(
        f"{total:,}\nunique\npeptides",
        (0, 0),
        ha="center",
        va="center",
        fontsize=plot_settings.font_sizes["medium"],
    )
    _place_labels(axis, labels, total)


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
    row_gap = font * figure.dpi / 72 * 0.2
    pad = font * figure.dpi / 72 * 0.2
    maximum_radius = width / 2 - max(minimum_widths) - pad - 2 * row_gap
    radius = min(width / 5, maximum_radius)
    gap = min(font * figure.dpi / 72 * 3.2, width / 2 - radius - max(minimum_widths) - pad)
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


def _pack_panel(figure: plt.Figure, axis: plt.Axes, subtitle: plt.Text) -> None:
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    pixels_to_mm = 25.4 / figure.dpi
    width_mm = figure.get_figwidth() * 25.4
    body = axis.get_window_extent(renderer)
    subtitle_height = subtitle.get_window_extent(renderer).height * pixels_to_mm
    padding = plot_settings.font_sizes["small"] * 0.25 * 25.4 / 72
    body_width = body.width * pixels_to_mm
    body_height = body.height * pixels_to_mm
    height_mm = body_height + subtitle_height + 3 * padding
    figure.set_size_inches(width_mm / 25.4, height_mm / 25.4)
    axis.set_position(
        (
            (width_mm - body_width) / (2 * width_mm),
            (subtitle_height + 2 * padding) / height_mm,
            body_width / width_mm,
            body_height / height_mm,
        )
    )
    subtitle.set_position((0.5, padding / height_mm))


def _coverage_panel(coverage: pd.DataFrame) -> plt.Figure:
    figure, axes = create_figure(figsize=COVERAGE_SIZE, subplots_kwargs={"constrained_layout": False})
    figure.set_figheight(figure.get_figheight() + 3 * plot_settings.font_sizes["small"] / 72 * 1.4)
    axes[0].set_position(COVERAGE_AXES)
    lanes = _coverage_lane_axes(figure, axes[0])
    _draw_own_coverage(axes[0], coverage, lanes)
    _tighten_panel(figure)
    return figure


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


def _coverage_lane_axes(figure: plt.Figure, axis: plt.Axes) -> list[plt.Axes]:
    bounds = axis.get_position()
    gap = plot_settings.font_sizes["small"] / 72 / figure.get_figheight() * 2
    height = (bounds.height * 0.78 - 3 * gap) / 3
    return [
        figure.add_axes((bounds.x0, bounds.y0 + index * (height + gap), bounds.width, height)) for index in (2, 1, 0)
    ]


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
    strip = plot_settings.font_sizes["small"] * axis.figure.dpi / 72 * 1.4 / axis.bbox.height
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


def _tighten_panel(figure: plt.Figure, *, fixed_width: bool = False) -> None:
    bounds = _panel_bounds(figure)
    padding = plot_settings.font_sizes["small"] * figure.dpi / 72 * 0.2
    bounds = Bbox.from_extents(bounds.x0 - padding, bounds.y0 - padding, bounds.x1 + padding, bounds.y1 + padding)
    width, height = figure.bbox.size
    if fixed_width:
        bounds = Bbox.from_extents(0, bounds.y0, width, bounds.y1)
    positions = [axis.get_position().frozen() for axis in figure.axes]
    texts = [(text, text.get_position()) for text in figure.texts]
    figure.set_size_inches(bounds.width / figure.dpi, bounds.height / figure.dpi)
    for axis, position in zip(figure.axes, positions, strict=True):
        axis.set_position(
            (
                (position.x0 * width - bounds.x0) / bounds.width,
                (position.y0 * height - bounds.y0) / bounds.height,
                position.width * width / bounds.width,
                position.height * height / bounds.height,
            )
        )
    for text, (x, y) in texts:
        text.set_position(((x * width - bounds.x0) / bounds.width, (y * height - bounds.y0) / bounds.height))


def _panel_bounds(figure: plt.Figure) -> Bbox:
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    boxes = [axis.get_tightbbox(renderer) for axis in figure.axes if axis.get_visible()]
    boxes.extend(artist.get_window_extent(renderer) for artist in (*figure.texts, *figure.legends))
    return Bbox.union([box for box in boxes if box is not None])


def _save_formats(figure: plt.Figure, directory: Path, stem: str) -> list[Path]:
    path = directory / f"{stem}.pdf"
    save_artwork(figure, path)
    return [path, path.with_suffix(".png")]


if __name__ == "__main__":
    typer.run(main)
