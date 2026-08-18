"""Compact static Sankey of the plasma peptide-origin split.

Plotly provides the Sankey layout and Kaleido exports fixed PDF, SVG, and PNG
artwork. The standalone HTML contains that exported SVG inline; canvas
dimensions, typography, colour, and resolution come from the shared manuscript
settings.

Plotly and Kaleido are development dependencies. Current Kaleido drives a
headless Chrome rather than bundling a renderer. Install its browser once:

    uv run plotly_get_chrome -y
    uv run python -m experiments.peptide_prism.plasma_sankey_plotly
"""

import math
from html import escape
from pathlib import Path
from typing import NamedTuple

import plotly.graph_objects as go
import typer
from loguru import logger
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from plotly.colors import hex_to_rgb

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_FONT_FAMILY, assert_manuscript_font
from experiments.peptide_prism.panel_style import DEFAULT_OUT_DIR, TEXT_COLOR
from experiments.peptide_prism.plasma_panel_data import DEFAULT_DATA_ROOT, OriginGroup, load_grouped_origins

app = typer.Typer(add_completion=False)


# Plotly uses CSS pixels in layout dimensions and point sizes in the artwork contract.
CSS_DPI = 96
FONT_LARGE_PT = plot_settings.font_sizes["large"]
FONT_LARGE_PX = FONT_LARGE_PT * CSS_DPI / 72
FONT_SMALL_PX = plot_settings.font_sizes["small"] * CSS_DPI / 72
NATIVE_WIDTH_PX = round(plot_settings.preset_sizes["single"] / 25.4 * CSS_DPI)
NATIVE_HEIGHT_PX = round(plot_settings.preset_sizes["0.33"] / 25.4 * CSS_DPI)
PNG_SCALE = plot_settings.resolution["dpi"] / CSS_DPI

# Dark has weaker target/decoy separation than coding sequence. The two
# CDS-variant leaves are omitted because their combined count is too small to
# remain legible in this compact panel. Unknown retains the full unmatched set.
OMITTED_GROUPS = frozenset({"Dark"})
OMITTED_CHILDREN = frozenset(
    {
        ("Coding sequence", "variant public"),
        ("Coding sequence", "variant private"),
    }
)


def _visible_groups(groups: list[OriginGroup]) -> list[OriginGroup]:
    """Remove categories excluded from the compact origin panel."""
    visible = []
    for group, colour, children in groups:
        if group in OMITTED_GROUPS:
            continue
        visible_children = [child for child in children if (group, child[0]) not in OMITTED_CHILDREN]
        if visible_children:
            visible.append((group, colour, visible_children))
    return visible


def _annotate_leaves(
    figure: go.Figure,
    notes: list[tuple[float, str]],
    *,
    sankey_right: float,
    label_offset: float,
) -> None:
    """Write each leaf label into the measured strip beside the Sankey."""
    for centre, note in notes:
        figure.add_annotation(
            text=note,
            xref="paper",
            yref="paper",
            x=sankey_right + label_offset,
            y=1.0 - centre,
            xanchor="left",
            yanchor="middle",
            showarrow=False,
            font={"family": MANUSCRIPT_FONT_FAMILY, "size": FONT_LARGE_PX, "color": TEXT_COLOR},
        )


def _label_layout(notes: list[tuple[float, str]], width: int) -> tuple[float, float]:
    """Return the Sankey edge and label offset from rendered Arimo extents."""
    font = FontProperties(family=MANUSCRIPT_FONT_FAMILY, size=FONT_LARGE_PT)
    widest_points = max(TextPath((0, 0), note, prop=font).get_extents().width for _, note in notes)
    gap_points = plot_settings.font_sizes["small"]
    strip_pixels = (widest_points + 2 * gap_points) * CSS_DPI / 72
    sankey_right = 1 - strip_pixels / width
    if not 0.5 < sankey_right < 1:
        raise ValueError("leaf-label strip leaves too little room for the Sankey")
    return sankey_right, gap_points * CSS_DPI / 72 / width


def _rgba(hex_colour: str, alpha: float) -> str:
    red, green, blue = hex_to_rgb(hex_colour)
    return f"rgba({red},{green},{blue},{alpha})"


class _SankeyLayout(NamedTuple):
    """Node and link arrays for one Sankey, with the leaf labels drawn separately."""

    labels: list[str]
    colours: list[str]
    xs: list[float]
    ys: list[float]
    sources: list[int]
    targets: list[int]
    values: list[float]
    link_colours: list[str]
    leaf_notes: list[tuple[float, str]]
    margin_pixels: int


def _layout_spacing(height: int) -> tuple[float, float, int]:
    """Derive node gaps and outer margins from the rendered manuscript font."""
    if height <= 0:
        raise ValueError("Sankey height must be positive")
    font = FontProperties(family=MANUSCRIPT_FONT_FAMILY, size=FONT_LARGE_PT)
    line_height_points = TextPath((0, 0), "Ag", prop=font).get_extents().height
    line_height_pixels = line_height_points * CSS_DPI / 72
    stroke_pixels = plot_settings.linewidths["large"] * CSS_DPI / 72
    leaf_gap = (line_height_pixels + 2 * stroke_pixels) / height
    group_gap = (2 * line_height_pixels + 2 * stroke_pixels) / height
    margin_pixels = math.ceil(line_height_pixels + 2 * stroke_pixels)
    return group_gap, leaf_gap, margin_pixels


def _context_margin(height: int) -> int:
    """Reserve the measured top band for the four-line scale annotation."""
    _, _, outer_margin = _layout_spacing(height)
    context_height = math.ceil(4 * FONT_SMALL_PX * 1.2)
    top_margin = outer_margin + context_height
    if top_margin >= height:
        raise ValueError("Sankey height leaves no room below its scale annotation")
    return top_margin


def _annotate_context(figure: go.Figure, shown_total: int, accepted_total: int) -> None:
    """Disclose the subset denominator and hierarchical ribbon transform."""
    omitted = accepted_total - shown_total
    figure.add_annotation(
        text=(
            f"{shown_total:,}/{accepted_total:,} shown; {omitted:,} Dark/CDS-variant assignments omitted"
            "<br>Group width ∝ log10(group n + 1)"
            "<br>Child share ∝ log10(child n + 1)"
            "<br>Labels: exact peptide counts"
        ),
        xref="paper",
        yref="paper",
        x=0,
        y=1,
        xanchor="left",
        yanchor="bottom",
        align="left",
        showarrow=False,
        font={"family": MANUSCRIPT_FONT_FAMILY, "size": FONT_SMALL_PX, "color": TEXT_COLOR},
    )


def _layout_nodes(
    groups: list[OriginGroup],
    total: int,
    height: int,
) -> _SankeyLayout:
    """Place every node and size every ribbon."""
    group_gap, leaf_gap, margin_pixels = _layout_spacing(height)
    labels = [f"{total:,}<br>accepted<br>peptides"]
    colours = [TEXT_COLOR]
    xs = [0.001]
    ys = [0.5]
    sources: list[int] = []
    targets: list[int] = []
    values: list[float] = []
    link_colours: list[str] = []
    # Plotly anchors last-layer node labels to the left of the bar, over the ribbon, and
    # exposes no per-node override. Leaves therefore carry an empty label and are annotated.
    leaf_notes: list[tuple[float, str]] = []

    def width_of(count: int) -> float:
        return math.log10(count + 1)

    group_totals = [sum(count for _, count, _ in children) for _, _, children in groups]
    widths = [width_of(group_total) for group_total in group_totals]
    total_width = sum(widths)
    # Reserve the gaps before sizing bands, or they overflow.
    leaf_gaps = sum(len(kids) - 1 for _, _, kids in groups if len(kids) > 1)
    usable = 1.0 - group_gap * (len(groups) - 1) - leaf_gap * leaf_gaps
    top = 0.0

    last = len(groups) - 1
    for index, ((group_label, group_hex, children), group_total, width) in enumerate(
        zip(groups, group_totals, widths, strict=True)
    ):
        gap_after = group_gap if index < last else 0.0
        band = usable * width / total_width
        group_index = len(labels)
        labels.append(f"{group_label}<br>{group_total:,}")
        colours.append(group_hex)
        xs.append(0.34)
        ys.append(min(0.999, max(0.001, top + band / 2)))
        sources.append(0)
        targets.append(group_index)
        # In must equal out, or plotly sizes the node by the larger side.
        values.append(width)
        link_colours.append(_rgba(group_hex, 0.45))

        # A single child repeating its parent adds a column of duplicated labels.
        if len(children) == 1 and children[0][0] == group_label:
            top += band + gap_after
            continue
        transformed_child_widths = [width_of(count) for _, count, _ in children]
        transformed_child_total = sum(transformed_child_widths)
        child_top = top
        for (child_label, count, child_hex), transformed_child_width in zip(
            children, transformed_child_widths, strict=True
        ):
            child_width = width * transformed_child_width / transformed_child_total
            child_band = band * transformed_child_width / transformed_child_total
            centre = min(0.999, max(0.001, child_top + child_band / 2))
            labels.append("")
            colours.append(child_hex)
            xs.append(0.999)
            ys.append(centre)
            leaf_notes.append((centre, f"{child_label}  {count:,}"))
            sources.append(group_index)
            targets.append(len(labels) - 1)
            values.append(child_width)
            link_colours.append(_rgba(child_hex, 0.45))
            child_top += child_band + leaf_gap
        top += band + leaf_gap * (len(children) - 1) + gap_after

    return _SankeyLayout(labels, colours, xs, ys, sources, targets, values, link_colours, leaf_notes, margin_pixels)


def build_plotly_sankey(
    groups: list[OriginGroup],
    shown_total: int,
    accepted_total: int,
    width: int,
    height: int,
) -> go.Figure:
    """Build the peptide-origin Sankey.

    Group widths follow ``log10(group count + 1)``. Children divide their
    parent's width in proportion to ``log10(child count + 1)``; labels show counts.

    Parameters
    ----------
    groups : list[tuple[str, str, list[tuple[str, int, str]]]]
        Drawn origin groups and children.
    shown_total : int
        Coding-sequence, immunoglobulin, and unmatched peptides drawn.
    accepted_total : int
        Full accepted cohort denominator before omitting Dark and CDS-variant assignments.
    width : int
        Figure width in CSS pixels.
    height : int
        Figure height in CSS pixels.

    Returns
    -------
    plotly.graph_objects.Figure
        Fixed-layout Sankey for static export.
    """
    assert_manuscript_font()
    if accepted_total < shown_total:
        raise ValueError("accepted peptide total is smaller than the drawn subset")
    if sum(count for _, _, children in groups for _, count, _ in children) != shown_total:
        raise ValueError("drawn Sankey groups do not conserve the shown peptide total")

    top_margin = _context_margin(height)
    layout = _layout_nodes(groups, shown_total, height - top_margin)
    sankey_right, label_offset = _label_layout(layout.leaf_notes, width)
    margin_pixels = layout.margin_pixels
    figure = go.Figure(
        go.Sankey(
            arrangement="fixed",
            node={
                "label": layout.labels,
                "color": layout.colours,
                "x": layout.xs,
                "y": layout.ys,
                "pad": 6,
                "thickness": 11,
                "line": {"width": 0},
            },
            link={
                "source": layout.sources,
                "target": layout.targets,
                "value": layout.values,
                "color": layout.link_colours,
            },
            domain={"x": [0.0, sankey_right]},
        )
    )
    figure.update_layout(
        font={"family": MANUSCRIPT_FONT_FAMILY, "size": FONT_LARGE_PX, "color": TEXT_COLOR},
        margin={"l": margin_pixels, "r": margin_pixels, "t": top_margin, "b": margin_pixels},
        paper_bgcolor="white",
        width=width,
        height=height,
    )
    _annotate_context(figure, shown_total, accepted_total)
    _annotate_leaves(figure, layout.leaf_notes, sankey_right=sankey_right, label_offset=label_offset)
    return figure


def _write_static_svg_html(svg_path: Path, html_path: Path) -> None:
    """Wrap an exported Plotly SVG in deterministic standalone HTML."""
    svg_document = svg_path.read_text(encoding="utf-8")
    svg_start = svg_document.find("<svg")
    svg_end = svg_document.rfind("</svg>")
    if svg_start < 0 or svg_end < svg_start:
        raise RuntimeError(f"Plotly SVG export produced no complete svg element: {svg_path}")
    svg = svg_document[svg_start : svg_end + len("</svg>")].strip()
    if svg.casefold().count("<svg") != 1:
        raise RuntimeError(f"Plotly SVG export produced multiple svg elements: {svg_path}")
    if "<script" in svg.casefold():
        raise RuntimeError(f"Plotly SVG export unexpectedly contains JavaScript: {svg_path}")
    title = escape(html_path.stem.replace("_", " "))
    document = (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n"
        "<style>html,body{margin:0;padding:0;background:#fff}svg{display:block}</style>\n"
        "</head>\n"
        "<body>\n"
        f"{svg}\n"
        "</body>\n"
        "</html>\n"
    )
    html_path.write_text(document, encoding="utf-8", newline="\n")


@app.command()
def render(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data root."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
    width: int = typer.Option(NATIVE_WIDTH_PX, help="Single-column figure width in CSS pixels."),
    height: int = typer.Option(NATIVE_HEIGHT_PX, help="Figure height from the 0.33 width preset."),
) -> None:
    """Render the grouped origin Sankey as static files.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.
    out_dir : Path
        Panel output directory.
    width : int
        Figure width in CSS pixels.
    height : int
        Figure height in CSS pixels.
    """
    groups, total = load_grouped_origins(data_root)
    groups = _visible_groups(groups)
    drawn = sum(n for _, _, kids in groups for _, n, _ in kids)
    logger.info("drawing {:,} of {:,} accepted peptides; Dark and CDS variants omitted", drawn, total)
    out_dir.mkdir(parents=True, exist_ok=True)

    figure = build_plotly_sankey(groups, drawn, total, width, height)
    stem = out_dir / "plasma_sankey_plotly"
    svg_path = stem.with_suffix(".svg")
    for suffix in (".pdf", ".svg"):
        figure.write_image(str(stem.with_suffix(suffix)), width=width, height=height)
    figure.write_image(str(stem.with_suffix(".png")), width=width, height=height, scale=PNG_SCALE)
    _write_static_svg_html(svg_path, stem.with_suffix(".html"))
    logger.info("Wrote {}.{{pdf,svg,png,html}} at {}x{} px", stem, width, height)


if __name__ == "__main__":
    app()
