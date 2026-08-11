"""Compact plotly Sankey of the plasma peptide-origin split.

Separate from ``plasma_sankey.py`` because plotly is not a project dependency: importing it
at module top level, as the repository style requires, would break that file's matplotlib
commands for anyone without it. ``dark_proteome.py`` is laid out the same way.

Static export uses current kaleido, which drives a headless Chrome rather than bundling a
renderer. Chrome is not on the nodes but plotly fetches its own copy into the user cache,
no root needed, and it persists across runs:

    uv run --with plotly --with kaleido plotly_get_chrome -y
    uv run --with plotly --with kaleido python experiments/peptide_prism/plasma_sankey_plotly.py

Pinning ``kaleido<1`` avoids the Chrome dependency and renders the same figure, but that
line is unmaintained, so prefer installing Chrome once.
"""

import math
import sys
from pathlib import Path
from typing import NamedTuple

import plotly.graph_objects as go
import typer
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plasma_sankey import DATA_ROOT, TOTAL_COLOR, load_validated

app = typer.Typer(add_completion=False)


# Widths are log10(count + 1). Counts span 2 to 6,554, which no linear axis survives in a
# 280 px panel, and sqrt still needed a floor and a ceiling to stay legible. The floor here
# is a guard against a degenerate 1-peptide stratum, not a layout device: separation between
# leaves comes from LEAF_GAP, so a band only has to be visible, not label-height.
MIN_LINK_WIDTH = 0.30
GROUP_GAP = 0.055
LEAF_GAP = 0.034

# The Sankey is confined to the left of the canvas and the strip beyond it holds the leaf
# labels. Plotly snaps nodes into layers and remaps their x, so a node's paper coordinate is
# not the x it was given; the domain edge is the one position that is known exactly.
SANKEY_RIGHT = 0.62
LABEL_OFFSET = 0.012

# Peptides PRISM could not place in the genome. Terminal, 65% of the total, and one number:
# in the flow it dictated the scale everything else was drawn against, so it is stated in
# the funnel instead and the Sankey covers the explained remainder.
UNEXPLAINED = "Unknown"

# Without this the reader cannot tell 41,355 is what survived, not what was searched.
FUNNEL = (
    "869,600 predictions  \u2192  332,133 at score \u2265 0.9  \u2192  90,026 novel library entries<br>"
    "\u2192  41,355 accepted at 1% FDR, of which 27,020 went unplaced. The {explained:,} placed:"
)


def _annotate_leaves(figure, notes: list[tuple[float, str]]) -> None:  # noqa: ANN001
    """Write each leaf label into the strip to the right of the Sankey domain."""
    for centre, note in notes:
        figure.add_annotation(
            text=note,
            xref="paper",
            yref="paper",
            x=SANKEY_RIGHT + LABEL_OFFSET,
            y=1.0 - centre,
            xanchor="left",
            yanchor="middle",
            showarrow=False,
            font={"size": 10, "color": "#111111"},
        )


class SankeyLayout(NamedTuple):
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


def _layout_nodes(groups: list[tuple[str, str, list[tuple[str, int, str]]]], total: int) -> SankeyLayout:
    """Place every node and size every ribbon.

    Link width is ``log10(count + 1)``: monotone, so a wider ribbon always means more
    peptides, and it holds a 3,277-fold spread inside one panel. Widths are still not
    proportional, so every leaf label carries its exact count.
    """
    labels = [f"{total:,}<br>explained"]
    colours = [TOTAL_COLOR]
    xs = [0.001]
    ys = [0.5]
    sources: list[int] = []
    targets: list[int] = []
    values: list[float] = []
    link_colours: list[str] = []
    # Plotly anchors last-layer node labels to the left of the bar, over the ribbon, and
    # exposes no per-node override. Leaves therefore carry an empty label and are annotated.
    leaf_notes: list[tuple[float, str]] = []

    def rgba(hex_colour: str, alpha: float) -> str:
        h = hex_colour.lstrip("#")
        return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"

    # Pinned, not `snap`: snap reorders rows to reduce crossings and breaks the reading order.
    def width_of(count: int) -> float:
        return max(math.log10(count + 1), MIN_LINK_WIDTH)

    widths = [sum(width_of(n) for _, n, _ in kids) for _, _, kids in groups]
    drawn = sum(widths)
    # Reserve the gaps before sizing bands, or they overflow.
    leaf_gaps = sum(max(0, len(kids) - 1) for _, _, kids in groups if len(kids) > 1)
    usable = 1.0 - GROUP_GAP * (len(groups) - 1) - LEAF_GAP * leaf_gaps
    top = 0.0

    last = len(groups) - 1
    for index, ((group_label, group_hex, children), width) in enumerate(zip(groups, widths, strict=True)):
        gap_after = GROUP_GAP if index < last else 0.0
        group_total = sum(n for _, n, _ in children)
        band = usable * width / drawn
        group_index = len(labels)
        labels.append(f"{group_label}<br>{group_total:,}")
        colours.append(group_hex)
        xs.append(0.34)
        ys.append(min(0.999, max(0.001, top + band / 2)))
        sources.append(0)
        targets.append(group_index)
        # In must equal out, or plotly sizes the node by the larger side.
        values.append(width)
        link_colours.append(rgba(group_hex, 0.45))

        # A single child repeating its parent adds a column of duplicated labels.
        if len(children) == 1 and children[0][0] == group_label:
            top += band + gap_after
            continue
        child_top = top
        for child_label, count, child_hex in children:
            child_width = width_of(count)
            child_band = band * child_width / width
            centre = min(0.999, max(0.001, child_top + child_band / 2))
            labels.append("")
            colours.append(child_hex)
            xs.append(0.999)
            ys.append(centre)
            leaf_notes.append((centre, f"{child_label}  {count:,}"))
            sources.append(group_index)
            targets.append(len(labels) - 1)
            values.append(child_width)
            link_colours.append(rgba(child_hex, 0.45))
            child_top += child_band + LEAF_GAP
        top += band + LEAF_GAP * (len(children) - 1) + gap_after

    return SankeyLayout(labels, colours, xs, ys, sources, targets, values, link_colours, leaf_notes)


def build_plotly_sankey(groups: list[tuple[str, str, list[tuple[str, int, str]]]], total: int, height: int):  # noqa: ANN201
    """Build a compact plotly Sankey of the peptide-origin split.

    Link width is ``log10(count + 1)``: monotone, so a wider ribbon always means more
    peptides, and it holds a 3,277-fold spread inside one panel. Widths are still not
    proportional, so every node label carries its exact count.

    Parameters
    ----------
    groups : list[tuple[str, str, list[tuple[str, int, str]]]]
        ``(label, hex, [(child_label, count, hex), ...])`` from :func:`load_validated`.
    total : int
        Explained peptides, for the source node label.
    height : int
        Figure height in pixels.

    Returns
    -------
    plotly.graph_objects.Figure
        The Sankey figure; export with ``write_image``.
    """
    node = _layout_nodes(groups, total)
    labels, colours, xs, ys = node.labels, node.colours, node.xs, node.ys
    sources, targets, values, link_colours = node.sources, node.targets, node.values, node.link_colours
    leaf_notes = node.leaf_notes
    figure = go.Figure(
        go.Sankey(
            arrangement="fixed",
            node={
                "label": labels,
                "color": colours,
                "x": xs,
                "y": ys,
                "pad": 6,
                "thickness": 11,
                "line": {"width": 0},
            },
            link={"source": sources, "target": targets, "value": values, "color": link_colours},
            textfont={"color": "#111111", "size": 10, "family": "DejaVu Sans, Arial"},
            domain={"x": [0.0, SANKEY_RIGHT], "y": [0.0, 1.0]},
        )
    )
    figure.update_layout(
        font={"family": "DejaVu Sans, Arial", "size": 10, "color": "#111111"},
        margin={"l": 4, "r": 4, "t": 36, "b": 8},
        paper_bgcolor="white",
        height=height,
    )
    _annotate_leaves(figure, leaf_notes)
    figure.add_annotation(
        text=FUNNEL.format(explained=total),
        xref="paper",
        yref="paper",
        x=0,
        y=1.12,
        showarrow=False,
        align="left",
        font={"size": 8, "color": "#333333"},
    )
    return figure


@app.command()
def render(
    data_root: Path = typer.Option(DATA_ROOT, help="Cohort figure-data root."),
    out_dir: Path = typer.Option(None, help="Output directory (default: <data-root>/panels)."),
    width: int = typer.Option(420, help="Figure width in pixels; kept small for a paper panel."),
    height: int = typer.Option(270, help="Figure height in pixels; below ~400 the small strata lose their labels."),
) -> None:
    """Render the origin Sankey with plotly to ``plasma_sankey_plotly.{pdf,png,html}``.

    Needs plotly and kaleido, which are not project dependencies:
    ``uv run --with plotly --with kaleido python experiments/peptide_prism/plasma_sankey.py render-plotly``
    """
    groups, total = load_validated(data_root)
    groups = [g for g in groups if g[0] != UNEXPLAINED]
    explained = sum(n for _, _, kids in groups for _, n, _ in kids)
    logger.info("{:,} explained of {:,} accepted; {} omitted from the flow", explained, total, UNEXPLAINED)
    out_dir = out_dir or data_root / "panels"
    out_dir.mkdir(parents=True, exist_ok=True)

    figure = build_plotly_sankey(groups, explained, height)
    stem = out_dir / "plasma_sankey_plotly"
    for suffix in (".pdf", ".svg"):
        figure.write_image(str(stem.with_suffix(suffix)), width=width, height=height)
    figure.write_image(str(stem.with_suffix(".png")), width=width, height=height, scale=3)
    figure.write_html(str(stem.with_suffix(".html")))
    logger.info("Wrote {}.{{pdf,svg,png,html}} at {}x{} px", stem, width, height)


if __name__ == "__main__":
    app()
