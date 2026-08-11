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

import sys
from pathlib import Path

import plotly.graph_objects as go
import typer
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plasma_sankey import DATA_ROOT, TOTAL_COLOR, load_validated

app = typer.Typer(add_completion=False)


# Smallest drawn link width, in the same sqrt-of-count units the widths use. A 4-peptide
# stratum is 0.5% of the figure at sqrt scale, thinner than its own label; this lifts it to
# roughly 3%. Widths are therefore not proportional to counts, which is why every node
# label carries the exact number.
MIN_LINK_WIDTH = 14.0

# Vertical breathing room, as a fraction of the figure. Leaf labels sit at the right edge
# with nothing beyond them, so they can afford real separation; groups get more still.
GROUP_GAP = 0.05
LEAF_GAP = 0.018

# Funnel above the source node. Everything the Sankey shows is downstream of these steps,
# and without them a reader cannot tell that 41,355 is what survived rather than what was
# searched. Counts are for the lab_cohort_holdout run.
FUNNEL = (
    "869,600 de novo predictions  \u2192  332,133 at score \u2265 0.9  \u2192  "
    "90,026 novel library entries (+42,439 reference)  \u2192  41,355 accepted at 1% FDR"
)


def build_plotly_sankey(groups: list[tuple[str, str, list[tuple[str, int, str]]]], total: int, height: int):  # noqa: ANN201
    """Build a compact plotly Sankey of the peptide-origin split.

    Link width uses ``sqrt(count)``, the convention already used for the dark-proteome
    Sankey in ``dark_proteome.py``: at true scale a 2-peptide stratum beside a 27,020-peptide
    one is thinner than a hairline. Node labels carry the exact counts, so the true numbers
    are never inferred from a ribbon.

    Parameters
    ----------
    groups : list[tuple[str, str, list[tuple[str, int, str]]]]
        ``(label, hex, [(child_label, count, hex), ...])`` from :func:`load_validated`.
    total : int
        Accepted peptides, for the source node label.
    height : int
        Figure height in pixels.

    Returns
    -------
    plotly.graph_objects.Figure
        The Sankey figure; export with ``write_image``.
    """
    labels = [f"{total:,} accepted<br>peptides"]
    colours = [TOTAL_COLOR]
    xs = [0.001]
    ys = [0.5]
    sources: list[int] = []
    targets: list[int] = []
    values: list[float] = []
    link_colours: list[str] = []

    def rgba(hex_colour: str, alpha: float) -> str:
        h = hex_colour.lstrip("#")
        return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"

    # Positions are pinned rather than left to plotly. With `snap` it reorders rows to
    # reduce crossings, which floated the 27,020 unknown band to the top and broke the
    # CDS, IG, dark, unknown reading order the figure is arranged around.
    #
    # Widths are floored as well as square-rooted. sqrt alone still leaves a 4-peptide
    # stratum at 0.5% of the height, too thin to carry its own label, and the labels then
    # overlap into illegibility. The floor is applied to the children and the parent link
    # is their sum, so every node still balances.
    def width_of(count: int) -> float:
        return max(count**0.5, MIN_LINK_WIDTH)

    widths = [sum(width_of(n) for _, n, _ in kids) for _, _, kids in groups]
    drawn = sum(widths)
    # Siblings need their own gap, not just the groups: four CDS children stacked flush
    # put four labels against each other. Reserve the gaps first so the bands still fit.
    leaf_gaps = sum(max(0, len(kids) - 1) for _, _, kids in groups if len(kids) > 1)
    usable = 1.0 - GROUP_GAP * (len(groups) - 1) - LEAF_GAP * leaf_gaps
    top = 0.0

    for (group_label, group_hex, children), width in zip(groups, widths, strict=True):
        group_total = sum(n for _, n, _ in children)
        band = usable * width / drawn
        group_index = len(labels)
        labels.append(f"{group_label}<br>{group_total:,}")
        colours.append(group_hex)
        xs.append(0.5)
        ys.append(min(0.999, max(0.001, top + band / 2)))
        sources.append(0)
        targets.append(group_index)
        # The incoming link must equal the sum of the outgoing ones, or plotly sizes the
        # node by the larger side and the bar no longer lines up with its ribbons.
        values.append(width)
        link_colours.append(rgba(group_hex, 0.45))

        # A single child repeating its parent adds a column of duplicated labels.
        if len(children) == 1 and children[0][0] == group_label:
            top += band + GROUP_GAP
            continue
        child_top = top
        for child_label, count, child_hex in children:
            child_width = width_of(count)
            child_band = band * child_width / width
            labels.append(f"{child_label}  {count:,}")
            colours.append(child_hex)
            xs.append(0.999)
            ys.append(min(0.999, max(0.001, child_top + child_band / 2)))
            sources.append(group_index)
            targets.append(len(labels) - 1)
            values.append(child_width)
            link_colours.append(rgba(child_hex, 0.45))
            child_top += child_band + LEAF_GAP
        top += band + LEAF_GAP * (len(children) - 1) + GROUP_GAP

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
        )
    )
    figure.update_layout(
        font={"family": "DejaVu Sans, Arial", "size": 9, "color": "#222222"},
        margin={"l": 6, "r": 6, "t": 46, "b": 6},
        paper_bgcolor="white",
        height=height,
    )
    figure.add_annotation(
        text=FUNNEL,
        xref="paper",
        yref="paper",
        x=0,
        y=1.10,
        showarrow=False,
        align="left",
        font={"size": 8, "color": "#555555"},
    )
    return figure


@app.command()
def render(
    data_root: Path = typer.Option(DATA_ROOT, help="Cohort figure-data root."),
    out_dir: Path = typer.Option(None, help="Output directory (default: <data-root>/panels)."),
    width: int = typer.Option(620, help="Figure width in pixels; kept small for a paper panel."),
    height: int = typer.Option(420, help="Figure height in pixels; below ~400 the small strata lose their labels."),
) -> None:
    """Render the origin Sankey with plotly to ``plasma_sankey_plotly.{pdf,png,html}``.

    Needs plotly and kaleido, which are not project dependencies:
    ``uv run --with plotly --with kaleido python experiments/peptide_prism/plasma_sankey.py render-plotly``
    """
    groups, total = load_validated(data_root)
    out_dir = out_dir or data_root / "panels"
    out_dir.mkdir(parents=True, exist_ok=True)

    figure = build_plotly_sankey(groups, total, height)
    stem = out_dir / "plasma_sankey_plotly"
    for suffix in (".pdf", ".svg"):
        figure.write_image(str(stem.with_suffix(suffix)), width=width, height=height)
    figure.write_image(str(stem.with_suffix(".png")), width=width, height=height, scale=3)
    figure.write_html(str(stem.with_suffix(".html")))
    logger.info("Wrote {}.{{pdf,svg,png,html}} at {}x{} px", stem, width, height)


if __name__ == "__main__":
    app()
