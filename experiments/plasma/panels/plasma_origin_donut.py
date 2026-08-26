"""Render the plasma cohort's peptide-origin donut panels.

Three donuts state the same waterfall the Sankey draws as shares rather than as flow. The origin
donut is two rings: the inner one is what the search assigned, read from ``cohort_division.tsv``
with the germline-variant strata folded into coding sequence, and the outer one takes apart the
block the search left unassigned, read from the ``unknown_ladder`` parquets and their
pseudo-reversed twins. The grouped-origin donut is the top-level origin groups of
``personal_origins/peptide_origins.tsv``, and the AlphaNovo donut is the confirmed origins of
``peptide_confirmations.tsv`` and that same origins table.

Every wedge is called out with its name, count and share in a lane beside the ring, so no share is
ever read off an arc.

    uv run python -m experiments.plasma.panels.plasma_origin_donut --help
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.patches import Wedge
from matplotlib.transforms import ScaledTranslation

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import PANEL_TITLE_INSET_PT, PANEL_TITLE_PAD_PT, create_figure
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    CANONICAL_COLOR,
    DEFAULT_OUT_DIR,
    IG_PUBLIC_COLOR,
    LADDER_DIR,
    MUTED_TEXT_COLOR,
    TEXT_COLOR,
    UNEXPLAINED_COLOR,
)
from experiments.plasma.panels.plasma_origin_flow import AlphaNovoFlow, load_alphanovo_flow
from experiments.plasma.panels.plasma_panel_data import (
    CDS_VARIANT_STRATA,
    DEFAULT_DATA_ROOT,
    OriginGroup,
    load_coding_merged_division,
    load_grouped_origins,
    stratum_counts,
)
from experiments.plasma.unknown_pool import CLAIM_UNRESOLVED, reassignment_counts

mpl.use("Agg")

app = typer.Typer(add_completion=False)


FONT_SMALL = plot_settings.font_sizes["small"]
FONT_MEDIUM = plot_settings.font_sizes["medium"]
LINE_LARGE = plot_settings.linewidths["large"]
LINE_MEDIUM = plot_settings.linewidths["medium"]
LINE_SMALL = plot_settings.linewidths["small"]


def _balanced_start_angle(counts: list[int]) -> float:
    """Pick the donut rotation that splits the callout lanes most evenly.

    A callout's lane is decided by the sign of its wedge midpoint's x coordinate, and a
    connector routed to the opposite lane would cross the donut face, so the split cannot be
    rebalanced after the wedges are placed -- it has to come from the rotation. Scans whole
    degrees and, among the rotations that split most evenly, prefers the one holding every
    midpoint furthest from the vertical axis, where the lane assignment flips on a rounding.
    """
    assert sum(counts) > 0, "a rotation is only defined for a non-empty pie"
    shares = np.asarray(counts, dtype=float) / float(sum(counts))
    midpoint_offsets = np.cumsum(shares) - shares / 2
    best_angle, best_key = 90.0, None
    for angle in range(360):
        cosines = np.cos(np.deg2rad(angle - 360.0 * midpoint_offsets))
        imbalance = abs(int((cosines >= 0).sum()) - len(counts) / 2)
        key = (imbalance, -float(np.abs(cosines).min()))
        if best_key is None or key < best_key:
            best_angle, best_key = float(angle), key
    return best_angle


def _percentage_text(count: int, total: int) -> str:
    percentage = 100 * count / total
    if percentage >= 1:
        return f"{percentage:.1f}%"
    if percentage >= 0.01:
        return f"{percentage:.2f}%"
    if percentage >= 0.001:
        return f"{percentage:.3f}%"
    return "<0.001%"


def _percentage_segments(
    segments: list[tuple[str, int, str]],
) -> tuple[list[tuple[str, int, str]], int]:
    """Return positive percentage segments and their denominator."""
    if any(count < 0 for _, count, _ in segments):
        raise ValueError("percentage pie requires nonnegative segment counts")
    positive = [(label, count, color) for label, count, color in segments if count > 0]
    total = sum(count for _, count, _ in positive)
    if total <= 0:
        raise ValueError("percentage pie requires at least one positive segment")
    return positive, total


# The lane layout's own vertical bound, in the same data units as its axes limits. The nested-ring
# donut squares its axes box and so has less height to give a lane; it passes its own.
LANE_BOUND = 1.34


def _percentage_callout_y(
    callouts: list[tuple[int, float]],
    bound: float = LANE_BOUND,
) -> dict[int, float]:
    """Assign sorted callouts to equally spaced, bounded vertical lanes."""
    if not callouts:
        return {}
    ordered = sorted(callouts, key=lambda item: (item[1], item[0]))
    if len(ordered) == 1:
        index, desired_y = ordered[0]
        return {index: float(np.clip(desired_y, -bound, bound))}

    # The 1.50 cap only binds when a lane is crowded. Under the old, tighter cap two callouts to a
    # lane sat 0.44 apart, clustering them at the centre and leaving the panel under half filled.
    gap = min(1.50, 2 * bound / (len(ordered) - 1))
    span = gap * (len(ordered) - 1)
    desired_centre = float(np.mean([desired_y for _, desired_y in ordered]))
    centre = float(np.clip(desired_centre, -bound + span / 2, bound - span / 2))
    first_y = centre - span / 2
    return {index: first_y + rank * gap for rank, (index, _) in enumerate(ordered)}


def _ring_anchor(span: tuple[float, float], radius: float) -> tuple[float, float]:
    """Point on a ring at a wedge's mid-angle, where that wedge's leader line starts."""
    radians = np.deg2rad((span[0] + span[1]) / 2)
    return radius * np.cos(radians), radius * np.sin(radians)


def _callout(  # noqa: PLR0913 - what the label says and where it goes; a dict would hide both
    ax: Axes,
    segment: tuple[str, int, str],
    total: int,
    anchor: tuple[float, float],
    lane: tuple[float, float],
    linespacing: float,
) -> None:
    """State one wedge's name, count and share in a lane beside the donut, leadered to its arc.

    The label grows away from the ring, so which side of the donut ``lane`` sits on also decides
    which end of the text the leader meets.
    """
    label, count, _ = segment
    ax.annotate(
        f"{label}\n{count:,} · {_percentage_text(count, total)}",
        xy=anchor,
        xytext=lane,
        ha="left" if lane[0] > 0 else "right",
        va="center",
        fontsize=FONT_SMALL,
        color=TEXT_COLOR,
        linespacing=linespacing,
        arrowprops={
            "arrowstyle": "-",
            "color": MUTED_TEXT_COLOR,
            "linewidth": LINE_SMALL,
            "shrinkA": 1,
            "shrinkB": 1,
        },
        annotation_clip=False,
    )


def _draw_percentage_callouts(
    ax: Axes,
    wedges: list[Wedge],
    segments: list[tuple[str, int, str]],
    total: int,
    radius: float,
) -> None:
    """Connect every wedge to a count-and-percentage label, lane chosen by the side it faces."""
    anchors = [_ring_anchor((wedge.theta1, wedge.theta2), radius) for wedge in wedges]
    sides: dict[int, list[tuple[int, float]]] = {-1: [], 1: []}
    for index, (anchor_x, anchor_y) in enumerate(anchors):
        sides[1 if anchor_x >= 0 else -1].append((index, anchor_y))
    for side, lane in sides.items():
        lane_y = _percentage_callout_y(lane)
        for index, _ in lane:
            _callout(ax, segments[index], total, anchors[index], (0.84 * side, lane_y[index]), 1.35)


# The origin donut is two rings. The inner one is what the search assigned; the outer one is the
# block it could not assign, taken apart afterwards by sequence proximity. Drawing the second as a
# ring around the first, spanning exactly its parent wedge's arc, is the whole point: a second donut
# printed beside the first states the same numbers and leaves the reader to work out that one is a
# part of the other, which is the complaint this layout answers.
DONUT_INNER_RADIUS = 0.54
DONUT_INNER_WIDTH = 0.21
# A break, not a gutter. The outer band has to read as this wedge's children rather than as a second
# independent ring, so the two nearly touch and the bracket outside carries the grouping.
DONUT_RING_BREAK = 0.028
DONUT_OUTER_WIDTH = 0.14
DONUT_OUTER_RADIUS = DONUT_INNER_RADIUS + DONUT_RING_BREAK + DONUT_OUTER_WIDTH
DONUT_BRACKET_RADIUS = DONUT_OUTER_RADIUS + 0.054
DONUT_BRACKET_TICK = 0.042
# Where a lane's text starts, how far up and down the lane may run, and the axes half-range. All
# three are in the units the radii are in, so the ring and its furniture are sized against one
# number. The limit is what sets the ring's printed size against a fixed cell: the labels are
# absolute-sized, so raising it shrinks the ring and lowering it grows the ring into what the text
# gives up. This is the value at which the widest right-hand label still lands inside a 73.2 mm
# cell, which puts the bracket at 59% of the cell width.
DONUT_LANE_X = 0.85
# Held below the ring's own top so the composite's stamped letter keeps the top-left corner, and
# close enough to the ring that a leader stays a short diagonal. Spread to the full half-range the
# labels pushed into the corners and left the panel's middle empty, which is the blank space this
# cell size is meant to remove.
DONUT_LANE_BOUND = 1.00
DONUT_LIMIT = 1.30
# The caption is anchored to the top of the canvas and the ring is not, so a symmetric view leaves
# the caption's band as dead space at the foot of the panel. Raising the view window lowers the ring
# and its lanes into the middle of what the caption leaves, which is where the ink bounding box has
# to sit for the panel to fill its cell.
DONUT_VIEW_SHIFT = 0.09
# Assigned after the search rather than by it, which is the one thing a reader must not miss about
# the outer ring. The distinction is a hatch and not a hue because the palette has no room for
# another: measured over sRGB at the lightness this figure's fills occupy, the most separable unused
# colour sits dE 25 from a concept already in the figure, against the dE 49 floor this family holds.
# A new hue would in any case say "different thing" where the truth is "same thing, weaker claim",
# so each outer wedge keeps the colour of the source it names.
INFERRED_HATCH = "///"


def _clockwise_spans(counts: list[int], total: int, start_deg: float) -> list[tuple[float, float]]:
    """Return each segment's ``(theta1, theta2)``, laid out clockwise from ``start_deg``.

    Parameters
    ----------
    counts : list[int]
        Segment counts in reading order.
    total : int
        Denominator the spans divide.
    start_deg : float
        Angle the first segment starts at, in degrees counter-clockwise from the x axis.

    Returns
    -------
    list[tuple[float, float]]
        One increasing angle pair per segment, in the order ``counts`` arrived.

    Example
    -------
    >>> from experiments.plasma.panels.plasma_origin_donut import _clockwise_spans
    >>> _clockwise_spans([1, 3], 4, 90.0)
    [(0.0, 90.0), (-270.0, 0.0)]
    """
    spans = []
    cursor = start_deg
    for count in counts:
        extent = 360.0 * count / total
        spans.append((cursor - extent, cursor))
        cursor -= extent
    return spans


def _draw_ring(  # noqa: PLR0913 - one argument per band property; a tuple would hide radius from width
    ax: Axes,
    spans: list[tuple[float, float]],
    colors: list[str],
    hatches: list[str | None],
    radius: float,
    width: float,
) -> None:
    """Draw one band of wedges at a fixed radius, hatching the ones marked inferred."""
    for (theta1, theta2), color, hatch in zip(spans, colors, hatches, strict=True):
        ax.add_patch(
            Wedge(
                (0, 0),
                radius,
                theta1,
                theta2,
                width=width,
                facecolor=color,
                edgecolor="white",
                linewidth=LINE_LARGE,
                zorder=2,
            )
        )
        if hatch is None:
            continue
        # Hatch strokes take the patch's edge colour, which is the white the wedges are separated
        # by, so the pattern is a second patch drawn over the fill in its own colour.
        ax.add_patch(
            Wedge(
                (0, 0),
                radius,
                theta1,
                theta2,
                width=width,
                facecolor="none",
                edgecolor="white",
                linewidth=LINE_SMALL,
                hatch=hatch,
                zorder=3,
            )
        )


def _lane_callouts(  # noqa: PLR0913 - one argument per lane geometry; a dict would hide them
    ax: Axes,
    spans: list[tuple[float, float]],
    segments: list[tuple[str, int, str]],
    total: int,
    radius: float,
    side: int,
) -> None:
    """Label one ring's wedges in a single vertical lane on one side of the donut.

    Every wedge of a ring is labelled on the same side, chosen by the caller rather than by the
    sign of the wedge's midpoint. The rings are semantic halves of this panel -- what the search
    assigned on one side, what it could not on the other -- and letting geometry pick the side
    would split a ring across both lanes as soon as a count moved.
    """
    anchors = [_ring_anchor(span, radius) for span in spans]
    lanes = _percentage_callout_y([(index, y) for index, (_, y) in enumerate(anchors)], DONUT_LANE_BOUND)
    for index, segment in enumerate(segments):
        _callout(ax, segment, total, anchors[index], (DONUT_LANE_X * side, lanes[index]), 1.3)


def _draw_parent_bracket(ax: Axes, span: tuple[float, float], label: str) -> None:
    """Bracket the arc the outer ring subdivides, and name it once.

    The bracket is what states the parent-child relation outright. Without it the outer band is a
    ring that happens to stop, and a reader has no way to tell that its denominator is the wedge
    underneath it rather than the whole donut.
    """
    theta1, theta2 = span
    angles = np.linspace(np.deg2rad(theta1), np.deg2rad(theta2), 128)
    ax.plot(
        DONUT_BRACKET_RADIUS * np.cos(angles),
        DONUT_BRACKET_RADIUS * np.sin(angles),
        color=MUTED_TEXT_COLOR,
        linewidth=LINE_MEDIUM,
        solid_capstyle="butt",
    )
    for theta in (theta1, theta2):
        radians = np.deg2rad(theta)
        ax.plot(
            [DONUT_BRACKET_RADIUS * np.cos(radians), (DONUT_BRACKET_RADIUS + DONUT_BRACKET_TICK) * np.cos(radians)],
            [DONUT_BRACKET_RADIUS * np.sin(radians), (DONUT_BRACKET_RADIUS + DONUT_BRACKET_TICK) * np.sin(radians)],
            color=MUTED_TEXT_COLOR,
            linewidth=LINE_MEDIUM,
        )
    # Flush left at the inset every other panel's title uses, not centred over the ring. This axes
    # is turned off and the title would hang above its box, so `set_panel_title` cannot be used
    # here, but the one thing that must not differ from the rest of the family is where the text
    # starts. The inset is measured in inches from the axes' own left edge rather than the canvas',
    # so it holds the same printed distance whether the axes fills the canvas or sits in a
    # composite cell.
    ax.text(
        0,
        1.0,
        label,
        transform=ax.transAxes
        + ScaledTranslation(PANEL_TITLE_INSET_PT / 72, -PANEL_TITLE_PAD_PT / 72, ax.figure.dpi_scale_trans),
        ha="left",
        va="top",
        fontsize=FONT_SMALL,
        color=MUTED_TEXT_COLOR,
        linespacing=1.3,
    )


@dataclass(frozen=True)
class OriginStrata:
    """The origin donut's two rings, plus the counts its command reports beside them."""

    searched: list[tuple[str, int, str]]
    reassigned: list[tuple[str, int, str, bool]]
    bracket_label: str
    unexplained: int
    variants: dict[str, int]
    claimed: int
    claimed_null: int


def load_origin_strata(data_root: Path, ladder_dir: Path) -> OriginStrata:
    """Read the search's origin strata and the ladder that takes its unassigned block apart.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.
    ladder_dir : Path
        Directory holding ``unknown_ladder.parquet`` and its pseudo-reversed twin.

    Returns
    -------
    OriginStrata
        The two rings and the bracket label :func:`draw_reassigned_origin_donut` takes, with the
        reassignment counts that only the log line reports.
    """
    division = data_root / "cohort_division.tsv"
    counts = stratum_counts(division)
    merged, unexplained = load_coding_merged_division(division)
    # Reading order: the unassigned wedge is centred on the right and the rest run clockwise from
    # its upper boundary, which puts coding sequence at the top left, against the outer ring's own
    # reference wedge, and the IG pair at the lower left.
    searched = [
        ("Unassigned\nby the search", unexplained, UNEXPLAINED_COLOR),
        *reversed(merged),
    ]
    observed = pd.read_parquet(ladder_dir / "unknown_ladder.parquet")
    null = pd.read_parquet(ladder_dir / "unknown_ladder_decoy.parquet")
    ring = reassignment_counts(observed)
    ring_null = reassignment_counts(null)
    # The verb lives in the bracket label, once, so a wedge label is just the source it names. Spelt
    # into each wedge ("Misread of the reference proteome") the three labels cost the ring a third of
    # the cell's width and shrank the only thing the panel is for.
    reassigned = [
        ("Reference\nproteome", int(ring["Misread of the reference proteome"]), CANONICAL_COLOR, True),
        ("Antibody\nrepertoires", int(ring["Misread of a donor antibody repertoire"]), IG_PUBLIC_COLOR, True),
        ("Unresolved", int(ring[CLAIM_UNRESOLVED]), UNEXPLAINED_COLOR, False),
    ]
    return OriginStrata(
        searched=searched,
        reassigned=reassigned,
        bracket_label=(
            f"Outer ring: the {unexplained:,} the search left unassigned, matched by\n"
            "sequence proximity afterwards; hatched, so inferred and not identified"
        ),
        unexplained=unexplained,
        variants={key: counts[key] for key in CDS_VARIANT_STRATA},
        claimed=int(unexplained - ring[CLAIM_UNRESOLVED]),
        claimed_null=int(unexplained - ring_null[CLAIM_UNRESOLVED]),
    )


def draw_reassigned_origin_donut(
    ax: Axes,
    searched: list[tuple[str, int, str]],
    reassigned: list[tuple[str, int, str, bool]],
    bracket_label: str,
) -> None:
    """Draw the origin donut with its unassigned wedge subdivided by an outer ring.

    The first entry of ``searched`` is the wedge ``reassigned`` takes apart, and its count must equal
    the reassigned counts' total or the outer ring would divide a denominator the inner ring never
    drew. The unassigned wedge is centred on the right so that its children face the panels that
    dissect them and the search's own strata face the panels that measure those, which is the
    composite's left-to-right reading order.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    searched : list[tuple[str, int, str]]
        Inner-ring labels, counts and colours, the subdivided wedge first and the rest in clockwise
        order from its upper boundary.
    reassigned : list[tuple[str, int, str, bool]]
        Outer-ring labels, counts, colours and whether the wedge is an inference. Only the inferred
        wedges are hatched: the residue the reassignment could not claim is a measurement, not a
        weaker claim, and hatching it would say the opposite.
    bracket_label : str
        Text naming the bracketed arc.

    Raises
    ------
    ValueError
        If the outer ring's counts do not sum to the inner wedge it subdivides.
    """
    total = sum(count for _, count, _ in searched)
    parent = searched[0][1]
    child_total = sum(count for _, count, _, _ in reassigned)
    if parent != child_total:
        raise ValueError(f"the outer ring holds {child_total:,} peptides against a parent wedge of {parent:,}")

    # Centre the parent wedge on the x axis: it is the hinge of the whole figure, and a data-driven
    # rotation would move it every time a count changed.
    parent_extent = 360.0 * parent / total
    inner_spans = _clockwise_spans([count for _, count, _ in searched], total, parent_extent / 2)
    parent_span = inner_spans[0]
    _draw_ring(
        ax,
        inner_spans,
        [color for _, _, color in searched],
        [None] * len(searched),
        DONUT_INNER_RADIUS,
        DONUT_INNER_WIDTH,
    )
    # The grand total, not the parent count: the children have to be drawn on the same angular scale
    # as the wedge they subdivide, and dividing 360 degrees among them would wrap the outer band
    # around the whole donut while still summing to the parent.
    outer_spans = _clockwise_spans([count for _, count, _, _ in reassigned], total, parent_span[1])
    _draw_ring(
        ax,
        outer_spans,
        [color for _, _, color, _ in reassigned],
        [INFERRED_HATCH if inferred else None for *_, inferred in reassigned],
        DONUT_OUTER_RADIUS,
        DONUT_OUTER_WIDTH,
    )
    _draw_parent_bracket(ax, parent_span, bracket_label)
    _lane_callouts(ax, inner_spans[1:], searched[1:], total, DONUT_INNER_RADIUS, side=-1)
    _lane_callouts(
        ax,
        outer_spans,
        [(label, count, color) for label, count, color, _ in reassigned],
        total,
        DONUT_OUTER_RADIUS,
        side=1,
    )
    ax.text(
        0,
        0,
        f"{total:,}",
        ha="center",
        va="center",
        fontsize=FONT_MEDIUM,
        fontweight="bold",
        color=TEXT_COLOR,
    )
    ax.set_xlim(-DONUT_LIMIT, DONUT_LIMIT)
    ax.set_ylim(-DONUT_LIMIT + DONUT_VIEW_SHIFT, DONUT_LIMIT + DONUT_VIEW_SHIFT)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_percentage_pie(ax: Axes, segments: list[tuple[str, int, str]], centre_label: str) -> None:
    """Draw a donut with an external connector callout for every positive segment.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    segments : list[tuple[str, int, str]]
        Segment labels, counts, and colours.
    centre_label : str
        Text shown beneath the total in the donut centre.
    """
    segments, total = _percentage_segments(segments)
    radius = 0.745
    wedges = ax.pie(
        [count for _, count, _ in segments],
        colors=[color for _, _, color in segments],
        startangle=_balanced_start_angle([count for _, count, _ in segments]),
        counterclock=False,
        radius=radius,
        center=(0, 0),
        wedgeprops={"width": 0.30, "edgecolor": "white", "linewidth": LINE_LARGE},
    )[0]
    _draw_percentage_callouts(ax, wedges, segments, total, radius)
    # Only the total goes in the hole. The hole's radius is fixed in data units, so it shrinks
    # with the canvas while this text does not: at the composite's 45.75 mm cell a second line
    # overruns the ring. Callers put the qualifier in the panel title instead.
    ax.text(
        0,
        0,
        f"{total:,}\n{centre_label}" if centre_label else f"{total:,}",
        ha="center",
        va="center",
        fontsize=FONT_MEDIUM,
        fontweight="bold",
        color=TEXT_COLOR,
        linespacing=1.35,
    )
    # Limits stay at 2.40 x 1.62 while the canvas shrinks. Callout text is absolute-sized, so
    # tightening the limits enlarges the donut against fixed text and widens the ink; the fill
    # gain comes from the smaller canvas instead, which measured 64.9% at 73.2 mm.
    ax.set_xlim(-2.40, 2.40)
    ax.set_ylim(-1.62, 1.62)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_grouped_origins_pie(ax: Axes, groups: list[OriginGroup], total: int) -> None:
    """Draw the accepted-peptide donut over the top-level origin groups.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    groups : list[OriginGroup]
        Top-level origin groups, each carrying the child strata it collapses.
    total : int
        Accepted peptides the groups have to account for.

    Raises
    ------
    ValueError
        If the collapsed group counts do not sum to ``total``.
    """
    segments = [(label, sum(count for _, count, _ in children), color) for label, color, children in groups]
    if sum(count for _, count, _ in segments) != total:
        raise ValueError("grouped origin segments do not conserve the accepted peptide total")
    draw_percentage_pie(ax, segments, "accepted\npeptides")


def draw_alphanovo_origins_pie(ax: Axes, flow: AlphaNovoFlow) -> None:
    """Draw the donut over the origins the search confirmed for AlphaNovo peptides.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    flow : AlphaNovoFlow
        Reference-screen and confirmation counts holding the confirmed origin strata.
    """
    # The pie calls out every positive wedge, so it keeps the strata the flow panel omits.
    strata = (*flow.origins, *flow.omitted_origins)
    origins = [(label.removesuffix(" reference"), count, color) for label, count, color in strata]
    draw_percentage_pie(ax, origins, "confirmed\nAlphaNovo\npeptides")


@app.command("origin-strata-pie")
def render_origin_strata_pie(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data root."),
    ladder_dir: Path = typer.Option(LADDER_DIR, help="Directory written by unknown_pool ladder."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render the origin donut, its unassigned wedge subdivided by an outer ring.

    Two files decide this panel and they have to agree: ``cohort_division.tsv`` says how many
    peptides the search left unassigned, and the ladder parquet is the measurement of that same
    block. :func:`draw_reassigned_origin_donut` raises when the two disagree, because an outer ring
    drawn on a different denominator is the one error here a reader cannot see.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.
    ladder_dir : Path
        Directory holding ``unknown_ladder.parquet`` and its pseudo-reversed twin.
    out_dir : Path
        Panel output directory.
    """
    strata = load_origin_strata(data_root, ladder_dir)
    # 0.4 (73.2 mm), down one step from the half cell. The ring never needed the extra width: the
    # labels are absolute-sized and the leaders were spending it on four empty corners, so the step
    # down removes blank space rather than information.
    fig, axm = create_figure(figsize=("0.4", "0.4"), subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_reassigned_origin_donut(ax, strata.searched, strata.reassigned, strata.bracket_label)
    save_panel(fig, out_dir, "plasma_origin_strata_pie")
    # Straight from the TSV, not from the drawn nodes: the coding-variant node sums both halves, so
    # this is the only place the reader can still see which half is which. The ring's null rate goes
    # beside it because the outer ring prints no null of its own -- the wedges it draws are the ones
    # the pseudo-reversed pool cannot reach, and this line is where that is checkable.
    logger.info(
        "Origin donut: {} | outer ring: {} | germline variants folded into coding sequence: {} | "
        "reassigned {:,} of {:,} against {:,} of the pseudo-reversed pool ({:.0f}x)",
        "; ".join(f"{label.replace(chr(10), ' ')} {count:,}" for label, count, _ in strata.searched),
        "; ".join(f"{label.replace(chr(10), ' ')} {count:,}" for label, count, _, _ in strata.reassigned),
        "; ".join(f"{label} {count:,}" for label, count in strata.variants.items()),
        strata.claimed,
        strata.unexplained,
        strata.claimed_null,
        strata.claimed / strata.claimed_null,
    )


@app.command("grouped-origins-pie")
def render_grouped_origins_pie(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data root."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render percentages for grouped top-level origins.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.
    out_dir : Path
        Panel output directory.
    """
    groups, total = load_grouped_origins(data_root)
    fig, axm = create_figure(figsize=("0.38", "0.25"), subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_grouped_origins_pie(ax, groups, total)
    save_panel(fig, out_dir, "plasma_grouped_origins_pie")


@app.command("alphanovo-origins-pie")
def render_alphanovo_origins_pie(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data root."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render percentages for search-confirmed AlphaNovo origins.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.
    out_dir : Path
        Panel output directory.
    """
    flow = load_alphanovo_flow(data_root)
    fig, axm = create_figure(figsize=("0.38", "0.25"), subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_alphanovo_origins_pie(ax, flow)
    save_panel(fig, out_dir, "plasma_alphanovo_origins_pie")


if __name__ == "__main__":
    app()
