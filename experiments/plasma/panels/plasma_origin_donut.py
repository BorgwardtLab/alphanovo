"""Render the plasma cohort's peptide-origin donut panels.

Three donuts show peptide-origin shares. The origin donut has two rings. The inner ring shows the
search assignments from ``cohort_division.tsv``, with germline variants included in coding
sequence. The outer ring divides the unassigned peptides using the ``sequence_match_metrics`` parquets and
their pseudo-reversed controls. The grouped-origin donut shows the top-level groups in
``personal_origins/peptide_origins.tsv``. The AlphaNovo donut shows the confirmed origins from
``peptide_confirmations.tsv`` and the same origins table.

Each segment has a callout with its name, count, and share, so readers do not have to estimate
values from arc lengths.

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
from experiments.plasma.panels.figure import (
    PANEL_TITLE_INSET_PT,
    PANEL_TITLE_PAD_PT,
    create_figure,
    pin_panel_axes,
    set_panel_title,
)
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    CANONICAL_COLOR,
    DEFAULT_OUT_DIR,
    IG_PUBLIC_COLOR,
    MUTED_TEXT_COLOR,
    PARTIAL_ORIGIN_DIR,
    SEQUENCE_MATCH_DIR,
    TEXT_COLOR,
    UNASSIGNED_COLOR,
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
from experiments.plasma.plasma_config import MIN_RESOLVED_RESIDUES
from experiments.plasma.unassigned_peptides import CLAIM_UNRESOLVED, reassignment_counts

mpl.use("Agg")

app = typer.Typer(add_completion=False)


FONT_SMALL = plot_settings.font_sizes["small"]
FONT_MEDIUM = plot_settings.font_sizes["medium"]
LINE_LARGE = plot_settings.linewidths["large"]
LINE_MEDIUM = plot_settings.linewidths["medium"]
LINE_SMALL = plot_settings.linewidths["small"]


def _balanced_start_angle(counts: list[int]) -> float:
    """Pick the donut rotation that splits the callout lanes most evenly.

    A callout's lane depends on the sign of its segment midpoint's x coordinate. Routing a connector
    to the opposite lane would cross the donut, so the rotation must balance the lanes. The search
    tests whole degrees and prefers rotations whose midpoints stay farthest from the vertical axis,
    where rounding can change the lane assignment.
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
    """Point on a ring at a segment's mid-angle, where its leader line starts."""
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
    """Label one segment with its name, count, and share.

    The label grows away from the ring. The lane side therefore determines which end of the text
    meets the leader line.
    """
    label, count, _ = segment
    ax.annotate(
        f"{label}\n{_percentage_text(count, total)}",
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
    """Connect every segment to a count-and-percentage label on the side it faces."""
    anchors = [_ring_anchor((wedge.theta1, wedge.theta2), radius) for wedge in wedges]
    sides: dict[int, list[tuple[int, float]]] = {-1: [], 1: []}
    for index, (anchor_x, anchor_y) in enumerate(anchors):
        sides[1 if anchor_x >= 0 else -1].append((index, anchor_y))
    for side, lane in sides.items():
        lane_y = _percentage_callout_y(lane)
        for index, _ in lane:
            _callout(ax, segments[index], total, anchors[index], (0.84 * side, lane_y[index]), 1.35)


# The inner ring shows search assignments. The outer ring divides the unassigned segment by
# sequence proximity and spans exactly that segment's arc.
DONUT_INNER_RADIUS = 0.54
DONUT_INNER_WIDTH = 0.21
# The small break and outer bracket show that the outer segments subdivide the unassigned segment.
DONUT_RING_BREAK = 0.028
DONUT_OUTER_WIDTH = 0.14
DONUT_OUTER_RADIUS = DONUT_INNER_RADIUS + DONUT_RING_BREAK + DONUT_OUTER_WIDTH
DONUT_BRACKET_RADIUS = DONUT_OUTER_RADIUS + 0.054
DONUT_BRACKET_TICK = 0.042
# Lane positions and axes limits share the ring's data units. The limits set the ring's printed
# size because labels stay absolute-sized. Keep the widest right-hand label inside the cell without
# shrinking the ring more than its furniture requires.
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
# The outer ring reports assignments inferred after the search. Hatching marks that distinction,
# while each segment keeps the colour of its proposed source.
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
    """Draw ring segments at a fixed radius, hatching those marked as inferred."""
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
        # Hatch strokes inherit the patch edge colour, so a second patch draws the hatch over the
        # fill in white.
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
    """Label every segment in one ring from a vertical lane on one side of the donut.

    The caller assigns one side to the search results and the other to unassigned-peptide results.
    Keeping each ring on one side preserves that distinction when counts change.
    """
    anchors = [_ring_anchor(span, radius) for span in spans]
    lanes = _percentage_callout_y([(index, y) for index, (_, y) in enumerate(anchors)], DONUT_LANE_BOUND)
    for index, segment in enumerate(segments):
        _callout(ax, segment, total, anchors[index], (DONUT_LANE_X * side, lanes[index]), 1.3)


def _draw_parent_bracket(ax: Axes, span: tuple[float, float], label: str) -> None:
    """Bracket and label the arc subdivided by the outer ring.

    The bracket makes clear that the outer band's denominator is the segment below it, not the
    whole donut.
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
    unassigned: int
    variants: dict[str, int]
    claimed: int
    claimed_null: int


@dataclass(frozen=True)
class PartialOriginStrata:
    """Strict origins and the anchor-bag subdivision of their unassigned segment."""

    strict: list[tuple[str, int, str]]
    partial: list[tuple[str, int, str, bool]]
    bracket_label: str


def load_origin_strata(data_root: Path, sequence_match_dir: Path) -> OriginStrata:
    """Read the search assignments and the substitution-distance results for unassigned peptides.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.
    sequence_match_dir : Path
        Directory holding ``sequence_match_metrics.parquet`` and its pseudo-reversed twin.

    Returns
    -------
    OriginStrata
        The two rings, bracket label, and reassignment counts reported in the log.
    """
    division = data_root / "cohort_division.tsv"
    counts = stratum_counts(division)
    merged, unassigned = load_coding_merged_division(division)
    # Centre the unassigned segment on the right. The other segments run clockwise from its upper
    # boundary, with coding sequence at the upper left and the IG segments at the lower left.
    searched = [
        ("Unassigned\nby the search", unassigned, UNASSIGNED_COLOR),
        *reversed(merged),
    ]
    observed = pd.read_parquet(sequence_match_dir / "sequence_match_metrics.parquet")
    null = pd.read_parquet(sequence_match_dir / "sequence_match_metrics_decoy.parquet")
    ring = reassignment_counts(observed)
    ring_null = reassignment_counts(null)
    # The bracket label states the inferred assignment once. Segment labels contain only source
    # names so the ring remains large enough to read.
    reassigned = [
        ("Reference\nproteome", int(ring["Misread of the reference proteome"]), CANONICAL_COLOR, True),
        ("Antibody\nrepertoires", int(ring["Misread of a donor antibody repertoire"]), IG_PUBLIC_COLOR, True),
        ("Unresolved", int(ring[CLAIM_UNRESOLVED]), UNASSIGNED_COLOR, False),
    ]
    return OriginStrata(
        searched=searched,
        reassigned=reassigned,
        bracket_label=(
            f"Outer ring: the {unassigned:,} the search left unassigned, matched by\n"
            "sequence proximity afterwards; hatched, so inferred and not identified"
        ),
        unassigned=unassigned,
        variants={key: counts[key] for key in CDS_VARIANT_STRATA},
        claimed=int(unassigned - ring[CLAIM_UNRESOLVED]),
        claimed_null=int(unassigned - ring_null[CLAIM_UNRESOLVED]),
    )


def load_partial_origin_strata(mapping_dir: Path) -> PartialOriginStrata:
    """Load strict origins and composition-preserving anchor-bag assignments for the provenance donut.

    Parameters
    ----------
    mapping_dir : pathlib.Path
        Directory containing ``partial_origin_assignments.tsv``.

    Returns
    -------
    PartialOriginStrata
        Inner strict-origin ring and outer subdivision of its unassigned segment.
    """
    path = mapping_dir / "partial_origin_assignments.tsv"
    columns = ["peptide", "strict_origin", "resolved_positions", "mapping", "relaxed_origin"]
    assignments = pd.read_csv(path, sep="\t", usecols=columns)
    if assignments.empty or assignments["peptide"].duplicated().any():
        raise ValueError(f"{path} must contain one unique row per analysed peptide")
    if assignments["resolved_positions"].min() < MIN_RESOLVED_RESIDUES:
        raise ValueError(f"{path} includes a peptide below the resolved-position floor")

    strict_cds = int(assignments["strict_origin"].isin({"CDS", "CDS_variant"}).sum())
    strict_ig = int((assignments["strict_origin"] == "IG").sum())
    strict_unassigned = assignments[assignments["strict_origin"] == "unassigned"]
    partial_rows = strict_unassigned[strict_unassigned["mapping"] == "partial"]
    cds_partial = int((partial_rows["relaxed_origin"] == "CDS").sum())
    ig_partial = int((partial_rows["relaxed_origin"] == "IG").sum())
    unresolved = int((strict_unassigned["mapping"] == "unassigned").sum())
    if cds_partial + ig_partial + unresolved != len(strict_unassigned):
        raise ValueError(f"{path} has inconsistent strict-unassigned mapping states")
    strict = [
        ("Unassigned\nby strict mapping", len(strict_unassigned), UNASSIGNED_COLOR),
        ("IG\nstrict", strict_ig, IG_PUBLIC_COLOR),
        ("CDS\nstrict", strict_cds, CANONICAL_COLOR),
    ]
    partial = [
        ("CDS\npartial", cds_partial, CANONICAL_COLOR, True),
        ("IG\npartial", ig_partial, IG_PUBLIC_COLOR, True),
        ("Still\nunassigned", unresolved, UNASSIGNED_COLOR, False),
    ]
    return PartialOriginStrata(
        strict=strict,
        partial=partial,
        bracket_label=(
            f"Outer ring: the {len(strict_unassigned):,} strict-unassigned peptides,\n"
            "matched at fixed offsets; bag composition preserved"
        ),
    )


def draw_reassigned_origin_donut(
    ax: Axes,
    searched: list[tuple[str, int, str]],
    reassigned: list[tuple[str, int, str, bool]],
    bracket_label: str,
) -> None:
    """Draw the origin donut with an outer ring subdividing the unassigned segment.

    The first entry of ``searched`` is the segment divided by ``reassigned``. Its count must equal
    the outer-ring total. The unassigned segment is centred on the right and the search assignments
    are shown on the left.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    searched : list[tuple[str, int, str]]
        Inner-ring labels, counts, and colours. The subdivided segment comes first, followed by the
        other segments in clockwise order from its upper boundary.
    reassigned : list[tuple[str, int, str, bool]]
        Outer-ring labels, counts, colours, and whether each segment is inferred. Only inferred
        segments are hatched. The unresolved segment is measured directly and is not hatched.
    bracket_label : str
        Text naming the bracketed arc.

    Raises
    ------
    ValueError
        If the outer-ring counts do not sum to the inner segment they subdivide.
    """
    total = sum(count for _, count, _ in searched)
    parent = searched[0][1]
    child_total = sum(count for _, count, _, _ in reassigned)
    if parent != child_total:
        raise ValueError(f"the outer ring holds {child_total:,} peptides against a parent segment of {parent:,}")
    if any(count < 0 for _, count, _, _ in reassigned):
        raise ValueError("outer-ring segment counts must be nonnegative")
    reassigned = [segment for segment in reassigned if segment[1] > 0]

    # Centre the parent segment on the x axis so count changes do not rotate the figure.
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
    # Use the grand total so outer and inner segments share one angular scale.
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


def draw_partial_origin_donut(ax: Axes, strata: PartialOriginStrata) -> None:
    """Draw strict provenance with composition-preserving partial assignments outside it."""
    draw_reassigned_origin_donut(ax, strata.strict, strata.partial, strata.bracket_label)
    ax.set_title("Peptide origins", loc="left", pad=PANEL_TITLE_PAD_PT, y=1.0, fontsize=FONT_MEDIUM)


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
    # Put only the total in the hole. Text size stays fixed while the ring shrinks with the canvas,
    # so another line would overrun the ring. Callers put the qualifier in the panel title.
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
    # Keep the limits fixed while the canvas shrinks. Tightening them would enlarge the donut
    # against absolute-sized callout text and make the artwork wider.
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
    ax.set_title("Peptide origins", loc="left", pad=PANEL_TITLE_PAD_PT, y=1.0, fontsize=FONT_MEDIUM)


def draw_alphanovo_origins_pie(ax: Axes, flow: AlphaNovoFlow) -> None:
    """Draw the donut over the origins the search confirmed for AlphaNovo peptides.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    flow : AlphaNovoFlow
        Reference-screen and confirmation counts holding the confirmed origin strata.
    """
    # The pie labels every positive segment, including strata omitted from the flow panel.
    strata = (*flow.origins, *flow.omitted_origins)
    origins = [(label.removesuffix(" reference"), count, color) for label, count, color in strata]
    draw_percentage_pie(ax, origins, "confirmed\nAlphaNovo\npeptides")


@app.command("origin-strata-pie")
def render_origin_strata_pie(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data root."),
    sequence_match_dir: Path = typer.Option(
        SEQUENCE_MATCH_DIR, help="Directory containing sequence_match_metrics.parquet and its control."
    ),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render the origin donut with an outer ring dividing the unassigned segment.

    ``cohort_division.tsv`` records how many peptides the search left unassigned.
    ``sequence_match_metrics.parquet`` measures that same set. :func:`draw_reassigned_origin_donut` raises
    if the denominators differ.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.
    sequence_match_dir : Path
        Directory holding ``sequence_match_metrics.parquet`` and its pseudo-reversed twin.
    out_dir : Path
        Panel output directory.
    """
    strata = load_origin_strata(data_root, sequence_match_dir)
    # Use the smallest preset that keeps the labels and leaders clear. The larger cell spent its
    # extra width in empty corners rather than information.
    fig, axm = create_figure(figsize=("0.4", "0.4"), subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_reassigned_origin_donut(ax, strata.searched, strata.reassigned, strata.bracket_label)
    save_panel(fig, out_dir, "plasma_origin_strata_pie")
    # Report coding-variant subclasses and the pseudo-reversed count, which are not printed on the
    # panel.
    logger.info(
        "Origin donut: {} | outer ring: {} | germline variants folded into coding sequence: {} | "
        "reassigned {:,} of {:,} against {:,} of the pseudo-reversed pool ({:.0f}x)",
        "; ".join(f"{label.replace(chr(10), ' ')} {count:,}" for label, count, _ in strata.searched),
        "; ".join(f"{label.replace(chr(10), ' ')} {count:,}" for label, count, _, _ in strata.reassigned),
        "; ".join(f"{label} {count:,}" for label, count in strata.variants.items()),
        strata.claimed,
        strata.unassigned,
        strata.claimed_null,
        strata.claimed / strata.claimed_null,
    )


@app.command("partial-origins-pie")
def render_partial_origins_pie(
    mapping_dir: Path = typer.Option(PARTIAL_ORIGIN_DIR, help="Anchor-bag partial-origin result directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render strict provenance with partial CDS and IG assignments."""
    strata = load_partial_origin_strata(mapping_dir)
    fig, axm = create_figure(figsize=("0.38", "0.4"), subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.02)
    draw_partial_origin_donut(ax, strata)
    set_panel_title(fig, ax, "Peptide origins: partial outer ring", fontsize=FONT_MEDIUM)
    pin_panel_axes(fig, ax)
    save_panel(fig, out_dir, "plasma_partial_origins_pie")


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
