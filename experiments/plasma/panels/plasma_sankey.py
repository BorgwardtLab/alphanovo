"""Render the plasma cohort's peptide-origin Sankey panel.

For the 18-donor plasma cohort, every peptide accepted at 1% DIA-NN
identification FDR is attributed to the *first* origin that can explain it,
canonical first: SwissProt reference CDS, then genome CDS outside SwissProt,
then a variant residue in that donor's personalized proteome, then that donor's
IG antibody repertoire, then a cryptic genomic frame. Peptides no database
explains stay unassigned. The panel is the three-column view of that waterfall:
all accepted peptides -> explained vs unexplained -> the seven explained strata.

Ribbon thickness is proportional to peptide count, with one deliberate exception:
sub-100-peptide strata would render thinner than a hairline next to the largest
ribbons, so every ribbon is clamped to a minimum visible thickness. Areas are
therefore not comparable below about 150 peptides; the exact count is printed on
every node so the true numbers are never lost.

    uv run python -m experiments.plasma.panels.plasma_sankey --help
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch, Wedge
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import PANEL_TITLE_INSET_PT, PANEL_TITLE_PAD_PT, create_figure
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    CANONICAL_COLOR,
    CONFIRMED_COLOR,
    DEFAULT_OUT_DIR,
    IG_PRIVATE_COLOR,
    IG_PUBLIC_COLOR,
    LADDER_DIR,
    MUTED_TEXT_COLOR,
    TEXT_COLOR,
    TITLE_SIZE,
    UNCONFIRMED_COLOR,
    UNEXPLAINED_COLOR,
    VARIANT_COLOR,
)
from experiments.plasma.panels.plasma_panel_data import DEFAULT_DATA_ROOT, OriginGroup, load_grouped_origins
from experiments.plasma.unknown_pool import CLAIM_UNRESOLVED, reassignment_counts

mpl.use("Agg")

app = typer.Typer(add_completion=False)


UNEXPLAINED_STRATUM = "unexplained (no searched database)"


class Stratum(NamedTuple):
    """One node of the division: the TSV strata it sums, its label and its colour."""

    keys: tuple[str, ...]
    label: str
    color: str


# Explained strata in waterfall (assignment-priority) order, top to bottom. Paul Tol's bright
# palette is extended with shared neutrals so canonical strata retain one colour identity across
# the plasma panels.
#
# The two germline-variant strata are 18 and 2 peptides, together under 0.05% of the cohort, so
# they are one node rather than two. Two peptides cannot carry a node of their own: at that share
# the ribbon is a hairline whose callout costs more panel width than the number is worth, and
# giving the smaller half its own colour spent a hue on the smallest quantity in the figure. The
# split stays in the pie command's log line and in the narrative's panel note.
CANONICAL_STRATUM = "human canonical (SwissProt reference)"
# Named once because three places need exactly these two keys: the node that sums them, the donut
# merge that swallows them, and the pie command's log line that still has to report the split.
CDS_VARIANT_STRATA = ("human variant - public", "human variant - private")
STRATA: tuple[Stratum, ...] = (
    Stratum((CANONICAL_STRATUM,), "Canonical\nSwissProt reference", CANONICAL_COLOR),
    Stratum(CDS_VARIANT_STRATA, "CDS variant", VARIANT_COLOR),
    Stratum(("IG public",), "IG public", IG_PUBLIC_COLOR),
    Stratum(("IG private",), "IG private", IG_PRIVATE_COLOR),
)
# Keyed on TSV stratum names rather than display labels so a relabelling cannot silently change
# what the donut merges.
CODING_SEQUENCE_STRATA = frozenset({CANONICAL_STRATUM, *CDS_VARIANT_STRATA})
FONT_SMALL = plot_settings.font_sizes["small"]
FONT_MEDIUM = plot_settings.font_sizes["medium"]
FONT_LARGE = plot_settings.font_sizes["large"]
LINE_LARGE = plot_settings.linewidths["large"]
LINE_MEDIUM = plot_settings.linewidths["medium"]
LINE_SMALL = plot_settings.linewidths["small"]


# Smallest ribbon/node thickness in axes fraction. Sub-100-peptide strata are
# clamped up to stay visible.
MIN_THICKNESS = 0.013


def stratum_counts(tsv: Path) -> dict[str, int]:
    """Read and validate the raw ``stratum -> peptides`` map of ``cohort_division.tsv``.

    Exposed rather than kept inside :func:`load_division` because a caller can need a count the
    drawn nodes no longer carry: the coding-variant node sums two strata, and the pie command
    still has to disclose the split it folded.

    Parameters
    ----------
    tsv : pathlib.Path
        Path to ``cohort_division.tsv`` (columns ``stratum``, ``peptides``, ``%``).

    Returns
    -------
    dict of str to int
        Peptides per stratum, including :data:`UNEXPLAINED_STRATUM`.

    Raises
    ------
    ValueError
        If the file is empty, repeats a stratum, carries a negative count, or names a stratum no
        panel depicts.
    KeyError
        If the file lacks a stratum the panel depicts, which would silently drop peptides from a
        figure whose whole point is that the parts sum to the whole.
    """
    df = pd.read_csv(tsv, sep="\t")
    if df.empty:
        raise ValueError(f"{tsv} is empty")
    normalized_strata = df["stratum"].astype(str).str.strip()
    if normalized_strata.duplicated().any():
        duplicates = sorted(normalized_strata[normalized_strata.duplicated(keep=False)].unique())
        raise ValueError(f"{tsv} repeats strata: {duplicates}")
    if (df["peptides"] < 0).any():
        raise ValueError(f"{tsv} contains negative peptide counts")
    counts = {key: int(value) for key, value in zip(normalized_strata, df["peptides"], strict=True)}
    expected = [key for stratum in STRATA for key in stratum.keys] + [UNEXPLAINED_STRATUM]
    unexpected = sorted(set(counts) - set(expected))
    if unexpected:
        raise ValueError(f"{tsv} contains unexpected strata: {unexpected}")
    missing = [key for key in expected if key not in counts]
    if missing:
        raise KeyError(f"{tsv} is missing stratum/strata {missing}")
    return counts


def load_division(tsv: Path) -> tuple[list[tuple[str, int, str]], int]:
    """Read ``cohort_division.tsv`` into the drawn strata and the unexplained count.

    Parameters
    ----------
    tsv : pathlib.Path
        Path to ``cohort_division.tsv``.

    Returns
    -------
    strata : list of (str, int, str)
        ``(display label, peptides, hex colour)`` per drawn node, in assignment-priority order.
    unexplained : int
        Peptides no searched database explains.
    """
    counts = stratum_counts(tsv)
    strata = [(stratum.label, sum(counts[key] for key in stratum.keys), stratum.color) for stratum in STRATA]
    return strata, counts[UNEXPLAINED_STRATUM]


def load_coding_merged_division(tsv: Path) -> tuple[list[tuple[str, int, str]], int]:
    """Read the cohort division with the germline-variant strata folded into coding sequence.

    Parameters
    ----------
    tsv : pathlib.Path
        Path to ``cohort_division.tsv``.

    Returns
    -------
    strata : list of (str, int, str)
        ``(display label, peptides, hex colour)``, coding sequence first, then the IG strata.
    unexplained : int
        Peptides no searched database explains.
    """
    strata, unexplained = load_division(tsv)
    coding = {stratum.label for stratum in STRATA if CODING_SEQUENCE_STRATA.issuperset(stratum.keys)}
    coding_total = sum(count for label, count, _ in strata if label in coding)
    assert coding_total > 0, "the coding-sequence wedge cannot be empty"
    merged = [("Coding\nsequence", coding_total, CANONICAL_COLOR)]
    merged += [entry for entry in strata if entry[0] not in coding]
    assert len(merged) == len(STRATA) - len(coding) + 1, "merge must collapse exactly the named strata"
    return merged, unexplained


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


def ribbon(ax: Axes, p0: tuple[float, float], p1: tuple[float, float], thickness: float, color: str) -> None:
    """Draw one cubic-Bezier Sankey ribbon of constant vertical thickness.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes, assumed to be a unit canvas.
    p0, p1 : tuple of float
        Ribbon centre-line start and end, ``(x, y)``.
    thickness : float
        Vertical extent in axes fraction.
    color : str
        Fill colour.
    """
    (x0, y0), (x1, y1) = p0, p1
    t = np.linspace(0.0, 1.0, 96)
    # Both control points sit at the horizontal midpoint, so the curve leaves and
    # arrives horizontally and the constant-thickness fill reads as a flat ribbon.
    cx = x0 + (x1 - x0) * 0.5
    xs = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * cx + 3 * (1 - t) * t**2 * cx + t**3 * x1
    ys = (1 - t) ** 3 * y0 + 3 * (1 - t) ** 2 * t * y0 + 3 * (1 - t) * t**2 * y1 + t**3 * y1
    ax.fill_between(xs, ys - thickness / 2, ys + thickness / 2, color=color, alpha=0.38, linewidth=0, zorder=1)


def node(ax: Axes, box: tuple[float, float, float, float], color: str) -> None:
    """Draw one rounded Sankey node.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    box : tuple[float, float, float, float]
        Centre x, centre y, width, and height in axes coordinates.
    color : str
        Node fill colour.
    """
    x, y, w, h = box
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=color,
            edgecolor="white",
            linewidth=LINE_LARGE,
            zorder=3,
        )
    )


def draw_sankey(ax: Axes, strata: list[tuple[str, int, str]], unexplained: int) -> None:
    """Render the plasma peptide-origin Sankey into ``ax``.

    Column 0 is every accepted peptide, column 1 splits explained from unexplained, and
    column 2 fans the explained trunk into its seven strata. Ribbon thickness tracks the
    peptide count but is clamped at :data:`MIN_THICKNESS`, so the four sub-100-peptide
    strata are legible rather than area-accurate; every node carries its exact count.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes, reconfigured here as a ``[0, 1] x [0, 1]`` canvas with ticks off.
    strata : list of (str, int, str)
        Explained strata as ``(display label, peptides, hex colour)``, top to bottom.
    unexplained : int
        Peptides no searched database explains.
    """
    # The canvas stops just past the count column so the fixed-size export does
    # not carry unused space to its right.
    ax.set_xlim(0, 0.865)
    ax.set_ylim(0, 1)
    ax.axis("off")

    explained = sum(n for _, n, _ in strata)
    total = explained + unexplained

    x_total, x_split, x_strata = 0.048, 0.235, 0.480
    w_total, w_split, w_strata = 0.072, 0.145, 0.026
    # Terminal labels form a two-column table: name left-aligned, count in a fixed
    # column, so the eye reads down the counts instead of across a leader gap.
    x_label, x_count = x_strata + 0.032, 0.800

    # Columns 0 and 1 share one height budget so the trunk visually conserves peptides;
    # the gap between the two column-1 nodes is carved out of that stack only.
    y_top, y_bot = 0.955, 0.075
    budget = y_top - y_bot
    gap = 0.035
    stack = budget - gap
    h_exp = stack * explained / total
    h_unexp = stack * unexplained / total
    y_exp = y_top - h_exp / 2
    y_unexp = y_bot + h_unexp / 2

    # Un-gapped slice centres of the column-0 node: each ribbon leaves the total at the
    # vertical centre of the flow it carries.
    y_total_exp = y_top - budget * explained / total / 2
    y_total_unexp = y_bot + budget * unexplained / total / 2

    ribbon(ax, (x_total + w_total / 2, y_total_exp), (x_split - w_split / 2, y_exp), h_exp, IG_PUBLIC_COLOR)
    ribbon(ax, (x_total + w_total / 2, y_total_unexp), (x_split - w_split / 2, y_unexp), h_unexp, UNEXPLAINED_COLOR)

    # Terminal anchors are evenly spaced rather than stacked by size: at true stacking
    # the four tiny strata would collide with their neighbours' two-line labels.
    thicknesses = [max(MIN_THICKNESS, h_exp * n / explained) for _, n, _ in strata]
    anchors = np.linspace(y_top - thicknesses[0] / 2, y_bot + thicknesses[-1] / 2, len(strata))
    # Peptide count at which the clamp starts to lie about area, stated on the figure.
    clamped_below = int(np.ceil(MIN_THICKNESS / h_exp * explained))
    for (_label, _n, color), y_a, thick in zip(strata, anchors, thicknesses, strict=True):
        ribbon(ax, (x_split + w_split / 2, y_exp), (x_strata - w_strata / 2, y_a), thick, color)

    node(ax, (x_total, (y_top + y_bot) / 2, w_total, budget), TEXT_COLOR)
    node(ax, (x_split, y_exp, w_split, h_exp), IG_PUBLIC_COLOR)
    node(ax, (x_split, y_unexp, w_split, h_unexp), UNEXPLAINED_COLOR)

    y_mid = (y_top + y_bot) / 2
    ax.text(
        x_total - 0.011,
        y_mid,
        f"{total:,}",
        ha="center",
        va="center",
        rotation=90,
        fontsize=FONT_LARGE,
        fontweight="bold",
        color="white",
        zorder=4,
    )
    ax.text(
        x_total + 0.017,
        y_mid,
        "accepted peptides, 18 donors (1% FDR)",
        ha="center",
        va="center",
        rotation=90,
        fontsize=FONT_MEDIUM,
        color="white",
        zorder=4,
    )

    for y_c, h_c, count, label in (
        (y_exp, h_exp, explained, "Explained\nby a database"),
        (y_unexp, h_unexp, unexplained, "Unexplained\n(not in genome)"),
    ):
        ax.text(
            x_split,
            y_c + h_c * 0.13,
            f"{count:,}",
            ha="center",
            va="center",
            fontsize=FONT_LARGE,
            fontweight="bold",
            color="white",
            zorder=4,
        )
        ax.text(
            x_split,
            y_c - h_c * 0.20,
            label,
            ha="center",
            va="center",
            fontsize=FONT_SMALL,
            color="white",
            linespacing=1.3,
            zorder=4,
        )

    for (label, n, color), y_a, thick in zip(strata, anchors, thicknesses, strict=True):
        node(ax, (x_strata, y_a, w_strata, thick), color)
        ax.text(x_label, y_a, label, ha="left", va="center", fontsize=FONT_MEDIUM, linespacing=1.3, zorder=4)
        ax.text(
            x_count,
            y_a,
            f"{n:,}",
            ha="left",
            va="center",
            fontsize=FONT_LARGE,
            fontweight="bold",
            color=color,
            zorder=4,
        )

    ax.text(
        0.005,
        0.006,
        f"Ribbon width follows peptide count, clamped to a floor: strata below {clamped_below:,} peptides are drawn\n"
        "wider than scale so they stay visible. Node counts are exact.",
        ha="left",
        va="bottom",
        fontsize=FONT_SMALL,
        color=MUTED_TEXT_COLOR,
        linespacing=1.3,
        zorder=4,
    )


@app.command()
def render(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data root holding cohort_division.tsv."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render the flat plasma peptide-origin Sankey.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root containing ``cohort_division.tsv``.
    out_dir : Path
        Panel output directory.
    """
    strata, unexplained = load_division(data_root / "cohort_division.tsv")

    fig, axm = create_figure(figsize=("one_and_half", "0.4"), subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_sankey(ax, strata, unexplained)

    save_panel(fig, out_dir, "plasma_sankey")

    explained = sum(n for _, n, _ in strata)
    logger.info("explained {:,} + unexplained {:,} = {:,}", explained, unexplained, explained + unexplained)
    logger.info("Wrote {}/plasma_sankey.{{pdf,png,html}}", out_dir)


def draw_grouped(ax: Axes, groups: list[OriginGroup], total: int) -> None:
    """Render the grouped three-level Sankey.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    groups : list[tuple[str, str, list[tuple[str, int, str]]]]
        Ordered origin groups and their children.
    total : int
        Accepted peptide count represented by the source node.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    leaf_counts = [count for _, _, kids in groups for _, count, _ in kids]
    gap = 0.02
    source_top, source_bottom = 0.96, 0.04
    span = source_top - source_bottom - gap * (len(leaf_counts) + len(groups) - 1)
    scale = span / total
    # Same clamp as the flat panel: small strata vanish beside the five-digit Unknown group.
    heights = [max(MIN_THICKNESS, count * scale) for count in leaf_counts]
    total_height = sum(heights)
    if total_height > span:
        heights = [height * span / total_height for height in heights]

    x_total, x_group, x_leaf = 0.045, 0.34, 0.62
    node(ax, (x_total, 0.5, 0.055, 0.92), TEXT_COLOR)
    ax.text(
        x_total,
        0.5,
        f"{total:,}",
        rotation=90,
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color="white",
        zorder=4,
    )

    # Each group leaves the source node from its own band, ordered as the targets are.
    # Emitting every ribbon from the source's centre makes the largest group sweep across
    # all the others, which reads as flow between categories that never mix.
    # Source and target columns share the same vertical bounds.
    source_scale = (source_top - source_bottom) / (total_height + gap * (len(leaf_counts) - len(groups)))
    source_y = source_top
    y = source_top
    leaf_index = 0
    for g_label, g_hex, kids in groups:
        g_heights = heights[leaf_index : leaf_index + len(kids)]
        g_height = sum(g_heights) + gap * (len(kids) - 1)
        g_centre = y - g_height / 2
        source_share = g_height * source_scale
        source_centre = source_y - source_share / 2

        node(ax, (x_group, g_centre, 0.05, g_height), g_hex)
        ribbon(ax, (x_total + 0.028, source_centre), (x_group - 0.025, g_centre), source_share, g_hex)
        ax.text(x_group - 0.04, g_centre, g_label, ha="right", va="center", fontsize=FONT_MEDIUM, color=TEXT_COLOR)

        child_y = y
        for (c_label, n, c_hex), h in zip(kids, g_heights, strict=True):
            centre = child_y - h / 2
            node(ax, (x_leaf, centre, 0.045, h), c_hex)
            ribbon(ax, (x_group + 0.025, g_centre), (x_leaf - 0.022, centre), h, c_hex)
            shown = c_label if len(kids) > 1 or c_label != g_label else "not in the genome"
            ax.text(x_leaf + 0.032, centre, shown, ha="left", va="center", fontsize=FONT_SMALL, color=TEXT_COLOR)
            ax.text(
                0.995,
                centre,
                f"{n:,}",
                ha="right",
                va="center",
                fontsize=FONT_MEDIUM,
                fontweight="bold",
                color=c_hex,
            )
            child_y -= h + gap
        leaf_index += len(kids)
        y -= g_height + gap * 2
        source_y -= source_share


@app.command("render-grouped")
def render_grouped(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data root."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render the grouped plasma peptide-origin Sankey.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.
    out_dir : Path
        Panel output directory.
    """
    groups, total = load_grouped_origins(data_root)

    fig, axm = create_figure(figsize=("one_and_half", "0.4"), subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_grouped(ax, groups, total)

    save_panel(fig, out_dir, "plasma_sankey_grouped")
    drawn = sum(n for _, _, kids in groups for _, n, _ in kids)
    logger.info("drew {:,} of {:,} accepted peptides across {} groups", drawn, total, len(groups))
    logger.info("Wrote {}/plasma_sankey_grouped.{{pdf,png,html}}", out_dir)


@dataclass(frozen=True)
class AlphaNovoFlow:
    """Cohort-unique peptide counts through reference screening and DIA confirmation."""

    appended_confirmed: int
    appended_unconfirmed: int
    not_appended_confirmed: int
    not_appended_unconfirmed: int
    origins: tuple[tuple[str, int, str], ...]
    omitted_origins: tuple[tuple[str, int, str], ...] = ()

    @property
    def total(self) -> int:
        """Return all cohort-unique AlphaNovo peptide sequences."""
        return (
            self.appended_confirmed
            + self.appended_unconfirmed
            + self.not_appended_confirmed
            + self.not_appended_unconfirmed
        )

    @property
    def appended(self) -> int:
        """Return peptides appended to at least one donor's extended FASTA."""
        return self.appended_confirmed + self.appended_unconfirmed

    @property
    def confirmed(self) -> int:
        """Return peptides observed in at least one paired DIA search."""
        return self.appended_confirmed + self.not_appended_confirmed

    @property
    def omitted(self) -> int:
        """Return confirmed peptides in strata deliberately left off the flow panel."""
        return sum(count for _, count, _ in self.omitted_origins)


# Sharings are a tuple because the coding-variant row covers both of them.
class OriginStratum(NamedTuple):
    """One row of the origin flow: the ``(origin, sharing)`` cells it sums, its label and colour."""

    label: str
    origin: str
    sharings: tuple[str, ...]
    color: str


ALPHANOVO_ORIGIN_STRATA: tuple[OriginStratum, ...] = (
    ("Canonical reference", "CDS", ("shared_reference",), CANONICAL_COLOR),
    ("IG public", "IG", ("public",), IG_PUBLIC_COLOR),
    ("IG private", "IG", ("private",), IG_PRIVATE_COLOR),
    ("Unassigned", "unassigned", ("none",), UNEXPLAINED_COLOR),
)
# Coding-variant strata are hairlines among the confirmed peptides (13 of 41,834), so the flow
# panel counts and discloses them instead of drawing a ribbon that only crowds its label. Public
# and private are one row: the private half is two peptides cohort-wide, and splitting a
# disclosure that small only invites the reader to over-read it.
OMITTED_ORIGIN_STRATA: tuple[OriginStratum, ...] = (
    ("CDS variant", "CDS_variant", ("public", "private"), VARIANT_COLOR),
)


def _boolean_column(series: pd.Series, path: Path, column: str) -> pd.Series:
    values = series.astype(str).str.strip().str.lower()
    invalid = sorted(set(values) - {"true", "false"})
    if invalid:
        raise ValueError(f"{path} has non-boolean {column} values: {invalid}")
    return values.eq("true")


def _origin_counts(
    count_map: dict[tuple[str, str], int],
    strata: tuple[OriginStratum, ...],
) -> tuple[tuple[str, int, str], ...]:
    return tuple(
        (label, sum(int(count_map.get((origin, sharing), 0)) for sharing in sharings), color)
        for label, origin, sharings, color in strata
    )


def load_alphanovo_flow(data_root: Path) -> AlphaNovoFlow:
    """Load AlphaNovo reference-screen, confirmation, and origin counts.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.

    Returns
    -------
    AlphaNovoFlow
        Validated cohort-unique flow counts.
    """
    confirmation_path = data_root / "peptide_confirmations.tsv"
    confirmations = pd.read_csv(
        confirmation_path,
        sep="\t",
        usecols=["peptide", "appended_to_extended_fasta", "confirmed"],
    )
    confirmations["peptide"] = confirmations["peptide"].astype(str).map(normalize_peptide_sequence)
    if (confirmations["peptide"] == "").any():
        raise ValueError(f"{confirmation_path} contains an empty peptide")
    confirmations["appended"] = _boolean_column(
        confirmations["appended_to_extended_fasta"], confirmation_path, "appended_to_extended_fasta"
    )
    confirmations["is_confirmed"] = _boolean_column(confirmations["confirmed"], confirmation_path, "confirmed")
    states = confirmations.groupby("peptide", sort=False).agg(
        appended=("appended", "any"),
        confirmed=("is_confirmed", "any"),
    )

    origin_path = data_root / "personal_origins" / "peptide_origins.tsv"
    origins = pd.read_csv(origin_path, sep="\t", usecols=["peptide", "origin", "sharing"])
    origins["peptide"] = origins["peptide"].astype(str).map(normalize_peptide_sequence)
    if origins["peptide"].duplicated().any():
        raise ValueError(f"{origin_path} has duplicate I/L-collapsed peptides")
    confirmed_peptides = set(states.index[states["confirmed"]])
    missing = sorted(confirmed_peptides - set(origins["peptide"]))
    if missing:
        raise ValueError(f"{origin_path} lacks {len(missing):,} confirmed AlphaNovo peptides")
    classified = origins[origins["peptide"].isin(confirmed_peptides)]
    recognised_strata = (*ALPHANOVO_ORIGIN_STRATA, *OMITTED_ORIGIN_STRATA)
    recognised_keys = {(origin, sharing) for _, origin, sharings, _ in recognised_strata for sharing in sharings}
    # dropna=False so a blank origin or sharing cell still reaches the check below. With the
    # default it would be dropped here and reported as recognised, which is the one case where
    # counting and validating could disagree.
    count_map = classified.groupby(["origin", "sharing"], dropna=False).size().to_dict()
    unexpected = sorted(set(count_map) - recognised_keys)
    if unexpected:
        raise ValueError(f"{origin_path} has unrecognised confirmed-origin strata: {unexpected}")

    flow = AlphaNovoFlow(
        appended_confirmed=int((states["appended"] & states["confirmed"]).sum()),
        appended_unconfirmed=int((states["appended"] & ~states["confirmed"]).sum()),
        not_appended_confirmed=int((~states["appended"] & states["confirmed"]).sum()),
        not_appended_unconfirmed=int((~states["appended"] & ~states["confirmed"]).sum()),
        origins=_origin_counts(count_map, ALPHANOVO_ORIGIN_STRATA),
        omitted_origins=_origin_counts(count_map, OMITTED_ORIGIN_STRATA),
    )
    if sum(count for _, count, _ in flow.origins) + flow.omitted != flow.confirmed:
        raise ValueError("confirmed AlphaNovo origin counts do not conserve the confirmed peptide total")
    return flow


def _centres(heights: list[float], top: float, gap: float = 0.0) -> list[float]:
    centres = []
    cursor = top
    for height in heights:
        centres.append(cursor - height / 2)
        cursor -= height + gap
    return centres


@dataclass(frozen=True)
class _FlowNode:
    x: float
    centre: float
    height: float
    color: str
    width: float


@dataclass(frozen=True)
class _AlphaNovoFlowLayout:
    top: float = 0.88
    bottom: float = 0.08
    gap: float = 0.04
    node_width: float = 0.105
    x_total: float = 0.045
    x_screen: float = 0.285
    x_confirm: float = 0.555
    x_origin: float = 0.735


def _draw_transition_matrix(
    ax: Axes,
    sources: tuple[_FlowNode, ...],
    targets: tuple[_FlowNode, ...],
    links: tuple[tuple[int, ...], ...],
    scale: float,
) -> None:
    source_tops = [source.centre + source.height / 2 for source in sources]
    target_tops = [target.centre + target.height / 2 for target in targets]
    for source_index, row in enumerate(links):
        for target_index, count in enumerate(row):
            height = count * scale
            source_centre = source_tops[source_index] - height / 2
            target_centre = target_tops[target_index] - height / 2
            source = sources[source_index]
            target = targets[target_index]
            ribbon(
                ax,
                (source.x + source.width / 2, source_centre),
                (target.x - target.width / 2, target_centre),
                height,
                source.color,
            )
            source_tops[source_index] -= height
            target_tops[target_index] -= height


def _draw_flow_node(ax: Axes, flow_node: _FlowNode, count: int, label: str) -> None:
    node(
        ax,
        (flow_node.x, flow_node.centre, flow_node.width, flow_node.height),
        flow_node.color,
    )
    ax.text(
        flow_node.x,
        flow_node.centre,
        f"{count:,}\n{label}",
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        fontweight="bold",
        color="white" if flow_node.color != UNCONFIRMED_COLOR else TEXT_COLOR,
        linespacing=1.3,
        zorder=4,
    )


def _draw_alphanovo_origins(
    ax: Axes,
    flow: AlphaNovoFlow,
    source: _FlowNode,
    target_x: float,
) -> None:
    origins = [(label, count, color) for label, count, color in flow.origins if count > 0]
    raw_heights = [max(MIN_THICKNESS, source.height * count / flow.confirmed) for _, count, _ in origins]
    factor = source.height / sum(raw_heights)
    heights = [height * factor for height in raw_heights]
    source_centres = _centres(heights, source.centre + source.height / 2)
    # The IG-private ribbon is thinner than its bold count, so labels need a gap of their own;
    # measured clearance at 0.045 is 6 px, and 0.02 leaves under 2 px between 9,191 and 1,586.
    target_centres = _centres(heights, source.centre + source.height / 2, gap=0.045)
    for (label, count, color), height, source_y, target_y in zip(
        origins, heights, source_centres, target_centres, strict=True
    ):
        ribbon(
            ax,
            (source.x + source.width / 2, source_y),
            (target_x - 0.014, target_y),
            height,
            color,
        )
        node(ax, (target_x, target_y, 0.028, height), color)
        ax.text(target_x + 0.022, target_y, label, ha="left", va="center", fontsize=FONT_SMALL, color=TEXT_COLOR)
        ax.text(
            0.985,
            target_y,
            f"{count:,}",
            ha="right",
            va="center",
            fontsize=FONT_MEDIUM,
            fontweight="bold",
            color=color,
        )


def _build_flow_nodes(
    counts: tuple[int, int],
    colors: tuple[str, str],
    x_position: float,
    scale: float,
    layout: _AlphaNovoFlowLayout,
) -> tuple[_FlowNode, _FlowNode]:
    heights = [count * scale for count in counts]
    centres = _centres(heights, layout.top, layout.gap)
    return (
        _FlowNode(x_position, centres[0], heights[0], colors[0], layout.node_width),
        _FlowNode(x_position, centres[1], heights[1], colors[1], layout.node_width),
    )


def _draw_flow_source(
    ax: Axes,
    flow: AlphaNovoFlow,
    layout: _AlphaNovoFlowLayout,
    screen_nodes: tuple[_FlowNode, _FlowNode],
    scale: float,
) -> None:
    total_height = flow.total * scale
    total_centre = layout.top - total_height / 2
    source_slices = _centres([target.height for target in screen_nodes], layout.top)
    for source_y, target in zip(source_slices, screen_nodes, strict=True):
        ribbon(
            ax,
            (layout.x_total + 0.023, source_y),
            (target.x - target.width / 2, target.centre),
            target.height,
            target.color,
        )
    node(ax, (layout.x_total, total_centre, 0.046, total_height), TEXT_COLOR)
    ax.text(
        layout.x_total,
        total_centre,
        f"{flow.total:,} AlphaNovo DDA peptides",
        rotation=90,
        ha="center",
        va="center",
        fontsize=FONT_MEDIUM,
        fontweight="bold",
        color="white",
        zorder=4,
    )


def _draw_flow_stages(
    ax: Axes,
    flow: AlphaNovoFlow,
    screen_nodes: tuple[_FlowNode, _FlowNode],
    confirm_nodes: tuple[_FlowNode, _FlowNode],
    scale: float,
) -> None:
    links = (
        (flow.appended_confirmed, flow.appended_unconfirmed),
        (flow.not_appended_confirmed, flow.not_appended_unconfirmed),
    )
    _draw_transition_matrix(ax, screen_nodes, confirm_nodes, links, scale)
    for flow_node, count, label in zip(
        screen_nodes,
        (flow.appended, flow.total - flow.appended),
        ("appended", "not appended"),
        strict=True,
    ):
        _draw_flow_node(ax, flow_node, count, label)
    for flow_node, count, label in zip(
        confirm_nodes,
        (flow.confirmed, flow.total - flow.confirmed),
        ("confirmed", "not confirmed"),
        strict=True,
    ):
        _draw_flow_node(ax, flow_node, count, label)


def _annotate_alphanovo_flow(ax: Axes, layout: _AlphaNovoFlowLayout, omitted: int) -> None:
    for x, heading in (
        (layout.x_screen, "Canonical FASTA screen"),
        (layout.x_confirm, "Paired DIA search\nQ \u2264 0.01"),
        (layout.x_origin, "Confirmed origin"),
    ):
        ax.text(x, 0.985, heading, ha="center", va="top", fontsize=FONT_MEDIUM, fontweight="bold", color=TEXT_COLOR)
    footnote = "Cohort-unique, I/L-collapsed sequences; small ribbons widened, printed counts exact"
    if omitted:
        footnote += f"; {omitted:,} CDS-variant peptides omitted"
    ax.text(
        0.012,
        0.012,
        f"{footnote}.",
        ha="left",
        va="bottom",
        fontsize=FONT_SMALL,
        color=MUTED_TEXT_COLOR,
    )


def draw_alphanovo_flow(ax: Axes, flow: AlphaNovoFlow) -> None:
    """Draw AlphaNovo peptides through screening, confirmation, and origin.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    flow : AlphaNovoFlow
        Validated flow counts.
    """
    if flow.total <= 0 or flow.confirmed <= 0:
        raise ValueError("AlphaNovo flow requires positive total and confirmed peptide counts")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.axis("off")

    layout = _AlphaNovoFlowLayout()
    scale = (layout.top - layout.bottom - layout.gap) / flow.total
    screen_counts = (flow.appended, flow.total - flow.appended)
    confirm_counts = (flow.confirmed, flow.total - flow.confirmed)
    screen_nodes = _build_flow_nodes(
        screen_counts,
        (IG_PUBLIC_COLOR, CANONICAL_COLOR),
        layout.x_screen,
        scale,
        layout,
    )
    confirm_nodes = _build_flow_nodes(
        confirm_counts,
        (CONFIRMED_COLOR, UNCONFIRMED_COLOR),
        layout.x_confirm,
        scale,
        layout,
    )
    _draw_flow_source(ax, flow, layout, screen_nodes, scale)
    _draw_flow_stages(ax, flow, screen_nodes, confirm_nodes, scale)
    _draw_alphanovo_origins(ax, flow, confirm_nodes[0], layout.x_origin)
    _annotate_alphanovo_flow(ax, layout, flow.omitted)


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

    # Two callouts to a lane sat 0.44 apart under the old cap, clustering them at the centre and
    # leaving the panel under half filled vertically. The cap only binds when a lane is crowded,
    gap = min(1.50, 2 * bound / (len(ordered) - 1))
    span = gap * (len(ordered) - 1)
    desired_centre = float(np.mean([desired_y for _, desired_y in ordered]))
    centre = float(np.clip(desired_centre, -bound + span / 2, bound - span / 2))
    first_y = centre - span / 2
    return {index: first_y + rank * gap for rank, (index, _) in enumerate(ordered)}


def _draw_percentage_callouts(
    ax: Axes,
    wedges: list[Wedge],
    segments: list[tuple[str, int, str]],
    total: int,
    radius: float,
) -> None:
    """Connect every wedge to a count-and-percentage label in an outside lane."""
    anchors: list[tuple[float, float]] = []
    side_callouts: dict[int, list[tuple[int, float]]] = {-1: [], 1: []}
    for index, wedge in enumerate(wedges):
        angle_radians = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
        anchor = (radius * np.cos(angle_radians), radius * np.sin(angle_radians))
        side = 1 if anchor[0] >= 0 else -1
        anchors.append(anchor)
        side_callouts[side].append((index, anchor[1]))

    for side, callouts in side_callouts.items():
        callout_y = _percentage_callout_y(callouts)
        for index, _ in callouts:
            label, count, _ = segments[index]
            display_label = label
            ax.annotate(
                f"{display_label}\n{count:,} · {_percentage_text(count, total)}",
                xy=anchors[index],
                xytext=(0.84 * side, callout_y[index]),
                ha="left" if side > 0 else "right",
                va="center",
                fontsize=FONT_SMALL,
                color=TEXT_COLOR,
                linespacing=1.35,
                arrowprops={
                    "arrowstyle": "-",
                    "color": MUTED_TEXT_COLOR,
                    "linewidth": LINE_SMALL,
                    "shrinkA": 1,
                    "shrinkB": 1,
                },
                annotation_clip=False,
            )


# Corner anchors and the angle each one faces, counter-clockwise from top-right. A donut with at
# most four segments can give every label its own corner, which frees the vertical band that the
# left/right lane layout spends on stacked text: the lanes force a wide, short axes box, so on a
# square cell the ring can never grow into the height. Corners bound the ink diagonally instead,
# so the ring scales with the cell.
CALLOUT_CORNERS: tuple[tuple[float, float], ...] = ((1, 1), (-1, 1), (-1, -1), (1, -1))
CORNER_ANGLES_DEG: tuple[float, ...] = (45.0, 135.0, 225.0, 315.0)
CORNER_INSET = 0.97
# The top pair sits lower than the bottom pair. `plasma_composite` stamps the panel letter at each
# panel's top-left corner with a 1 mm inset, and a label pushed to 0.97 there collides with it --
# every other panel in the family leaves that corner to the letter because its title starts at the
# axes edge. Both top labels share the lower baseline so the pair still reads as level.
CORNER_TOP_INSET = 0.80


def _corner_assignment(mid_angles_deg: list[float]) -> list[int]:
    """Assign each wedge a distinct corner, preserving the wedges' angular order.

    Rotating a fixed corner order keeps the labels in the same rotational sequence as the wedges
    they point at, so no two connectors cross. The rotation is chosen by angular distance rather
    than fixed, because the donut's start angle is data-driven and moves as the counts change.

    Parameters
    ----------
    mid_angles_deg : list[float]
        Mid-angle of every wedge, in degrees, in drawing order.

    Returns
    -------
    list[int]
        Index into :data:`CALLOUT_CORNERS` for each wedge.
    """
    assert len(mid_angles_deg) <= len(CALLOUT_CORNERS), (
        f"corner callouts hold at most {len(CALLOUT_CORNERS)} segments, got {len(mid_angles_deg)}"
    )
    order = sorted(range(len(mid_angles_deg)), key=lambda index: mid_angles_deg[index])
    best_rotation, best_cost = 0, float("inf")
    for rotation in range(len(CALLOUT_CORNERS)):
        cost = 0.0
        for rank, wedge_index in enumerate(order):
            corner_angle = CORNER_ANGLES_DEG[(rotation + rank) % len(CALLOUT_CORNERS)]
            delta = abs(mid_angles_deg[wedge_index] - corner_angle) % 360.0
            cost += min(delta, 360.0 - delta)
        if cost < best_cost:
            best_rotation, best_cost = rotation, cost
    assignment = [0] * len(mid_angles_deg)
    for rank, wedge_index in enumerate(order):
        assignment[wedge_index] = (best_rotation + rank) % len(CALLOUT_CORNERS)
    return assignment


def _draw_corner_callouts(
    ax: Axes,
    wedges: list[Wedge],
    segments: list[tuple[str, int, str]],
    total: int,
    radius: float,
) -> None:
    """Connect every wedge to a count-and-percentage label in its own corner."""
    mid_angles = [float((wedge.theta1 + wedge.theta2) / 2) for wedge in wedges]
    for index, corner_index in enumerate(_corner_assignment(mid_angles)):
        angle_radians = np.deg2rad(mid_angles[index])
        anchor = (radius * np.cos(angle_radians), radius * np.sin(angle_radians))
        corner_x, corner_y = CALLOUT_CORNERS[corner_index]
        label, count, _ = segments[index]
        ax.annotate(
            f"{label}\n{count:,} · {_percentage_text(count, total)}",
            xy=anchor,
            xytext=(
                CORNER_INSET * corner_x,
                (CORNER_TOP_INSET if corner_y > 0 else CORNER_INSET) * corner_y,
            ),
            # The text grows inward from its corner, so the block's outer edge is the ink bound.
            ha="right" if corner_x > 0 else "left",
            va="top" if corner_y > 0 else "bottom",
            fontsize=FONT_MEDIUM,
            color=TEXT_COLOR,
            linespacing=1.35,
            arrowprops={
                "arrowstyle": "-",
                "color": MUTED_TEXT_COLOR,
                "linewidth": LINE_SMALL,
                "shrinkA": 1,
                "shrinkB": 1,
            },
            annotation_clip=False,
        )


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
    >>> from experiments.plasma.panels.plasma_sankey import _clockwise_spans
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
    anchors = [
        (radius * np.cos(np.deg2rad((t1 + t2) / 2)), radius * np.sin(np.deg2rad((t1 + t2) / 2))) for t1, t2 in spans
    ]
    lanes = _percentage_callout_y([(index, anchor[1]) for index, anchor in enumerate(anchors)], DONUT_LANE_BOUND)
    for index, (label, count, _) in enumerate(segments):
        ax.annotate(
            f"{label}\n{count:,} · {_percentage_text(count, total)}",
            xy=anchors[index],
            xytext=(DONUT_LANE_X * side, lanes[index]),
            ha="left" if side > 0 else "right",
            va="center",
            fontsize=FONT_SMALL,
            color=TEXT_COLOR,
            linespacing=1.3,
            arrowprops={
                "arrowstyle": "-",
                "color": MUTED_TEXT_COLOR,
                "linewidth": LINE_SMALL,
                "shrinkA": 1,
                "shrinkB": 1,
            },
            annotation_clip=False,
        )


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
    # fills its canvas and is turned off, so `set_panel_title` cannot be used here -- it hangs the
    # title above the axes box, which is off-canvas -- but the one thing that must not differ from
    # the rest of the family is where the text starts. The blended transform reads x in figure
    # inches, so the inset is the same measured distance here as there.
    ax.text(
        PANEL_TITLE_INSET_PT / 72,
        1.0,
        label,
        transform=blended_transform_factory(ax.figure.dpi_scale_trans, ax.transAxes)
        + ScaledTranslation(0, -PANEL_TITLE_PAD_PT / 72, ax.figure.dpi_scale_trans),
        ha="left",
        va="top",
        fontsize=FONT_SMALL,
        color=MUTED_TEXT_COLOR,
        linespacing=1.3,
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


def draw_percentage_pie(
    ax: Axes,
    segments: list[tuple[str, int, str]],
    centre_label: str,
    callouts: Literal["lanes", "corners"] = "lanes",
    title: str = "",
) -> None:
    """Draw a donut with an external connector callout for every positive segment.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    segments : list[tuple[str, int, str]]
        Segment labels, counts, and colours.
    centre_label : str
        Text shown beneath the total in the donut centre.
    callouts : {"lanes", "corners"}
        Where labels sit. ``"lanes"`` stacks them in a left and a right column, which needs a wide
        short axes box and suits a panel with more than four segments. ``"corners"`` gives each of
        at most four segments its own corner and squares the axes box, which lets the ring grow to
        the height of a square cell; the lane layout leaves it at 46% of that.
    """
    segments, total = _percentage_segments(segments)
    corners = callouts == "corners"
    # The corner layout squares the axes box, so the ring is sized against the half-range rather
    # than against a wide lane box: 0.62 of 1.0 fills the cell's height where 0.745 of 1.62 did not.
    radius = 0.62 if corners else 0.745
    pie_result = ax.pie(
        [count for _, count, _ in segments],
        colors=[color for _, _, color in segments],
        startangle=_balanced_start_angle([count for _, count, _ in segments]),
        counterclock=False,
        radius=radius,
        center=(0, 0),
        wedgeprops={"width": 0.30, "edgecolor": "white", "linewidth": LINE_LARGE},
    )
    wedges = pie_result[0]
    if corners:
        _draw_corner_callouts(ax, wedges, segments, total, radius)
    else:
        _draw_percentage_callouts(ax, wedges, segments, total, radius)
    # Only the total goes in the hole. The hole's radius is fixed in data units, so it shrinks
    # with the canvas while this text does not: at the composite's 45.75 mm cell a second line
    # overruns the ring. Callers put the qualifier in the panel title instead.
    ax.text(
        0,
        0,
        f"{total:,}" if not centre_label else f"{total:,}\n{centre_label}",
        ha="center",
        va="center",
        fontsize=FONT_MEDIUM,
        fontweight="bold",
        color=TEXT_COLOR,
        linespacing=1.35,
    )
    if corners:
        # Square limits: the corner labels bound the ink diagonally, so both axes fill together.
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        if title:
            # Inside the box, not a real title: the callouts take the four corners and the ring
            # stops at 0.62, so top-centre is already empty. A `set_title` would have to come out
            # of the axes height instead, and the ring is at the floor that keeps four callouts
            # clear of it.
            ax.text(0, 0.93, title, ha="center", va="top", fontsize=TITLE_SIZE, color=TEXT_COLOR)
    else:
        # Limits stay at 2.40 x 1.62 while the canvas shrinks. Callout text is absolute-sized, so
        # tightening the limits enlarges the donut against fixed text and widens the ink; the fill
        # gain comes from the smaller canvas instead, which measured 64.9% at 73.2 mm.
        ax.set_xlim(-2.40, 2.40)
        ax.set_ylim(-1.62, 1.62)
    ax.set_aspect("equal")
    ax.axis("off")


def _render_percentage_pie(  # noqa: PLR0913
    segments: list[tuple[str, int, str]],
    centre_label: str,
    output: Path,
    figsize: tuple[str, str],
    callouts: Literal["lanes", "corners"] = "lanes",
    title: str = "",
) -> None:
    fig, axm = create_figure(figsize=figsize, subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_percentage_pie(ax, segments, centre_label, callouts, title=title)
    save_panel(fig, output.parent, output.name)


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

    # 0.4 (73.2 mm), down one step from the half cell. The ring never needed the extra width: the
    # labels are absolute-sized and the leaders were spending it on four empty corners, so the step
    # down removes blank space rather than information.
    fig, axm = create_figure(figsize=("0.4", "0.4"), subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_reassigned_origin_donut(
        ax,
        searched,
        reassigned,
        f"Outer ring: the {unexplained:,} the search left unassigned, matched by\n"
        "sequence proximity afterwards; hatched, so inferred and not identified",
    )
    save_panel(fig, out_dir, "plasma_origin_strata_pie")
    # Straight from the TSV, not from the drawn nodes: the coding-variant node sums both halves, so
    # this is the only place the reader can still see which half is which. The ring's null rate goes
    # beside it because the outer ring prints no null of its own -- the wedges it draws are the ones
    # the pseudo-reversed pool cannot reach, and this line is where that is checkable.
    variants = {key: counts[key] for key in CDS_VARIANT_STRATA}
    claimed = int(unexplained - ring[CLAIM_UNRESOLVED])
    claimed_null = int(unexplained - ring_null[CLAIM_UNRESOLVED])
    logger.info(
        "Origin donut: {} | outer ring: {} | germline variants folded into coding sequence: {} | "
        "reassigned {:,} of {:,} against {:,} of the pseudo-reversed pool ({:.0f}x)",
        "; ".join(f"{label.replace(chr(10), ' ')} {count:,}" for label, count, _ in searched),
        "; ".join(f"{label.replace(chr(10), ' ')} {count:,}" for label, count, _, _ in reassigned),
        "; ".join(f"{label} {count:,}" for label, count in variants.items()),
        claimed,
        unexplained,
        claimed_null,
        claimed / claimed_null,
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
    segments = [(label, sum(count for _, count, _ in children), color) for label, color, children in groups]
    if sum(count for _, count, _ in segments) != total:
        raise ValueError("grouped origin segments do not conserve the accepted peptide total")
    _render_percentage_pie(
        segments,
        "accepted\npeptides",
        out_dir / "plasma_grouped_origins_pie",
        ("0.38", "0.25"),
    )


@app.command("alphanovo-flow")
def render_alphanovo_flow(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data root."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render AlphaNovo screening, confirmation, and origin flow.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.
    out_dir : Path
        Panel output directory.
    """
    flow = load_alphanovo_flow(data_root)
    fig, axm = create_figure(figsize=("0.58", "0.25"), subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_alphanovo_flow(ax, flow)
    save_panel(fig, out_dir, "plasma_alphanovo_origin_flow")
    logger.info(
        "AlphaNovo peptides {:,}; appended {:,}; confirmed {:,}",
        flow.total,
        flow.appended,
        flow.confirmed,
    )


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
    # The pie calls out every positive wedge, so it keeps the strata the flow panel omits.
    strata = (*flow.origins, *flow.omitted_origins)
    origins = [(label.removesuffix(" reference"), count, color) for label, count, color in strata]
    _render_percentage_pie(
        origins,
        "confirmed\nAlphaNovo\npeptides",
        out_dir / "plasma_alphanovo_origins_pie",
        ("0.38", "0.25"),
    )


if __name__ == "__main__":
    app()
