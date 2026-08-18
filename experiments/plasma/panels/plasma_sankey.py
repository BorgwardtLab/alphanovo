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

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch, Wedge

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    CANONICAL_COLOR,
    CONFIRMED_COLOR,
    DARK_TRUNK_COLOR,
    DEFAULT_OUT_DIR,
    GENOME_CDS_COLOR,
    IG_PRIVATE_COLOR,
    IG_PUBLIC_COLOR,
    MUTED_TEXT_COLOR,
    PRIVATE_VARIANT_COLOR,
    TEXT_COLOR,
    UNCONFIRMED_COLOR,
    UNEXPLAINED_COLOR,
    VARIANT_COLOR,
)
from experiments.plasma.panels.plasma_panel_data import DEFAULT_DATA_ROOT, OriginGroup, load_grouped_origins

mpl.use("Agg")

app = typer.Typer(add_completion=False)


UNEXPLAINED_STRATUM = "unexplained (not in genome, any frame)"

# Explained strata in waterfall (assignment-priority) order, top to bottom:
# TSV ``stratum`` -> (two-line display label, hex). Paul Tol's bright palette
# is extended with shared neutrals so canonical and cryptic strata retain one
# color identity across the plasma panels.
STRATA: list[tuple[str, str, str]] = [
    ("human canonical (SwissProt reference)", "Canonical\nSwissProt reference", CANONICAL_COLOR),
    (
        "human canonical (genome CDS, not in SwissProt)",
        "Canonical\nGenome CDS only",
        GENOME_CDS_COLOR,
    ),
    ("human variant - public", "Variant\nPublic", VARIANT_COLOR),
    ("human variant - private", "Variant\nPrivate", PRIVATE_VARIANT_COLOR),
    ("IG public", "IG repertoire\nPublic", IG_PUBLIC_COLOR),
    ("IG private", "IG repertoire\nPrivate", IG_PRIVATE_COLOR),
    ("dark proteome (cryptic genomic)", "Dark proteome\nCryptic genomic", DARK_TRUNK_COLOR),
]
FONT_SMALL = plot_settings.font_sizes["small"]
FONT_MEDIUM = plot_settings.font_sizes["medium"]
FONT_LARGE = plot_settings.font_sizes["large"]
LINE_LARGE = plot_settings.linewidths["large"]
LINE_SMALL = plot_settings.linewidths["small"]


# Smallest ribbon/node thickness in axes fraction. Sub-100-peptide strata are
# clamped up to stay visible.
MIN_THICKNESS = 0.013


def load_division(tsv: Path) -> tuple[list[tuple[str, int, str]], int]:
    """Read ``cohort_division.tsv`` into the explained strata and the unexplained count.

    Parameters
    ----------
    tsv : pathlib.Path
        Path to ``cohort_division.tsv`` (columns ``stratum``, ``peptides``, ``%``).

    Returns
    -------
    strata : list of (str, int, str)
        ``(display label, peptides, hex colour)`` for the explained strata, in
        assignment-priority order.
    unexplained : int
        Peptides no searched database explains.

    Raises
    ------
    KeyError
        If the file lacks a stratum the panel depicts, which would silently drop
        peptides from a figure whose whole point is that the parts sum to the whole.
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
    expected = [key for key, _, _ in STRATA] + [UNEXPLAINED_STRATUM]
    unexpected = sorted(set(counts) - set(expected))
    if unexpected:
        raise ValueError(f"{tsv} contains unexpected strata: {unexpected}")
    missing = [key for key in expected if key not in counts]
    if missing:
        msg = f"{tsv} is missing stratum/strata {missing}"
        raise KeyError(msg)
    strata = [(label, counts[key], color) for key, label, color in STRATA]
    return strata, counts[UNEXPLAINED_STRATUM]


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


ALPHANOVO_ORIGIN_STRATA: tuple[tuple[str, str, str, str], ...] = (
    ("Canonical reference", "CDS", "shared_reference", CANONICAL_COLOR),
    ("IG public", "IG", "public", IG_PUBLIC_COLOR),
    ("IG private", "IG", "private", IG_PRIVATE_COLOR),
    ("Unassigned", "unassigned", "none", UNEXPLAINED_COLOR),
)
# Coding-variant strata are hairlines among the confirmed peptides (13 of 41,834), so the flow
# panel counts and discloses them instead of drawing two ribbons that only crowd their labels.
OMITTED_ORIGIN_STRATA: tuple[tuple[str, str, str, str], ...] = (
    ("Variant public", "CDS_variant", "public", VARIANT_COLOR),
    ("Variant private", "CDS_variant", "private", PRIVATE_VARIANT_COLOR),
)


def _boolean_column(series: pd.Series, path: Path, column: str) -> pd.Series:
    values = series.astype(str).str.strip().str.lower()
    invalid = sorted(set(values) - {"true", "false"})
    if invalid:
        raise ValueError(f"{path} has non-boolean {column} values: {invalid}")
    return values.eq("true")


def _origin_counts(
    count_map: dict[tuple[str, str], int],
    strata: tuple[tuple[str, str, str, str], ...],
) -> tuple[tuple[str, int, str], ...]:
    return tuple((label, int(count_map.get((origin, sharing), 0)), color) for label, origin, sharing, color in strata)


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
    recognised_keys = {(origin, sharing) for _, origin, sharing, _ in recognised_strata}
    observed_keys = set(zip(classified["origin"], classified["sharing"], strict=True))
    unexpected = sorted(observed_keys - recognised_keys)
    if unexpected:
        raise ValueError(f"{origin_path} has unrecognised confirmed-origin strata: {unexpected}")
    count_map = classified.groupby(["origin", "sharing"]).size().to_dict()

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


def _percentage_callout_y(
    callouts: list[tuple[int, float]],
) -> dict[int, float]:
    """Assign sorted callouts to equally spaced, bounded vertical lanes."""
    if not callouts:
        return {}
    ordered = sorted(callouts, key=lambda item: (item[1], item[0]))
    if len(ordered) == 1:
        index, desired_y = ordered[0]
        return {index: float(np.clip(desired_y, -1.34, 1.34))}

    gap = min(0.44, 2.68 / (len(ordered) - 1))
    span = gap * (len(ordered) - 1)
    desired_centre = float(np.mean([desired_y for _, desired_y in ordered]))
    centre = float(np.clip(desired_centre, -1.34 + span / 2, 1.34 - span / 2))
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


def draw_percentage_pie(
    ax: Axes,
    segments: list[tuple[str, int, str]],
    centre_label: str,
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
    """
    segments, total = _percentage_segments(segments)
    radius = 0.745
    pie_result = ax.pie(
        [count for _, count, _ in segments],
        colors=[color for _, _, color in segments],
        startangle=90,
        counterclock=False,
        radius=radius,
        center=(0, 0),
        wedgeprops={"width": 0.30, "edgecolor": "white", "linewidth": LINE_LARGE},
    )
    wedges = pie_result[0]
    _draw_percentage_callouts(ax, wedges, segments, total, radius)
    ax.text(
        0,
        0,
        f"{total:,}\n{centre_label}",
        ha="center",
        va="center",
        fontsize=FONT_MEDIUM,
        fontweight="bold",
        color=TEXT_COLOR,
        linespacing=1.35,
    )
    ax.set_xlim(-2.40, 2.40)
    ax.set_ylim(-1.62, 1.62)
    ax.set_aspect("equal")
    ax.axis("off")


def _render_percentage_pie(
    segments: list[tuple[str, int, str]],
    centre_label: str,
    output: Path,
    figsize: tuple[str, str],
) -> None:
    fig, axm = create_figure(figsize=figsize, subplots_kwargs={"constrained_layout": False})
    ax = axm.next()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    draw_percentage_pie(ax, segments, centre_label)
    save_panel(fig, output.parent, output.name)


@app.command("origin-strata-pie")
def render_origin_strata_pie(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data root."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render percentages for the flat Sankey strata.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.
    out_dir : Path
        Panel output directory.
    """
    strata, unexplained = load_division(data_root / "cohort_division.tsv")
    segments = [*strata, ("Unexplained", unexplained, UNEXPLAINED_COLOR)]
    _render_percentage_pie(segments, "accepted\npeptides", out_dir / "plasma_origin_strata_pie", ("0.4", "0.25"))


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
