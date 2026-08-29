"""Render the plasma cohort's AlphaNovo peptide-flow panel.

Every cohort-unique, I/L-collapsed sequence AlphaNovo called from DDA is followed through two
gates: whether the canonical FASTA screen let it into a donor's extended search database, and
whether either paired DIA run confirmed it at ``Q.Value <= 0.01``. Confirmed sequences are then
split by the origin assigned to them. The panel is the four-column view of that flow -- all
AlphaNovo peptides -> appended versus not -> confirmed versus not -> the confirmed origins of
:data:`ALPHANOVO_ORIGIN_STRATA` -- read from ``peptide_confirmations.tsv`` and
``personal_origins/peptide_origins.tsv``.

The flow is a Sankey, so it draws with the ribbons, nodes and thickness clamp of
:mod:`experiments.plasma.panels.plasma_sankey`.

Typer collapses an app holding a single command, so this module is invoked without a subcommand
name:

    uv run python -m experiments.plasma.panels.plasma_origin_flow --help
"""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.panels.figure import create_figure
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    CANONICAL_COLOR,
    CONFIRMED_COLOR,
    DEFAULT_OUT_DIR,
    IG_PRIVATE_COLOR,
    IG_PUBLIC_COLOR,
    MUTED_TEXT_COLOR,
    TEXT_COLOR,
    UNASSIGNED_COLOR,
    UNCONFIRMED_COLOR,
    VARIANT_COLOR,
)
from experiments.plasma.panels.plasma_panel_data import DEFAULT_DATA_ROOT
from experiments.plasma.panels.plasma_sankey import MIN_THICKNESS, _centres, node, ribbon
from experiments.plasma.plasma_config import PERSONAL_ORIGINS_DIRECTORY

mpl.use("Agg")

app = typer.Typer(add_completion=False)


FONT_SMALL = plot_settings.font_sizes["small"]
FONT_MEDIUM = plot_settings.font_sizes["medium"]


@dataclass(frozen=True)
class AlphaNovoFlow:
    """Cohort-unique peptide counts through reference screening and DIA confirmation."""

    appended_confirmed: int
    appended_unconfirmed: int
    not_appended_confirmed: int
    not_appended_unconfirmed: int
    origins: tuple[tuple[str, int, str], ...]
    omitted_origins: tuple[tuple[str, int, str], ...] = ()
    # Confirmed peptides carrying an origin. The two gates differ: an origin is assigned to what
    # the combined search accepted at q <= 0.01, while a peptide is confirmed when a donor's Neat
    # or SPEC run accepted it at 1% run-level FDR, and the second set is the wider one. The origin
    # ribbons therefore divide this number, not `confirmed`.
    assigned: int = 0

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
    OriginStratum("Canonical reference", "CDS", ("shared_reference",), CANONICAL_COLOR),
    OriginStratum("IG public", "IG", ("public",), IG_PUBLIC_COLOR),
    OriginStratum("IG private", "IG", ("private",), IG_PRIVATE_COLOR),
    OriginStratum("Unassigned", "unassigned", ("none",), UNASSIGNED_COLOR),
)
# Coding-variant strata are hairlines among the confirmed peptides (13 of 41,834), so the flow
# panel counts and discloses them instead of drawing a ribbon that only crowds its label. Public
# and private are one row: the private half is two peptides cohort-wide, and splitting a
# disclosure that small only invites the reader to over-read it.
OMITTED_ORIGIN_STRATA: tuple[OriginStratum, ...] = (
    OriginStratum("CDS variant", "CDS_variant", ("public", "private"), VARIANT_COLOR),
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

    origin_path = data_root / PERSONAL_ORIGINS_DIRECTORY / "peptide_origins.tsv"
    origins = pd.read_csv(origin_path, sep="\t", usecols=["peptide", "origin", "sharing"])
    origins["peptide"] = origins["peptide"].astype(str).map(normalize_peptide_sequence)
    if origins["peptide"].duplicated().any():
        raise ValueError(f"{origin_path} has duplicate I/L-collapsed peptides")
    confirmed_peptides = set(states.index[states["confirmed"]])
    assigned_peptides = confirmed_peptides & set(origins["peptide"])
    classified = origins[origins["peptide"].isin(assigned_peptides)]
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
        assigned=len(assigned_peptides),
    )
    if sum(count for _, count, _ in flow.origins) + flow.omitted != flow.assigned:
        raise ValueError("confirmed AlphaNovo origin counts do not conserve the assigned peptide total")
    return flow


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
    raw_heights = [max(MIN_THICKNESS, source.height * count / flow.assigned) for _, count, _ in origins]
    factor = source.height / sum(raw_heights)
    heights = [height * factor for height in raw_heights]
    source_centres = _centres(heights, source.centre + source.height / 2)
    # The IG-private ribbon is thinner than its bold count, so labels need an explicit gap.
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


@app.command()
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


if __name__ == "__main__":
    app()
