"""Draw the standalone supplementary taxonomy wheel for the gut metaproteome.

Peptides with a resolved phylum are arranged as a tree of named and pooled phyla, genera and
species. Sectors are coloured by phylum, and the outer bars show the reference-only and appended
peptide counts of each leaf on one logarithmic scale. The square wheel fits beneath its title,
with the phylum and contribution keys in its upper corners.
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from alphapepttools.pl.colors import BaseColormaps
from matplotlib.axes import Axes
from matplotlib.legend import Legend
from matplotlib.patches import Patch

from alphanovo.utils.figures import layout
from alphanovo.utils.figures.colors import BLUE, MUTED, BasePalettes, tint
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.units import MM_PER_INCH, PT_PER_INCH, PT_PER_MM

LW = plot_settings.linewidths
COMPACT = plot_settings.legend["compact"]
TREE_RANKS = ["phylum", "genus", "species"]
TREE_CAPS = {"phylum": 5, "genus": 4, "species": 2}
TREE_MIN_PARENT_SHARE = 0.02
TREE_RING_RADII = {"root": 0.175, "phylum": 0.255, "genus": 0.46, "species": 0.615}
TREE_BAR_BASE = 0.635
TREE_BAR_SPAN = 0.115
TREE_BAR_WIDTH_FRACTION = 0.68
TREE_LABEL_RADIUS = 0.765
TREE_SECTOR_ALPHA = {"phylum": 0.34, "genus": 0.72, "species": 0.86}
TREE_LABEL_LIMIT = 0.985
TREE_LABEL_GAP_EM = 0.6
TREE_HUB_LINESPACING = 1.45
TREE_HUB_PAD_PT = 0.6 * PT_PER_MM
TREE_FIT_PASSES = 4
TREE_FIT_TOLERANCE = 0.002
TREE_FIT_FILL = 0.985
TREE_GAP_DEGREES = 22.0
TREE_RANK_LABEL_DEGREES = 90.0
TREE_RIM_FONT_PT = plot_settings.font_sizes["small"]
TREE_PHYLA_KEY_CORNER = "upper left"
TREE_CONTRIBUTION_KEY_CORNER = "upper right"
_QUALITATIVE_COLORS = BasePalettes.get("qualitative", n=9)
TREE_PHYLUM_COLORS = tuple(
    plt.matplotlib.colors.to_hex(color)
    for color in (
        _QUALITATIVE_COLORS[0],
        _QUALITATIVE_COLORS[1],
        BaseColormaps.get("BuPu_r")(0.45),
        _QUALITATIVE_COLORS[3],
        _QUALITATIVE_COLORS[6],
    )
)
TREE_GENUS_TINT_FRACTIONS = (0.0, 0.16, 0.32, 0.48, 0.64)
TREE_POOL_PLURALS = {"phylum": "phyla", "genus": "genera", "species": "species"}
TREE_PARENT_RANK = {"phylum": "root", "genus": "phylum", "species": "genus"}


def _display_taxon(name: object) -> str:
    """Return a readable taxon name without database underscores."""
    return str(name).replace("_", " ")


@dataclass
class TaxonNode:
    """One displayed taxon in the radial containment hierarchy.

    Attributes
    ----------
    key, name, rank : str
        Unique path through the tree, display name and taxonomic rank (``root`` for the hub).
    n_peptides : int
        Distinct peptides contained in the taxon.
    phylum : str or None
        Name of the enclosing named phylum.
    pooled : bool
        Whether the node pools several unnamed siblings.
    n_catalogue, n_appended : int
        Peptides with a reference assignment and peptides assigned only to appended entries.
    children : list of TaxonNode
        Displayed child taxa.
    theta, theta_min, theta_max, radius : float
        Polar placement assigned by :func:`_place_tree`.
    """

    key: str
    name: str
    rank: str
    n_peptides: int
    phylum: str | None
    pooled: bool = False
    n_catalogue: int = 0
    n_appended: int = 0
    children: list["TaxonNode"] = field(default_factory=list)
    theta: float = 0.0
    theta_min: float = 0.0
    theta_max: float = 0.0
    radius: float = 0.0


def _walk_tree(node: TaxonNode) -> Iterator[TaxonNode]:
    """Yield ``node`` and every descendant, parents before children."""
    yield node
    for child in node.children:
        yield from _walk_tree(child)


def _tree_leaves(root: TaxonNode) -> list[TaxonNode]:
    """Return the childless nodes in depth-first order, which is the drawn slot order."""
    return [node for node in _walk_tree(root) if not node.children]


def _select_taxonomy_children(resolved: pd.DataFrame, rank: str, parent_count: int) -> tuple[list[int], list[int]]:
    """Name the largest children above the share floor and one viral child, and name a lone leftover child."""
    identity = f"{rank}_taxid"
    counts = resolved[identity].value_counts()
    floor = 0 if rank == "phylum" else TREE_MIN_PARENT_SHARE * parent_count
    selected = [int(taxid) for taxid, rows in counts.iloc[: TREE_CAPS[rank]].items() if rows >= floor]
    if len(counts) == len(selected) + 1:
        selected = [int(taxid) for taxid in counts.index]
    viral = set(resolved.loc[resolved["source_group"].eq("viral"), identity])
    if viral and not viral.intersection(selected):
        if len(selected) >= TREE_CAPS[rank]:
            selected.pop()
        selected.append(next(int(taxid) for taxid in counts.index if taxid in viral))
    remaining = [int(taxid) for taxid in counts.index if taxid not in selected]
    if len(remaining) == 1:
        selected.extend(remaining)
        remaining = []
    return (selected, remaining)


def build_taxonomy_tree(lca: pd.DataFrame) -> TaxonNode:
    """Contain distinct phylum-resolved peptides in named and pooled phyla, genera and species.

    Parameters
    ----------
    lca : pandas.DataFrame
        One row per I/L-normalized peptide with completed UniRef100 hits, its lineage and its
        reference-only and appended contributions.

    Returns
    -------
    TaxonNode
        The hub, holding every phylum-resolved peptide.
    """

    def node_for(frame: pd.DataFrame, key: str, name: str, rank: str, phylum: str | None) -> TaxonNode:
        return TaxonNode(
            key,
            name,
            rank,
            len(frame),
            phylum,
            n_catalogue=int(frame["catalogue"].sum()),
            n_appended=int(frame["appended_only"].sum()),
        )

    def add_children(parent: TaxonNode, frame: pd.DataFrame, level: int) -> None:
        rank = TREE_RANKS[level]
        identity = f"{rank}_taxid"
        resolved = frame.loc[frame[identity].notna() & frame[rank].notna()]
        selected, remaining = _select_taxonomy_children(resolved, rank, len(frame))
        for taxid in selected:
            subset = resolved.loc[resolved[identity].eq(taxid)]
            name = str(subset[rank].iloc[0])
            phylum = name if rank == "phylum" else parent.phylum
            child = node_for(subset, f"{parent.key}/{rank}:{taxid}", name, rank, phylum)
            parent.children.append(child)
            if level + 1 < len(TREE_RANKS):
                add_children(child, subset, level + 1)
        if remaining:
            subset = resolved.loc[resolved[identity].isin(remaining)]
            child = node_for(
                subset,
                f"{parent.key}/{rank}-pool",
                f"{len(remaining)} more {TREE_POOL_PLURALS[rank]}",
                rank,
                parent.phylum,
            )
            child.pooled = True
            parent.children.append(child)

    resolved = lca.loc[lca["phylum_taxid"].notna() & lca["phylum"].notna()]
    root = node_for(resolved, "hub", "Distinct peptides", "root", None)
    add_children(root, resolved, 0)
    return root


@dataclass(frozen=True)
class TreeGeometry:
    """Containment-band radii, bar track and label radius, all with rmax = 1.

    Attributes
    ----------
    rings : dict of str to float
        Outer radius of each rank's containment band.
    bar_base, bar_span : float
        Inner radius and full length of the contribution bars.
    label_radius : float
        Radius at which rim labels start.
    """

    rings: dict[str, float]
    bar_base: float
    bar_span: float
    label_radius: float


def _tree_geometry(scale: float) -> TreeGeometry:
    """Scale the nominal tree geometry so the rim labels end inside the axes."""
    return TreeGeometry(
        rings={rank: radius * scale for rank, radius in TREE_RING_RADII.items()},
        bar_base=TREE_BAR_BASE * scale,
        bar_span=TREE_BAR_SPAN * scale,
        label_radius=TREE_LABEL_RADIUS * scale,
    )


def _place_tree(root: TaxonNode, geometry: TreeGeometry) -> float:
    """Assign equal leaf slots, descendant angular bounds and rank radii."""
    leaves = _tree_leaves(root)
    slot_deg = (360.0 - TREE_GAP_DEGREES) / len(leaves)
    slot = np.deg2rad(slot_deg)
    first = 90.0 - TREE_GAP_DEGREES / 2.0
    for index, leaf in enumerate(leaves):
        leaf.theta = np.deg2rad(first - (index + 0.5) * slot_deg)
        leaf.theta_min = leaf.theta - slot / 2.0
        leaf.theta_max = leaf.theta + slot / 2.0

    def place(node: TaxonNode) -> None:
        node.radius = geometry.rings[node.rank]
        if node.children:
            for child in node.children:
                place(child)
            node.theta = float(np.mean([child.theta for child in node.children]))
            node.theta_min = min(child.theta_min for child in node.children)
            node.theta_max = max(child.theta_max for child in node.children)

    place(root)
    return slot


def _flipped(leaf: TaxonNode) -> bool:
    """Whether a rim label sits on the left half and is turned to read upright."""
    return 90 < np.rad2deg(leaf.theta) % 360 < 270


def _rim_pieces(leaf: TaxonNode) -> list[tuple[str, dict]]:
    """A rim label's name and reference-only and appended counts, outward from the rim.

    Each label reads name, reference-only count, appended count on the right half and in the
    reverse order on the left half, so the name always sits next to its bars.
    """
    name = (leaf.name, {"color": MUTED}) if leaf.pooled else (_species_row_label(leaf.name), {"style": "italic"})
    reference = (f"{leaf.n_catalogue:,}", {"color": MUTED})
    appended = (f"{leaf.n_appended:,}", {"color": BLUE})
    return [name, appended, reference] if _flipped(leaf) else [name, reference, appended]


def _rim_widths(ax: Axes, leaves: list[TaxonNode], size: float) -> tuple[dict[str, list[float]], float]:
    """Measure every rim label piece unrotated, in pixels, and the height of one label line."""
    renderer = ax.figure.canvas.get_renderer()
    probe = ax.text(0, 0, "", fontsize=size)
    widths = {}
    for leaf in leaves:
        widths[leaf.key] = []
        for text, properties in _rim_pieces(leaf):
            probe.set_text(text)
            probe.set_style(properties.get("style", "normal"))
            widths[leaf.key].append(probe.get_window_extent(renderer).width)
    height = probe.get_window_extent(renderer).height
    probe.remove()
    return widths, height


def _radius_pixels(ax: Axes) -> float:
    """Pixels of unit radius: half the shorter side of the axes box."""
    box = ax.get_window_extent(ax.figure.canvas.get_renderer())
    return min(box.width, box.height) / 2


def _tree_label_scale(ax: Axes, leaves: list[TaxonNode], lengths: dict[str, float], height: float) -> float:
    """Measure every rim label against the box edge it actually points at, and return the scale."""
    radius_pixels = _radius_pixels(ax)
    usable = TREE_LABEL_LIMIT * radius_pixels
    scale = math.inf
    for leaf in leaves:
        along = (abs(math.cos(leaf.theta)), abs(math.sin(leaf.theta)))
        for reach, across in (along, along[::-1]):
            if reach <= 0.0:
                continue
            room = (usable - across * height / 2.0) / reach - lengths[leaf.key]
            scale = min(scale, room / (TREE_LABEL_RADIUS * radius_pixels))
    assert scale > 0.0, (
        f"the widest rim label leaves no radius for the tree at {TREE_LABEL_LIMIT:.3f} of the box; shrink TREE_CAPS or give the panel more height"
    )
    return scale


def _tree_phylum_colors(root: TaxonNode) -> dict[str, str]:
    """Map each named phylum to its cool containment hue, in descending-count order."""
    named = [node.name for node in root.children if not node.pooled]
    return {phylum: TREE_PHYLUM_COLORS[index % len(TREE_PHYLUM_COLORS)] for index, phylum in enumerate(named)}


def _tree_node_colors(root: TaxonNode) -> dict[str, str]:
    """Give each named genus a stable tint of its phylum hue."""
    phylum_colors = _tree_phylum_colors(root)
    colors: dict[str, str] = {}
    for phylum in root.children:
        if phylum.pooled:
            continue
        colors[phylum.key] = phylum_colors[phylum.name]
        genera = sorted((node for node in phylum.children if not node.pooled), key=lambda node: node.name)
        for genus, fraction in zip(genera, TREE_GENUS_TINT_FRACTIONS[: len(genera)], strict=True):
            shade = tint(phylum_colors[phylum.name], fraction)
            colors[genus.key] = shade
            colors.update({species.key: shade for species in genus.children if not species.pooled})
    return colors


def _draw_taxonomy_sectors(
    ax: Axes, root: TaxonNode, geometry: TreeGeometry, color_of: Callable[[TaxonNode], str]
) -> None:
    """Draw one annular sector per displayed taxon, using descendant leaf-slot bounds."""
    for node in _walk_tree(root):
        if node.rank == "root":
            continue
        inner, outer = geometry.rings[TREE_PARENT_RANK[node.rank]], geometry.rings[node.rank]
        ax.bar(
            0.5 * (node.theta_min + node.theta_max),
            outer - inner,
            width=node.theta_max - node.theta_min,
            bottom=inner,
            align="center",
            color=color_of(node),
            alpha=TREE_SECTOR_ALPHA[node.rank],
            edgecolor="white",
            linewidth=LW["small"],
            zorder=1,
        )


def _draw_tree_bars(  # noqa: PLR0913 -- native polar geometry and contribution scales
    ax: Axes,
    leaves: list[TaxonNode],
    geometry: TreeGeometry,
    slot: float,
    color_of: Callable[[TaxonNode], str],
    max_rows: int,
) -> None:
    """Draw reference-only and appended AN+ counts side by side on one log1p scale."""
    for leaf in leaves:
        ax.plot(
            [leaf.theta, leaf.theta],
            [leaf.radius, geometry.bar_base],
            color=color_of(leaf),
            linewidth=LW["small"],
            linestyle=(0, (1, 2.5)),
            zorder=1,
        )
        width = slot * TREE_BAR_WIDTH_FRACTION / 2
        for offset, count, fill in ((-0.5, leaf.n_catalogue, MUTED), (0.5, leaf.n_appended, BLUE)):
            ax.bar(
                leaf.theta + offset * width,
                geometry.bar_span * np.log1p(count) / np.log1p(max_rows),
                width=width * 0.9,
                bottom=geometry.bar_base,
                color=fill,
                edgecolor="none",
                zorder=3,
            )


def _rim_gap(ax: Axes, size: float) -> float:
    """Space between the pieces of one rim label, in pixels."""
    return TREE_LABEL_GAP_EM * size * ax.figure.dpi / PT_PER_INCH


def _label_tree_leaves(
    ax: Axes, leaves: list[TaxonNode], geometry: TreeGeometry, size: float, widths: dict[str, list[float]]
) -> None:
    """Write each rim label as separately coloured pieces along its leaf's radius."""
    radius_pixels = _radius_pixels(ax)
    gap = _rim_gap(ax, size)
    for leaf in leaves:
        degrees = np.rad2deg(leaf.theta) % 360
        flipped = _flipped(leaf)
        radius = geometry.label_radius
        for (text, properties), width in zip(_rim_pieces(leaf), widths[leaf.key], strict=True):
            ax.text(
                leaf.theta,
                radius,
                text,
                rotation=degrees + 180 if flipped else degrees,
                rotation_mode="anchor",
                ha="right" if flipped else "left",
                va="center",
                fontsize=size,
                clip_on=False,
                **properties,
            )
            radius += (width + gap) / radius_pixels


def _annotate_tree_ranks(ax: Axes, geometry: TreeGeometry, size: float) -> None:
    """Name each rank boundary in the 12 o'clock wedge, which carries no sectors."""
    for rank in TREE_RANKS:
        ax.text(
            np.deg2rad(TREE_RANK_LABEL_DEGREES),
            geometry.rings[rank],
            rank,
            ha="center",
            va="center",
            fontsize=size,
            color=MUTED,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
            zorder=6,
        )


def _annotate_tree_hub(ax: Axes, geometry: TreeGeometry, text: str) -> None:
    """Write the hub count on a white disc that stays inside the phylum ring."""
    hub = ax.text(0, 0, text, ha="center", va="center", linespacing=TREE_HUB_LINESPACING, zorder=6)
    extent = hub.get_window_extent(ax.figure.canvas.get_renderer())
    pad = TREE_HUB_PAD_PT * ax.figure.dpi / PT_PER_INCH
    radius = max(geometry.rings["root"], (0.5 * math.hypot(extent.width, extent.height) + pad) / _radius_pixels(ax))
    if radius >= geometry.rings["phylum"]:
        raise ValueError("The hub text reaches the phylum ring; shorten it or give the tree more room")
    circle = np.linspace(0, 2 * np.pi, 361)
    ax.fill(circle, np.full_like(circle, radius), color="white", edgecolor="none", zorder=5)
    ax.plot(circle, np.full_like(circle, radius), color=MUTED, linewidth=LW["medium"], zorder=5)


def _tree_ink_headroom(ax: Axes) -> float:
    """How much the drawn tree could grow before its ink reaches its own axes box."""
    figure = ax.get_figure()
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    box, ink = (ax.get_window_extent(renderer), ax.get_tightbbox(renderer))
    centre_x, centre_y = (0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1))
    half_x = max(abs(ink.x0 - centre_x), abs(ink.x1 - centre_x))
    half_y = max(abs(ink.y0 - centre_y), abs(ink.y1 - centre_y))
    usable_x, usable_y = (0.5 * TREE_FIT_FILL * box.width, 0.5 * TREE_FIT_FILL * box.height)
    return min(usable_x / half_x, usable_y / half_y)


def clear_polar(ax: Axes) -> None:
    """Empty the polar axes, keeping no angle or radius ticks that would lift its title."""
    ax.clear()
    ax.set_rlim(0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()


def _draw_taxonomy_tree(ax: Axes, root: TaxonNode) -> None:
    """Draw radial taxonomic containment bands in a polar axes, sized to fill it."""
    size = TREE_RIM_FONT_PT
    leaves = _tree_leaves(root)
    colors = _tree_node_colors(root)
    max_rows = max(1, *(max(leaf.n_catalogue, leaf.n_appended) for leaf in leaves))

    def color_of(node: TaxonNode) -> str:
        return MUTED if node.pooled else colors[node.key]

    clear_polar(ax)
    _place_tree(root, _tree_geometry(1.0))
    widths, height = _rim_widths(ax, leaves, size)
    gap = _rim_gap(ax, size)
    lengths = {key: sum(pieces) + gap * (len(pieces) - 1) for key, pieces in widths.items()}
    scale = _tree_label_scale(ax, leaves, lengths, height)
    for _ in range(TREE_FIT_PASSES):
        clear_polar(ax)
        geometry = _tree_geometry(scale)
        slot = _place_tree(root, geometry)
        _draw_taxonomy_sectors(ax, root, geometry, color_of)
        _draw_tree_bars(ax, leaves, geometry, slot, color_of, max_rows)
        _label_tree_leaves(ax, leaves, geometry, size, widths)
        _annotate_tree_ranks(ax, geometry, size)
        _annotate_tree_hub(ax, geometry, f"phylum identified\n{root.n_peptides:,} peptides")
        headroom = _tree_ink_headroom(ax)
        if headroom <= 1.0 + TREE_FIT_TOLERANCE:
            break
        scale *= headroom


def draw_taxonomy(ax: Axes, root: TaxonNode) -> None:
    """Draw the wheel at its box size, then its phylum and contribution keys in the box corners."""
    _draw_taxonomy_tree(ax, root)
    colors = _tree_phylum_colors(root)
    phyla = [
        Patch(facecolor=colors[node.name], label=_display_taxon(node.name)) for node in root.children if not node.pooled
    ]
    contributions = [Patch(facecolor=MUTED, label="reference"), Patch(facecolor=BLUE, label="AlphaNovo")]
    for handles, title, corner in (
        (phyla, "phyla", TREE_PHYLA_KEY_CORNER),
        (contributions, None, TREE_CONTRIBUTION_KEY_CORNER),
    ):
        ax.add_artist(
            Legend(
                ax,
                handles,
                [handle.get_label() for handle in handles],
                title=title,
                alignment="left",
                loc=corner,
                bbox_to_anchor=(0, 0, 1, 1),
                bbox_transform=ax.transAxes,
                **COMPACT,
            )
        )
    ax.set_title("common NCBI taxonomy")


def _species_row_label(name: str) -> str:
    """Abbreviate a binomial to its genus initial, keeping pooled and single-word names whole."""
    if name[:1].isdigit():
        return name
    genus, _, epithet = name.partition(" ")
    if not epithet:
        return _display_taxon(name)
    initial = f"[{genus[1]}.]" if genus.startswith("[") else f"{genus[0]}."
    return f"{initial} {_display_taxon(epithet)}"


def render(output: Path, root: TaxonNode, settings: dict) -> None:
    """Render the taxonomy wheel and its keys on a single supplementary page.

    Parameters
    ----------
    output : Path
        Destination directory for the PDF and PNG preview.
    root : TaxonNode
        Phylum-resolved peptide tree from :func:`build_taxonomy_tree`.
    settings : dict
        Page size in millimetres under ``size_mm``.
    """
    output.mkdir(parents=True)
    fig = plt.figure(figsize=np.array(settings["size_mm"]) / MM_PER_INCH, dpi=plot_settings.export["dpi"])
    page_w, page_h = layout.page_size_pt(fig)
    ax = fig.add_axes([0, 0, 1, 1], projection="polar")
    clear_polar(ax)

    def place() -> list[float]:
        left, top, right, bottom = layout.decorations_pt(ax)
        width, height = page_w - left - right, page_h - top - bottom
        side = min(width, height)
        box = (left + (width - side) / 2, top + (height - side) / 2, side, side)
        coordinates = layout.place_axes(fig, {"taxonomy": ax}, {"taxonomy": box})
        draw_taxonomy(ax, root)
        return coordinates

    layout.settle_layout(fig, place)
    layout.save_artwork(fig, output / "figure5_taxonomy_wheel.pdf")
    plt.close(fig)
