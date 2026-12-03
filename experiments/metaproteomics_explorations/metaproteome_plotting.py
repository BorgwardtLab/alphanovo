"""Draw Figure 5 from pooled search results, held-out yields and peptide assignments.

The first row compares reference peptide reproducibility with AlphaNovo yield in held-out
injections, then shows pooled search yield and replicate design. The second row shows genus
composition, taxonomic resolution and food-associated peptides. The layout measures the ticks,
labels and titles before placing each row.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import same_color
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.patches import Arc, Ellipse, FancyBboxPatch, Patch, Polygon, Rectangle
from matplotlib.text import Annotation
from matplotlib.ticker import MaxNLocator, MultipleLocator, StrMethodFormatter

from alphanovo.utils.figures import layout
from alphanovo.utils.figures.colors import BLUE, INK, LIGHT_GREY, MUTED
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import draw_violins
from alphanovo.utils.figures.units import MM_PER_INCH, PT_PER_INCH
from experiments.metaproteomics_explorations.metaproteome_composition import COHORT_GROUPS
from experiments.metaproteomics_explorations.metaproteome_search_results import POOLED_SEARCHES
from experiments.metaproteomics_explorations.ncbi_taxonomy import TAXONOMY_RANKS

TEXT_PT = plot_settings.font_sizes["medium"]
LW = plot_settings.linewidths
COMPACT = plot_settings.legend["compact"]
TICK_OFFSET_PT = plot_settings.ticks["major"]["size"] + plot_settings.ticks["major"]["pad"]
BAR_HEIGHT = 0.6
FOOD_DISPLAY_LIMIT = 12
YIELD_SOURCES = (("reference", MUTED), ("AlphaNovo", BLUE))
YIELD_SEARCHES = ("reference-only", "expanded")
YIELD_CATEGORIES = {"psm": ("reference", "appended"), "peptides": ("reference", "appended_only")}
YIELD_SCALES = {
    "psm": (1e6, "M", "million PSMs", "PSMs"),
    "peptides": (1e3, "k", "thousand unique peptides", "unique peptides"),
}
SCHEMATIC_STAGES = ("donor", "stool", "digest", "LC-MS/MS")
SCHEMATIC_BRANCH = {"Technical replicates": 3, "Workflow replicates": 2, "Intra-individual": 1, "Inter-individual": 0}
SCHEMATIC_VARIANT_ALPHA = 0.1
SCHEMATIC_SEARCH_ALPHA = 0.25
COMPOSITION_TICKS = {
    "Technical replicates": "tech.",
    "Workflow replicates": "workflow",
    "Intra-individual": "intra",
    "Inter-individual": "inter",
}


def rank_assignments(lca: pd.DataFrame) -> pd.DataFrame:
    """Count peptides with an explicit assignment at each named rank, from domain to species.

    Parameters
    ----------
    lca : pandas.DataFrame
        One row per I/L-normalized peptide with one lineage column per rank.

    Returns
    -------
    pandas.DataFrame
        ``rank`` and ``resolved`` peptide counts; ranks overlap and ancestors are not inferred.
    """
    unique_lca = lca.drop_duplicates("norm")
    return pd.DataFrame(
        {
            "rank": TAXONOMY_RANKS,
            "resolved": [int(unique_lca[rank].notna().sum()) for rank in TAXONOMY_RANKS],
        }
    )


def _draw_yield(ax: Axes, rows: dict, key: str) -> list[tuple[Rectangle, Annotation]]:
    """Stack each search's PSMs or unique peptides by source and mark the expanded search's change.

    Returns each drawn segment with its label, for :func:`_fit_yield` to place.
    """
    unit, suffix, xlabel, ylabel = YIELD_SCALES[key]
    labelled = []
    for y, search in zip((1, 0), POOLED_SEARCHES, strict=True):
        left = 0.0
        for category, (_, color) in zip(YIELD_CATEGORIES[key], YIELD_SOURCES, strict=True):
            value = rows[search][category] / unit
            if not value:
                continue
            (bar,) = ax.barh(y, value, left=left, height=BAR_HEIGHT, color=color)
            label = ax.annotate(
                f"{value:.2f}{suffix}", (left + value / 2, y), xytext=(0, 0), textcoords="offset points", va="center"
            )
            labelled.append((bar, label))
            left += value
    before, after = (sum(rows[search][category] for category in YIELD_CATEGORIES[key]) for search in POOLED_SEARCHES)
    change = "undefined" if before == 0 else f"{100 * (after / before - 1):+.1f}%"
    ax.annotate(change, (after / unit, 0), xytext=(layout.BAR_LABEL_PAD_PT, 0), textcoords="offset points", va="center")
    longest = max(before, after) / unit
    ax.set_xticks([tick for tick in MaxNLocator(3).tick_values(0, longest) if tick <= longest])
    ax.set_yticks([1, 0], list(YIELD_SEARCHES))
    ax.set_ylim(-0.5, 1.5)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    return labelled


def _fit_yield(ax: Axes, labelled: list[tuple[Rectangle, Annotation]]) -> None:
    """Place segment labels inside their bars, moving a bar's last label past the bar end if it does not fit.

    A moved label takes its segment's colour and precedes the change label of its row. The x axis widens
    to hold every row's labels after the bar end. A label that fits neither inside nor after its bar
    raises ``ValueError``.
    """
    renderer = ax.figure.canvas.get_renderer()
    px_per_pt = ax.figure.dpi / PT_PER_INCH
    padding = layout.BAR_LABEL_PAD_PT * px_per_pt
    change = next(text for text in ax.texts if text not in {label for _, label in labelled})
    row_ends: dict[float, float] = {}
    for bar, label in labelled:
        row = label.xy[1]
        row_ends[row] = max(row_ends.get(row, 0.0), bar.get_x() + bar.get_width())
        label.xy = (bar.get_x() + bar.get_width() / 2, row)
        label.xyann = (0, 0)
        label.set(ha="center", color="white" if same_color(bar.get_facecolor(), BLUE) else INK)
    outside: dict[float, Annotation] = {}
    while True:
        limit = 0.0
        for row, end in row_ends.items():
            after = [text for text in (outside.get(row), change if change.xy[1] == row else None) if text is not None]
            offset = padding
            for text in after:
                text.xyann = (offset / px_per_pt, 0)
                offset += text.get_window_extent(renderer).width + padding
            limit = max(limit, end / (1 - offset / ax.bbox.width))
        ax.set_xlim(0, limit)
        crowded = [
            (bar, label)
            for bar, label in labelled
            if label not in outside.values()
            and label.get_window_extent(renderer).width + 2 * padding > bar.get_window_extent(renderer).width
        ]
        if not crowded:
            return
        for bar, label in crowded:
            row = label.xy[1]
            if row in outside or bar.get_x() + bar.get_width() < row_ends[row]:
                raise ValueError(f"Search-yield label {label.get_text()} does not fit its bar")
            label.xy = (row_ends[row], row)
            label.set(ha="left", color=bar.get_facecolor())
            outside[row] = label


def key(ax: Axes, entries: Sequence[tuple[str, str]], ncols: int | None = None) -> Legend:
    """Key bar series inside the top of an axes, one legend gap right of its y axis.

    Parameters
    ----------
    ax : Axes
        Bar chart to key.
    entries : sequence of tuple of (str, str)
        Label and colour of each series.
    ncols : int, optional
        Entries per row; all entries share one row by default.

    Returns
    -------
    Legend
        The key, anchored at the upper left of the axes.
    """
    handles = [Patch(facecolor=color, label=label) for label, color in entries]
    return ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0, 1),
        bbox_transform=layout.key_transform(ax),
        ncols=len(handles) if ncols is None else ncols,
        **COMPACT,
    )


def reserve_key(ax: Axes, key: Legend, rows: int) -> None:
    """Raise the top of a chart of ``rows`` unit-pitch bars so its key sits above the bars inside the axes.

    Parameters
    ----------
    ax : Axes
        Placed bar chart whose rows sit at 0 to ``rows - 1``.
    key : Legend
        Key anchored to the top of the axes.
    rows : int
        Number of bar rows.
    """
    renderer = ax.figure.canvas.get_renderer()
    reserved = key.get_window_extent(renderer).height + layout.LEGEND_GAP_PT * ax.figure.dpi / PT_PER_INCH
    ax.set_ylim(-0.5, -0.5 + rows * ax.bbox.height / (ax.bbox.height - reserved))


def _line_height_pt(fig: plt.Figure) -> float:
    """Height of one line of standard text, from its top to the bottom of its descenders."""
    _, height, _ = fig.canvas.get_renderer().get_text_width_height_descent(
        "lp", FontProperties(size=TEXT_PT), ismath=False
    )
    return height * PT_PER_INCH / fig.dpi


def labelled_bar_pitch_pt(fig: plt.Figure) -> float:
    """Return the row pitch of horizontal bars thick enough to hold one padded line of label text.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure whose renderer measures the standard text line.

    Returns
    -------
    float
        Points from one bar row to the next, at ``BAR_HEIGHT`` of the pitch per bar.
    """
    return (_line_height_pt(fig) + 2 * layout.BAR_LABEL_PAD_PT) / BAR_HEIGHT


def _fold_headers(folds: dict[str, list[int]]) -> list[str]:
    return [f"{fold} ({', '.join(map(str, injections))})" for fold, injections in folds.items()]


def _fold_header_pt(fig: plt.Figure, folds: dict[str, list[int]]) -> float:
    """Height of the tallest fold column header."""
    renderer = fig.canvas.get_renderer()
    probes = [fig.text(0, 0, header, fontsize=TEXT_PT) for header in _fold_headers(folds)]
    height = max(probe.get_window_extent(renderer).height for probe in probes)
    for probe in probes:
        probe.remove()
    return height * PT_PER_INCH / fig.dpi


def draw_fold_grid(ax: Axes, width: float, height: float, title: str, folds: dict[str, list[int]]) -> None:
    """Mark, for each fold, the injections it discovers candidates on and the held-out injections it searches.

    Columns name the four technical injections that each fold holds out. The axes spans its box in
    points with y running down, so cells and text share one scale.

    Parameters
    ----------
    ax : Axes
        Axes cleared and redrawn at every placement.
    width, height : float
        Box size in points.
    title : str
        Panel title, set again after clearing.
    folds : dict of str to list of int
        Held-out injection numbers of each fold.
    """
    ax.clear()
    ax.set_axis_off()
    ax.set(xlim=(0, width), ylim=(height, 0))
    cell_width = width / len(folds)
    for column, header in enumerate(_fold_headers(folds)):
        ax.text((column + 0.5) * cell_width, 0, header, ha="center", va="top")
    top = _fold_header_pt(ax.figure, folds) + layout.LEGEND_GAP_PT
    cell_height = (height - top) / len(folds)
    for row, fold in enumerate(folds):
        y = top + row * cell_height
        ax.text(-TICK_OFFSET_PT, y + cell_height / 2, f"fold {fold}", ha="right", va="center")
        for column in range(len(folds)):
            held_out = row == column
            ax.add_patch(
                Rectangle(
                    (column * cell_width, y),
                    cell_width,
                    cell_height,
                    facecolor=(*plt.matplotlib.colors.to_rgb(BLUE), SCHEMATIC_SEARCH_ALPHA) if held_out else "white",
                    edgecolor=INK,
                    linewidth=LW["small"],
                    clip_on=False,
                )
            )
            label = "searched" if held_out else "discovery"
            ax.text((column + 0.5) * cell_width, y + cell_height / 2, label, ha="center", va="center")
    ax.set_title(title)


def _draw_heldout(ax: Axes, yields: dict) -> None:
    """Pair reference peptide reproducibility and AlphaNovo yield within each held-out fold."""
    rows = sorted(yields["per_fold"], key=lambda row: row["fold"])
    reference = {row["fold"]: row["reproducibility_percent"] for row in yields["reference_per_fold"]}
    centres = 2 * np.arange(len(rows))[::-1] + 0.5
    # Halve the usual gap between bars within a fold.
    offset = (1 + BAR_HEIGHT) / 4
    for centre, row in zip(centres, rows, strict=True):
        for y, value, color in (
            (centre + offset, reference[row["fold"]], MUTED),
            (centre - offset, row["yield_percent"], BLUE),
        ):
            bars = ax.barh(y, value or 0, height=BAR_HEIGHT, color=color)
            label = "undefined" if value is None else f"{value:.1f}%"
            ax.bar_label(bars, labels=[label], padding=layout.BAR_LABEL_PAD_PT, color=INK)
    ax.set_yticks(centres, [f"fold {row['fold']}" for row in rows])
    ax.set_ylim(-0.5, 2 * len(rows) - 0.5)
    ax.set_xlabel("% of held-out unique peptides")


def _icon_donor(ax: Axes, x: float, y: float, r: float) -> None:
    """Head over shoulders: the person a stool sample came from."""
    ax.add_patch(Ellipse((x, y + 0.55 * r), 0.8 * r, 0.8 * r, facecolor="white", edgecolor=INK, linewidth=LW["medium"]))
    ax.add_patch(
        Arc((x, y - 0.75 * r), 1.9 * r, 1.4 * r, theta1=25.0, theta2=155.0, edgecolor=INK, linewidth=LW["medium"])
    )


def _icon_stool(ax: Axes, x: float, y: float, r: float) -> None:
    """A stool sample, drawn as the blob this literature has settled on."""
    ax.add_patch(Ellipse((x, y), 1.9 * r, 1.0 * r, facecolor=LIGHT_GREY, edgecolor=INK, linewidth=LW["medium"]))


def _icon_tube(ax: Axes, x: float, y: float, r: float) -> None:
    """A microcentrifuge tube: one independent extraction and digestion."""
    half, lid, top, taper, tip = (0.34 * r, y + 0.95 * r, y + 0.72 * r, y - 0.15 * r, y - 0.95 * r)
    ax.add_patch(
        Polygon(
            [(x - half, top), (x + half, top), (x + half, taper), (x, tip), (x - half, taper)],
            closed=True,
            facecolor="white",
            edgecolor=INK,
            linewidth=LW["medium"],
        )
    )
    for xs, ys in (
        ([x - 1.25 * half, x + 1.25 * half], [lid, lid]),
        ([x - half] * 2, [top, lid]),
        ([x + half] * 2, [top, lid]),
    ):
        ax.plot(xs, ys, color=INK, linewidth=LW["medium"])


def _icon_spectrum(ax: Axes, x: float, y: float, r: float) -> None:
    """A stick spectrum: one LC-MS/MS acquisition."""
    heights = (0.55, 1.3, 0.35, 0.95, 0.5)
    base = y - 0.75 * r
    for offset, height in zip(np.linspace(-0.7 * r, 0.7 * r, len(heights)), heights, strict=True):
        ax.plot([x + offset] * 2, [base, base + height * r], color=INK, linewidth=LW["medium"], solid_capstyle="butt")
    ax.plot([x - r, x + r], [base, base], color=INK, linewidth=LW["medium"])


SCHEMATIC_ICONS = (_icon_donor, _icon_stool, _icon_tube, _icon_spectrum)


def _draw_replicates(ax: Axes, width: float, height: float) -> None:
    """Show the four replicate hierarchies as branching diagrams, one row each.

    The axes spans its box in points with y running up, so icons, bands and text share one scale.
    """
    ax.clear()
    ax.set_axis_off()
    ax.set(xlim=(0, width), ylim=(0, height))
    renderer = ax.figure.canvas.get_renderer()
    first = layout.text_width(SCHEMATIC_STAGES[0], TEXT_PT) / 2
    last = width - layout.text_width(SCHEMATIC_STAGES[-1], TEXT_PT) / 2
    positions = np.linspace(first, last, len(SCHEMATIC_STAGES))
    headers = [
        ax.text(x, height, name, ha="center", va="top") for x, name in zip(positions, SCHEMATIC_STAGES, strict=True)
    ]
    header = max(text.get_window_extent(renderer).height for text in headers) * PT_PER_INCH / ax.figure.dpi
    pitch = (height - header) / len(COHORT_GROUPS)
    radius = (pitch - layout.LEGEND_GAP_PT) / (2 * (1.8 + 1 + 0.33))
    branch_offset, pad, clearance = 1.8 * radius, 0.33 * radius, 0.27 * radius
    for row, (_, label) in enumerate(COHORT_GROUPS):
        centre = height - header - row * pitch - (pitch + layout.LEGEND_GAP_PT) / 2
        ax.text(-TICK_OFFSET_PT, centre, label.lower(), ha="right", va="center")
        branch = SCHEMATIC_BRANCH[label]
        ax.add_patch(
            FancyBboxPatch(
                (positions[branch] - radius - pad, centre - branch_offset - radius - pad),
                positions[-1] - positions[branch] + 2 * (radius + pad),
                2 * (branch_offset + radius + pad),
                boxstyle=f"round,pad=0,rounding_size={2 * pad}",
                facecolor=BLUE,
                edgecolor="none",
                alpha=SCHEMATIC_VARIANT_ALPHA,
                zorder=0,
            )
        )
        for stage, (x, icon) in enumerate(zip(positions, SCHEMATIC_ICONS, strict=True)):
            offsets = (0.0,) if stage < branch else (-branch_offset, branch_offset)
            if stage:
                previous = (0.0,) if stage - 1 < branch else (-branch_offset, branch_offset)
                for start in previous:
                    for end in offsets:
                        if len(previous) > 1 and start != end:
                            continue
                        ax.plot(
                            [positions[stage - 1] + radius + clearance, x - radius - clearance],
                            [centre + start, centre + end],
                            color=BLUE if stage >= branch else MUTED,
                            linewidth=LW["small"],
                            zorder=1,
                        )
            for offset in offsets:
                icon(ax, x, centre + offset, radius)
    ax.set_title("replicate design")


def _draw_composition(ax: Axes, pairs: pd.DataFrame) -> None:
    """Draw within-series genus composition distances as violins, pairs and boxes."""
    order = [label for _, label in COHORT_GROUPS]
    groups = {group: pairs.loc[pairs["group"].eq(group), "braycurtis"].to_numpy() for group in order}
    draw_violins(ax, groups, [BLUE] * len(order), swarm=True)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    ax.set_xticks(range(len(order)), [COMPOSITION_TICKS[group] for group in order])
    ax.set(xlabel="", ylabel="Bray\u2013Curtis distance")
    ax.set_title("genus PSM composition")


def share(count: float, denominator: float) -> str:
    """Format ``count`` as a percentage of ``denominator``, with two significant digits below 0.1%.

    Parameters
    ----------
    count, denominator : float
        Part and whole.

    Returns
    -------
    str
        The percentage with its sign.
    """
    percent = 100 * count / denominator
    return f"{percent:.1f}%" if percent == 0 or percent >= 0.1 else f"{percent:.2g}%"


def labelled_bars(
    ax: Axes, values: Sequence[float], labels: Sequence[str], ticks: Sequence[str], offset: float = 0.0, **bars: object
) -> None:
    """Draw one horizontal bar per row from the top down, label each at its end and name each row.

    Parameters
    ----------
    ax : Axes
        Chart to draw on.
    values, labels, ticks : sequence
        Bar length, end label and row name of each row, top row first.
    offset : float, optional
        Shift of the bars from their row centres, for series drawn side by side.
    **bars
        Bar properties replacing the default ``BAR_HEIGHT`` and blue fill.
    """
    positions = np.arange(len(values))[::-1]
    drawn = ax.barh(positions + offset, values, **({"height": BAR_HEIGHT, "color": BLUE} | bars))
    ax.bar_label(drawn, labels=labels, padding=layout.BAR_LABEL_PAD_PT)
    ax.set_yticks(positions, ticks)
    ax.set_ylim(-0.5, len(values) - 0.5)


def _draw_resolution(ax: Axes, ranks: pd.DataFrame, denominator: int) -> None:
    """Bar the share of peptides with UniRef hits that each named rank resolves."""
    resolved = ranks["resolved"].to_numpy()
    labels = [share(count, denominator) for count in resolved]
    labelled_bars(ax, 100 * resolved / denominator, labels, ranks["rank"])
    ax.set_xlabel("% of peptides with UniRef hits")
    ax.xaxis.set_major_locator(MultipleLocator(50))
    ax.set_title("taxonomic resolution")


def _draw_foods(ax: Axes, foods: list[dict]) -> None:
    """Bar the reviewed named food species with the most appended peptides."""
    selected = sorted(foods, key=lambda row: (-row["appended_peptides"], row["food_name"]))[:FOOD_DISPLAY_LIMIT]
    counts = [row["appended_peptides"] for row in selected]
    labelled_bars(ax, counts, [f"{count:,.0f}" for count in counts], [row["food_name"] for row in selected])
    ax.set_xlabel("peptides")
    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title("food-associated AlphaNovo hits")


def _layout(
    fig: plt.Figure, axes: dict[str, Axes], settings: dict, key: Legend, folds: dict[str, list[int]]
) -> tuple[dict[str, tuple[float, float, float, float]], dict[str, float]]:
    """Boxes of every axes and the left edge of each panel letter, in page points.

    Both rows span the same height including titles, ticks and axis labels. The first
    must fit the fold grid and labelled bars, the second one tick label per food bar.
    """
    # Agg rounds the canvas down to whole pixels. Leave room for glyphs at its edges.
    pixel_pt = PT_PER_INCH / fig.dpi
    width_px, height_px = fig.canvas.get_width_height()
    page_w, page_h = (width_px - 2) * pixel_pt, (height_px - 2) * pixel_pt
    dec = {name: layout.decorations_pt(ax) for name, ax in axes.items()}
    left_dec, top_dec, right_dec, bottom_dec = ({name: values[i] for name, values in dec.items()} for i in range(4))
    lead = layout.letter_lead(fig)
    gap, stack_gap = settings["column_gap_pt"], settings["stack_gap_pt"]
    tick_pitch = _line_height_pt(fig) + layout.BAR_LABEL_PAD_PT

    def most(values: dict, names: str) -> float:
        return max(values[name] for name in names.split())

    def cell(names: str) -> tuple[float, float, None, float]:
        return most(left_dec, names), most(right_dec, names), None, 1.0

    boxes: dict[str, tuple[float, float, float, float]] = {}
    letters: dict[str, float] = {}
    top1 = lead + most(top_dec, "psm design replicates")
    row1 = layout.columns(page_w, gap, [cell("design heldout"), cell("psm peptides"), cell("replicates")])
    (letters["a"], held_left, held_width), (letters["b"], yield_left, yield_width), (letters["c"], *replicates) = row1
    reserved = (key.get_window_extent().height * PT_PER_INCH / fig.dpi) + layout.LEGEND_GAP_PT
    yield_between = bottom_dec["psm"] + stack_gap + top_dec["peptides"]
    design_h = _fold_header_pt(fig, folds) + layout.LEGEND_GAP_PT + len(folds) * tick_pitch
    heldout_between = bottom_dec["design"] + stack_gap + top_dec["heldout"]
    heldout_h = len(folds) * len(YIELD_SOURCES) * tick_pitch + reserved
    row_height = (page_h - layout.ROW_GAP_PT) / 2
    row1_h = row_height - top1 - most(bottom_dec, "peptides heldout replicates")
    required = max(
        4 * tick_pitch / BAR_HEIGHT + reserved + yield_between,
        design_h + heldout_between + heldout_h,
    )
    if row1_h < required:
        raise ValueError(f"Figure 5 has {row1_h:.1f} pt for the first row and its panels need {required:.1f} pt")
    peptides_h = (row1_h - yield_between - reserved) / 2
    boxes["psm"] = (yield_left, top1, yield_width, peptides_h + reserved)
    boxes["peptides"] = (yield_left, top1 + row1_h - peptides_h, yield_width, peptides_h)
    boxes["design"] = (held_left, top1, held_width, design_h)
    heldout_top = top1 + design_h + heldout_between
    boxes["heldout"] = (held_left, heldout_top, held_width, top1 + row1_h - heldout_top)
    boxes["replicates"] = (replicates[0], top1, replicates[1], row1_h)

    row2_names = ("composition", "resolution", "foods")
    top2 = row_height + layout.ROW_GAP_PT + lead + max(top_dec[name] for name in row2_names)
    row2_h = page_h - top2 - max(bottom_dec[name] for name in row2_names)
    foods_h = len(axes["foods"].patches) * tick_pitch
    if row2_h < foods_h:
        raise ValueError(f"Figure 5 has {row2_h:.1f} pt for the second row and the foods chart needs {foods_h:.1f} pt")
    row2 = layout.columns(page_w, gap, [cell(name) for name in row2_names])
    for letter, name, (edge, left, width) in zip("def", row2_names, row2, strict=True):
        letters[letter] = edge
        boxes[name] = (left, top2, width, row2_h)
    if any(min(width, height) <= 0 for _, _, width, height in boxes.values()):
        raise ValueError("Figure 5 panels do not fit the page")
    return (
        {name: (left + pixel_pt, top + pixel_pt, width, height) for name, (left, top, width, height) in boxes.items()},
        {letter: left + pixel_pt for letter, left in letters.items()},
    )


def render(  # noqa: PLR0913
    output: Path,
    endpoints: dict,
    yields: dict,
    folds: dict[str, list[int]],
    pairs: pd.DataFrame,
    ranks: pd.DataFrame,
    denominator: int,
    foods: list[dict],
    settings: dict,
) -> None:
    """Draw every panel, fit the rows to the measured decorations and save the lettered figure.

    Parameters
    ----------
    output : Path
        Directory receiving ``fig5.pdf`` and its 300 dpi ``fig5.png`` preview.
    endpoints, yields : dict
        Pooled PSM and unique-peptide counts per search and source, and per-fold reference
        reproducibility and AlphaNovo yield.
    folds : dict of str to list of int
        Held-out injection numbers of each fold.
    pairs : pandas.DataFrame
        Within-series acquisition pairs with ``group`` and ``braycurtis``.
    ranks : pandas.DataFrame
        Named-rank ``rank`` and ``resolved`` counts from :func:`rank_assignments`.
    denominator : int
        Peptides with completed UniRef100 hits, the denominator of every rank share.
    foods : list of dict
        Reviewed named food species with ``food_name`` and ``appended_peptides``.
    settings : dict
        Page size, column and stacking gaps, and letter rows.
    """
    fig = plt.figure(figsize=np.array(settings["size_mm"]) / MM_PER_INCH, dpi=plot_settings.export["dpi"])
    page_w, page_h = layout.page_size_pt(fig)
    names = ("design", "heldout", "psm", "peptides", "replicates", "composition", "resolution", "foods")
    axes = {name: fig.add_axes(layout.page_rect(fig, 0, 0, page_w / 2, page_h / 2)) for name in names}
    labelled = {
        name: _draw_yield(axes[name], endpoints[category], category)
        for name, category in (("psm", "psm"), ("peptides", "peptides"))
    }
    yield_key = key(axes["psm"], YIELD_SOURCES)
    axes["psm"].set_title("search yield")
    _draw_heldout(axes["heldout"], yields)
    heldout_key = key(axes["heldout"], YIELD_SOURCES)
    _draw_composition(axes["composition"], pairs)
    _draw_resolution(axes["resolution"], ranks, denominator)
    _draw_foods(axes["foods"], foods)
    fold_title = "recovery with discovery injections"
    for name, title in (("design", fold_title), ("replicates", "replicate design")):
        axes[name].set_axis_off()
        axes[name].set_title(title)

    def place() -> list[float]:
        boxes, _ = _layout(fig, axes, settings, yield_key, folds)
        coordinates = layout.place_axes(fig, axes, boxes)
        draw_fold_grid(axes["design"], *boxes["design"][2:], fold_title, folds)
        _draw_replicates(axes["replicates"], *boxes["replicates"][2:])
        for name in ("psm", "peptides"):
            _fit_yield(axes[name], labelled[name])
        reserve_key(axes["psm"], yield_key, 2)
        reserve_key(axes["heldout"], heldout_key, len(folds) * len(YIELD_SOURCES))
        for name in ("heldout", "resolution", "foods"):
            layout.fit_bar_labels(axes[name])
        axes["heldout"].set_xticks([0, 50, 100])
        return coordinates

    layout.settle_layout(fig, place)
    _, letters = _layout(fig, axes, settings, yield_key, folds)
    layout.write_panel_letters(fig, axes, letters, settings["letter_rows"])
    layout.save_artwork(fig, output / "fig5.pdf")
    plt.close(fig)
