"""Draw Figure 6 around noncanonical peptide discovery and HLA presentation.

The measured layout preserves the manuscript's panel positions and typography.
"""

import json
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator
from matplotlib.transforms import Bbox

from alphanovo.utils.figures.defaults import plot_settings
from experiments.dark_immunopeptidome import data, mpnst_dia, phase1_orfs
from experiments.dark_immunopeptidome.logo import draw_logo
from experiments.dark_immunopeptidome.shared.panel_style import (
    AXIS_LABEL_SIZE,
    BLUE,
    INK,
    MUTED,
    PANEL_LABEL_SIZE,
    SAMPLE_ID_SIZE,
    TEXT_SIZE,
    TICK_SIZE,
    TITLE_SIZE,
)

IFNG = "IFNγ"  # noqa: RUF001
RESIDUE_CLASS_COLORS = data.RESIDUE_CLASS_HEX


def population_tables(matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive counts and C-terminal responses for the two disjoint peptide populations.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.

    Returns
    -------
    tuple of pandas.DataFrame
        Counts per cell line and treatment, and C-terminal residue responses.
    """
    populations = {name: matrix["population"].eq(name) for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)}
    untreated_wells = [wells[0] for wells in mpnst_dia.CELL_LINE_WELLS.values()]
    treated_wells = [wells[1] for wells in mpnst_dia.CELL_LINE_WELLS.values()]
    counts = []
    for line, wells in mpnst_dia.CELL_LINE_WELLS.items():
        for condition, well in zip(("-", "+"), wells, strict=True):
            counts.append(
                {
                    "line": line,
                    "condition": condition,
                    **{name: int((matrix[well] & mask).sum()) for name, mask in populations.items()},
                }
            )
    responses = {}
    for name, mask in populations.items():
        frame = matrix.loc[mask]
        totals = (
            pd.DataFrame(
                {
                    "residue": frame["peptide"].str[-1],
                    "untreated": frame[untreated_wells].sum(axis=1),
                    "treated": frame[treated_wells].sum(axis=1),
                }
            )
            .groupby("residue")[["untreated", "treated"]]
            .sum()
        )
        fractions = totals / totals.sum()
        ratio = fractions.treated / fractions.untreated
        responses[name] = np.log2(ratio.where(np.isfinite(ratio) & ratio.gt(0)))
        if name == mpnst_dia.NONCANONICAL:
            sizes = totals.sum(axis=1)
    response = pd.DataFrame(responses).join(sizes.rename("detections")).dropna().reset_index()
    return pd.DataFrame(counts), response


def class_response(matrix: pd.DataFrame) -> pd.DataFrame:
    """Log2 change of the C-terminal residue-class fractions under interferon, per population.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.

    Returns
    -------
    pandas.DataFrame
        Indexed by residue class in ``data.RESIDUE_CLASSES`` order, with one log2 fold-change
        column per population and ``detections``, the noncanonical detections in the class.
    """
    untreated = [wells[0] for wells in mpnst_dia.CELL_LINE_WELLS.values()]
    treated = [wells[1] for wells in mpnst_dia.CELL_LINE_WELLS.values()]
    columns = {}
    for population in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL):
        frame = matrix[matrix["population"].eq(population)]
        totals = (
            pd.DataFrame(
                {
                    "class": frame["peptide"].str[-1].map(data.RESIDUE_CLASS_BY_RESIDUE),
                    "untreated": frame[untreated].sum(axis=1),
                    "treated": frame[treated].sum(axis=1),
                }
            )
            .groupby("class")[["untreated", "treated"]]
            .sum()
            .reindex(data.RESIDUE_CLASSES)
        )
        fractions = totals / totals.sum()
        columns[population] = np.log2(fractions["treated"] / fractions["untreated"])
        if population == mpnst_dia.NONCANONICAL:
            columns["detections"] = totals.sum(axis=1).astype(int)
    return pd.DataFrame(columns)


def annotate_phase1(matrix: pd.DataFrame, hits: pd.DataFrame) -> pd.DataFrame:
    """Move novel peptides that recover a GENCODE phase-1 ORF into that ORF's category.

    The phase-1 catalogue is a screened reference of panel b, so a peptide it explains is not
    novel; peptides the searched reference already annotated keep their category.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.
    hits : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.phase1_orfs.match_peptides` with the
        ``biotype`` column of the catalogue.

    Returns
    -------
    pandas.DataFrame
        ``matrix`` with the reassigned ``category`` column.
    """
    biotype = hits.drop_duplicates("peptide").set_index("peptide")["biotype"]
    category = biotype.map(mpnst_dia.PHASE1_CATEGORIES)
    if category.isna().any():
        raise ValueError(f"phase-1 biotypes without a panel category: {sorted(set(biotype[category.isna()]))}")
    novel = matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["category"].eq(mpnst_dia.NOVEL)
    reassigned = matrix["peptide"].map(category).where(novel)
    return matrix.assign(category=reassigned.fillna(matrix["category"]))


def annotate_variants(matrix: pd.DataFrame, detected: pd.DataFrame) -> pd.DataFrame:
    """Move novel peptides that a cell line's own genomic variant explains into the variant category.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.
    detected : pandas.DataFrame
        Shared ``inputs/detected_matches.csv``: peptide/line pairs with a detection
        and a matching single genomic variant in that cell line.

    Returns
    -------
    pandas.DataFrame
        ``matrix`` with the reassigned ``category`` column.
    """
    novel = matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["category"].eq(mpnst_dia.NOVEL)
    explained = novel & matrix["peptide"].isin(set(detected["peptide"]))
    return matrix.assign(category=matrix["category"].where(~explained, mpnst_dia.VARIANT))


MAPPED = "Genome/transcriptome-mapped"


def annotate_genome(matrix: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Separate exact I/L genomic or transcriptomic matches without filtering detections.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Frozen annotated DIA detections.
    targets : pandas.DataFrame
        Previously computed genome/transcriptome scan with union_min_depth.

    Returns
    -------
    pandas.DataFrame
        Identical detections, with exact genomic matches assigned their own category.
    """
    unknown = matrix.population.eq(mpnst_dia.NONCANONICAL) & matrix.category.eq(mpnst_dia.NOVEL)
    if set(matrix.loc[unknown, "peptide"]) != set(targets.peptide):
        raise ValueError("Genome scan population differs from the source-unassigned DIA population")
    exact = set(targets.loc[targets.union_min_depth.eq(0), "peptide"])
    return matrix.assign(category=matrix.category.where(~(unknown & matrix.peptide.isin(exact)), MAPPED))


def category_counts(matrix: pd.DataFrame) -> pd.DataFrame:
    """Noncanonical peptides per ORF category, in panel order, empty categories dropped.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.

    Returns
    -------
    pandas.DataFrame
        Columns ``category`` and ``count``.
    """
    noncanonical = matrix.loc[matrix["population"].eq(mpnst_dia.NONCANONICAL), "category"]
    order = (*mpnst_dia.CATEGORY_ORDER[:-1], MAPPED, mpnst_dia.NOVEL)
    unknown = set(noncanonical) - set(order)
    if unknown:
        raise ValueError(f"categories outside the panel order: {sorted(unknown)}")
    counts = noncanonical.value_counts().reindex(order, fill_value=0)
    counts = counts[counts > 0]
    return pd.DataFrame({"category": counts.index, "count": counts.to_numpy()})


def screen_overlap(screen: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    """Which screened peptides the re-searched noncanonical population reaches.

    Parameters
    ----------
    screen : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.data.library_screen`.
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.

    Returns
    -------
    pandas.DataFrame
        The screen with ``normalized`` and the booleans ``in_noncanonical`` (exact or
        mass-equivalent within the production substitution depth) and ``in_canonical``.
    """
    normalized = screen["peptide"].map(mpnst_dia.normalize_il)
    populations = {
        name: set(matrix.loc[matrix["population"].eq(name), "peptide"])
        for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)
    }
    reached = {
        name: mpnst_dia.predicted_up_to_mass_equivalence(set(normalized), peptides, mpnst_dia.MAX_SUBSTITUTIONS)
        for name, peptides in populations.items()
    }
    return screen.assign(
        normalized=normalized,
        in_noncanonical=normalized.isin(reached[mpnst_dia.NONCANONICAL]),
        in_canonical=normalized.isin(reached[mpnst_dia.CANONICAL]),
    )


MM = 25.4
SIZE = (180, 164)
SCHEMATIC_BOX = (1, 77, plot_settings.preset_sizes["0.725"], plot_settings.preset_sizes["0.725"] * 126 / 590)
EXAMPLE_PEPTIDE = "ILWPVEITL"
FLOW_LABELS = {"control": "control", "library": "+ library", "ILWPVEITL": EXAMPLE_PEPTIDE}

SMALL = TEXT_SIZE
LW = plot_settings.linewidths
TITLES = {
    "a": "noncanonical sources",
    "b": "phase-1 ORF recovery",
    "c": "MPNST HLA-I peptides",
    "d": f"C-terminal response to {IFNG}",
    "e": "RNA expression",
    "g": "pooled library",
    "h": "EpiScan response",
    "i": "screen replicates",
    "k": f"{EXAMPLE_PEPTIDE} pulsing",
}


def _axes(fig: Figure, box: tuple[float, float, float, float], *, boxed: bool = True) -> Axes:
    """Place plot axes in millimetres; quantitative panels keep all four spines."""
    x, y, w, h = box
    ax = fig.add_axes((x / SIZE[0], y / SIZE[1], w / SIZE[0], h / SIZE[1]))
    if not boxed:
        ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(LW["medium"])
    ax.tick_params(labelsize=TICK_SIZE, width=LW["medium"], length=2, pad=2.5)
    ax.xaxis.label.set_size(AXIS_LABEL_SIZE)
    ax.yaxis.label.set_size(AXIS_LABEL_SIZE)
    ax.xaxis.label.set_linespacing(1.3)
    ax.yaxis.label.set_linespacing(1.3)
    ax.xaxis.labelpad = 2
    ax.yaxis.labelpad = 2
    ax.grid(visible=False)
    return ax


def _title(ax: Axes, text: str) -> None:
    ax.set_title(text, fontsize=TITLE_SIZE, color=INK, pad=3)


def _flow(ax: Axes, panel: str, cytometry: dict) -> None:
    """Show every biological replicate with a local condition key."""
    curves = cytometry["histograms"]
    opacities = {1: 1.0, 2: 0.72, 3: 0.46}
    records = sorted(
        (r for r in cytometry["records"] if r["panel"] == panel),
        key=lambda r: (r["condition"] != "control", r["replicate"]),
    )
    for record in records:
        curve = curves[curves.sample_id.eq(record["sample_id"])]
        color = MUTED if record["condition"] == "control" else BLUE
        label = FLOW_LABELS[record["condition"]]
        centres = (curve.left + curve.right) / 2
        ax.fill_between(centres, curve.smoothed_height, color=color, alpha=0.12, linewidth=0)
        ax.plot(
            centres,
            curve.smoothed_height,
            color=color,
            linewidth=LW["large"],
            alpha=opacities[record["replicate"]],
            label=label,
        )
    spec = records[0]["transforms"]["FL10-A" if panel == "f" else "FL9-A"]
    for record in records:
        if record["transforms"]["FL10-A" if panel == "f" else "FL9-A"] != spec:
            raise ValueError("Replicates in one overlay must share a workspace transform")
    decades = np.arange(0, spec["decades"] + 1, 1 if panel == "f" else 2)
    powers = (decades + np.log10(spec["offset"])).astype(int)
    superscripts = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    ax.set_xticks(decades / spec["decades"], ["10" + str(p).translate(superscripts) for p in powers])
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.05),
        yticks=[0, 1],
        xlabel="anti-β2M-APC",
        ylabel="relative cell count",
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles=[handles[labels.index(label)] for label in dict.fromkeys(labels)],
        loc="upper left",
        frameon=False,
        fontsize=SMALL,
        handlelength=1,
        handletextpad=0.4,
        labelspacing=0.3,
        borderpad=0,
        borderaxespad=0.4,
    )


def _draw_contour(fig: Figure, cytometry: dict) -> Axes:
    """Place the recorded contour display inside the compact workflow."""
    display = cytometry["sorting_display"]
    x, y, width, _ = SCHEMATIC_BOX
    scale = width / 178
    height = 29 * scale
    ax = _axes(fig, (x + 142 * scale, y + 5 * scale, height, height))
    ax.set_box_aspect(1)
    outliers = display["outliers"]
    ax.scatter(outliers[:, 0], outliers[:, 1], s=0.12, color=MUTED, linewidths=0)
    ax.contour(
        display["x"], display["y"], display["density"].T, levels=display["levels"], colors=MUTED, linewidths=LW["small"]
    )
    ax.set_xticks(display["x_ticks"], display["tick_labels"])
    ax.set_yticks(display["y_ticks"], display["tick_labels"])
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="GFP-FITC", ylabel="anti-β2M-APC")
    compact_size = plot_settings.font_sizes["small"]
    ax.tick_params(labelsize=compact_size)
    ax.xaxis.label.set_size(compact_size)
    ax.yaxis.label.set_size(compact_size)
    _title(ax, "GFP⁺ cells")
    label_ceiling = 1.0
    label_gap = compact_size * MM / 72 * 1.35 / height
    for gate in display["gates"]:
        vertices = np.asarray(gate["vertices"])
        ax.plot(vertices[:, 0], vertices[:, 1], color=INK, linewidth=LW["medium"])
        centre = (vertices[:, 1].min() + vertices[:, 1].max()) / 2
        label_y = min(centre, label_ceiling)
        ax.annotate(
            gate["label"],
            xy=(vertices[:, 0].max(), centre),
            xytext=(1.06, label_y),
            textcoords="axes fraction",
            ha="left",
            va="center",
            fontsize=compact_size,
            annotation_clip=False,
            arrowprops={"arrowstyle": "-", "color": INK, "lw": LW["small"], "shrinkA": 1, "shrinkB": 0},
        )
        label_ceiling = label_y - label_gap
    return ax


def _rings(ax: Axes, x: pd.Series, y: pd.Series) -> PathCollection:
    """Ring named peptides without changing the screen's binder colouring."""
    return ax.scatter(x, y, s=8, facecolors="none", edgecolors=INK, linewidths=LW["small"], zorder=5)


def _limits(values: np.ndarray) -> tuple[float, float]:
    """Include every observation, zero and the binder threshold with point clearance."""
    low = min(float(values.min()), 0.0)
    high = max(float(values.max()), data.BINDER_LOG2FC_THRESHOLD)
    padding = (high - low) * 0.07
    return low - padding, high + padding


def _draw_counts(fig: Figure, counts: pd.DataFrame, totals: dict[str, int]) -> list[Axes]:
    """Canonical and noncanonical counts on their own scales, sharing the cell-line axis."""
    x, y, w, h = 11, 129, 44, 25
    gap = 3
    upper_h = (h - gap) * 0.55
    lower_h = h - gap - upper_h
    upper = _axes(fig, (x, y + lower_h + gap, w, upper_h))
    lower = _axes(fig, (x, y, w, lower_h))
    locations = np.array([0, 0.38, 1, 1.38, 2, 2.38, 3, 3.38])
    panels = (
        (upper, mpnst_dia.CANONICAL, MUTED, INK, 20_000),
        (lower, mpnst_dia.NONCANONICAL, BLUE, BLUE, 500),
    )
    for ax, population, bar_color, text_color, ceiling in panels:
        values = counts[population].to_numpy()
        ax.bar(locations, values, width=0.34, color=bar_color)
        for pos, value in zip(locations, values, strict=True):
            ax.text(pos, value, f"{value:,}", rotation=90, ha="center", va="bottom", fontsize=SMALL, color=text_color)
        ax.set(xlim=(-0.4, 3.78), ylim=(0, ceiling), yticks=[0, ceiling / 2, ceiling])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylabel(f"{population.lower()}\n(n={totals[population]:,})")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    clearance = SMALL / 3 * fig.dpi / 72
    for ax, *_ in panels:
        required_top = max(
            bar.get_height() / (1 - (label.get_window_extent(renderer).height + 2 * clearance) / ax.bbox.height)
            for bar, label in zip(ax.patches, ax.texts, strict=True)
        )
        ax.set_ylim(0, max(ax.get_ylim()[1], required_top))
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        for bar, label in zip(ax.patches, ax.texts, strict=True):
            bounds = bar.get_window_extent(renderer)
            label.set_y(ax.transData.inverted().transform((bounds.x0, bounds.y1 + clearance))[1])
    upper.set_xticks([])
    lower.set_xticks([0.19, 1.19, 2.19, 3.19], list(mpnst_dia.CELL_LINE_WELLS), fontsize=SAMPLE_ID_SIZE)
    lower.tick_params(axis="x", pad=10.5)
    sign_y = -0.02 - TEXT_SIZE * 0.75 / 72 * fig.dpi / lower.bbox.height
    for pos, condition in zip(locations, counts.condition, strict=True):
        lower.text(pos, sign_y, condition, transform=lower.get_xaxis_transform(), ha="center", va="top", fontsize=SMALL)
    lower.text(-0.32, sign_y, IFNG, transform=lower.get_xaxis_transform(), ha="right", va="top", fontsize=TEXT_SIZE)
    _title(upper, TITLES["c"])
    fig.canvas.draw()
    label_x = min(ax.yaxis.label.get_position()[0] for ax in (upper, lower))
    for ax in (upper, lower):
        ax.yaxis.labelpad += (ax.yaxis.label.get_position()[0] - label_x) * 72 / fig.dpi
    return [upper, lower]


def _display_category(category: str) -> str:
    """Sentence-case the category names that are not proper nouns or abbreviations."""
    return {
        "Out-of-Frame": "out-of-frame",
        mpnst_dia.OTHER_REFERENCE: "other reference",
        mpnst_dia.NOVEL: "unassigned",
        mpnst_dia.VARIANT: "SNV-supported",
        MAPPED: "genome/transcriptome",
    }.get(category, category)


def _draw_classes(fig: Figure, classes: pd.DataFrame) -> Axes:
    ax = _axes(fig, (64, 129, 22, 25))
    y = np.arange(len(classes), dtype=float)[::-1]
    ax.barh(
        y,
        classes["count"],
        height=0.65,
        color=BLUE,
    )
    ax.set_yticks(y, [_display_category(category) for category in classes.category])
    top = classes["count"].max()
    ax.set(xlim=(0, top * 1.25), xlabel="peptides")
    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    for pos, value in zip(y, classes["count"], strict=True):
        ax.annotate(
            str(value),
            (value, pos),
            xytext=(SMALL / 3, 0),
            textcoords="offset points",
            va="center",
            fontsize=SMALL,
            color=INK,
        )
    _title(ax, TITLES["a"])
    ax.title.set(x=1, horizontalalignment="right")
    return ax


def _draw_cterm(fig: Figure, classes: pd.DataFrame) -> None:
    """One bubble per C-terminal residue class, canonical against noncanonical interferon shift."""
    ax = _axes(fig, (100, 129, 24, 25))
    scale = 0.03
    values = classes[[mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL]].to_numpy()
    low, high = values.min() - 0.2, values.max() + 0.35
    ax.plot([low, high], [low, high], color=INK, ls="--", lw=LW["small"], zorder=1)
    ax.axhline(0, color=MUTED, ls=":", lw=LW["small"])
    ax.axvline(0, color=MUTED, ls=":", lw=LW["small"])
    ax.scatter(
        classes[mpnst_dia.CANONICAL],
        classes[mpnst_dia.NONCANONICAL],
        s=2 + scale * classes["detections"],
        c=[RESIDUE_CLASS_COLORS[name] for name in classes.index],
        edgecolors=INK,
        linewidths=LW["small"],
        zorder=3,
    )
    ax.set(xlim=(low, high), ylim=(low, high), xlabel="canonical log₂FC", ylabel="noncanonical log₂FC")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    _title(ax, TITLES["d"])


def _draw_recovery(fig: Figure, recovery: pd.DataFrame) -> Axes:
    """Count ORFs of each evidence tier with an MPNST noncanonical peptide."""
    ax = _axes(fig, (155, 129, 20, 25))
    y = np.arange(len(recovery))[::-1]
    ax.barh(y, recovery["orfs"], height=0.65, color=BLUE)
    ax.set_yticks(y, [phase1_orfs.TIER_LABELS[tier] for tier in recovery.index])
    ax.tick_params(axis="y", length=0)
    top = recovery["orfs"].max()
    ax.set(xlim=(0, top * 1.6), xlabel="ORFs with\npeptide")
    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    for pos, row in zip(y, recovery.itertuples(), strict=True):
        ax.annotate(
            str(row.orfs),
            (row.orfs, pos),
            xytext=(SMALL / 3, 0),
            textcoords="offset points",
            va="center",
            fontsize=SMALL,
            color=INK,
        )
    _title(ax, TITLES["b"])
    ax.title.set(x=1, horizontalalignment="right")
    return ax


def _draw_ranked_screen(fig: Figure, screen: pd.DataFrame) -> pd.DataFrame:
    ax = _axes(fig, (53, 40, 36, 22))
    binder = screen.is_binder
    for mask, color in ((~binder, MUTED), (binder, BLUE)):
        ax.scatter(screen.loc[mask, "rank"], screen.loc[mask, "weighted_log2fc"], s=3, c=[color], linewidths=0)
    peptidein = screen.peptidein
    named = screen[peptidein.ne("") | screen.peptide.eq(EXAMPLE_PEPTIDE)].sort_values("rank")
    labels = peptidein[named.index].where(named.peptide.ne(EXAMPLE_PEPTIDE), "ABL1 intORF")
    _rings(ax, named["rank"], named.weighted_log2fc)
    for i, (row, label) in enumerate(zip(named.itertuples(), labels, strict=True)):
        ax.annotate(
            f"{row.peptide}  {label}",
            (row.rank, row.weighted_log2fc),
            xytext=(0.20, 0.78 - i * 0.11),
            textcoords="axes fraction",
            fontsize=SMALL,
            color=INK,
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": INK,
                "lw": LW["small"],
                "shrinkA": 1,
                "shrinkB": 2,
                "relpos": (0, 0.5),
            },
        )
    ax.axhline(0, c=BLUE, lw=LW["small"], ls=":")
    boundary = (screen.loc[binder, "rank"].max() + screen.loc[~binder, "rank"].min()) / 2
    ax.axvline(boundary, c=BLUE, lw=LW["small"], ls=":")
    ax.set(
        xlim=(-len(screen) * 0.02, len(screen) * 1.02),
        ylim=_limits(screen.weighted_log2fc.to_numpy()),
        xticks=[1, len(screen)],
        yticks=[-2, 0, 2, 4],
        xlabel="peptide rank",
        ylabel="weighted log₂FC",
    )
    ax.text(
        0.97,
        0.95,
        f"{int(binder.sum())}/{len(screen)} binders",
        transform=ax.transAxes,
        fontsize=SMALL,
        ha="right",
        va="top",
        color=BLUE,
    )
    _title(ax, TITLES["h"])
    return named


def _draw_replicate_screen(fig: Figure, screen: pd.DataFrame, named: pd.DataFrame) -> None:
    ax = _axes(fig, (103, 40, 29, 22))
    binder = screen.is_binder
    for mask, color in ((~binder, MUTED), (binder, BLUE)):
        ax.scatter(screen.loc[mask, "replicate_1"], screen.loc[mask, "replicate_2"], s=3, c=[color], linewidths=0)
    ax.axhline(0, c=MUTED, lw=LW["small"], ls=":")
    ax.axvline(0, c=MUTED, lw=LW["small"], ls=":")
    limits = _limits(screen[["replicate_1", "replicate_2"]].to_numpy())
    ax.set(
        xlim=limits, ylim=limits, xticks=[-1, 0, 2, 4], yticks=[-1, 0, 2, 4], xlabel="replicate 1", ylabel="replicate 2"
    )
    _rings(ax, named.replicate_1, named.replicate_2)
    positions = {"SLHHGPVAPL": (0.06, 0.84), "ILMKEQLML": (0.03, 0.66), "ILWPVEITL": (0.96, 0.12)}
    for row in named.itertuples():
        above = row.peptide != EXAMPLE_PEPTIDE
        ax.annotate(
            row.peptide,
            (row.replicate_1, row.replicate_2),
            xytext=positions[row.peptide],
            textcoords="axes fraction",
            fontsize=SMALL,
            color=INK,
            ha="left" if above else "right",
            va="center",
            zorder=6,
            arrowprops={
                "arrowstyle": "-|>",
                "mutation_scale": SMALL,
                "connectionstyle": "arc3,rad=0",
                "color": INK,
                "lw": LW["medium"],
                "shrinkA": 1,
                "shrinkB": 1,
                "relpos": (1, 0.5) if above else (0, 0.5),
            },
        )
    _title(ax, TITLES["i"])


def _draw_screen(fig: Figure, screen: pd.DataFrame, cytometry: dict) -> None:
    ax = _axes(fig, (7, 40, 31, 22), boxed=False)
    _flow(ax, "f", cytometry)
    _title(ax, TITLES["g"])
    named = _draw_ranked_screen(fig, screen)
    _draw_replicate_screen(fig, screen, named)
    ax = _axes(fig, (7, 6, 35, 27), boxed=False)
    _flow(ax, "i", cytometry)
    _title(ax, TITLES["k"])


def _draw_motifs(fig: Figure, matrices: dict[int, pd.DataFrame], positive_count: int) -> list[Axes]:
    """Render the positive nonamer logo at its authored width."""
    info = matrices[9]
    ceiling = info.clip(lower=0).sum(axis=1).max() * 1.05
    floor = info.clip(upper=0).sum(axis=1).min() * 1.12
    ax = _axes(fig, (143, 40, plot_settings.preset_sizes["0.15"], 22), boxed=False)
    draw_logo(ax, info)
    ax.axhline(0, color=INK, linewidth=LW["small"])
    ax.set(ylim=(floor, ceiling), xticks=range(1, 10, 2), xlabel="position", ylabel="bits")
    ax.yaxis.set_major_locator(MaxNLocator(3))
    _title(ax, f"HLA-A*02:01\n{positive_count} positive 9-mers")
    return [ax]


def draw_rna(fig: Figure, values: pd.DataFrame) -> None:
    """Draw gene-level mean CPM distributions.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Composite canvas.
    values : pandas.DataFrame
        Expressed gene values with group and mean_cpm columns.
    """
    groups = ("All expressed", "Canonical", "Noncanonical")
    samples = [values.loc[values.group.eq(group), "mean_cpm"].to_numpy() for group in groups]
    if any(not len(sample) or np.any(sample <= 0) for sample in samples):
        raise ValueError("RNA boxplots require expressed genes in every group")
    ax = _axes(fig, (42, 6, plot_settings.preset_sizes["0.175"], 22), boxed=False)
    boxes = ax.boxplot(
        samples,
        widths=0.55,
        whis=1.5,
        showfliers=True,
        patch_artist=True,
        medianprops={"color": INK, "linewidth": LW["large"]},
        boxprops={"linewidth": LW["medium"]},
        whiskerprops={"linewidth": LW["medium"]},
        capprops={"linewidth": LW["medium"]},
        flierprops={"marker": ".", "markersize": 1, "markeredgewidth": 0, "markerfacecolor": MUTED, "alpha": 0.4},
    )
    for box, color in zip(boxes["boxes"], ("#E8EAED", MUTED, BLUE), strict=True):
        box.set_facecolor(color)
    for outliers in boxes["fliers"]:
        outliers.set_rasterized(True)
    ax.set_yscale("log")
    ax.set_xlim(0.6, 3.4)
    superscripts = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: "10" + str(round(np.log10(value))).translate(superscripts))
    )
    ax.set_ylabel("mean CPM (12 samples)")
    ax.set_xticks(
        [1, 2, 3],
        [
            f"{label}\n(n={len(sample):,})"
            for label, sample in zip(("all\nexpressed", "canonical", "noncanonical"), samples, strict=True)
        ],
    )
    _title(ax, TITLES["e"])


def _arrange_rows(fig: Figure, rows: list[tuple[list[Axes], list[tuple[str, float]]]]) -> None:
    """Pack measured plot extents and letter bands without scaling text or artwork."""
    label = plot_settings.panel_label
    probe = fig.text(0, 0, "a", weight=label["weight"], fontsize=PANEL_LABEL_SIZE)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    letter_height = probe.get_window_extent(renderer).height / fig.dpi * MM
    probe.remove()
    positions = []
    letters = []
    bottom = 0.8
    for row_axes, labels in reversed(rows):
        extent = Bbox.union([ax.get_tightbbox(renderer) for ax in row_axes])
        shift = bottom - extent.y0 / fig.dpi * MM
        content_height = extent.height / fig.dpi * MM
        for ax in row_axes:
            x, y, w, h = ax.get_position().bounds
            positions.append((ax, (x * SIZE[0], y * SIZE[1] + shift, w * SIZE[0], h * SIZE[1])))
        label_y = bottom + content_height + 1
        letters.extend((letter, x, label_y) for letter, x in labels)
        bottom = label_y + letter_height + 2
    height = bottom - 2 + 0.8
    if height > plot_settings.max_figure_height_mm:
        raise ValueError(f"Measured figure height exceeds artwork limit: {height:.2f} mm")
    fig.set_size_inches(SIZE[0] / MM, height / MM)
    for ax, (x, y, w, h) in positions:
        ax.set_position((x / SIZE[0], y / height, w / SIZE[0], h / height))
    for letter, x, y in letters:
        fig.text(
            x / SIZE[0],
            y / height,
            letter,
            weight=label["weight"],
            va="bottom",
            fontsize=PANEL_LABEL_SIZE,
            color=INK,
        )


def mark_phase1_orfs(screen: pd.DataFrame, hits: pd.DataFrame) -> pd.DataFrame:
    """Flag screened peptides that recover a GENCODE phase-1 ORF and name the binding peptideins.

    Parameters
    ----------
    screen : pandas.DataFrame
        EpiScan table with ``peptide`` and ``is_binder``.
    hits : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.phase1_orfs.match_peptides` on the
        noncanonical population, I/L-normalised peptides with the ORF columns.

    Returns
    -------
    pandas.DataFrame
        ``screen`` with ``phase1_orf`` (the peptide recovers a phase-1 ORF) and ``peptidein``
        (gene of the peptidein ORF for binders, otherwise empty).
    """
    normalized = screen["peptide"].map(mpnst_dia.normalize_il)
    peptideins = hits[hits["annotation_decision"].eq("peptidein")]
    genes = peptideins.groupby("peptide")["gene"].agg(lambda g: "/".join(sorted(set(g))))
    label = normalized.map(genes).fillna("").where(screen["is_binder"], "")
    return screen.assign(phase1_orf=normalized.isin(set(hits["peptide"])), peptidein=label)


def reidentified_screen(overlap: pd.DataFrame) -> pd.DataFrame:
    """Restrict the screen to peptides the re-searched noncanonical population reaches, re-ranked.

    Parameters
    ----------
    overlap : pandas.DataFrame
        Output of :func:`screen_overlap`.

    Returns
    -------
    pandas.DataFrame
        The screen rows with ``in_noncanonical`` true, ranked over themselves by weighted
        fold change; ``is_binder`` keeps the screen-wide cutoff.
    """
    screen = overlap[overlap["in_noncanonical"]].copy()
    screen["rank"] = screen["weighted_log2fc"].rank(ascending=False, method="first").astype(int)
    return screen.sort_values("rank", ignore_index=True)


def _fit_bar_labels(ax: Axes) -> None:
    """Reserve label clearance using the final physical width of a horizontal bar plot."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    padding = SMALL / 3 * ax.figure.dpi / 72
    right = max(
        bar.get_width() / (1 - (label.get_window_extent(renderer).width + 2 * padding) / ax.bbox.width)
        for bar, label in zip(ax.patches, ax.texts, strict=True)
    )
    ax.set_xlim(0, right)


def _pack_groups(
    fig: Figure,
    groups: list[list[Axes]],
    letters: str,
    *,
    shrink: tuple[int, ...] = (),
    bar_axes: tuple[Axes, ...] = (),
) -> list[tuple[str, float]]:
    """Pack measured text extents, preserving the authored logo width."""
    assert len(groups) == len(letters)
    assert all(groups)
    gap_mm = 1
    margin_mm = 0.8
    available_mm = SIZE[0] - 2 * margin_mm - gap_mm * (len(groups) - 1)
    for _ in range(10):
        for ax in bar_axes:
            _fit_bar_labels(ax)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = [Bbox.union([ax.get_tightbbox(renderer) for ax in group]) for group in groups]
        excess_mm = sum(box.width for box in bounds) / fig.dpi * MM - available_mm
        if excess_mm <= 0.01:
            break
        if not shrink:
            raise ValueError(f"Panels {letters} exceed available width by {excess_mm:.2f} mm")
        adjustable = [
            index for index in shrink if any(ax.get_position().width * SIZE[0] > 15.01 for ax in groups[index])
        ]
        if not adjustable:
            raise ValueError(f"Panels {letters} cannot fit their labels at the minimum axes width")
        reduction = (excess_mm / len(adjustable) + 0.01) / SIZE[0]
        for index in adjustable:
            group = groups[index]
            for ax in group:
                x, y, width, height = ax.get_position().bounds
                ax.set_position((x, y, max(width - reduction, 15 / SIZE[0]), height))
    else:
        raise ValueError(f"Panels {letters} do not fit the available figure width")
    gap_mm += max(0, available_mm - sum(box.width for box in bounds) / fig.dpi * MM) / (len(groups) - 1)
    left_mm = margin_mm
    top_letters = []
    for letter, group, box in zip(letters, groups, bounds, strict=True):
        offset = (left_mm - box.x0 / fig.dpi * MM) / SIZE[0]
        for ax in group:
            x, y, width, height = ax.get_position().bounds
            ax.set_position((x + offset, y, width, height))
        top_letters.append((letter, left_mm))
        left_mm += box.width / fig.dpi * MM + gap_mm
    return top_letters


def _legend_slot(fig: Figure, anchor: Axes, key: dict, *, below: bool) -> Axes:
    fig.canvas.draw()
    bounds = anchor.get_tightbbox(fig.canvas.get_renderer())
    width, height = key["size_mm"]
    assert width > 0
    assert height > 0
    gap = TEXT_SIZE * MM / 72 / 4
    if below:
        left = anchor.bbox.x0 / fig.dpi * MM + (anchor.bbox.width / fig.dpi * MM - width) / 2
        bottom = bounds.y0 / fig.dpi * MM - gap - height
    else:
        left = bounds.x1 / fig.dpi * MM + gap
        bottom = anchor.bbox.y0 / fig.dpi * MM + (anchor.bbox.height / fig.dpi * MM - height) / 2
    ax = _axes(fig, (left, bottom, width, height))
    ax.set_axis_off()
    return ax


def _draw_rows(  # noqa: PLR0913
    fig: Figure,
    counts: pd.DataFrame,
    classes: pd.DataFrame,
    totals: dict[str, int],
    response: pd.DataFrame,
    recovery: pd.DataFrame,
    screen: pd.DataFrame,
    motifs: dict[int, pd.DataFrame],
    cytometry: dict,
    evidence: Callable[[Figure], None],
    rna: Callable[[Figure], None],
    legends: list[dict],
) -> tuple[list, Axes, dict[str, Axes]]:
    keys = {key["name"]: key for key in legends}
    count_axes = _draw_counts(fig, counts, totals)
    category_axes = _draw_classes(fig, classes)
    _draw_cterm(fig, response)
    composition_axes = fig.axes[-1]
    bubble_key = _legend_slot(fig, composition_axes, keys["detection_sizes"], below=True)
    cterm_key = _legend_slot(fig, composition_axes, keys["cterm_residue_classes"], below=False)
    recovery_axes = _draw_recovery(fig, recovery)
    groups = [[category_axes], [recovery_axes], count_axes, [composition_axes, bubble_key, cterm_key]]
    top_letters = _pack_groups(fig, groups, "abcd", shrink=(0, 1, 2), bar_axes=(category_axes, recovery_axes))
    context = list(fig.axes)
    start = len(fig.axes)
    rna(fig)
    rna_axes = list(fig.axes[start:])
    schematic = _axes(fig, SCHEMATIC_BOX)
    schematic.set_axis_off()
    contour_axes = _draw_contour(fig, cytometry)
    for ax in rna_axes:
        left, _, width, _ = ax.get_position().bounds
        _, bottom, _, height = contour_axes.get_position().bounds
        ax.set_position((left, bottom, width, height))
    workflow_letters = _pack_groups(fig, [rna_axes, [schematic, contour_axes]], "ef")
    start = len(fig.axes)
    _draw_screen(fig, screen, cytometry)
    experiments = list(fig.axes[start:])
    pulsing_axes = experiments.pop()
    motif_axes = _draw_motifs(fig, motifs, len(data.binder_motifs(screen, lengths=(9,))[9]))
    residue_key = _legend_slot(fig, motif_axes[0], keys["residue_classes"], below=False)
    motif_axes.append(residue_key)
    experiment_letters = _pack_groups(fig, [[ax] for ax in experiments] + [motif_axes], "ghij", shrink=(0, 2))
    start = len(fig.axes)
    evidence(fig)
    evidence_axes = list(fig.axes[start:])
    last_letters = _pack_groups(fig, [[pulsing_axes], evidence_axes], "kl")
    rows = [
        (context, top_letters),
        ([*rna_axes, schematic, contour_axes], workflow_letters),
        (experiments + motif_axes, experiment_letters),
        ([pulsing_axes, *evidence_axes], last_letters),
    ]
    return (
        rows,
        schematic,
        {
            "detection_sizes": bubble_key,
            "cterm_residue_classes": cterm_key,
            "residue_classes": residue_key,
        },
    )


def _render_sheet(  # noqa: PLR0913
    output_dir: Path,
    stem: str,
    counts: pd.DataFrame,
    classes: pd.DataFrame,
    totals: dict[str, int],
    response: pd.DataFrame,
    recovery: pd.DataFrame,
    screen: pd.DataFrame,
    motifs: dict[int, pd.DataFrame],
    cytometry: dict,
    evidence: Callable[[Figure], None],
    rna: Callable[[Figure], None],
    legends: list[dict],
) -> None:
    """Draw panels in narrative order and reserve measured local legend space."""
    fig = plt.figure(figsize=(SIZE[0] / MM, SIZE[1] / MM), dpi=300)
    rows, schematic, slots = _draw_rows(
        fig, counts, classes, totals, response, recovery, screen, motifs, cytometry, evidence, rna, legends
    )
    _arrange_rows(fig, rows)
    bounds = schematic.get_position().bounds
    width_mm, height_mm = fig.get_size_inches() * MM
    layout = {
        "size_mm": [width_mm, height_mm],
        "schematic_box_mm": [bounds[0] * width_mm, bounds[1] * height_mm, bounds[2] * width_mm, bounds[3] * height_mm],
        "legend_boxes_mm": {
            name: (np.array(ax.get_position().bounds) * [width_mm, height_mm, width_mm, height_mm]).tolist()
            for name, ax in slots.items()
        },
    }
    (output_dir / f"{stem}_layout.json").write_text(json.dumps(layout, indent=2) + "\n")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        box = ax.get_tightbbox(renderer)
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
            raise ValueError(f"Plot extends outside canvas: {box.bounds}")
    fig.savefig(output_dir / f"{stem}_plots.pdf", bbox_inches=None, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output_dir / f"{stem}_plots.svg", bbox_inches=None, metadata={"Date": None})
    plt.close(fig)
    logger.info(
        "{}: {} screened peptides, {} binders, logos {}",
        stem,
        len(screen),
        int(screen.is_binder.sum()),
        {k: len(v) for k, v in data.binder_motifs(screen, lengths=(9,)).items()},
    )
