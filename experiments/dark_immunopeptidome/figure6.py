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
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox

from alphanovo.utils.figures.defaults import plot_settings
from experiments.dark_immunopeptidome import data, mpnst_dia, phase1_orfs
from experiments.dark_immunopeptidome.logo import draw_logo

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
SCHEMATIC_BOX = (1, 77, 178, 178 * 126 / 590)
EXAMPLE_PEPTIDE = "ILWPVEITL"

INK = "#1E2530"
MUTED = "#8A93A1"
BLUE = "#3682BA"
SMALL = plot_settings.font_sizes["small"]
LW = plot_settings.linewidths
TITLES = {
    "a": "noncanonical peptide sources",
    "b": "GENCODE phase-1 ORFs recovered",
    "c": "HLA-I peptides, MPNST",
    "d": f"C-terminal class response to {IFNG}",
    "f": "surface β2M, pooled library",
    "g": "EpiScan response",
    "h": "screening replicates, weighted log₂FC",
    "i": f"surface β2M, {EXAMPLE_PEPTIDE} pulsing",
    "j": "HLA-A*02:01 binder motifs",
}


def _axes(fig: Figure, box: tuple[float, float, float, float], *, boxed: bool = True) -> Axes:
    """Place plot axes in millimetres; quantitative panels keep all four spines."""
    x, y, w, h = box
    ax = fig.add_axes((x / SIZE[0], y / SIZE[1], w / SIZE[0], h / SIZE[1]))
    if not boxed:
        ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(LW["medium"])
    ax.tick_params(labelsize=SMALL, width=LW["medium"], length=2, pad=1.5)
    ax.xaxis.label.set_size(SMALL)
    ax.yaxis.label.set_size(SMALL)
    ax.xaxis.labelpad = 2
    ax.yaxis.labelpad = 2
    ax.grid(visible=False)
    return ax


def _title(ax: Axes, text: str) -> None:
    ax.set_title(text, fontsize=SMALL, color=INK, pad=3)


def _legend(ax: Axes, handles: list, loc: str, **kwargs: object) -> Legend:
    settings = {
        "frameon": False,
        "fontsize": SMALL,
        "handlelength": 1.0,
        "handletextpad": 0.5,
        "labelspacing": 0.3,
        "borderpad": 0.2,
        "borderaxespad": 0.3,
    }
    settings.update(kwargs)
    return ax.legend(handles=handles, loc=loc, **settings)


def _flow(ax: Axes, panel: str, cytometry: dict) -> None:
    """Show every biological replicate with a compact legend identifying conditions."""
    curves = cytometry["histograms"]
    opacities = {1: 1.0, 2: 0.72, 3: 0.46}
    handles = {}
    records = sorted(
        (r for r in cytometry["records"] if r["panel"] == panel),
        key=lambda r: (r["condition"] != "control", r["replicate"]),
    )
    for record in records:
        curve = curves[curves.sample_id.eq(record["sample_id"])]
        color = MUTED if record["condition"] == "control" else BLUE
        label = {"control": "control", "library": "+ library", "ILWPVEITL": EXAMPLE_PEPTIDE}[record["condition"]]
        centres = (curve.left + curve.right) / 2
        ax.fill_between(centres, curve.smoothed_height, color=color, alpha=0.12, linewidth=0)
        (line,) = ax.plot(
            centres,
            curve.smoothed_height,
            color=color,
            linewidth=LW["large"],
            alpha=opacities[record["replicate"]],
            label=label,
        )
        handles.setdefault(record["condition"], line)
    legend = _legend(ax, list(handles.values()), "upper left", handlelength=1.8, borderpad=0, borderaxespad=0.2)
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
        ylim=(0, 1),
        yticks=[0, 1],
        xlabel="anti-β2M-APC",
        ylabel="relative cell count",
    )
    ax.figure.canvas.draw()
    legend_box = legend.get_window_extent(ax.figure.canvas.get_renderer())
    clearance = SMALL * ax.figure.dpi / 72 / 4
    reserved = (ax.bbox.y1 - legend_box.y0 + clearance) / ax.bbox.height
    ax.set_ylim(0, 1 / (1 - reserved))


def _draw_contour(fig: Figure, cytometry: dict) -> Axes:
    """Place a contour display inside the unchanged experimental schematic."""
    centres, density, levels, outliers = cytometry["contour"]
    x, y, _, _ = SCHEMATIC_BOX
    ax = _axes(fig, (x + 145, y + 8, 29, 25))
    ax.scatter(outliers[:, 0], outliers[:, 1], s=0.12, color=MUTED, linewidths=0)
    ax.contour(centres, centres, density.T, levels=levels, colors=BLUE, linewidths=LW["small"])
    locations = cytometry["gfp_ticks"]
    ax.set_xticks(locations, ["0", "10³", "10⁴", "10⁵", "10⁶"])
    ax.set_yticks(np.linspace(0, 1, 5), ["10¹", "10²", "10³", "10⁴", "10⁵"])
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="GFP-FITC", ylabel="anti-β2M-APC")
    _title(ax, "GFP⁺")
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
    x, y, w, h = 11, 129, 35, 26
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
    lower.set_xticks([0.19, 1.19, 2.19, 3.19], list(mpnst_dia.CELL_LINE_WELLS))
    lower.tick_params(axis="x", pad=9)
    for pos, condition in zip(locations, counts.condition, strict=True):
        lower.text(pos, -0.02, condition, transform=lower.get_xaxis_transform(), ha="center", va="top", fontsize=SMALL)
    lower.set_xlabel(IFNG)
    _title(upper, TITLES["c"])
    return [upper, lower]


def _display_category(category: str) -> str:
    """Sentence-case the category names that are not proper nouns or abbreviations."""
    return {
        "Out-of-Frame": "out-of-frame",
        mpnst_dia.OTHER_REFERENCE: "other reference",
        mpnst_dia.NOVEL: "unassigned",
        mpnst_dia.VARIANT: "SNV-supported",
        MAPPED: "genome/transcriptome\nmapped",
    }.get(category, category)


def _draw_classes(fig: Figure, classes: pd.DataFrame) -> Axes:
    ax = _axes(fig, (64, 129, 27, 26))
    y = np.arange(len(classes), dtype=float)[::-1]
    if MAPPED in set(classes.category):
        mapped = y[classes.category.eq(MAPPED).to_numpy()][0]
        y[y > mapped] += 0.4
        y[y == mapped] += 0.2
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
        ax.text(value + top * 0.02, pos, str(value), va="center", fontsize=SMALL, color=INK)
    _title(ax, TITLES["a"])
    return ax


def _draw_cterm(fig: Figure, classes: pd.DataFrame) -> None:
    """One bubble per C-terminal residue class, canonical against noncanonical interferon shift."""
    ax = _axes(fig, (100, 129, 21, 26))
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
    # Put the class legend outside the axes to keep the diagonal data visible.
    class_handles = [
        Line2D([], [], marker="s", ls="none", ms=2.5, color=RESIDUE_CLASS_COLORS[name], label=f"{name} (n={n:,})")
        for name, n in zip(classes.index, classes["detections"], strict=True)
    ]
    class_legend = _legend(ax, class_handles, "upper left", bbox_to_anchor=(1.0, 1.0))
    size_handles = [
        Line2D([], [], marker="o", ls="none", color=INK, markersize=np.sqrt(2 + scale * n), label=f"{n:,}")
        for n in (50, 250, 1000)
    ]
    ax.add_artist(class_legend)
    _legend(ax, size_handles, "lower right", title="detections", title_fontsize=SMALL)
    _title(ax, TITLES["d"])


def _draw_recovery(fig: Figure, recovery: pd.DataFrame) -> Axes:
    """Share of the catalogue ORFs of each evidence tier with an MPNST noncanonical peptide."""
    ax = _axes(fig, (155, 129, 20, 26))
    y = np.arange(len(recovery))[::-1]
    ax.barh(y, 100 * recovery["fraction"], height=0.65, color=BLUE)
    ax.set_yticks(y, [phase1_orfs.TIER_LABELS[tier] for tier in recovery.index])
    ax.tick_params(axis="y", length=0)
    top = 100 * recovery["fraction"].max()
    ax.set(xlim=(0, top * 1.6), xlabel="ORFs with a noncanonical peptide")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.xaxis.set_major_locator(MaxNLocator(3))
    for pos, row in zip(y, recovery.itertuples(), strict=True):
        ax.text(
            100 * row.fraction + top * 0.03,
            pos,
            f"{row.orfs}/{row.catalogue:,}",
            va="center",
            fontsize=SMALL,
            color=INK,
        )
    _title(ax, TITLES["b"])
    return ax


def _draw_screen(fig: Figure, screen: pd.DataFrame, cytometry: dict) -> None:
    ax = _axes(fig, (7, 40, 31, 29), boxed=False)
    _flow(ax, "f", cytometry)
    _title(ax, TITLES["f"])
    ax = _axes(fig, (53, 40, 36, 29))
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
            xytext=(0.33, 0.78 - i * 0.11),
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
    _title(ax, TITLES["g"])
    ax = _axes(fig, (103, 40, 29, 29))
    for mask, color in ((~binder, MUTED), (binder, BLUE)):
        ax.scatter(screen.loc[mask, "replicate_1"], screen.loc[mask, "replicate_2"], s=3, c=[color], linewidths=0)
    ax.axhline(0, c=MUTED, lw=LW["small"], ls=":")
    ax.axvline(0, c=MUTED, lw=LW["small"], ls=":")
    limits = _limits(screen[["replicate_1", "replicate_2"]].to_numpy())
    ax.set(
        xlim=limits, ylim=limits, xticks=[-2, 0, 2, 4], yticks=[-2, 0, 2, 4], xlabel="replicate 1", ylabel="replicate 2"
    )
    _rings(ax, named.replicate_1, named.replicate_2)
    # Preserve the rank-panel label order so the connectors do not cross.
    for i, row in enumerate(named.itertuples()):
        ax.annotate(
            row.peptide,
            (row.replicate_1, row.replicate_2),
            xytext=(0.96, 0.48 - i * 0.1),
            textcoords="axes fraction",
            fontsize=SMALL,
            color=INK,
            ha="right",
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
    _title(ax, TITLES["h"])
    ax = _axes(fig, (143, 40, 35, 29), boxed=False)
    _flow(ax, "i", cytometry)
    _title(ax, TITLES["i"])


def _draw_motifs(fig: Figure, matrices: dict[int, pd.DataFrame]) -> list[Axes]:
    """Render signed logos on a common information-content scale."""
    ceiling = max(info.clip(lower=0).sum(axis=1).max() for info in matrices.values()) * 1.05
    floor = min(info.clip(upper=0).sum(axis=1).min() for info in matrices.values()) * 1.12
    axes = []
    for (length, info), x in zip(matrices.items(), (106, 132, 158), strict=True):
        ax = _axes(fig, (x, 6, 19, 21), boxed=False)
        draw_logo(ax, info)
        ax.axhline(0, color=INK, linewidth=LW["small"])
        ax.set(ylim=(floor, ceiling), xticks=range(1 if length % 2 else 2, length + 1, 2), xlabel="position")
        ax.yaxis.set_major_locator(MaxNLocator(3))
        if length == 9:
            ax.set_ylabel("bits")
        _title(ax, f"{length}-mers")
        axes.append(ax)
    return axes


def _pack_last_row(fig: Figure, motif_axes: list[Axes], evidence_axes: list[Axes]) -> float:
    """Place the motifs and the evidence group side by side and return the evidence group's left edge in mm.

    The free width is split into the gap between the groups; whatever exceeds one and a half title
    heights widens the logos instead, so the row reads as two groups rather than three islands.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    groups = [motif_axes, evidence_axes]
    bounds = [Bbox.union([ax.get_tightbbox(renderer) for ax in group]) for group in groups]
    widths = [box.width / fig.dpi * MM for box in bounds]
    margin = 0.8
    gap = SIZE[0] - 2 * margin - sum(widths)
    if gap < 0:
        raise ValueError("Last-row panels exceed the available width")
    left = margin
    evidence_left = margin
    for group, box, width in zip(groups, bounds, widths, strict=True):
        shift = (left - box.x0 / fig.dpi * MM) / SIZE[0]
        for ax in group:
            x, y, w, h = ax.get_position().bounds
            ax.set_position((x + shift, y, w, h))
        if group is evidence_axes:
            evidence_left = left
        left += width + gap
    title_height = motif_axes[-1].title.get_window_extent(renderer).height / fig.dpi * MM
    extra_width = max(0, gap - 1.5 * title_height) / len(motif_axes) / SIZE[0]
    for index, ax in enumerate(motif_axes):
        x, y, w, h = ax.get_position().bounds
        ax.set_position((x + index * extra_width, y, w + extra_width, h))
    return evidence_left


def _arrange_rows(fig: Figure, rows: list[tuple[list[Axes], list[tuple[str, float]]]]) -> None:
    """Pack measured plot extents and letter bands without scaling text or artwork."""
    label = plot_settings.panel_label
    probe = fig.text(0, 0, "a", weight=label["weight"], fontsize=plot_settings.font_sizes["large"])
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
            fontsize=plot_settings.font_sizes["large"],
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


def _pack_top_row(fig: Figure, groups: list[list[Axes]]) -> list[tuple[str, float]]:
    """Pack reordered panels using their complete text and legend extents."""
    gap_mm = 1
    margin_mm = 0.8
    available_mm = SIZE[0] - 2 * margin_mm - gap_mm * (len(groups) - 1)
    for _ in range(10):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = [
            Bbox.union(
                [
                    box
                    for ax in group
                    for box in [
                        ax.get_tightbbox(renderer),
                        *[
                            child.get_window_extent(renderer)
                            for child in ax.get_children()
                            if isinstance(child, Legend)
                        ],
                    ]
                ]
            )
            for group in groups
        ]
        excess_mm = sum(box.width for box in bounds) / fig.dpi * MM - available_mm
        if excess_mm <= 0.01:
            break
        # Keep the composition plot and its external legend intact; reclaim width from the bar plots.
        reduction = (excess_mm / 3 + 0.01) / SIZE[0]
        for group in groups[:3]:
            for ax in group:
                x, y, width, height = ax.get_position().bounds
                ax.set_position((x, y, width - reduction, height))
    else:
        raise ValueError("Top-row labels do not fit the available figure width")
    left_mm = margin_mm
    top_letters = []
    for letter, group, box in zip("abcd", groups, bounds, strict=True):
        offset = (left_mm - box.x0 / fig.dpi * MM) / SIZE[0]
        for ax in group:
            x, y, width, height = ax.get_position().bounds
            ax.set_position((x + offset, y, width, height))
        top_letters.append((letter, left_mm))
        left_mm += box.width / fig.dpi * MM + gap_mm
    return top_letters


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
) -> None:
    """Draw the lettered sheet and record the schematic placement.

    The evidence callback adds panel k before measuring the last row.
    """
    fig = plt.figure(figsize=(SIZE[0] / MM, SIZE[1] / MM), dpi=300)
    count_axes = _draw_counts(fig, counts, totals)
    category_axes = _draw_classes(fig, classes)
    _draw_cterm(fig, response)
    composition_axes = fig.axes[-1]
    recovery_axes = _draw_recovery(fig, recovery)
    groups = [[category_axes], [recovery_axes], count_axes, [composition_axes]]
    top_letters = _pack_top_row(fig, groups)
    context = list(fig.axes)
    schematic = _axes(fig, SCHEMATIC_BOX)
    schematic.set_axis_off()
    contour_axes = _draw_contour(fig, cytometry)
    start = len(fig.axes)
    _draw_screen(fig, screen, cytometry)
    experiments = list(fig.axes[start:])
    motif_axes = _draw_motifs(fig, motifs)
    start = len(fig.axes)
    evidence(fig)
    evidence_axes = list(fig.axes[start:])
    evidence_left = _pack_last_row(fig, motif_axes, evidence_axes)
    rows = [
        (context, top_letters),
        ([schematic, contour_axes], [("e", 1)]),
        (experiments, [("f", 1), ("g", 45), ("h", 95), ("i", 137)]),
        (motif_axes + evidence_axes, [("j", 1), ("k", evidence_left)]),
    ]
    _arrange_rows(fig, rows)
    letter = next(text for text in fig.texts if text.get_text() == "j")
    x, y = letter.get_position()
    fig.text(x + 5 / SIZE[0], y, TITLES["j"], fontsize=SMALL, color=INK, va="bottom")
    bounds = schematic.get_position().bounds
    width_mm, height_mm = fig.get_size_inches() * MM
    layout = {
        "size_mm": [width_mm, height_mm],
        "schematic_box_mm": [bounds[0] * width_mm, bounds[1] * height_mm, bounds[2] * width_mm, bounds[3] * height_mm],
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
        {k: len(v) for k, v in data.binder_motifs(screen).items()},
    )
