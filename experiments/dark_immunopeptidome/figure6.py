"""Draw Figure 6 around noncanonical peptide discovery and HLA presentation.

The measured layout preserves the manuscript's panel positions and typography.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator
from matplotlib.transforms import Bbox

from alphanovo.utils.figures.colors import BLUE, INK, LIGHT_GREY, MUTED, RESIDUE_CLASS_HEX
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import legend_layer
from experiments.dark_immunopeptidome import data, mpnst_dia, phase1_orfs
from experiments.dark_immunopeptidome.data import EXAMPLE_PEPTIDE
from experiments.dark_immunopeptidome.evidence import draw_evidence
from experiments.dark_immunopeptidome.logo import draw_logo
from experiments.dark_immunopeptidome.tables import MAPPED

IFNG = "IFNγ"  # noqa: RUF001


MM = 25.4
FLOW_LABELS = {"control": "control", "library": "+ library", "ILWPVEITL": EXAMPLE_PEPTIDE}

SMALL = plot_settings.font_sizes["medium"]
LW = plot_settings.linewidths


# Positions measured from the approved render; data and axis scales are still calculated.
PLOT_BOXES = {
    "canonical": (0.4981913040123459, 0.8885458108968634, 0.21201741512345673, 0.07121234690024913),
    "noncanonical": (0.4981913040123459, 0.812625209656102, 0.21201741512345673, 0.05826464746384019),
    "sources": (0.13009212962962965, 0.812625209656102, 0.08979519290123456, 0.14713294814101063),
    "cterm": (0.764994212962963, 0.812625209656102, 0.1333333333333333, 0.14713294814101063),
    "detection_sizes": (0.7611053240740742, 0.7382138655011602, 0.14111111111111108, 0.03189057606640355),
    "cterm_residue_classes": (0.9080666666666667, 0.8443353026394524, 0.08748888888888884, 0.08371276217430934),
    "recovery": (0.33092127314814823, 0.812625209656102, 0.08333333333333337, 0.14713294814101063),
    "rna": (0.05122669753086417, 0.5617848412790054, 0.17791666666666667, 0.12721461863902228),
    "schematic": (0.2577932636287974, 0.5398512863412429, 0.7370833333333332, 0.1667544983539445),
    "sorting": (0.8458035632542656, 0.5617848412790054, 0.1200866104868914, 0.12721461863902228),
    "pooled": (0.0369391975308642, 0.32214430803287253, 0.17222222222222222, 0.12947699436408933),
    "ranked": (0.26573079099398556, 0.32214430803287253, 0.2, 0.12947699436408933),
    "replicates": (0.5197769250553973, 0.32214430803287253, 0.1611111111111111, 0.12947699436408933),
    "pulsing": (0.0369391975308642, 0.06267757732852781, 0.19444444444444445, 0.15890358399229149),
    "motif": (0.7319305555555555, 0.32214430803287253, 0.15249999999999997, 0.12947699436408933),
    "residue_classes": (0.8873703703703704, 0.33605719960908653, 0.10818518518518527, 0.10165121121166143),
    "mirror": (0.37110648148148156, 0.10387480280801079, 0.3355000000000001, 0.1177063585128085),
    "ppm": (0.37110648148148156, 0.06267757732852781, 0.3355000000000001, 0.035311907553842545),
    "xic": (0.7843842592592594, 0.06267757732852781, 0.15249999999999997, 0.15890358399229149),
}
PANEL_LETTERS = (
    ("k", 0.0044444444444444444, 0.25701509113298676),
    ("l", 0.3219723765432099, 0.25701509113298676),
    ("g", 0.0044444444444444444, 0.4870552322091294),
    ("h", 0.2264156675371954, 0.4870552322091294),
    ("i", 0.4804618015986072, 0.4870552322091294),
    ("j", 0.6896168209876544, 0.4870552322091294),
    ("e", 0.0044444444444444444, 0.7124911026208278),
    ("f", 0.2577932636287974, 0.7124911026208278),
    ("a", 0.0044444444444444444, 0.9813396186304361),
    ("b", 0.22547991512345678, 0.9813396186304361),
    ("c", 0.41984719907407425, 0.9813396186304361),
    ("d", 0.7158013117283951, 0.9813396186304361),
)
FIGURE_INCHES = (7.086614173228347, 6.689541540081429)


LEGEND_GEOMETRY = {
    "detection_sizes": ((1.0000333333333333, 0.21336666666666668), (0.023268868075140354, 0.9781127948758007)),
    "cterm_residue_classes": ((0.6200333333333333, 0.5600333333333333), (0.0557765711520886, 0.9838799277820768)),
    "residue_classes": ((0.7666999999999999, 0.6800333333333333), (0.04057794588641074, 0.9931326895740406)),
}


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
        label = FLOW_LABELS[record["condition"]] if record["replicate"] == 1 else "_nolegend_"
        centres = (curve.left + curve.right) / 2
        ax.fill_between(centres, curve.smoothed_height, color=color, alpha=0.12, linewidth=0)
        ax.plot(
            centres,
            curve.smoothed_height,
            color=color,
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
    ax.legend(
        loc="upper left",
        handlelength=1,
        labelspacing=0.3,
        borderaxespad=0.4,
    )


def _draw_contour(ax: Axes, cytometry: dict) -> None:
    """Place the recorded contour display inside the compact workflow."""
    display = cytometry["sorting_display"]
    height = ax.get_position().height * ax.figure.get_figheight() * MM
    ax.spines[["top", "right"]].set_visible(True)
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
    ax.set_title("GFP⁺ cells")
    label_ceiling = 1.0
    label_gap = compact_size * MM / 72 * 1.35 / height
    for gate in display["gates"]:
        left, bottom, right, top = gate["bounds"]
        vertices = np.array([(left, top), (right, top), (right, bottom), (left, bottom), (left, top)])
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


def _rings(ax: Axes, x: pd.Series, y: pd.Series) -> PathCollection:
    """Ring named peptides without changing the screen's binder colouring."""
    return ax.scatter(x, y, s=8, facecolors="none", edgecolors=INK, linewidths=LW["small"], zorder=5)


def _limits(values: np.ndarray) -> tuple[float, float]:
    """Include every observation, zero and the binder threshold with point clearance."""
    low = min(float(values.min()), 0.0)
    high = max(float(values.max()), data.BINDER_LOG2FC_THRESHOLD)
    padding = (high - low) * 0.07
    return low - padding, high + padding


def _draw_counts(upper: Axes, lower: Axes, counts: pd.DataFrame, totals: dict[str, int]) -> None:
    """Canonical and noncanonical counts on their own scales, sharing the cell-line axis."""
    fig = upper.figure
    locations = np.array([0, 0.38, 1, 1.38, 2, 2.38, 3, 3.38])
    panels = (
        (upper, mpnst_dia.CANONICAL, MUTED, INK, 20_000),
        (lower, mpnst_dia.NONCANONICAL, BLUE, BLUE, 500),
    )
    for ax, population, bar_color, text_color, ceiling in panels:
        values = counts[population].to_numpy()
        ax.bar(locations, values, width=0.34, color=bar_color)
        for pos, value in zip(locations, values, strict=True):
            ax.text(pos, value, f"{value:,}", rotation=90, ha="center", va="bottom", color=text_color)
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
    lower.tick_params(axis="x", pad=10.5)
    sign_y = -0.02 - SMALL * 0.75 / 72 * fig.dpi / lower.bbox.height
    for pos, condition in zip(locations, counts.condition, strict=True):
        lower.text(pos, sign_y, condition, transform=lower.get_xaxis_transform(), ha="center", va="top")
    lower.text(-0.32, sign_y, IFNG, transform=lower.get_xaxis_transform(), ha="right", va="top")
    upper.set_title("MPNST HLA-I peptides")
    fig.canvas.draw()
    label_x = min(ax.yaxis.label.get_position()[0] for ax in (upper, lower))
    for ax in (upper, lower):
        ax.yaxis.labelpad += (ax.yaxis.label.get_position()[0] - label_x) * 72 / fig.dpi


def _display_category(category: str) -> str:
    """Sentence-case the category names that are not proper nouns or abbreviations."""
    return {
        "Out-of-Frame": "out-of-frame",
        mpnst_dia.OTHER_REFERENCE: "other reference",
        mpnst_dia.NOVEL: "unassigned",
        mpnst_dia.VARIANT: "SNV-supported",
        MAPPED: "genome/transcriptome",
    }.get(category, category)


def _horizontal_counts(ax: Axes, values: pd.Series, labels: list[str]) -> None:
    y = np.arange(len(values), dtype=float)[::-1]
    bars = ax.barh(y, values, height=0.65, color=BLUE)
    ax.set_yticks(y, labels)
    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    ax.bar_label(bars, fmt="%d", padding=SMALL / 3)


def _draw_classes(ax: Axes, classes: pd.DataFrame) -> None:
    _horizontal_counts(ax, classes["count"], [_display_category(category) for category in classes.category])
    ax.set(xlim=(0, classes["count"].max() * 1.25), xlabel="peptides")
    ax.set_title("noncanonical sources")
    ax.title.set(x=1, horizontalalignment="right")


def _draw_cterm(ax: Axes, classes: pd.DataFrame) -> None:
    """One bubble per C-terminal residue class, canonical against noncanonical interferon shift."""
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
        c=[RESIDUE_CLASS_HEX[name] for name in classes.index],
        edgecolors=INK,
        linewidths=LW["small"],
        zorder=3,
    )
    ax.set(xlim=(low, high), ylim=(low, high), xlabel="canonical log₂FC", ylabel="noncanonical log₂FC")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_title(f"C-terminal response to {IFNG}")


def _draw_recovery(ax: Axes, recovery: pd.DataFrame) -> None:
    """Count ORFs of each evidence tier with an MPNST noncanonical peptide."""
    _horizontal_counts(ax, recovery["orfs"], [phase1_orfs.TIER_LABELS[tier] for tier in recovery.index])
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, recovery["orfs"].max() * 1.6), xlabel="ORFs with\npeptide")
    ax.set_title("phase-1 ORF recovery")
    ax.title.set(x=1, horizontalalignment="right")


def _draw_ranked_screen(ax: Axes, screen: pd.DataFrame) -> pd.DataFrame:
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
        ha="right",
        va="top",
        color=BLUE,
    )
    ax.set_title("EpiScan response")
    return named


def _draw_replicate_screen(ax: Axes, screen: pd.DataFrame, named: pd.DataFrame) -> None:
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
    ax.set_title("screen replicates")


def _draw_motifs(ax: Axes, info: pd.DataFrame, positive_count: int) -> None:
    """Render the positive nonamer logo at its authored width."""
    ceiling = info.clip(lower=0).sum(axis=1).max() * 1.05
    floor = info.clip(upper=0).sum(axis=1).min() * 1.12
    draw_logo(ax, info)
    ax.axhline(0, color=INK, linewidth=LW["small"])
    ax.set(ylim=(floor, ceiling), xticks=range(1, 10, 2), xlabel="position", ylabel="bits")
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.set_title(f"HLA-A*02:01\n{positive_count} positive 9-mers")


def draw_rna(ax: Axes, values: pd.DataFrame) -> None:
    """Draw gene-level mean CPM distributions."""
    groups = ("All expressed", "Canonical", "Noncanonical")
    samples = [values.loc[values.group.eq(group), "mean_cpm"].to_numpy() for group in groups]
    if any(not len(sample) or np.any(sample <= 0) for sample in samples):
        raise ValueError("RNA boxplots require expressed genes in every group")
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
    for box, color in zip(boxes["boxes"], (LIGHT_GREY, MUTED, BLUE), strict=True):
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
    ax.set_title("RNA expression")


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


def legend_layers(response: pd.DataFrame) -> list[dict]:
    """Supply residue classes and detection sizes to the shared legend renderer."""
    classes = [
        Line2D([], [], marker="s", ls="none", ms=3, color=RESIDUE_CLASS_HEX[name], label=name)
        for name in response.index
    ]
    bubbles = [
        Line2D([], [], marker="o", ls="none", color=INK, ms=np.sqrt(2 + 0.03 * n), label=f"{n:,}")
        for n in (50, 250, 1000)
    ]
    return [
        {
            "name": name,
            **legend_layer(
                bubbles if name == "detection_sizes" else classes,
                size,
                anchor,
                ncols=3 if name == "detection_sizes" else 1,
                title="peptide detections" if name == "detection_sizes" else None,
                fontsize=plot_settings.font_sizes["small"]
                if name == "cterm_residue_classes"
                else plot_settings.legend["font_size"],
                handlelength=0.7 if name == "cterm_residue_classes" else 1.2,
            ),
        }
        for name, (size, anchor) in LEGEND_GEOMETRY.items()
    ]


def render(  # noqa: PLR0913
    output_dir: Path,
    tables: dict,
    cytometry: dict,
    rna_values: pd.DataFrame,
    evidence: dict,
    motif: pd.DataFrame,
) -> dict:
    """Draw the approved arrangement and reject content extending beyond its canvas."""
    stem = "figure_6"
    matrix = tables["mpnst_detections"]
    totals = {name: int(matrix.population.eq(name).sum()) for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)}
    screen = tables["screen_reidentified"]
    positive_nonamers = len(data.binder_nonamers(screen))
    fig = plt.figure(figsize=FIGURE_INCHES, dpi=plot_settings.resolution["dpi"])
    axes = {name: fig.add_axes(box) for name, box in PLOT_BOXES.items() if name not in LEGEND_GEOMETRY}
    for ax in axes.values():
        ax.xaxis.label.set_linespacing(1.3)
        ax.yaxis.label.set_linespacing(1.3)
    axes["schematic"].set_axis_off()
    _draw_counts(axes["canonical"], axes["noncanonical"], tables["cell_line_counts"], totals)
    _draw_classes(axes["sources"], tables["orf_categories"])
    _draw_cterm(axes["cterm"], tables["c_terminal_class_response"].set_index("class"))
    _draw_recovery(axes["recovery"], tables["phase1_orf_recovery"].set_index("tier"))
    draw_rna(axes["rna"], rna_values)
    _draw_contour(axes["sorting"], cytometry)
    _flow(axes["pooled"], "f", cytometry)
    axes["pooled"].set_title("pooled library")
    named = _draw_ranked_screen(axes["ranked"], screen)
    _draw_replicate_screen(axes["replicates"], screen, named)
    _flow(axes["pulsing"], "i", cytometry)
    axes["pulsing"].set_title(f"{EXAMPLE_PEPTIDE} pulsing")
    _draw_motifs(axes["motif"], motif, positive_nonamers)
    draw_evidence(axes, evidence)
    for name in ("sources", "recovery"):
        _fit_bar_labels(axes[name])
    for letter, x, y in PANEL_LETTERS:
        fig.text(
            x,
            y,
            letter,
            weight=plot_settings.panel_label["weight"],
            va="bottom",
            fontsize=plot_settings.font_sizes["large"],
        )
    bounds = axes["schematic"].get_position().bounds
    width_mm, height_mm = fig.get_size_inches() * MM
    layout = {
        "size_mm": [width_mm, height_mm],
        "schematic_box_mm": [bounds[0] * width_mm, bounds[1] * height_mm, bounds[2] * width_mm, bounds[3] * height_mm],
        "legend_boxes_mm": {
            name: (
                np.array(Bbox.from_bounds(*PLOT_BOXES[name]).bounds) * [width_mm, height_mm, width_mm, height_mm]
            ).tolist()
            for name in LEGEND_GEOMETRY
        },
    }
    if height_mm > plot_settings.max_figure_height_mm:
        raise ValueError("Figure exceeds the artwork height limit")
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
        "{}: {} screened peptides, {} binders, {} positive nonamers",
        stem,
        len(screen),
        int(screen.is_binder.sum()),
        positive_nonamers,
    )
    return layout
