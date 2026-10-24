"""Draw Figure 6 around noncanonical peptide discovery and HLA presentation.

The measured layout preserves panel positions while using the shared visual settings.
"""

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
from alphanovo.utils.figures.units import MM_PER_INCH, PT_PER_INCH
from experiments.dark_immunopeptidome import data, mpnst_dia, phase1_orfs
from experiments.dark_immunopeptidome.data import EXAMPLE_PEPTIDE
from experiments.dark_immunopeptidome.evidence import draw_evidence
from experiments.dark_immunopeptidome.logo import draw_logo
from experiments.dark_immunopeptidome.tables import MAPPED

IFNG = "IFNγ"  # noqa: RUF001


FLOW_LABELS = {"control": "control", "library": "+ library", "ILWPVEITL": EXAMPLE_PEPTIDE}

SMALL = plot_settings.font_sizes["medium"]
LW = plot_settings.linewidths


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
    ax.legend(loc="upper left", **plot_settings.legend["compact"])


def _draw_contour(ax: Axes, cytometry: dict) -> None:
    """Place the recorded contour display inside the compact workflow."""
    display = cytometry["sorting_display"]
    height = ax.get_position().height * ax.figure.get_figheight() * MM_PER_INCH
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
    label_gap = compact_size * MM_PER_INCH / PT_PER_INCH * 1.35 / height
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


def _limits(values: np.ndarray, threshold: float) -> tuple[float, float]:
    """Include every observation, zero and the binder threshold with point clearance."""
    low = min(float(values.min()), 0.0)
    high = max(float(values.max()), threshold)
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
    clearance = SMALL / 3 * fig.dpi / PT_PER_INCH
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
    lower.set_xticks([0.19, 1.19, 2.19, 3.19], counts.line.drop_duplicates().tolist())
    lower.tick_params(axis="x", pad=10.5)
    sign_y = -0.02 - SMALL * 0.75 / PT_PER_INCH * fig.dpi / lower.bbox.height
    for pos, condition in zip(locations, counts.condition, strict=True):
        lower.text(pos, sign_y, condition, transform=lower.get_xaxis_transform(), ha="center", va="top")
    lower.text(-0.32, sign_y, IFNG, transform=lower.get_xaxis_transform(), ha="right", va="top")
    upper.set_title("MPNST HLA-I peptides")
    fig.canvas.draw()
    label_x = min(ax.yaxis.label.get_position()[0] for ax in (upper, lower))
    for ax in (upper, lower):
        ax.yaxis.labelpad += (ax.yaxis.label.get_position()[0] - label_x) * PT_PER_INCH / fig.dpi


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


def _draw_ranked_screen(ax: Axes, screen: pd.DataFrame, threshold: float) -> pd.DataFrame:
    binder = screen.is_binder
    for mask, color in ((~binder, MUTED), (binder, BLUE)):
        ax.scatter(screen.loc[mask, "rank"], screen.loc[mask, "weighted_log2fc"], s=3, c=[color], linewidths=0)
    labels = {"YLDPAQQNL": "ZNF731P", EXAMPLE_PEPTIDE: "ABL1 intORF"}
    named = screen[screen.peptide.isin(labels)].sort_values("rank")
    _rings(ax, named["rank"], named.weighted_log2fc)
    for i, row in enumerate(named.itertuples()):
        ax.annotate(
            f"{row.peptide}\n{labels[row.peptide]}",
            (row.rank, row.weighted_log2fc),
            xytext=(0.58, 0.60 - i * 0.24),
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
        ylim=_limits(screen.weighted_log2fc.to_numpy(), threshold),
        xticks=[1, len(screen)],
        yticks=[0, 2, 4],
        xlabel="peptide rank",
        ylabel="weighted log₂FC",
    )
    ax.text(
        1.02,
        0.95,
        f"{int(binder.sum())}/{len(screen)} binders",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=BLUE,
    )
    ax.set_title("EpiScan response")
    return named


def _draw_replicate_screen(ax: Axes, screen: pd.DataFrame, named: pd.DataFrame, threshold: float) -> None:
    binder = screen.is_binder
    for mask, color in ((~binder, MUTED), (binder, BLUE)):
        ax.scatter(screen.loc[mask, "replicate_1"], screen.loc[mask, "replicate_2"], s=3, c=[color], linewidths=0)
    ax.axhline(0, c=MUTED, lw=LW["small"], ls=":")
    ax.axvline(0, c=MUTED, lw=LW["small"], ls=":")
    limits = _limits(screen[["replicate_1", "replicate_2"]].to_numpy(), threshold)
    ax.set(
        xlim=limits, ylim=limits, xticks=[-1, 0, 2, 4], yticks=[-1, 0, 2, 4], xlabel="replicate 1", ylabel="replicate 2"
    )
    _rings(ax, named.replicate_1, named.replicate_2)
    positions = {"YLDPAQQNL": (0.03, 0.80), EXAMPLE_PEPTIDE: (0.96, 0.12)}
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
                "arrowstyle": "-",
                "color": INK,
                "lw": LW["small"],
                "shrinkA": 1,
                "shrinkB": 2,
                "relpos": (1, 0.5) if above else (0, 0.5),
            },
        )
    ax.set_title(f"screen replicates (n = {len(screen)})")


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
    padding = SMALL / 3 * ax.figure.dpi / PT_PER_INCH
    right = max(
        bar.get_width() / (1 - (label.get_window_extent(renderer).width + 2 * padding) / ax.bbox.width)
        for bar, label in zip(ax.patches, ax.texts, strict=True)
    )
    ax.set_xlim(0, right)


def legend_layers(response: pd.DataFrame, geometry: dict) -> list[dict]:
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
                **(plot_settings.legend["compact"] if name == "cterm_residue_classes" else {}),
            ),
        }
        for name, (size, anchor) in geometry.items()
    ]


def render(  # noqa: PLR0913
    output_dir: Path,
    tables: dict,
    cytometry: dict,
    rna_values: pd.DataFrame,
    evidence: dict,
    motif: pd.DataFrame,
    layout_settings: dict,
    binder_threshold: float,
) -> dict:
    """Draw the approved arrangement and reject content extending beyond its canvas."""
    stem = "figure_6"
    matrix = tables["mpnst_detections"]
    totals = {name: int(matrix.population.eq(name).sum()) for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)}
    screen = tables["screen_reidentified"]
    positive_nonamers = len(data.binder_nonamers(screen))
    fig = plt.figure(figsize=np.array(layout_settings["size_mm"]) / MM_PER_INCH, dpi=plot_settings.export["dpi"])
    axes = {
        name: fig.add_axes(box)
        for name, box in layout_settings["plot_boxes"].items()
        if name not in layout_settings["legend_geometry"]
    }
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
    selected = tables["response_screen"]
    named = _draw_ranked_screen(axes["ranked"], selected, binder_threshold)
    _draw_replicate_screen(axes["replicates"], selected, named, binder_threshold)
    _flow(axes["pulsing"], "i", cytometry)
    axes["pulsing"].set_title(f"{EXAMPLE_PEPTIDE} pulsing")
    _draw_motifs(axes["motif"], motif, positive_nonamers)
    draw_evidence(axes, evidence, layout_settings)
    for name in ("sources", "recovery"):
        _fit_bar_labels(axes[name])
    for letter, x, y in layout_settings["panel_letters"]:
        fig.text(
            x,
            y,
            letter,
            va="bottom",
            **plot_settings.panel_label,
        )
    bounds = axes["schematic"].get_position().bounds
    width_mm, height_mm = fig.get_size_inches() * MM_PER_INCH
    layout = {
        "size_mm": [width_mm, height_mm],
        "schematic_box_mm": [bounds[0] * width_mm, bounds[1] * height_mm, bounds[2] * width_mm, bounds[3] * height_mm],
        "legend_boxes_mm": {
            name: (
                np.array(Bbox.from_bounds(*layout_settings["plot_boxes"][name]).bounds)
                * [width_mm, height_mm, width_mm, height_mm]
            ).tolist()
            for name in layout_settings["legend_geometry"]
        },
    }
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        box = ax.get_tightbbox(renderer)
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
            raise ValueError(f"Plot extends outside canvas: {box.bounds}")
    fig.savefig(
        output_dir / f"{stem}_plots.pdf",
        dpi=plot_settings.export["dpi"],
        bbox_inches=plot_settings.export["bbox_inches"],
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
    logger.info(
        "{}: {} screened peptides, {} binders, {} positive nonamers",
        stem,
        len(screen),
        int(screen.is_binder.sum()),
        positive_nonamers,
    )
    return layout
