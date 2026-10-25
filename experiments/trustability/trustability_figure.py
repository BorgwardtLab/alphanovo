"""Render Figure 3 from recorded evidence with the shared publication drawing functions."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy.stats import gaussian_kde

from alphanovo.utils.figures.calibration import calibration_tile
from alphanovo.utils.figures.colors import (
    ANNOTATION_COLOR,
    DENSITY_MAX_COLOR,
    ENTRAPMENT_COLOR,
    ESTIMATOR_STYLE,
    INK,
    MUTED,
    POPULATION_COLORS,
    SCHEMATIC_FILL,
)
from alphanovo.utils.figures.config import load_config
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style, save_figure
from alphanovo.utils.figures.spectra import draw_chromatograms, draw_mass_errors, draw_mirror, prepare_mirror
from alphanovo.utils.figures.units import MM_PER_INCH

SMALL = plot_settings.font_sizes["small"]
LW = plot_settings.linewidths
ARROW = {"arrowstyle": "-|>", "color": INK, "linewidth": LW["medium"], "mutation_scale": 4, "shrinkA": 0, "shrinkB": 0}


def panel_h_rt(ax: plt.Axes, table: pd.DataFrame) -> None:
    """Compare median observed RT with the original library prediction, before run calibration."""
    canonical = table.loc[table.side.eq("canonical")]
    additional = table.loc[table.side.eq("appended")]
    ax.hexbin(
        canonical.library_rt,
        canonical.rt,
        gridsize=44,
        cmap=LinearSegmentedColormap.from_list("Greys capped", ["white", DENSITY_MAX_COLOR]),
        bins="log",
        mincnt=1,
        linewidths=0,
        rasterized=True,
    )
    ax.scatter(
        additional.library_rt,
        additional.rt,
        color=POPULATION_COLORS["appended"],
        s=plot_settings.marker_areas["small"],
        linewidths=0,
        alpha=0.35,
        rasterized=True,
    )
    ax.set_xlabel("predicted RT (library units)")
    ax.set_ylabel("observed RT (min)")
    for row, (subset, side, label) in enumerate(
        ((canonical, "canonical", "canonical"), (additional, "appended", "additional"))
    ):
        ax.annotate(
            f"{label} r={subset.rt.corr(subset.library_rt):.3f} (n={len(subset):,})",
            (0.97, 0.03 + 0.09 * (1 - row)),
            xycoords="axes fraction",
            fontsize=SMALL,
            color=ANNOTATION_COLOR if side == "canonical" else POPULATION_COLORS[side],
            ha="right",
        )


def panel_i_fragment_agreement(ax: plt.Axes, table: pd.DataFrame, legend: dict) -> None:
    """Draw the measured-versus-predicted correlation density reflected about r = 1."""
    grid = np.linspace(0, 1, 200)
    for side, label in (("canonical", "canonical"), ("appended", "additional")):
        values = table.loc[table.side.eq(side), "pearson"].dropna().to_numpy()
        kde = gaussian_kde(np.concatenate([values, 2 - values]))
        ax.plot(
            grid,
            2 * kde(grid),
            color=POPULATION_COLORS[side],
            label=f"{label} median r={np.median(values):.2f} (n={len(values):,})",
        )
    ax.set_xlabel("Pearson r, DIA-observed vs\npredicted fragments")
    ax.set_ylabel("density")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.legend(**legend, **plot_settings.legend["compact"])


def panel_j_cv(ax: plt.Axes, table: pd.DataFrame) -> None:
    """Draw within-condition CV with quartile boxes and 5th/95th percentile whiskers."""
    groups = [table.loc[table.side.eq(side), "cv_pct"].to_numpy() for side in ("canonical", "appended")]
    parts = ax.violinplot(groups, showmedians=False, showextrema=False, widths=0.7)
    for body, side in zip(parts["bodies"], ("canonical", "appended"), strict=True):
        body.set_facecolor(POPULATION_COLORS[side])
        body.set_edgecolor("none")
        body.set_alpha(0.5)
    ax.boxplot(
        groups,
        positions=[1, 2],
        widths=0.06,
        showfliers=False,
        showcaps=False,
        whis=(5, 95),
        patch_artist=True,
        boxprops={"facecolor": "white", "linewidth": LW["medium"], "edgecolor": ANNOTATION_COLOR},
        whiskerprops={"linewidth": LW["medium"], "color": ANNOTATION_COLOR},
        medianprops={"linewidth": LW["medium"], "color": INK},
    )
    ax.set_xticks(
        [1, 2],
        [
            f"{label}\nmedian {np.median(values):.0f}%, n = {len(values):,}"
            for label, values in zip(("canonical", "additional"), groups, strict=True)
        ],
    )
    ax.set_ylabel("CV (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}%")


def panel_g_sequence_coverage(ax: plt.Axes, table: pd.DataFrame, legend: dict) -> None:
    """Draw bond coverage with each population normalized to its own precursor count."""
    edges = np.linspace(0, 1, 11)
    for side, label in (("canonical", "canonical"), ("appended", "additional")):
        values = table.loc[table.side.eq(side), "coverage"].to_numpy()
        ax.hist(
            values,
            bins=edges,
            weights=np.full(len(values), 1 / len(values)),
            histtype="step",
            color=POPULATION_COLORS[side],
            linewidth=LW["large"],
            label=f"{label} median {np.median(values):.0%} (n={len(values):,})",
        )
    ax.set_xlabel("sequence coverage")
    ax.set_ylabel("fraction of precursors")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.legend(**legend, **plot_settings.legend["compact"])


def panel_f_evidence(axes: dict, inputs: dict, layout: dict) -> None:
    """Draw the selected DIA mirror, mass errors and co-elution from the same extraction."""
    fragments = pd.read_csv(inputs["example_fragments"])
    record = json.loads(inputs["example_record"].read_text())
    mirror, ppm, xic = (axes[name] for name in ("mirror", "ppm", "xic"))
    draw_mirror(mirror, prepare_mirror(fragments), record["sequence"], layout["fragment_label_offsets_pt"])
    mirror.set_ylim(-1.4, 2.0)
    mirror.set_ylabel("Intensity (a.u.)")
    mirror.tick_params(labelbottom=False)
    mirror.annotate("Observed DIA", (0.98, 1.01), xycoords="axes fraction", fontsize=SMALL, ha="right", va="bottom")
    mirror.annotate(
        "AlphaPeptDeep predicted", (0.98, 0.03), xycoords="axes fraction", fontsize=SMALL, ha="right", va="bottom"
    )
    mirror.annotate(
        f"PEP {record['pep']:.0e}\nr = {record['mirror_pearson']:.2f}",
        layout["evidence_note_position"],
        xycoords="axes fraction",
        fontsize=SMALL,
        va="top",
        color=ANNOTATION_COLOR,
    )
    draw_mass_errors(ppm, fragments, mirror.get_xlim())
    ppm.set_ylim(-10, 10)
    draw_chromatograms(xic, pd.read_csv(inputs["example_xic"]), fragments, layout["xic_legend"])


def _box(  # noqa: PLR0913
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    edge: str,
    face: str = "white",
    lw: float | None = None,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.004",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw or LW["medium"],
            mutation_aspect=ax.get_window_extent().width / ax.get_window_extent().height,
            zorder=zorder,
        )
    )


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=ARROW, zorder=5)


def _square(  # noqa: PLR0913
    ax: plt.Axes,
    x: float,
    y: float,
    color: str,
    alpha: float = 1.0,
    edge: str = "none",
    size: float = np.sqrt(plot_settings.marker_areas["small"]),
) -> None:
    ax.plot(
        [x],
        [y],
        marker="s",
        markersize=size,
        markerfacecolor=color,
        markeredgecolor=edge,
        markeredgewidth=LW["medium"],
        alpha=alpha,
        zorder=4,
        linestyle="none",
    )


def _row(ax: plt.Axes, xs: np.ndarray, y: float, colors: list[str], alphas: list[float] | None = None) -> None:
    alphas = alphas or [1.0] * len(xs)
    for x, color, alpha in zip(xs, colors, alphas, strict=True):
        _square(ax, x, y, color, alpha)


def panel_a_entrapment(ax: plt.Axes) -> None:
    """Mix, search blind, cut, count."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    xs = np.linspace(0.06, 0.165, 6)
    _row(ax, xs, 0.66, [POPULATION_COLORS["appended"]] * 6)
    _row(ax, xs, 0.36, [ENTRAPMENT_COLOR] * 6)
    ax.text(
        xs.mean(),
        0.76,
        "candidate peptides",
        fontsize=SMALL,
        color=POPULATION_COLORS["appended"],
        ha="center",
        va="bottom",
    )
    ax.text(
        xs.mean(),
        0.26,
        "entrapment peptides\nabsent by construction",
        fontsize=SMALL,
        color=ENTRAPMENT_COLOR,
        ha="center",
        va="top",
    )
    ax.text(xs.mean(), 0.51, "+", fontsize=plot_settings.font_sizes["large"], color=INK, ha="center", va="center")
    _arrow(ax, 0.19, 0.51, 0.225, 0.51)

    bx0, bw = 0.23, 0.115
    _box(ax, bx0, 0.28, bw, 0.46, INK, face=SCHEMATIC_FILL, lw=LW["small"])
    ax.text(bx0 + bw / 2, 0.78, "search engine", fontsize=SMALL, color=INK, ha="center", va="bottom")
    inner = np.linspace(bx0 + 0.016, bx0 + bw - 0.016, 6)
    _row(ax, inner, 0.60, [MUTED] * 6)
    _row(ax, inner, 0.42, [MUTED] * 6)
    _arrow(ax, bx0 + bw + 0.004, 0.51, 0.385, 0.51)

    n_acc, n_rej = 11, 5
    ranked = np.linspace(0.40, 0.72, n_acc + n_rej)
    colors = [POPULATION_COLORS["appended"]] * n_acc + [
        ENTRAPMENT_COLOR,
        POPULATION_COLORS["appended"],
        ENTRAPMENT_COLOR,
        ENTRAPMENT_COLOR,
        ENTRAPMENT_COLOR,
    ]
    colors[6] = ENTRAPMENT_COLOR
    alphas = [1.0] * n_acc + [0.3] * n_rej
    _row(ax, ranked, 0.51, colors, alphas)
    cut = (ranked[n_acc - 1] + ranked[n_acc]) / 2
    ax.plot([cut, cut], [0.40, 0.64], color=INK, linewidth=LW["small"], linestyle="--", zorder=4)
    ax.text(cut, 0.68, "FDR threshold", fontsize=SMALL, color=INK, ha="center", va="bottom")
    ax.annotate(
        "",
        (ranked[-1], 0.36),
        (ranked[0], 0.36),
        arrowprops={"arrowstyle": "-|>", "color": MUTED, "linewidth": LW["small"], "mutation_scale": 3},
    )
    ax.text(ranked.mean(), 0.31, "search engine score", fontsize=SMALL, color=MUTED, ha="center", va="top")
    _arrow(ax, 0.745, 0.51, 0.78, 0.51)

    cx = 0.80
    ys = np.linspace(0.12, 0.88, n_acc)
    for y in ys[:-1]:
        _square(ax, cx, y, POPULATION_COLORS["appended"], size=np.sqrt(plot_settings.marker_areas["medium"]))
    _square(ax, cx, ys[-1], ENTRAPMENT_COLOR, size=np.sqrt(plot_settings.marker_areas["medium"]))
    ax.text(cx - 0.014, ys[-1], "provably wrong", fontsize=SMALL, color=ENTRAPMENT_COLOR, ha="right", va="center")
    bx = cx + 0.014
    ax.plot(
        [bx, bx + 0.008, bx + 0.008, bx],
        [ys[-1] - 0.035, ys[-1] - 0.035, ys[-1] + 0.035, ys[-1] + 0.035],
        color=INK,
        linewidth=LW["small"],
        zorder=4,
    )
    ax.text(bx + 0.016, ys[-1], "estimated FDP", fontsize=SMALL, color=INK, va="center")


def main(
    config: Path = typer.Option(
        Path(__file__).parents[1] / "dark_immunopeptidome/figures.yaml", exists=True, dir_okay=False
    ),
) -> None:
    """Write the configured Figure 3 PDF and 300 dpi PNG at their authored size."""
    cfg = load_config(config)
    layout, cfg = cfg["layout"]["figure3"], cfg["figure3"]
    output = cfg["outputs"]["figure"]
    output.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "render.log")
    plt.switch_backend("Agg")
    apply_panel_style()
    width, height = layout["size_mm"]
    fig = plt.figure(figsize=(width / MM_PER_INCH, height / MM_PER_INCH))
    axes = {
        name: fig.add_axes([x / width, 1 - (top + h) / height, w / width, h / height])
        for name, (x, top, w, h) in layout["plot_boxes_mm"].items()
    }
    panel_a_entrapment(axes["a"])
    sweep = pd.read_csv(cfg["inputs"]["calibration"])
    for letter, arm, evidence_filter in (
        ("b", "foreign", "none"),
        ("c", "shuffled", "none"),
        ("d", "foreign", "accept_list"),
        ("e", "shuffled", "accept_list"),
    ):
        estimators = ["lower_bound", "combined", "paired"] if arm == "shuffled" else ["lower_bound", "combined"]
        calibration_tile(axes[letter], sweep, arm, estimators, evidence_filter, "q_cut")
        axes[letter].set_title(
            f"{arm} entrapment" + (",\nper-peptide filter" if evidence_filter == "accept_list" else "")
        )
    tables = cfg["outputs"]["tables"]
    panel_g_sequence_coverage(
        axes["g"], pd.read_csv(tables / "panel_g_sequence_coverage.csv.gz"), layout["summary_legend"]
    )
    panel_h_rt(axes["h"], pd.read_csv(tables / "panel_h_rt.csv.gz"))
    panel_i_fragment_agreement(
        axes["i"], pd.read_csv(tables / "panel_i_fragment_agreement.csv.gz"), layout["summary_legend"]
    )
    panel_j_cv(axes["j"], pd.read_csv(tables / "panel_j_cv.csv.gz"))
    for letter, title in (
        ("g", "sequence coverage, MPNST HLA-I"),
        ("h", "retention time, MPNST HLA-I"),
        ("i", "fragment intensity agreement,\nMPNST HLA-I"),
        ("j", "quantification CV, repeat injections"),
    ):
        axes[letter].set_title(title)
    panel_f_evidence(axes, cfg["inputs"], layout)
    for letter, x, top in layout["panel_letters_mm"]:
        fig.text(
            x / width,
            1 - top / height,
            letter,
            fontsize=plot_settings.panel_label["size"],
            weight=plot_settings.panel_label["weight"],
            ha="left",
            va="top",
        )
    x, top = layout["evidence_title_mm"]
    fig.text(x / width, 1 - top / height, "MPNST HLA-I", ha="center", va="top")
    x, top = layout["estimator_legend_mm"]
    fig.legend(
        handles=[
            Line2D([], [], color=color, linestyle=ls, linewidth=LW["large"], label=label)
            for color, ls, label in ESTIMATOR_STYLE.values()
        ],
        ncols=3,
        loc="center",
        bbox_to_anchor=(x / width, 1 - top / height),
    )
    for extension in ("pdf", "png"):
        save_figure(fig, f"trustability_figure.{extension}", output)
    plt.close(fig)
    logger.info("Wrote Figure 3 to {} at {} x {} mm", output, width, height)


if __name__ == "__main__":
    typer.run(main)
