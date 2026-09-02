"""The trustability figure: one page at Nature Biotechnology artwork dimensions.

Every tile of ``trustability_figure.pdf`` is drawn here and assembled by :func:`main` into a
single matplotlib figure, so the PDF stays vector with editable text. Panel letters and column
titles are applied at assembly.

Inputs, all written by the scripts beside this one and read from this directory:

==============================  =============================  =====
File                            Written by                     Panel
==============================  =============================  =====
panel_bcde_calibration.csv      panel_bcde_calibration.py      b-e
panel_f_mirror.csv              panel_f_mirror.py              f
panel_f_mirror_receipt.json     panel_f_mirror.py              f
panel_f_dia_fragments.csv       panel_f_dia_evidence.py        f
panel_f_dia_xic.csv             panel_f_dia_evidence.py        f
panel_g_sequence_coverage.csv.gz   panel_g_sequence_coverage.py   g
panel_h_rt.csv.gz                  panel_hj_rt_cv.py              h
panel_i_fragment_agreement.csv.gz  panel_i_fragment_agreement.py  i
panel_j_cv.csv.gz                  panel_hj_rt_cv.py              j
==============================  =============================  =====

Calibration tiles follow Wen et al. (Nature Methods 22, 1454--1463, 2025): square percent
axes, the y = x reference, a marker at the 1% threshold with the value printed, and one tile
per entrapment kind with the estimators as curves. The evidence composite and the fragment
colouring follow alphaDIA (Nature Biotechnology 44, 1168--1177, 2026) figures 2j and 3f,g.
"""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv, to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy.stats import gaussian_kde

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import save_figure

PANEL_DIR = Path(__file__).resolve().parent
OUT_DIR = PANEL_DIR
DPI = 600
PAGE_W_MM, PAGE_H_MM = 183.0, 170.0
TILE_W_MM, TILE_H_MM = 109.0, 20.0
ASPECT = TILE_W_MM / TILE_H_MM

INK = "#1E2530"

MUTED = "#8A93A1"

BLUE = "#3682BA"

TEAL = "#5CB7AA"

RED = "#9E0142"

ORANGE = "#EE6445"

ESTIMATORS = {
    "lower_bound": (ORANGE, ":", "lower bound"),
    "combined": (BLUE, "-", "combined"),
    "paired": (TEAL, "--", "paired"),
}

CV_AXIS_MAX = 100.0

CALIBRATION_AXIS_MAX = 2.0

SMALL = plot_settings.font_sizes["small"]

LW = plot_settings.linewidths

SERIES_COLORS = {"b": BLUE, "y": ORANGE}


def _square_percent_axes(ax: plt.Axes) -> None:
    ax.set_box_aspect(1)
    ax.set_xlim(0, CALIBRATION_AXIS_MAX)
    ax.set_ylim(0, CALIBRATION_AXIS_MAX)
    ax.set_xticks([0, CALIBRATION_AXIS_MAX / 2, CALIBRATION_AXIS_MAX])
    ax.set_yticks([0, CALIBRATION_AXIS_MAX / 2, CALIBRATION_AXIS_MAX])
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:g}%")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}%")
    ax.set_xlabel("FDR threshold", fontsize=SMALL)
    ax.set_ylabel("estimated FDP", fontsize=SMALL)
    ax.tick_params(labelsize=SMALL)


def panel_bcde_calibration(
    ax: plt.Axes, sweep: pd.DataFrame, arm: str, estimators: list[str], evidence_filter: str = "none"
) -> None:
    subset = sweep[(sweep.evidence_filter == evidence_filter) & (sweep.q_cut <= 0.1) & (sweep.arm == arm)]
    ax.plot(
        [0, CALIBRATION_AXIS_MAX], [0, CALIBRATION_AXIS_MAX], color=INK, linestyle="--", linewidth=LW["small"], zorder=2
    )
    ax.axvline(1.0, color=MUTED, linestyle=":", linewidth=LW["small"], zorder=1)
    values = []
    for estimator in estimators:
        color, ls, _ = ESTIMATORS[estimator]
        mean = subset.groupby("q_cut")[estimator].mean()
        at_working = mean.loc[min(mean.index, key=lambda q: abs(q - 0.01))]
        ax.plot(mean.index * 100, mean.values, color=color, linestyle=ls, linewidth=LW["large"], zorder=3)
        values.append((at_working, color))
    for row, (at_working, color) in enumerate(sorted(values)):
        ax.annotate(
            f"{at_working:.2f}% at 1%",
            (0.15, 0.92 - 0.105 * row),
            xycoords="axes fraction",
            ha="left",
            fontsize=SMALL,
            color=color,
        )
    _square_percent_axes(ax)


def panel_h_rt(ax: plt.Axes) -> None:
    """Observed retention time against the library prediction in the MPNST HLA-I runs.

    The x axis is the AlphaPeptDeep value the search library carries, not the report's
    recalibrated prediction: DIA-NN fits the latter to each run, so it agrees with the
    observation by construction and would test nothing.

    One point per peptide and charge, the median over the runs it was accepted in, which is
    what ``panel_hj_rt_cv.py`` writes. The canonical side is a count density because at this
    size its points would bury the novel ones.
    """
    peptides = pd.read_csv(PANEL_DIR / "panel_h_rt.csv.gz").dropna(subset=["library_rt"])
    canonical = peptides[peptides.side == "canonical"]
    novel = peptides[peptides.side == "appended"]

    ax.hexbin(
        canonical.library_rt,
        canonical.rt,
        gridsize=44,
        cmap="Greys",
        bins="log",
        mincnt=1,
        linewidths=0,
        rasterized=True,
    )
    ax.plot(novel.library_rt, novel.rt, ".", color=BLUE, markersize=0.7, alpha=0.35, rasterized=True)
    ax.set_xlabel("predicted RT (library units)", fontsize=SMALL)
    ax.set_ylabel("observed RT (min)", fontsize=SMALL)
    for offset, (subset, color, label) in enumerate(((canonical, INK, "canonical"), (novel, BLUE, "novel"))):
        ax.annotate(
            f"{label} r={subset.rt.corr(subset.library_rt):.3f} (n={len(subset):,})",
            (0.97, 0.03 + 0.085 * (1 - offset)),
            xycoords="axes fraction",
            fontsize=SMALL,
            color=color,
            ha="right",
        )
    ax.tick_params(labelsize=SMALL)


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def fragment_ramp(n: int) -> list[str]:
    """One colour per fragment in m/z order, blue through green and yellow to orange.

    The hue runs the same way as the fragment legend of alphaDIA figure 3f, anchored on this
    figure's blue and orange instead of that paper's endpoints.
    """
    h0, s0, v0 = rgb_to_hsv(to_rgb(BLUE))
    h1, s1, v1 = rgb_to_hsv(to_rgb(ORANGE))
    colors = []
    for t in np.linspace(0, 1, n):
        hue = h0 + t * (h1 - h0)
        dip = np.sin(np.pi * t)
        colors.append(
            to_hex(hsv_to_rgb((hue, (s0 + t * (s1 - s0)) * (1 - 0.1 * dip), (v0 + t * (v1 - v0)) * (1 - 0.18 * dip))))
        )
    return colors


def _ion_label(series: str, number: int, charge: int) -> str:
    charge_mark = "^{2{+}}" if charge == 2 else ""
    return f"${series}_{{{number}}}{charge_mark}$"


def _sequence_coverage(ax: plt.Axes, sequence: str, measured: pd.DataFrame) -> None:
    """The peptide sequence with fragment-coverage brackets, alphaDIA figure 1f style.

    A b_i bracket opens above the backbone gap after residue i, a y_j bracket below the gap
    before the last j residues, each in its series colour.
    """
    # A long sequence shifts left so its coverage brackets clear the top-right corner label.
    step = min(0.036, 0.58 / max(len(sequence), 1))
    center = 0.5 if len(sequence) <= 14 else 0.40
    xs = [center + (i - (len(sequence) - 1) / 2) * step for i in range(len(sequence))]
    for x, letter in zip(xs, sequence, strict=True):
        ax.text(x, 0.87, letter, transform=ax.transAxes, fontsize=SMALL, ha="center", va="center", color=INK)
    covered = {(row.series, int(row.number)) for row in measured.itertuples()}
    for series, sign, base in (("b", 1, 0.915), ("y", -1, 0.825)):
        for gap in range(1, len(sequence)):
            number = gap if series == "b" else len(sequence) - gap
            if (series, number) not in covered:
                continue
            x = (xs[gap - 1] + xs[gap]) / 2
            arm = -0.012 if series == "b" else 0.012
            ax.plot(
                [x, x],
                [base, base + sign * 0.028],
                transform=ax.transAxes,
                color=SERIES_COLORS[series],
                linewidth=LW["small"],
                clip_on=False,
            )
            ax.plot(
                [x, x + arm],
                [base + sign * 0.028] * 2,
                transform=ax.transAxes,
                color=SERIES_COLORS[series],
                linewidth=LW["small"],
                clip_on=False,
            )


def panel_f_mirror(ax: plt.Axes) -> None:
    """Measured against library-predicted MS2 for the exemplar non-canonical-ORF peptide.

    The measured peaks come from the DDA spectrum AlphaNovo sequenced the peptide from; the
    predicted intensities are the ones the search library carried, so both halves are the
    artefacts the pipeline produced rather than a fresh prediction. Styled after alphaDIA
    figure 1f (Nature Biotechnology 44, 1168-1177): peaks coloured by ion series, mirrored
    about a dashed baseline, every measured peak labelled.
    """
    table = pd.read_csv(PANEL_DIR / "panel_f_mirror.csv")
    receipt = json.loads((PANEL_DIR / "panel_f_mirror_receipt.json").read_text())
    measured = table[table.source == "measured"]
    predicted = table[table.source == "predicted"]

    ax.axhline(0, color=MUTED, linewidth=LW["small"], linestyle="--")
    for frame, sign in ((measured, 1), (predicted, -1)):
        for series, group in frame.groupby("series"):
            ax.vlines(group.mz, 0, sign * group.intensity, colors=SERIES_COLORS[series], linewidth=LW["medium"])
    placed: list[tuple[float, float]] = []
    label_width, label_height = 46.0, 0.15
    for peak in measured.sort_values("mz").itertuples():
        if peak.charge != 1:
            continue
        y = peak.intensity + 0.03
        while any(abs(x0 - peak.mz) < label_width and abs(y0 - y) < label_height for x0, y0 in placed):
            y += label_height
        placed.append((peak.mz, y))
        ax.annotate(
            _ion_label(peak.series, int(peak.number), int(peak.charge)),
            (peak.mz, y),
            fontsize=SMALL,
            color=INK,
            ha="center",
            va="bottom",
        )
    _sequence_coverage(ax, receipt["sequence"], measured)
    ax.set_ylim(-1.4, 2.0)
    ax.set_xlim(0, 1.08 * table.mz.max())
    ax.set_yticks([1.0, 0.5, 0, -0.5, -1.0])
    ax.set_yticklabels(["1.0", "0.5", "0", "\u22120.5", "\u22121.0"], fontsize=SMALL)
    ax.set_xlabel("$m/z$", fontsize=SMALL)
    ax.set_ylabel("Intensity (a.u.)", fontsize=SMALL)
    ax.annotate("Observed", (0.98, 0.97), xycoords="axes fraction", fontsize=SMALL, ha="right", va="top", color=INK)
    ax.annotate(
        "AlphaPeptDeep predicted",
        (0.98, 0.03),
        xycoords="axes fraction",
        fontsize=SMALL,
        ha="right",
        va="bottom",
        color=INK,
    )
    ax.annotate(
        f"{receipt['gene']} ncORF\nPEP {receipt['pep']:.0e}\nr = {receipt['intensity_pearson']:.2f}",
        (0.02, 0.03),
        xycoords="axes fraction",
        fontsize=SMALL,
        va="bottom",
        color=MUTED,
    )
    _despine(ax)
    ax.tick_params(labelsize=SMALL)


def _parse_fragment_label(label: str) -> tuple[str, int, int]:
    """Split the toolkit's ``b2(+1)`` label into series, number and fragment charge."""
    series = label[0]
    number, charge = label[1:-1].split("(+")
    return series, int(number), int(charge)


def panel_f_ppm(ax: plt.Axes, fragments_csv: str, xlim: tuple[float, float]) -> None:
    """Per-fragment mass error at the XIC apex, alphaDIA figure 3g bottom strip."""
    fragments = pd.read_csv(PANEL_DIR / fragments_csv)
    for label, mz, ppm in zip(fragments.fragment, fragments.library_mz, fragments.apex_ppm, strict=True):
        series, _, _ = _parse_fragment_label(label)
        ax.plot([mz], [ppm], "o", color=SERIES_COLORS[series], markersize=2.0)
    ax.axhline(0, color=MUTED, linewidth=LW["small"], linestyle="--")
    ax.set_xlim(*xlim)
    ax.set_ylim(-10, 10)
    ax.set_yticks([-5, 0, 5])
    ax.set_yticklabels(["\u22125", "0", "5"], fontsize=SMALL)
    ax.set_xlabel("$m/z$", fontsize=SMALL)
    ax.set_ylabel("ppm", fontsize=SMALL)
    ax.tick_params(labelsize=SMALL)
    _despine(ax)


def panel_f_xic(ax: plt.Axes, xic_csv: str, *, legend: bool = False) -> None:
    """Fragment elution profiles from the DIA raw, alphaDIA figure 3f: one colour per fragment, ramped in m/z order.

    The legend hangs off the right edge of the axes and lists the fragments in the same m/z
    order as the ramp, one entry per trace.
    """
    xic = pd.read_csv(PANEL_DIR / xic_csv)
    fragments = pd.read_csv(PANEL_DIR / xic_csv.replace("_dia_xic.csv", "_dia_fragments.csv"))
    mz = dict(zip(fragments.fragment, fragments.library_mz, strict=True))
    ordered = sorted(xic.columns[1:], key=mz.__getitem__)
    handles = []
    for column, color in zip(ordered, fragment_ramp(len(ordered)), strict=True):
        (line,) = ax.plot(
            xic.rt_min,
            xic[column] / 1e4,
            color=color,
            linewidth=LW["small"],
            alpha=0.9,
            label=_ion_label(*_parse_fragment_label(column)),
        )
        handles.append(line)
    ax.set_xlabel("RT (min)", fontsize=SMALL)
    ax.set_ylabel("intensity ($10^4$)", fontsize=SMALL)
    ax.tick_params(labelsize=SMALL)
    _despine(ax)
    if legend:
        ax.legend(
            handles=handles,
            loc="center left",
            bbox_to_anchor=(1.04, 0.5),
            frameon=False,
            fontsize=SMALL,
            handlelength=1.4,
            labelspacing=0.3,
            borderpad=0,
            borderaxespad=0,
        )


def panel_i_fragment_agreement(ax: plt.Axes) -> None:
    """Measured-versus-library fragment intensity agreement per accepted precursor.

    The measured side is the XIC-integrated fragment intensity sliced from the DIA raw of
    each precursor's best-PEP run (alphadia-validate), so every accepted precursor enters -
    the same population as the retention-time panel. The curve is a Gaussian KDE reflected
    about r = 1, where the mass concentrates, so the boundary does not smear the peak outward.
    """
    table = pd.read_csv(PANEL_DIR / "panel_i_fragment_agreement.csv.gz")
    grid = np.linspace(0, 1, 200)
    for side, color, label in (("canonical", MUTED, "canonical"), ("appended", BLUE, "novel")):
        values = table.loc[table.side == side, "pearson"].dropna().to_numpy()
        kde = gaussian_kde(np.concatenate([values, 2 - values]))
        ax.plot(
            grid,
            2 * kde(grid),
            color=color,
            linewidth=LW["large"],
            label=f"{label} median r={np.median(values):.2f} (n={len(values):,})",
        )
    ax.set_xlabel("Pearson r, DIA-observed vs predicted fragments", fontsize=SMALL)
    ax.set_ylabel("density", fontsize=SMALL)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=SMALL, loc="upper left", handlelength=1.0, labelspacing=0.4)
    ax.tick_params(labelsize=SMALL)


def panel_j_cv(ax: plt.Axes) -> None:
    """Quantification CV across repeat injections of each MPNST well.

    Styled after alphaDIA figure 2j: violin with an inner quartile box, percent ticks, the
    median and n stated above each violin.
    """
    table = pd.read_csv(PANEL_DIR / "panel_j_cv.csv.gz")
    groups = [table.loc[table.side == side, "cv_pct"].dropna().to_numpy() for side in ("canonical", "appended")]
    parts = ax.violinplot(groups, showmedians=False, showextrema=False, widths=0.7)
    for body, color in zip(parts["bodies"], (MUTED, BLUE), strict=True):
        body.set_facecolor(color)
        body.set_alpha(0.6)
    ax.boxplot(
        groups,
        positions=[1, 2],
        widths=0.06,
        showfliers=False,
        whis=(5, 95),
        patch_artist=True,
        boxprops={"facecolor": "white", "linewidth": LW["small"], "edgecolor": INK},
        whiskerprops={"linewidth": LW["small"], "color": INK},
        capprops={"linewidth": 0},
        medianprops={"linewidth": LW["small"], "color": INK},
    )
    for index, values in enumerate(groups, start=1):
        ax.annotate(
            f"median CV: {np.median(values):.0f}%\nn = {len(values):,}",
            (index, 1.0),
            xytext=(0, -2),
            textcoords="offset points",
            xycoords=("data", "axes fraction"),
            fontsize=SMALL,
            color=INK,
            ha="center",
            va="top",
        )
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["canonical", "novel"], fontsize=SMALL)
    ax.set_ylabel("CV (%)", fontsize=SMALL)
    ax.set_ylim(0, CV_AXIS_MAX)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}%")
    _despine(ax)
    ax.tick_params(labelsize=SMALL)


def panel_g_sequence_coverage(ax: plt.Axes) -> None:
    """Sequence coverage of every accepted precursor, from the DIA raw slices.

    The metric is alphabase's ``sequence_coverage``: the share of the nAA - 1 cleavage
    positions carrying any observed fragment ion. It takes discrete values per peptide length,
    so the distribution is drawn as a histogram in 10% bins, each side normalised to its own
    precursor count.
    """
    table = pd.read_csv(PANEL_DIR / "panel_g_sequence_coverage.csv.gz")
    edges = np.linspace(0, 1, 11)
    for side, color, label in (("canonical", MUTED, "canonical"), ("appended", BLUE, "novel")):
        values = table.loc[table.side == side, "coverage"].to_numpy()
        ax.hist(
            values,
            bins=edges,
            weights=np.full(len(values), 1 / len(values)),
            histtype="step",
            color=color,
            linewidth=LW["large"],
            label=f"{label} median {np.median(values):.0%} (n={len(values):,})",
        )
    ax.set_xlabel("sequence coverage", fontsize=SMALL)
    ax.set_ylabel("fraction of precursors", fontsize=SMALL)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.legend(frameon=False, fontsize=SMALL, loc="upper left", handlelength=1.0, labelspacing=0.2)
    ax.tick_params(labelsize=SMALL)
    ax.tick_params(labelsize=SMALL)


FILL = "#F4F5F7"

ARROW = {"arrowstyle": "-|>", "color": INK, "linewidth": LW["medium"], "mutation_scale": 4, "shrinkA": 0, "shrinkB": 0}

SQUARE = 2.3

COLUMN_SQUARE = 2.9

REJECTED_ALPHA = 0.3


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
            mutation_aspect=ASPECT,
            zorder=zorder,
        )
    )


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=ARROW, zorder=5)


def _square(  # noqa: PLR0913
    ax: plt.Axes, x: float, y: float, color: str, alpha: float = 1.0, edge: str = "none", size: float = SQUARE
) -> None:
    ax.plot(
        [x],
        [y],
        marker="s",
        markersize=size,
        markerfacecolor=color,
        markeredgecolor=edge,
        markeredgewidth=0.7,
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
    _row(ax, xs, 0.66, [BLUE] * 6)
    _row(ax, xs, 0.36, [RED] * 6)
    ax.text(xs.mean(), 0.76, "candidate peptides", fontsize=SMALL, color=BLUE, ha="center", va="bottom")
    ax.text(
        xs.mean(),
        0.26,
        "entrapment peptides\nabsent by construction",
        fontsize=SMALL,
        color=RED,
        ha="center",
        va="top",
        linespacing=1.0,
    )
    ax.text(xs.mean(), 0.51, "+", fontsize=plot_settings.font_sizes["large"], color=INK, ha="center", va="center")
    _arrow(ax, 0.19, 0.51, 0.225, 0.51)

    bx0, bw = 0.23, 0.115
    _box(ax, bx0, 0.28, bw, 0.46, INK, face=FILL, lw=LW["small"])
    ax.text(bx0 + bw / 2, 0.78, "search engine", fontsize=SMALL, color=INK, ha="center", va="bottom")
    inner = np.linspace(bx0 + 0.016, bx0 + bw - 0.016, 6)
    _row(ax, inner, 0.60, [MUTED] * 6)
    _row(ax, inner, 0.42, [MUTED] * 6)
    _arrow(ax, bx0 + bw + 0.004, 0.51, 0.385, 0.51)

    n_acc, n_rej = 11, 5
    ranked = np.linspace(0.40, 0.72, n_acc + n_rej)
    colors = [BLUE] * n_acc + [RED, BLUE, RED, RED, RED]
    colors[6] = RED
    alphas = [1.0] * n_acc + [REJECTED_ALPHA] * n_rej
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
        _square(ax, cx, y, BLUE, size=COLUMN_SQUARE)
    _square(ax, cx, ys[-1], RED, size=COLUMN_SQUARE)
    ax.text(cx - 0.014, ys[-1], "provably wrong", fontsize=SMALL, color=RED, ha="right", va="center")
    bx = cx + 0.014
    ax.plot(
        [bx, bx + 0.008, bx + 0.008, bx],
        [ys[-1] - 0.035, ys[-1] - 0.035, ys[-1] + 0.035, ys[-1] + 0.035],
        color=INK,
        linewidth=LW["small"],
        zorder=4,
    )
    ax.text(bx + 0.016, ys[-1], "estimated FDP", fontsize=SMALL, color=INK, va="center")


def main() -> None:
    """Assemble the ten-tile double-column figure as one vector page."""
    sweep = pd.read_csv(PANEL_DIR / "panel_bcde_calibration.csv")

    fig = plt.figure(figsize=(PAGE_W_MM / 25.4, PAGE_H_MM / 25.4))
    grid = fig.add_gridspec(
        7,
        6,
        left=0.065,
        right=0.99,
        bottom=0.05,
        top=0.965,
        hspace=0.0,
        wspace=0.55,
        height_ratios=[0.72, 0.52, 1, 0.50, 1, 0.58, 1.4],
    )
    tiles = [
        (grid[0, :4], "a", panel_a_entrapment, ""),
        (
            grid[2, 0:2],
            "b",
            lambda ax: panel_bcde_calibration(ax, sweep, "foreign", ["lower_bound", "combined"]),
            "foreign entrapment",
        ),
        (
            grid[2, 2:4],
            "c",
            lambda ax: panel_bcde_calibration(ax, sweep, "shuffled", ["lower_bound", "combined", "paired"]),
            "shuffled entrapment",
        ),
        (
            grid[4, 0:2],
            "d",
            lambda ax: panel_bcde_calibration(
                ax, sweep, "foreign", ["lower_bound", "combined"], evidence_filter="accept_list"
            ),
            "foreign entrapment, per-peptide filter",
        ),
        (
            grid[4, 2:4],
            "e",
            lambda ax: panel_bcde_calibration(
                ax, sweep, "shuffled", ["lower_bound", "combined", "paired"], evidence_filter="accept_list"
            ),
            "shuffled entrapment, per-peptide filter",
        ),
        (grid[0, 4:6], "g", panel_g_sequence_coverage, "sequence coverage, MPNST HLA-I"),
        (grid[2, 4:6], "h", panel_h_rt, "retention time, MPNST HLA-I"),
        (
            grid[4, 4:6],
            "i",
            panel_i_fragment_agreement,
            "fragment intensity agreement, MPNST HLA-I",
        ),
        (grid[6, 4:6], "j", panel_j_cv, "quantification CV, repeat injections"),
    ]
    composite_axes = {}
    composites = [
        (grid[6, 0:4], "f", "panel_f", panel_f_mirror, "non-canonical ORF peptide, MPNST HLA-I"),
    ]
    lettered = []
    for cell, letter, draw_fn, title in tiles:
        ax = fig.add_subplot(cell)
        draw_fn(ax)
        ax.set_title(title, fontsize=SMALL, color=INK)
        lettered.append((ax, letter))

    for cell, letter, prefix, mirror_fn, title in composites:
        sub = cell.subgridspec(2, 3, height_ratios=[3, 1], width_ratios=[2.1, 1, 0.30], hspace=0.10, wspace=0.34)
        ax_mirror = fig.add_subplot(sub[0, 0])
        mirror_fn(ax_mirror)
        ax_mirror.set_title(title, fontsize=SMALL, color=INK)
        ax_mirror.set_xlabel("")
        ax_mirror.tick_params(labelbottom=False)
        ax_ppm = fig.add_subplot(sub[1, 0])
        panel_f_ppm(ax_ppm, f"{prefix}_dia_fragments.csv", ax_mirror.get_xlim())
        ax_xic = fig.add_subplot(sub[:, 1])
        panel_f_xic(ax_xic, f"{prefix}_dia_xic.csv", legend=True)
        lettered.append((ax_mirror, letter))
        composite_axes[letter] = (ax_mirror, ax_ppm)

    fig.canvas.draw()
    boxes = {letter: ax.get_position() for ax, letter in lettered}
    # The calibration squares are centred in cells wider than tall, so their drawn left edge
    # sits right of the grid margin; the f composite is indented to the same drawn edge.
    indent = boxes["b"].x0
    for ax in composite_axes["f"]:
        box = ax.get_position()
        ax.set_position([indent, box.y0, box.width - (indent - box.x0), box.height])
    boxes["f"] = composite_axes["f"][0].get_position()
    fig.legend(
        handles=[
            Line2D([], [], color=color, linestyle=ls, linewidth=1.2, label=label)
            for color, ls, label in ESTIMATORS.values()
        ],
        ncol=3,
        loc="center",
        bbox_to_anchor=(
            (boxes["d"].x0 + boxes["e"].x1) / 2,
            boxes["f"].y1 + 0.52 * (boxes["d"].y0 - boxes["f"].y1),
        ),
        frameon=False,
        fontsize=SMALL,
        handlelength=1.8,
        columnspacing=1.6,
    )
    for ax, letter in lettered:
        box = ax.get_position()
        fig.text(
            box.x0 - 0.042,
            box.y1 + 0.012,
            letter,
            fontsize=plot_settings.panel_label["size"],
            fontweight=plot_settings.panel_label["weight"],
            ha="left",
            va="bottom",
        )

    save_figure(fig, "trustability_figure.pdf", str(OUT_DIR))
    save_figure(fig, "trustability_figure.png", str(OUT_DIR), dpi=DPI)
    plt.close(fig)
    print(f"assembled {PAGE_W_MM}x{PAGE_H_MM} mm, vector PDF + {DPI} dpi PNG")


if __name__ == "__main__":
    main()
