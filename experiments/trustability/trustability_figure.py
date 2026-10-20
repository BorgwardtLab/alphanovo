"""Render the manuscript entrapment and MPNST evidence with shared drawing and styling."""

import json
from itertools import chain
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.stats import gaussian_kde

from alphanovo.utils.figures import layout, spectra
from alphanovo.utils.figures.colors import BLUE, INK, MUTED, MUTED_CMAP, RED
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from experiments.entrapment.calibration import (
    CALIBRATION_TILES,
    TILE_GAP_PT,
    calibration_tile,
    estimator_legend,
    tile_title,
)

MPNST_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/outputs")
ENTRAPMENT_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/entrapment")
PAGE_W_PT = plot_settings.preset_sizes["double"] / 25.4 * 72
PAGE_H_PT = plot_settings.max_figure_height_mm / 25.4 * 72
DPI = plot_settings.resolution["dpi"]
MEDIUM = plot_settings.font_sizes["medium"]
LARGE = plot_settings.font_sizes["large"]
WIDTHS = plot_settings.linewidths
ENTRAPMENT_COLOR = RED
PER_PEPTIDE_FILTER = "PEP ≤ 0.01"

# Page layout in points. Panel f is the widest content of the left column, so it sets the
# column width; the right column takes the rest of the page.
LEFT_COLUMN_PT = 280.0
COLUMN_GAP_PT = 14.0
ROW1_PT = 80.0
MIRROR_PT = 62.0
PPM_PT = 20.0
MIRROR_PPM_GAP_PT = 3.0
F_GAP_PT = 6.0
XIC_PT = 52.0
AXES_NAMES = ("a", "g", "b", "c", "h", "d", "e", "i", "mirror", "ppm", "xic", "j")
# Rows of letters, each level with the first title line of the named axes.
LETTER_ROWS = (("ag", "g"), ("bch", "b"), ("dei", "d"), ("fj", "mirror"))

# Panel a is drawn in points: candidate and entrapment peptides are squares at one pitch.
SQUARE_PT = 2.6
SQUARE_PITCH_PT = 6.0
BOX_PITCH_PT = 5.0
BLOCK_SQUARES = 6
N_ACCEPTED = 11
N_RANKED = 16
# Positions of entrapment peptides in the score ranking; the first N_ACCEPTED pass the threshold.
RANKED_ENTRAPMENT = frozenset({6, 11, 13, 14, 15})
REJECTED_ALPHA = 0.3
ROW_OFFSET_PT = 6.5
BOX_W_PT, BOX_H_PT = 36.0, 22.0
BOX_ROUNDING_PT = 2.0
BOX_ROW_OFFSET_PT = 4.5
BOX_FILL = "#F2F2F2"
LABEL_GAP_PT = 2.0
ARROW_GAP_PT = 2.0
MIN_ARROW_PT = 9.0
CUT_HALF_PT = 5.0
SCORE_OFFSET_PT = 6.0
BRACKET_W_PT = 1.5
BRACKET_HALF_PT = 2.0
BRACKET_CLEARANCE_PT = 1.5

CV_AXIS_MAX = 100.0


def _square(ax: plt.Axes, x: float, y: float, color: str, alpha: float = 1.0) -> None:
    ax.add_patch(
        Rectangle(
            (x - SQUARE_PT / 2, y - SQUARE_PT / 2), SQUARE_PT, SQUARE_PT, facecolor=color, edgecolor="none", alpha=alpha
        )
    )


def _arrow(  # noqa: PLR0913
    ax: plt.Axes, x0: float, x1: float, y: float, color: str = INK, width: float = WIDTHS["medium"]
) -> None:
    ax.annotate(
        "",
        (x1, y),
        (x0, y),
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "linewidth": width,
            "mutation_scale": 4,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def panel_a_entrapment(ax: plt.Axes, width: float, height: float) -> None:
    """Candidates and entrapment peptides are searched together; accepted entrapment hits estimate the FDP.

    The axes spans the cell in points with y running down, so squares, gaps and text share
    one scale. The drawing is centred on the cell height; the three arrows share the width
    the other elements leave.
    """
    ax.set_axis_off()
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    centre = height / 2
    candidate_label, entrapment_label = "Candidate peptides", "Entrapment peptides\nabsent by construction"
    block_x = max(layout.text_width(line, MEDIUM) for line in (candidate_label, *entrapment_label.split("\n"))) / 2
    block_right = block_x + (BLOCK_SQUARES - 1) / 2 * SQUARE_PITCH_PT + SQUARE_PT / 2
    column_x = (
        width - layout.text_width("Estimated FDP", MEDIUM) - 2 * BRACKET_CLEARANCE_PT - BRACKET_W_PT - SQUARE_PT / 2
    )
    fixed = BOX_W_PT + (N_RANKED - 1) * SQUARE_PITCH_PT + 1.5 * SQUARE_PT + 6 * ARROW_GAP_PT
    arrow = (column_x - block_right - fixed) / 3
    if arrow < MIN_ARROW_PT:
        raise ValueError(f"panel a needs {3 * (MIN_ARROW_PT - arrow):.1f} pt more width")

    block = block_x + SQUARE_PITCH_PT * (np.arange(BLOCK_SQUARES) - (BLOCK_SQUARES - 1) / 2)
    for x in block:
        _square(ax, x, centre - ROW_OFFSET_PT, BLUE)
        _square(ax, x, centre + ROW_OFFSET_PT, ENTRAPMENT_COLOR)
    ax.text(block_x, centre, "+", fontsize=LARGE, ha="center", va="center_baseline")
    ax.text(
        block_x,
        centre - ROW_OFFSET_PT - SQUARE_PT / 2 - LABEL_GAP_PT,
        candidate_label,
        color=BLUE,
        ha="center",
        va="bottom",
    )
    ax.text(
        block_x,
        centre + ROW_OFFSET_PT + SQUARE_PT / 2 + LABEL_GAP_PT,
        entrapment_label,
        color=ENTRAPMENT_COLOR,
        ha="center",
        va="top",
        multialignment="center",
    )

    box_left = block_right + 2 * ARROW_GAP_PT + arrow
    _arrow(ax, block_right + ARROW_GAP_PT, box_left - ARROW_GAP_PT, centre)
    ax.add_patch(
        FancyBboxPatch(
            (box_left, centre - BOX_H_PT / 2),
            BOX_W_PT,
            BOX_H_PT,
            boxstyle=f"round,pad=0,rounding_size={BOX_ROUNDING_PT}",
            facecolor=BOX_FILL,
            edgecolor=INK,
            linewidth=WIDTHS["small"],
        )
    )
    box_centre = box_left + BOX_W_PT / 2
    ax.text(box_centre, centre - BOX_H_PT / 2 - LABEL_GAP_PT, "Search engine", ha="center", va="bottom")
    for x in box_centre + BOX_PITCH_PT * (np.arange(BLOCK_SQUARES) - (BLOCK_SQUARES - 1) / 2):
        _square(ax, x, centre - BOX_ROW_OFFSET_PT, MUTED)
        _square(ax, x, centre + BOX_ROW_OFFSET_PT, MUTED)

    first = box_left + BOX_W_PT + 2 * ARROW_GAP_PT + arrow + SQUARE_PT / 2
    _arrow(ax, box_left + BOX_W_PT + ARROW_GAP_PT, first - SQUARE_PT / 2 - ARROW_GAP_PT, centre)
    ranked = first + SQUARE_PITCH_PT * np.arange(N_RANKED)
    for index, x in enumerate(ranked):
        color = ENTRAPMENT_COLOR if index in RANKED_ENTRAPMENT else BLUE
        _square(ax, x, centre, color, 1.0 if index < N_ACCEPTED else REJECTED_ALPHA)
    cut = (ranked[N_ACCEPTED - 1] + ranked[N_ACCEPTED]) / 2
    ax.plot(
        [cut, cut],
        [centre - CUT_HALF_PT, centre + CUT_HALF_PT],
        color=INK,
        linewidth=WIDTHS["small"],
        linestyle="--",
    )
    ax.text(cut, centre - CUT_HALF_PT - LABEL_GAP_PT / 2, "FDR threshold", ha="center", va="bottom")
    score_y = centre + SCORE_OFFSET_PT
    _arrow(ax, ranked[0] - SQUARE_PT / 2, ranked[-1] + SQUARE_PT / 2, score_y, MUTED, WIDTHS["small"])
    ax.text(ranked.mean(), score_y + LABEL_GAP_PT / 2, "Search engine score", color=MUTED, ha="center", va="top")

    _arrow(ax, ranked[-1] + SQUARE_PT / 2 + ARROW_GAP_PT, column_x - SQUARE_PT / 2 - ARROW_GAP_PT, centre)
    column = centre + SQUARE_PITCH_PT * (np.arange(N_ACCEPTED) - (N_ACCEPTED - 1) / 2)
    for index, y in enumerate(column):
        _square(ax, column_x, y, ENTRAPMENT_COLOR if index == 0 else BLUE)
    top = column[0]
    ax.text(
        column_x - SQUARE_PT / 2 - LABEL_GAP_PT,
        top,
        "Known false",
        color=ENTRAPMENT_COLOR,
        ha="right",
        va="center_baseline",
    )
    bracket = column_x + SQUARE_PT / 2 + BRACKET_CLEARANCE_PT
    ax.plot(
        [bracket, bracket + BRACKET_W_PT, bracket + BRACKET_W_PT, bracket],
        [top - BRACKET_HALF_PT, top - BRACKET_HALF_PT, top + BRACKET_HALF_PT, top + BRACKET_HALF_PT],
        color=INK,
        linewidth=WIDTHS["small"],
    )
    ax.text(bracket + BRACKET_W_PT + BRACKET_CLEARANCE_PT, top, "Estimated FDP", ha="left", va="center_baseline")


def panel_g_sequence_coverage(ax: plt.Axes, data_dir: Path) -> None:
    """Sequence coverage of every accepted precursor, from the DIA raw slices.

    The metric is alphabase's ``sequence_coverage``: the share of the nAA - 1 cleavage
    positions carrying any observed fragment ion. It takes discrete values per peptide length,
    so the distribution is drawn as a histogram in 10% bins, each side normalised to its own
    precursor count.
    """
    table = pd.read_csv(data_dir / "panel_g_sequence_coverage.csv.gz")
    edges = np.linspace(0, 1, 11)
    for side, color, label in (("canonical", MUTED, "canonical"), ("appended", BLUE, "noncanonical")):
        values = table.loc[table.side == side, "coverage"].to_numpy()
        ax.hist(
            values,
            bins=edges,
            weights=np.full(len(values), 1 / len(values)),
            histtype="step",
            color=color,
            linewidth=WIDTHS["large"],
            label=f"{label} median {np.median(values):.0%} (n={len(values):,})",
        )
    ax.set_xlabel("sequence coverage")
    ax.set_ylabel("fraction of\nprecursors")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98))
    ax.set_title("sequence coverage, MPNST HLA-I")


def panel_h_rt(ax: plt.Axes, data_dir: Path) -> None:
    """Observed retention time against the library prediction in the MPNST HLA-I runs.

    The x axis is the AlphaPeptDeep value the search library carries, not the report's
    recalibrated prediction: DIA-NN fits the latter to each run, so it agrees with the
    observation by construction and would test nothing.

    One point per peptide and charge, the median over the runs it was accepted in, which is
    what ``panel_hj_rt_cv.py`` writes. The canonical side is a count density because at this
    size its points would bury the noncanonical ones.
    """
    peptides = pd.read_csv(data_dir / "panel_h_rt.csv.gz").dropna(subset=["library_rt"])
    canonical = peptides[peptides.side == "canonical"]
    noncanonical = peptides[peptides.side == "appended"]

    ax.hexbin(
        canonical.library_rt,
        canonical.rt,
        gridsize=44,
        cmap=MUTED_CMAP,
        bins="log",
        mincnt=1,
        linewidths=0,
        rasterized=True,
    )
    ax.plot(noncanonical.library_rt, noncanonical.rt, ".", color=BLUE, markersize=0.7, rasterized=True)
    ax.set_xlabel("predicted RT (library units)")
    ax.set_ylabel("observed RT (min)")
    for offset, (subset, color, label) in enumerate(
        ((canonical, INK, "canonical"), (noncanonical, BLUE, "noncanonical"))
    ):
        ax.annotate(
            f"{label} r={subset.rt.corr(subset.library_rt):.3f} (n={len(subset):,})",
            (0.97, 0.03 + 0.085 * (1 - offset)),
            xycoords="axes fraction",
            color=color,
            ha="right",
        )
    ax.set_title("retention time, MPNST HLA-I")


def panel_i_fragment_agreement(ax: plt.Axes, data_dir: Path) -> None:
    """Measured-versus-library fragment intensity agreement per accepted precursor.

    The measured side is the XIC-integrated fragment intensity sliced from the DIA raw of
    each precursor's best-PEP run (alphadia-validate), so every accepted precursor enters -
    the same population as the retention-time panel. The curve is a Gaussian KDE reflected
    about r = 1, where the mass concentrates, so the boundary does not smear the peak outward.
    """
    table = pd.read_csv(data_dir / "panel_i_fragment_agreement.csv.gz")
    grid = np.linspace(0, 1, 200)
    for side, color, label in (("canonical", MUTED, "canonical"), ("appended", BLUE, "noncanonical")):
        values = table.loc[table.side == side, "pearson"].dropna().to_numpy()
        kde = gaussian_kde(np.concatenate([values, 2 - values]))
        ax.plot(
            grid,
            2 * kde(grid),
            color=color,
            linewidth=WIDTHS["large"],
            label=f"{label} median r={np.median(values):.2f} (n={len(values):,})",
        )
    ax.set_xlabel("Pearson r, DIA-observed vs predicted fragments")
    ax.set_ylabel("density")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98))
    ax.set_title("fragment intensity agreement, MPNST HLA-I")


def panel_j_cv(ax: plt.Axes, data_dir: Path) -> None:
    """Quantification CV across repeat injections of each MPNST well.

    Styled after alphaDIA figure 2j: violin with an inner quartile box, percent ticks, the
    median and n stated above each violin.
    """
    table = pd.read_csv(data_dir / "panel_j_cv.csv.gz")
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
        boxprops={"facecolor": "white", "linewidth": WIDTHS["small"], "edgecolor": INK},
        whiskerprops={"linewidth": WIDTHS["small"], "color": INK},
        capprops={"linewidth": 0},
        medianprops={"linewidth": WIDTHS["small"], "color": INK},
    )
    ax.set_xticks([1, 2])
    ax.set_xticklabels(
        [
            f"{label}\nmedian {np.median(values):.0f}%, n = {len(values):,}"
            for label, values in zip(("canonical", "noncanonical"), groups, strict=True)
        ],
    )
    ax.set_ylabel("CV (%)")
    ax.set_ylim(0, CV_AXIS_MAX)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}%")
    ax.set_title("quantification CV, repeat injections")


def draw_evidence(axes: dict, fragments: pd.DataFrame, xic: pd.DataFrame, receipt: dict) -> None:
    """Arrange the DIA extraction using the shared fragment drawing."""
    mirror, ppm, chromatograms = (axes[name] for name in ("mirror", "ppm", "xic"))
    spectra.draw_mirror(mirror, fragments)
    mirror.set(
        xlim=(0, 1.08 * fragments.mz.max()), ylim=(-1.4, 2.0), yticks=[-1, -0.5, 0, 0.5, 1], ylabel="intensity (a.u.)"
    )
    mirror.tick_params(labelbottom=False)
    mirror.set_title(f"unassigned peptide, MPNST HLA-I\nPEP {receipt['pep']:.0e}; r = {receipt['mirror_pearson']:.2f}")
    mirror.annotate("DIA", (0.02, 0.98), xycoords="axes fraction", ha="left", va="top")
    mirror.annotate("AlphaPeptDeep predicted", (0.98, 0.03), xycoords="axes fraction", ha="right", va="bottom")
    spectra.draw_mass_errors(ppm, fragments.rename(columns={"mz": "library_mz"}))
    ppm.set(xlim=mirror.get_xlim(), ylim=(-10, 10), yticks=[-5, 0, 5], xlabel="m/z", ylabel="ppm")
    spectra.draw_chromatograms(chromatograms, xic, fragments.rename(columns={"mz": "library_mz"}))


def _layout(fig: plt.Figure, axes: dict[str, plt.Axes], legend: plt.Artist) -> tuple[dict, tuple, dict]:
    """Axes boxes, legend centre and letter positions in points that fit the measured decorations."""
    dec = {name: layout.decorations_pt(axes[name]) for name in AXES_NAMES if name != "a"}
    left_dec, top_dec, right_dec, bottom_dec = (
        {name: values[index] for name, values in dec.items()} for index in range(4)
    )
    lead = layout.letter_lead(fig)
    _, legend_top_edge, _, legend_bottom_edge = layout.extent_pt(fig, [legend])
    legend_h = legend_bottom_edge - legend_top_edge

    def most(values: dict, names: str) -> float:
        return max(values[name] for name in names.split())

    row2_title = ROW1_PT + layout.ROW_GAP_PT + lead
    fixed = (
        row2_title
        + most(top_dec, "b c")
        + most(bottom_dec, "b c h")
        + layout.ROW_GAP_PT
        + lead
        + most(top_dec, "d e")
        + most(bottom_dec, "d e")
        + layout.LEGEND_GAP_PT
        + legend_h
        + layout.ROW_GAP_PT
        + lead
        + top_dec["mirror"]
        + MIRROR_PT
        + MIRROR_PPM_GAP_PT
        + PPM_PT
        + most(bottom_dec, "ppm xic")
    )
    side = (PAGE_H_PT - fixed) / 2
    tile2_top = row2_title + most(top_dec, "b c")
    row3_title = tile2_top + side + most(bottom_dec, "b c h") + layout.ROW_GAP_PT + lead
    tile3_top = row3_title + most(top_dec, "d e")
    legend_top = tile3_top + side + most(bottom_dec, "d e") + layout.LEGEND_GAP_PT
    row4_title = legend_top + legend_h + layout.ROW_GAP_PT + lead
    mirror_top = row4_title + top_dec["mirror"]
    f_bottom = PAGE_H_PT - most(bottom_dec, "ppm xic")

    left_spine = most(left_dec, "b d mirror ppm")
    tile_left = LEFT_COLUMN_PT - most(right_dec, "c e") - side
    xic_left = LEFT_COLUMN_PT - right_dec["xic"] - XIC_PT
    mirror_right = xic_left - left_dec["xic"] - F_GAP_PT - most(right_dec, "mirror ppm")
    right_column = LEFT_COLUMN_PT + COLUMN_GAP_PT
    right_left = right_column + most(left_dec, "g h i j")
    right_width = PAGE_W_PT - most(right_dec, "g h i j") - right_left

    boxes = {
        "a": (0, 0, LEFT_COLUMN_PT, ROW1_PT),
        "b": (left_spine, tile2_top, side, side),
        "c": (tile_left, tile2_top, side, side),
        "d": (left_spine, tile3_top, side, side),
        "e": (tile_left, tile3_top, side, side),
        "mirror": (left_spine, mirror_top, mirror_right - left_spine, MIRROR_PT),
        "ppm": (left_spine, f_bottom - PPM_PT, mirror_right - left_spine, PPM_PT),
        "xic": (xic_left, mirror_top, XIC_PT, f_bottom - mirror_top),
    }
    # Each right-column axes runs from its row's title line down to the gap above the next
    # title, so the gaps of that column match although the left column has the legend row.
    next_row = layout.ROW_GAP_PT + lead
    right_rows = {
        "g": (lead, ROW1_PT),
        "h": (row2_title, row3_title - next_row),
        "i": (row3_title, row4_title - next_row),
        "j": (row4_title, PAGE_H_PT),
    }
    for name, (title, bottom) in right_rows.items():
        top = title + top_dec[name]
        boxes[name] = (right_left, top, right_width, bottom - bottom_dec[name] - top)
    legend_centre = ((left_spine + tile_left + side) / 2, legend_top + legend_h / 2)
    letters = dict.fromkeys("abdf", 0.0) | dict.fromkeys("ce", tile_left - most(left_dec, "c e"))
    letters |= dict.fromkeys("ghij", right_column)
    return boxes, legend_centre, letters


def main(
    calibration: Path = typer.Option(ENTRAPMENT_DIR / "analysis/panel_bcde_calibration.csv"),
    mpnst_dir: Path = typer.Option(MPNST_DIR),
    out_dir: Path = typer.Option(Path("results/trustability")),
) -> None:
    """Write trustability_figure.pdf and its 300 dpi PNG preview."""
    apply_panel_style()
    sweep = pd.read_csv(calibration)
    fragments = pd.read_csv(mpnst_dir / "panel_f_dia_fragments.csv").rename(
        columns={"library_mz": "mz", "observed_intensity": "intensity"}
    )
    fragments[["series", "number", "charge"]] = [spectra.parse_fragment_label(label) for label in fragments.fragment]
    xic = pd.read_csv(mpnst_dir / "panel_f_dia_xic.csv")
    receipt = json.loads((mpnst_dir / "panel_f_dia_evidence_receipt.json").read_text())

    fig = plt.figure(figsize=(PAGE_W_PT / 72, PAGE_H_PT / 72), dpi=DPI)
    axes = {name: fig.add_axes([0, 0, 0.1, 0.1]) for name in AXES_NAMES if name != "ppm"}
    axes["ppm"] = fig.add_axes([0, 0, 0.1, 0.1], sharex=axes["mirror"])
    for letter, (arm, estimators, evidence_filter) in zip("bcde", CALIBRATION_TILES, strict=True):
        calibration_tile(axes[letter], sweep, arm, list(estimators), evidence_filter, "q_cut")
        axes[letter].set_title(tile_title(arm, evidence_filter, PER_PEPTIDE_FILTER))
    panel_g_sequence_coverage(axes["g"], mpnst_dir)
    panel_h_rt(axes["h"], mpnst_dir)
    panel_i_fragment_agreement(axes["i"], mpnst_dir)
    panel_j_cv(axes["j"], mpnst_dir)
    draw_evidence(axes, fragments, xic, receipt)
    legend = estimator_legend(fig, (0.5, 0.5))

    def place() -> list[float]:
        boxes, legend_centre, _ = _layout(fig, axes, legend)
        for name, box in boxes.items():
            axes[name].set_position(layout.page_rect(fig, *box))
        legend.set_bbox_to_anchor(layout.page_point(fig, *legend_centre), transform=fig.transFigure)
        return list(chain.from_iterable(boxes.values()))

    layout.settle_layout(fig, place)
    fig.canvas.draw()
    _, _, letters = _layout(fig, axes, legend)
    tile_gap = layout.extent_pt(fig, [axes["c"], axes["e"]])[0] - layout.extent_pt(fig, [axes["b"], axes["d"]])[2]
    if tile_gap < TILE_GAP_PT:
        raise ValueError(f"the b-d and c-e tiles are only {tile_gap:.1f} pt apart")
    panel_a_entrapment(axes["a"], LEFT_COLUMN_PT, ROW1_PT)
    fig.canvas.draw()
    spectra.draw_sequence_coverage(axes["mirror"], receipt["sequence"], fragments, (0.5, 0.86))
    spectra.draw_fragment_labels(
        axes["mirror"], fragments, {"b2": -3, "y1": -6, "b3": -2, "y2": 6, "y3": 4, "b5": -2, "y4": 4, "y7": 6}
    )
    for row, reference in LETTER_ROWS:
        baseline = layout.title_baseline_pt(axes[reference])
        for letter in row:
            layout.panel_letter(fig, letters[letter], baseline, letter)
    layout.save_artwork(fig, out_dir / "trustability_figure.pdf")
    plt.close(fig)


if __name__ == "__main__":
    typer.run(main)
