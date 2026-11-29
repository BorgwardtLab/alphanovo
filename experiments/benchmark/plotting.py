"""Shared plotting conventions for benchmark publication figures."""

import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from alphanovo.utils.figures.bands import validate_stroke_widths
from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import save_figure
from experiments.immunopeptidomics.shared.panel_style import model_marker

MODEL_ORDER = (
    "AlphaNovo",
    "Casanovo",
    "InstaNovo",
    "InstaNovo+",
    "PiPrimeNovo",
    "AdaNovo",
    "PiHelixNovo",
    "PiHelixNovo2",
    "RefineNovo",
    "ContraNovo",
    "ModaNovo",
    "RNoVA",
    "InstaNovo-P",
    "PrimeNovo-PTM",
)
MAIN_FIGURE_EXCLUDED_MODELS = frozenset({"InstaNovo", "PiHelixNovo"})

# Fixed axes sizes keep separately rendered precision atlases aligned at assembly.
# Canvas height follows the panel grid and the space needed by its labels.
ATLAS_CELL_PT = (67.0, 80.0)
ATLAS_LEFT_PT = 26.0
ATLAS_RIGHT_PT = 7.0
# Inner columns carry no y tick labels, but the gap still has to clear adjacent
# percentage tick labels while reading as one shared grid.
ATLAS_XGAP_PT = 12.5
# Each row gap holds the next row's title.
ATLAS_YGAP_PT = 32.0
ATLAS_TOP_PT = 24.0
ATLAS_BOTTOM_PT = 26.0
ATLAS_LEGEND_ROW_PT = 12.5
ATLAS_LEGEND_GAP_PT = 20.0
ATLAS_TITLE_PAD_PT = 5.0


def atlas_figsize(
    nrows: int,
    ncols: int,
    *,
    legend_rows: int = 0,
) -> tuple[float, float]:
    """Return the figure size in inches for a grid of fixed-size cells.

    Include the shared margins and space reserved for the legend and tick labels.

    Parameters
    ----------
    nrows : int
        Panel rows in the grid.
    ncols : int
        Panel columns in the grid.
    legend_rows : int
        Rows in the shared model legend, reserved below the cells.

    Returns
    -------
    tuple[float, float]
        Width and height in inches.
    """
    assert min(nrows, ncols) > 0
    assert legend_rows >= 0
    cell_w, cell_h = ATLAS_CELL_PT
    width = ATLAS_LEFT_PT + ncols * cell_w + (ncols - 1) * ATLAS_XGAP_PT + ATLAS_RIGHT_PT
    bottom = ATLAS_BOTTOM_PT + legend_rows * ATLAS_LEGEND_ROW_PT
    height = ATLAS_TOP_PT + nrows * cell_h + (nrows - 1) * ATLAS_YGAP_PT + bottom
    return width / 72.0, height / 72.0


def pin_atlas_grid(
    fig: Figure,
    axes: Sequence[Axes],
    nrows: int,
    ncols: int,
    *,
    legend: Legend | None = None,
) -> None:
    """Place axes on the shared grid and disable automatic layout.

    Call after adding all artists and drawing the figure. Use the same spacing and
    legend settings as :func:`atlas_figsize`. The top margin grows to fit titles.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure holding the grid.
    axes : sequence of matplotlib.axes.Axes
        Cells in row-major order.
    nrows : int
        Panel rows in the grid.
    ncols : int
        Panel columns in the grid.
    legend : matplotlib.legend.Legend, optional
        Shared model legend to place directly below the grid.
    """
    assert min(nrows, ncols) > 0
    assert len(axes) == nrows * ncols
    fig.set_layout_engine("none")
    cell_w, cell_h = ATLAS_CELL_PT
    width_pt, height_pt = (dim * 72.0 for dim in fig.get_size_inches())

    # The titles size the top band, they do not get a fixed allowance. A column title runs
    # to two or three lines depending on whether it names a species list and a spectrum
    # count, and the cells below it are pinned -- so a band guessed too small does not
    # compress the layout, it runs the title off the top of the page.
    renderer = fig.canvas.get_renderer()
    title_pt = max(
        (ax.title.get_window_extent(renderer=renderer).height * 72.0 / fig.dpi for ax in axes if ax.get_title()),
        default=0.0,
    )
    top_band = max(ATLAS_TOP_PT, title_pt + ATLAS_TITLE_PAD_PT)
    if top_band > ATLAS_TOP_PT:
        height_pt += top_band - ATLAS_TOP_PT
        fig.set_size_inches(width_pt / 72.0, height_pt / 72.0)

    for index, ax in enumerate(axes):
        row, col = divmod(index, ncols)
        x0 = ATLAS_LEFT_PT + col * (cell_w + ATLAS_XGAP_PT)
        top = top_band + row * (cell_h + ATLAS_YGAP_PT)
        ax.set_position([x0 / width_pt, (height_pt - top - cell_h) / height_pt, cell_w / width_pt, cell_h / height_pt])

    if legend is not None:
        grid_bottom = top_band + nrows * cell_h + (nrows - 1) * ATLAS_YGAP_PT
        legend.set_loc("upper center")
        legend.set_bbox_to_anchor((0.5, (height_pt - grid_bottom - ATLAS_LEGEND_GAP_PT) / height_pt), fig.transFigure)


PR_COMPARISON_ROWS = (
    ("five_leaked", "five_deleaked"),
    ("nine_species",),
)
# ALPHANOVO_PR_CELLS limits loading to an explicit subset of benchmark cohorts.
_PR_CELL_FILTER = {cell for cell in os.environ.get("ALPHANOVO_PR_CELLS", "").split(",") if cell}
if _PR_CELL_FILTER:
    PR_COMPARISON_ROWS = tuple(
        row for row in (tuple(cell for cell in row if cell in _PR_CELL_FILTER) for row in PR_COMPARISON_ROWS) if row
    )
PR_COMPARISON_CELLS = tuple(cell for row in PR_COMPARISON_ROWS for cell in row)

DISPLAY_LABELS = {
    "five_deleaked": "Four test species\nCandidate holdout",
    "five_leaked": "Four test species\nLeaked control",
    "nine_species": "Nine species",
    "coverage": "Coverage",
    "pep_recall": "Peptide mass recall",
    "pep_precision": "Peptide mass precision",
    "aa_recall": "Residue mass recall",
    "aa_precision": "Residue mass precision",
    "PiPrimeNovo": r"$\pi$-PrimeNovo",
    "PiHelixNovo": r"$\pi$-HelixNovo",
    "PiHelixNovo2": r"$\pi$-HelixNovo 2",
    "InstaNovo-P": "InstaNovo-P",
    "PrimeNovo-PTM": r"$\pi$-PrimeNovo-PTM",
    "not_applicable": "Not applicable",
    "missing": "No result",
    "partial": "Partial coverage",
}

# Two-letter tags for axes too narrow to carry a display name: a six-column composite has
# ~69 pt per cell, which does not hold "PiPrimeNovo" at 5 pt. Paired with DISPLAY_LABELS in
# a legend that expands the tag, so the abbreviation never has to be guessed from the panel.
MODEL_ABBREVIATIONS = {
    "AlphaNovo": "AN",
    "Casanovo": "CN",
    "InstaNovo": "IN",
    "InstaNovo+": "IN+",
    "PiPrimeNovo": "PP",
    "AdaNovo": "AD",
    "PiHelixNovo": "PH",
    "PiHelixNovo2": "H2",
    "RefineNovo": "RF",
    "ContraNovo": "CT",
    "ModaNovo": "MD",
    "RNoVA": "RN",
    "InstaNovo-P": "IP",
    "PrimeNovo-PTM": "PP-P",
}

MISSING_GLYPH_COLOR = "#6b7280"


def ordered_models(models: Iterable[str]) -> list[str]:
    """Return unique model names in the stable benchmark display order.

    Parameters
    ----------
    models : Iterable[str]
        Model names to order.

    Returns
    -------
    list[str]
        Known models in :data:`MODEL_ORDER`, followed by unknown names in
        alphabetical order.
    """
    unique = set(models)
    known = [model for model in MODEL_ORDER if model in unique]
    unknown = sorted(unique.difference(MODEL_ORDER))
    return [*known, *unknown]


def model_legend_handles(models: Iterable[str], *, markers: bool = False) -> list[Line2D]:
    """Build one stable legend handle for each supplied model.

    Parameters
    ----------
    models : Iterable[str]
        Model names that appear in a figure.
    markers : bool
        Include model glyphs for figures with marker-bearing metric lines.

    Returns
    -------
    list[Line2D]
        Unique handles ordered by :func:`ordered_models`.
    """
    handles = []
    for model in ordered_models(models):
        is_alphanovo = model == "AlphaNovo"
        handles.append(
            Line2D(
                [],
                [],
                color=BASELINE_COLORS[model],
                label=DISPLAY_LABELS.get(model, model),
                linewidth=plot_settings.linewidths["emphasis" if is_alphanovo else "large"],
                marker=model_marker(model) if markers else None,
                markersize=4 if is_alphanovo else 3,
            )
        )
    return handles


def add_shared_model_legend(fig: Figure, models: Iterable[str], *, ncol: int = 4) -> Legend:
    """Add the figure's single shared model legend below its data axes.

    Parameters
    ----------
    fig : Figure
        Figure receiving the legend.
    models : Iterable[str]
        Models represented in the figure.
    ncol : int, default=4
        Number of legend columns.

    Returns
    -------
    Legend
        The figure-level legend.
    """
    handles = model_legend_handles(models)
    legend = fig.legend(
        handles=handles,
        loc="outside lower center",
        frameon=False,
        ncol=ncol,
        fontsize=plot_settings.legend["font_size"],
    )
    for text in legend.get_texts():
        if text.get_text() == "AlphaNovo":
            text.set_fontweight("bold")
    return legend


def draw_missing_mark(ax: Axes, x: float, y: float, status: str) -> None:
    """Draw a neutral glyph for an unavailable result.

    Parameters
    ----------
    ax : Axes
        Target axes.
    x : float
        Glyph x-coordinate.
    y : float
        Glyph y-coordinate.
    status : str
        ``"missing"`` for the multiplication sign or ``"not_applicable"``
        for the em dash.

    Raises
    ------
    ValueError
        If ``status`` does not denote an unavailable result.
    """
    glyphs = {
        "missing": "\N{MULTIPLICATION SIGN}",
        "not_applicable": "—",
    }
    if status not in glyphs:
        raise ValueError(f"Cannot draw availability mark for status {status!r}")
    ax.text(
        x,
        y,
        glyphs[status],
        color=MISSING_GLYPH_COLOR,
        fontsize=plot_settings.font_sizes["medium"],
        ha="center",
        va="center",
    )


FIGURE_FORMATS = ("pdf", "png")


def export_figure_bundle(fig: Figure, name: str, output_dir: Path) -> dict[str, Path]:
    """Export a publication figure as PDF and 300 dpi PNG.

    Parameters
    ----------
    fig : Figure
        Figure to export.
    name : str
        Extension-free deterministic output name.
    output_dir : Path
        Destination directory.

    Returns
    -------
    dict[str, Path]
        Paths keyed by ``"pdf"`` and ``"png"``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {suffix: output_dir / f"{name}.{suffix}" for suffix in FIGURE_FORMATS}
    fig.canvas.draw()
    fig.set_layout_engine(None)
    validate_stroke_widths(fig)
    for path in paths.values():
        save_figure(fig, path.name, output_dir, dpi=300, transparent=False)
    return paths
