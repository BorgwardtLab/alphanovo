"""Assemble the PTM-holdout panels into one lettered supplementary figure.

Assembly is deliberately a separate module from `ptm_holdout_panels`. Panel scripts emit one
unlettered panel per file so each piece stays independently placeable, resizable and re-orderable;
a panel that carries its own letter is wrong the moment it is re-ordered or dropped. The composite
is the one place allowed to letter, and it does so in code via
`alphanovo.utils.figures.layout.draw_panel_label`, which exists for exactly this step.

The composite is layered on the panels, never a replacement: the standalone files remain the source
of record, and every row here is drawn by the same `draw_metric` they use, so the two can never
disagree.

Geometry is absolute points and the page is sized and populated in one pass. A grid whose cells are
pinned cannot absorb a mis-sized band -- the error simply leaves the page -- so the height is
derived from the row count and checked against the artwork ceiling before anything is drawn.

    uv run python -m experiments.benchmark.ptm_holdout_composite --metric pep_recall
"""

from itertools import combinations
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from matplotlib.text import Text

from alphanovo.utils.figures.bands import validate_stroke_widths, validate_text_sizes
from alphanovo.utils.figures.defaults import MAX_FIGURE_HEIGHT_MM, plot_settings
from alphanovo.utils.figures.layout import POINTS_PER_INCH, add_axes_pt, draw_panel_label
from experiments.benchmark.ptm_holdout_panels import (
    DEFAULT_MIN_PSMS,
    MAX_STRATA_PER_PANEL,
    METRICS,
    coverage_labels,
    draw_metric,
    draw_metric_performance,
    draw_panel_legends,
    load_intervals,
    load_panel_data,
    measure_panel_legend_height_pt,
    measure_text_height_pt,
    measure_tick_band_pt,
    measure_tick_overhang_pt,
    model_dot_handles,
    ordered_strata,
    stratum_labels,
    validate_legend_height,
    write_panel_evidence,
)
from experiments.immunopeptidomics.shared.panel_style import (
    MODEL_DISPLAY,
    MODEL_ORDER,
    apply_panel_style,
    save_figure_formats,
)

app = typer.Typer(add_completion=False, help=__doc__)

#: Full manuscript measure. 183 mm is the artwork ceiling, not a preference.
PAGE_W_PT = 183.0 / 25.4 * POINTS_PER_INCH

#: Bands in points, each sized for the artist it holds rather than rounded to a pleasant number.
#: The tick band is the exception and is not here: it carries a 45-degree stack of modification
#: names whose length depends on the data, so `measure_tick_band_pt` derives it at draw time. A
#: first attempt pinned it at 78 pt and the page came to 187 mm against a 170 mm ceiling.
RIGHT_PT = 6.0
#: Titles have their own measured band; only a stroke-width clearance remains at the page edge.
TOP_PT = plot_settings.linewidths["large"]
#: Bounds on the plot height per row, which is DERIVED from what the measured bands leave over.
#: The upper bound keeps a 3-row page from stretching into absurdly tall axes; the lower bound is
#: where a 0-1 axis stops being readable, and the run should fail loudly rather than emit a
#: squashed figure.
MAX_ROW_H_PT = 62.0
MIN_ROW_H_PT = 34.0
BOTTOM_PT = 16.0

#: Long modification tokens use stable neutral aliases on the axes. The full chemistry stays in the
#: in-figure alias key, so compacting the grid never turns a name into an ambiguous ellipsis.

#: Strip holding the rotated y label, and the one holding the panel letter beside it. One line of
#: 6 pt text on its side and one 8 pt letter: these are typography, not data, so they are constants.
#: What is NOT constant is the space between them and the axis -- a 45-degree label anchored at the
#: first bar runs left as far as it runs down, and `Acetyl@Any_N-term` printed straight through the
#: y label until that run was reserved.
Y_LABEL_W_PT = 14.0
CAPABILITY_COMPARISON_MODELS = frozenset({"alphanovo", "rnova"})
LETTER_W_PT = 16.0
_LABEL_GID = "panel-label-"

#: Clear separation between metric columns, on top of the strips each column reserves for its own
#: y label and tick overhang. Cells share their y scale and their stratum order, so this only has
#: to read as a gap.
COLUMN_SEP_PT = 6.0

#: Modifications per metric column in the composite. Sixteen fills the 183 mm measure without
#: count labels touching and reduces the 48-modification capability family from four rows to three.
COMPOSITE_STRATA_PER_ROW = 16

#: Explicit rather than length-generated: adding a new modification must not silently renumber the
#: aliases already cited in a manuscript or caption.
MODIFICATION_ALIASES: dict[str, str] = {
    "Pro->(1R,3S,5R)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P": "M1",
    "Pro->(2S)-1,3-thiazolidine-2-carboxylic_acid@P": "M2",
    "Dimethyl:2H(4)13C(2)@Any_N-term": "M3",
    "Pro->(2S,4R)-4-hydroxyproline@P": "M4",
    "Pro->(2S,4R)-4-fluoroproline@P": "M5",
    "Glc-TA-Succinamide@Any_N-term": "M6",
    "mTRAQ:13C(6)15N(2)@Any_N-term": "M7",
    "Pro->3,4-Dehydro-L-proline@P": "M8",
}
ALIAS_KEY_COLUMNS = 2
ALIAS_KEY_ROW_H_PT = 7.0
ALIAS_KEY_HEADING_H_PT = 8.0
ALIAS_KEY_PAD_PT = 3.0


def _alias_entries(frame: pd.DataFrame, strata: list[str]) -> list[tuple[str, str]]:
    """Return used ``(alias, full name)`` pairs in stable alias order."""
    used = set(frame.loc[frame.stratum.isin(strata), "modification"])
    return [(alias, name) for name, alias in MODIFICATION_ALIASES.items() if name in used]


def _aliased_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy panel data with compact display aliases while preserving decoder semantics."""
    aliased = frame.copy()
    aliased["decoder_modification"] = aliased.modification
    aliased["modification"] = aliased.modification.replace(MODIFICATION_ALIASES)
    return aliased


def _alias_key_height_pt(entries: list[tuple[str, str]]) -> float:
    """Return the bottom-band height needed by the two-column alias key."""
    if not entries:
        return 0.0
    rows = (len(entries) + ALIAS_KEY_COLUMNS - 1) // ALIAS_KEY_COLUMNS
    return ALIAS_KEY_HEADING_H_PT + rows * ALIAS_KEY_ROW_H_PT + ALIAS_KEY_PAD_PT


def _draw_alias_key(
    fig: plt.Figure,
    page_h_pt: float,
    entries: list[tuple[str, str]],
    legend_height_pt: float,
) -> None:
    """Spell out every axis alias above the model legend."""
    if not entries:
        return
    rows = (len(entries) + ALIAS_KEY_COLUMNS - 1) // ALIAS_KEY_COLUMNS
    top_pt = BOTTOM_PT + legend_height_pt + _alias_key_height_pt(entries) - ALIAS_KEY_PAD_PT
    fig.text(
        0.04,
        top_pt / page_h_pt,
        "Modification aliases",
        ha="left",
        va="top",
        fontsize=plot_settings.axes["label_size"],
    )
    entries_top_pt = top_pt - ALIAS_KEY_HEADING_H_PT
    for index, (alias, full_name) in enumerate(entries):
        column, row = divmod(index, rows)
        fig.text(
            0.04 + column * 0.49,
            (entries_top_pt - row * ALIAS_KEY_ROW_H_PT) / page_h_pt,
            f"{alias} = {full_name}",
            ha="left",
            va="top",
            fontsize=plot_settings.font_sizes["small"],
        )


def measure_title_band_pt(captions: list[str]) -> float:
    """Return the band above each axis that its title needs, including matplotlib's title pad.

    A row gap holds the next row's title, so it cannot be smaller than one. Sizing this as
    breathing room instead ran row a's longest tick label through row b's title.
    """
    tallest = measure_text_height_pt(max(captions, key=len), plot_settings.axes["title_size"], 0)
    return tallest + mpl.rcParams["axes.titlepad"]


def paginate(
    bands: list[float],
    title_band_pt: float,
    legend_height_pt: float,
    alias_band_pt: float = 0.0,
) -> list[list[int]]:
    """Group row indices into pages, each filled until the next row would break the ceiling.

    Rows are packed greedily rather than spread evenly: a page is a physical sheet, and the answer
    to "these names need 107 pt of tick band" is another page, never a shorter name. The plot
    height each row gets is derived from what the measured bands leave over, so a page is full when
    that derived height would drop below :data:`MIN_ROW_H_PT`.

    Example
    -------
    >>> from experiments.benchmark.ptm_holdout_composite import paginate
    >>> paginate([40.0, 40.0], 13.0, 19.0)
    [[0, 1]]
    >>> paginate([140.0, 140.0, 140.0], 13.0, 19.0)
    [[0, 1], [2]]
    """
    pages: list[list[int]] = []
    current: list[int] = []
    for index, band in enumerate(bands):
        next_bands = [bands[position] for position in current] + [band]
        if current and row_height_pt(next_bands, title_band_pt, legend_height_pt, alias_band_pt) < MIN_ROW_H_PT:
            pages.append(current)
            current = []
        if not current and row_height_pt([band], title_band_pt, legend_height_pt, alias_band_pt) < MIN_ROW_H_PT:
            raise ValueError(
                f"row {index} needs a {band:.0f} pt tick band and a {title_band_pt:.0f} pt title "
                f"band, leaving under {MIN_ROW_H_PT:.0f} pt of plot height on a page of its own. "
                f"Lower MAX_STRATA_PER_PANEL so the row excludes the longest names, or use the "
                f"row-per-modification layout in ptm_holdout_rows, where names cost width."
            )
        current.append(index)
    pages.append(current)
    return pages


def row_height_pt(
    bands: list[float],
    title_band_pt: float,
    legend_height_pt: float,
    alias_band_pt: float = 0.0,
) -> float:
    """Return the plot height each row gets when ``bands`` share one page.

    Derived, never pinned: the row count and the band heights are both data-dependent, so spending
    whatever the measured bands do not need is the only sizing that survives the cell changing.
    Capped so a one-row page does not stretch into an absurdly tall axis.
    """
    ceiling_pt = MAX_FIGURE_HEIGHT_MM / 25.4 * POINTS_PER_INCH
    fixed_pt = TOP_PT + legend_height_pt + BOTTOM_PT + alias_band_pt + sum(bands) + len(bands) * title_band_pt
    return min(MAX_ROW_H_PT, (ceiling_pt - fixed_pt) / len(bands))


def row_specs(
    frame: pd.DataFrame, per_row: int = MAX_STRATA_PER_PANEL, family: str = "all"
) -> list[tuple[str, list[str], str]]:
    """Return ``(letter, strata, caption)`` per row: head-to-head first, then capability chunks.

    Letters are assigned in reading order here and nowhere else, so adding a row renumbers the
    rest automatically instead of leaving a stale hand-written label behind.

    Parameters
    ----------
    frame : pd.DataFrame
        Panel data for the cell.
    per_row : int, optional
        Strata per capability row. Scales with the column count: `count_backdrop` labels every bar
        and offers no opt-out, so 24 bars that fit a full-width row collide at half width.

    Returns
    -------
    list of (str, list[str], str)
        Letter, strata and caption per row.
    """
    rows: list[tuple[str, list[str], str]] = []
    head = ordered_strata(frame, "head_to_head") if family in {"all", "head_to_head"} else []
    if head:
        rows.append(("a", head, f"Multiple fixed-vocabulary modifications ({len(head)})"))

    capability = ordered_strata(frame, "capability") if family in {"all", "capability"} else []
    chunks = [capability[index : index + per_row] for index in range(0, len(capability), per_row)]
    available = set(frame.loc[frame.stratum.isin(capability), "panel_key"])
    comparison = " vs ".join(
        MODEL_DISPLAY[key] for key in MODEL_ORDER if key in available & CAPABILITY_COMPARISON_MODELS
    )
    for position, chunk in enumerate(chunks):
        letter = chr(ord("a") + len(rows))
        part = f", {position + 1}/{len(chunks)}" if len(chunks) > 1 else ""
        rows.append((letter, chunk, f"{comparison}{part} ({len(chunk)} mods)"))
    return rows


def horizontal_layout(labels_per_row: list[list[str]], n_columns: int) -> tuple[float, float, float]:
    """Return the left margin, column gap and axis width, in points, solved together.

    Each depends on the others: the axis width sets the bar pitch, the pitch decides how far a long
    name overhangs the start of its axis, and that overhang is what the margins have to hold. The
    map is a contraction -- a wider margin narrows the axis, which shortens the pitch, which grows
    the overhang by strictly less -- so iterating from the no-overhang case settles in a few passes
    and is stopped at half a point, well under the width of the hairline it positions.
    """
    overhang_pt = 0.0
    for _ in range(8):
        left_pt, gap_pt, axis_w_pt = _boxes_pt(overhang_pt, n_columns)
        measured_pt = max(measure_tick_overhang_pt(labels, axis_w_pt) for labels in labels_per_row)
        if abs(measured_pt - overhang_pt) < 0.5:
            break
        overhang_pt = measured_pt
    return _boxes_pt(overhang_pt, n_columns)


def _boxes_pt(overhang_pt: float, n_columns: int) -> tuple[float, float, float]:
    """Left margin, column gap and axis width implied by one overhang reservation."""
    left_pt = LETTER_W_PT + Y_LABEL_W_PT + overhang_pt
    gap_pt = Y_LABEL_W_PT + COLUMN_SEP_PT + overhang_pt
    axis_w_pt = (PAGE_W_PT - left_pt - RIGHT_PT - gap_pt * (n_columns - 1)) / n_columns
    return left_pt, gap_pt, axis_w_pt


def _draw_performance_legend(
    fig: plt.Figure,
    frame: pd.DataFrame,
    keys: list[str],
    intervals: pd.DataFrame | None,
    bottom_pt: float,
) -> float:
    """Draw the selected capability-model key and return its measured height."""
    ordered = [key for key in MODEL_ORDER if key in keys]
    handles = model_dot_handles(ordered)
    labels = coverage_labels(frame, ordered, frame.stratum.nunique(), intervals)
    legend = fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, bottom_pt / (fig.get_figheight() * POINTS_PER_INCH)),
        frameon=False,
        ncol=min(len(handles), 6),
        borderpad=0.0,
        labelspacing=0.2,
        handleheight=0.6,
    )
    fig.canvas.draw()
    return legend.get_window_extent().height / fig.dpi * POINTS_PER_INCH


def _measure_legend_height_pt(frame: pd.DataFrame, intervals: pd.DataFrame | None, *, performance_only: bool) -> float:
    """Measure the same legend artists used in the final page."""
    keys = list(frame.panel_key.unique())
    if not performance_only:
        return measure_panel_legend_height_pt(PAGE_W_PT, frame, keys, intervals)
    probe = plt.figure(figsize=(PAGE_W_PT / POINTS_PER_INCH, 1.0))
    try:
        return _draw_performance_legend(probe, frame, keys, intervals, 0.0)
    finally:
        plt.close(probe)


def _draw_page(  # noqa: PLR0913 - data, rows, bands, columns, title and aliases set independent geometry
    frame: pd.DataFrame,
    intervals: pd.DataFrame | None,
    page_rows: list[tuple[str, list[str], str]],
    bands: list[float],
    columns: list[str],
    title_band_pt: float,
    alias_entries: list[tuple[str, str]],
    *,
    performance_only: bool,
    legend_height_pt: float,
) -> tuple[plt.Figure, float, set[str]]:
    """Draw one page of lettered rows and return it with its height and the models plotted.

    Each row is a title band, a plot, and its own measured tick band, stacked downward from the top
    margin. Rows are NOT a uniform pitch: the band belongs to the labels that row actually draws.
    Long names pay for their full spelling once in the alias key rather than in every metric column.
    """
    alias_band_pt = _alias_key_height_pt(alias_entries)
    row_h_pt = row_height_pt(bands, title_band_pt, legend_height_pt, alias_band_pt)
    page_h_pt = (
        TOP_PT + sum(title_band_pt + row_h_pt + band for band in bands) + alias_band_pt + legend_height_pt + BOTTOM_PT
    )
    fig = plt.figure(figsize=(PAGE_W_PT / POINTS_PER_INCH, page_h_pt / POINTS_PER_INCH))
    # Columns share the row's strata, so the x axis and its tick band are paid for once per row no
    # matter how many metrics are shown. Width, not height, is what a second column costs.
    labels_per_row = [stratum_labels(frame, strata) for _, strata, _ in page_rows]
    left_pt, gap_pt, axis_w_pt = horizontal_layout(labels_per_row, len(columns))
    overhang_pt = left_pt - LETTER_W_PT - Y_LABEL_W_PT
    plotted: set[str] = set()
    metric_drawer = draw_metric_performance if performance_only else draw_metric

    top_pt = page_h_pt - TOP_PT
    for (letter, strata, caption), band_pt in zip(page_rows, bands, strict=True):
        y_pt = top_pt - title_band_pt - row_h_pt
        for column, name in enumerate(columns):
            x_pt = left_pt + column * (axis_w_pt + gap_pt)
            ax = add_axes_pt(fig, x_pt, y_pt, axis_w_pt, row_h_pt)
            plotted.update(
                metric_drawer(
                    ax,
                    frame,
                    name,
                    strata,
                    intervals=intervals,
                )
            )
            title, _ = METRICS[name]
            ax.set_title(caption if len(columns) == 1 else f"{title} \u2014 {caption}")
            ax.tick_params(axis="y", labelsize=plot_settings.axes["tick_size"])
            if column:
                ax.set_ylabel("")
        draw_panel_label(
            fig,
            letter,
            left_pt - overhang_pt - Y_LABEL_W_PT - LETTER_W_PT / 2,
            y_pt + row_h_pt,
            gid=f"{_LABEL_GID}{letter}",
        )
        top_pt = y_pt - band_pt

    # One shared y label per COLUMN rather than one per axes. Every row plots the same quantity, and
    # once the derived row height shrinks -- four rows at the 170 mm ceiling -- a repeated label is
    # taller than its own axis and runs into the tick labels of the row above.
    for column, name in enumerate(columns):
        _, column_label = METRICS[name]
        # The label sits in its own strip, clear of the tick stack that overhangs the same margin.
        centre_pt = left_pt + column * (axis_w_pt + gap_pt) - overhang_pt - Y_LABEL_W_PT / 2
        fig.text(
            centre_pt / PAGE_W_PT,
            (page_h_pt - TOP_PT + BOTTOM_PT + legend_height_pt + alias_band_pt) / (2 * page_h_pt),
            column_label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=plot_settings.axes["label_size"],
        )

    _draw_alias_key(fig, page_h_pt, alias_entries, legend_height_pt)
    page_strata = [stratum for _, strata, _ in page_rows for stratum in strata]
    legend_frame = frame[frame.stratum.isin(page_strata)]
    if performance_only:
        _draw_performance_legend(fig, legend_frame, list(plotted), intervals, BOTTOM_PT - 4.0)
    else:
        draw_panel_legends(fig, legend_frame, list(plotted), intervals, bottom_pt=BOTTOM_PT - 4.0)
    endpoint_labels = {
        "alphanovo": "supported-modification sequencing",
        "rnova": "discovery + sequencing",
    }
    fig.text(
        0.5,
        3.0 / page_h_pt,
        (
            "; ".join(
                [f"{MODEL_DISPLAY[key]}: {endpoint_labels[key]}" for key in MODEL_ORDER if key in plotted]
                + ["B=backbones"]
            )
            if performance_only
            else "overlapping strata; spectrum-weighted scores; bars=N spectra; B=backbones"
        ),
        ha="center",
        fontsize=plot_settings.font_sizes["small"] if performance_only else plot_settings.axes["label_size"],
    )
    return fig, page_h_pt, plotted


def _validate_text_layout(fig: plt.Figure) -> None:
    """Reject title collisions, panel-letter collisions, and text outside the canvas."""
    renderer = fig.canvas.get_renderer()
    titles = [axis.title for axis in fig.axes if axis.title.get_text()]
    for left, right in combinations(titles, 2):
        if left.get_window_extent(renderer).overlaps(right.get_window_extent(renderer)):
            raise ValueError(f"axis titles overlap: {left.get_text()!r} / {right.get_text()!r}")
    panel_labels = [text for text in fig.findobj(Text) if text.get_gid() and text.get_gid().startswith(_LABEL_GID)]
    for label in panel_labels:
        if any(label.get_window_extent(renderer).overlaps(title.get_window_extent(renderer)) for title in titles):
            raise ValueError(f"panel label {label.get_text()!r} overlaps an axis title")
    canvas = fig.bbox
    outside = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < canvas.x0 - 0.5 or box.y0 < canvas.y0 - 0.5 or box.x1 > canvas.x1 + 0.5 or box.y1 > canvas.y1 + 0.5:
            outside.append((text.get_text(), tuple(round(value, 1) for value in box.extents)))
    if outside:
        raise ValueError(f"text leaves the fixed canvas: {outside[:10]}")


@app.command()
def composite(  # noqa: PLR0913 - runtag, cell, metric, family, destination and floor are independent
    runtag: str = typer.Option("20260628", help="Suite run tag"),
    cell_root: Path = typer.Option(
        Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/curated/ptm_holdout_v083_full"),
        help="Built cell root, for the stratum manifest",
    ),
    metric: str = typer.Option("both", help=f"One of {', '.join(METRICS)}, or 'both' for a two-column figure"),
    family: str = typer.Option(
        "all", help="'all', 'head_to_head' or 'capability' -- which stratum families to include"
    ),
    out_dir: Path = typer.Option(Path("outputs/compositing"), help="Destination directory"),
    min_psms: int = typer.Option(
        DEFAULT_MIN_PSMS, help="Display floor: strata thinner than this are scored but not drawn"
    ),
) -> None:
    """Emit lettered PDF/PNG pages stacking every stratum of the cell.

    With ``--metric both`` the two published metrics sit side by side in one figure, sharing the
    stratum rows: column 1 is recall, column 2 precision. That is the layout the metrics deserve --
    the same modifications, the same order, read across instead of across two files.
    """
    columns = list(METRICS) if metric == "both" else [metric]
    unknown = [name for name in columns if name not in METRICS]
    if unknown:
        raise ValueError(f"unknown metric {unknown[0]!r}; expected one of {', '.join(METRICS)} or 'both'")
    apply_panel_style()
    frame, _ = load_panel_data(runtag, cell_root, min_psms)
    intervals = load_intervals(runtag)
    write_panel_evidence(frame, out_dir)
    rows = row_specs(frame, COMPOSITE_STRATA_PER_ROW, family)
    if not rows:
        raise ValueError("no strata to composite")

    plotted_strata = [stratum for _, row_strata, _ in rows for stratum in row_strata]
    aliases = _alias_entries(frame, plotted_strata)
    plot_frame = _aliased_frame(frame)
    if family == "capability":
        plot_frame = plot_frame[plot_frame.panel_key.isin(CAPABILITY_COMPARISON_MODELS)].copy()
    bands = [measure_tick_band_pt(stratum_labels(plot_frame, strata)) for _, strata, _ in rows]
    title_band_pt = measure_title_band_pt([caption for _, _, caption in rows])
    legend_frame = plot_frame.loc[plot_frame.stratum.isin(plotted_strata)]
    legend_height_pt = _measure_legend_height_pt(legend_frame, intervals, performance_only=family == "capability")
    pages = paginate(bands, title_band_pt, legend_height_pt, _alias_key_height_pt(aliases))
    metric_slug = "recall_precision" if metric == "both" else metric
    stem = f"ptm_holdout_v083_composite_{metric_slug}" + ("" if family == "all" else f"_{family}")

    for number, indices in enumerate(pages, start=1):
        fig, page_h_pt, _ = _draw_page(
            plot_frame,
            intervals,
            [rows[index] for index in indices],
            [bands[index] for index in indices],
            columns,
            title_band_pt,
            aliases,
            performance_only=family == "capability",
            legend_height_pt=legend_height_pt,
        )
        fig.canvas.draw()
        validate_legend_height(fig, legend_height_pt)
        validate_stroke_widths(fig)
        validate_text_sizes(list(fig.findobj(Text)), panel_label_gid_prefix=_LABEL_GID)
        _validate_text_layout(fig)

        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = "" if len(pages) == 1 else f"_part{number}"
        written = save_figure_formats(fig, out_dir, f"{stem}{suffix}", savefig_kwargs={"bbox_inches": fig.bbox_inches})
        plt.close(fig)
        logger.info(
            f"composited {len(indices)} rows, {sum(len(rows[index][1]) for index in indices)} strata, "
            f"183.0 x {page_h_pt / POINTS_PER_INCH * 25.4:.1f} mm -> {written}"
        )


if __name__ == "__main__":
    app()
