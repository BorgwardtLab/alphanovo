"""Render one modification per row for single-page PTM comparisons.

Horizontal labels preserve full modification names without aliases or rotated
text. Exact reference-PSM counts sit in a dedicated right-hand column outside
the metric range so markers and intervals remain unobstructed.

    uv run python -m experiments.benchmark.ptm_holdout_rows --family head_to_head --metric pep_recall --min-psms 0
    uv run python -m experiments.benchmark.ptm_holdout_rows --family capability --metric pep_recall --min-psms 0
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.bands import validate_stroke_widths
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.layout import add_axes_pt, save_artwork, text_width
from alphanovo.utils.figures.units import PT_PER_INCH
from experiments.benchmark.ptm_holdout_panels import (
    CAPABILITY_COMPARISON_MODELS,
    COUNT_COLUMN_GAP_PT,
    DEFAULT_MIN_PSMS,
    METRICS,
    PSM_COUNT_HEADER,
    TICK_LABEL_PT,
    draw_horizontal_counts,
    draw_metric_horizontal,
    draw_panel_legends,
    format_psm_count,
    load_panel_data,
    measure_panel_legend_height_pt,
    measure_title_band_pt,
    ordered_models,
    ordered_strata,
    save_panel_legend,
    stratum_labels,
    validate_legend_height,
    write_panel_evidence,
)
from experiments.benchmark.registry import DEFAULT_RUNTAG
from experiments.immunopeptidomics.shared.panel_style import MODEL_DISPLAY

app = typer.Typer(add_completion=False, help=__doc__)

PAGE_W_PT = plot_settings.preset_sizes["double"] / 25.4 * PT_PER_INCH
#: Target artwork height ceiling in points (160 mm) so figure + caption fit one manuscript page.
ROWS_PAGE_HEIGHT_PT = 160.0 / 25.4 * PT_PER_INCH

#: Horizontal gap between the measured full-name column and the first axis.
NAME_GAP_PT = 6.0

#: Vertical pitch bounds per modification row. 6.4 pt clears 5 pt descenders cleanly for dense
#: 62-row capability pages; 9.0 pt gives compact head-to-head families comfortable vertical rhythm.
MIN_ROW_PITCH_PT = 6.4
MAX_ROW_PITCH_PT = 9.0

COLUMN_GAP_PT = 14.0
RIGHT_PT = 4.0
X_AXIS_BAND_PT = 22.0
FOOTER_BAND_PT = 10.0
LEGEND_GAP_PT = 4.0
MIN_AXIS_W_PT = 72.0


def _footer_text(family: str, columns: tuple[str, ...]) -> str:
    """Return a concise population and encoding footer matching the plotted figure."""
    if family == "capability":
        return (
            "AlphaNovo: fixed-vocabulary sequencing (filled circles); "
            "RNoVA: open discovery + sequencing (open diamonds); B=backbones"
        )
    metric_label = {
        ("pep_recall",): "PSM-weighted recall",
        ("pep_precision",): "PSM-weighted precision",
    }.get(columns, "PSM-weighted scores")
    return f"overlapping strata; {metric_label}; B=backbones"


def _panel_title(metric: str, family: str, frame: pd.DataFrame, strata_count: int, part: str) -> str:
    """Return the panel title describing the metric, comparison scope and stratum count."""
    title, _ = METRICS[metric]
    if family == "head_to_head":
        scope = f"Multiple fixed-vocabulary modifications ({strata_count})"
    else:
        available = set(frame.model.unique()) & CAPABILITY_COMPARISON_MODELS
        comparison = " vs ".join(MODEL_DISPLAY[key] for key in ordered_models(available))
        scope = f"{comparison} ({strata_count} mods)"
    return f"{title} — {scope}{part}"


def _row_pitch_pt(strata_count: int, available_plot_h_pt: float) -> float:
    """Select an explicit row pitch within ``[MIN_ROW_PITCH_PT, MAX_ROW_PITCH_PT]``.

    Example
    -------
    >>> from experiments.benchmark.ptm_holdout_rows import _row_pitch_pt
    >>> _row_pitch_pt(13, 360.0)
    9.0
    >>> round(_row_pitch_pt(62, 403.0), 2)
    6.5
    """
    assert strata_count > 0, "row pitch requires at least one stratum"
    assert available_plot_h_pt >= MIN_ROW_PITCH_PT, "available plot height cannot hold even one row"
    return min(MAX_ROW_PITCH_PT, available_plot_h_pt / strata_count)


def _draw_metric_columns(
    frame: pd.DataFrame,
    intervals: pd.DataFrame,
    page_strata: list[str],
    titles: dict[str, str],
    vertical_margins_pt: tuple[float, float],
) -> tuple[plt.Figure, float]:
    """Size one page around its modification labels, metric columns and PSM counts."""
    top_pt, bottom_pt = vertical_margins_pt
    row_pitch_pt = _row_pitch_pt(len(page_strata), ROWS_PAGE_HEIGHT_PT - top_pt - bottom_pt)
    names = stratum_labels(frame, page_strata)
    tick_space_pt = mpl.rcParams["ytick.major.pad"] + mpl.rcParams["ytick.major.size"]
    name_w_pt = max(text_width(name, TICK_LABEL_PT) for name in names) + tick_space_pt + NAME_GAP_PT

    counts = frame.groupby("stratum").psms_emitted.first().reindex(page_strata).to_numpy()
    count_labels = [PSM_COUNT_HEADER, *(format_psm_count(count) for count in counts)]
    count_w_pt = max(text_width(label, TICK_LABEL_PT) for label in count_labels) + COUNT_COLUMN_GAP_PT
    axis_w_pt = (PAGE_W_PT - name_w_pt - count_w_pt - RIGHT_PT - COLUMN_GAP_PT * (len(titles) - 1)) / len(titles)
    if axis_w_pt < MIN_AXIS_W_PT:
        raise ValueError(
            f"horizontal layout leaves only {axis_w_pt:.1f} pt per metric axis "
            f"(minimum {MIN_AXIS_W_PT:.1f} pt); reduce displayed metrics or shorten labels"
        )

    plot_h_pt = len(page_strata) * row_pitch_pt
    page_h_pt = top_pt + plot_h_pt + bottom_pt
    fig = plt.figure(figsize=(PAGE_W_PT / PT_PER_INCH, page_h_pt / PT_PER_INCH))

    for column, (metric_name, title) in enumerate(titles.items()):
        x_pt = name_w_pt + column * (axis_w_pt + COLUMN_GAP_PT)
        ax = add_axes_pt(fig, x_pt, bottom_pt, axis_w_pt, plot_h_pt)
        draw_metric_horizontal(ax, frame, metric_name, page_strata, intervals)
        if column == len(titles) - 1:
            draw_horizontal_counts(ax, counts, count_w_pt)
        _, xlabel = METRICS[metric_name]
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        if column:
            ax.set_yticklabels([])

    return fig, page_h_pt


@app.command()
def rows(  # noqa: PLR0913 - runtag, cell, family, metric, destination and floor are independent CLI options
    runtag: str = typer.Option(DEFAULT_RUNTAG, help="Suite run tag"),
    cell_root: Path = typer.Option(
        ...,
        help="Built cell root, for the stratum manifest",
    ),
    family: str = typer.Option("head_to_head", help="'head_to_head' or 'capability'"),
    metric: str = typer.Option(
        "pep_recall", help=f"One of {', '.join(METRICS)}, or 'both' for side-by-side recall and precision"
    ),
    out_dir: Path = typer.Option(Path("outputs/compositing"), help="Destination directory"),
    min_psms: int = typer.Option(
        DEFAULT_MIN_PSMS, help="Display floor: strata thinner than this are scored but not drawn"
    ),
) -> None:
    """Emit PDF/PNG pages with full horizontal modification names and exact PSM counts."""
    if family not in {"head_to_head", "capability"}:
        raise ValueError(f"unknown family {family!r}; expected 'head_to_head' or 'capability'")
    columns = tuple(METRICS) if metric == "both" else (metric,)
    unknown = [name for name in columns if name not in METRICS]
    if unknown:
        raise ValueError(f"unknown metric {unknown[0]!r}; expected one of {', '.join(METRICS)} or 'both'")

    apply_panel_style()
    frame, intervals = load_panel_data(runtag, cell_root, min_psms)
    write_panel_evidence(frame, out_dir)
    strata = ordered_strata(frame, family)
    if not strata:
        raise ValueError(f"no strata in family {family!r}")

    capability_only = family == "capability"
    plot_frame = frame[frame.stratum.isin(strata) & frame.short_metric.isin(columns)].copy()
    if capability_only:
        plot_frame = plot_frame[plot_frame.model.isin(CAPABILITY_COMPARISON_MODELS)].copy()
        assert not plot_frame.empty, "capability comparison requires AlphaNovo or RNoVA rows"

    legend_height_pt = measure_panel_legend_height_pt(PAGE_W_PT, plot_frame, capability_only=capability_only)
    metric_slug = "recall_precision" if metric == "both" else metric
    stem = f"ptm_holdout_v083_rows_{metric_slug}_{family}"
    save_panel_legend(plot_frame, out_dir, f"{stem}_legend", capability_only=capability_only)

    sample_titles = [_panel_title(name, family, plot_frame, len(strata), " (1 of 2)") for name in columns]
    top_pt = measure_title_band_pt(sample_titles) + plot_settings.linewidths["large"]
    bottom_fixed_pt = FOOTER_BAND_PT + legend_height_pt + LEGEND_GAP_PT + X_AXIS_BAND_PT
    available_plot_h_pt = ROWS_PAGE_HEIGHT_PT - top_pt - bottom_fixed_pt
    per_page = int(available_plot_h_pt // MIN_ROW_PITCH_PT)
    if per_page < 1:
        raise ValueError("the measured legend leaves no room for modification panels")
    pages = [strata[index : index + per_page] for index in range(0, len(strata), per_page)]

    for page, page_strata in enumerate(pages, start=1):
        part = "" if len(pages) == 1 else f" ({page} of {len(pages)})"
        titles = {name: _panel_title(name, family, plot_frame, len(page_strata), part) for name in columns}
        page_frame = plot_frame[plot_frame.stratum.isin(page_strata)]
        fig, page_h_pt = _draw_metric_columns(page_frame, intervals, page_strata, titles, (top_pt, bottom_fixed_pt))
        draw_panel_legends(fig, page_frame, capability_only=capability_only, bottom_pt=FOOTER_BAND_PT)
        fig.text(
            0.5,
            2.0 / page_h_pt,
            _footer_text(family, columns),
            ha="center",
            va="bottom",
            fontsize=plot_settings.font_sizes["small"],
        )
        fig.canvas.draw()
        validate_stroke_widths(fig)
        validate_legend_height(fig, legend_height_pt)

        suffix = "" if len(pages) == 1 else f"_part{page}"
        pdf_path = out_dir / f"{stem}{suffix}.pdf"
        save_artwork(fig, pdf_path)
        plt.close(fig)
        logger.info(
            f"{len(page_strata)} modifications x {len(columns)} metric(s), full names, "
            f"{PAGE_W_PT / PT_PER_INCH * 25.4:.1f} x {page_h_pt / PT_PER_INCH * 25.4:.1f} mm -> "
            f"{pdf_path.with_suffix('.png')}"
        )


if __name__ == "__main__":
    app()
