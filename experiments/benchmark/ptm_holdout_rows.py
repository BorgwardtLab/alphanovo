"""Row-per-modification composite: recall on the left, precision on the right.

The stacked composite puts modifications on the x axis, which forces their names into a 45-degree
tick stack whose height grows with the label. That is why it truncates: at 183 mm a
`Pro->(1S,3S,5S)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P` tick would eat the page.

Turned on its side the problem disappears. Modification names read horizontally at their full
length and cost WIDTH, which a 183 mm measure has to spare; the metric value takes the x axis, so
`recall | precision` is literally left and right, and one modification is one row straight across
both panels.

Height is the constraint instead, and it is linear in the stratum count -- so the figure is emitted
per family, and the ceiling guard raises with numbers rather than silently squashing rows.

    uv run python -m experiments.benchmark.ptm_holdout_rows --family head_to_head
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import typer
from loguru import logger
from matplotlib.text import Text

from alphanovo.utils.figures.bands import validate_stroke_widths, validate_text_sizes
from alphanovo.utils.figures.defaults import MAX_FIGURE_HEIGHT_MM, plot_settings
from alphanovo.utils.figures.layout import POINTS_PER_INCH, add_axes_pt
from experiments.benchmark.ptm_holdout_composite import measure_title_band_pt
from experiments.benchmark.ptm_holdout_panels import (
    DEFAULT_MIN_PSMS,
    METRICS,
    draw_metric_horizontal,
    draw_panel_legends,
    load_intervals,
    load_panel_data,
    measure_name_column_pt,
    measure_panel_legend_height_pt,
    ordered_strata,
    save_panel_legend,
    stratum_labels,
    validate_legend_height,
    write_panel_evidence,
)
from experiments.immunopeptidomics.shared.panel_style import (
    apply_panel_style,
    save_figure_formats,
)

app = typer.Typer(add_completion=False, help=__doc__)

#: Full manuscript measure; 183 mm is the artwork ceiling, not a preference.
PAGE_W_PT = 183.0 / 25.4 * POINTS_PER_INCH

#: Gap between the name column and the first axis. The column itself is not a constant: it is
#: measured from the names the figure draws, because clipping a chemistry name is the whole thing
#: this layout exists to avoid, and the longest token moves whenever the display floor does.
NAME_GAP_PT = 6.0

#: Vertical pitch per modification row. 7.4 pt carries a 5 pt label with its descenders and leaves
#: the marker room; below about 7 pt consecutive names touch.
ROW_PITCH_PT = 7.4

COLUMN_GAP_PT = 16.0
RIGHT_PT = 8.0
BOTTOM_PT = 26.0


@app.command()
def rows(
    runtag: str = typer.Option("20260628", help="Suite run tag"),
    cell_root: Path = typer.Option(
        Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/curated/ptm_holdout_v083_full"),
        help="Built cell root, for the stratum manifest",
    ),
    family: str = typer.Option("head_to_head", help="'head_to_head' or 'capability'"),
    out_dir: Path = typer.Option(Path("outputs/compositing"), help="Destination directory"),
    min_psms: int = typer.Option(
        DEFAULT_MIN_PSMS, help="Display floor: strata thinner than this are scored but not drawn"
    ),
) -> None:
    """Emit one PDF/PNG with recall and precision side by side, one row per modification."""
    if family not in {"head_to_head", "capability"}:
        raise ValueError(f"unknown family {family!r}; expected 'head_to_head' or 'capability'")
    apply_panel_style()
    frame, _ = load_panel_data(runtag, cell_root, min_psms)
    intervals = load_intervals(runtag)
    write_panel_evidence(frame, out_dir)
    strata = ordered_strata(frame, family)
    if not strata:
        raise ValueError(f"no strata in family {family!r}")
    legend_frame = frame[frame.stratum.isin(strata)]
    legend_height_pt = measure_panel_legend_height_pt(
        PAGE_W_PT, legend_frame, list(legend_frame.panel_key.unique()), intervals
    )
    save_panel_legend(
        legend_frame,
        list(legend_frame.panel_key.unique()),
        out_dir,
        f"ptm_holdout_v083_rows_{family}_legend",
        intervals,
    )

    # Rows are a fixed pitch, so how many fit a page is arithmetic, not a guess. Chunk to that and
    # emit numbered parts rather than raising: a family that outgrows one page is expected once the
    # display floor drops, and silently dropping its tail would be worse than a second file.
    columns = list(METRICS)
    top_pt = measure_title_band_pt([METRICS[name][0] for name in columns]) + plot_settings.linewidths["large"]
    ceiling_pt = MAX_FIGURE_HEIGHT_MM / 25.4 * POINTS_PER_INCH
    per_page = int((ceiling_pt - top_pt - legend_height_pt - BOTTOM_PT) // ROW_PITCH_PT)
    if per_page < 1:
        raise ValueError("the measured legend leaves no room for modification panels")
    pages = [strata[index : index + per_page] for index in range(0, len(strata), per_page)]

    for page, page_strata in enumerate(pages, start=1):
        name_w_pt = measure_name_column_pt(stratum_labels(frame, page_strata)) + NAME_GAP_PT
        axis_w_pt = (PAGE_W_PT - name_w_pt - RIGHT_PT - COLUMN_GAP_PT * (len(columns) - 1)) / len(columns)
        plot_h_pt = len(page_strata) * ROW_PITCH_PT
        page_h_pt = top_pt + plot_h_pt + legend_height_pt + BOTTOM_PT
        fig = plt.figure(figsize=(PAGE_W_PT / POINTS_PER_INCH, page_h_pt / POINTS_PER_INCH))
        plotted: set[str] = set()

        for column, metric in enumerate(columns):
            x_pt = name_w_pt + column * (axis_w_pt + COLUMN_GAP_PT)
            ax = add_axes_pt(fig, x_pt, BOTTOM_PT + legend_height_pt, axis_w_pt, plot_h_pt)
            plotted.update(draw_metric_horizontal(ax, frame, metric, page_strata, intervals))
            title, xlabel = METRICS[metric]
            part = "" if len(pages) == 1 else f" ({page} of {len(pages)})"
            ax.set_title(f"{title}{part}")
            ax.set_xlabel(xlabel)
            # Only the leftmost column carries the modification names; repeating them would spend a
            # second name column of width on the same information.
            if column:
                ax.set_yticklabels([])
        legend_frame = frame[frame.stratum.isin(page_strata)]
        draw_panel_legends(fig, legend_frame, list(plotted), intervals, bottom_pt=2.0)

        fig.canvas.draw()
        validate_stroke_widths(fig)
        validate_legend_height(fig, legend_height_pt)
        validate_text_sizes(list(fig.findobj(Text)))

        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = "" if len(pages) == 1 else f"_part{page}"
        written = save_figure_formats(
            fig, out_dir, f"ptm_holdout_v083_rows_{family}{suffix}", savefig_kwargs={"bbox_inches": fig.bbox_inches}
        )
        plt.close(fig)
        logger.info(
            f"{len(page_strata)} modifications x {len(columns)} metrics, full names, "
            f"183.0 x {page_h_pt / POINTS_PER_INCH * 25.4:.1f} mm -> {written}"
        )


if __name__ == "__main__":
    app()
