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
from alphanovo.utils.figures.defaults import MAX_FIGURE_HEIGHT_MM
from alphanovo.utils.figures.layout import POINTS_PER_INCH, add_axes_pt
from experiments.benchmark.ptm_holdout_panels import (
    DEFAULT_MIN_PSMS,
    METRICS,
    draw_metric_horizontal,
    load_intervals,
    load_panel_data,
    measure_name_column_pt,
    ordered_strata,
    panel_legend_entries,
    stratum_labels,
    validate_legend_height,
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
TOP_PT = 20.0
#: The model and capability key must clear the x label above and page edge below. The reserved
#: band is large enough for the wrapped key and is checked against the rendered artist below.
LEGEND_H_PT = 26.0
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
    strata = ordered_strata(frame, family)
    if not strata:
        raise ValueError(f"no strata in family {family!r}")

    # Rows are a fixed pitch, so how many fit a page is arithmetic, not a guess. Chunk to that and
    # emit numbered parts rather than raising: a family that outgrows one page is expected once the
    # display floor drops, and silently dropping its tail would be worse than a second file.
    ceiling_pt = MAX_FIGURE_HEIGHT_MM / 25.4 * POINTS_PER_INCH
    per_page = int((ceiling_pt - TOP_PT - LEGEND_H_PT - BOTTOM_PT) // ROW_PITCH_PT)
    pages = [strata[index : index + per_page] for index in range(0, len(strata), per_page)]

    columns = list(METRICS)
    name_w_pt = measure_name_column_pt(stratum_labels(frame, strata)) + NAME_GAP_PT
    axis_w_pt = (PAGE_W_PT - name_w_pt - RIGHT_PT - COLUMN_GAP_PT * (len(columns) - 1)) / len(columns)

    for page, page_strata in enumerate(pages, start=1):
        plot_h_pt = len(page_strata) * ROW_PITCH_PT
        page_h_pt = TOP_PT + plot_h_pt + LEGEND_H_PT + BOTTOM_PT
        fig = plt.figure(figsize=(PAGE_W_PT / POINTS_PER_INCH, page_h_pt / POINTS_PER_INCH))
        plotted: set[str] = set()

        for column, metric in enumerate(columns):
            x_pt = name_w_pt + column * (axis_w_pt + COLUMN_GAP_PT)
            ax = add_axes_pt(fig, x_pt, BOTTOM_PT + LEGEND_H_PT, axis_w_pt, plot_h_pt)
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
        handles, labels = panel_legend_entries(legend_frame, list(plotted), intervals)
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 2.0 / page_h_pt),
            frameon=False,
            ncol=min(len(handles), 6),
            borderpad=0.0,
            labelspacing=0.2,
            handleheight=0.6,
        )

        fig.canvas.draw()
        validate_stroke_widths(fig)
        validate_legend_height(fig, LEGEND_H_PT)
        validate_text_sizes(list(fig.findobj(Text)))

        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = "" if len(pages) == 1 else f"_part{page}"
        written = save_figure_formats(
            fig, out_dir, f"ptm_holdout_v083_rows_{family}{suffix}", savefig_kwargs={"bbox_inches": None}
        )
        plt.close(fig)
        logger.info(
            f"{len(page_strata)} modifications x {len(columns)} metrics, full names, "
            f"183.0 x {page_h_pt / POINTS_PER_INCH * 25.4:.1f} mm -> {written}"
        )


if __name__ == "__main__":
    app()
