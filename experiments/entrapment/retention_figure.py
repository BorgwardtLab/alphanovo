"""Supplementary trade-off of combined entrapment FDP against retained additional targets.

Each point of the DIA q-value sweep becomes one point per entrapment construction: the
nine-species mean combined FDP against the targets accepted at that cutoff, pooled over the
nine species and divided by the pooled count at q <= 0.01 without the per-peptide filter.
``fdp_retention_combined`` shows cutoffs up to 1 %; ``fdp_retention_full_sweep`` shows every
cutoff and the same sweep under the per-peptide filter.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from alphanovo.utils.figures import layout
from alphanovo.utils.figures.colors import BLUE, MUTED, ORANGE
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style, percent_ticks
from alphanovo.utils.figures.units import PT_PER_MM
from alphanovo.utils.logging import configure_logging
from experiments.entrapment.calibration import WORKING_LEVEL
from experiments.entrapment.panel_bcde_calibration import OUT_DIR

DEFAULT_OUT_DIR = Path("results/entrapment_retention")
PAGE_W_PT = plot_settings.preset_sizes["single"] * PT_PER_MM
AXES_H_PT = 64.0
ARM_STYLE = {"foreign": (BLUE, "Foreign"), "shuffled": (ORANGE, "Shuffled")}
MARKER_SIZE = 3.5

app = typer.Typer(add_completion=False)


def retention_curves(sweep: pd.DataFrame) -> pd.DataFrame:
    """Mean combined FDP and pooled target retention per construction, filter and q cutoff.

    Parameters
    ----------
    sweep : pd.DataFrame
        ``panel_bcde_calibration.csv`` rows with ``arm``, ``evidence_filter``, ``q_cut``,
        ``N_T`` and ``combined``.

    Returns
    -------
    pd.DataFrame
        One row per ``arm``, ``evidence_filter`` and ``q_cut`` with ``combined`` (percent)
        and ``retention`` (percent of the pooled q <= 1 % count without the filter).

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.entrapment.retention_figure import retention_curves
    >>> sweep = pd.DataFrame(
    ...     {
    ...         "arm": "foreign",
    ...         "evidence_filter": ["none", "none", "accept_list", "accept_list"],
    ...         "q_cut": [0.005, 0.01, 0.005, 0.01],
    ...         "N_T": [80, 100, 70, 90],
    ...         "combined": [0.5, 1.0, 0.2, 0.4],
    ...     }
    ... )
    >>> retention_curves(sweep).retention.tolist()
    [70.0, 90.0, 80.0, 100.0]
    """
    grouped = sweep.groupby(["arm", "evidence_filter", "q_cut"], as_index=False).agg(
        N_T=("N_T", "sum"), combined=("combined", "mean")
    )
    working = grouped[(grouped.evidence_filter == "none") & ((grouped.q_cut - WORKING_LEVEL).abs() < 1e-12)]
    denominator = grouped.arm.map(working.set_index("arm").N_T)
    return grouped.assign(retention=100 * grouped.N_T / denominator)


def _working_point(curves: pd.DataFrame, arm: str, evidence_filter: str) -> pd.Series:
    rows = curves[(curves.arm == arm) & (curves.evidence_filter == evidence_filter)]
    return rows.loc[(rows.q_cut - WORKING_LEVEL).abs().idxmin()]


def _label_working_points(ax: plt.Axes, curves: pd.DataFrame) -> None:
    size = plot_settings.font_sizes["small"]
    low, high = ax.get_ylim()
    # The working points sit near full retention, where both curves rise, so the labels stand in a
    # column right of the axes at their points' heights, stacked apart, with a leader to each point.
    points = sorted(
        (
            (_working_point(curves, arm, evidence_filter), color)
            for arm, (color, _) in ARM_STYLE.items()
            for evidence_filter in ("none", "accept_list")
        ),
        key=lambda item: item[0].combined,
    )
    previous = None
    for point, color in points:
        y_pt = (point.combined - low) / (high - low) * AXES_H_PT
        label_pt = y_pt if previous is None else max(y_pt, previous + 1.2 * size)
        ax.annotate(
            f"{point.combined:.2f}%",
            (point.retention, point.combined),
            xytext=(1.0, label_pt),
            textcoords=("axes fraction", "axes points"),
            ha="left",
            va="center",
            fontsize=size,
            color=color,
            arrowprops={
                "arrowstyle": "-",
                "color": MUTED,
                "linewidth": plot_settings.linewidths["small"],
                "shrinkA": 2,
                "shrinkB": 3,
            },
        )
        previous = label_pt


def _draw(ax: plt.Axes, curves: pd.DataFrame, *, full_sweep: bool) -> None:
    widths = plot_settings.linewidths
    shown = curves if full_sweep else curves[curves.q_cut <= WORKING_LEVEL + 1e-12]
    for arm, (color, _) in ARM_STYLE.items():
        line = shown[(shown.arm == arm) & (shown.evidence_filter == "none")]
        ax.plot(line.retention, line.combined, color=color, linewidth=widths["large"], zorder=3)
        if full_sweep:
            gated = shown[(shown.arm == arm) & (shown.evidence_filter == "accept_list")]
            ax.plot(gated.retention, gated.combined, color=color, linewidth=widths["large"], linestyle=":", zorder=3)
        for evidence_filter, marker in (("none", "o"), ("accept_list", "s")):
            point = _working_point(curves, arm, evidence_filter)
            ax.plot(point.retention, point.combined, marker=marker, markersize=MARKER_SIZE, color=color, zorder=4)
    ax.axhline(1.0, color=MUTED, linestyle=":", linewidth=widths["small"], zorder=1)
    ax.set_xlim(0, max(105.0, float(shown.retention.max()) + 2))
    ax.set_ylim(0, None)
    if not full_sweep:
        _label_working_points(ax, curves)
    percent_ticks(ax.xaxis, ax.yaxis)
    ax.set_xlabel("additional targets retained (% of q ≤ 1% set)")
    ax.set_ylabel("combined FDP")


def _legend(fig: plt.Figure, *, full_sweep: bool) -> Legend:
    widths = plot_settings.linewidths
    handles = [
        Line2D([], [], color=color, linewidth=widths["large"], label=label) for color, label in ARM_STYLE.values()
    ]
    handles += [
        Line2D([], [], color=MUTED, marker="o", linestyle="", markersize=MARKER_SIZE, label="q ≤ 1%"),
        Line2D([], [], color=MUTED, marker="s", linestyle="", markersize=MARKER_SIZE, label="q ≤ 1%, PEP ≤ 0.01"),
    ]
    if full_sweep:
        handles.append(Line2D([], [], color=MUTED, linestyle=":", linewidth=widths["large"], label="PEP ≤ 0.01 sweep"))
    return fig.legend(handles=handles, ncol=len(handles), loc="center")


def render(curves: pd.DataFrame, pdf_path: Path, *, full_sweep: bool) -> None:
    """Draw one retention panel on a one-column page sized to its content."""
    fig = plt.figure(figsize=(PAGE_W_PT / 72, 2 * AXES_H_PT / 72), dpi=plot_settings.resolution["dpi"])
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])
    _draw(ax, curves, full_sweep=full_sweep)
    legend = _legend(fig, full_sweep=full_sweep)

    def place() -> list[float]:
        left, top, right, bottom = layout.decorations_pt(ax)
        _, legend_top, _, legend_bottom = layout.extent_pt(fig, [legend])
        legend_h = legend_bottom - legend_top
        axes_top = legend_h + layout.LEGEND_GAP_PT + top
        height = axes_top + AXES_H_PT + bottom
        fig.set_size_inches(PAGE_W_PT / 72, height / 72)
        ax.set_position(layout.page_rect(fig, left, axes_top, PAGE_W_PT - left - right, AXES_H_PT))
        legend.set_bbox_to_anchor(layout.page_point(fig, PAGE_W_PT / 2, legend_h / 2), transform=fig.transFigure)
        return [height, left, right, top, bottom, legend_h]

    layout.settle_layout(fig, place)
    layout.save_artwork(fig, pdf_path)
    plt.close(fig)
    logger.info("wrote {}", pdf_path)


@app.command()
def main(
    calibration: Path = typer.Option(
        OUT_DIR / "panel_bcde_calibration.csv", help="panel_bcde_calibration.csv of the DIA q-value sweep."
    ),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Destination of the two retention PDFs and their PNG previews."),
) -> None:
    """Render the q-cutoff and full-sweep retention panels and log the working-point values."""
    configure_logging()
    apply_panel_style()
    curves = retention_curves(pd.read_csv(calibration))
    for arm in ARM_STYLE:
        for evidence_filter in ("none", "accept_list"):
            point = _working_point(curves, arm, evidence_filter)
            logger.info(
                "{} {}: N_T {:,}, retention {:.2f}%, combined {:.2f}%",
                arm,
                evidence_filter,
                int(point.N_T),
                point.retention,
                point.combined,
            )
    render(curves, out_dir / "fdp_retention_combined.pdf", full_sweep=False)
    render(curves, out_dir / "fdp_retention_full_sweep.pdf", full_sweep=True)


if __name__ == "__main__":
    app()
