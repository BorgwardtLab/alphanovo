"""Render the supplementary precision-recall, precision-coverage and recall-coverage panels."""

import shlex
import sys
from itertools import pairwise
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import Bbox

from alphanovo.utils.figures.bands import (
    normalize_figure_strokes,
    normalize_tick_label_sizes,
    validate_stroke_widths,
    validate_tick_label_sizes,
)
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style, create_figure
from alphanovo.utils.figures.layout import (
    check_artwork,
    panel_letter,
    save_artwork,
    set_axes_rect_pt,
    title_baseline_pt,
)
from experiments.benchmark.compositing import render_benchmark as main
from experiments.benchmark.native_score_threshold import _validate_frames
from experiments.benchmark.plotting import model_legend_handles, ordered_models
from experiments.benchmark.pr_reporting import full_threshold_curve

app = typer.Typer(add_completion=False, help=__doc__)

PAGE_WIDTH_PT = plot_settings.preset_sizes["double"] / 25.4 * 72
PANEL_LEFT_PT = 34.0
PANEL_RIGHT_PT = 10.0
PANEL_GAP_PT = 22.0
PANEL_WIDTH_PT = (PAGE_WIDTH_PT - PANEL_LEFT_PT - PANEL_RIGHT_PT - 2 * PANEL_GAP_PT) / 3
PANEL_HEIGHT_PT = 88.0
ROW_GAP_PT = 30.0
PANEL_BOTTOM_PT = 44.0
HEADER_HEIGHT_PT = 42.0
PAGE_HEIGHT_PT = PANEL_BOTTOM_PT + 3 * PANEL_HEIGHT_PT + 2 * ROW_GAP_PT + HEADER_HEIGHT_PT
LEGEND_BOTTOM_PT = 2.0
FAMILIES = (
    ("precision-recall", "recall", "precision"),
    ("precision-coverage", "coverage", "precision"),
    ("recall-coverage", "coverage", "recall"),
)
AXIS_LABELS = {
    "precision": "Precision (matched / retained)",
    "recall": "Recall (matched / N)",
    "coverage": "Coverage (retained / N)",
}


def _load_curves(data: main.BenchmarkData, psm_root: Path) -> dict[str, dict[str, pd.DataFrame]]:
    models = ordered_models(data.table.loc[data.table["dataset"].eq(main.DATASET), "model"])
    frames = {
        model: pd.read_csv(
            psm_root / "psm" / f"{model}_{main.DATASET}.csv",
            float_precision="round_trip",
            dtype=dict.fromkeys(["spectrum_id", "input_entry_id", "source_spectrum_id"], str),
        )
        for model in models
    }
    _validate_frames(frames)
    grouped = {}
    for (label, species), heading, total in zip(data.groups, data.columns, data.totals, strict=True):
        assert tuple(species) == tuple(heading[1])
        assert set(data.regime_curves[label]) == set(models)
        grouped[label] = {}
        for model, frame in frames.items():
            population = frame.loc[frame["species"].isin(species)]
            assert len(population) == total
            assert set(population["species"]) == set(species)
            grouped[label][model] = full_threshold_curve(population)
    assert sum(data.totals) == len(next(iter(frames.values())))
    return grouped


def _make_figure(
    data: main.BenchmarkData, frames: main.RegimeCurves, bold_font: FontProperties
) -> tuple[Figure, list[list[Axes]]]:
    assert len(data.columns) == len(data.groups) == len(data.totals) == 3
    assert set(frames) == {label for label, _ in data.groups}
    models = ordered_models(data.table.loc[data.table["dataset"].eq(main.DATASET), "model"])
    handles = dict(zip(ordered_models(models), model_legend_handles(models, markers=True), strict=True))
    with mpl.rc_context({"path.simplify": False}):
        apply_panel_style()
        fig, grid = create_figure(nrows=3, ncols=3, figsize=(PAGE_WIDTH_PT / 72, PAGE_HEIGHT_PT / 72))
        fig.set_layout_engine(None)
        axes = [[grid.next() for _ in range(3)] for _ in range(3)]
        for column, ((label, _), heading, total) in enumerate(zip(data.groups, data.columns, data.totals, strict=True)):
            assert set(frames[label]) == set(models)
            for row, (family, x_metric, y_metric) in enumerate(FAMILIES):
                ax = axes[row][column]
                for model in ordered_models(models):
                    points = frames[label][model].sort_values("coverage", kind="stable")
                    handle = handles[model]
                    ax.plot(
                        points[x_metric],
                        points[y_metric],
                        color=handle.get_color(),
                        linewidth=handle.get_linewidth(),
                        marker=handle.get_marker(),
                        markersize=handle.get_markersize(),
                        markevery=[len(points) - 1] if len(points) else [],
                        clip_on=False,
                        zorder=4 if model == "AlphaNovo" else 3,
                        gid=f"{family}-{model}",
                    )
                set_axes_rect_pt(
                    ax,
                    PANEL_LEFT_PT + column * (PANEL_WIDTH_PT + PANEL_GAP_PT),
                    PANEL_BOTTOM_PT + (2 - row) * (PANEL_HEIGHT_PT + ROW_GAP_PT),
                    PANEL_WIDTH_PT,
                    PANEL_HEIGHT_PT,
                )
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_xticks([0, 0.5, 1])
                ax.set_yticks([0, 0.5, 1])
                ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
                ax.grid(alpha=0.2)
                ax.set_xlabel(AXIS_LABELS[x_metric], labelpad=1)
                if column:
                    ax.tick_params(axis="y", labelleft=False)
                else:
                    ax.set_ylabel(AXIS_LABELS[y_metric], labelpad=1)
            main._draw_benchmark_header(axes[0][column], heading, total, column)
        legend = fig.legend(
            handles=list(handles.values()),
            loc="lower center",
            bbox_to_anchor=(0.5, LEGEND_BOTTOM_PT / PAGE_HEIGHT_PT),
            frameon=False,
            ncol=6,
            fontsize=plot_settings.font_sizes["medium"],
            borderaxespad=0,
            borderpad=0,
            columnspacing=1.0,
            handlelength=1.5,
            handletextpad=0.4,
            labelspacing=0.3,
        )
        for text in legend.get_texts():
            if text.get_text() == "AlphaNovo":
                text.set_fontproperties(bold_font)
                text.set_fontsize(plot_settings.font_sizes["medium"])
        normalize_tick_label_sizes(fig, main.CELL_TICK_LABEL_SIZE_PT)
        normalize_figure_strokes(fig)
        fig.canvas.draw()
        main._align_benchmark_headers(fig, axes)
        fig.canvas.draw()
        for index, axis in enumerate(axis for row in axes for axis in row):
            baseline = title_baseline_pt(axis) if index < 3 else PAGE_HEIGHT_PT * (1 - axis.get_position().y1) - 6
            text = panel_letter(fig, axis.get_position().x0 * PAGE_WIDTH_PT - 25, baseline, chr(97 + index))
            text.set_fontproperties(bold_font)
            text.set_fontsize(plot_settings.panel_label["size"])
            text.set_gid(f"supplement-panel-letter-{chr(97 + index)}")
        fig.canvas.draw()
        _validate_layout(fig, axes)
    return fig, axes


def _validate_layout(fig: Figure, axes: main.AxesGrid) -> None:
    renderer = fig.canvas.get_renderer()
    scale = fig.dpi / 72
    for row in axes:
        boxes = [axis.get_tightbbox(renderer) for axis in row]
        for left, right in pairwise(boxes):
            assert left.x1 <= right.x0 + 0.5, "adjacent regime panels overlap"
        for axis in row:
            box = axis.get_window_extent(renderer)
            assert np.allclose(
                [box.width, box.height], np.array([PANEL_WIDTH_PT, PANEL_HEIGHT_PT]) * scale, rtol=0, atol=1e-6
            )
    for column in zip(*axes, strict=True):
        for upper, lower in pairwise(column):
            assert upper.get_tightbbox(renderer).y0 > lower.get_tightbbox(renderer).y1, "curve families overlap"
    legend = fig.legends[0].get_window_extent(renderer)
    labels_bottom = min(axis.get_tightbbox(renderer).y0 for axis in axes[-1])
    assert labels_bottom >= legend.y1 + 2 * scale, "coverage labels overlap the shared legend"
    main._validate_benchmark_headers(fig, axes)
    validate_stroke_widths(fig)
    validate_tick_label_sizes(fig, main.CELL_TICK_LABEL_SIZE_PT)
    check_artwork(fig)
    ink = Bbox.union([axis.get_tightbbox(renderer) for row in axes for axis in row] + [legend])
    assert min(ink.width / fig.bbox.width, ink.height / fig.bbox.height) >= 0.92


def _plotted_curves(data: main.BenchmarkData, frames: main.RegimeCurves) -> pd.DataFrame:
    points = []
    for benchmark, ((label, species), total) in enumerate(zip(data.groups, data.totals, strict=True)):
        points.extend(
            frames[label][model]
            .sort_values("coverage", kind="stable")
            .assign(
                model=model,
                dataset=main.DATASET,
                benchmark=benchmark,
                regime=label.split("\n")[0],
                species=";".join(species),
                reference_entries=total,
            )
            for model in ordered_models(frames[label])
        )
    return pd.concat(points, ignore_index=True)


def _curve_summary(data: main.BenchmarkData, frames: main.RegimeCurves) -> pd.DataFrame:
    records = []
    for benchmark, ((label, species), total) in enumerate(zip(data.groups, data.totals, strict=True)):
        for model in ordered_models(frames[label]):
            points = frames[label][model]
            endpoint = (
                points.iloc[0].to_dict()
                if len(points)
                else {
                    "threshold": np.nan,
                    "retained_predictions": 0,
                    "correct_retained_predictions": 0,
                    "precision": np.nan,
                    "recall": 0.0,
                    "coverage": 0.0,
                }
            )
            records.append(
                dict(
                    model=model,
                    dataset=main.DATASET,
                    benchmark=benchmark,
                    regime=label.split("\n")[0],
                    species=";".join(species),
                    reference_entries=total,
                    threshold_count=len(points),
                    **points.attrs,
                    **endpoint,
                )
            )
    summary = pd.DataFrame(records)
    for column in ("retained_predictions", "correct_retained_predictions"):
        summary[column] = summary[column].astype(np.int64)
    return summary


def _write_note(output_dir: Path, data: main.BenchmarkData, psm_root: Path) -> None:
    command = (
        "uv run --no-sync python -m experiments.benchmark.compositing.render_regime_curves \\\n"
        f"  --figure-data {shlex.quote(str(output_dir / 'cache/base_figure_data.zip'))} \\\n"
        f"  --psm-root {shlex.quote(str(psm_root))} \\\n"
        f"  --output-dir {shlex.quote(str(output_dir))}"
    )
    populations = "\n".join(
        f"- {label.split(chr(10))[0]}: {', '.join(species)}; N = {total:,} reference PSMs."
        for (label, species), total in zip(data.groups, data.totals, strict=True)
    )
    note = (
        "# All-threshold benchmark curves\n\n"
        "Panels a-c show precision-recall; d-f show precision-coverage; g-i show recall-coverage. "
        "Precision = mass-matched retained predictions / retained predictions; recall = mass-matched "
        "retained predictions / all reference PSMs (N); coverage = retained predictions / N. "
        "Counts refer to benchmark entries, including repeated peptides.\n\n"
        + populations
        + "\n\nC. velia and O. latipes are pooled before ranking. The original composite supplies the "
        "model roster, group definitions and reference totals. Curves are recalculated from the saved "
        "scored PSM tables at every distinct native score, with round-trip CSV float parsing. Each point "
        "retains all emitted predictions with score >= cutoff, including the entire score-tie group. "
        "The existing curve population excludes missing/unparseable scores and includes infinite scores. "
        "All reference entries remain in N, including abstentions and missing scores. This includes the "
        "RNoVA negative-infinity predictions at the final threshold; the main figure's pseudo-FDR "
        "selection uses finite scores. Correctness is the saved peptide mass match (0.5 Da cumulative "
        "and 0.1 Da residue tolerance). Native score units differ across models.\n\n"
        "Every operating point is plotted in increasing coverage order, including precision dips and "
        "vertical segments at repeated recall. No point sampling, smoothing, precision envelope, artificial "
        "origin or endpoint is added. Precision for an empty retained set is undefined and is not plotted. "
        "Both axes span 0-100%; each model stops at its last measured operating point. The empirical "
        "curves have no confidence bands: the original cache's sampled/interpolated intervals are not "
        "used for these full-threshold curves.\n\n"
        "plotted_curves.csv contains every threshold's counts, rates and population metadata, shared "
        "by all three curve families. curve_summary.csv records scored, missing and abstaining PSM "
        "counts and final operating points. cache/base_figure_data.zip is an isolated copy of the "
        "original composite data. regime_curves.pdf has editable text and vector curves; "
        "regime_curves.png is the 300 dpi preview. caption.md is a draft supplementary caption. "
        "The main figure is unchanged.\n\nRun from the repository root:\n\n```bash\n" + command + "\n```\n"
    )
    (output_dir / "README.md").write_text(note)
    (output_dir / "caption.md").write_text(Path(__file__).with_name("regime_curves_caption.md").read_text())


@app.command()
def render(
    figure_data: Path = typer.Option(..., exists=True, dir_okay=False, help="Saved species/HLA composite data ZIP."),
    psm_root: Path = typer.Option(..., exists=True, file_okay=False, help="Figure-data directory containing psm/."),
    output_dir: Path = typer.Option(
        Path("outputs/benchmark/regime_curves"), file_okay=False, help="Destination for artwork and isolated plot data."
    ),
) -> None:
    """Save three all-threshold curve families for the pooled benchmark regimes.

    Parameters
    ----------
    figure_data : pathlib.Path
        Existing composite ZIP defining the model roster, populations and groups.
    psm_root : pathlib.Path
        Saved figure-data directory containing the scored model PSM tables.
    output_dir : pathlib.Path
        Destination for editable PDF, PNG, plotted statistics and reproduction note.
    """
    output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    cache = output_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "render.log")
    payload = figure_data.read_bytes()
    data = main._deserialize_figure_data(payload).benchmark
    (cache / "base_figure_data.zip").write_bytes(payload)
    frames = _load_curves(data, psm_root)
    logger.info(
        "Loaded {} complete threshold groups", sum(len(curve) for group in frames.values() for curve in group.values())
    )
    with main._bold_manuscript_font(output_dir / "regime_curves.pdf") as bold_font:
        fig, _ = _make_figure(data, frames, bold_font)
        try:
            with mpl.rc_context({"path.simplify": False}):
                apply_panel_style()
                save_artwork(fig, output_dir / "regime_curves.pdf")
        finally:
            plt.close(fig)
    _plotted_curves(data, frames).to_csv(output_dir / "plotted_curves.csv", index=False)
    _curve_summary(data, frames).to_csv(output_dir / "curve_summary.csv", index=False)
    _write_note(output_dir, data, psm_root)
    logger.info(
        "Saved all-threshold regime curves at {:.2f} x {:.2f} mm: {}",
        PAGE_WIDTH_PT / 72 * 25.4,
        PAGE_HEIGHT_PT / 72 * 25.4,
        output_dir,
    )


if __name__ == "__main__":
    app()
