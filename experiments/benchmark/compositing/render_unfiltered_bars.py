"""Render four-species peptide mass recall and precision without a score cutoff."""

from itertools import pairwise
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import typer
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
from experiments.benchmark import gallery_figures as bars
from experiments.benchmark.compositing import render_benchmark as main
from experiments.benchmark.plotting import ordered_models

app = typer.Typer(add_completion=False, help=__doc__)

OUTPUT_DIR = Path("outputs/benchmark/checkpoint_861759/figures/supplementary")
AXIS_LABELS = {
    "pep_recall": "Peptide recall (matched / N)",
    "pep_precision": "Peptide precision (matched / emitted)",
}
ESTIMATES = ["point", "ci_low", "ci_high"]
POPULATION = ["n_psms", "n_spectra", "n_backbones", "num_replicates", "seed"]
PAGE_WIDTH_PT = plot_settings.preset_sizes["double"] / 25.4 * 72
PANEL_LEFT_PT = 37
PANEL_RIGHT_PT = 3
PANEL_GAP_PT = 11
PANEL_WIDTH_PT = (PAGE_WIDTH_PT - PANEL_LEFT_PT - PANEL_RIGHT_PT - 2 * PANEL_GAP_PT) / 3
PANEL_HEIGHT_PT = 108
PANEL_BOTTOM_PT = 31
ROW_GAP_PT = 22
HEADER_HEIGHT_PT = 29
PAGE_HEIGHT_PT = PANEL_BOTTOM_PT + 2 * PANEL_HEIGHT_PT + ROW_GAP_PT + HEADER_HEIGHT_PT


def _statistics(data: main.BenchmarkData) -> pd.DataFrame:
    models = ordered_models(data.table.loc[data.table["dataset"].eq(main.DATASET), "model"])
    assert models
    assert len(data.columns) == 3
    keys = pd.MultiIndex.from_product([models, AXIS_LABELS], names=["model", "metric"])
    regimes = []
    for index, (column, total) in enumerate(zip(data.columns, data.totals, strict=True)):
        _, species, is_species = column
        key = bars.regime_column_key(species, is_species=is_species)
        source = data.direct if is_species else data.pooled
        selected = source.loc[
            source["dataset"].eq(main.DATASET) & source["species"].eq(key) & source["metric"].isin(AXIS_LABELS)
        ].set_index(["model", "metric"], verify_integrity=True)
        assert set(selected.index) == set(keys), f"incomplete model/metric grid for {key}"
        assert selected["resampling_unit"].eq("backbone").all()
        assert selected["estimand"].eq("psm_weighted").all()
        assert selected["interval_status"].eq("estimable").all()
        assert selected["point"].between(0, 1).all()
        assert selected["ci_low"].between(0, selected["ci_high"]).all()
        assert selected["ci_high"].le(1).all()
        assert selected[POPULATION].drop_duplicates().shape[0] == 1
        assert selected["n_psms"].eq(total).all()
        assert selected["num_replicates"].eq(data.bootstrap_replicates).all()
        assert 0 < selected["n_spectra"].iloc[0] <= total
        assert 0 < selected["n_backbones"].iloc[0] <= total
        estimates = selected.loc[keys, ESTIMATES + POPULATION].reset_index()
        estimates.insert(0, "regime", main._benchmark_header(column, total)[0])
        estimates.insert(0, "benchmark", index)
        regimes.append(estimates)
    result = pd.concat(regimes, ignore_index=True)
    assert result["seed"].eq(result["seed"].iloc[0]).all()
    assert len(result) == len(data.columns) * len(keys)
    return result


def _draw_panel(axis: Axes, estimates: pd.DataFrame) -> None:
    models = estimates["model"].tolist()
    intervals = {r.model: (r.point, r.ci_low, r.ci_high) for r in estimates.itertuples(index=False)}
    bars._regime_bar_panel(axis, models, intervals, {})
    for text, point in zip(axis.texts, estimates["point"], strict=True):
        text.set_text(f"{point:.2%}")
    axis.xaxis.grid(visible=False)
    axis.set_yticks([0, 0.5, 1])
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.set_xticks(
        range(len(models)),
        main._model_abbreviations(models),
        rotation=90,
        ha="center",
        va="center",
        rotation_mode="anchor",
    )
    axis.tick_params(axis="x", bottom=False, top=False, pad=main.BAR_MODEL_LABEL_PAD_PT)


def _validate_layout(fig: Figure, axes: main.AxesGrid) -> None:
    renderer = fig.canvas.get_renderer()
    for row in axes:
        for left, right in pairwise(row):
            assert left.get_tightbbox(renderer).x1 < right.get_tightbbox(renderer).x0, "regime panels overlap"
        for axis in row:
            bounds = axis.get_window_extent(renderer)
            labels = [text.get_window_extent(renderer) for text in axis.texts]
            assert all(bounds.contains(*corner) for label in labels for corner in label.get_points()), (
                "value outside axes"
            )
            assert not any(left.overlaps(right) for left, right in pairwise(labels)), "bar values overlap"
    for upper, lower in zip(*axes, strict=True):
        assert upper.get_tightbbox(renderer).y0 > lower.get_tightbbox(renderer).y1, "metric panels overlap"
    legend = fig.legends[0].get_window_extent(renderer)
    assert min(axis.get_tightbbox(renderer).y0 for axis in axes[-1]) > legend.y1 + 2 * fig.dpi / 72
    main._validate_benchmark_headers(fig, axes)
    main._validate_bar_model_labels(fig, axes)
    validate_stroke_widths(fig)
    validate_tick_label_sizes(fig, main.CELL_TICK_LABEL_SIZE_PT)
    check_artwork(fig)
    ink = Bbox.union([axis.get_tightbbox(renderer) for row in axes for axis in row] + [legend])
    assert min(ink.width / fig.bbox.width, ink.height / fig.bbox.height) >= 0.92


def _draw_figure(data: main.BenchmarkData, statistics: pd.DataFrame, bold_font: FontProperties) -> Figure:
    fig, grid = create_figure(nrows=2, ncols=3, figsize=(PAGE_WIDTH_PT / 72, PAGE_HEIGHT_PT / 72))
    fig.set_layout_engine(None)
    axes = [[grid.next() for _ in data.columns] for _ in AXIS_LABELS]
    for row, (metric, label) in enumerate(AXIS_LABELS.items()):
        for index, (column, total) in enumerate(zip(data.columns, data.totals, strict=True)):
            axis = axes[row][index]
            set_axes_rect_pt(
                axis,
                PANEL_LEFT_PT + index * (PANEL_WIDTH_PT + PANEL_GAP_PT),
                PANEL_BOTTOM_PT + (1 - row) * (PANEL_HEIGHT_PT + ROW_GAP_PT),
                PANEL_WIDTH_PT,
                PANEL_HEIGHT_PT,
            )
            _draw_panel(axis, statistics.loc[statistics["benchmark"].eq(index) & statistics["metric"].eq(metric)])
            if row == 0:
                main._draw_benchmark_header(axis, column, total, index)
            if index == 0:
                axis.set_ylabel(label, labelpad=1)
            else:
                axis.tick_params(axis="y", labelleft=False)
    legend = main._draw_model_legend(fig, ordered_models(statistics["model"]))
    for text in legend.get_texts():
        if text.get_text() == main._model_legend_label("AlphaNovo"):
            text.set_fontproperties(bold_font)
            text.set_fontsize(main.FIGURE_TEXT_SIZE_PT)
    normalize_tick_label_sizes(fig, main.CELL_TICK_LABEL_SIZE_PT)
    normalize_figure_strokes(fig)
    fig.canvas.draw()
    main._align_benchmark_headers(fig, axes)
    main._align_bar_model_labels(fig, axes)
    fig.canvas.draw()
    for letter, baseline in zip(
        "ab", [title_baseline_pt(axes[0][0]), PAGE_HEIGHT_PT - PANEL_BOTTOM_PT - PANEL_HEIGHT_PT], strict=True
    ):
        text = panel_letter(fig, main.PANEL_LETTER_LEFT_PT, baseline, letter)
        text.set_fontproperties(bold_font)
        text.set_fontsize(plot_settings.panel_label["size"])
    fig.canvas.draw()
    _validate_layout(fig, axes)
    return fig


def _save(data: main.BenchmarkData, output_dir: Path) -> None:
    statistics = _statistics(data)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf = output_dir / "four_species_unfiltered.pdf"
    with mpl.rc_context(), main._bold_manuscript_font(pdf) as bold_font:
        apply_panel_style()
        fig = _draw_figure(data, statistics, bold_font)
        try:
            save_artwork(fig, pdf)
        finally:
            plt.close(fig)
    statistics.to_csv(output_dir / "four_species_unfiltered_statistics.csv", index=False)


@app.command()
def render(
    figure_data: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option(file_okay=False)] = OUTPUT_DIR,
) -> None:
    """Write the unfiltered bar plots and their paired backbone-bootstrap statistics.

    Parameters
    ----------
    figure_data : pathlib.Path
        Species/HLA composite cache ZIP with saved population and interval data.
    output_dir : pathlib.Path
        Destination for the editable PDF, PNG preview and statistics CSV.

    Examples
    --------
    >>> from typer.testing import CliRunner
    >>> from experiments.benchmark.compositing.render_unfiltered_bars import app
    >>> CliRunner().invoke(app, ["--help"]).exit_code
    0
    """
    data = main._deserialize_figure_data(figure_data.read_bytes()).benchmark
    _save(data, output_dir)


if __name__ == "__main__":
    app()
