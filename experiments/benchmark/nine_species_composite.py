"""Render complete Nine Species v2 leaked and strict de-leaked composites."""

from pathlib import Path
from typing import Literal

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import PercentFormatter

from alphanovo.utils.figures.bands import validate_text_sizes
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.layout import add_axes_pt
from experiments.benchmark.bootstrap_metrics import _interval
from experiments.benchmark.gallery_data import BootstrapEvidence, load_bootstrap_evidence
from experiments.benchmark.gallery_figures import _intervals_from, _regime_bar_panel
from experiments.benchmark.plotting import (
    MAIN_FIGURE_EXCLUDED_MODEL_KEYS,
    MODEL_ABBREVIATIONS,
    export_figure_bundle,
    model_legend_handles,
    ordered_models,
)
from experiments.benchmark.pr_reporting import (
    PrBootstrapConfig,
    PrCurveCatalog,
    PrCurveRequirements,
    PrCurveSettings,
    load_mgf_spectrum_counts,
    load_species_pr_curves,
)
from experiments.benchmark.publication_figures import _draw_precision_cell, _scientific_species_label
from experiments.benchmark.registry import CFG, DEFAULT_RUNTAG, ModelSpec, load_datasets, load_models
from experiments.benchmark.staging import bench_root
from experiments.immunopeptidomics.shared.panel_style import apply_panel_style

SOURCE_BENCHMARK = "nine_species"
DELEAKED_BENCHMARK = "nine_species_deleaked"
COMPARISON_BENCHMARKS = (DELEAKED_BENCHMARK, SOURCE_BENCHMARK)
BAR_METRICS = ("pep_recall", "pep_precision")
DEFAULT_OUTPUT = Path("outputs/benchmark_report/figures/nine_species_composite")
_OUTPUT_STEMS = {
    SOURCE_BENCHMARK: "nine_species_composite_leaked",
    DELEAKED_BENCHMARK: "nine_species_composite_deleaked",
}
_CONDITION_LABELS = {SOURCE_BENCHMARK: "Full", DELEAKED_BENCHMARK: "Strict de-leak"}


def _benchmark_counts() -> dict[str, dict[str, int]]:
    datasets = load_datasets(CFG / "datasets.yaml")
    assert datasets[DELEAKED_BENCHMARK].source_cell == SOURCE_BENCHMARK, "de-leaked benchmark must derive from its pair"
    counts = {benchmark: load_mgf_spectrum_counts(datasets[benchmark].mgf_dir) for benchmark in COMPARISON_BENCHMARKS}
    source_species = set(counts[SOURCE_BENCHMARK])
    deleaked_species = set(counts[DELEAKED_BENCHMARK])
    if len(source_species) != 9:
        raise ValueError(f"{SOURCE_BENCHMARK}: expected nine species, found {len(source_species)}")
    if deleaked_species != source_species:
        raise ValueError(
            f"paired nine-species benchmarks disagree: source={sorted(source_species)}, deleaked={sorted(deleaked_species)}"
        )
    for species in source_species:
        source_count = counts[SOURCE_BENCHMARK][species]
        retained_count = counts[DELEAKED_BENCHMARK][species]
        if retained_count > source_count:
            raise ValueError(f"{species}: retained spectra {retained_count} exceed source spectra {source_count}")
    return counts


def _curve_models(models: dict[str, ModelSpec]) -> dict[str, list[str]]:
    eligible = [name for name in models if name.casefold() not in MAIN_FIGURE_EXCLUDED_MODEL_KEYS]
    selected = {
        benchmark: [name for name in eligible if models[name].applies_to(benchmark)]
        for benchmark in COMPARISON_BENCHMARKS
    }
    assert all(selected.values()), "each benchmark requires at least one applicable figure model"
    return selected


def _load_curve_catalog(
    root: Path,
    counts: dict[str, dict[str, int]],
    models: dict[str, ModelSpec],
    n_points: int,
    workers: int,
) -> PrCurveCatalog:
    assert set(counts) == set(COMPARISON_BENCHMARKS), "curve denominators must cover both registered benchmarks"
    species_order = list(counts[SOURCE_BENCHMARK])
    expected_species = dict.fromkeys(COMPARISON_BENCHMARKS, species_order)
    requirements = PrCurveRequirements(
        expected_species=expected_species,
        require_complete=True,
        expected_models=_curve_models(models),
        expected_counts=counts,
    )
    settings = PrCurveSettings(
        n_points=n_points,
        bootstrap=PrBootstrapConfig(),
        workers=workers,
    )
    return load_species_pr_curves(
        root,
        expected_species,
        models=[],
        settings=settings,
        requirements=requirements,
    )


def _bootstrap_prefixes(root: Path, benchmark: str, species_order: list[str]) -> list[Path]:
    assert benchmark in COMPARISON_BENCHMARKS, "bootstrap inputs must belong to the registered comparison"
    assert species_order, "species order must be nonempty"
    assert len(species_order) == len(set(species_order)), "species order must be unique"
    results = root / "bootstrap" / "results" / "backbone" / benchmark
    return [results / species / "bootstrap" for species in species_order]


def _load_bar_evidence(root: Path, species_order: list[str]) -> BootstrapEvidence:
    prefixes = [
        prefix for benchmark in COMPARISON_BENCHMARKS for prefix in _bootstrap_prefixes(root, benchmark, species_order)
    ]
    return load_bootstrap_evidence(prefixes)


def _validate_population_counts(counts: dict[str, dict[str, int]]) -> set[str]:
    if set(counts) != set(COMPARISON_BENCHMARKS):
        raise ValueError("render inputs must cover exactly the registered Nine Species pair")
    species = set(counts[SOURCE_BENCHMARK])
    if len(species) != 9 or set(counts[DELEAKED_BENCHMARK]) != species:
        raise ValueError("render populations must contain the same nine species")
    for benchmark, species_counts in counts.items():
        for name, count in species_counts.items():
            if count <= 0 or int(count) != count or count > counts[SOURCE_BENCHMARK][name]:
                raise ValueError(f"{benchmark}/{name}: invalid reference spectrum count {count}")
    return species


def _expected_bar_endpoints(
    catalog: PrCurveCatalog,
    counts: dict[str, dict[str, int]],
    models: dict[str, ModelSpec],
) -> set[tuple[str, str, str, str]]:
    species = _validate_population_counts(counts)
    if set(catalog.curves) != set(COMPARISON_BENCHMARKS):
        raise ValueError("render inputs must cover exactly the registered Nine Species pair")
    selected = _curve_models(models)
    if set(selected[SOURCE_BENCHMARK]) != set(selected[DELEAKED_BENCHMARK]):
        raise ValueError("paired composites require the same configured model roster")
    expected = set()
    for benchmark in COMPARISON_BENCHMARKS:
        if set(catalog.curves[benchmark]) != species:
            raise ValueError(f"{benchmark}: curve species disagree with reference counts")
        for name in species:
            count = counts[benchmark][name]
            curves = catalog.curves[benchmark][name]
            if set(curves) != set(selected[benchmark]):
                raise ValueError(f"{benchmark}/{name}: curves disagree with configured model roster")
            for model, curve in curves.items():
                if curve.attrs["n_total"] != count:
                    raise ValueError(f"{benchmark}/{name}/{model}: curve spectrum count disagrees with references")
                expected.update((benchmark, name, model, metric) for metric in BAR_METRICS)
    return expected


def _validated_interval(
    samples: np.ndarray,
    point: float,
    n_backbones: int,
    n_spectra: int,
    num_replicates: int,
) -> tuple[float, float, str]:
    if not 1 <= n_backbones <= n_spectra or int(n_backbones) != n_backbones:
        raise ValueError("invalid reference backbone count")
    if samples.shape != (num_replicates,) or np.isinf(samples).any():
        raise ValueError("invalid bootstrap replicate support")
    finite_samples = samples[np.isfinite(samples)]
    if np.any((finite_samples < 0) | (finite_samples > 1)):
        raise ValueError("bootstrap rates must lie in [0, 1]")
    return _interval(samples, point, n_backbones)


def _validate_render_inputs(
    catalog: PrCurveCatalog,
    evidence: BootstrapEvidence,
    counts: dict[str, dict[str, int]],
    models: dict[str, ModelSpec],
) -> pd.DataFrame:
    expected = _expected_bar_endpoints(catalog, counts, models)
    required = {
        "dataset",
        "species",
        "model",
        "metric",
        "n_spectra",
        "n_backbones",
        "point",
        "ci_low",
        "ci_high",
        "interval_status",
        "resampling_unit",
        "estimand",
        "num_replicates",
        "seed",
    }
    if not required.issubset(evidence.direct):
        raise ValueError(
            f"peptide bootstrap evidence is missing columns: {sorted(required.difference(evidence.direct))}"
        )
    direct = evidence.direct.loc[evidence.direct["metric"].isin(BAR_METRICS)].copy()
    key_columns = ["dataset", "species", "model", "metric"]
    observed = set(direct[key_columns].itertuples(index=False, name=None))
    if direct.duplicated(key_columns).any() or observed != expected:
        raise ValueError("peptide bootstrap evidence has missing, duplicate or unexpected endpoints")
    policy = {"resampling_unit": "backbone", "estimand": "spectrum_weighted", "num_replicates": 5000, "seed": 42}
    for field, value in policy.items():
        if not direct[field].eq(value).all():
            raise ValueError(f"peptide bootstrap evidence requires {field}={value}")
    for row in direct.itertuples(index=False):
        key = (row.dataset, row.species, row.model, row.metric)
        if row.n_spectra != counts[row.dataset][row.species]:
            raise ValueError(f"{key}: bootstrap spectrum count disagrees with references")
        if not np.isfinite(row.point) or not 0 <= row.point <= 1:
            raise ValueError(f"{key}: peptide point estimate must lie in [0, 1]")
        if key not in evidence.replicates:
            raise ValueError(f"{key}: missing stored bootstrap replicates")
        low, high, status = _validated_interval(
            evidence.replicates[key], row.point, row.n_backbones, row.n_spectra, row.num_replicates
        )
        if row.interval_status != status or not np.allclose(
            [row.ci_low, row.ci_high], [low, high], rtol=1e-10, atol=1e-12, equal_nan=True
        ):
            raise ValueError(f"{key}: bootstrap interval status or endpoints disagree with replicate support")
    return direct


def _validate_geometry(figure: Figure) -> None:
    width, height = figure.get_size_inches() * 25.4
    if width > plot_settings.preset_sizes["double"] or height > plot_settings.max_figure_height_mm:
        raise ValueError(f"figure exceeds publication dimensions: {width:.2f} x {height:.2f} mm")
    figure.canvas.draw()
    texts = [artist for artist in figure.findobj(Text) if artist.get_visible() and artist.get_text()]
    validate_text_sizes(texts)
    bounds = figure.get_tightbbox(figure.canvas.get_renderer())
    tolerance = 0.5 / 72.0
    width_in, height_in = figure.get_size_inches()
    if (
        bounds.x0 < -tolerance
        or bounds.y0 < -tolerance
        or bounds.x1 > width_in + tolerance
        or bounds.y1 > height_in + tolerance
    ):
        raise ValueError(f"figure content overflows its authored canvas: {bounds.bounds}")


def _fit_outer_gutters(figure: Figure) -> None:
    """Fit the canvas to drawn content while preserving physical axes boxes."""
    figure.set_dpi(plot_settings.resolution["dpi"])
    pad = 2 * plot_settings.linewidths["emphasis"] / 72
    for use_ink in (False, True):
        figure.canvas.draw()
        width, height = figure.get_size_inches()
        if use_ink:
            pixels = np.asarray(figure.canvas.buffer_rgba())
            rows, columns = np.nonzero(np.min(pixels[..., :3], axis=2) < 245)
            if not rows.size:
                raise ValueError("composite contains no visible ink")
            x0 = columns.min() / figure.dpi
            y0 = (pixels.shape[0] - rows.max() - 1) / figure.dpi
            content_width = (columns.max() - columns.min() + 1) / figure.dpi
            content_height = (rows.max() - rows.min() + 1) / figure.dpi
        else:
            bounds = figure.get_tightbbox(figure.canvas.get_renderer())
            x0, y0, content_width, content_height = bounds.bounds
        left, bottom = pad - x0, pad - y0
        rectangles = [ax.get_position(original=True).bounds for ax in figure.axes]
        positions = [text.get_position() for text in figure.texts]
        legend_positions = [
            legend.get_bbox_to_anchor().get_points().mean(axis=0) / figure.dpi for legend in figure.legends
        ]
        new_width, new_height = content_width + 2 * pad, content_height + 2 * pad
        figure.set_size_inches(new_width, new_height)
        for ax, (x, y, w, h) in zip(figure.axes, rectangles, strict=True):
            ax.set_position(
                [
                    (x * width + left) / new_width,
                    (y * height + bottom) / new_height,
                    w * width / new_width,
                    h * height / new_height,
                ]
            )
        for text, (x, y) in zip(figure.texts, positions, strict=True):
            text.set_position(((x * width + left) / new_width, (y * height + bottom) / new_height))
        for legend, (x, y) in zip(figure.legends, legend_positions, strict=True):
            legend.set_bbox_to_anchor(((x + left) / new_width, (y + bottom) / new_height), figure.transFigure)


def _export(figure: Figure, stem: str, output_dir: Path) -> dict[str, Path]:
    try:
        with mpl.rc_context({"savefig.bbox": None}):
            _validate_geometry(figure)
            paths = export_figure_bundle(figure, stem, output_dir)
            paths["svg"] = output_dir / f"{stem}.svg"
            figure.savefig(paths["svg"], dpi=plot_settings.resolution["dpi"], transparent=False)
            return paths
    finally:
        plt.close(figure)


def _draw_species_axis(  # noqa: PLR0913 - each axes binds a metric, its validated evidence and its column position
    ax: Axes,
    frames: dict[str, pd.DataFrame],
    intervals: dict[str, tuple[float, float, float]],
    models: list[str],
    metric: Literal["recall", "coverage", "pep_recall", "pep_precision"],
    *,
    left: bool,
    rightmost: bool,
) -> None:
    if metric in BAR_METRICS:
        _regime_bar_panel(ax, models, intervals, {})
        ax.set_xticks(
            range(len(models)),
            [MODEL_ABBREVIATIONS[model] for model in models],
            rotation=90,
            ha="center",
            va="center",
            rotation_mode="anchor",
            fontsize=plot_settings.axes["tick_size"],
        )
        ax.tick_params(axis="x", bottom=False, top=False, pad=0.5)
        ylabel = "Peptide mass\nrecall" if metric == "pep_recall" else "Peptide mass\nprecision"
    else:
        _draw_precision_cell(ax, frames, metric)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_xticks([0, 0.5, 1])
        ax.tick_params(axis="both", pad=plot_settings.linewidths["emphasis"])
        ax.set_xlabel("Peptide mass recall" if metric == "recall" else "Spectrum coverage", labelpad=1)
        endpoint = ax.get_xticklabels()[-1]
        endpoint.set_visible(rightmost)
        endpoint.set_horizontalalignment("right")
        ylabel = "Peptide mass\nprecision"
        ax.grid(alpha=0.2)
    ax.set_yticks([0, 0.5, 1])
    if left:
        ax.set_ylabel(ylabel, labelpad=1)
    ax.tick_params(axis="y", labelleft=left)


def _add_model_legend(figure: Figure, models: list[str]) -> None:
    handles = model_legend_handles(models)
    for model, handle in zip(models, handles, strict=True):
        handle.set_label(f"{MODEL_ABBREVIATIONS[model]}: {handle.get_label()}")
        handle.set_markersize(3)
    legend = figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 2 / 72 / figure.get_figheight()),
        ncol=min(6, len(models)),
        frameon=False,
        fontsize=plot_settings.legend["font_size"],
        borderpad=0,
        borderaxespad=0,
        columnspacing=0.5,
        handlelength=1,
        handletextpad=0.3,
        labelspacing=0,
    )
    for text in legend.get_texts():
        if text.get_text().endswith("AlphaNovo"):
            text.set_fontweight("bold")


def _composite_figure(
    frames: dict[str, dict[str, pd.DataFrame]],
    direct: pd.DataFrame,
    benchmark: str,
    counts: dict[str, int],
    models: list[str],
) -> Figure:
    assert len(counts) == 9, "a composite must include all nine species"
    apply_panel_style()
    width_pt = plot_settings.preset_sizes["double"] / 25.4 * 72
    height_pt = plot_settings.max_figure_height_mm / 25.4 * 72
    figure = plt.figure(figsize=(width_pt / 72, height_pt / 72), dpi=plot_settings.resolution["dpi"])
    left, right, column_gap, group_gap = 36.0, 8.0, 12.5, 36.0
    axis_width = (width_pt - left - right - 4 * column_gap - group_gap) / 6
    axis_height, row_gap, block_gap, top = 42.0, 22.0, 40.0, 29.0
    intervals = {metric: _intervals_from(direct, benchmark, metric) for metric in BAR_METRICS}
    for index, (species, count) in enumerate(counts.items()):
        block, column = divmod(index, 3)
        block_top = height_pt - top - block * (2 * axis_height + row_gap + block_gap)
        for metric, row, group in (("pep_recall", 0, 0), ("pep_precision", 1, 0), ("coverage", 0, 1), ("recall", 1, 1)):
            x = left + column * (axis_width + column_gap) + group * (3 * axis_width + 2 * column_gap + group_gap)
            y = block_top - axis_height - row * (axis_height + row_gap)
            ax = add_axes_pt(figure, x, y, axis_width, axis_height)
            resolved = {model: intervals[metric][(species, model)] for model in models} if metric in BAR_METRICS else {}
            _draw_species_axis(
                ax,
                frames[species],
                resolved,
                models,
                metric,
                left=column == 0,
                rightmost=column == 2,
            )
            if row == 0:
                ax.set_title(f"{_scientific_species_label(species)}\n$N$ = {count:,} spectra")
    figure.text(
        0.5,
        1 - 2 / height_pt,
        f"Nine Species v2 · {_CONDITION_LABELS[benchmark]}",
        ha="center",
        va="top",
        fontsize=plot_settings.font_sizes["medium"],
    )
    figure.text(
        0.5,
        21 / height_pt,
        "Recall / coverage: all reference spectra; bar precision: nonempty predictions; curve precision: retained scored predictions.\n"
        "95% intervals: 5,000 draws, seed 42; paired backbone bootstrap for bars, stratified spectrum bootstrap for curves.",
        ha="center",
        va="bottom",
        fontsize=plot_settings.font_sizes["small"],
    )
    _add_model_legend(figure, models)
    _fit_outer_gutters(figure)
    assert len(figure.axes) == 36, "composite must retain every species metric"
    assert len(figure.legends) == 1, "composite must contain one shared model key"
    return figure


def render_composites(
    catalog: PrCurveCatalog,
    evidence: BootstrapEvidence,
    counts: dict[str, dict[str, int]],
    models: dict[str, ModelSpec],
    output_dir: Path,
) -> dict[str, dict[str, Path]]:
    """Render the complete leaked and strict Nine Species v2 comparisons.

    Parameters
    ----------
    catalog : PrCurveCatalog
        Prepared species/model precision-recall and precision-coverage curves.
        Every frame must carry its reference spectrum count in ``n_total``.
    evidence : BootstrapEvidence
        Paired backbone-bootstrap peptide summaries and stored replicates.
        The producer must reconcile spectrum-weighted direct points with its PSMs.
    counts : dict
        Exact reference spectrum counts for both benchmarks and all nine species.
    models : dict
        Registry models defining the same applicable field for both benchmarks.
    output_dir : pathlib.Path
        Destination for complete editable PDF/SVG and 300 dpi PNG composites.

    Returns
    -------
    dict
        Paths by composite stem and format. Each variant includes every species,
        all four metric views and one integrated model legend.
    """
    direct = _validate_render_inputs(catalog, evidence, counts, models)
    model_order = ordered_models(_curve_models(models)[SOURCE_BENCHMARK])
    species_order = list(counts[SOURCE_BENCHMARK])
    outputs = {}
    with mpl.rc_context():
        for benchmark in COMPARISON_BENCHMARKS:
            ordered_counts = {species: counts[benchmark][species] for species in species_order}
            figure = _composite_figure(catalog.curves[benchmark], direct, benchmark, ordered_counts, model_order)
            stem = _OUTPUT_STEMS[benchmark]
            outputs[stem] = _export(figure, stem, output_dir)
    return outputs


def main(
    runtag: str = DEFAULT_RUNTAG,
    output_dir: Path = DEFAULT_OUTPUT,
    n_points: int = 400,
    workers: int = 8,
) -> None:
    """Render complete paired composites for the registered Nine Species v2 benchmarks.

    The strict de-leak excludes AlphaNovo/MassIVE-KB and the selected baselines'
    documented training and validation corpora. Its retained spectrum denominator
    is shown in every species panel alongside the separate source benchmark.

    Parameters
    ----------
    runtag : str, default=DEFAULT_RUNTAG
        Suite run tag selecting the benchmark artifacts.
    output_dir : pathlib.Path, default=DEFAULT_OUTPUT
        Destination for editable PDF/SVG and 300 dpi PNG bundles.
    n_points : int, default=400
        Maximum tied confidence thresholds retained per curve.
    workers : int, default=8
        Processes used to build deterministic precision-curve bands.
    """
    root = bench_root(runtag)
    counts = _benchmark_counts()
    species_order = list(counts[SOURCE_BENCHMARK])
    models = load_models(CFG / "models.yaml")
    catalog = _load_curve_catalog(root, counts, models, n_points, workers)
    evidence = _load_bar_evidence(root, species_order)
    outputs = render_composites(catalog, evidence, counts, models, output_dir)
    typer.echo(f"Wrote {len(outputs)} figure bundles to {output_dir}")


if __name__ == "__main__":
    typer.run(main)
