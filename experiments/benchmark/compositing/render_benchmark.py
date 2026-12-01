"""Render the main species/HLA figure with pseudo-FDR counts and precision-coverage curves."""

import json
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
from matplotlib.transforms import Bbox

from alphanovo.utils.figures.bands import (
    normalize_figure_strokes,
    normalize_tick_label_sizes,
)
from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import (
    MIN_FONT_PT,
    plot_settings,
)
from alphanovo.utils.figures.figure import apply_panel_style, create_figure
from alphanovo.utils.figures.layout import (
    add_axes_pt,
    panel_letter,
    set_axes_rect_pt,
    set_axis_xlabel_bottom,
    set_text_bottom,
    title_baseline_pt,
)
from experiments.benchmark import gallery_figures as bars
from experiments.benchmark import publication_figures as curves
from experiments.benchmark.compositing.benchmark_panels import (
    BAR_MODEL_LABEL_PAD_PT,
    BENCHMARK_SPECIES_GID_PREFIX,
    BENCHMARK_SPECIES_SIZE_PT,
    CELL_TICK_LABEL_SIZE_PT,
    FIGURE_TEXT_SIZE_PT,
    LEGEND_BOTTOM_PAD_PT,
    PANEL_LETTER_LEFT_PT,
    PERFORMANCE_MARKER_SIZE_PT,
    align_bar_model_labels,
    align_benchmark_headers,
    draw_benchmark_header,
    draw_model_legend,
    gid_texts,
    model_abbreviations,
    validate_benchmark_headers,
    validate_composite_layout,
)
from experiments.benchmark.compositing.figure_data import (
    DATASET,
    BenchmarkData,
    FigureData,
    HlaRowData,
    MotifData,
    RegimeColumn,
    load_scored_psms,
    regime_psm_groups,
    serialize_figure_data,
)
from experiments.benchmark.compositing.figure_data import (
    deserialize_figure_data as _deserialize_figure_data,
)
from experiments.benchmark.curve_products import load_psm_counts, load_saved_regime_curves
from experiments.benchmark.gallery_data import load_bootstrap_evidence
from experiments.benchmark.gallery_figures import POOLED_REGIME
from experiments.benchmark.native_score_threshold import (
    attach_peptide_identities,
    count_unique_peptides,
    summarize_pseudo_fdr,
)
from experiments.benchmark.plotting import (
    ATLAS_LEFT_PT,
    ATLAS_RIGHT_PT,
    ATLAS_XGAP_PT,
    MAIN_FIGURE_EXCLUDED_MODELS,
)
from experiments.benchmark.registry import CFG, ModelSpec, load_models
from experiments.benchmark.report import (
    build_table,
    load_digest_profile,
    reconcile_direct_intervals,
)
from experiments.immunopeptidomics.hla_1 import length_recall as hla1
from experiments.immunopeptidomics.hla_1 import motif_mirror as hla1_motifs
from experiments.immunopeptidomics.hla_2 import length_recall as hla2
from experiments.immunopeptidomics.hla_2 import motif_mirror as hla2_motifs
from experiments.immunopeptidomics.shared import novor
from experiments.immunopeptidomics.shared import panel_style as hla
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS
from experiments.immunopeptidomics.shared.logo import draw_mirror_logo, shared_mirror_ylim
from experiments.immunopeptidomics.shared.search_recovery import draw_recovery_counts

app = typer.Typer(add_completion=False, help=__doc__)

SOURCE_ROOT = Path(
    os.environ.get(
        "BENCHMARK_SUITE_ROOT",
        "outputs/benchmark",
    )
)
CURVE_ROOT = SOURCE_ROOT
BOOTSTRAP_ROOT = Path(os.environ.get("BENCHMARK_BOOTSTRAP_ROOT", SOURCE_ROOT / "bootstrap/results"))
BOOTSTRAP_REGIME_ROOT = Path(os.environ.get("BENCHMARK_BOOTSTRAP_REGIME_ROOT", SOURCE_ROOT / "bootstrap/regimes"))
OUTPUT = Path("outputs/benchmark/figures/benchmark_composite.pdf")
PANEL_COLUMNS = 6
PANEL_WIDTH_PT = plot_settings.preset_sizes["double"] / 25.4 * 72.0
Y_LABEL_PAD_PT = 1.0
CURVE_X_LABEL_PAD_PT = 1.0
ANNOTATION_SIZE_PT = MIN_FONT_PT
PANEL_LETTER_GID_PREFIX = "benchmark-panel-letter-"
# Reading order: count bars, precision-coverage curves, then per HLA row the recovery bars, the
# recall/precision pair and the motif-logo pair.
PANEL_LETTERS = "abcdefgh"
X_AXIS_LABEL_SIZE_PT = FIGURE_TEXT_SIZE_PT
GROUP_GAP_PT = 33.0
RIGHT_TICK_CLEARANCE_PT = 2.0
TOP_MARGIN_PT = 42.0
BENCHMARK_XGAP_PT = ATLAS_XGAP_PT + 5.0
BENCHMARK_BOTTOM_MARGIN_PT = 17.0
BENCHMARK_CELL_WIDTH_FULL_PT = (
    PANEL_WIDTH_PT - ATLAS_LEFT_PT - ATLAS_RIGHT_PT - 4 * BENCHMARK_XGAP_PT - GROUP_GAP_PT
) / PANEL_COLUMNS
CELL_COMPRESSION = 0.97
BENCHMARK_CELL_WIDTH_PT = BENCHMARK_CELL_WIDTH_FULL_PT * CELL_COMPRESSION
CELL_SIDE_INSET_PT = 3 * (BENCHMARK_CELL_WIDTH_FULL_PT - BENCHMARK_CELL_WIDTH_PT)
BENCHMARK_LEFT_PT = ATLAS_LEFT_PT + CELL_SIDE_INSET_PT
HLA_ROW_LEFT_MARGIN_PT = 36.0
HLA_STANDARD_CELL_WIDTH_PT = BENCHMARK_CELL_WIDTH_PT
HLA1_MOTIF_CELL_WIDTH_PT = HLA_STANDARD_CELL_WIDTH_PT
HLA2_MOTIF_CELL_WIDTH_PT = (
    HLA1_MOTIF_CELL_WIDTH_PT * len(hla2_motifs.MOTIF_POSITION_LABELS) / hla2_motifs.BINDING_CORE_LENGTH
)
HLA2_FLANK_WIDTH_PT = (HLA2_MOTIF_CELL_WIDTH_PT - HLA1_MOTIF_CELL_WIDTH_PT) / 2
HLA_MOTIF_PANEL_GAP_PT = 3.0
HLA_RECOVERY_LENGTH_GAP_PT = 22.0
HLA_LENGTH_PANEL_GAP_PT = 19.0
HLA2_PRE_MOTIF_GAP_PT = 30.0
HLA1_PRE_MOTIF_GAP_PT = HLA2_PRE_MOTIF_GAP_PT + HLA2_FLANK_WIDTH_PT
HLA1_INTER_MOTIF_GAP_PT = HLA2_MOTIF_CELL_WIDTH_PT + HLA_MOTIF_PANEL_GAP_PT - HLA1_MOTIF_CELL_WIDTH_PT
HLA1_CELL_WIDTHS_PT = (
    HLA_STANDARD_CELL_WIDTH_PT,
    HLA_STANDARD_CELL_WIDTH_PT,
    HLA_STANDARD_CELL_WIDTH_PT,
    HLA1_MOTIF_CELL_WIDTH_PT,
    HLA1_MOTIF_CELL_WIDTH_PT,
)
HLA1_CELL_GAPS_PT = (
    HLA_RECOVERY_LENGTH_GAP_PT,
    HLA_LENGTH_PANEL_GAP_PT,
    HLA1_PRE_MOTIF_GAP_PT,
    HLA1_INTER_MOTIF_GAP_PT,
)
HLA2_CELL_WIDTHS_PT = (
    HLA_STANDARD_CELL_WIDTH_PT,
    HLA_STANDARD_CELL_WIDTH_PT,
    HLA_STANDARD_CELL_WIDTH_PT,
    HLA2_MOTIF_CELL_WIDTH_PT,
    HLA2_MOTIF_CELL_WIDTH_PT,
)
HLA2_CELL_GAPS_PT = (
    HLA_RECOVERY_LENGTH_GAP_PT,
    HLA_LENGTH_PANEL_GAP_PT,
    HLA2_PRE_MOTIF_GAP_PT,
    HLA_MOTIF_PANEL_GAP_PT,
)
HLA_ROW_LABELS = ("HLA-I", "HLA-II")
HLA_ROW_LABEL_CENTER_X_PT = 12.5
HLA_ROW_LABEL_GAP_PT = 2.0
HLA_ROW_LABEL_GID_PREFIX = "hla-row-label-"
HLA_AXES_BOTTOM_PT = 17.0
HLA_AXES_HEIGHT_PT = HLA_STANDARD_CELL_WIDTH_PT
HLA_AXIS_TITLE_BAND_PT = 11.5
HLA_ROW_HEIGHT_PT = HLA_AXES_BOTTOM_PT + HLA_AXES_HEIGHT_PT + HLA_AXIS_TITLE_BAND_PT
HLA_ROW_GAP_PT = 7.0
BENCHMARK_HLA_GAP_PT = 4.0
MOTIFS_PER_CLASS = 2
LEGEND_HEIGHT_PT = 13.0
LEGEND_HLA_GAP_PT = 13.0
PAGE_BOTTOM_PT = LEGEND_BOTTOM_PAD_PT + LEGEND_HEIGHT_PT + LEGEND_HLA_GAP_PT
HLA2_BOTTOM_PT = PAGE_BOTTOM_PT
HLA1_BOTTOM_PT = HLA2_BOTTOM_PT + HLA_ROW_HEIGHT_PT + HLA_ROW_GAP_PT
BENCHMARK_BOTTOM_PT = HLA1_BOTTOM_PT + HLA_ROW_HEIGHT_PT + BENCHMARK_HLA_GAP_PT
BENCHMARK_HEIGHT_PT = TOP_MARGIN_PT + BENCHMARK_CELL_WIDTH_PT + BENCHMARK_BOTTOM_MARGIN_PT
PAGE_HEIGHT_PT = BENCHMARK_BOTTOM_PT + BENCHMARK_HEIGHT_PT
HLA1_NON_TRYPTIC_CONTRAST_ALLELE = "B*15:01"
BENCHMARK_BAR_METRICS = ("pep_recall", "pep_precision")
HLA_KINDS = ("hla1", "hla2")


def _motif_xlabel_gid(kind: str) -> str:
    return f"{kind}-motif-xlabel"


@dataclass(frozen=True)
class HlaAxes:
    recall: Axes
    precision: Axes
    motifs: tuple[Axes, ...]
    recovery: Axes


def _hla_row_axes(row: HlaAxes) -> tuple[Axes, ...]:
    return (row.recovery, row.recall, row.precision, *row.motifs)


def _keep_model(name: str) -> bool:
    return name not in MAIN_FIGURE_EXCLUDED_MODELS


def _benchmark_models(models: Mapping[str, ModelSpec]) -> dict[str, ModelSpec]:
    return {name: model for name, model in models.items() if _keep_model(name) and model.applies_to(DATASET)}


def _filter_model_rows(frame: pd.DataFrame, models: Mapping[str, ModelSpec]) -> pd.DataFrame:
    if "model" not in frame:
        raise ValueError("benchmark table has no model column")
    return frame.loc[frame["model"].isin(models)]


def _expected_bootstrap_keys(
    table: pd.DataFrame,
    columns: Sequence[RegimeColumn],
) -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str]]]:
    table_rows = table.loc[table["dataset"].eq(DATASET)]
    models = list(dict.fromkeys(table_rows["model"].dropna().astype(str)))
    pooled_columns = [set(group_species) for _label, group_species, is_species in columns if not is_species]
    if len(pooled_columns) != 1:
        raise ValueError(f"benchmark bars require one pooled column, got {len(pooled_columns)}")
    pooled_species = pooled_columns[0]
    direct: set[tuple[str, str, str]] = set()
    pooled: set[tuple[str, str, str]] = set()
    for metric in BENCHMARK_BAR_METRICS:
        status_column = f"status_{metric}"
        for species_name, model, raw_status in table_rows[["species", "model", status_column]].itertuples(
            index=False, name=None
        ):
            status = str(raw_status)
            if status == "observed":
                direct.add((str(species_name), str(model), metric))
            elif status != "not_applicable":
                raise ValueError(f"benchmark bar {species_name}/{model}/{metric} has unresolved status {status}")
        for model in models:
            model_rows = table_rows.loc[
                table_rows["model"].eq(model) & table_rows["species"].isin(pooled_species),
                ["species", status_column],
            ]
            if set(model_rows["species"].astype(str)) != pooled_species:
                raise ValueError(f"pooled benchmark bar grid is incomplete for {model}/{metric}")
            statuses = set(model_rows[status_column].astype(str))
            if statuses == {"observed"}:
                pooled.add((POOLED_REGIME, model, metric))
            elif statuses != {"not_applicable"}:
                raise ValueError(f"pooled benchmark bar {model}/{metric} has mixed statuses {sorted(statuses)}")
    return direct, pooled


def _bar_bootstrap_keys(frame: pd.DataFrame, source_name: str) -> set[tuple[str, str, str]]:
    datasets = set(frame["dataset"].astype(str))
    if datasets != {DATASET}:
        raise ValueError(f"{source_name} carries datasets {sorted(datasets)}, expected only {DATASET}")
    rows = frame.loc[frame["metric"].isin(BENCHMARK_BAR_METRICS)]
    assert rows["resampling_unit"].eq("backbone").all(), f"{source_name} requires backbone-cluster uncertainty"
    keys = [
        (str(species), str(model), str(metric))
        for species, model, metric in rows[["species", "model", "metric"]].itertuples(index=False, name=None)
    ]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{source_name} has duplicate benchmark-bar intervals")
    return set(keys)


def _validate_bootstrap_coverage(
    direct: pd.DataFrame,
    pooled: pd.DataFrame,
    table: pd.DataFrame,
    columns: Sequence[RegimeColumn],
) -> None:
    expected_direct, expected_pooled = _expected_bootstrap_keys(table, columns)
    sources = (
        ("direct bootstrap", _bar_bootstrap_keys(direct, "direct bootstrap"), expected_direct),
        ("pooled bootstrap", _bar_bootstrap_keys(pooled, "pooled bootstrap"), expected_pooled),
    )
    for source_name, actual, expected in sources:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        if missing or unexpected:
            raise ValueError(f"{source_name} coverage mismatch: missing={missing}, unexpected={unexpected}")


def _bootstrap_replicate_count(*frames: pd.DataFrame) -> int:
    counts: set[int] = set()
    for frame in frames:
        required = {"dataset", "metric", "num_replicates"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"bootstrap frame is missing columns: {sorted(missing)}")
        rows = frame.loc[
            frame["dataset"].eq(DATASET) & frame["metric"].isin(BENCHMARK_BAR_METRICS),
            "num_replicates",
        ]
        counts.update(int(value) for value in rows.unique())
    if len(counts) != 1:
        raise ValueError(f"bar metrics do not share one bootstrap replicate count: {sorted(counts)}")
    count = counts.pop()
    if count < 2:
        raise ValueError(f"bootstrap replicate count must be at least two, got {count}")
    return count


def _load_benchmark_data() -> BenchmarkData:
    models = _benchmark_models(load_models(CFG / "models.yaml"))
    counts = {DATASET: load_psm_counts(CURVE_ROOT, DATASET)}
    digest = load_digest_profile(SOURCE_ROOT, DATASET)
    if digest is None:
        raise RuntimeError("five_deleaked digest profile is unavailable")
    species_order = list(counts[DATASET])
    groups = tuple(bars.regime_groups(digest, species_order))
    columns = tuple(bars.regime_columns(digest, species_order))
    if len(groups) != 3 or len(columns) != 3:
        raise ValueError("the benchmark section requires exactly three digest regimes")
    regime_curves = load_saved_regime_curves(
        CURVE_ROOT,
        DATASET,
        list(groups),
        list(models),
        counts[DATASET],
    )
    totals = tuple(curves.validated_pr_total(label, regime_curves[label]) for label, _ in groups)
    if any(total is None for total in totals):
        raise ValueError("every regime curve must carry its reference PSM denominator")
    direct_prefixes = tuple(BOOTSTRAP_ROOT / DATASET / species / "bootstrap" for species in species_order)
    direct_evidence = load_bootstrap_evidence(direct_prefixes)
    pooled_evidence = load_bootstrap_evidence((BOOTSTRAP_REGIME_ROOT / DATASET / POOLED_REGIME / "bootstrap",))
    direct = _filter_model_rows(direct_evidence.direct, models)
    pooled = _filter_model_rows(pooled_evidence.direct, models)
    table = reconcile_direct_intervals(_filter_model_rows(build_table(SOURCE_ROOT), models), direct)
    _validate_bootstrap_coverage(direct, pooled, table, columns)
    return BenchmarkData(
        direct=direct,
        pooled=pooled,
        table=table,
        columns=columns,
        groups=groups,
        regime_curves=regime_curves,
        totals=tuple(int(total) for total in totals if total is not None),
        bootstrap_replicates=_bootstrap_replicate_count(direct, pooled),
    )


def _most_common_motifs(motifs: tuple[MotifData, ...]) -> tuple[MotifData, ...]:
    if len(motifs) < MOTIFS_PER_CLASS:
        raise ValueError(f"need {MOTIFS_PER_CLASS} motifs, got {len(motifs)}")
    ranked = sorted(motifs, key=lambda motif: (-int(motif.population_counts["n_search"]), motif.allele))
    return tuple(ranked[:MOTIFS_PER_CLASS])


def _hla_novor_metrics(
    kind: str, gt: str, models: list[str]
) -> tuple[pd.Series, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load PTM-aware matches and aggregate the frozen HLA reference population."""
    benchmark_key = f"{kind}_pxd6939"
    benchmark = BENCHMARKS[benchmark_key]
    if gt not in (benchmark.gt, benchmark.gt_deleaked):
        raise ValueError("select the configured full or held-out HLA reference table")
    bins = {"hla1": hla1.LENGTH_BINS, "hla2": hla2.LENGTH_BINS}
    return novor.load_length_summary(benchmark_key, models, bins[kind], deleaked=gt != benchmark.gt)


def _load_hla1_data() -> HlaRowData:
    benchmark = BENCHMARKS["hla1_pxd6939"]
    gt = benchmark.gt_deleaked
    inputs = benchmark.input_spectra("AlphaNovo", gt)
    keys = [key for key in hla.models_for_benchmark("hla1_pxd6939") if _keep_model(key)]
    counts, recovery, metric_frames = novor.load_length_summary("hla1_pxd6939", keys, hla1.LENGTH_BINS, deleaked=True)
    lab, predictions, binders, genotypes = hla1_motifs.load_inputs(gt)
    available = sorted(set(binders["allele"]))
    if HLA1_NON_TRYPTIC_CONTRAST_ALLELE not in available:
        raise ValueError(f"{HLA1_NON_TRYPTIC_CONTRAST_ALLELE} is absent from the HLA-I binder table")
    b_alleles = [allele for allele in available if allele.startswith("B*")]
    b_allele = hla1_motifs.best_powered_allele(lab, binders, genotypes, b_alleles)
    motifs = []
    for allele in (HLA1_NON_TRYPTIC_CONTRAST_ALLELE, b_allele):
        population = hla1_motifs.mirror_population(lab, predictions, binders, allele, genotypes, input_spectra=inputs)
        motifs.append(MotifData(allele, population.paired_search, population.paired_prediction, population.counts))
    return HlaRowData(
        kind="hla1",
        counts=counts,
        metric_frames=metric_frames,
        recall_metric="novor_recall",
        precision_metric="novor_precision",
        recovery=recovery,
        motifs=tuple(motifs),
        open_groove=False,
        motif_xlabel="Peptide position",
    )


def _load_hla2_data() -> HlaRowData:
    benchmark = BENCHMARKS["hla2_pxd6939"]
    gt = benchmark.gt_deleaked
    inputs = benchmark.input_spectra("AlphaNovo", gt)
    keys = [key for key in hla.models_for_benchmark("hla2_pxd6939") if _keep_model(key)]
    counts, recovery, metric_frames = novor.load_length_summary("hla2_pxd6939", keys, hla2.LENGTH_BINS, deleaked=True)
    motifs = _most_common_motifs(
        tuple(
            MotifData(allele, population.paired_search, population.paired_prediction, population.counts)
            for allele, population in hla2_motifs.top_allele_populations(gt, input_spectra=inputs).items()
        )
    )
    return HlaRowData(
        kind="hla2",
        counts=counts,
        metric_frames=metric_frames,
        recall_metric="novor_recall",
        precision_metric="novor_precision",
        recovery=recovery,
        motifs=motifs,
        open_groove=True,
        motif_xlabel="Position relative to predicted binding core",
    )


def _build_figure_data() -> FigureData:
    benchmark = _load_benchmark_data()
    return FigureData(
        benchmark=benchmark,
        hla1=_load_hla1_data(),
        hla2=_load_hla2_data(),
    )


def _load_figure_data(cache: Path, source: Path | None, *, refresh: bool) -> FigureData:
    if source is None and (refresh or not cache.exists()):
        logger.info("Building plot data for {}", cache)
        data = _build_figure_data()
        payload = serialize_figure_data(data)
    else:
        source = source or cache
        logger.info("Reading plot data from {}", source)
        payload = source.read_bytes()
        data = _deserialize_figure_data(payload)
        if source.resolve() == cache.resolve():
            return data

    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent) as directory:
        temporary = Path(directory) / cache.name
        temporary.write_bytes(payload)
        if cache.exists():
            temporary.chmod(cache.stat().st_mode)
        temporary.replace(cache)
    logger.info("Saved plot data to {}", cache)
    return data


def _benchmark_column_lefts() -> tuple[float, ...]:
    cell_width = BENCHMARK_CELL_WIDTH_PT
    left_x = [BENCHMARK_LEFT_PT + index * (cell_width + BENCHMARK_XGAP_PT) for index in range(3)]
    right_start = left_x[-1] + cell_width + GROUP_GAP_PT - RIGHT_TICK_CLEARANCE_PT
    right_x = [right_start + index * (cell_width + BENCHMARK_XGAP_PT) for index in range(3)]
    return (*left_x, *right_x)


def _position_benchmark_axes(axes: Sequence[Axes]) -> None:
    bottom_pt = BENCHMARK_BOTTOM_PT + BENCHMARK_BOTTOM_MARGIN_PT
    for axis, left_pt in zip(axes, _benchmark_column_lefts(), strict=True):
        set_axes_rect_pt(axis, left_pt, bottom_pt, BENCHMARK_CELL_WIDTH_PT, BENCHMARK_CELL_WIDTH_PT)


def _add_unique_peptide_counts(statistics: pd.DataFrame, frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    counts = np.zeros(len(statistics), dtype=np.int64)
    for model, frame in frames.items():
        positions = np.flatnonzero(statistics["model"].eq(model).to_numpy())
        thresholds = statistics.iloc[positions]["native_score_threshold"].to_numpy()
        counts[positions] = count_unique_peptides(frame, thresholds)
    assert (counts <= statistics["retained_predictions"].to_numpy()).all()
    return statistics.assign(retained_unique_peptides=counts)


def _score_selection_statistics(
    data: BenchmarkData,
    output_dir: Path,
    fdr_target: float,
    peptide_identities: Path | None = None,
) -> pd.DataFrame:
    summaries, draws = [], {}
    frames = load_scored_psms(SOURCE_ROOT, data.models)
    if peptide_identities is not None:
        identities = pd.read_csv(peptide_identities, dtype=str, keep_default_na=False)
        frames = attach_peptide_identities(frames, identities)
    for index, (species, selected) in enumerate(regime_psm_groups(data, frames)):
        summary, replicates = summarize_pseudo_fdr(selected, fdr_target)
        if peptide_identities is not None:
            summary = _add_unique_peptide_counts(summary, selected)
        summaries.append(summary.assign(dataset=DATASET, benchmark=index, species=";".join(species)))
        draws.update({f"{index}__{model}": values for model, values in replicates.items()})
    statistics = pd.concat(summaries, ignore_index=True)
    assert not statistics.duplicated(["model", "benchmark"]).any()
    assert statistics["fdr_target"].eq(fdr_target).all()
    statistics.to_csv(output_dir / "statistics.csv", index=False)
    interval_columns = [
        "model",
        "dataset",
        "benchmark",
        "species",
        "interval",
        "score_low",
        "score_high",
        "rank_start",
        "rank_stop",
        "retained_predictions",
        "correct_retained_predictions",
        "precision_cumulative_start",
        "precision_cumulative_end",
    ]
    intervals = [
        {
            "model": item.model,
            "dataset": item.dataset,
            "benchmark": item.benchmark,
            "species": item.species,
            "interval": index,
            **interval,
        }
        for item in statistics.itertuples()
        for index, interval in enumerate(json.loads(item.score_intervals), start=1)
    ]
    pd.DataFrame(intervals, columns=interval_columns).to_csv(output_dir / "score_intervals.csv", index=False)
    np.savez_compressed(output_dir / "cache" / "precision_bootstrap.npz", **draws)
    return statistics


def _draw_count_panel(ax: Axes, statistics: pd.DataFrame) -> None:
    models = statistics["model"].tolist()
    counts = statistics["retained_predictions"].to_numpy()
    assert len(models) > 0
    assert (counts >= 0).all()
    ax.bar(range(len(models)), counts, color=[BASELINE_COLORS[model] for model in models], width=0.7, zorder=2)
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(0, max(1, int(counts.max())) * 1.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value >= 1000 else f"{value:g}")
    )
    ax.grid(axis="y", alpha=0.2, zorder=0)
    for position, count in enumerate(counts):
        ax.text(
            position,
            count + ax.get_ylim()[1] * 0.02,
            f"{count:,}",
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_SIZE_PT,
        )


def _draw_count_group(axes: Sequence[Axes], data: BenchmarkData, statistics: pd.DataFrame) -> None:
    models = data.models
    target = float(statistics["fdr_target"].iloc[0])
    assert statistics["fdr_target"].eq(target).all()
    for index, column in enumerate(data.columns):
        ax = axes[index]
        selected = statistics.loc[statistics["benchmark"].eq(index)]
        assert selected["model"].tolist() == models
        _draw_count_panel(ax, selected)
        ax.xaxis.grid(visible=False)
        ax.set_xticks(
            range(len(models)),
            model_abbreviations(models),
            rotation=90,
            ha="center",
            va="center",
            rotation_mode="anchor",
            fontsize=CELL_TICK_LABEL_SIZE_PT,
        )
        ax.tick_params(axis="x", bottom=False, top=False, labelbottom=True, pad=BAR_MODEL_LABEL_PAD_PT)
        ax.tick_params(axis="y", labelleft=True, pad=0)
        draw_benchmark_header(ax, column, data.totals[index], index)
        if index == 0:
            ax.set_ylabel(f"Accepted PSMS\n@ {100 * target:g}% pseudo FDR", labelpad=0.5)
            ax.yaxis.label.set_linespacing(1.0)


def _draw_curve_group(axes: Sequence[Axes], data: BenchmarkData) -> None:
    for index, (label, _species) in enumerate(data.groups):
        panel_index = index + 3
        ax = axes[panel_index]
        frames = data.regime_curves[label]
        curves.draw_precision_cell(ax, frames, "coverage")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(alpha=0.2)
        ax.set_xlabel("Coverage (retained / N)", labelpad=CURVE_X_LABEL_PAD_PT, fontsize=X_AXIS_LABEL_SIZE_PT)
        if index == 0:
            ax.set_ylabel("Precision (matched / retained)", labelpad=Y_LABEL_PAD_PT)
        else:
            ax.tick_params(axis="y", labelleft=False, pad=0)
            ax.set_xticklabels(["", "50%", "100%"])
        draw_benchmark_header(ax, data.columns[index], data.totals[index], panel_index)


def _draw_benchmark(fig: Figure, axes: Sequence[Axes], data: BenchmarkData, statistics: pd.DataFrame) -> None:
    _position_benchmark_axes(axes)
    _draw_count_group(axes, data, statistics)
    _draw_curve_group(axes, data)
    draw_model_legend(fig, data.models)


def _hla_cell_layout(kind: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if kind == "hla1":
        return HLA1_CELL_WIDTHS_PT, HLA1_CELL_GAPS_PT
    if kind == "hla2":
        return HLA2_CELL_WIDTHS_PT, HLA2_CELL_GAPS_PT
    raise ValueError(f"unknown HLA row kind: {kind!r}")


def _hla_cell_lefts(kind: str) -> tuple[float, ...]:
    widths, gaps = _hla_cell_layout(kind)
    lefts = [HLA_ROW_LEFT_MARGIN_PT]
    for width, gap in zip(widths[:-1], gaps, strict=True):
        lefts.append(lefts[-1] + width + gap)
    return tuple(lefts)


def _add_hla_axes(fig: Figure, row_bottom: float, kind: str) -> HlaAxes:
    y = row_bottom + HLA_AXES_BOTTOM_PT
    widths, _ = _hla_cell_layout(kind)
    cells = tuple(
        add_axes_pt(
            fig,
            x,
            y,
            width,
            HLA_AXES_HEIGHT_PT,
        )
        for x, width in zip(_hla_cell_lefts(kind), widths, strict=True)
    )
    return HlaAxes(
        recall=cells[1],
        precision=cells[2],
        motifs=(cells[3], cells[4]),
        recovery=cells[0],
    )


def _style_hla_axis(ax: Axes) -> None:
    ax.tick_params(axis="both", labelsize=FIGURE_TEXT_SIZE_PT, pad=1.0, length=2.0)
    ax.xaxis.label.set_fontsize(FIGURE_TEXT_SIZE_PT)
    ax.yaxis.label.set_fontsize(FIGURE_TEXT_SIZE_PT)
    ax.xaxis.labelpad = 1.0
    ax.yaxis.labelpad = 1.0
    ax.title.set_fontsize(FIGURE_TEXT_SIZE_PT)


def _draw_length_panels(axes: HlaAxes, data: HlaRowData) -> None:
    draw = hla1.draw_length_metric if data.kind == "hla1" else hla2.draw_length_metric
    for ax, metric, title, ylabel in (
        (axes.recall, data.recall_metric, "Recall", "Matched / labelled PSMs"),
        (axes.precision, data.precision_metric, "Precision", "Matched / emitted PSMs"),
    ):
        draw(ax, data.metric_frames, metric, title, data.counts)
        assert len(ax.lines) == len(data.metric_frames)
        for line in ax.lines:
            line.set_markersize(PERFORMANCE_MARKER_SIZE_PT)
            line.set_clip_on(False)
        for text in ax.texts:
            text.set_fontsize(ANNOTATION_SIZE_PT)
        ax.set_xlabel("Peptide length (aa)")
        ax.set_ylabel(ylabel)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_title(title)
        _style_hla_axis(ax)


def _remove_motif_overlay_text(ax: Axes, population_counts: Mapping[str, int | str | None]) -> None:
    for text in tuple(ax.texts):
        if text.get_gid() == "mirror-input-coverage" and population_counts.get("n_missing_input") == 0:
            text.remove()


def _draw_motifs(fig: Figure, axes: HlaAxes, data: HlaRowData, row_bottom: float) -> None:
    if len(data.motifs) != MOTIFS_PER_CLASS:
        raise ValueError(f"{data.kind} requires {MOTIFS_PER_CLASS} motif panels, got {len(data.motifs)}")
    ylim = shared_mirror_ylim((motif.search, motif.prediction) for motif in data.motifs)
    for index, (ax, motif) in enumerate(zip(axes.motifs, data.motifs, strict=True)):
        draw_mirror_logo(
            ax,
            motif.search,
            motif.prediction,
            open_groove=data.open_groove,
            core_start=hla2_motifs.FLANK_RESIDUES if data.open_groove else 0,
            position_labels=hla2_motifs.MOTIF_POSITION_LABELS if data.open_groove else None,
            context_x=hla2_motifs.CONTEXT_LABEL_X_BY_ALLELE.get(motif.allele) if data.open_groove else None,
            context_alignment=(
                hla2_motifs.CONTEXT_LABEL_ALIGNMENT_BY_ALLELE.get(motif.allele, "center")
                if data.open_groove
                else "center"
            ),
            ylim=ylim,
            tick_fs=FIGURE_TEXT_SIZE_PT,
            label_fs=FIGURE_TEXT_SIZE_PT,
            population_counts=motif.population_counts,
        )
        _remove_motif_overlay_text(ax, motif.population_counts)
        ax.set_title(
            f"{motif.allele}    N={len(motif.search):,}",
            fontsize=FIGURE_TEXT_SIZE_PT,
        )
        if index == 0:
            ax.set_ylabel("Bits")
        else:
            ax.tick_params(axis="y", labelleft=False)
        _style_hla_axis(ax)
    widths, gaps = _hla_cell_layout(data.kind)
    lefts = _hla_cell_lefts(data.kind)
    motif_width = widths[3] + gaps[3] + widths[4]
    xlabel = fig.text(
        (lefts[3] + motif_width / 2) / PANEL_WIDTH_PT,
        (row_bottom + 1.0) / (fig.get_figheight() * 72),
        data.motif_xlabel,
        ha="center",
        va="bottom",
        fontsize=FIGURE_TEXT_SIZE_PT,
        linespacing=0.9,
    )
    xlabel.set_gid(_motif_xlabel_gid(data.kind))


def _draw_recovery_panel(ax: Axes, data: HlaRowData) -> None:
    draw_recovery_counts(ax, data.recovery)
    denominator = int(data.recovery["gt_peptides"].iloc[0])
    counts = data.recovery["correctly_assigned_unique_peptides"].to_numpy()
    fractions = counts / denominator
    if len(ax.patches) != len(fractions) or len(ax.texts) != len(fractions):
        raise AssertionError("search-recovery artists do not match the model count")
    for patch, fraction in zip(ax.patches, fractions, strict=True):
        patch.set_width(float(fraction))
    for text, fraction in zip(ax.texts, fractions, strict=True):
        text.set_text(f"{fraction:.1%}")
        text.set_fontsize(ANNOTATION_SIZE_PT)
        text.set_x(float(fraction) + 0.015)
    ax.set_yticks(
        range(len(fractions)),
        model_abbreviations(tuple(str(model) for model in data.recovery.index)),
        fontsize=CELL_TICK_LABEL_SIZE_PT,
    )
    ax.tick_params(axis="y", left=False, labelleft=True, pad=1.0)
    for model, label in zip(data.recovery.index, ax.get_yticklabels(), strict=True):
        if model == "AlphaNovo":
            label.set_fontweight("bold")
    ax.set_xlim(0, 1.25)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("PTM-aware reference recall", fontsize=FIGURE_TEXT_SIZE_PT)
    ax.set_title(f"$N$ = {denominator:,} backbones")
    _style_hla_axis(ax)


def _draw_hla_row(
    fig: Figure,
    data: HlaRowData,
    row_bottom: float,
) -> HlaAxes:
    axes = _add_hla_axes(fig, row_bottom, data.kind)
    _draw_length_panels(axes, data)
    _draw_motifs(fig, axes, data, row_bottom)
    _draw_recovery_panel(axes.recovery, data)
    return axes


def _draw_hla_row_labels(
    fig: Figure,
    hla_rows: Sequence[HlaAxes],
) -> None:
    if len(hla_rows) != len(HLA_ROW_LABELS):
        raise ValueError(f"expected {len(HLA_ROW_LABELS)} HLA rows, got {len(hla_rows)}")
    height_pt = fig.get_figheight() * 72
    for kind, label, row in zip(HLA_KINDS, HLA_ROW_LABELS, hla_rows, strict=True):
        row_bottom = row.recall.get_position().y0 * height_pt - HLA_AXES_BOTTOM_PT
        row_center = (row_bottom + HLA_ROW_HEIGHT_PT / 2) / height_pt
        text = fig.text(
            HLA_ROW_LABEL_CENTER_X_PT / PANEL_WIDTH_PT,
            row_center,
            label,
            ha="center",
            va="center",
            fontsize=FIGURE_TEXT_SIZE_PT,
            fontweight="bold",
        )
        text.set_gid(f"{HLA_ROW_LABEL_GID_PREFIX}{kind}")


def _draw_panel_letters(
    fig: Figure,
    benchmark_axes: Sequence[Axes],
    hla_rows: Sequence[HlaAxes],
) -> None:
    assert len(benchmark_axes) == PANEL_COLUMNS
    assert len(hla_rows) == len(HLA_KINDS)
    assert not any(gid.startswith(PANEL_LETTER_GID_PREFIX) for gid in gid_texts(fig))
    width_pt = fig.get_figwidth() * 72
    group_offset_pt = benchmark_axes[0].get_position().x0 * width_pt - PANEL_LETTER_LEFT_PT
    fig.canvas.draw()
    curves = benchmark_axes[3]
    placements = [
        (PANEL_LETTER_LEFT_PT, benchmark_axes[0]),
        (curves.get_position().x0 * width_pt - group_offset_pt, curves),
    ]
    for row in hla_rows:
        placements.append((PANEL_LETTER_LEFT_PT, row.recovery))
        # Recovery titles overhang the gap before the recall panel, so the letters of each panel pair
        # align with the pair's left ink rather than sitting a fixed offset outside it.
        placements.extend((_ink_left_pt(fig, axis), axis) for axis in (row.recall, row.motifs[0]))
    for letter, (left_pt, axis) in zip(PANEL_LETTERS, placements, strict=True):
        text = panel_letter(fig, left_pt, title_baseline_pt(axis), letter)
        text.set_gid(f"{PANEL_LETTER_GID_PREFIX}{letter}")


def _ink_left_pt(fig: Figure, axis: Axes) -> float:
    """Return the left edge of an axes frame and its y-axis labels in points from the page's left edge."""
    renderer = fig.canvas.get_renderer()
    boxes = [axis.get_window_extent(renderer)]
    # A y axis without tick labels or a label has no box.
    yaxis_box = axis.yaxis.get_tightbbox(renderer)
    if yaxis_box is not None:
        boxes.append(yaxis_box)
    return min(box.x0 for box in boxes) * 72.0 / fig.dpi


def _align_hla_titles(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    title_band_height = HLA_AXIS_TITLE_BAND_PT / (fig.get_figheight() * 72)
    for row in hla_rows:
        title_top = row.recall.get_position().y1 + title_band_height
        for axis in _hla_row_axes(row):
            position = axis.get_position()
            axis._autotitlepos = False
            axis.title.set_transform(fig.transFigure)
            axis.title.set_position(((position.x0 + position.x1) / 2, title_top))
            axis.title.set_verticalalignment("top")


def _align_hla_xlabels(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    motif_labels = gid_texts(fig)
    for kind, row in zip(HLA_KINDS, hla_rows, strict=True):
        label_bottom = row.recall.xaxis.label.get_window_extent(renderer).y0 / fig.bbox.height
        for ax in (row.recall, row.precision, row.recovery):
            set_axis_xlabel_bottom(fig, ax, label_bottom)
        set_text_bottom(fig, motif_labels[_motif_xlabel_gid(kind)], label_bottom)


def _align_recovery_model_labels(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    renderer = fig.canvas.get_renderer()
    for kind, row in zip(HLA_KINDS, hla_rows, strict=True):
        labels = row.recovery.get_yticklabels()
        if not labels:
            raise AssertionError(f"{kind} search-recovery panel has no model labels")
        target_left = min(label.get_window_extent(renderer).x0 for label in labels)
        for label in labels:
            x, y = label.get_position()
            transform = label.get_transform()
            display_y = transform.transform((x, y))[1]
            aligned_x = transform.inverted().transform((target_left, display_y))[0]
            label.set_x(aligned_x)
            label.set_horizontalalignment("left")


def _validate_panel_letters(fig: Figure, texts: Sequence[Text]) -> None:
    renderer = fig.canvas.get_renderer()
    letters = [text for text in texts if (text.get_gid() or "").startswith(PANEL_LETTER_GID_PREFIX)]
    other_boxes = [(text.get_text(), text.get_window_extent(renderer)) for text in texts if text not in letters]
    for letter in letters:
        box = letter.get_window_extent(renderer)
        collisions = [label for label, other in other_boxes if box.overlaps(other)]
        if collisions:
            raise AssertionError(f"panel letter {letter.get_text()} overlaps {collisions}")


def _validate_harmonized_text_sizes(
    texts: Sequence[Text],
    annotations: set[Text],
) -> None:
    wrong_sizes = []
    for text in texts:
        gid = text.get_gid()
        if gid and gid.startswith(BENCHMARK_SPECIES_GID_PREFIX):
            expected = BENCHMARK_SPECIES_SIZE_PT
        elif gid and gid.startswith(PANEL_LETTER_GID_PREFIX):
            expected = plot_settings.panel_label["size"]
        elif text in annotations:
            expected = ANNOTATION_SIZE_PT
        else:
            expected = FIGURE_TEXT_SIZE_PT
        if not np.isclose(text.get_fontsize(), expected):
            wrong_sizes.append((text.get_text(), float(text.get_fontsize()), expected))
    if wrong_sizes:
        raise AssertionError(f"figure text uses the wrong point size: {wrong_sizes[:10]}")


def _validate_hla_labels(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    renderer = fig.canvas.get_renderer()
    labels = gid_texts(fig)
    for kind, row in zip(HLA_KINDS, hla_rows, strict=True):
        motif_label = labels[_motif_xlabel_gid(kind)]
        label_box = motif_label.get_window_extent(renderer)
        motif_span = Bbox.union([axis.get_window_extent(renderer) for axis in row.motifs])
        if "\n" in motif_label.get_text() or label_box.x0 < motif_span.x0 - 0.5 or label_box.x1 > motif_span.x1 + 0.5:
            raise AssertionError(f"{kind} motif label does not fit its two-panel span: {motif_label.get_text()!r}")

        row_label = labels[f"{HLA_ROW_LABEL_GID_PREFIX}{kind}"].get_window_extent(renderer)
        row_left = min(axis.get_tightbbox(renderer).x0 for axis in _hla_row_axes(row))
        if row_label.x1 + renderer.points_to_pixels(HLA_ROW_LABEL_GAP_PT) > row_left:
            raise AssertionError(f"{kind} label overlaps the row: label={row_label.extents}, row_left={row_left:.1f}")


def _validate_figure(fig: Figure, benchmark_axes: Sequence[Axes], hla_rows: Sequence[HlaAxes]) -> None:
    rows = [benchmark_axes, *(_hla_row_axes(row) for row in hla_rows)]
    validate_composite_layout(fig, rows, tick_label_size_pt=CELL_TICK_LABEL_SIZE_PT)
    _validate_hla_labels(fig, hla_rows)
    validate_benchmark_headers(fig, benchmark_axes)
    texts = [text for text in fig.findobj(match=Text) if text.get_visible() and text.get_text().strip()]
    _validate_panel_letters(fig, texts)
    annotated_axes = list(benchmark_axes[:3])
    for row in hla_rows:
        annotated_axes.extend((row.recall, row.precision, row.recovery))
    _validate_harmonized_text_sizes(texts, {text for axis in annotated_axes for text in axis.texts})


def _unique_peptide_note(peptide_identities: Path | None) -> str:
    if peptide_identities is None:
        return ""
    return (
        "The CSV additionally records distinct modified predicted peptides after applying the unchanged entry-level "
        "pseudo-FDR cutoff. Repeated predictions, including across pooled species, count once per model "
        "and benchmark group. Modification identities and positions distinguish peptides; I/L are equivalent. "
        "All retained predictions contribute, including incorrect predictions. The pseudo-FDR target, achieved "
        "precision and bootstrap intervals describe benchmark entries, not the deduplicated peptide set. "
        "No peptide-level error-control claim is made. The figure shows PSM counts. statistics.csv retains entry counts and adds "
        "retained_unique_peptides. The supplied identity CSV joins one canonical predicted_peptide_id "
        "to every model and benchmark entry; reference backbone_id is never used for this count. "
        f"Identity input: `{peptide_identities.resolve()}`.\n\n"
    )


def _write_pseudo_fdr_note(
    output_dir: Path,
    statistics: pd.DataFrame,
    figure_data: Path,
    *,
    peptide_identities: Path | None = None,
) -> None:
    fdr_target = statistics["fdr_target"].unique().item()
    num_replicates = statistics["num_replicates"].unique().item()
    seed = statistics["seed"].unique().item()
    identity_option = (
        f"  --peptide-identities {shlex.quote(str(peptide_identities.resolve()))} \\\n"
        if peptide_identities is not None
        else ""
    )
    count_description = "identified PSMs (one per retained benchmark entry), including repeated peptides"
    command = (
        f"BENCHMARK_SUITE_ROOT={shlex.quote(str(SOURCE_ROOT.resolve()))} "
        "uv run --no-sync python -m experiments.benchmark.compositing.render_benchmark \\\n"
        f"  --pseudo-fdr {fdr_target:g} \\\n"
        f"{identity_option}"
        f"  --figure-data {shlex.quote(str(figure_data.resolve()))} \\\n"
        f"  --output-dir {shlex.quote(str(output_dir.resolve()))}"
    )
    note = (
        f"# {100 * fdr_target:g}% pseudo-FDR composite\n\n"
        "For each model and benchmark group, sort nonempty predictions with finite native scores from "
        "highest to lowest. Compute cumulative peptide mass precision at every complete tied-score group. "
        f"Find the last endpoint with cumulative precision at least {100 * (1 - fdr_target):g}%, "
        "then retain the full ranked prefix through that endpoint, including earlier below-target dips. "
        "This selects the most benchmark entries that can be retained by one native score cutoff while "
        "meeting the target. Retain score >= cutoff; tied scores always enter together. "
        "The cumulative curve uses all eligible predictions. No curve downsampling, interpolation or "
        "artificial origin point enters the calculation. "
        "No score normalization or exponentiation is needed: this rule uses score ordering. "
        "Pool C. velia and O. latipes before selecting cutoffs.\n\n"
        f"Benchmark bars count {count_description}. "
        "The three count panels precede the three precision-coverage curves, with a "
        "regime/species/reference-count heading above each panel. Coverage is retained predictions / "
        "all reference PSMs (N); precision is correct retained predictions / all retained predictions. "
        "Curves and their pointwise precision bands at fixed coverage reuse the saved threshold tables "
        "and coverage-conditioned bounds. Panel letters a and b identify the count bars and precision-coverage "
        "curves; c-e and f-h identify the HLA-I and HLA-II reference recovery, length-resolved recall and "
        "precision, and motif logos. statistics.csv retains precision of the selected prefix and its "
        "empirical error fraction, (retained - correct) / retained. "
        "Selected precision equals cumulative precision at the chosen endpoint. If no nonempty prefix qualifies, "
        "report count zero and unavailable cutoff, precision and error fraction. "
        "No minimum identification count is imposed.\n\n"
        "Cutoff selection and evaluation use the same reference cohort. This exploratory pseudo-FDR "
        "analysis does not establish out-of-sample FDR control. Selected-prefix precision intervals in "
        f"statistics.csv use {num_replicates:,} paired "
        f"reference-backbone bootstrap replicates, seed {seed}, and central 95% percentiles, treating the selected "
        "cutoffs as fixed. They omit cutoff-selection uncertainty. Empty resampled selections are "
        "undefined; incomplete support, constant draws or fewer than two backbones give unavailable "
        "intervals under the existing convention. Counts have no intervals; each benchmark regime uses "
        "its own linear count-axis range with labelled ticks.\n\n"
        "statistics.csv records native cutoffs, selection status, counts, precision, empirical error fraction, "
        "confidence intervals and the retained score range. score_intervals.csv records each selected "
        "prefix's inclusive score bounds and ranks, starting at one among eligible predictions. Cumulative "
        "precision at its start/end is measured at the endpoints of its first/last whole score group; "
        "the start may be below the target. The isolated cache/ directory contains the original composite plot data "
        "and precision replicates. The model roster, populations, benchmark curves and HLA panels reuse "
        "the supplied composite cache. Inputs are the selected suite's psm/<model>_five_deleaked.csv tables.\n\n"
        + _unique_peptide_note(peptide_identities)
        + "Run from the repository root:\n\n```bash\n"
        + command
        + "\n```\n"
    )
    (output_dir / "README.md").write_text(note)


def _save_composite(data: FigureData, output: Path, statistics: pd.DataFrame) -> None:
    outputs = [output, output.with_suffix(".png")]
    fig, axm = create_figure(
        nrows=1,
        ncols=PANEL_COLUMNS,
        figsize=(PANEL_WIDTH_PT / 72.0, PAGE_HEIGHT_PT / 72.0),
    )
    fig.set_layout_engine(None)
    benchmark_axes = [axm.next() for _ in range(PANEL_COLUMNS)]
    _draw_benchmark(fig, benchmark_axes, data.benchmark, statistics)
    with mpl.rc_context():
        apply_panel_style()
        hla_rows = (
            _draw_hla_row(fig, data.hla1, HLA1_BOTTOM_PT),
            _draw_hla_row(fig, data.hla2, HLA2_BOTTOM_PT),
        )
        _align_hla_titles(fig, hla_rows)
        _align_hla_xlabels(fig, hla_rows)
        align_benchmark_headers(fig, benchmark_axes)
        _draw_hla_row_labels(fig, hla_rows)
        normalize_tick_label_sizes(fig, CELL_TICK_LABEL_SIZE_PT)
        align_bar_model_labels(fig, benchmark_axes[:3])
        _align_recovery_model_labels(fig, hla_rows)
        normalize_figure_strokes(fig)
        _draw_panel_letters(fig, benchmark_axes, hla_rows)
        _validate_figure(fig, benchmark_axes, hla_rows)
    for destination in outputs:
        fig.savefig(
            destination,
            format=destination.suffix.removeprefix("."),
            dpi=plot_settings.export["dpi"],
            transparent=False,
            bbox_inches=None,
            pad_inches=0,
        )
    for destination in outputs:
        if not destination.is_file() or destination.stat().st_size == 0:
            raise ValueError(f"Species/HLA benchmark composite output is missing or empty: {destination}")
    plt.close(fig)


@app.command()
def main(
    *,
    refresh_data: bool = typer.Option(default=False, help="Rebuild the validated plot-data cache."),
    pseudo_fdr: float = typer.Option(0.05, help="Maximum cumulative error fraction for retained PSM counts."),
    peptide_identities: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="Optional modified-peptide identities for additional statistics."
    ),
    figure_data: Path | None = typer.Option(None, exists=True, dir_okay=False, help="Saved species/HLA plot-data ZIP."),
    output_dir: Path | None = typer.Option(
        None, file_okay=False, help="Destination for the main figure and statistics."
    ),
) -> None:
    """Render the main figure: pseudo-FDR counts, precision-coverage curves and HLA panels.

    Parameters
    ----------
    refresh_data : bool, optional
        Rebuild plot data from the configured campaign inputs.
    pseudo_fdr : float, optional
        Maximum empirical error fraction at the last qualifying complete score group.
    peptide_identities : pathlib.Path, optional
        Canonical predicted peptide identities for unique-peptide statistics.
    figure_data : pathlib.Path, optional
        Saved composite data; otherwise load the configured campaign cache.
    output_dir : pathlib.Path, optional
        Directory for editable PDF, PNG, statistics and reproduction note.
    """
    if figure_data is not None and refresh_data:
        raise typer.BadParameter("--figure-data and --refresh-data are mutually exclusive")
    if not np.isfinite(pseudo_fdr) or not 0 <= pseudo_fdr < 1:
        raise typer.BadParameter("--pseudo-fdr must be finite and in [0, 1)")
    output = (output_dir or OUTPUT.parent) / OUTPUT.name
    output.parent.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output.parent / "render.log")
    cache = output.parent / "cache/base_figure_data.zip"
    data = _load_figure_data(cache, figure_data, refresh=refresh_data)
    statistics = _score_selection_statistics(data.benchmark, output.parent, pseudo_fdr, peptide_identities)
    _save_composite(data, output, statistics)
    _write_pseudo_fdr_note(output.parent, statistics, cache, peptide_identities=peptide_identities)
    logger.info("Saved main figure to {} and {}", output, output.with_suffix(".png"))


if __name__ == "__main__":
    app()
