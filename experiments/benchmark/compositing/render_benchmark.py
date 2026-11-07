"""Render the species/HLA benchmark composite from benchmark and HLA evidence."""

import io
import json
import os
import shlex
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
from matplotlib.transforms import Bbox

from alphanovo.utils.figures.bands import (
    normalize_figure_strokes,
    normalize_tick_label_sizes,
    validate_stroke_widths,
    validate_tick_label_sizes,
)
from alphanovo.utils.figures.config import MODEL_COLORS
from alphanovo.utils.figures.defaults import (
    MIN_FONT_PT,
    plot_settings,
)
from alphanovo.utils.figures.figure import MANUSCRIPT_FONT_FAMILY, apply_panel_style, create_figure
from alphanovo.utils.figures.layout import (
    add_axes_pt,
    check_artwork,
    panel_letter,
    set_axes_rect_pt,
    set_axis_xlabel_bottom,
    set_text_bottom,
    title_baseline_pt,
)
from experiments.benchmark import bootstrap_metrics
from experiments.benchmark import gallery_figures as bars
from experiments.benchmark import publication_figures as curves
from experiments.benchmark.curve_products import load_psm_counts
from experiments.benchmark.gallery_data import load_bootstrap_evidence
from experiments.benchmark.gallery_figures import POOLED_REGIME
from experiments.benchmark.native_score_threshold import (
    attach_peptide_identities,
    count_unique_peptides,
    summarize_native_scores,
    summarize_pseudo_fdr,
    sweep_pseudo_fdr,
)
from experiments.benchmark.plotting import (
    ATLAS_LEFT_PT,
    ATLAS_RIGHT_PT,
    ATLAS_XGAP_PT,
    DISPLAY_LABELS,
    MAIN_FIGURE_EXCLUDED_MODELS,
    MODEL_ABBREVIATIONS,
    model_legend_handles,
)
from experiments.benchmark.registry import CFG, ModelSpec, load_models
from experiments.benchmark.report import (
    build_table,
    load_digest_profile,
    reconcile_direct_intervals,
)
from experiments.benchmark.species_precision_curves import _five_species_groups, load_saved_regime_curves
from experiments.benchmark.staging import temporary_sibling
from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_length_recall as hla1
from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_motif_mirror as hla1_motifs
from experiments.immunopeptidomics.hla_2 import make_pxd6939_hla2_motif_mirror as hla2_motifs
from experiments.immunopeptidomics.hla_2 import make_pxd6939_length_recall as hla2
from experiments.immunopeptidomics.shared import novor
from experiments.immunopeptidomics.shared.atomic_io import write_text_atomic
from experiments.immunopeptidomics.shared.deleak import (
    BENCHMARKS,
    shared_rawbases,
)
from experiments.immunopeptidomics.shared.deleak import (
    variant as hla_variant,
)
from experiments.immunopeptidomics.shared.logo import draw_mirror_logo, shared_mirror_ylim
from experiments.immunopeptidomics.shared.search_recovery import draw_recovery_counts, recovery_counts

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
BENCHMARK_OUTPUT_DIR_ENV = "ALPHANOVO_BENCHMARK_OUTPUT_DIR"
DEFAULT_OUTPUT = Path("outputs/benchmark/figures/benchmark_composite.pdf")
OUTPUT = Path(os.environ.get(BENCHMARK_OUTPUT_DIR_ENV, DEFAULT_OUTPUT.parent)) / "benchmark_composite.pdf"
FIGURE_DATA_CACHE_ROOT = OUTPUT.parent / "cache"
FIGURE_DATA_CACHE_MANIFEST = FIGURE_DATA_CACHE_ROOT / "benchmark_composite_data.json"
FIGURE_DATA_CACHE_SCHEMA_VERSION = 12
DATASET = "five_deleaked"
NO_ENRICHMENT_TITLE = "Tryptic, no enrichment"
PANEL_COLUMNS = 6
PANEL_WIDTH_PT = plot_settings.preset_sizes["double"] / 25.4 * 72.0
Y_LABEL_PAD_PT = 1.0
CURVE_X_LABEL_PAD_PT = 1.0
BAR_MODEL_LABEL_PAD_PT = 0.5
LABEL_ALIGNMENT_TOLERANCE_PX = 0.5
FIGURE_TEXT_SIZE_PT = plot_settings.font_sizes["medium"]
ANNOTATION_SIZE_PT = MIN_FONT_PT
BENCHMARK_COLUMN_TITLE_SIZE_PT = FIGURE_TEXT_SIZE_PT
BENCHMARK_SPECIES_SIZE_PT = MIN_FONT_PT
BENCHMARK_HEADER_GAP_PT = 1.0
BENCHMARK_SPECIES_GID_PREFIX = "benchmark-header-species-"
BENCHMARK_COUNT_GID_PREFIX = "benchmark-header-count-"
PANEL_LETTER_GID_PREFIX = "benchmark-panel-letter-"
PANEL_LETTER_LEFT_PT = 2.0
X_AXIS_LABEL_SIZE_PT = FIGURE_TEXT_SIZE_PT
GROUP_GAP_PT = 33.0
RIGHT_TICK_CLEARANCE_PT = 2.0
TOP_MARGIN_PT = 42.0
BENCHMARK_XGAP_PT = ATLAS_XGAP_PT + 5.0
BENCHMARK_ROW_GAP_PT = 28.0
BENCHMARK_BOTTOM_MARGIN_PT = 17.0
BENCHMARK_CELL_WIDTH_FULL_PT = (
    PANEL_WIDTH_PT - ATLAS_LEFT_PT - ATLAS_RIGHT_PT - 4 * BENCHMARK_XGAP_PT - GROUP_GAP_PT
) / PANEL_COLUMNS
CELL_COMPRESSION = 0.97
BENCHMARK_CELL_WIDTH_PT = BENCHMARK_CELL_WIDTH_FULL_PT * CELL_COMPRESSION
CELL_SIDE_INSET_PT = 3 * (BENCHMARK_CELL_WIDTH_FULL_PT - BENCHMARK_CELL_WIDTH_PT)
BENCHMARK_LEFT_PT = ATLAS_LEFT_PT + CELL_SIDE_INSET_PT
HLA_PANEL_COLUMNS = 5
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
HLA1_GRID_WIDTH_PT = sum(HLA1_CELL_WIDTHS_PT) + sum(HLA1_CELL_GAPS_PT)
HLA1_LEFT_MARGIN_PT = HLA_ROW_LEFT_MARGIN_PT
HLA1_RIGHT_MARGIN_PT = PANEL_WIDTH_PT - HLA1_LEFT_MARGIN_PT - HLA1_GRID_WIDTH_PT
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
HLA2_GRID_WIDTH_PT = sum(HLA2_CELL_WIDTHS_PT) + sum(HLA2_CELL_GAPS_PT)
HLA2_LEFT_MARGIN_PT = HLA_ROW_LEFT_MARGIN_PT
HLA2_RIGHT_MARGIN_PT = PANEL_WIDTH_PT - HLA2_LEFT_MARGIN_PT - HLA2_GRID_WIDTH_PT
HLA_ROW_LABELS = ("HLA-I", "HLA-II")
HLA_ROW_LABEL_CENTER_X_PT = 12.5
HLA_ROW_LABEL_GAP_PT = 2.0
HLA_ROW_LABEL_GID_PREFIX = "hla-row-label-"
HLA_ROW_LABEL_WEIGHT = "bold"
HLA_AXES_BOTTOM_PT = 17.0
HLA_AXES_HEIGHT_PT = HLA_STANDARD_CELL_WIDTH_PT
HLA_AXIS_TITLE_BAND_PT = 11.5
HLA_ROW_HEIGHT_PT = HLA_AXES_BOTTOM_PT + HLA_AXES_HEIGHT_PT + HLA_AXIS_TITLE_BAND_PT
HLA_ROW_GAP_PT = 7.0
BENCHMARK_HLA_GAP_PT = 4.0
MOTIFS_PER_CLASS = 2
CELL_TICK_LABEL_SIZE_PT = FIGURE_TEXT_SIZE_PT
HLA_TITLE_SIZE_PT = FIGURE_TEXT_SIZE_PT
PERFORMANCE_MARKER_SIZE_PT = 3.0
LEGEND_COLUMNS = 5
LEGEND_HEIGHT_PT = 13.0
LEGEND_BOTTOM_PAD_PT = 1.5
LEGEND_HLA_GAP_PT = 13.0
LEGEND_LABEL_CLEARANCE_PT = 2.0
PAGE_BOTTOM_PT = LEGEND_BOTTOM_PAD_PT + LEGEND_HEIGHT_PT + LEGEND_HLA_GAP_PT
HLA2_BOTTOM_PT = PAGE_BOTTOM_PT
HLA1_BOTTOM_PT = HLA2_BOTTOM_PT + HLA_ROW_HEIGHT_PT + HLA_ROW_GAP_PT
BENCHMARK_BOTTOM_PT = HLA1_BOTTOM_PT + HLA_ROW_HEIGHT_PT + BENCHMARK_HLA_GAP_PT
HLA1_NON_TRYPTIC_CONTRAST_ALLELE = "B*15:01"
BENCHMARK_BAR_METRICS = ("pep_recall", "pep_precision")
BOOTSTRAP_CI_ATOL = np.finfo(np.float64).eps
HLA_KINDS = ("hla1", "hla2")
MANUSCRIPT_BOLD_WEIGHT = 700


@contextmanager
def _bold_manuscript_font(output: Path = OUTPUT) -> Iterator[FontProperties]:
    requested = FontProperties(family=MANUSCRIPT_FONT_FAMILY, weight="bold")
    source = Path(findfont(requested, fallback_to_default=False))
    font = TTFont(source)
    temporary_font: Path | None = None
    try:
        if "fvar" in font:
            weight_axis = next((axis for axis in font["fvar"].axes if axis.axisTag == "wght"), None)
            if weight_axis is None or weight_axis.maxValue < MANUSCRIPT_BOLD_WEIGHT:
                raise RuntimeError(f"{source} cannot render {MANUSCRIPT_FONT_FAMILY} Bold")
            instantiateVariableFont(font, {"wght": MANUSCRIPT_BOLD_WEIGHT}, inplace=True)
            temporary_font = temporary_sibling(output.with_name("benchmark_composite-arimo-bold.ttf"), suffix=".ttf")
            font.save(temporary_font)
            source = temporary_font
        elif font["OS/2"].usWeightClass < MANUSCRIPT_BOLD_WEIGHT:
            raise RuntimeError(f"{source} is not {MANUSCRIPT_FONT_FAMILY} Bold")
        yield FontProperties(fname=source, weight="bold")
    finally:
        font.close()
        if temporary_font is not None:
            temporary_font.unlink(missing_ok=True)


def _motif_xlabel_gid(kind: str) -> str:
    return f"{kind}-motif-xlabel"


type AxesGrid = Sequence[Sequence[Axes]]
type RegimeColumn = tuple[str, Sequence[str], bool]
type RegimeCurves = Mapping[str, Mapping[str, pd.DataFrame]]
type RegimeGroup = tuple[str, Sequence[str]]


@dataclass(frozen=True)
class BenchmarkData:
    direct: pd.DataFrame
    pooled: pd.DataFrame
    table: pd.DataFrame
    columns: tuple[RegimeColumn, ...]
    groups: tuple[RegimeGroup, ...]
    regime_curves: RegimeCurves
    totals: tuple[int, ...]
    bootstrap_replicates: int


@dataclass(frozen=True)
class MotifData:
    allele: str
    search: list[str]
    prediction: list[str]
    population_counts: dict[str, int | str | None]


@dataclass(frozen=True)
class HlaRowData:
    kind: str
    counts: pd.Series
    metric_frames: dict[str, pd.DataFrame]
    recall_metric: str
    precision_metric: str
    recovery: pd.DataFrame
    motifs: tuple[MotifData, ...]
    open_groove: bool
    motif_xlabel: str


@dataclass(frozen=True)
class FigureData:
    benchmark: BenchmarkData
    hla1: HlaRowData
    hla2: HlaRowData


@dataclass(frozen=True)
class HlaAxes:
    recall: Axes
    precision: Axes
    motifs: tuple[Axes, ...]
    recovery: Axes


def _hla_row_axes(row: HlaAxes) -> tuple[Axes, ...]:
    return (row.recovery, row.recall, row.precision, *row.motifs)


def _benchmark_cell_width() -> float:
    return BENCHMARK_CELL_WIDTH_PT


BENCHMARK_HEIGHT_PT = TOP_MARGIN_PT + 2 * _benchmark_cell_width() + BENCHMARK_ROW_GAP_PT + BENCHMARK_BOTTOM_MARGIN_PT
PAGE_HEIGHT_PT = BENCHMARK_BOTTOM_PT + BENCHMARK_HEIGHT_PT


def _keep_model(name: str) -> bool:
    return name not in MAIN_FIGURE_EXCLUDED_MODELS


def _benchmark_models(models: Mapping[str, ModelSpec]) -> dict[str, ModelSpec]:
    return {name: model for name, model in models.items() if _keep_model(name) and model.applies_to(DATASET)}


def _filter_model_rows(frame: pd.DataFrame, models: Mapping[str, ModelSpec]) -> pd.DataFrame:
    if "model" not in frame:
        raise ValueError("benchmark table has no model column")
    return frame.loc[frame["model"].isin(models)]


def _validate_bootstrap_quantiles(
    summary: pd.DataFrame,
    replicates: Mapping[tuple[str, str, str, str], np.ndarray],
    source_name: str,
) -> None:
    rows = summary.loc[summary["dataset"].eq(DATASET) & summary["metric"].isin(BENCHMARK_BAR_METRICS)]
    if rows.empty:
        raise ValueError(f"{source_name} has no benchmark-bar bootstrap rows")
    if not rows["resampling_unit"].eq("backbone").all():
        raise ValueError(f"{source_name} requires backbone-cluster uncertainty")
    for row in rows.itertuples(index=False):
        dataset, species, model, metric = row.dataset, row.species, row.model, row.metric
        point, low, high = float(row.point), float(row.ci_low), float(row.ci_high)
        if not np.isfinite(point) or not 0.0 <= point <= 1.0:
            raise ValueError(f"{source_name} has an invalid point for {species}/{model}/{metric}")
        key = (str(dataset), str(species), str(model), str(metric))
        if key not in replicates:
            raise ValueError(f"{source_name} has no replicate array for {'/'.join(key)}")
        expected_low, expected_high, expected_status = bootstrap_metrics._interval(
            replicates[key], point, int(row.n_backbones)
        )
        calculated = np.asarray([expected_low, expected_high])
        reported = np.asarray([low, high])
        if row.interval_status != expected_status or not np.allclose(
            calculated, reported, rtol=0.0, atol=BOOTSTRAP_CI_ATOL, equal_nan=True
        ):
            raise ValueError(
                f"{source_name} percentile interval disagrees with stored replicates for {'/'.join(key)}: "
                f"reported={reported.tolist()}, calculated={calculated.tolist()}"
            )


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
    groups = tuple(_five_species_groups(digest, species_order))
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
    totals = tuple(curves._validated_pr_total(label, regime_curves[label]) for label, _ in groups)
    if any(total is None for total in totals):
        raise ValueError("every regime curve must carry its reference PSM denominator")
    direct_prefixes = tuple(BOOTSTRAP_ROOT / DATASET / species / "bootstrap" for species in species_order)
    direct_evidence = load_bootstrap_evidence(direct_prefixes)
    pooled_evidence = load_bootstrap_evidence((BOOTSTRAP_REGIME_ROOT / DATASET / POOLED_REGIME / "bootstrap",))
    direct = _filter_model_rows(direct_evidence.direct, models)
    pooled = _filter_model_rows(pooled_evidence.direct, models)
    table = reconcile_direct_intervals(_filter_model_rows(build_table(SOURCE_ROOT), models), direct)
    _validate_bootstrap_quantiles(direct, direct_evidence.replicates, "direct bootstrap")
    _validate_bootstrap_quantiles(pooled, pooled_evidence.replicates, "pooled bootstrap")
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
    return _summarize_hla_novor_metrics(kind, novor.load_scored_frames(f"{kind}_pxd6939", gt, models))


def _summarize_hla_novor_metrics(
    kind: str, scored_frames: dict[str, pd.DataFrame]
) -> tuple[pd.Series, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Aggregate PTM-aware PSM matches, retaining unique-backbone recovery denominators."""
    if not scored_frames:
        raise ValueError(f"{kind} requires at least one model spectrum table")
    metric_frames = {}
    recovery_frames = {}
    counts = None
    for model, scored in scored_frames.items():
        frame = scored.loc[scored["nAA"].between(*hla1.HLA1_LENGTH_RANGE)] if kind == "hla1" else scored
        recovery_frames[model] = frame
        if kind == "hla1":
            bin_name = "nAA"
            bins = pd.Index(range(hla1.HLA1_LENGTH_RANGE[0], hla1.HLA1_LENGTH_RANGE[1] + 1), name=bin_name)
            groups = frame.groupby(bin_name, observed=True)
        else:
            bin_name = "len_bin"
            bins = pd.CategoricalIndex(hla2.LEN_ORDER, categories=hla2.LEN_ORDER, ordered=True, name=bin_name)
            length_bins = pd.cut(frame["nAA"], bins=[0, 12, 15, 18, 21, 25, np.inf], labels=hla2.LEN_ORDER).rename(
                bin_name
            )
            groups = frame.groupby(length_bins, observed=False)
        summaries = {key: novor.summarize(group) for key, group in groups}
        empty_summary = novor.summarize(frame.iloc[:0])
        metrics = pd.DataFrame([summaries.get(key, empty_summary) for key in bins], index=bins)
        if kind == "hla2":
            metrics = metrics.loc[metrics["n_labeled"].gt(0)]
        metrics = metrics.rename(columns={"peptide_recall": "novor_recall", "peptide_precision": "novor_precision"})
        model_counts = metrics["n_labeled"]
        if counts is None:
            counts = model_counts
        elif not model_counts.equals(counts):
            raise ValueError(f"{kind}: {model} does not share the labelled-PSM length denominators")
        metric_frames[model] = metrics.reset_index()
    recovery = recovery_counts(recovery_frames)
    if counts is None:
        raise AssertionError(f"{kind} has no labelled-PSM length denominators")
    return counts, recovery, metric_frames


def _load_hla1_data() -> HlaRowData:
    gt, _, _ = hla_variant("hla1_pxd6939", deleaked=True)
    benchmark = BENCHMARKS["hla1_pxd6939"]
    inputs = benchmark.input_spectra("AlphaNovo", gt)
    keys = [key for key in hla1.panel_models() if _keep_model(key)]
    counts, recovery, metric_frames = _hla_novor_metrics("hla1", gt, keys)
    lab, predictions, binders, genotypes = hla1_motifs.load_inputs(gt, cohort_rawbases=shared_rawbases(benchmark))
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
    gt, _, _ = hla_variant("hla2_pxd6939", deleaked=True)
    benchmark = BENCHMARKS["hla2_pxd6939"]
    inputs = benchmark.input_spectra("AlphaNovo", gt)
    keys = [key for key in hla2.panel_models() if _keep_model(key)]
    counts, recovery, metric_frames = _hla_novor_metrics("hla2", gt, keys)
    motifs = _most_common_motifs(
        tuple(
            MotifData(allele, population.paired_search, population.paired_prediction, population.counts)
            for allele, population in hla2_motifs.top_allele_populations(
                gt, input_spectra=inputs, cohort_rawbases=shared_rawbases(benchmark)
            ).items()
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


def _add_matching_files(paths: set[Path], directory: Path, pattern: str) -> None:
    if directory.is_dir():
        paths.update(path for path in directory.glob(pattern) if path.is_file())


def _figure_data_source_paths() -> tuple[Path, ...]:
    paths = {
        CFG / "models.yaml",
        SOURCE_ROOT / "master_table.csv",
        SOURCE_ROOT / "coverage.csv",
        SOURCE_ROOT / f"digest_profile_{DATASET}.csv",
        Path(hla1_motifs.GT_ALLELE_BINDERS),
        Path(hla2_motifs.CORES),
    }
    models = load_models(CFG / "models.yaml")
    for model in models:
        if not _keep_model(model):
            continue
        paths.add(SOURCE_ROOT / "psm" / f"{model}_{DATASET}.csv")
        for directory in ("curves", "regime_curves"):
            _add_matching_files(paths, CURVE_ROOT / directory / DATASET / model, "*.csv")
            _add_matching_files(paths, CURVE_ROOT / directory / DATASET / model, "*.attrs.json")
    for directory in ("curves", "regime_curves"):
        paths.update((CURVE_ROOT / directory / "settings.json", CURVE_ROOT / directory / "availability.csv"))
    _add_matching_files(
        paths,
        BOOTSTRAP_ROOT / DATASET,
        "*/bootstrap.*",
    )
    _add_matching_files(
        paths,
        BOOTSTRAP_REGIME_ROOT / DATASET,
        "*/bootstrap.*",
    )

    for key in ("hla1_pxd6939", "hla2_pxd6939"):
        benchmark = BENCHMARKS[key]
        paths.update((Path(benchmark.gt), Path(benchmark.gt_deleaked)))
        paths.add(Path(benchmark.cohort_path))
        paths.add(Path(benchmark.gt_deleaked))
        for eval_dir in (Path(benchmark.eval_dir), Path(benchmark.eval_dir_deleaked)):
            _add_matching_files(paths, eval_dir / "psm", "*.parquet")
        for raw_prediction_root in benchmark.pred_dirs.values():
            paths.add(Path(raw_prediction_root))

    return tuple(sorted(path.resolve() for path in paths if path.exists()))


def _store_cache_frame(frames: dict[str, pd.DataFrame], frame: pd.DataFrame) -> str:
    key = f"{len(frames):03d}"
    frames[key] = frame
    return key


def _pack_hla_row(row: HlaRowData, frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    return {
        "kind": row.kind,
        "counts": _store_cache_frame(frames, row.counts.rename("value").to_frame()),
        "counts_name": row.counts.name,
        "metric_frames": {model: _store_cache_frame(frames, frame) for model, frame in row.metric_frames.items()},
        "recall_metric": row.recall_metric,
        "precision_metric": row.precision_metric,
        "recovery": _store_cache_frame(frames, row.recovery),
        "motifs": [(motif.allele, motif.search, motif.prediction, motif.population_counts) for motif in row.motifs],
        "open_groove": row.open_groove,
        "motif_xlabel": row.motif_xlabel,
    }


def _unpack_hla_row(
    payload: Mapping[str, Any],
    frames: Mapping[str, pd.DataFrame],
) -> HlaRowData:
    kind = str(payload["kind"])
    counts = frames[str(payload["counts"])]["value"]
    counts.name = payload["counts_name"]
    return HlaRowData(
        kind=kind,
        counts=counts,
        metric_frames={str(model): frames[str(frame_key)] for model, frame_key in payload["metric_frames"].items()},
        recall_metric=str(payload["recall_metric"]),
        precision_metric=str(payload["precision_metric"]),
        recovery=frames[str(payload["recovery"])],
        motifs=tuple(
            MotifData(str(allele), list(search), list(prediction), dict(population_counts))
            for allele, search, prediction, population_counts in payload["motifs"]
        ),
        open_groove=bool(payload["open_groove"]),
        motif_xlabel=str(payload["motif_xlabel"]),
    )


def _pack_figure_data(data: FigureData) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    frames: dict[str, pd.DataFrame] = {}
    benchmark = data.benchmark
    metadata = {
        "benchmark": {
            "direct": _store_cache_frame(frames, benchmark.direct),
            "pooled": _store_cache_frame(frames, benchmark.pooled),
            "table": _store_cache_frame(frames, benchmark.table),
            "columns": benchmark.columns,
            "groups": benchmark.groups,
            "regime_curves": {
                label: {model: _store_cache_frame(frames, frame) for model, frame in model_frames.items()}
                for label, model_frames in benchmark.regime_curves.items()
            },
            "totals": benchmark.totals,
            "bootstrap_replicates": benchmark.bootstrap_replicates,
        },
        "hla1": _pack_hla_row(data.hla1, frames),
        "hla2": _pack_hla_row(data.hla2, frames),
    }
    return metadata, frames


def _unpack_figure_data(
    payload: Mapping[str, Any],
    frames: Mapping[str, pd.DataFrame],
) -> FigureData:
    benchmark_payload = payload["benchmark"]
    benchmark = BenchmarkData(
        direct=frames[str(benchmark_payload["direct"])],
        pooled=frames[str(benchmark_payload["pooled"])],
        table=frames[str(benchmark_payload["table"])],
        columns=tuple(
            (str(label), tuple(str(species_name) for species_name in species), bool(is_species))
            for label, species, is_species in benchmark_payload["columns"]
        ),
        groups=tuple(
            (str(label), tuple(str(species_name) for species_name in species))
            for label, species in benchmark_payload["groups"]
        ),
        regime_curves={
            str(label): {str(model): frames[str(frame_key)] for model, frame_key in model_frames.items()}
            for label, model_frames in benchmark_payload["regime_curves"].items()
        },
        totals=tuple(int(total) for total in benchmark_payload["totals"]),
        bootstrap_replicates=int(benchmark_payload["bootstrap_replicates"]),
    )
    return FigureData(
        benchmark=benchmark,
        hla1=_unpack_hla_row(payload["hla1"], frames),
        hla2=_unpack_hla_row(payload["hla2"], frames),
    )


def _json_default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _serialize_figure_data(data: FigureData) -> bytes:
    metadata, frames = _pack_figure_data(data)
    metadata["frame_names"] = list(frames)
    metadata["frame_attrs"] = {key: frame.attrs for key, frame in frames.items() if frame.attrs}
    payload = io.BytesIO()
    with ZipFile(payload, mode="w") as archive:
        for key, frame in frames.items():
            frame_payload = io.BytesIO()
            frame.to_parquet(frame_payload, index=True)
            archive.writestr(f"frames/{key}.parquet", frame_payload.getvalue(), compress_type=ZIP_STORED)
        archive.writestr(
            "data.json",
            json.dumps(metadata, default=_json_default, allow_nan=False).encode(),
            compress_type=ZIP_DEFLATED,
        )
    return payload.getvalue()


def _deserialize_figure_data(payload: bytes) -> FigureData:
    with ZipFile(io.BytesIO(payload), mode="r") as archive:
        metadata = json.loads(archive.read("data.json"))
        frame_names = [str(name) for name in metadata.pop("frame_names")]
        frame_attrs = metadata.pop("frame_attrs")
        expected_members = {"data.json", *(f"frames/{name}.parquet" for name in frame_names)}
        if set(archive.namelist()) != expected_members:
            raise ValueError("cached frame inventory mismatch")
        frames = {}
        for name in frame_names:
            frame = pd.read_parquet(io.BytesIO(archive.read(f"frames/{name}.parquet")))
            frame.attrs.update(frame_attrs.get(name, {}))
            frames[name] = frame
    return _unpack_figure_data(metadata, frames)


def _load_figure_data_cache() -> FigureData:
    metadata = json.loads(FIGURE_DATA_CACHE_MANIFEST.read_text(encoding="utf-8"))
    if metadata["cache_schema_version"] != FIGURE_DATA_CACHE_SCHEMA_VERSION:
        raise ValueError("schema changed")
    payload_name = str(metadata["payload_file"])
    if Path(payload_name).name != payload_name or not payload_name.startswith("benchmark_composite_data_"):
        raise ValueError("invalid payload filename")
    payload = (FIGURE_DATA_CACHE_ROOT / payload_name).read_bytes()
    return _deserialize_figure_data(payload)


def _read_figure_data_cache() -> FigureData | None:
    try:
        data = _load_figure_data_cache()
    except FileNotFoundError:
        return None
    except (BadZipFile, KeyError, OSError, TypeError, ValueError) as error:
        print(f"figure data cache miss: {error}")
        return None
    print(f"figure data cache hit: {FIGURE_DATA_CACHE_MANIFEST}")
    return data


def _write_figure_data_cache(
    data: FigureData,
    source_paths: Sequence[Path],
) -> None:
    payload = _serialize_figure_data(data)
    payload_path = FIGURE_DATA_CACHE_ROOT / f"benchmark_composite_data_{uuid4().hex}.zip"
    temporary = temporary_sibling(payload_path)
    try:
        temporary.write_bytes(payload)
        os.chmod(temporary, 0o664)
        temporary.replace(payload_path)
    finally:
        temporary.unlink(missing_ok=True)
    metadata = {
        "cache_schema_version": FIGURE_DATA_CACHE_SCHEMA_VERSION,
        "producer": str(Path(__file__).resolve()),
        "inputs": [str(path) for path in source_paths],
        "payload_file": payload_path.name,
    }
    write_text_atomic(json.dumps(metadata, indent=2, sort_keys=True) + "\n", FIGURE_DATA_CACHE_MANIFEST)
    for old_payload in FIGURE_DATA_CACHE_ROOT.glob("benchmark_composite_data_*.zip"):
        if old_payload != payload_path:
            old_payload.unlink()


def _build_figure_data() -> FigureData:
    benchmark = _load_benchmark_data()
    return FigureData(
        benchmark=benchmark,
        hla1=_load_hla1_data(),
        hla2=_load_hla2_data(),
    )


def _load_figure_data(*, refresh: bool) -> FigureData:
    started = time.perf_counter()
    if not refresh:
        cached = _read_figure_data_cache()
        if cached is not None:
            print(f"figure data prepared in {time.perf_counter() - started:.2f} s")
            return cached

    data = _build_figure_data()
    _write_figure_data_cache(data, _figure_data_source_paths())
    print(f"figure data cache rebuilt in {time.perf_counter() - started:.2f} s")
    return data


def _require_bootstrap_error_bars(ax: Axes, *, expected_count: int, panel: str) -> None:
    if expected_count <= 0:
        raise AssertionError(f"{panel} has no bootstrap intervals to draw")
    error_bars = [container for container in ax.containers if isinstance(container, ErrorbarContainer)]
    if len(error_bars) != 1:
        raise AssertionError(f"{panel} produced {len(error_bars)} error-bar containers")
    if not error_bars[0].has_yerr:
        raise AssertionError(f"{panel} bootstrap interval whiskers are empty")
    barline_collections = error_bars[0].lines[2]
    if len(barline_collections) != 1:
        raise AssertionError(f"{panel} produced {len(barline_collections)} vertical error-bar collections")
    actual_count = len(barline_collections[0].get_segments())
    if actual_count != expected_count:
        raise AssertionError(f"{panel} drew {actual_count}/{expected_count} bootstrap interval whiskers")


def _benchmark_column_lefts() -> tuple[float, ...]:
    cell_width = _benchmark_cell_width()
    left_x = [BENCHMARK_LEFT_PT + index * (cell_width + BENCHMARK_XGAP_PT) for index in range(3)]
    right_start = left_x[-1] + cell_width + GROUP_GAP_PT - RIGHT_TICK_CLEARANCE_PT
    right_x = [right_start + index * (cell_width + BENCHMARK_XGAP_PT) for index in range(3)]
    return (*left_x, *right_x)


def _position_benchmark_axes(axes: AxesGrid) -> float:
    assert len(axes) in (1, 2)
    assert all(len(row) == PANEL_COLUMNS for row in axes)
    positions = _benchmark_column_lefts()
    cell_width = _benchmark_cell_width()
    y_bottom = BENCHMARK_BOTTOM_PT + BENCHMARK_BOTTOM_MARGIN_PT
    for row in range(len(axes)):
        y = y_bottom + (len(axes) - row - 1) * (cell_width + BENCHMARK_ROW_GAP_PT)
        for column, x in enumerate(positions):
            set_axes_rect_pt(axes[row][column], x, y, cell_width, cell_width)
    return cell_width


def _benchmark_header(column: RegimeColumn, total: int) -> tuple[str, str, str]:
    label, _species, _is_species = column
    head, separator, members = label.partition("\n")
    if not separator:
        raise ValueError(f"regime title has no species line: {label!r}")
    if head == NO_ENRICHMENT_TITLE:
        head = "Tryptic"
    members = members.strip("()")
    names = members.split(", ")
    if len(names) <= 2:
        species_text = bars._italic(members)
    else:
        midpoint = (len(names) + 1) // 2
        species_text = "\n".join(
            (
                bars._italic(", ".join(names[:midpoint])),
                bars._italic(", ".join(names[midpoint:])),
            )
        )
    return head, species_text, f"$N$ = {total:,} PSMs"


def _draw_benchmark_header(ax: Axes, column: RegimeColumn, total: int, header_index: int) -> None:
    title, species, count = _benchmark_header(column, total)
    ax.set_title(title, fontsize=BENCHMARK_COLUMN_TITLE_SIZE_PT)
    texts = (
        (species, BENCHMARK_SPECIES_SIZE_PT, BENCHMARK_SPECIES_GID_PREFIX),
        (count, FIGURE_TEXT_SIZE_PT, BENCHMARK_COUNT_GID_PREFIX),
    )
    for content, size, gid_prefix in texts:
        text = ax.figure.text(0, 0, content, ha="center", va="top", fontsize=size)
        text.set_gid(f"{gid_prefix}{header_index}")


def _model_abbreviations(models: Sequence[str]) -> tuple[str, ...]:
    missing = set(models).difference(MODEL_ABBREVIATIONS)
    if missing:
        raise ValueError(f"model abbreviations are missing for {sorted(missing)}")
    abbreviations = tuple(MODEL_ABBREVIATIONS[model] for model in models)
    if len(set(abbreviations)) != len(abbreviations):
        raise AssertionError(f"model abbreviations must be unique: {abbreviations}")
    return abbreviations


def _model_legend_label(model: str) -> str:
    if model not in MODEL_ABBREVIATIONS:
        raise ValueError(f"model abbreviation is missing for {model!r}")
    return f"{MODEL_ABBREVIATIONS[model]}: {DISPLAY_LABELS.get(model, model)}"


def _score_selection_groups(
    data: BenchmarkData, peptide_identities: Path | None = None
) -> Iterator[tuple[int, Sequence[str], dict[str, pd.DataFrame]]]:
    models = bars._lookups(data.direct, data.table, DATASET, "pep_recall")[0]
    frames = {
        model: pd.read_csv(
            SOURCE_ROOT / "psm" / f"{model}_{DATASET}.csv",
            float_precision="round_trip",
            dtype=dict.fromkeys(["spectrum_id", "input_entry_id", "source_spectrum_id"], str),
        )
        for model in models
    }
    if peptide_identities is not None:
        identities = pd.read_csv(peptide_identities, dtype=str, keep_default_na=False)
        frames = attach_peptide_identities(frames, identities)
    for index, ((label, species, _), total) in enumerate(zip(data.columns, data.totals, strict=True)):
        selected = {model: frame.loc[frame["species"].isin(species)] for model, frame in frames.items()}
        if any(len(frame) != total or set(frame["species"]) != set(species) for frame in selected.values()):
            raise ValueError(f"{label}: scored PSM population differs from the existing composite")
        yield index, species, selected


def _add_unique_peptide_counts(statistics: pd.DataFrame, frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    counts = np.zeros(len(statistics), dtype=np.int64)
    for model, frame in frames.items():
        positions = np.flatnonzero(statistics["model"].eq(model).to_numpy())
        thresholds = statistics.iloc[positions]["native_score_threshold"].to_numpy()
        counts[positions] = count_unique_peptides(frame, thresholds)
    assert (counts <= statistics["retained_predictions"].to_numpy()).all()
    return statistics.assign(retained_unique_peptides=counts)


def _score_selection_statistics(  # noqa: PLR0913 - explicit threshold, score units and peptide identity inputs
    data: BenchmarkData,
    threshold: float | None,
    output_dir: Path,
    *,
    models_log_probability: Sequence[str] = (),
    fdr_target: float | None = None,
    peptide_identities: Path | None = None,
) -> pd.DataFrame:
    summaries, draws = [], {}
    for index, species, selected in _score_selection_groups(data, peptide_identities):
        if fdr_target is None:
            assert threshold is not None
            summary, replicates = summarize_native_scores(
                selected, threshold, models_log_probability=models_log_probability
            )
        else:
            summary, replicates = summarize_pseudo_fdr(selected, fdr_target)
        if peptide_identities is not None:
            assert fdr_target is not None
            summary = _add_unique_peptide_counts(summary, selected)
        summaries.append(summary.assign(dataset=DATASET, benchmark=index, species=";".join(species)))
        draws.update({f"{index}__{model}": values for model, values in replicates.items()})
    statistics = pd.concat(summaries, ignore_index=True)
    statistics.to_csv(output_dir / "statistics.csv", index=False)
    if fdr_target is not None:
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


def _pseudo_fdr_sweep_statistics(
    data: BenchmarkData,
    fdr_max: float,
    fdr_reference: float,
    output_dir: Path,
    peptide_identities: Path | None = None,
) -> pd.DataFrame:
    summaries = []
    for index, species, selected in _score_selection_groups(data, peptide_identities):
        summary = sweep_pseudo_fdr(selected, fdr_max, fdr_targets=(fdr_reference,))
        if peptide_identities is not None:
            summary = _add_unique_peptide_counts(summary, selected)
        summaries.append(summary.assign(dataset=DATASET, benchmark=index, species=";".join(species)))
    statistics = pd.concat(summaries, ignore_index=True)
    statistics.to_csv(output_dir / "statistics.csv", index=False)
    return statistics


def _draw_pseudo_fdr_sweep(axes: AxesGrid, data: BenchmarkData, statistics: pd.DataFrame, fdr_reference: float) -> None:
    assert len(axes) == 1
    models = bars._lookups(data.direct, data.table, DATASET, "pep_recall")[0]
    handles = _benchmark_legend_handles(models)
    fdr_max = float(statistics["fdr_target"].max())
    assert 0 <= fdr_reference <= fdr_max
    for index, column in enumerate(data.columns):
        ax = axes[0][index]
        selected = statistics.loc[statistics["benchmark"].eq(index)]
        assert selected["model"].unique().tolist() == models
        for model, handle in zip(models, handles, strict=True):
            points = selected.loc[selected["model"].eq(model)]
            targets = points["fdr_target"].to_numpy()
            counts = points["retained_predictions"].to_numpy()
            marker_index = np.flatnonzero(targets == fdr_reference)
            assert len(marker_index) == 1
            assert targets[0] == 0
            assert targets[-1] == fdr_max
            assert (np.diff(targets) > 0).all()
            assert (np.diff(counts) >= 0).all()
            ax.step(
                targets,
                counts,
                where="post",
                color=handle.get_color(),
                marker=handle.get_marker(),
                markersize=PERFORMANCE_MARKER_SIZE_PT,
                markevery=marker_index.tolist(),
                linewidth=plot_settings.linewidths["emphasis" if model == "AlphaNovo" else "large"],
                zorder=4 if model == "AlphaNovo" else 3,
                gid=f"pseudo-fdr-count-{model}",
            )
        ax.axvline(fdr_reference, color="0.5", linestyle="--", zorder=1, gid="pseudo-fdr-reference")
        ax.set_xlim(0, fdr_max)
        ax.set_ylim(0, max(1, int(selected["retained_predictions"].max())) * 1.05)
        ax.set_xticks([0, fdr_max / 2, fdr_max])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        labels = ax.get_xticklabels()
        labels[0].set_horizontalalignment("left")
        labels[-1].set_horizontalalignment("right")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value >= 1000 else f"{value:g}")
        )
        ax.tick_params(axis="y", labelleft=True, pad=0)
        ax.grid(alpha=0.2, zorder=0)
        ax.set_xlabel("Pseudo-FDR", labelpad=CURVE_X_LABEL_PAD_PT, fontsize=X_AXIS_LABEL_SIZE_PT)
        if index == 0:
            ax.set_ylabel("Identifications (PSMs)", labelpad=Y_LABEL_PAD_PT)
        _draw_benchmark_header(ax, column, data.totals[index], index)


def _draw_score_selection_panel(ax: Axes, statistics: pd.DataFrame, row: int) -> None:
    models = statistics["model"].tolist()
    if row == 0:
        resolved = {
            item.model: (item.precision, item.ci_low, item.ci_high)
            for item in statistics.itertuples()
            if np.isfinite(item.precision)
        }
        bars._regime_bar_panel(ax, models, resolved, dict.fromkeys(set(models) - set(resolved), "missing"))
        for text in ax.texts:
            if text.get_text() == "\N{MULTIPLICATION SIGN}":
                text.set_text("N/A")
                text.set_rotation(90)
            elif text.get_text() == "CI N/A":
                text.set_y(0.5)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_yticks([0, 0.5, 1])
    else:
        counts = statistics["retained_predictions"].to_numpy()
        ax.bar(range(len(models)), counts, color=[MODEL_COLORS[model] for model in models], width=0.7, zorder=2)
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


def _score_threshold_label(statistics: pd.DataFrame) -> str:
    if statistics["selection_rule"].eq("pseudo_fdr").all():
        target = float(statistics["fdr_target"].iloc[0])
        assert statistics["fdr_target"].eq(target).all()
        return f"{100 * target:g}% pseudo-FDR"
    threshold = float(statistics["selection_threshold"].iloc[0])
    assert statistics["selection_threshold"].eq(threshold).all()
    models_exp = statistics.loc[statistics["score_transform"].eq("exp"), "model"].unique()
    label = f"score > {threshold:g}"
    if len(models_exp):
        label += f" ({', '.join(_model_abbreviations(models_exp))}: exp)"
    return label


def _selection_row_label(statistics: pd.DataFrame, row: int) -> str:
    if row == 1 and statistics["selection_rule"].eq("pseudo_fdr").all():
        threshold_label = _score_threshold_label(statistics).replace("pseudo-FDR", "pseudo FDR")
        return f"Accepted PSMS\n@ {threshold_label}"
    metric = "Peptide mass precision" if row == 0 else "Retained predictions (entries)"
    return f"{metric}\n{_score_threshold_label(statistics)}"


def _draw_bar_group(axes: AxesGrid, data: BenchmarkData, selection_statistics: pd.DataFrame | None = None) -> None:
    counts_only = len(axes) == 1
    assert not counts_only or selection_statistics is not None
    metrics = BENCHMARK_BAR_METRICS[1:] if counts_only else BENCHMARK_BAR_METRICS
    for row, metric in enumerate(metrics):
        selection_row = 1 if counts_only else row
        models, statuses, intervals = bars._lookups(data.direct, data.table, DATASET, metric)
        abbreviations = _model_abbreviations(models)
        tick_positions = range(len(models))
        pooled_intervals = bars._intervals_from(data.pooled, DATASET, metric)
        for column_index, column in enumerate(data.columns):
            ax = axes[row][column_index]
            resolved, fallbacks = bars._regime_intervals(column, models, statuses, intervals, pooled_intervals)
            if selection_statistics is None:
                bars._regime_bar_panel(ax, models, resolved, fallbacks)
            else:
                selected = selection_statistics.loc[selection_statistics["benchmark"].eq(column_index)]
                assert selected["model"].tolist() == models
                _draw_score_selection_panel(ax, selected, selection_row)
            for text in ax.texts:
                text.set_fontsize(ANNOTATION_SIZE_PT)
            column_key = bars.regime_column_key(column[1], is_species=column[2])
            if selection_statistics is None:
                _require_bootstrap_error_bars(
                    ax,
                    expected_count=len(resolved),
                    panel=f"{metric}/{column_key}",
                )
            ax.xaxis.grid(visible=False)
            ax.set_xticks(
                tick_positions,
                abbreviations,
                rotation=90,
                ha="center",
                va="center",
                rotation_mode="anchor",
                fontsize=CELL_TICK_LABEL_SIZE_PT,
            )
            ax.tick_params(
                axis="x",
                bottom=False,
                top=False,
                labelbottom=True,
                pad=BAR_MODEL_LABEL_PAD_PT,
            )
            if row == 0:
                _draw_benchmark_header(ax, column, data.totals[column_index], column_index)
            if column_index == 0:
                label = bars._metric_panel_label(metric)
                label_pad = Y_LABEL_PAD_PT
                if selection_statistics is not None:
                    label = _selection_row_label(selection_statistics, selection_row)
                    ax.tick_params(axis="y", pad=0)
                    label_pad = 0.5
                ax.set_ylabel(label, labelpad=label_pad)
                if selection_statistics is not None:
                    ax.yaxis.label.set_linespacing(1.0)
            else:
                ax.tick_params(axis="y", labelleft=selection_statistics is not None and selection_row == 1, pad=0)


def _draw_recall_coverage_panel(ax: Axes, frames: Mapping[str, pd.DataFrame], total: int) -> None:
    for model in curves.ordered_models(frames):
        frame = frames[model]
        assert frame.attrs["n_total"] == total
        points = frame.sort_values("coverage", kind="stable")
        coverage = points["coverage"].to_numpy(dtype=float)
        recall = points["recall"].to_numpy(dtype=float)
        assert np.isfinite(coverage).all()
        assert np.isfinite(recall).all()
        assert ((recall >= 0) & (recall <= coverage) & (coverage <= 1)).all()
        assert (np.diff(recall) >= 0).all()
        if coverage[0] > 0:
            coverage = np.r_[0.0, coverage]
            recall = np.r_[0.0, recall]
        color = MODEL_COLORS[model]
        band = curves._origin_anchored_band(frame, "coverage")
        if band is not None:
            band_coverage, precision_low, precision_high = band
            # At fixed coverage, recall = coverage * precision, including its quantiles.
            ax.fill_between(
                band_coverage,
                band_coverage * precision_low,
                band_coverage * precision_high,
                color=color,
                alpha=0.12,
                linewidth=0,
                zorder=2,
                gid=f"recall-coverage-band-{model}",
            )
        ax.plot(
            coverage,
            recall,
            color=color,
            linestyle="-",
            marker="None",
            linewidth=plot_settings.linewidths["emphasis" if model == "AlphaNovo" else "large"],
            zorder=4 if model == "AlphaNovo" else 3,
            gid=f"recall-coverage-{model}",
        )


def _draw_curve_group(axes: AxesGrid, data: BenchmarkData, *, recall_coverage: bool = False) -> None:
    assert not recall_coverage or len(axes) == 1
    precision_coverage = len(axes) == 1 and not recall_coverage
    x_metrics = ("coverage", "recall")[: len(axes)]
    for row, x_metric in enumerate(x_metrics):
        for column_index, (label, _species) in enumerate(data.groups):
            panel_index = column_index + 3
            ax = axes[row][panel_index]
            if recall_coverage:
                _draw_recall_coverage_panel(ax, data.regime_curves[label], data.totals[column_index])
            else:
                curves._draw_precision_cell(ax, data.regime_curves[label], x_metric)
                if precision_coverage:
                    models = curves.ordered_models(data.regime_curves[label])
                    for model, line in zip(models, ax.lines, strict=True):
                        line.set_gid(f"precision-coverage-{model}")
                    band_models = [
                        model
                        for model in models
                        if curves._origin_anchored_band(data.regime_curves[label][model], "coverage") is not None
                    ]
                    for model, band in zip(band_models, ax.collections, strict=True):
                        band.set_gid(f"precision-coverage-band-{model}")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.grid(alpha=0.2)
            ax.set_xlabel(
                "Coverage (retained / N)"
                if precision_coverage
                else curves._label("coverage" if x_metric == "coverage" else "pep_recall"),
                labelpad=CURVE_X_LABEL_PAD_PT,
                fontsize=X_AXIS_LABEL_SIZE_PT,
            )
            if column_index == 0:
                ax.set_ylabel(
                    "Precision (matched / retained)"
                    if precision_coverage
                    else "Recall (matched / N)"
                    if recall_coverage
                    else curves._label("pep_precision"),
                    labelpad=Y_LABEL_PAD_PT,
                )
            else:
                ax.tick_params(axis="y", labelleft=False, pad=0)
                ax.set_xticklabels(["", "50%", "100%"])
            if row == 0:
                _draw_benchmark_header(
                    ax,
                    data.columns[column_index],
                    data.totals[column_index],
                    panel_index,
                )


def _benchmark_legend_handles(models: Sequence[str]) -> list[Line2D]:
    handles = model_legend_handles(models, markers=True)
    if len(handles) > 2 * LEGEND_COLUMNS:
        raise ValueError(f"{len(handles)} models exceed the two-row legend capacity")
    for handle in handles:
        handle.set_markersize(PERFORMANCE_MARKER_SIZE_PT)
    for model, handle in zip(models, handles, strict=True):
        handle.set_label(_model_legend_label(model))
    return handles


def _draw_model_legend(fig: Figure, models: Sequence[str]) -> Legend:
    handles = _benchmark_legend_handles(models)
    assert handles, "the benchmark legend requires at least one model"
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, LEGEND_BOTTOM_PAD_PT / (fig.get_figheight() * 72)),
        frameon=False,
        ncol=min(LEGEND_COLUMNS, len(handles)),
        fontsize=FIGURE_TEXT_SIZE_PT,
        borderaxespad=0,
        borderpad=0,
        columnspacing=0.5,
        handlelength=1.0,
        handletextpad=0.3,
        labelspacing=0,
    )
    for text in legend.get_texts():
        if text.get_text() == _model_legend_label("AlphaNovo"):
            text.set_fontweight("bold")
    return legend


def _draw_benchmark(  # noqa: PLR0913 - panel data and independent selection modes
    fig: Figure,
    axes: AxesGrid,
    data: BenchmarkData,
    selection_statistics: pd.DataFrame | None = None,
    *,
    sweep_statistics: pd.DataFrame | None = None,
    fdr_reference: float = 0.1,
) -> float:
    cell_width = _position_benchmark_axes(axes)
    if sweep_statistics is None:
        _draw_bar_group(axes, data, selection_statistics)
    else:
        assert selection_statistics is None
        _draw_pseudo_fdr_sweep(axes, data, sweep_statistics, fdr_reference)
    _draw_curve_group(axes, data, recall_coverage=sweep_statistics is not None)
    legend_models = bars._lookups(data.direct, data.table, DATASET, "pep_recall")[0]
    _draw_model_legend(fig, legend_models)
    titles = [text.get_text() for text in _benchmark_header_artists(fig, axes)[0]]
    expected_titles = [_benchmark_header(column, data.totals[index])[0] for index, column in enumerate(data.columns)]
    expected_titles *= 2
    if titles != expected_titles:
        raise AssertionError(f"benchmark headers are inconsistent: titles={titles}, expected={expected_titles}")
    return cell_width


def _hla_cell_layout(kind: str) -> tuple[tuple[float, ...], tuple[float, ...], float, float]:
    if kind == "hla1":
        return HLA1_CELL_WIDTHS_PT, HLA1_CELL_GAPS_PT, HLA1_LEFT_MARGIN_PT, HLA1_RIGHT_MARGIN_PT
    if kind == "hla2":
        return HLA2_CELL_WIDTHS_PT, HLA2_CELL_GAPS_PT, HLA2_LEFT_MARGIN_PT, HLA2_RIGHT_MARGIN_PT
    raise ValueError(f"unknown HLA row kind: {kind!r}")


def _hla_cell_lefts(kind: str) -> tuple[float, ...]:
    widths, gaps, left_margin, right_margin = _hla_cell_layout(kind)
    if len(widths) != HLA_PANEL_COLUMNS or len(gaps) != HLA_PANEL_COLUMNS - 1:
        raise AssertionError(f"{kind} cell layout has inconsistent dimensions")
    lefts = []
    x = left_margin
    for index, width in enumerate(widths):
        lefts.append(x)
        x += width
        if index < len(gaps):
            x += gaps[index]
    expected = PANEL_WIDTH_PT - right_margin
    if not np.isclose(x, expected):
        raise AssertionError(f"{kind} cells end at {x:.3f} pt, expected {expected:.3f} pt")
    return tuple(lefts)


def _add_hla_axes(fig: Figure, row_bottom: float, kind: str) -> HlaAxes:
    y = row_bottom + HLA_AXES_BOTTOM_PT
    widths, _gaps, _left_margin, _right_margin = _hla_cell_layout(kind)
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
    draw = hla1.draw_length_metric if data.kind == "hla1" else hla2._draw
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
        ax.set_title(title, pad=2.0)
        _style_hla_axis(ax)


def _remove_motif_overlay_text(ax: Axes, population_counts: Mapping[str, int | str | None]) -> None:
    for text in tuple(ax.texts):
        gid = text.get_gid()
        if gid in {"mirror-population-up", "mirror-population-down"} or (
            gid == "mirror-input-coverage" and population_counts.get("n_missing_input") == 0
        ):
            text.remove()


def _draw_motifs(fig: Figure, axes: HlaAxes, data: HlaRowData, row_bottom: float) -> None:
    if len(data.motifs) != MOTIFS_PER_CLASS:
        raise ValueError(f"{data.kind} requires {MOTIFS_PER_CLASS} motif panels, got {len(data.motifs)}")
    ylim = shared_mirror_ylim(
        ((motif.search, motif.prediction) for motif in data.motifs),
        isoleucine_as_leucine=True,
    )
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
            isoleucine_as_leucine=True,
            tick_fs=FIGURE_TEXT_SIZE_PT,
            label_fs=FIGURE_TEXT_SIZE_PT,
            population_counts=motif.population_counts,
        )
        _remove_motif_overlay_text(ax, motif.population_counts)
        ax.set_title(
            f"{motif.allele}    N={len(motif.search):,}",
            fontsize=FIGURE_TEXT_SIZE_PT,
            pad=0.5,
        )
        if index == 0:
            ax.set_ylabel("Bits")
        else:
            ax.tick_params(axis="y", labelleft=False)
        _style_hla_axis(ax)
    widths, gaps, _left_margin, _right_margin = _hla_cell_layout(data.kind)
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
        _model_abbreviations(tuple(str(model) for model in data.recovery.index)),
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
    ax.set_title(f"$N$ = {denominator:,} backbones", pad=0.5)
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
    bold_font: FontProperties,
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
            fontproperties=bold_font,
            fontweight=HLA_ROW_LABEL_WEIGHT,
        )
        text.set_gid(f"{HLA_ROW_LABEL_GID_PREFIX}{kind}")


def _gid_texts(fig: Figure) -> dict[str, Text]:
    texts: dict[str, Text] = {}
    for text in fig.texts:
        gid = text.get_gid()
        if gid is not None:
            texts[gid] = text
    return texts


def _draw_panel_letters(
    fig: Figure,
    benchmark_axes: AxesGrid,
    hla_rows: Sequence[HlaAxes],
    bold_font: FontProperties,
) -> None:
    assert len(benchmark_axes[0]) == PANEL_COLUMNS
    assert len(hla_rows) == len(HLA_KINDS)
    assert not any(gid.startswith(PANEL_LETTER_GID_PREFIX) for gid in _gid_texts(fig))
    width_pt = fig.get_figwidth() * 72
    group_offset_pt = benchmark_axes[0][0].get_position().x0 * width_pt - PANEL_LETTER_LEFT_PT
    anchors = (benchmark_axes[0][0], benchmark_axes[0][3], *(row.recovery for row in hla_rows))
    fig.canvas.draw()
    for letter, axis in zip("abcd", anchors, strict=True):
        left_pt = axis.get_position().x0 * width_pt - group_offset_pt if letter == "b" else PANEL_LETTER_LEFT_PT
        text = panel_letter(fig, left_pt, title_baseline_pt(axis), letter)
        text.set_fontproperties(bold_font)
        text.set_fontsize(plot_settings.panel_label["size"])
        text.set_gid(f"{PANEL_LETTER_GID_PREFIX}{letter}")


def _benchmark_header_groups(axes: AxesGrid) -> tuple[tuple[Axes, ...], ...]:
    return tuple((axis,) for axis in axes[0])


def _benchmark_header_texts(texts: Mapping[str, Text], gid_prefix: str, count: int) -> tuple[Text, ...]:
    try:
        return tuple(texts[f"{gid_prefix}{index}"] for index in range(count))
    except KeyError as error:
        raise AssertionError(f"benchmark header text is missing: {error.args[0]}") from error


def _benchmark_header_artists(
    fig: Figure,
    benchmark_axes: AxesGrid,
) -> tuple[tuple[Text, ...], tuple[Text, ...], tuple[Text, ...]]:
    texts = _gid_texts(fig)
    count = len(_benchmark_header_groups(benchmark_axes))
    titles = tuple(axis.title for axis in benchmark_axes[0])
    return (
        titles,
        _benchmark_header_texts(texts, BENCHMARK_SPECIES_GID_PREFIX, count),
        _benchmark_header_texts(texts, BENCHMARK_COUNT_GID_PREFIX, count),
    )


def _align_benchmark_headers(fig: Figure, benchmark_axes: AxesGrid) -> None:
    renderer = fig.canvas.get_renderer()
    titles, species, counts = _benchmark_header_artists(fig, benchmark_axes)
    point_per_pixel = 72.0 / fig.dpi
    title_height, species_height, count_height = (
        max(text.get_window_extent(renderer).height for text in group) * point_per_pixel
        for group in (titles, species, counts)
    )
    block_height = title_height + species_height + count_height + 2 * BENCHMARK_HEADER_GAP_PT
    height_pt = fig.get_figheight() * 72
    axes_top = benchmark_axes[0][0].get_position().y1 * height_pt
    available_height = height_pt - axes_top
    if block_height > available_height:
        raise AssertionError(f"benchmark headers need {block_height:.1f} pt in a {available_height:.1f} pt band")
    block_top = height_pt - (available_height - block_height) / 2
    species_top = block_top - title_height - BENCHMARK_HEADER_GAP_PT
    count_top = species_top - species_height - BENCHMARK_HEADER_GAP_PT
    for axes, title, species_text, count_text in zip(
        _benchmark_header_groups(benchmark_axes),
        titles,
        species,
        counts,
        strict=True,
    ):
        center_x = (min(axis.get_position().x0 for axis in axes) + max(axis.get_position().x1 for axis in axes)) / 2
        for axis in axes:
            axis._autotitlepos = False
        title.set_transform(fig.transFigure)
        title.set_position((center_x, block_top / height_pt))
        title.set_verticalalignment("top")
        species_text.set_position((center_x, species_top / height_pt))
        count_text.set_position((center_x, count_top / height_pt))


def _align_hla_titles(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    title_band_height = HLA_AXIS_TITLE_BAND_PT / (fig.get_figheight() * 72)
    for row_index, row in enumerate(hla_rows):
        axes = _hla_row_axes(row)
        axes_tops = [axis.get_position().y1 for axis in axes]
        if not np.allclose(axes_tops, axes_tops[0], atol=1e-12, rtol=0):
            raise AssertionError(f"HLA row {row_index} axes have different tops: {axes_tops}")
        title_top = axes_tops[0] + title_band_height
        for axis in axes:
            position = axis.get_position()
            axis._autotitlepos = False
            axis.title.set_transform(fig.transFigure)
            axis.title.set_position(((position.x0 + position.x1) / 2, title_top))
            axis.title.set_verticalalignment("top")


def _align_hla_xlabels(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    motif_labels = _gid_texts(fig)
    for kind, row in zip(HLA_KINDS, hla_rows, strict=True):
        label_bottom = row.recall.xaxis.label.get_window_extent(renderer).y0 / fig.bbox.height
        for ax in (row.recall, row.precision, row.recovery):
            set_axis_xlabel_bottom(fig, ax, label_bottom)
        set_text_bottom(fig, motif_labels[_motif_xlabel_gid(kind)], label_bottom)


def _align_bar_model_labels(fig: Figure, benchmark_axes: AxesGrid) -> None:
    renderer = fig.canvas.get_renderer()
    clearance = BAR_MODEL_LABEL_PAD_PT * fig.dpi / 72.0
    for row_index, row in enumerate(benchmark_axes):
        for column_index, axis in enumerate(row[:3]):
            labels = axis.get_xticklabels()
            if not labels:
                raise AssertionError(f"bar row {row_index}, column {column_index} has no model labels")
            for label in labels:
                label.set_horizontalalignment("left")
            boxes = [label.get_window_extent(renderer) for label in labels]
            target_bottom = axis.get_window_extent(renderer).y0 - clearance - max(box.height for box in boxes)
            for label, box in zip(labels, boxes, strict=True):
                x, y = label.get_position()
                transform = label.get_transform()
                display_x, display_y = transform.transform((x, y))
                aligned_y = transform.inverted().transform((display_x, display_y + target_bottom - box.y0))[1]
                label.set_y(aligned_y)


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


def _hla_aligned_xlabels(row: HlaAxes, motif_label: Text) -> tuple[Text, ...]:
    return (
        row.recall.xaxis.label,
        row.precision.xaxis.label,
        motif_label,
        row.recovery.xaxis.label,
    )


def _validate_hla_xlabels(fig: Figure, kind: str, row: HlaAxes, motif_label: Text) -> None:
    renderer = fig.canvas.get_renderer()
    label_bottoms = [text.get_window_extent(renderer).y0 for text in _hla_aligned_xlabels(row, motif_label)]
    if max(label_bottoms) - min(label_bottoms) > 0.5:
        raise AssertionError(f"{kind} x-axis labels are misaligned: {label_bottoms}")


def _validate_bottom_legend_clearance(fig: Figure, row: HlaAxes, motif_label: Text) -> None:
    renderer = fig.canvas.get_renderer()
    assert len(fig.legends) == 1, "the composite requires one shared model legend"
    legend_box = fig.legends[0].get_window_extent(renderer)
    if abs((legend_box.x0 + legend_box.x1) / 2 - fig.bbox.width / 2) > 0.5:
        raise AssertionError("the shared model legend is not centered on the composite")
    legend_top = legend_box.y1
    label_bottom = min(text.get_window_extent(renderer).y0 for text in _hla_aligned_xlabels(row, motif_label))
    minimum_gap_pixels = LEGEND_LABEL_CLEARANCE_PT * fig.dpi / 72.0
    if label_bottom < legend_top + minimum_gap_pixels:
        raise AssertionError(
            f"bottom HLA labels require {LEGEND_LABEL_CLEARANCE_PT:g} pt above the legend: "
            f"labels={label_bottom:.1f}, legend={legend_top:.1f}"
        )


def _validate_hla_layout(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    renderer = fig.canvas.get_renderer()
    for row_index, row in enumerate(hla_rows):
        row_axes = _hla_row_axes(row)
        tight_boxes = [axis.get_tightbbox(renderer) for axis in row_axes]
        for cell_index, (left_box, right_box) in enumerate(pairwise(tight_boxes)):
            if left_box.x1 > right_box.x0 + 0.5:
                raise AssertionError(
                    f"HLA row {row_index} cells {cell_index}/{cell_index + 1} overlap: "
                    f"{left_box.x1:.1f} > {right_box.x0:.1f}"
                )
    motif_labels = {text.get_gid(): text for text in fig.texts if text.get_gid()}
    for kind, row in zip(HLA_KINDS, hla_rows, strict=True):
        label = motif_labels[_motif_xlabel_gid(kind)]
        label_box = label.get_window_extent(renderer)
        motif_span = Bbox.union([axis.get_window_extent(renderer) for axis in row.motifs])
        if "\n" in label.get_text() or label_box.x0 < motif_span.x0 - 0.5 or label_box.x1 > motif_span.x1 + 0.5:
            raise AssertionError(
                f"{kind} motif label does not fit its two-cell span: "
                f"text={label_box.width:.1f}px, span={motif_span.width:.1f}px, label={label.get_text()!r}"
            )
        _validate_hla_xlabels(fig, kind, row, label)
    _validate_bottom_legend_clearance(
        fig,
        hla_rows[-1],
        motif_labels[_motif_xlabel_gid(HLA_KINDS[-1])],
    )


def _validate_hla_row_labels(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    renderer = fig.canvas.get_renderer()
    expected = dict(zip(HLA_KINDS, HLA_ROW_LABELS, strict=True))
    labels = {
        text.get_gid().removeprefix(HLA_ROW_LABEL_GID_PREFIX): text
        for text in fig.texts
        if text.get_gid() and text.get_gid().startswith(HLA_ROW_LABEL_GID_PREFIX)
    }
    if set(labels) != set(expected):
        raise AssertionError(f"HLA row labels are incomplete: {sorted(labels)}")
    minimum_gap_pixels = HLA_ROW_LABEL_GAP_PT * fig.dpi / 72.0
    height_pt = fig.get_figheight() * 72
    canvas = fig.bbox
    for kind, row in zip(HLA_KINDS, hla_rows, strict=True):
        label = labels[kind]
        if label.get_text() != expected[kind]:
            raise AssertionError(f"{kind} row label is {label.get_text()!r}, expected {expected[kind]!r}")
        if label.get_fontweight() != HLA_ROW_LABEL_WEIGHT:
            raise AssertionError(f"{kind} row label has the wrong weight: {label.get_fontweight()}")
        label_box = label.get_window_extent(renderer)
        row_left = min(axis.get_tightbbox(renderer).x0 for axis in _hla_row_axes(row))
        if label_box.x1 + minimum_gap_pixels > row_left:
            raise AssertionError(f"{kind} label overlaps the row: label={label_box.extents}, row_left={row_left:.1f}")
        row_bottom = row.recall.get_position().y0 * height_pt - HLA_AXES_BOTTOM_PT
        expected_center = (row_bottom + HLA_ROW_HEIGHT_PT / 2) * fig.dpi / 72.0
        label_center = (label_box.y0 + label_box.y1) / 2
        if not np.isclose(label_center, expected_center, atol=0.5, rtol=0):
            raise AssertionError(
                f"{kind} label is not centered on its row: {label_center:.1f} != {expected_center:.1f}"
            )
        if label_box.x0 < canvas.x0 - 0.5 or label_box.y0 < canvas.y0 - 0.5 or label_box.y1 > canvas.y1 + 0.5:
            raise AssertionError(f"{kind} row label leaves the fixed canvas")


def _validate_panel_letters(fig: Figure) -> None:
    letters = [
        text
        for text in fig.texts
        if text.get_visible()
        and text.get_text().strip() in "abcdefghijklmnopqrstuvwxyz"
        and len(text.get_text().strip()) == 1
    ]
    assert [text.get_text() for text in letters] == list("abcd"), "expected panel letters a-d"
    for text in letters:
        assert text.get_gid() == f"{PANEL_LETTER_GID_PREFIX}{text.get_text()}"
        assert text.get_fontweight() == plot_settings.panel_label["weight"]


def _validate_model_labels(texts: Sequence[Text]) -> None:
    labels = {text.get_text() for text in texts}
    forbidden = {_model_legend_label("InstaNovo"), _model_legend_label("PiHelixNovo")}
    required = {_model_legend_label("InstaNovo+"), _model_legend_label("PiHelixNovo2")}
    found_forbidden = labels & forbidden
    missing_required = required - labels
    if found_forbidden or missing_required:
        raise AssertionError(f"model filtering mismatch: forbidden={found_forbidden}, missing={missing_required}")


def _annotation_texts(
    fig: Figure,
    benchmark_axes: AxesGrid,
    hla_rows: Sequence[HlaAxes],
) -> tuple[Text, ...]:
    annotations: list[Text] = []
    for row in benchmark_axes:
        for axis in row[:3]:
            annotations.extend(axis.texts)
    for row in hla_rows:
        for axis in (row.recall, row.precision, row.recovery):
            annotations.extend(axis.texts)
    return tuple({id(text): text for text in annotations}.values())


def _validate_harmonized_text_sizes(
    texts: Sequence[Text],
    annotations: Sequence[Text],
) -> None:
    annotation_ids = {id(text) for text in annotations}
    wrong_sizes = []
    for text in texts:
        gid = text.get_gid()
        if gid and gid.startswith(BENCHMARK_SPECIES_GID_PREFIX):
            expected = BENCHMARK_SPECIES_SIZE_PT
        elif gid and gid.startswith(PANEL_LETTER_GID_PREFIX):
            expected = plot_settings.panel_label["size"]
        elif id(text) in annotation_ids:
            expected = ANNOTATION_SIZE_PT
        else:
            expected = FIGURE_TEXT_SIZE_PT
        if not np.isclose(text.get_fontsize(), expected):
            wrong_sizes.append((text.get_text(), float(text.get_fontsize()), expected))
    if wrong_sizes:
        raise AssertionError(f"figure text uses the wrong point size: {wrong_sizes[:10]}")


def _validate_benchmark_headers(fig: Figure, benchmark_axes: AxesGrid) -> None:
    renderer = fig.canvas.get_renderer()
    titles, species, counts = _benchmark_header_artists(fig, benchmark_axes)
    groups = (("titles", titles), ("species", species), ("counts", counts))
    for name, texts in groups:
        top_edges = [text.get_window_extent(renderer).y1 for text in texts]
        if max(top_edges) - min(top_edges) > LABEL_ALIGNMENT_TOLERANCE_PX:
            raise AssertionError(f"benchmark {name} are not aligned: {top_edges}")
    for axes, title, species_text, count_text in zip(
        _benchmark_header_groups(benchmark_axes),
        titles,
        species,
        counts,
        strict=True,
    ):
        span = Bbox.union([axis.get_window_extent(renderer) for axis in axes])
        center_x = (span.x0 + span.x1) / 2
        text_centers = [
            sum(text.get_window_extent(renderer).intervalx) / 2 for text in (title, species_text, count_text)
        ]
        if not np.allclose(text_centers, center_x, atol=LABEL_ALIGNMENT_TOLERANCE_PX, rtol=0):
            raise AssertionError(f"benchmark header is not centered on its group: {text_centers}")
        title_box = title.get_window_extent(renderer)
        species_box = species_text.get_window_extent(renderer)
        count_box = count_text.get_window_extent(renderer)
        if species_box.y1 > title_box.y0 or count_box.y1 > species_box.y0:
            raise AssertionError("benchmark title, species, and count overlap")


def _validate_axis_title_sizes(fig: Figure, benchmark_axes: AxesGrid) -> None:
    benchmark_title_axes = {axis for row in benchmark_axes for axis in row}
    wrong_sizes = []
    for axis in fig.axes:
        if not axis.get_title():
            continue
        expected = BENCHMARK_COLUMN_TITLE_SIZE_PT if axis in benchmark_title_axes else HLA_TITLE_SIZE_PT
        if not np.isclose(axis.title.get_fontsize(), expected):
            wrong_sizes.append((axis.get_title(), float(axis.title.get_fontsize()), expected))
    if wrong_sizes:
        raise AssertionError(f"axis titles use the wrong point size: {wrong_sizes}")


def _validate_xaxis_label_sizes(fig: Figure) -> None:
    custom_label_gids = {_motif_xlabel_gid(kind) for kind in HLA_KINDS}
    labels = [axis.xaxis.label for axis in fig.axes if axis.xaxis.label.get_visible() and axis.xaxis.label.get_text()]
    labels.extend(text for text in fig.findobj(match=Text) if text.get_gid() in custom_label_gids)
    wrong_sizes = [
        (label.get_text(), float(label.get_fontsize()))
        for label in labels
        if not np.isclose(label.get_fontsize(), X_AXIS_LABEL_SIZE_PT)
    ]
    if wrong_sizes:
        raise AssertionError(f"x-axis labels must use {X_AXIS_LABEL_SIZE_PT} pt type: {wrong_sizes}")


def _validate_recovery_model_labels(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    renderer = fig.canvas.get_renderer()
    for kind, row in zip(HLA_KINDS, hla_rows, strict=True):
        labels = row.recovery.get_yticklabels()
        if not labels:
            raise AssertionError(f"{kind} search-recovery panel has no model labels")
        boxes = [label.get_window_extent(renderer) for label in labels]
        wrong_anchors = [
            label.get_horizontalalignment() for label in labels if label.get_horizontalalignment() != "left"
        ]
        if wrong_anchors:
            raise AssertionError(f"{kind} recovery model labels are not left-anchored: {wrong_anchors}")
        left_edges = [box.x0 for box in boxes]
        if max(left_edges) - min(left_edges) > LABEL_ALIGNMENT_TOLERANCE_PX:
            raise AssertionError(f"{kind} recovery model labels are not left-aligned: {left_edges}")
        axis_left = row.recovery.get_window_extent(renderer).x0
        if max(box.x1 for box in boxes) > axis_left + LABEL_ALIGNMENT_TOLERANCE_PX:
            raise AssertionError(f"{kind} recovery model labels overlap the plot")


def _validate_bar_label_anchoring(
    panel: str,
    labels: Sequence[Text],
    boxes: Sequence[Bbox],
    expected_top: float,
) -> None:
    wrong_anchors = [label.get_horizontalalignment() for label in labels if label.get_horizontalalignment() != "left"]
    if wrong_anchors:
        raise AssertionError(f"{panel} model labels are not left-anchored: {wrong_anchors}")
    label_bottoms = [box.y0 for box in boxes]
    if max(label_bottoms) - min(label_bottoms) > LABEL_ALIGNMENT_TOLERANCE_PX:
        raise AssertionError(f"{panel} model labels are not bottom-aligned: {label_bottoms}")
    label_top = max(box.y1 for box in boxes)
    if not np.isclose(label_top, expected_top, atol=LABEL_ALIGNMENT_TOLERANCE_PX, rtol=0):
        raise AssertionError(
            f"{panel} model labels have the wrong axis clearance: {label_top:.1f} != {expected_top:.1f}"
        )


def _validate_bar_model_labels(fig: Figure, benchmark_axes: AxesGrid) -> None:
    renderer = fig.canvas.get_renderer()
    labels_by_row: list[tuple[str, ...]] = []
    for row_index, row in enumerate(benchmark_axes):
        labels_by_axis: list[tuple[str, ...]] = []
        for column_index, axis in enumerate(row[:3]):
            panel = f"bar row {row_index}, column {column_index}"
            labels = axis.get_xticklabels()
            label_text = tuple(label.get_text() for label in labels)
            if not label_text:
                raise AssertionError(f"{panel} has no model labels")
            tick_locations = axis.get_xticks()
            if len(labels) != len(tick_locations):
                raise AssertionError(f"{panel} has {len(labels)} labels for {len(tick_locations)} ticks")
            visible_tick_marks = any(
                line.get_visible() for tick in axis.xaxis.get_major_ticks() for line in (tick.tick1line, tick.tick2line)
            )
            if visible_tick_marks:
                raise AssertionError(f"{panel} still shows x-axis tick marks")
            tick_centers = axis.transData.transform(np.column_stack((tick_locations, np.zeros_like(tick_locations))))[
                :, 0
            ]
            label_boxes = [label.get_window_extent(renderer) for label in labels]
            label_centers = np.fromiter(
                ((box.x0 + box.x1) / 2 for box in label_boxes),
                dtype=np.float64,
                count=len(labels),
            )
            maximum_offset = float(np.max(np.abs(label_centers - tick_centers)))
            if maximum_offset > LABEL_ALIGNMENT_TOLERANCE_PX:
                raise AssertionError(f"{panel} model labels are offset by {maximum_offset:.2f} px")
            _validate_bar_label_anchoring(
                panel,
                labels,
                label_boxes,
                axis.get_window_extent(renderer).y0 - BAR_MODEL_LABEL_PAD_PT * fig.dpi / 72.0,
            )
            bar_centers = np.fromiter(
                (patch.get_x() + patch.get_width() / 2 for patch in axis.patches),
                dtype=np.float64,
                count=len(axis.patches),
            )
            if not all(np.any(np.isclose(center, tick_locations, atol=1e-12, rtol=0)) for center in bar_centers):
                raise AssertionError(f"{panel} bars are not centered on model ticks")
            labels_by_axis.append(label_text)
        if any(labels != labels_by_axis[0] for labels in labels_by_axis[1:]):
            raise AssertionError(f"bar row {row_index} uses inconsistent model labels")
        labels_by_row.append(labels_by_axis[0])
    if any(labels != labels_by_row[0] for labels in labels_by_row[1:]):
        raise AssertionError("upper and lower bar rows use different model labels")


def _validate_axis_row_layout(
    fig: Figure,
    name: str,
    row: Sequence[Axes],
    expected_x: np.ndarray,
) -> None:
    actual_x = np.array([[axis.get_position().x0, axis.get_position().x1] for axis in row])
    if not np.allclose(actual_x, expected_x, atol=1e-12, rtol=0):
        raise AssertionError(f"{name} axes do not match their row layout: {actual_x.tolist()}")
    y_bounds = np.array([[axis.get_position().y0, axis.get_position().y1] for axis in row])
    if not np.allclose(y_bounds, y_bounds[0], atol=1e-12, rtol=0):
        raise AssertionError(f"{name} axes are not aligned on y: {y_bounds.tolist()}")
    renderer = fig.canvas.get_renderer()
    tight_boxes = sorted((axis.get_tightbbox(renderer) for axis in row), key=lambda box: box.x0)
    for column_index, (left_box, right_box) in enumerate(pairwise(tight_boxes)):
        if left_box.x1 > right_box.x0 + 0.5:
            raise AssertionError(
                f"{name} axes {column_index}/{column_index + 1} overlap: {left_box.x1:.1f} > {right_box.x0:.1f}"
            )


def _validate_grouped_axes_layout(
    fig: Figure,
    benchmark_axes: AxesGrid,
    hla_rows: Sequence[HlaAxes],
) -> None:
    expected_benchmark_x = (
        np.array([[left, left + _benchmark_cell_width()] for left in _benchmark_column_lefts()]) / PANEL_WIDTH_PT
    )
    for row_index, row in enumerate(benchmark_axes):
        _validate_axis_row_layout(fig, f"benchmark row {row_index}", row, expected_benchmark_x)

    for kind, hla_row in zip(HLA_KINDS, hla_rows, strict=True):
        widths, _gaps, _left_margin, _right_margin = _hla_cell_layout(kind)
        lefts = _hla_cell_lefts(kind)
        expected_x = np.array(
            [
                [left / PANEL_WIDTH_PT, (left + width) / PANEL_WIDTH_PT]
                for left, width in zip(lefts, widths, strict=True)
            ]
        )
        _validate_axis_row_layout(fig, kind, _hla_row_axes(hla_row), expected_x)


def _validate_hla_cell_dimensions(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    hla_plot_axes = [axis for row in hla_rows for axis in _hla_row_axes(row)]
    if len(hla_plot_axes) != len(hla_rows) * HLA_PANEL_COLUMNS:
        raise AssertionError(f"expected {len(hla_rows) * HLA_PANEL_COLUMNS} HLA axes, got {len(hla_plot_axes)}")
    points_to_pixels = fig.dpi / 72.0
    for kind, row in zip(HLA_KINDS, hla_rows, strict=True):
        widths, _gaps, _left_margin, _right_margin = _hla_cell_layout(kind)
        row_boxes = np.array(
            [[axis.get_window_extent().width, axis.get_window_extent().height] for axis in _hla_row_axes(row)]
        )
        expected_widths = np.asarray(widths) * points_to_pixels
        expected_height = HLA_AXES_HEIGHT_PT * points_to_pixels
        if not np.allclose(row_boxes[:, 0], expected_widths, atol=1e-6, rtol=0) or not np.allclose(
            row_boxes[:, 1], expected_height, atol=1e-6, rtol=0
        ):
            raise AssertionError(f"{kind} cells do not match their configured dimensions: {row_boxes.tolist()}")
    hla1_core_bounds = np.array(
        [[axis.get_window_extent().x0, axis.get_window_extent().x1] for axis in hla_rows[0].motifs]
    )
    flank_fraction = hla2_motifs.FLANK_RESIDUES / len(hla2_motifs.MOTIF_POSITION_LABELS)
    hla1_standard_bounds = np.array(
        [[axis.get_window_extent().x0, axis.get_window_extent().x1] for axis in _hla_row_axes(hla_rows[0])[:3]]
    )
    hla2_standard_bounds = np.array(
        [[axis.get_window_extent().x0, axis.get_window_extent().x1] for axis in _hla_row_axes(hla_rows[1])[:3]]
    )
    if not np.allclose(hla1_standard_bounds, hla2_standard_bounds, atol=1e-6, rtol=0):
        raise AssertionError(
            f"HLA recovery and length-performance panels are not aligned: "
            f"{hla1_standard_bounds.tolist()} != {hla2_standard_bounds.tolist()}"
        )
    hla2_core_bounds = np.array(
        [
            [
                axis.get_window_extent().x0 + axis.get_window_extent().width * flank_fraction,
                axis.get_window_extent().x1 - axis.get_window_extent().width * flank_fraction,
            ]
            for axis in hla_rows[1].motifs
        ]
    )
    if not np.allclose(hla1_core_bounds, hla2_core_bounds, atol=1e-6, rtol=0):
        raise AssertionError(
            f"HLA-I and HLA-II binding cores are not aligned: "
            f"{hla1_core_bounds.tolist()} != {hla2_core_bounds.tolist()}"
        )


def _validate_figure(
    fig: Figure,
    benchmark_axes: AxesGrid,
    hla_rows: Sequence[HlaAxes],
    benchmark_cell_width: float,
    *,
    count_curves: bool = False,
) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = np.array(
        [[axis.get_window_extent().width, axis.get_window_extent().height] for row in benchmark_axes for axis in row]
    )
    if not np.allclose(boxes, boxes[0], atol=1e-6, rtol=0) or not np.allclose(
        boxes[:, 0], boxes[:, 1], atol=1e-6, rtol=0
    ):
        raise AssertionError(f"benchmark cells are not identical squares: {boxes.tolist()}")
    _validate_hla_cell_dimensions(fig, hla_rows)
    _validate_grouped_axes_layout(fig, benchmark_axes, hla_rows)
    _validate_hla_layout(fig, hla_rows)
    _validate_hla_row_labels(fig, hla_rows)
    validate_stroke_widths(fig)
    validate_tick_label_sizes(fig, CELL_TICK_LABEL_SIZE_PT)
    _validate_axis_title_sizes(fig, benchmark_axes)
    _validate_benchmark_headers(fig, benchmark_axes)
    _validate_xaxis_label_sizes(fig)
    if not count_curves:
        _validate_bar_model_labels(fig, benchmark_axes)
    _validate_recovery_model_labels(fig, hla_rows)
    _validate_panel_letters(fig)
    texts = [
        text for text in fig.findobj(match=Text) if text.get_visible() and text.get_text() and text.get_text().strip()
    ]
    _validate_model_labels(texts)
    annotations = _annotation_texts(fig, benchmark_axes, hla_rows)
    _validate_harmonized_text_sizes(texts, annotations)
    canvas = fig.bbox
    check_artwork(fig)
    width_mm, height_mm = (value * 25.4 for value in fig.get_size_inches())
    if width_mm > PANEL_WIDTH_PT / 72 * 25.4 + 1e-6:
        raise AssertionError(f"figure is outside the manuscript envelope: {width_mm:.3f} x {height_mm:.3f} mm")
    content = Bbox.union(
        [axis.get_tightbbox(renderer) for axis in fig.axes]
        + [text.get_window_extent(renderer) for text in fig.texts if text.get_visible()]
        + [legend.get_window_extent(renderer) for legend in fig.legends]
    )
    coverage = content.width / canvas.width, content.height / canvas.height
    if min(coverage) < 0.92:
        raise AssertionError(f"ink bounds fill only {coverage[0]:.1%} x {coverage[1]:.1%} of the canvas")
    if not np.isclose(benchmark_cell_width, boxes[0, 0] * 72.0 / fig.dpi, atol=1e-6):
        raise AssertionError("benchmark cell width changed during rendering")


def _write_native_score_note(
    output_dir: Path, threshold: float, figure_data: Path, models_log_probability: Sequence[str]
) -> None:
    log_options = "".join(f"  --log-probability-model {shlex.quote(model)} \\\n" for model in models_log_probability)
    command = (
        f"BENCHMARK_SUITE_ROOT={shlex.quote(str(SOURCE_ROOT.resolve()))} "
        "uv run --no-sync python -m experiments.benchmark.compositing.render_benchmark \\\n"
        f"  --native-score-threshold {threshold:g} \\\n"
        f"{log_options}"
        f"  --figure-data {shlex.quote(str(figure_data.resolve()))} \\\n"
        f"  --output-dir {shlex.quote(str(output_dir.resolve()))}"
    )
    note = (
        "# Score-threshold composite\n\n"
        f"Retain nonempty predictions with finite scores strictly greater than {threshold:g} "
        "in the selected score space. "
        + (
            f"For {', '.join(models_log_probability)}, compare the saved natural log score against "
            f"ln({threshold:g}) = {np.log(threshold):.17g}, equivalent to exp(score) > {threshold:g}. "
            "The figure labels this conversion as exp. "
            if models_log_probability
            else ""
        )
        + "All other models use the native-score cutoff without normalization. "
        "Native score units differ across models; this threshold is an exploratory comparison. "
        "Exponentiating a log confidence does not establish calibration of peptide correctness. "
        "RNoVA retains its native summed Q-score cutoff, which has no defined probability conversion. "
        "statistics.csv records the selection threshold, score transform and effective native threshold per model.\n\n"
        "Upper bars show peptide mass precision: correct retained predictions divided by all retained predictions. "
        "Lower bars count retained benchmark entries, including repeated peptides, with no count intervals. "
        "C. velia and O. latipes are pooled before counting or calculating precision. "
        "A zero count has unavailable precision (N/A), recorded as an empty CSV value.\n\n"
        "Precision intervals use 5,000 paired reference-backbone bootstrap replicates, seed 42, "
        "and central 95% percentiles. Each replicate draws the full reference-backbone population "
        "with replacement; all models share the draws and all entries of a backbone share its weight, "
        "including across pooled species. Empty retained replicate populations are undefined. "
        "Following the existing convention, incomplete support, constant draws or fewer than two "
        "backbones yield unavailable intervals. See interval_status in statistics.csv.\n\n"
        "The model roster, reference populations, precision curves and HLA data come from the supplied "
        "composite cache. The copied plot data and precision replicates are in the isolated cache/ directory. "
        "Scored PSM inputs are the selected suite's psm/<model>_five_deleaked.csv tables.\n\n"
        "Run from the repository root:\n\n```bash\n" + command + "\n```\n"
    )
    (output_dir / "README.md").write_text(note)


def _copy_figure_data(source: Path, output_dir: Path) -> FigureData:
    payload = source.read_bytes()
    data = _deserialize_figure_data(payload)
    (output_dir / "cache").mkdir(exist_ok=True)
    (output_dir / "cache" / "base_figure_data.zip").write_bytes(payload)
    return data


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
    fdr_target: float,
    figure_data: Path,
    *,
    counts_only: bool = False,
    peptide_identities: Path | None = None,
) -> None:
    layout_option = "  --counts-only \\\n" if counts_only else ""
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
        f"{layout_option}"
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
        + (
            f"Benchmark bars count {count_description}. "
            "The three count panels precede the three precision-coverage curves, "
            "with a regime/species/reference-count heading above each panel. "
            "Coverage is retained predictions / all reference PSMs (N); precision is correct "
            "retained predictions / all retained predictions. Curves and their pointwise precision "
            "bands at fixed coverage reuse the saved threshold tables and coverage-conditioned bounds. "
            "The precision bars and precision-recall curves are omitted. "
            "The canvas is shorter by one benchmark row and its gap; remaining panels retain their authored size. "
            "Each HLA motif heading places the allele and N on one line, with no correlation coefficient; "
            "both HLA title bands are compact. HLA length-panel markers extend beyond axis borders "
            "without changing axis limits or panel dimensions. "
            "Panel letters a-d identify the count bars, precision-coverage curves, HLA-I and HLA-II. "
            "statistics.csv retains precision of the selected prefix: "
            "correct retained predictions / "
            if counts_only
            else f"Lower bars count {count_description}; upper bars "
            "show precision of the selected prefix: correct retained predictions / "
        )
        + "all retained predictions. The achieved empirical error fraction is (retained - correct) / retained. "
        "Selected precision equals cumulative precision at the chosen endpoint. If no nonempty prefix qualifies, "
        "report count zero and unavailable cutoff, precision and error fraction. "
        "No minimum identification count is imposed.\n\n"
        "Cutoff selection and evaluation use the same reference cohort. This exploratory pseudo-FDR "
        "analysis does not establish out-of-sample FDR control. Selected-prefix precision intervals in "
        "statistics.csv use 5,000 paired "
        "reference-backbone bootstrap replicates, seed 42, and central 95% percentiles, treating the selected "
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


def _write_pseudo_fdr_sweep_note(
    output_dir: Path,
    fdr_max: float,
    fdr_reference: float,
    figure_data: Path,
    peptide_identities: Path | None = None,
) -> None:
    identity_option = (
        f"  --peptide-identities {shlex.quote(str(peptide_identities.resolve()))} \\\n"
        if peptide_identities is not None
        else ""
    )
    count_description = "identified PSMs (one per retained benchmark entry), including repeated peptides"
    command = (
        f"BENCHMARK_SUITE_ROOT={shlex.quote(str(SOURCE_ROOT.resolve()))} "
        "uv run --no-sync python -m experiments.benchmark.compositing.render_benchmark \\\n"
        f"  --pseudo-fdr-sweep {fdr_max:g} --pseudo-fdr {fdr_reference:g} \\\n"
        f"{identity_option}"
        f"  --figure-data {shlex.quote(str(figure_data.resolve()))} \\\n"
        f"  --output-dir {shlex.quote(str(output_dir.resolve()))}"
    )
    note = (
        f"# Pseudo-FDR identification-count sweep: 0 to {100 * fdr_max:g}%\n\n"
        "For each model and benchmark, rank nonempty predictions with finite native scores from highest "
        "to lowest, pooling C. velia and O. latipes before calculation. At each pseudo-FDR target f, "
        "retain the largest complete tied-score prefix with cumulative peptide mass precision >= 1 - f. "
        "Retain every prediction through that cutoff, including earlier below-target dips. Count "
        f"{count_description}. No score transformation is needed.\n\n"
        "The left three panels show exact nondecreasing step curves at every target where the maximum "
        "retained count changes, with independent linear count scales. There is no threshold grid "
        "approximation, smoothing or interpolation. The precision comparison uses the same floating-point "
        "convention as the single-target analysis. Zero and the displayed maximum are included; zero "
        "pseudo-FDR can retain predictions if a perfect-precision prefix exists. "
        f"Dashed lines and model markers identify the {100 * fdr_reference:g}% reference target. "
        "The right three panels plot peptide mass recall against coverage from the saved threshold tables. "
        "Recall is correct retained predictions / all reference PSMs (N in each heading); coverage is "
        "retained predictions / the same N. These curves retain the saved threshold sampling and "
        "scored-prediction population. The origin is (0, 0). Existing pointwise confidence bands are "
        "transformed at fixed coverage: multiply the coverage-conditioned precision bounds by coverage. "
        "This preserves missing bounds and inherits the original interpolation and bootstrap support "
        "convention; it does not recompute a bootstrap in recall space. HLA panels reuse the supplied data. "
        "The compact canvas and panel dimensions are retained.\n\n"
        "statistics.csv records every plotted target and its retained count, correct count, achieved "
        "precision, empirical error fraction and inclusive native score cutoff. Precision is correct "
        "retained predictions / all retained predictions; the empirical error fraction is its complement. "
        "A target with no qualifying nonempty prefix has count zero and unavailable precision and cutoff. "
        "Counts have no confidence intervals. The isolated cache/ contains the reused composite data. "
        "Inputs are the selected suite's psm/<model>_five_deleaked.csv tables.\n\n"
        "Threshold selection and evaluation use the same reference cohort. This exploratory pseudo-FDR "
        "sweep does not establish out-of-sample error control.\n\n"
        + _unique_peptide_note(peptide_identities)
        + "Run from the repository root:\n\n```bash\n"
        + command
        + "\n```\n"
    )
    (output_dir / "README.md").write_text(note)


def _validate_threshold_options(
    threshold: float | None,
    models_log_probability: Sequence[str],
    figure_data: Path | None,
    *,
    refresh_data: bool,
    fdr_target: float | None,
) -> None:
    if figure_data is not None and refresh_data:
        raise typer.BadParameter("--figure-data and --refresh-data are mutually exclusive")
    if models_log_probability and threshold is None:
        raise typer.BadParameter("--log-probability-model requires --native-score-threshold")
    if threshold is not None and (not np.isfinite(threshold) or figure_data is None):
        raise typer.BadParameter("Native-score mode requires a finite threshold and --figure-data")
    if fdr_target is not None:
        if threshold is not None:
            raise typer.BadParameter("--pseudo-fdr and --native-score-threshold are mutually exclusive")
        if not np.isfinite(fdr_target) or not 0 <= fdr_target < 1 or figure_data is None:
            raise typer.BadParameter("Pseudo-FDR mode requires a finite target in [0, 1) and --figure-data")


def _save_composite(  # noqa: PLR0913 - artwork destination, data and selection settings
    data: FigureData,
    output: Path,
    selection_statistics: pd.DataFrame | None,
    sweep_statistics: pd.DataFrame | None,
    *,
    benchmark_rows: int,
    fdr_reference: float,
) -> tuple[float, float]:
    outputs = [output, output.with_suffix(".png")]
    height_pt = PAGE_HEIGHT_PT - (2 - benchmark_rows) * (_benchmark_cell_width() + BENCHMARK_ROW_GAP_PT)
    with _bold_manuscript_font(output) as bold_font:
        fig, axm = create_figure(
            nrows=benchmark_rows,
            ncols=PANEL_COLUMNS,
            figsize=(PANEL_WIDTH_PT / 72.0, height_pt / 72.0),
        )
        fig.set_layout_engine(None)
        benchmark_axes = [[axm.next() for _ in range(PANEL_COLUMNS)] for _ in range(benchmark_rows)]
        benchmark_cell_width = _draw_benchmark(
            fig,
            benchmark_axes,
            data.benchmark,
            selection_statistics,
            sweep_statistics=sweep_statistics,
            fdr_reference=fdr_reference,
        )
        with mpl.rc_context():
            apply_panel_style()
            hla_rows = (
                _draw_hla_row(fig, data.hla1, HLA1_BOTTOM_PT),
                _draw_hla_row(fig, data.hla2, HLA2_BOTTOM_PT),
            )
            _align_hla_titles(fig, hla_rows)
            _align_hla_xlabels(fig, hla_rows)
            _align_benchmark_headers(fig, benchmark_axes)
            _draw_hla_row_labels(fig, hla_rows, bold_font)
            normalize_tick_label_sizes(fig, CELL_TICK_LABEL_SIZE_PT)
            if sweep_statistics is None:
                _align_bar_model_labels(fig, benchmark_axes)
            _align_recovery_model_labels(fig, hla_rows)
            normalize_figure_strokes(fig)
            _draw_panel_letters(fig, benchmark_axes, hla_rows, bold_font)
            _validate_figure(
                fig, benchmark_axes, hla_rows, benchmark_cell_width, count_curves=sweep_statistics is not None
            )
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
    return height_pt, benchmark_cell_width


@app.command()
def main(  # noqa: PLR0913 - explicit independent CLI rendering and selection options
    *,
    refresh_data: bool = typer.Option(
        default=False,
        help="Rebuild the validated plot-data cache before rendering.",
    ),
    native_score_threshold: float | None = typer.Option(
        default=None, help="Replace benchmark bars with precision and entry counts above this native score."
    ),
    models_log_probability: list[str] | None = typer.Option(
        None,
        "--log-probability-model",
        help="Use log(threshold) for this model's saved natural log scores; repeatable.",
    ),
    pseudo_fdr: float | None = typer.Option(
        default=None,
        help="Largest scored prefix's error target, e.g. 0.1; reference marker in sweep mode (default: 0.1).",
    ),
    pseudo_fdr_sweep: float | None = typer.Option(
        default=None, help="Replace count bars with curves from zero to this pseudo-FDR maximum, e.g. 0.2."
    ),
    counts_only: bool = typer.Option(
        default=False, help="Show pseudo-FDR counts and precision-coverage curves in one benchmark row."
    ),
    peptide_identities: Path | None = typer.Option(
        default=None,
        exists=True,
        dir_okay=False,
        help="Record unique modified-peptide counts in the statistics CSV while plotting PSM counts.",
    ),
    figure_data: Path | None = typer.Option(
        default=None,
        exists=True,
        dir_okay=False,
        help="Reuse a saved composite plot-data ZIP; required when selecting predictions.",
    ),
    output_dir: Path | None = typer.Option(
        default=None,
        file_okay=False,
        help="Destination under outputs/benchmark; sweep mode defaults to pseudo_fdr_sweep.",
    ),
) -> None:
    """Render the validated species/HLA composite with its centered model legend.

    Parameters
    ----------
    refresh_data : bool, optional
        Recompute validated plot-ready data instead of reusing the pool-backed cache.
    native_score_threshold : float, optional
        Strict score cutoff for replacement precision and count bars.
    models_log_probability : list of str, optional
        Models for which the cutoff is in probability space and the saved scores
        are natural log probabilities. Other models retain native score units.
    pseudo_fdr : float, optional
        Maximum cumulative incorrect fraction at the selected native cutoff per
        model and benchmark. Include earlier below-target dips through the last
        qualifying endpoint, using the same reference labels as evaluation. In
        sweep mode this sets the marked reference target, defaulting to 0.1.
    pseudo_fdr_sweep : float, optional
        Maximum pseudo-FDR on the count-curve x axes. Plot exact count changes
        from zero through this target beside recall-versus-coverage curves in
        the compact single-row layout.
    counts_only : bool, optional
        Show count bars and precision-versus-coverage curves in one benchmark row,
        reducing the canvas height while retaining panel dimensions.
    peptide_identities : pathlib.Path, optional
        CSV with model, benchmark entry keys and canonical predicted_peptide_id.
        Identities distinguish modification forms and positions, treating I/L as
        equivalent. Record unique retained predicted peptides in the statistics;
        the figure shows PSM counts. Selection, precision and uncertainty are unchanged.
    figure_data : pathlib.Path, optional
        Existing composite ZIP whose populations and unchanged panels are reused.
    output_dir : pathlib.Path, optional
        Destination for artwork, statistics and an isolated copy of supplied data.
    """
    fdr_reference = 0.1 if pseudo_fdr is None else pseudo_fdr
    _validate_threshold_options(
        native_score_threshold,
        models_log_probability or (),
        figure_data,
        refresh_data=refresh_data,
        fdr_target=pseudo_fdr if pseudo_fdr_sweep is None else fdr_reference,
    )
    if pseudo_fdr_sweep is not None and (
        not np.isfinite(pseudo_fdr_sweep) or not 0 < pseudo_fdr_sweep <= 1 or fdr_reference > pseudo_fdr_sweep
    ):
        raise typer.BadParameter("--pseudo-fdr-sweep must be in (0, 1] and include the reference --pseudo-fdr target")
    if (counts_only or peptide_identities is not None) and pseudo_fdr is None and pseudo_fdr_sweep is None:
        raise typer.BadParameter("--counts-only and --peptide-identities require --pseudo-fdr or --pseudo-fdr-sweep")
    if output_dir is None:
        if pseudo_fdr_sweep is not None:
            output_dir = Path("outputs/benchmark/pseudo_fdr_sweep")
        elif native_score_threshold is not None or pseudo_fdr is not None:
            output_name = "pseudo_fdr" if pseudo_fdr is not None else "native_score_threshold"
            output_dir = Path("outputs/benchmark") / ("pseudo_fdr_counts" if counts_only else output_name)
    output = (output_dir or OUTPUT.parent) / OUTPUT.name
    output.parent.mkdir(parents=True, exist_ok=True)
    outputs = [output, output.with_suffix(".png")]
    if figure_data is None:
        data = _load_figure_data(refresh=refresh_data)
    else:
        data = _copy_figure_data(figure_data, output.parent)
    selection_statistics = (
        None
        if pseudo_fdr_sweep is not None or (native_score_threshold is None and pseudo_fdr is None)
        else _score_selection_statistics(
            data.benchmark,
            native_score_threshold,
            output.parent,
            models_log_probability=models_log_probability or (),
            fdr_target=pseudo_fdr,
            peptide_identities=peptide_identities,
        )
    )
    sweep_statistics = (
        None
        if pseudo_fdr_sweep is None
        else _pseudo_fdr_sweep_statistics(
            data.benchmark, pseudo_fdr_sweep, fdr_reference, output.parent, peptide_identities
        )
    )
    benchmark_rows = 1 if counts_only or pseudo_fdr_sweep is not None else 2
    height_pt, benchmark_cell_width = _save_composite(
        data,
        output,
        selection_statistics,
        sweep_statistics,
        benchmark_rows=benchmark_rows,
        fdr_reference=fdr_reference,
    )
    if native_score_threshold is not None:
        assert figure_data is not None
        _write_native_score_note(
            output.parent,
            native_score_threshold,
            output.parent / "cache" / "base_figure_data.zip",
            models_log_probability or (),
        )
    if pseudo_fdr_sweep is not None:
        _write_pseudo_fdr_sweep_note(
            output.parent,
            pseudo_fdr_sweep,
            fdr_reference,
            output.parent / "cache" / "base_figure_data.zip",
            peptide_identities,
        )
    elif pseudo_fdr is not None:
        _write_pseudo_fdr_note(
            output.parent,
            pseudo_fdr,
            output.parent / "cache" / "base_figure_data.zip",
            counts_only=counts_only,
            peptide_identities=peptide_identities,
        )
    print(f"{outputs[0].with_suffix('')}.{{pdf,png}}")
    print(f"page={PANEL_WIDTH_PT * 25.4 / 72.0:.3f}x{height_pt * 25.4 / 72.0:.3f} mm")
    print(f"all cells={benchmark_cell_width:.3f}x{benchmark_cell_width:.3f} pt")
    print(f"HLA-I motifs={', '.join(motif.allele for motif in data.hla1.motifs)}")
    print(f"HLA-II motifs={', '.join(motif.allele for motif in data.hla2.motifs)}")


if __name__ == "__main__":
    app()
