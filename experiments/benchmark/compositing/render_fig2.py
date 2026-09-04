"""Render the complete manuscript Figure 2 from benchmark and HLA evidence."""

import hashlib
import inspect
import io
import json
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any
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
from matplotlib.text import Text
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import Bbox

from alphanovo.utils.figures.bands import (
    normalize_figure_strokes,
    normalize_tick_label_sizes,
    validate_stroke_widths,
    validate_tick_label_sizes,
)
from alphanovo.utils.figures.defaults import (
    MAX_FIGURE_HEIGHT_MM,
    MIN_FONT_PT,
    plot_settings,
)
from alphanovo.utils.figures.figure import create_figure
from alphanovo.utils.figures.fonts import MANUSCRIPT_FONT_FAMILY
from alphanovo.utils.figures.layout import (
    add_axes_pt,
    draw_panel_label,
    set_axes_rect_pt,
    set_axis_xlabel_bottom,
    set_text_bottom,
)
from alphanovo.utils.mass_equivalent import MASS_TOL, build_swap_table
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.benchmark import bootstrap_metrics
from experiments.benchmark import gallery_figures as bars
from experiments.benchmark import publication_figures as curves
from experiments.benchmark.gallery_data import BootstrapEvidence, load_bootstrap_evidence
from experiments.benchmark.gallery_figures import POOLED_REGIME
from experiments.benchmark.plotting import (
    ATLAS_LEFT_PT,
    ATLAS_RIGHT_PT,
    ATLAS_XGAP_PT,
    DISPLAY_LABELS,
    MAIN_FIGURE_EXCLUDED_MODEL_KEYS,
    MODEL_ABBREVIATIONS,
    model_legend_handles,
)
from experiments.benchmark.pr_reporting import (
    PR_BAND_CACHE_ENV,
    PrBootstrapConfig,
    PrCurveSettings,
    load_complete_regime_pr_curves,
    load_mgf_spectrum_counts,
)
from experiments.benchmark.registry import load_datasets, load_models
from experiments.benchmark.report import (
    CFG,
    _exclude_bootstrap_metrics,
    build_table,
    load_digest_profile,
    reconcile_direct_intervals,
)
from experiments.benchmark.species_precision_curves import _five_species_groups, _strict_requirements
from experiments.benchmark.staging import temporary_sibling
from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_length_recall as hla1
from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_motif_mirror as hla1_motifs
from experiments.immunopeptidomics.hla_2 import make_pxd6939_hla2_motif_mirror as hla2_motifs
from experiments.immunopeptidomics.hla_2 import make_pxd6939_length_recall as hla2
from experiments.immunopeptidomics.shared.atomic_io import write_csv_atomic, write_text_atomic
from experiments.immunopeptidomics.shared.deleak import (
    BENCHMARKS,
    PXD006939_PER_RUN_FASTA_ROOT,
)
from experiments.immunopeptidomics.shared.deleak import (
    variant as hla_variant,
)
from experiments.immunopeptidomics.shared.logo import draw_mirror_logo, shared_mirror_ylim
from experiments.immunopeptidomics.shared.panel_style import MODEL_DISPLAY, apply_panel_style
from experiments.immunopeptidomics.shared.search_recovery import draw_recovery_counts

app = typer.Typer(add_completion=False, help=__doc__)

SOURCE_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628")
# Curves come from the canonical suite, not from variants/nopenalty_ptm_holdout. That variant existed
# only to get unpenalized curves while the confidence gate was still applied to the published
# metrics; the gate is gone, so the canonical bundle is already unpenalized -- and it is the one
# holding the joint bidirectional arm. The variant still holds the superseded checkpoint, so reading
# curves from it would plot one decoder's curves beside another decoder's bars.
CURVE_ROOT = SOURCE_ROOT
PR_BAND_CACHE = SOURCE_ROOT / "bootstrap/cache/pr_bands"
OUTPUT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark/fig2.pdf")
FIGURE_DATA_CACHE_ROOT = OUTPUT.parent / "cache"
FIGURE_DATA_CACHE_MANIFEST = FIGURE_DATA_CACHE_ROOT / "fig2_data.json"
FIGURE_DATA_CACHE_SCHEMA_VERSION = 2
SEARCH_CONFIRMATION_ROOT = Path(PXD006939_PER_RUN_FASTA_ROOT) / "search_confirmation"
DATASET = "five_deleaked"
NO_ENRICHMENT_TITLE = "Tryptic, no enrichment"
PANEL_COLUMNS = 6
PANEL_WIDTH_PT = 183.0 / 25.4 * 72.0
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
HLA_AXIS_TITLE_BAND_PT = 12.0
HLA_PANEL_LABEL_BAND_PT = 10.0
HLA_ROW_HEIGHT_PT = HLA_AXES_BOTTOM_PT + HLA_AXES_HEIGHT_PT + HLA_AXIS_TITLE_BAND_PT + HLA_PANEL_LABEL_BAND_PT
HLA_ROW_GAP_PT = 7.0
BENCHMARK_HLA_GAP_PT = 4.0
MOTIFS_PER_CLASS = 2
CELL_TICK_LABEL_SIZE_PT = FIGURE_TEXT_SIZE_PT
HLA_TITLE_SIZE_PT = FIGURE_TEXT_SIZE_PT
PERFORMANCE_MARKER_SIZE_PT = 3.0
LEGEND_COLUMNS = 5
LEGEND_WIDTH_FRACTION = 0.75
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
# fdr_recall is not plotted here, and its two producers disagree: `_reduce` in bootstrap_metrics has
# had corrections that `recall_at_fdr` in the metrics path never received, so the bootstrap point and
# the master table differ by 1.77x on AlphaNovo while every competitor sits near zero where any two
# definitions agree. Carrying it only fails reconciliation over a number the figure never draws.
EXCLUDED_BOOTSTRAP_METRICS = ("fdr_recall",)
BOOTSTRAP_CI_ATOL = np.finfo(np.float64).eps
BOOTSTRAP_CI_QUANTILES = (0.025, 0.975)
HLA_KINDS = ("hla1", "hla2")
COMPOSITE_GROUP_LABELS = tuple("abcdefgh")
COMPOSITE_GROUP_LABEL_GID_PREFIX = "composite-group-label-"
COMPOSITE_GROUP_LABEL_WEIGHT = "black"
COMPOSITE_GROUP_LABEL_TOP_PAD_PT = plot_settings.panel_label["size"]
COMPOSITE_GROUP_LABEL_LEFT_PT = 2.0
COMPOSITE_GROUP_LABEL_BEFORE_GROUP_PT = 20.0
COMPOSITE_MOTIF_LABEL_BEFORE_GROUP_PT = 16.0
COMPOSITE_RECOVERY_LABEL_BEFORE_GROUP_PT = 4.0
COMPOSITE_HLA_GROUP_LABEL_OFFSETS_PT = (
    COMPOSITE_RECOVERY_LABEL_BEFORE_GROUP_PT,
    0.0,
    COMPOSITE_MOTIF_LABEL_BEFORE_GROUP_PT,
)
MANUSCRIPT_BOLD_WEIGHT = 700


@contextmanager
def _bold_manuscript_font() -> Iterator[FontProperties]:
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
            temporary_font = temporary_sibling(OUTPUT.with_name("fig2-arimo-bold.ttf"), suffix=".ttf")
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


@dataclass(frozen=True)
class _RunRateSummary:
    mean: float
    standard_deviation_sample: float
    minimum: float
    q1: float
    median: float
    q3: float
    maximum: float


@dataclass(frozen=True)
class _RunEntryCounts:
    rawbase: str
    extended_fasta_entries: int
    identified_extended_fasta_entries: int

    @property
    def identification_rate(self) -> float:
        return self.identified_extended_fasta_entries / self.extended_fasta_entries


@dataclass(frozen=True)
class IdentificationCounts:
    standard_spectra: int
    augmented_traditional_spectra: int
    augmented_extended_spectra: int
    standard_sequences: int
    augmented_traditional_sequences: int
    augmented_extended_sequences: int
    per_run: tuple[_RunEntryCounts, ...]

    @property
    def augmented_spectra(self) -> int:
        return self.augmented_traditional_spectra + self.augmented_extended_spectra

    @property
    def augmented_sequences(self) -> int:
        return self.augmented_traditional_sequences + self.augmented_extended_sequences

    @property
    def extended_fasta_entries(self) -> int:
        return sum(run.extended_fasta_entries for run in self.per_run)

    @property
    def identified_extended_fasta_entries(self) -> int:
        return sum(run.identified_extended_fasta_entries for run in self.per_run)

    @property
    def runs(self) -> int:
        return len(self.per_run)

    @property
    def extended_fasta_identification_rate(self) -> float:
        return self.identified_extended_fasta_entries / self.extended_fasta_entries

    @property
    def extended_fasta_identification_rate_by_run(self) -> _RunRateSummary:
        rates = np.fromiter(
            (run.identification_rate for run in self.per_run),
            dtype=np.float64,
            count=len(self.per_run),
        )
        if rates.size == 0:
            raise ValueError("cannot summarize zero runs")
        quantiles = np.quantile(rates, (0.0, 0.25, 0.5, 0.75, 1.0))
        standard_deviation = float(rates.std(ddof=1)) if rates.size > 1 else 0.0
        return _RunRateSummary(
            mean=float(rates.mean()),
            standard_deviation_sample=standard_deviation,
            minimum=float(quantiles[0]),
            q1=float(quantiles[1]),
            median=float(quantiles[2]),
            q3=float(quantiles[3]),
            maximum=float(quantiles[4]),
        )


@dataclass(frozen=True)
class HlaRowData:
    kind: str
    counts: pd.Series
    metric_frames: dict[str, pd.DataFrame]
    recall_metric: str
    precision_metric: str
    recovery: pd.DataFrame
    identification_counts: IdentificationCounts
    motifs: tuple[MotifData, ...]
    open_groove: bool
    motif_xlabel: str


@dataclass(frozen=True)
class FigureData:
    benchmark: BenchmarkData
    identification_counts: dict[str, IdentificationCounts]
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
    return name.casefold() not in MAIN_FIGURE_EXCLUDED_MODEL_KEYS


def _filter_model_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if "model" not in frame:
        raise ValueError("benchmark table has no model column")
    return frame.loc[~frame["model"].str.casefold().isin(MAIN_FIGURE_EXCLUDED_MODEL_KEYS)]


def _validate_bootstrap_producers(*evidences: BootstrapEvidence) -> None:
    module_path = Path(bootstrap_metrics.__file__)
    expected_sha256 = hashlib.sha256(module_path.read_bytes()).hexdigest()
    prefixes = [Path(source_prefix) for evidence in evidences for source_prefix in evidence.provenance["source_prefix"]]
    if not prefixes:
        raise ValueError("benchmark bars have no bootstrap provenance")
    for prefix in prefixes:
        metadata = json.loads(prefix.with_suffix(".json").read_text())
        actual_sha256 = metadata.get("bootstrap_module_sha256")
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"{prefix} was produced by bootstrap module {actual_sha256}, not the current "
                f"spectrum-bootstrap producer {expected_sha256}"
            )


def _validate_bootstrap_quantiles(
    summary: pd.DataFrame,
    replicates: Mapping[tuple[str, str, str, str], np.ndarray],
    source_name: str,
) -> None:
    rows = summary.loc[summary["dataset"].eq(DATASET) & summary["metric"].isin(BENCHMARK_BAR_METRICS)]
    if rows.empty:
        raise ValueError(f"{source_name} has no benchmark-bar bootstrap rows")
    for dataset, species, model, metric, raw_point, raw_low, raw_high in rows[
        ["dataset", "species", "model", "metric", "point", "ci_low", "ci_high"]
    ].itertuples(index=False, name=None):
        point, low, high = float(raw_point), float(raw_low), float(raw_high)
        if not np.isfinite([point, low, high]).all():
            raise ValueError(f"{source_name} has a non-finite interval for {species}/{model}/{metric}")
        if not 0.0 <= low <= point <= high <= 1.0:
            raise ValueError(f"{source_name} has an invalid interval for {species}/{model}/{metric}")
        key = (str(dataset), str(species), str(model), str(metric))
        if key not in replicates:
            raise ValueError(f"{source_name} has no replicate array for {'/'.join(key)}")
        calculated = np.quantile(replicates[key], BOOTSTRAP_CI_QUANTILES, method="linear")
        reported = np.asarray([low, high])
        if not np.allclose(calculated, reported, rtol=0.0, atol=BOOTSTRAP_CI_ATOL):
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
    datasets = load_datasets(CFG / "datasets.yaml")
    models = {name: model for name, model in load_models(CFG / "models.yaml").items() if _keep_model(name)}
    counts = {DATASET: load_mgf_spectrum_counts(datasets[DATASET].mgf_dir)}
    digest = load_digest_profile(SOURCE_ROOT, DATASET, expected_mgf_dir=datasets[DATASET].mgf_dir)
    if digest is None:
        raise RuntimeError("five_deleaked digest profile is unavailable")
    species_order = list(counts[DATASET])
    groups = tuple(_five_species_groups(digest, species_order))
    columns = tuple(bars.regime_columns(digest, species_order))
    if len(groups) != 3 or len(columns) != 3:
        raise ValueError("the benchmark section requires exactly three digest regimes")
    requirements = _strict_requirements(counts, models, DATASET)
    regime_curves = load_complete_regime_pr_curves(
        CURVE_ROOT,
        DATASET,
        groups,
        requirements,
        settings=PrCurveSettings(n_points=400, bootstrap=PrBootstrapConfig(), workers=8),
    )
    totals = tuple(curves._validated_pr_total(label, regime_curves[label]) for label, _ in groups)
    if any(total is None for total in totals):
        raise ValueError("every regime curve must carry its spectrum denominator")
    direct_prefixes = tuple(
        SOURCE_ROOT / "bootstrap/results/spectrum" / DATASET / species / "bootstrap" for species in species_order
    )
    direct_evidence = _exclude_bootstrap_metrics(load_bootstrap_evidence(direct_prefixes), EXCLUDED_BOOTSTRAP_METRICS)
    pooled_evidence = _exclude_bootstrap_metrics(
        load_bootstrap_evidence((SOURCE_ROOT / "bootstrap/results/regime" / DATASET / POOLED_REGIME / "bootstrap",)),
        EXCLUDED_BOOTSTRAP_METRICS,
    )
    direct = _filter_model_rows(direct_evidence.direct)
    pooled = _filter_model_rows(pooled_evidence.direct)
    table = reconcile_direct_intervals(_filter_model_rows(build_table(SOURCE_ROOT)), direct)
    _validate_bootstrap_producers(direct_evidence, pooled_evidence)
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
    ranked = sorted(motifs, key=lambda motif: (-len(motif.search), motif.allele))
    return tuple(ranked[:MOTIFS_PER_CLASS])


def _mass_equivalence_replacements() -> dict[str, tuple[str, ...]]:
    replacements: dict[str, set[str]] = {}
    # build_swap_table maps one fragment to every equal-mass fragment, so each key carries a tuple of
    # targets rather than a single partner.
    for original, targets in build_swap_table().items():
        normalized_original = normalize_peptide_sequence(original)
        for target in targets:
            normalized_replacement = normalize_peptide_sequence(target)
            if normalized_original != normalized_replacement:
                replacements.setdefault(normalized_original, set()).add(normalized_replacement)
    asymmetric = [
        (original, replacement)
        for original, targets in replacements.items()
        for replacement in targets
        if original not in replacements.get(replacement, set())
    ]
    if asymmetric:
        raise AssertionError(f"mass-equivalence swaps are not symmetric: {asymmetric[:5]}")
    return {original: tuple(sorted(targets)) for original, targets in replacements.items()}


def _mass_equivalent_variants(
    sequence: str,
    replacements: Mapping[str, Sequence[str]],
) -> Iterator[str]:
    for position in range(len(sequence)):
        for fragment_length in (1, 2):
            end = position + fragment_length
            if end > len(sequence):
                continue
            fragment = sequence[position:end]
            for replacement in replacements.get(fragment, ()):
                yield sequence[:position] + replacement + sequence[end:]


def _mass_equivalence_components(
    sequences: set[str],
    replacements: Mapping[str, Sequence[str]],
) -> dict[str, int]:
    normalized = tuple(sorted({normalize_peptide_sequence(sequence) for sequence in sequences}))
    if not normalized:
        raise ValueError("cannot group an empty sequence set")

    sequence_index = {sequence: index for index, sequence in enumerate(normalized)}
    parents = list(range(len(normalized)))
    component_sizes = [1] * len(normalized)

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, sequence in enumerate(normalized):
        for variant in _mass_equivalent_variants(sequence, replacements):
            other_index = sequence_index.get(variant)
            if other_index is None or other_index <= index:
                continue
            left_root = root(index)
            right_root = root(other_index)
            if left_root == right_root:
                continue
            if component_sizes[left_root] < component_sizes[right_root]:
                left_root, right_root = right_root, left_root
            parents[right_root] = left_root
            component_sizes[left_root] += component_sizes[right_root]
    return {sequence: root(index) for sequence, index in sequence_index.items()}


def _primary_extension_record_ids(psm_table: pd.DataFrame) -> pd.Series:
    protein = psm_table["Protein"].fillna("").astype(str).str.split(n=1).str[0].fillna("")
    protein_id = psm_table["Protein ID"].fillna("").astype(str).str.split(n=1).str[0].fillna("")
    protein_is_extended = protein.str.contains("alphanovo_", regex=False)
    protein_id_is_extended = protein_id.str.contains("alphanovo_", regex=False)
    both_are_extended = protein_is_extended & protein_id_is_extended
    if not protein.loc[both_are_extended].equals(protein_id.loc[both_are_extended]):
        raise ValueError("primary AlphaNovo protein identifiers disagree")
    return protein.where(protein_is_extended, protein_id.where(protein_id_is_extended, ""))


def _load_augmented_psms(
    class_tasks: pd.DataFrame,
    class_summary: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], tuple[_RunEntryCounts, ...]]:
    expected = class_summary.set_index("rawbase")
    runs: dict[str, pd.DataFrame] = {}
    run_entry_counts: list[_RunEntryCounts] = []
    for task in class_tasks.itertuples(index=False):
        result_dir = Path(task.output_dir) / task.rawbase.replace("-", "_")
        psm_table = pd.read_csv(
            result_dir / "psm.tsv",
            sep="\t",
            usecols=["Peptide", "Protein", "Protein ID"],
        )
        expected_row = expected.loc[task.rawbase]
        if len(psm_table) != int(expected_row["psm_rows"]):
            raise ValueError(
                f"{task.rawbase} PSM rows disagree with the completed audit: "
                f"{len(psm_table)} != {int(expected_row['psm_rows'])}"
            )
        if psm_table["Peptide"].isna().any():
            raise ValueError(f"{task.rawbase} contains a PSM without a peptide sequence")
        extension_record_ids = _primary_extension_record_ids(psm_table)
        is_extended = extension_record_ids.ne("")
        expected_extended_psms = int(expected_row["synthetic_primary_psm_rows"])
        if int(is_extended.sum()) != expected_extended_psms:
            raise ValueError(
                f"{task.rawbase} extended-FASTA PSM count disagrees with the completed audit: "
                f"{int(is_extended.sum())} != {expected_extended_psms}"
            )
        identified_psm_peptides = (
            psm_table.loc[is_extended, "Peptide"].astype(str).map(normalize_peptide_sequence).nunique()
        )
        expected_identified_psm_peptides = int(expected_row["synthetic_primary_unique_peptides"])
        if identified_psm_peptides != expected_identified_psm_peptides:
            raise ValueError(
                f"{task.rawbase} extended-FASTA PSM peptide count disagrees with the completed audit: "
                f"{identified_psm_peptides} != {expected_identified_psm_peptides}"
            )
        hit_record_ids = extension_record_ids.loc[is_extended].drop_duplicates()
        record_pattern = r"a\|alphanovo_(\d+)\|alphanovo_\1"
        if not hit_record_ids.str.fullmatch(record_pattern).all():
            raise ValueError(f"{task.rawbase} contains a malformed AlphaNovo FASTA record identifier")
        record_indices = hit_record_ids.str.extract(r"alphanovo_(\d+)", expand=False).astype(int)
        if not record_indices.between(1, int(task.appended_records)).all():
            raise ValueError(f"{task.rawbase} identifies an AlphaNovo record outside its FASTA")
        run_entry_counts.append(
            _RunEntryCounts(
                rawbase=task.rawbase,
                extended_fasta_entries=int(task.appended_records),
                identified_extended_fasta_entries=len(hit_record_ids),
            )
        )
        runs[task.rawbase] = pd.DataFrame(
            {
                "sequence": psm_table["Peptide"].astype(str).to_numpy(),
                "is_extended": is_extended.to_numpy(),
            }
        )
    return runs, tuple(run_entry_counts)


def _sequence_class_ids(
    sequences: set[str],
    components: Mapping[str, int],
) -> set[int]:
    return {components[normalize_peptide_sequence(sequence)] for sequence in sequences}


def _load_class_identification_counts(
    kind: str,
    class_tasks: pd.DataFrame,
    class_summary: pd.DataFrame,
    audited_spectra: int,
    replacements: Mapping[str, Sequence[str]],
) -> IdentificationCounts:
    expected_runs = set(class_tasks["rawbase"])
    if set(class_summary["rawbase"]) != expected_runs:
        raise ValueError(f"{kind} search-summary runs do not match its task manifest")
    ground_truth, _, _ = hla_variant(f"{kind}_pxd6939", deleaked=False)
    shared_ground_truth = pd.read_parquet(
        ground_truth,
        columns=["rawbase", "scan", "peptide_unmod"],
        filters=[("rawbase", "in", sorted(expected_runs))],
    )
    missing_runs = expected_runs - set(shared_ground_truth["rawbase"])
    if missing_runs:
        raise ValueError(f"{kind} standard search lacks runs: {sorted(missing_runs)}")
    if shared_ground_truth.duplicated(["rawbase", "scan"]).any():
        raise ValueError(f"{kind} standard search has duplicate spectrum keys")
    if int(class_summary["psm_rows"].sum()) != audited_spectra:
        raise ValueError(f"{kind} augmented-search spectrum count disagrees with the completed audit")

    augmented_runs, per_run_entry_counts = _load_augmented_psms(class_tasks, class_summary)
    standard_sequences = set(shared_ground_truth["peptide_unmod"].dropna().astype(str))
    traditional_sequences: set[str] = set()
    extended_sequences: set[str] = set()
    traditional_spectra = 0
    extended_spectra = 0
    for frame in augmented_runs.values():
        is_extended = frame["is_extended"]
        traditional_sequences.update(frame.loc[~is_extended, "sequence"].astype(str))
        extended_sequences.update(frame.loc[is_extended, "sequence"].astype(str))
        traditional_spectra += int((~is_extended).sum())
        extended_spectra += int(is_extended.sum())
    if traditional_spectra + extended_spectra != audited_spectra:
        raise AssertionError(f"{kind} augmented FASTA provenance does not reconcile")

    components = _mass_equivalence_components(
        standard_sequences | traditional_sequences | extended_sequences,
        replacements,
    )
    standard_classes = _sequence_class_ids(standard_sequences, components)
    traditional_classes = _sequence_class_ids(traditional_sequences, components)
    extended_classes = _sequence_class_ids(extended_sequences, components)
    extended_only_classes = extended_classes - traditional_classes
    augmented_classes = traditional_classes | extended_classes
    if len(traditional_classes) + len(extended_only_classes) != len(augmented_classes):
        raise AssertionError(f"{kind} augmented sequence provenance does not reconcile")

    extended_fasta_entries = sum(run.extended_fasta_entries for run in per_run_entry_counts)
    identified_extended_fasta_entries = sum(run.identified_extended_fasta_entries for run in per_run_entry_counts)
    expected_extended_fasta_entries = int(class_tasks["appended_records"].sum())
    if extended_fasta_entries != expected_extended_fasta_entries:
        raise ValueError(
            f"{kind} extended entries disagree with the task manifest: "
            f"{extended_fasta_entries} != {expected_extended_fasta_entries}"
        )
    if not 0 < identified_extended_fasta_entries <= extended_fasta_entries:
        raise ValueError(
            f"{kind} identified extended entries are outside 1..{extended_fasta_entries}: "
            f"{identified_extended_fasta_entries}"
        )
    return IdentificationCounts(
        standard_spectra=len(shared_ground_truth),
        augmented_traditional_spectra=traditional_spectra,
        augmented_extended_spectra=extended_spectra,
        standard_sequences=len(standard_classes),
        augmented_traditional_sequences=len(traditional_classes),
        augmented_extended_sequences=len(extended_only_classes),
        per_run=per_run_entry_counts,
    )


def _load_identification_counts() -> dict[str, IdentificationCounts]:
    tasks = pd.read_csv(
        SEARCH_CONFIRMATION_ROOT / "tasks.tsv",
        sep="\t",
        usecols=["hla_class", "rawbase", "output_dir", "appended_records"],
    )
    summary = pd.read_csv(
        SEARCH_CONFIRMATION_ROOT / "results_summary.tsv",
        sep="\t",
        usecols=[
            "hla_class",
            "rawbase",
            "psm_rows",
            "synthetic_primary_psm_rows",
            "synthetic_primary_unique_peptides",
        ],
    )
    audit = json.loads((SEARCH_CONFIRMATION_ROOT / "results_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "complete":
        raise ValueError(f"search-confirmation audit is not complete: {audit.get('status')!r}")
    if tasks["rawbase"].duplicated().any() or summary["rawbase"].duplicated().any():
        raise ValueError("search-confirmation tasks and summaries must contain one row per raw file")

    replacements = _mass_equivalence_replacements()
    return {
        kind: _load_class_identification_counts(
            kind,
            tasks.loc[tasks["hla_class"].eq(kind)],
            summary.loc[summary["hla_class"].eq(kind)],
            int(audit["by_hla_class"][kind]["psm_rows"]),
            replacements,
        )
        for kind in HLA_KINDS
    }


def _load_hla1_data(identification_counts: IdentificationCounts) -> HlaRowData:
    gt, _, _ = hla_variant("hla1_pxd6939", deleaked=True)
    counts, recovery, metric_frames, _confidence_yield = hla1._load_scored_frames(gt, [8, 9, 10, 11], deleaked=True)
    metric_frames = {key: frame for key, frame in metric_frames.items() if _keep_model(key)}
    recovery = recovery.loc[[key for key in recovery.index if _keep_model(key)]]
    lab, predictions, binders, genotypes = hla1_motifs.load_inputs(gt)
    available = sorted(set(binders["allele"]))
    if HLA1_NON_TRYPTIC_CONTRAST_ALLELE not in available:
        raise ValueError(f"{HLA1_NON_TRYPTIC_CONTRAST_ALLELE} is absent from the HLA-I binder table")
    b_alleles = [allele for allele in available if allele.startswith("B*")]
    b_allele = hla1_motifs.best_powered_allele(lab, binders, genotypes, b_alleles)
    motifs = tuple(
        MotifData(allele, *hla1_motifs.mirror_sequences(lab, predictions, binders, allele, genotypes))
        for allele in (HLA1_NON_TRYPTIC_CONTRAST_ALLELE, b_allele)
    )
    return HlaRowData(
        kind="hla1",
        counts=counts,
        metric_frames=metric_frames,
        recall_metric="recall",
        precision_metric="precision",
        recovery=recovery,
        identification_counts=identification_counts,
        motifs=motifs,
        open_groove=False,
        motif_xlabel="Peptide position",
    )


def _load_hla2_data(identification_counts: IdentificationCounts) -> HlaRowData:
    gt, eval_dir, _ = hla_variant("hla2_pxd6939", deleaked=True)
    keys = [key for key in hla2.panel_models(deleaked=True) if _keep_model(key)]
    metric_frames = {key: frame for key in keys if (frame := hla2._load(key, eval_dir)) is not None}
    if not metric_frames:
        raise FileNotFoundError(f"no eval_*_per_length.csv under {eval_dir}")
    counts = pd.concat(metric_frames.values()).groupby("len_bin", observed=True)["n_labeled"].max()
    recovery, _confidence_yield = hla2._load_scored_frames(gt, list(metric_frames))
    motifs = _most_common_motifs(
        tuple(
            MotifData(allele, search, prediction)
            for allele, (search, prediction) in hla2_motifs.top_allele_mirrors(gt).items()
        )
    )
    return HlaRowData(
        kind="hla2",
        counts=counts,
        metric_frames=metric_frames,
        recall_metric="peptide_exact_recall",
        precision_metric="peptide_precision",
        recovery=recovery,
        identification_counts=identification_counts,
        motifs=motifs,
        open_groove=True,
        motif_xlabel="Position relative to predicted binding core",
    )


def _add_matching_files(paths: set[Path], directory: Path, pattern: str) -> None:
    if directory.is_dir():
        paths.update(path for path in directory.glob(pattern) if path.is_file())


def _figure_data_source_paths() -> tuple[Path, ...]:
    paths = {
        CFG / "datasets.yaml",
        CFG / "models.yaml",
        SOURCE_ROOT / "master_table.csv",
        SOURCE_ROOT / "coverage.csv",
        SOURCE_ROOT / "manifests" / DATASET / "metadata.json",
        Path("docs") / f"digest_profile_{DATASET}.csv",
        Path("docs") / f"digest_profile_{DATASET}.metadata.json",
        Path(PXD006939_PER_RUN_FASTA_ROOT) / "audit.json",
        Path(PXD006939_PER_RUN_FASTA_ROOT) / "manifest.tsv",
        SEARCH_CONFIRMATION_ROOT / "tasks.tsv",
        SEARCH_CONFIRMATION_ROOT / "results_summary.tsv",
        SEARCH_CONFIRMATION_ROOT / "results_audit.json",
        Path(hla1_motifs.GT_ALLELE_BINDERS),
        Path(hla2_motifs.CORES),
    }
    datasets = load_datasets(CFG / "datasets.yaml")
    models = load_models(CFG / "models.yaml")
    _add_matching_files(paths, Path(datasets[DATASET].mgf_dir), "*.mgf")
    for model in models:
        if not _keep_model(model):
            continue
        paths.add(SOURCE_ROOT / "psm" / f"{model}_{DATASET}.csv")
        paths.add(SOURCE_ROOT / "psm" / f"{model}_{DATASET}.status.json")
    _add_matching_files(
        paths,
        SOURCE_ROOT / "bootstrap" / "results" / "spectrum" / DATASET,
        "*/bootstrap.*",
    )
    _add_matching_files(
        paths,
        SOURCE_ROOT / "bootstrap" / "results" / "regime" / DATASET,
        "*/bootstrap.*",
    )

    for key in ("hla1_pxd6939", "hla2_pxd6939"):
        benchmark = BENCHMARKS[key]
        paths.update((Path(benchmark.gt), Path(benchmark.gt_deleaked)))
        for eval_dir in (Path(benchmark.eval_dir), Path(benchmark.eval_dir_deleaked)):
            _add_matching_files(paths, eval_dir, "eval_*.csv")
            _add_matching_files(paths, eval_dir, "eval_*.json")
        for prediction_dir in benchmark.pred_dirs.values():
            _add_matching_files(paths, Path(prediction_dir), "*_predictions.csv")

    fasta_root = Path(PXD006939_PER_RUN_FASTA_ROOT)
    summaries = sorted((fasta_root / "summary").glob("*/*.json"))
    paths.update(summaries)
    for summary in summaries:
        payload = json.loads(summary.read_text(encoding="utf-8"))
        output = payload.get("output")
        if isinstance(output, dict) and isinstance(output.get("path"), str):
            paths.add(Path(output["path"]))

    tasks = pd.read_csv(
        SEARCH_CONFIRMATION_ROOT / "tasks.tsv",
        sep="\t",
        usecols=["rawbase", "output_dir"],
    )
    paths.update(
        Path(task.output_dir) / task.rawbase.replace("-", "_") / "psm.tsv" for task in tasks.itertuples(index=False)
    )
    return tuple(sorted(path.resolve() for path in paths if path.exists()))


def _figure_data_source_sha256(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        file_stat = path.stat()
        digest.update(os.fsencode(path))
        digest.update(f"\0{file_stat.st_size}:{file_stat.st_mtime_ns}\0".encode())
    return digest.hexdigest()


def _figure_data_producer_sha256() -> str:
    digest = hashlib.sha256()
    digest.update(
        repr(
            (
                FIGURE_DATA_CACHE_SCHEMA_VERSION,
                SOURCE_ROOT,
                CURVE_ROOT,
                SEARCH_CONFIRMATION_ROOT,
                DATASET,
                HLA1_NON_TRYPTIC_CONTRAST_ALLELE,
                BENCHMARK_BAR_METRICS,
                EXCLUDED_BOOTSTRAP_METRICS,
            )
        ).encode()
    )
    local_producers = (
        BenchmarkData,
        MotifData,
        _RunEntryCounts,
        IdentificationCounts,
        HlaRowData,
        FigureData,
        _keep_model,
        _filter_model_rows,
        _validate_bootstrap_producers,
        _validate_bootstrap_quantiles,
        _expected_bootstrap_keys,
        _bar_bootstrap_keys,
        _validate_bootstrap_coverage,
        _bootstrap_replicate_count,
        _load_benchmark_data,
        _most_common_motifs,
        _mass_equivalence_replacements,
        _mass_equivalent_variants,
        _mass_equivalence_components,
        _primary_extension_record_ids,
        _load_augmented_psms,
        _sequence_class_ids,
        _load_class_identification_counts,
        _load_identification_counts,
        _load_hla1_data,
        _load_hla2_data,
        _figure_data_source_paths,
        _figure_data_source_sha256,
        _pack_identification_counts,
        _unpack_identification_counts,
        _store_cache_frame,
        _pack_hla_row,
        _unpack_hla_row,
        _pack_figure_data,
        _unpack_figure_data,
        _json_default,
        _serialize_figure_data,
        _deserialize_figure_data,
    )
    for producer in local_producers:
        digest.update(inspect.getsource(producer).encode())

    dependency_producers = (
        bars.regime_of,
        bars.regime_columns,
        curves._validated_pr_total,
        hla1.panel_models,
        hla1._load_scored_frames,
        hla1.models_with_eval,
        hla1_motifs.allele_mask,
        hla1_motifs.sample_alleles,
        hla1_motifs.load_inputs,
        hla1_motifs.best_powered_allele,
        hla1_motifs.mirror_sequences,
        hla2.panel_models,
        hla2._load,
        hla2._load_scored_frames,
        hla2_motifs._build_core_lookups,
        hla2_motifs._aligned_core_window,
        hla2_motifs._sample_alleles,
        hla2_motifs.mirror_sequences,
        hla2_motifs.load_inputs,
        hla2_motifs.top_powered_alleles,
        hla2_motifs.top_allele_mirrors,
        _five_species_groups,
        _strict_requirements,
    )
    for producer in dependency_producers:
        digest.update(inspect.getsource(producer).encode())
    dependency_values = (
        hla1.HLA1_LENGTH_RANGE,
        tuple(hla1.MODEL_PRED_DIRS.items()),
        hla1.PXD006939_PER_RUN_FASTA_ROOT,
        tuple(hla2.LEN_ORDER),
        hla2.PXD006939_PER_RUN_FASTA_ROOT,
        hla2_motifs.GT_SET,
        hla2_motifs.DENOVO,
        hla2_motifs.BINDER_RANK,
        hla2_motifs.TOP_ALLELE_COUNT,
        hla2_motifs.BINDING_CORE_LENGTH,
        hla2_motifs.FLANK_RESIDUES,
        hla2_motifs.ALIGNMENT_GAP,
        hla2_motifs.PRED_DIR,
        hla2_motifs.CORES,
    )
    digest.update(repr(dependency_values).encode())

    dependency_objects = (
        bootstrap_metrics,
        load_bootstrap_evidence,
        load_complete_regime_pr_curves,
        load_mgf_spectrum_counts,
        load_datasets,
        load_models,
        _exclude_bootstrap_metrics,
        build_table,
        load_digest_profile,
        reconcile_direct_intervals,
        build_swap_table,
        normalize_peptide_sequence,
        hla_variant,
        hla1.ds,
        hla1.load_fasta_additions,
    )
    modules = {obj if inspect.ismodule(obj) else inspect.getmodule(obj) for obj in dependency_objects}
    module_paths = {
        Path(module.__file__).resolve() for module in modules if module is not None and module.__file__ is not None
    }
    for path in sorted(module_paths):
        digest.update(os.fsencode(path))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _pack_identification_counts(counts: IdentificationCounts) -> dict[str, Any]:
    return {
        "standard_spectra": counts.standard_spectra,
        "augmented_traditional_spectra": counts.augmented_traditional_spectra,
        "augmented_extended_spectra": counts.augmented_extended_spectra,
        "standard_sequences": counts.standard_sequences,
        "augmented_traditional_sequences": counts.augmented_traditional_sequences,
        "augmented_extended_sequences": counts.augmented_extended_sequences,
        "per_run": [
            (run.rawbase, run.extended_fasta_entries, run.identified_extended_fasta_entries) for run in counts.per_run
        ],
    }


def _unpack_identification_counts(payload: Mapping[str, Any]) -> IdentificationCounts:
    return IdentificationCounts(
        standard_spectra=int(payload["standard_spectra"]),
        augmented_traditional_spectra=int(payload["augmented_traditional_spectra"]),
        augmented_extended_spectra=int(payload["augmented_extended_spectra"]),
        standard_sequences=int(payload["standard_sequences"]),
        augmented_traditional_sequences=int(payload["augmented_traditional_sequences"]),
        augmented_extended_sequences=int(payload["augmented_extended_sequences"]),
        per_run=tuple(
            _RunEntryCounts(str(rawbase), int(entries), int(identified))
            for rawbase, entries, identified in payload["per_run"]
        ),
    )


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
        "motifs": [(motif.allele, motif.search, motif.prediction) for motif in row.motifs],
        "open_groove": row.open_groove,
        "motif_xlabel": row.motif_xlabel,
    }


def _unpack_hla_row(
    payload: Mapping[str, Any],
    identification_counts: Mapping[str, IdentificationCounts],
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
        identification_counts=identification_counts[kind],
        motifs=tuple(
            MotifData(str(allele), list(search), list(prediction)) for allele, search, prediction in payload["motifs"]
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
        "identification_counts": {
            kind: _pack_identification_counts(counts) for kind, counts in data.identification_counts.items()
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
    identification_counts = {
        str(kind): _unpack_identification_counts(counts) for kind, counts in payload["identification_counts"].items()
    }
    return FigureData(
        benchmark=benchmark,
        identification_counts=identification_counts,
        hla1=_unpack_hla_row(payload["hla1"], identification_counts, frames),
        hla2=_unpack_hla_row(payload["hla2"], identification_counts, frames),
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


def _load_figure_data_cache(source_sha256: str, producer_sha256: str) -> FigureData:
    metadata = json.loads(FIGURE_DATA_CACHE_MANIFEST.read_text(encoding="utf-8"))
    if metadata["cache_schema_version"] != FIGURE_DATA_CACHE_SCHEMA_VERSION:
        raise ValueError("schema changed")
    if metadata["producer_sha256"] != producer_sha256:
        raise ValueError("data-preparation code changed")
    if metadata["source_sha256"] != source_sha256:
        raise ValueError("source evidence changed")
    payload_name = str(metadata["payload_file"])
    if Path(payload_name).name != payload_name or not payload_name.startswith("fig2_data_"):
        raise ValueError("invalid payload filename")
    payload = (FIGURE_DATA_CACHE_ROOT / payload_name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != metadata["payload_sha256"]:
        raise ValueError("payload digest mismatch")
    return _deserialize_figure_data(payload)


def _read_figure_data_cache(
    source_sha256: str,
    producer_sha256: str,
) -> FigureData | None:
    try:
        data = _load_figure_data_cache(source_sha256, producer_sha256)
    except FileNotFoundError:
        return None
    except (BadZipFile, KeyError, OSError, TypeError, ValueError) as error:
        print(f"figure data cache miss: {error}")
        return None
    print(f"figure data cache hit: {FIGURE_DATA_CACHE_MANIFEST}")
    return data


def _write_figure_data_cache(
    data: FigureData,
    source_sha256: str,
    producer_sha256: str,
    source_file_count: int,
) -> None:
    payload = _serialize_figure_data(data)
    payload_sha256 = hashlib.sha256(payload).hexdigest()
    payload_path = FIGURE_DATA_CACHE_ROOT / f"fig2_data_{payload_sha256}.zip"
    temporary = temporary_sibling(payload_path)
    try:
        temporary.write_bytes(payload)
        os.chmod(temporary, 0o664)
        temporary.replace(payload_path)
    finally:
        temporary.unlink(missing_ok=True)
    metadata = {
        "cache_schema_version": FIGURE_DATA_CACHE_SCHEMA_VERSION,
        "producer_sha256": producer_sha256,
        "source_sha256": source_sha256,
        "source_file_count": source_file_count,
        "payload_file": payload_path.name,
        "payload_sha256": payload_sha256,
    }
    write_text_atomic(json.dumps(metadata, indent=2, sort_keys=True) + "\n", FIGURE_DATA_CACHE_MANIFEST)
    for old_payload in FIGURE_DATA_CACHE_ROOT.glob("fig2_data_*.zip"):
        if old_payload != payload_path:
            old_payload.unlink()


def _build_figure_data() -> FigureData:
    benchmark = _load_benchmark_data()
    identification_counts = _load_identification_counts()
    return FigureData(
        benchmark=benchmark,
        identification_counts=identification_counts,
        hla1=_load_hla1_data(identification_counts["hla1"]),
        hla2=_load_hla2_data(identification_counts["hla2"]),
    )


def _load_figure_data(*, refresh: bool) -> FigureData:
    started = time.perf_counter()
    source_paths = _figure_data_source_paths()
    source_sha256 = _figure_data_source_sha256(source_paths)
    producer_sha256 = _figure_data_producer_sha256()
    if not refresh:
        cached = _read_figure_data_cache(source_sha256, producer_sha256)
        if cached is not None:
            print(f"figure data prepared in {time.perf_counter() - started:.2f} s")
            return cached

    data = _build_figure_data()
    final_source_paths = _figure_data_source_paths()
    final_source_sha256 = _figure_data_source_sha256(final_source_paths)
    if final_source_sha256 != source_sha256:
        raise RuntimeError("Figure 2 source evidence changed while its data cache was being built")
    _write_figure_data_cache(data, source_sha256, producer_sha256, len(source_paths))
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


def _position_benchmark_axes(axes: AxesGrid) -> float:
    cell_width = _benchmark_cell_width()
    left_x = [BENCHMARK_LEFT_PT + index * (cell_width + BENCHMARK_XGAP_PT) for index in range(3)]
    right_start = left_x[-1] + cell_width + GROUP_GAP_PT - RIGHT_TICK_CLEARANCE_PT
    right_x = [right_start + index * (cell_width + BENCHMARK_XGAP_PT) for index in range(3)]
    y_bottom = BENCHMARK_BOTTOM_PT + BENCHMARK_BOTTOM_MARGIN_PT
    y_top = y_bottom + cell_width + BENCHMARK_ROW_GAP_PT
    for row, y in enumerate((y_top, y_bottom)):
        for column, x in enumerate((*left_x, *right_x)):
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
    return head, species_text, f"$N$ = {total:,} spectra"


def _draw_benchmark_header(ax: Axes, column: RegimeColumn, total: int, header_index: int) -> None:
    title, species, count = _benchmark_header(column, total)
    ax.set_title(title, fontsize=BENCHMARK_COLUMN_TITLE_SIZE_PT)
    for content, size, gid_prefix in (
        (species, BENCHMARK_SPECIES_SIZE_PT, BENCHMARK_SPECIES_GID_PREFIX),
        (count, FIGURE_TEXT_SIZE_PT, BENCHMARK_COUNT_GID_PREFIX),
    ):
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


def _recovery_model_abbreviations(models: Sequence[str]) -> tuple[str, ...]:
    canonical_names = tuple(MODEL_DISPLAY[model].replace("π-", "Pi").replace(" ", "") for model in models)
    return _model_abbreviations(canonical_names)


def _model_legend_label(model: str) -> str:
    if model not in MODEL_ABBREVIATIONS:
        raise ValueError(f"model abbreviation is missing for {model!r}")
    return f"{MODEL_ABBREVIATIONS[model]}: {DISPLAY_LABELS.get(model, model)}"


def _draw_bar_group(axes: AxesGrid, data: BenchmarkData) -> None:
    for row, metric in enumerate(BENCHMARK_BAR_METRICS):
        models, statuses, intervals = bars._lookups(data.direct, data.table, DATASET, metric)
        abbreviations = _model_abbreviations(models)
        tick_positions = range(len(models))
        pooled_intervals = bars._intervals_from(data.pooled, DATASET, metric)
        for column_index, column in enumerate(data.columns):
            ax = axes[row][column_index]
            resolved, fallbacks = bars._regime_intervals(column, models, statuses, intervals, pooled_intervals)
            bars._regime_bar_panel(ax, models, resolved, fallbacks)
            for text in ax.texts:
                text.set_fontsize(ANNOTATION_SIZE_PT)
            column_key = bars.regime_column_key(column[1], is_species=column[2])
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
                ax.set_ylabel(bars._metric_panel_label(metric), labelpad=Y_LABEL_PAD_PT)
            else:
                ax.tick_params(axis="y", labelleft=False)


def _draw_curve_group(axes: AxesGrid, data: BenchmarkData) -> None:
    for row, x_metric in enumerate(("coverage", "recall")):
        for column_index, (label, _species) in enumerate(data.groups):
            panel_index = column_index + 3
            ax = axes[row][panel_index]
            curves._draw_precision_cell(ax, data.regime_curves[label], x_metric)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.grid(alpha=0.2)
            ax.set_xlabel(
                curves._label("coverage" if x_metric == "coverage" else "pep_recall"),
                labelpad=CURVE_X_LABEL_PAD_PT,
                fontsize=X_AXIS_LABEL_SIZE_PT,
            )
            if column_index == 0:
                ax.set_ylabel(curves._label("pep_precision"), labelpad=Y_LABEL_PAD_PT)
            else:
                ax.tick_params(axis="y", labelleft=False)
                ax.set_xticklabels(["", "50%", "100%"])
            if row == 0:
                _draw_benchmark_header(
                    ax,
                    data.columns[column_index],
                    data.totals[column_index],
                    panel_index,
                )


def _draw_benchmark(fig: Figure, axes: AxesGrid, data: BenchmarkData) -> float:
    cell_width = _position_benchmark_axes(axes)
    _draw_bar_group(axes, data)
    _draw_curve_group(axes, data)
    legend_models = bars._lookups(data.direct, data.table, DATASET, "pep_recall")[0]
    handles = model_legend_handles(legend_models)
    if len(handles) > 2 * LEGEND_COLUMNS:
        raise ValueError(f"{len(handles)} models exceed the two-row legend capacity")
    for handle in handles:
        handle.set_markersize(PERFORMANCE_MARKER_SIZE_PT)
    for model, handle in zip(legend_models, handles, strict=True):
        handle.set_label(_model_legend_label(model))
    legend_width = (PANEL_WIDTH_PT - ATLAS_LEFT_PT - ATLAS_RIGHT_PT) * LEGEND_WIDTH_FRACTION
    legend_left = ATLAS_LEFT_PT
    legend = fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(
            legend_left / PANEL_WIDTH_PT,
            LEGEND_BOTTOM_PAD_PT / PAGE_HEIGHT_PT,
            legend_width / PANEL_WIDTH_PT,
            LEGEND_HEIGHT_PT / PAGE_HEIGHT_PT,
        ),
        mode="expand",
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
    bar_titles = [axes[0][index].get_title() for index in range(3)]
    curve_titles = [axes[0][index].get_title() for index in range(3, 6)]
    expected_titles = [_benchmark_header(column, data.totals[index])[0] for index, column in enumerate(data.columns)]
    if (
        bar_titles != expected_titles
        or curve_titles != expected_titles
        or any(NO_ENRICHMENT_TITLE in title for title in bar_titles)
    ):
        raise AssertionError(
            f"benchmark headers are inconsistent: bars={bar_titles}, curves={curve_titles}, expected={expected_titles}"
        )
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
        (axes.recall, data.recall_metric, "Peptide recall", "Peptide recall"),
        (axes.precision, data.precision_metric, "Peptide precision", "Peptide precision"),
    ):
        draw(ax, data.metric_frames, metric, title, data.counts)
        for line in ax.lines:
            line.set_markersize(PERFORMANCE_MARKER_SIZE_PT)
        for text in ax.texts:
            text.set_fontsize(ANNOTATION_SIZE_PT)
        ax.set_xlabel("Peptide length (aa)")
        ax.set_ylabel(ylabel)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_title(title, pad=2.0)
        _style_hla_axis(ax)


def _draw_motifs(fig: Figure, axes: HlaAxes, data: HlaRowData, row_bottom: float) -> None:
    if len(data.motifs) != MOTIFS_PER_CLASS:
        raise ValueError(f"{data.kind} requires {MOTIFS_PER_CLASS} motif panels, got {len(data.motifs)}")
    ylim = shared_mirror_ylim(
        ((motif.search, motif.prediction) for motif in data.motifs),
        isoleucine_as_leucine=True,
    )
    for index, (ax, motif) in enumerate(zip(axes.motifs, data.motifs, strict=True)):
        stats = draw_mirror_logo(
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
        )
        ax.set_title(
            f"{motif.allele}    $\\rho$={stats['similarity']:.2f}",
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
        (row_bottom + 1.0) / PAGE_HEIGHT_PT,
        data.motif_xlabel,
        ha="center",
        va="bottom",
        fontsize=FIGURE_TEXT_SIZE_PT,
        linespacing=0.9,
    )
    xlabel.set_gid(_motif_xlabel_gid(data.kind))


def _draw_recovery_panel(ax: Axes, data: HlaRowData) -> None:
    draw_recovery_counts(ax, data.recovery)
    denominator = int(data.recovery["search_peptides"].iloc[0])
    counts = data.recovery["recovered_search_peptides"].to_numpy()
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
        _recovery_model_abbreviations(tuple(str(model) for model in data.recovery.index)),
        fontsize=CELL_TICK_LABEL_SIZE_PT,
    )
    ax.tick_params(axis="y", left=False, labelleft=True, pad=1.0)
    for model, label in zip(data.recovery.index, ax.get_yticklabels(), strict=True):
        if model == "alphanovo":
            label.set_fontweight("bold")
    ax.set_xlim(0, 1.25)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Peptide recall", fontsize=FIGURE_TEXT_SIZE_PT)
    ax.set_title(f"$N$ = {denominator:,} peptides", pad=0.5)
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
    for kind, label, row in zip(HLA_KINDS, HLA_ROW_LABELS, hla_rows, strict=True):
        row_bottom = row.recall.get_position().y0 * PAGE_HEIGHT_PT - HLA_AXES_BOTTOM_PT
        row_center = (row_bottom + HLA_ROW_HEIGHT_PT / 2) / PAGE_HEIGHT_PT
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


def _composite_group_label_specs(
    benchmark_axes: AxesGrid,
    hla_rows: Sequence[HlaAxes],
) -> tuple[tuple[str, float, float, tuple[Axes, ...]], ...]:
    if len(hla_rows) != len(HLA_KINDS):
        raise ValueError(f"expected {len(HLA_KINDS)} HLA rows, got {len(hla_rows)}")
    benchmark_top = PAGE_HEIGHT_PT - COMPOSITE_GROUP_LABEL_TOP_PAD_PT
    specs = [
        (
            COMPOSITE_GROUP_LABELS[0],
            COMPOSITE_GROUP_LABEL_LEFT_PT,
            benchmark_top,
            tuple(benchmark_axes[0][:3]),
        ),
        (
            COMPOSITE_GROUP_LABELS[1],
            benchmark_axes[0][3].get_position().x0 * PANEL_WIDTH_PT - COMPOSITE_GROUP_LABEL_BEFORE_GROUP_PT,
            benchmark_top,
            tuple(benchmark_axes[0][3:]),
        ),
    ]
    hla_group_labels = (COMPOSITE_GROUP_LABELS[2:5], COMPOSITE_GROUP_LABELS[5:8])
    for kind, labels, row in zip(HLA_KINDS, hla_group_labels, hla_rows, strict=True):
        title_top = row.recall.get_position().y1 * PAGE_HEIGHT_PT + HLA_AXIS_TITLE_BAND_PT + HLA_PANEL_LABEL_BAND_PT
        groups = (
            (row.recovery,),
            (row.recall, row.precision),
            row.motifs,
        )
        group_lefts = tuple(
            group[0].get_position().x0 * PANEL_WIDTH_PT - offset
            for group, offset in zip(groups, COMPOSITE_HLA_GROUP_LABEL_OFFSETS_PT, strict=True)
        )
        if kind == "hla2":
            group_lefts = (*group_lefts[:-1], group_lefts[-1] + HLA2_FLANK_WIDTH_PT)
        for label, group, group_left in zip(labels, groups, group_lefts, strict=True):
            specs.append(
                (
                    label,
                    group_left,
                    title_top,
                    tuple(group),
                )
            )
    label_rows = (specs[:2], specs[2:5], specs[5:8])
    for row in label_rows:
        row_tops = [spec[2] for spec in row]
        if not np.allclose(row_tops, row_tops[0], atol=1e-12, rtol=0):
            raise AssertionError(f"group labels are not aligned within their row: {row_tops}")
    hla_columns = np.array([[spec[1] for spec in specs[2:5]], [spec[1] for spec in specs[5:8]]])
    if not np.allclose(hla_columns[0], hla_columns[1], atol=1e-12, rtol=0):
        raise AssertionError(f"HLA group label columns are not aligned: {hla_columns.tolist()}")
    if tuple(label for label, _x, _y, _axes in specs) != COMPOSITE_GROUP_LABELS:
        raise AssertionError(f"composite group labels are incomplete: {specs}")
    return tuple(specs)


def _draw_composite_group_labels(
    fig: Figure,
    benchmark_axes: AxesGrid,
    hla_rows: Sequence[HlaAxes],
    bold_font: FontProperties,
) -> None:
    for label, x, y, _axes in _composite_group_label_specs(benchmark_axes, hla_rows):
        text = draw_panel_label(fig, label, x, y, gid=f"{COMPOSITE_GROUP_LABEL_GID_PREFIX}{label}")
        text.set_fontproperties(bold_font)
        text.set_fontsize(plot_settings.panel_label["size"])
        text.set_fontweight(COMPOSITE_GROUP_LABEL_WEIGHT)


def _gid_texts(fig: Figure) -> dict[str, Text]:
    texts: dict[str, Text] = {}
    for text in fig.texts:
        gid = text.get_gid()
        if gid is not None:
            texts[gid] = text
    return texts


def _benchmark_header_texts(texts: Mapping[str, Text], gid_prefix: str) -> tuple[Text, ...]:
    try:
        return tuple(texts[f"{gid_prefix}{index}"] for index in range(PANEL_COLUMNS))
    except KeyError as error:
        raise AssertionError(f"benchmark header text is missing: {error.args[0]}") from error


def _benchmark_header_artists(
    fig: Figure,
    benchmark_axes: AxesGrid,
) -> tuple[tuple[Text, ...], tuple[Text, ...], tuple[Text, ...]]:
    texts = _gid_texts(fig)
    return (
        tuple(axis.title for axis in benchmark_axes[0]),
        _benchmark_header_texts(texts, BENCHMARK_SPECIES_GID_PREFIX),
        _benchmark_header_texts(texts, BENCHMARK_COUNT_GID_PREFIX),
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
    axes_top = benchmark_axes[0][0].get_position().y1 * PAGE_HEIGHT_PT
    available_height = PAGE_HEIGHT_PT - axes_top
    if block_height > available_height:
        raise AssertionError(f"benchmark headers need {block_height:.1f} pt in a {available_height:.1f} pt band")
    block_top = PAGE_HEIGHT_PT - (available_height - block_height) / 2
    species_top = block_top - title_height - BENCHMARK_HEADER_GAP_PT
    count_top = species_top - species_height - BENCHMARK_HEADER_GAP_PT
    for axis, title, species_text, count_text in zip(
        benchmark_axes[0],
        titles,
        species,
        counts,
        strict=True,
    ):
        center_x = sum(axis.get_position().intervalx) / 2
        axis._autotitlepos = False
        title.set_transform(fig.transFigure)
        title.set_position((center_x, block_top / PAGE_HEIGHT_PT))
        title.set_verticalalignment("top")
        species_text.set_position((center_x, species_top / PAGE_HEIGHT_PT))
        count_text.set_position((center_x, count_top / PAGE_HEIGHT_PT))


def _align_hla_titles(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    title_band_height = HLA_AXIS_TITLE_BAND_PT / PAGE_HEIGHT_PT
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
    legend_top = max(legend.get_window_extent(renderer).y1 for legend in fig.legends)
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
        row_bottom = row.recall.get_position().y0 * PAGE_HEIGHT_PT - HLA_AXES_BOTTOM_PT
        expected_center = (row_bottom + HLA_ROW_HEIGHT_PT / 2) * fig.dpi / 72.0
        label_center = (label_box.y0 + label_box.y1) / 2
        if not np.isclose(label_center, expected_center, atol=0.5, rtol=0):
            raise AssertionError(
                f"{kind} label is not centered on its row: {label_center:.1f} != {expected_center:.1f}"
            )
        if label_box.x0 < canvas.x0 - 0.5 or label_box.y0 < canvas.y0 - 0.5 or label_box.y1 > canvas.y1 + 0.5:
            raise AssertionError(f"{kind} row label leaves the fixed canvas")


def _validate_composite_group_labels(
    fig: Figure,
    benchmark_axes: AxesGrid,
    hla_rows: Sequence[HlaAxes],
) -> None:
    renderer = fig.canvas.get_renderer()
    labels = {
        text.get_gid().removeprefix(COMPOSITE_GROUP_LABEL_GID_PREFIX): text
        for text in fig.texts
        if text.get_gid() and text.get_gid().startswith(COMPOSITE_GROUP_LABEL_GID_PREFIX)
    }
    if set(labels) != set(COMPOSITE_GROUP_LABELS):
        raise AssertionError(f"composite group labels are incomplete: {sorted(labels)}")
    title_axes = [axis for row in benchmark_axes for axis in row if axis.get_title()] + [
        axis for row in hla_rows for axis in _hla_row_axes(row)
    ]
    for label, x, y, _group_axes in _composite_group_label_specs(benchmark_axes, hla_rows):
        text = labels[label]
        if text.get_text() != label:
            raise AssertionError(f"group label {label} renders as {text.get_text()!r}")
        anchor = fig.transFigure.transform(text.get_position())
        expected_anchor = fig.transFigure.transform((x / PANEL_WIDTH_PT, y / PAGE_HEIGHT_PT))
        if not np.allclose(anchor, expected_anchor, atol=1e-6, rtol=0):
            raise AssertionError(f"group label {label} is misplaced: {anchor} != {expected_anchor}")
        if not np.isclose(text.get_fontsize(), plot_settings.panel_label["size"]):
            raise AssertionError(f"group label {label} has the wrong font size: {text.get_fontsize()}")
        if text.get_fontweight() != COMPOSITE_GROUP_LABEL_WEIGHT:
            raise AssertionError(f"group label {label} has the wrong weight: {text.get_fontweight()}")
        label_box = text.get_window_extent(renderer)
        if any(label_box.overlaps(axis.title.get_window_extent(renderer)) for axis in title_axes):
            raise AssertionError(f"group label {label} overlaps an axis title")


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
        if gid and gid.startswith(COMPOSITE_GROUP_LABEL_GID_PREFIX):
            continue
        if gid and gid.startswith(BENCHMARK_SPECIES_GID_PREFIX):
            expected = BENCHMARK_SPECIES_SIZE_PT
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
    for axis, title, species_text, count_text in zip(
        benchmark_axes[0],
        titles,
        species,
        counts,
        strict=True,
    ):
        center_x = sum(axis.get_window_extent(renderer).intervalx) / 2
        text_centers = [
            sum(text.get_window_extent(renderer).intervalx) / 2 for text in (title, species_text, count_text)
        ]
        if not np.allclose(text_centers, center_x, atol=LABEL_ALIGNMENT_TOLERANCE_PX, rtol=0):
            raise AssertionError(f"benchmark header is not centered on its axis: {text_centers}")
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
    if labels_by_row[0] != labels_by_row[1]:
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
    tight_boxes = [axis.get_tightbbox(renderer) for axis in row]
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
    expected_benchmark_x = np.array([[axis.get_position().x0, axis.get_position().x1] for axis in benchmark_axes[0]])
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

    for row in benchmark_axes:
        for group in (row[:3], row[3:]):
            gaps = np.diff([axis.get_position().x0 for axis in group])
            if not np.allclose(gaps, gaps[0], atol=1e-12, rtol=0):
                raise AssertionError(f"benchmark group is unevenly spaced: {gaps.tolist()}")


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
    _validate_bar_model_labels(fig, benchmark_axes)
    _validate_recovery_model_labels(fig, hla_rows)
    _validate_composite_group_labels(fig, benchmark_axes, hla_rows)
    texts = [
        text for text in fig.findobj(match=Text) if text.get_visible() and text.get_text() and text.get_text().strip()
    ]
    _validate_model_labels(texts)
    annotations = _annotation_texts(fig, benchmark_axes, hla_rows)
    _validate_harmonized_text_sizes(texts, annotations)
    canvas = fig.bbox
    outside = []
    for text in texts:
        bbox = text.get_window_extent(renderer)
        if (
            bbox.x0 < canvas.x0 - 0.5
            or bbox.y0 < canvas.y0 - 0.5
            or bbox.x1 > canvas.x1 + 0.5
            or bbox.y1 > canvas.y1 + 0.5
        ):
            outside.append((text.get_text(), tuple(round(value, 1) for value in bbox.extents)))
    if outside:
        raise AssertionError(f"text leaves the fixed canvas: {outside[:10]}")
    width_mm, height_mm = (value * 25.4 for value in fig.get_size_inches())
    if width_mm > 183.0 + 1e-6 or height_mm > MAX_FIGURE_HEIGHT_MM + 1e-6:
        raise AssertionError(f"figure is outside the manuscript envelope: {width_mm:.3f} x {height_mm:.3f} mm")
    content = Bbox.union([axis.get_tightbbox(renderer) for axis in fig.axes])
    coverage = content.width / canvas.width, content.height / canvas.height
    if min(coverage) < 0.92:
        raise AssertionError(f"ink bounds fill only {coverage[0]:.1%} x {coverage[1]:.1%} of the canvas")
    if not np.isclose(benchmark_cell_width, boxes[0, 0] * 72.0 / fig.dpi, atol=1e-6):
        raise AssertionError("benchmark cell width changed during rendering")


def _identification_summary_table(
    identification_counts: Mapping[str, IdentificationCounts],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for kind, counts in identification_counts.items():
        run_rates = counts.extended_fasta_identification_rate_by_run
        rows.append(
            {
                "hla_class": kind,
                "runs": counts.runs,
                "traditional_fasta_identified_spectra_before": counts.standard_spectra,
                "traditional_fasta_identified_spectra_after": counts.augmented_traditional_spectra,
                "extended_fasta_identified_spectra_after": counts.augmented_extended_spectra,
                "total_identified_spectra_after": counts.augmented_spectra,
                "traditional_fasta_unique_mass_equivalent_sequences_before": counts.standard_sequences,
                "traditional_fasta_unique_mass_equivalent_sequences_after": counts.augmented_traditional_sequences,
                "extended_fasta_only_unique_mass_equivalent_sequences_after": counts.augmented_extended_sequences,
                "total_unique_mass_equivalent_sequences_after": counts.augmented_sequences,
                "extended_fasta_entries": counts.extended_fasta_entries,
                "identified_extended_fasta_entries": counts.identified_extended_fasta_entries,
                "extended_fasta_entry_identification_rate": counts.extended_fasta_identification_rate,
                "run_rate_mean": run_rates.mean,
                "run_rate_standard_deviation_sample": run_rates.standard_deviation_sample,
                "run_rate_minimum": run_rates.minimum,
                "run_rate_q1": run_rates.q1,
                "run_rate_median": run_rates.median,
                "run_rate_q3": run_rates.q3,
                "run_rate_maximum": run_rates.maximum,
                "mass_equivalence_tolerance_da": MASS_TOL,
            }
        )
    return pd.DataFrame(rows)


def _identification_run_table(
    identification_counts: Mapping[str, IdentificationCounts],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "hla_class": kind,
                "rawbase": run.rawbase,
                "extended_fasta_entries": run.extended_fasta_entries,
                "identified_extended_fasta_entries": run.identified_extended_fasta_entries,
                "extended_fasta_entry_identification_rate": run.identification_rate,
            }
            for kind, counts in identification_counts.items()
            for run in counts.per_run
        ]
    )


@app.command()
def main(
    *,
    refresh_data: bool = typer.Option(
        default=False,
        help="Rebuild the validated plot-data cache before rendering.",
    ),
) -> None:
    """Render Figure 2 and its search-yield audit tables.

    Parameters
    ----------
    refresh_data : bool, optional
        Recompute validated plot-ready data instead of reusing the pool-backed cache.
    """
    os.environ.setdefault(PR_BAND_CACHE_ENV, str(PR_BAND_CACHE))
    data = _load_figure_data(refresh=refresh_data)
    benchmark_data = data.benchmark
    identification_counts = data.identification_counts
    hla1_data = data.hla1
    hla2_data = data.hla2
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with _bold_manuscript_font() as bold_font:
        fig, axm = create_figure(
            nrows=2,
            ncols=PANEL_COLUMNS,
            figsize=(PANEL_WIDTH_PT / 72.0, PAGE_HEIGHT_PT / 72.0),
        )
        fig.set_layout_engine(None)
        benchmark_axes = [[axm.next() for _ in range(PANEL_COLUMNS)] for _ in range(2)]
        benchmark_cell_width = _draw_benchmark(fig, benchmark_axes, benchmark_data)
        with mpl.rc_context():
            apply_panel_style()
            hla_rows = (
                _draw_hla_row(fig, hla1_data, HLA1_BOTTOM_PT),
                _draw_hla_row(fig, hla2_data, HLA2_BOTTOM_PT),
            )
            _align_hla_titles(fig, hla_rows)
            _align_hla_xlabels(fig, hla_rows)
            _align_benchmark_headers(fig, benchmark_axes)
            _draw_hla_row_labels(fig, hla_rows, bold_font)
            _draw_composite_group_labels(fig, benchmark_axes, hla_rows, bold_font)
            normalize_tick_label_sizes(fig, CELL_TICK_LABEL_SIZE_PT)
            _align_bar_model_labels(fig, benchmark_axes)
            _align_recovery_model_labels(fig, hla_rows)
            normalize_figure_strokes(fig)
            _validate_figure(fig, benchmark_axes, hla_rows, benchmark_cell_width)
        identification_table = _identification_summary_table(identification_counts)
        write_csv_atomic(identification_table, OUTPUT.with_name("fig2_search_yield.csv"))
        run_table = _identification_run_table(identification_counts)
        write_csv_atomic(run_table, OUTPUT.with_name("fig2_search_yield_by_run.csv"))
        for output in (OUTPUT, OUTPUT.with_suffix(".png")):
            fig.savefig(
                output,
                format=output.suffix.removeprefix("."),
                dpi=300,
                transparent=False,
                bbox_inches=None,
                pad_inches=0,
            )
        plt.close(fig)
    print(f"{OUTPUT.with_suffix('')}.{{pdf,png}}")
    print(f"page={PANEL_WIDTH_PT * 25.4 / 72.0:.3f}x{PAGE_HEIGHT_PT * 25.4 / 72.0:.3f} mm")
    print(f"all cells={benchmark_cell_width:.3f}x{benchmark_cell_width:.3f} pt")
    print(f"HLA-I motifs={', '.join(motif.allele for motif in hla1_data.motifs)}")
    print(f"HLA-II motifs={', '.join(motif.allele for motif in hla2_data.motifs)}")


if __name__ == "__main__":
    app()
