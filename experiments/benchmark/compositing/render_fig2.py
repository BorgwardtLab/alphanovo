"""Render the complete manuscript Figure 2 from benchmark and HLA evidence."""

import hashlib
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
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
from alphanovo.utils.figures.labels import compact_count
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
from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_length_recall as hla1
from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_motif_mirror as hla1_motifs
from experiments.immunopeptidomics.hla_2 import make_pxd6939_hla2_motif_mirror as hla2_motifs
from experiments.immunopeptidomics.hla_2 import make_pxd6939_length_recall as hla2
from experiments.immunopeptidomics.shared.atomic_io import write_csv_atomic
from experiments.immunopeptidomics.shared.deleak import (
    PXD006939_PER_RUN_FASTA_ROOT,
)
from experiments.immunopeptidomics.shared.deleak import (
    variant as hla_variant,
)
from experiments.immunopeptidomics.shared.logo import draw_mirror_logo, shared_mirror_ylim
from experiments.immunopeptidomics.shared.panel_style import (
    GT_COLOR,
    MODEL_DISPLAY,
    apply_panel_style,
    model_color,
)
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
SEARCH_CONFIRMATION_ROOT = Path(PXD006939_PER_RUN_FASTA_ROOT) / "search_confirmation"
DATASET = "five_deleaked"
PANEL_COLUMNS = 6
PANEL_WIDTH_PT = 183.0 / 25.4 * 72.0
Y_LABEL_PAD_PT = 1.0
CURVE_X_LABEL_PAD_PT = 1.0
BAR_MODEL_LABEL_PAD_PT = 0.5
BAR_MODEL_LABEL_ALIGNMENT_TOLERANCE_PX = 0.5
FIGURE_TEXT_SIZE_PT = plot_settings.font_sizes["medium"]
ANNOTATION_SIZE_PT = MIN_FONT_PT
BENCHMARK_COLUMN_TITLE_SIZE_PT = FIGURE_TEXT_SIZE_PT
X_AXIS_LABEL_SIZE_PT = FIGURE_TEXT_SIZE_PT
GROUP_GAP_PT = 33.0
RIGHT_TICK_CLEARANCE_PT = 2.0
TOP_MARGIN_PT = 42.0
BENCHMARK_XGAP_PT = ATLAS_XGAP_PT + 5.0
BENCHMARK_ROW_GAP_PT = 28.0
BOOTSTRAP_NOTE_LOWER_OFFSET_PT = 5.0
BENCHMARK_BOTTOM_MARGIN_PT = 17.0
BENCHMARK_CELL_WIDTH_FULL_PT = (
    PANEL_WIDTH_PT - ATLAS_LEFT_PT - ATLAS_RIGHT_PT - 4 * BENCHMARK_XGAP_PT - GROUP_GAP_PT
) / PANEL_COLUMNS
CELL_COMPRESSION = 0.97
BENCHMARK_CELL_WIDTH_PT = BENCHMARK_CELL_WIDTH_FULL_PT * CELL_COMPRESSION
CELL_SIDE_INSET_PT = 3 * (BENCHMARK_CELL_WIDTH_FULL_PT - BENCHMARK_CELL_WIDTH_PT)
BENCHMARK_LEFT_PT = ATLAS_LEFT_PT + CELL_SIDE_INSET_PT
HLA_LEFT_MARGIN_FULL_PT = 20.0
HLA_RIGHT_MARGIN_FULL_PT = 3.0
HLA_CELL_GAPS_PT = (19.0, 30.0, 3.0, 5.0, 26.0)
HLA_CELL_WIDTH_FULL_PT = (
    PANEL_WIDTH_PT - HLA_LEFT_MARGIN_FULL_PT - HLA_RIGHT_MARGIN_FULL_PT - sum(HLA_CELL_GAPS_PT)
) / PANEL_COLUMNS
HLA_CELL_WIDTH_PT = HLA_CELL_WIDTH_FULL_PT * CELL_COMPRESSION
HLA_SIDE_INSET_PT = 3 * (HLA_CELL_WIDTH_FULL_PT - HLA_CELL_WIDTH_PT)
HLA_LEFT_MARGIN_PT = HLA_LEFT_MARGIN_FULL_PT + HLA_SIDE_INSET_PT
HLA_RIGHT_MARGIN_PT = HLA_RIGHT_MARGIN_FULL_PT + HLA_SIDE_INSET_PT
HLA_AXES_BOTTOM_PT = 17.0
HLA_AXES_HEIGHT_PT = HLA_CELL_WIDTH_PT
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
BOOTSTRAP_NOTE_GID = "benchmark-bootstrap-note"
COMPOSITE_GROUP_LABELS = tuple("abcdefghij")
COMPOSITE_GROUP_LABEL_GID_PREFIX = "composite-group-label-"
COMPOSITE_GROUP_LABEL_WEIGHT = "black"
COMPOSITE_GROUP_LABEL_TOP_PAD_PT = 2.0
COMPOSITE_GROUP_LABEL_LEFT_PT = 2.0
COMPOSITE_GROUP_LABEL_BEFORE_GROUP_PT = 20.0
COMPOSITE_MOTIF_LABEL_BEFORE_GROUP_PT = 16.0
COMPOSITE_RECOVERY_LABEL_BEFORE_GROUP_PT = 4.0
COMPOSITE_HLA_GROUP_LABEL_OFFSETS_PT = (
    0.0,
    COMPOSITE_MOTIF_LABEL_BEFORE_GROUP_PT,
    COMPOSITE_RECOVERY_LABEL_BEFORE_GROUP_PT,
    0.0,
)
IDENTIFICATION_LEGEND_LABELS = (
    "Traditional search hits",
    "AlphaNovo-extended hits",
)
IDENTIFICATION_PATCH_GIDS = frozenset(
    {
        "yield-sequences-before-traditional",
        "yield-sequences-before-extended",
        "yield-sequences-after-traditional",
        "yield-sequences-after-extended",
        "yield-spectra-before-traditional",
        "yield-spectra-before-extended",
        "yield-spectra-after-traditional",
        "yield-spectra-after-extended",
    }
)
IDENTIFICATION_TOTAL_BAR_GIDS = (
    (
        "yield-spectra-before-total-label",
        ("yield-spectra-before-traditional", "yield-spectra-before-extended"),
    ),
    (
        "yield-spectra-after-total-label",
        ("yield-spectra-after-traditional", "yield-spectra-after-extended"),
    ),
    (
        "yield-sequences-before-total-label",
        ("yield-sequences-before-traditional", "yield-sequences-before-extended"),
    ),
    (
        "yield-sequences-after-total-label",
        ("yield-sequences-after-traditional", "yield-sequences-after-extended"),
    ),
)
IDENTIFICATION_GROUP_LABEL_GIDS = (
    "yield-spectra-group-label",
    "yield-sequences-group-label",
)
IDENTIFICATION_RATE_GID = "yield-conversion-rate"


IDENTIFICATION_TEXT_GIDS = frozenset(
    {
        *(label_gid for label_gid, _patch_gids in IDENTIFICATION_TOTAL_BAR_GIDS),
        *IDENTIFICATION_GROUP_LABEL_GIDS,
        IDENTIFICATION_RATE_GID,
    }
)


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
class HlaAxes:
    recall: Axes
    precision: Axes
    motifs: tuple[Axes, ...]
    recovery: Axes
    identified_spectra: Axes


def _hla_row_axes(row: HlaAxes) -> tuple[Axes, ...]:
    return (row.recall, row.precision, *row.motifs, row.recovery, row.identified_spectra)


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
        motif_xlabel="Peptide position in predicted 9-mer binding register",
    )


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


def _bar_title(column: RegimeColumn, total: int) -> str:
    label, species, _is_species = column
    if len(species) <= 2:
        return f"{bars._regime_column_title(column)}\n$N$ = {total:,} spectra"
    head, _, members = label.partition("\n")
    names = members.strip("()").split(", ")
    midpoint = (len(names) + 1) // 2
    species_lines = (
        bars._italic(", ".join(names[:midpoint])),
        bars._italic(", ".join(names[midpoint:])),
    )
    return "\n".join((head, *species_lines, f"$N$ = {total:,} spectra"))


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


def _draw_bar_group(axes: AxesGrid, data: BenchmarkData) -> None:
    for row, metric in enumerate(BENCHMARK_BAR_METRICS):
        models, statuses, intervals = bars._lookups(data.direct, data.table, DATASET, metric)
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
            ax.set_xlabel("")
            ax.set_xticks(
                range(len(models)),
                _model_abbreviations(models),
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
                ax.set_title(
                    _bar_title(column, data.totals[column_index]),
                    fontsize=BENCHMARK_COLUMN_TITLE_SIZE_PT,
                )
            if column_index == 0:
                ax.set_ylabel(bars._metric_panel_label(metric), labelpad=Y_LABEL_PAD_PT)
            else:
                ax.tick_params(axis="y", labelleft=False)
    axes[-1][1].set_xlabel("Model", fontsize=FIGURE_TEXT_SIZE_PT, labelpad=CURVE_X_LABEL_PAD_PT)


def _draw_curve_group(axes: AxesGrid, data: BenchmarkData) -> None:
    for row, x_metric in enumerate(("coverage", "recall")):
        for column_index, (label, _species) in enumerate(data.groups):
            ax = axes[row][column_index + 3]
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
                ax.set_title(
                    _bar_title(data.columns[column_index], data.totals[column_index]),
                    fontsize=BENCHMARK_COLUMN_TITLE_SIZE_PT,
                )


def _draw_benchmark(fig: Figure, axes: AxesGrid, data: BenchmarkData) -> float:
    cell_width = _position_benchmark_axes(axes)
    _draw_bar_group(axes, data)
    _draw_curve_group(axes, data)
    bar_group_left = BENCHMARK_LEFT_PT
    bar_group_right = BENCHMARK_LEFT_PT + 3 * cell_width + 2 * BENCHMARK_XGAP_PT
    bootstrap_note_y = (
        BENCHMARK_BOTTOM_PT
        + BENCHMARK_BOTTOM_MARGIN_PT
        + cell_width
        + BENCHMARK_ROW_GAP_PT / 2
        - BOOTSTRAP_NOTE_LOWER_OFFSET_PT
    )
    fig.text(
        (bar_group_left + bar_group_right) / (2 * PANEL_WIDTH_PT),
        bootstrap_note_y / PAGE_HEIGHT_PT,
        f"Whiskers: {BOOTSTRAP_CI_QUANTILES[1] - BOOTSTRAP_CI_QUANTILES[0]:.0%} "
        f"spectrum-bootstrap percentile CI ($B$ = {data.bootstrap_replicates:,})",
        ha="center",
        va="center",
        fontsize=ANNOTATION_SIZE_PT,
        gid=BOOTSTRAP_NOTE_GID,
    )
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
    if curve_titles != bar_titles or sum("spectra" in title for title in bar_titles) != 3:
        raise AssertionError(f"benchmark headers are inconsistent: bars={bar_titles}, curves={curve_titles}")
    return cell_width


def _hla_cell_lefts() -> tuple[float, ...]:
    lefts = []
    x = HLA_LEFT_MARGIN_PT
    for index in range(PANEL_COLUMNS):
        lefts.append(x)
        x += HLA_CELL_WIDTH_PT
        if index < len(HLA_CELL_GAPS_PT):
            x += HLA_CELL_GAPS_PT[index]
    expected = PANEL_WIDTH_PT - HLA_RIGHT_MARGIN_PT
    if not np.isclose(x, expected):
        raise AssertionError(f"HLA cells end at {x:.3f} pt, expected {expected:.3f} pt")
    return tuple(lefts)


def _add_hla_axes(fig: Figure, row_bottom: float) -> HlaAxes:
    y = row_bottom + HLA_AXES_BOTTOM_PT
    cells = tuple(
        add_axes_pt(
            fig,
            x,
            y,
            HLA_CELL_WIDTH_PT,
            HLA_CELL_WIDTH_PT,
        )
        for x in _hla_cell_lefts()
    )
    return HlaAxes(
        recall=cells[0],
        precision=cells[1],
        motifs=(cells[2], cells[3]),
        recovery=cells[4],
        identified_spectra=cells[5],
    )


def _draw_identification_legend(fig: Figure) -> None:
    handles = (
        Patch(facecolor=GT_COLOR, edgecolor="none", label=IDENTIFICATION_LEGEND_LABELS[0]),
        Patch(
            facecolor=model_color("alphanovo"),
            edgecolor="none",
            label=IDENTIFICATION_LEGEND_LABELS[1],
        ),
    )
    legend_right_pt = PANEL_WIDTH_PT - ATLAS_RIGHT_PT
    legend_y_pt = LEGEND_BOTTOM_PAD_PT + LEGEND_HEIGHT_PT / 2
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(legend_right_pt / PANEL_WIDTH_PT, legend_y_pt / PAGE_HEIGHT_PT),
        frameon=False,
        ncol=1,
        fontsize=FIGURE_TEXT_SIZE_PT,
        borderaxespad=0,
        borderpad=0,
        labelspacing=0,
        handlelength=1.0,
        handleheight=0.7,
        handletextpad=0.4,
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
            ylim=ylim,
            isoleucine_as_leucine=True,
            tick_fs=FIGURE_TEXT_SIZE_PT,
            label_fs=FIGURE_TEXT_SIZE_PT,
        )
        ax.set_title(
            f"{motif.allele}    $\\rho$={stats['similarity']:.2f}\n"
            f"{int(stats['n_up']):,}/{int(stats['n_down']):,} PSMs",
            fontsize=FIGURE_TEXT_SIZE_PT,
            pad=0.5,
            linespacing=0.85,
        )
        if index == 0:
            ax.set_ylabel(f"Bits\nSearch ↑ / {MODEL_DISPLAY['alphanovo']} ↓")
        else:
            ax.tick_params(axis="y", labelleft=False)
        _style_hla_axis(ax)
    lefts = _hla_cell_lefts()
    motif_width = 2 * HLA_CELL_WIDTH_PT + HLA_CELL_GAPS_PT[2]
    xlabel = fig.text(
        (lefts[2] + motif_width / 2) / PANEL_WIDTH_PT,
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
    ax.set_xlim(0, 1.25)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Peptide recall", fontsize=FIGURE_TEXT_SIZE_PT)
    ax.set_title(
        f"Search-peptide recovery\n$N$ = {denominator:,} peptides",
        pad=0.5,
        linespacing=0.85,
    )
    ax.tick_params(axis="y", labelleft=False)
    _style_hla_axis(ax)


def _draw_yield_bar(
    ax: Axes,
    x: float,
    traditional: int,
    extended: int,
    gid_prefix: str,
) -> tuple[Rectangle, Rectangle]:
    if traditional <= 0 or extended < 0:
        raise ValueError(f"{gid_prefix} requires a positive traditional count and non-negative extended count")
    traditional_patch = ax.bar(
        x,
        traditional,
        color=GT_COLOR,
        width=0.52,
    ).patches[0]
    extended_patch = ax.bar(
        x,
        extended,
        bottom=traditional,
        color=model_color("alphanovo"),
        width=0.52,
    ).patches[0]
    traditional_patch.set_gid(f"{gid_prefix}-traditional")
    extended_patch.set_gid(f"{gid_prefix}-extended")
    return traditional_patch, extended_patch


def _label_yield_total(
    ax: Axes,
    x: float,
    total: int,
    y_max: float,
    gid: str,
) -> None:
    label = ax.text(
        x,
        total + 0.012 * y_max,
        compact_count(total),
        ha="center",
        va="bottom",
        fontsize=ANNOTATION_SIZE_PT,
    )
    label.set_gid(gid)


def _draw_conversion_rate_note(ax: Axes, identification: IdentificationCounts) -> None:
    run_rates = identification.extended_fasta_identification_rate_by_run
    note = ax.text(
        0.5,
        1.0,
        f"Conversion: {run_rates.median:.1%} median\n"
        f"{run_rates.minimum:.1%}-{run_rates.maximum:.1%} range\n"
        f"{identification.runs} runs",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=ANNOTATION_SIZE_PT,
        linespacing=0.8,
        zorder=5,
    )
    note.set_gid(IDENTIFICATION_RATE_GID)


def _draw_identified_spectra_panel(
    ax: Axes,
    data: HlaRowData,
) -> None:
    identification = data.identification_counts
    spectrum_positions = (0.0, 1.0)
    sequence_positions = (2.05, 3.05)
    spectrum_data = (
        ("yield-spectra-before", identification.standard_spectra, 0),
        (
            "yield-spectra-after",
            identification.augmented_traditional_spectra,
            identification.augmented_extended_spectra,
        ),
    )
    sequence_data = (
        ("yield-sequences-before", identification.standard_sequences, 0),
        (
            "yield-sequences-after",
            identification.augmented_traditional_sequences,
            identification.augmented_extended_sequences,
        ),
    )
    spectrum_totals = []
    for x, (gid_prefix, traditional, extended) in zip(
        spectrum_positions,
        spectrum_data,
        strict=True,
    ):
        _draw_yield_bar(ax, x, traditional, extended, gid_prefix)
        spectrum_totals.append(traditional + extended)

    sequence_axis = ax.twinx()
    sequence_axis.set_zorder(ax.get_zorder() + 1)
    sequence_axis.patch.set_visible(False)
    sequence_totals = []
    for x, (gid_prefix, traditional, extended) in zip(
        sequence_positions,
        sequence_data,
        strict=True,
    ):
        _draw_yield_bar(sequence_axis, x, traditional, extended, gid_prefix)
        sequence_totals.append(traditional + extended)
    for patch in sequence_axis.patches:
        patch.remove()
        ax.add_patch(patch)
        patch.set_transform(sequence_axis.transData)

    spectrum_y_max = max(spectrum_totals) / 0.65
    sequence_y_max = max(sequence_totals) / 0.65
    ax.set_ylim(0, spectrum_y_max)
    sequence_axis.set_ylim(0, sequence_y_max)
    for x, (label_gid, _patch_gids), total in zip(
        spectrum_positions,
        IDENTIFICATION_TOTAL_BAR_GIDS[:2],
        spectrum_totals,
        strict=True,
    ):
        _label_yield_total(ax, x, total, spectrum_y_max, label_gid)
    for x, (label_gid, _patch_gids), total in zip(
        sequence_positions,
        IDENTIFICATION_TOTAL_BAR_GIDS[2:],
        sequence_totals,
        strict=True,
    ):
        _label_yield_total(sequence_axis, x, total, sequence_y_max, label_gid)
    for text in sequence_axis.texts:
        text.remove()
        ax.add_artist(text)
        text.set_transform(sequence_axis.transData)

    for x, text, gid in zip(
        (sum(spectrum_positions) / 2, sum(sequence_positions) / 2),
        ("Spectra", "Sequences"),
        IDENTIFICATION_GROUP_LABEL_GIDS,
        strict=True,
    ):
        group_label = ax.text(
            x,
            -0.23,
            text,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=FIGURE_TEXT_SIZE_PT,
        )
        group_label.set_gid(gid)

    positions = (*spectrum_positions, *sequence_positions)
    ax.set_xticks(positions, ("No AN", "+AN", "No AN", "+AN"))
    ax.set_xlim(-0.2, 3.42)
    sequence_axis.set_xlim(ax.get_xlim())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    sequence_axis.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(compact_count))
    ax.set_ylabel("Counts", labelpad=Y_LABEL_PAD_PT)
    sequence_axis.tick_params(axis="y", labelright=False, right=False)
    sequence_axis.set_ylabel("")
    ax.set_title("Search Hits", y=1.03, pad=0)
    _draw_conversion_rate_note(ax, identification)
    ax.grid(axis="y", color="#dddddd", linewidth=plot_settings.linewidths["small"])
    ax.set_axisbelow(True)
    _style_hla_axis(ax)
    _style_hla_axis(sequence_axis)


def _draw_hla_row(
    fig: Figure,
    data: HlaRowData,
    row_bottom: float,
) -> HlaAxes:
    axes = _add_hla_axes(fig, row_bottom)
    _draw_length_panels(axes, data)
    _draw_motifs(fig, axes, data, row_bottom)
    _draw_recovery_panel(axes.recovery, data)
    _draw_identified_spectra_panel(axes.identified_spectra, data)
    return axes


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
    hla_group_labels = (COMPOSITE_GROUP_LABELS[2:6], COMPOSITE_GROUP_LABELS[6:10])
    for labels, row in zip(hla_group_labels, hla_rows, strict=True):
        title_top = row.recall.get_position().y1 * PAGE_HEIGHT_PT + HLA_AXIS_TITLE_BAND_PT + HLA_PANEL_LABEL_BAND_PT
        groups = (
            (row.recall, row.precision),
            row.motifs,
            (row.recovery,),
            (row.identified_spectra,),
        )
        group_lefts = tuple(
            group[0].get_position().x0 * PANEL_WIDTH_PT - offset
            for group, offset in zip(groups, COMPOSITE_HLA_GROUP_LABEL_OFFSETS_PT, strict=True)
        )
        for label, group, group_left in zip(labels, groups, group_lefts, strict=True):
            specs.append(
                (
                    label,
                    group_left,
                    title_top,
                    tuple(group),
                )
            )
    if tuple(label for label, _x, _y, _axes in specs) != COMPOSITE_GROUP_LABELS:
        raise AssertionError(f"composite group labels are incomplete: {specs}")
    return tuple(specs)


def _draw_composite_group_labels(
    fig: Figure,
    benchmark_axes: AxesGrid,
    hla_rows: Sequence[HlaAxes],
) -> None:
    for label, x, y, _axes in _composite_group_label_specs(benchmark_axes, hla_rows):
        text = draw_panel_label(fig, label, x, y, gid=f"{COMPOSITE_GROUP_LABEL_GID_PREFIX}{label}")
        text.set_fontweight(COMPOSITE_GROUP_LABEL_WEIGHT)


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
    motif_labels = {text.get_gid(): text for text in fig.texts if text.get_gid()}
    for kind, row in zip(HLA_KINDS, hla_rows, strict=True):
        label_bottom = row.recall.xaxis.label.get_window_extent(renderer).y0 / fig.bbox.height
        for ax in (row.recall, row.precision, row.recovery):
            set_axis_xlabel_bottom(fig, ax, label_bottom)
        set_text_bottom(fig, motif_labels[_motif_xlabel_gid(kind)], label_bottom)

        group_labels = {
            text.get_gid(): text
            for text in row.identified_spectra.texts
            if text.get_gid() in IDENTIFICATION_GROUP_LABEL_GIDS
        }
        for gid in IDENTIFICATION_GROUP_LABEL_GIDS:
            set_text_bottom(fig, group_labels[gid], label_bottom)


def _validate_identification_legend(fig: Figure) -> None:
    renderer = fig.canvas.get_renderer()
    identification_legends = [
        legend
        for legend in fig.legends
        if tuple(text.get_text() for text in legend.get_texts()) == IDENTIFICATION_LEGEND_LABELS
    ]
    if len(identification_legends) != 1:
        raise AssertionError(f"expected one shared identification legend, got {len(identification_legends)}")
    model_legends = [legend for legend in fig.legends if legend not in identification_legends]
    if len(model_legends) != 1:
        raise AssertionError(f"expected one model legend, got {len(model_legends)}")
    points_to_pixels = fig.dpi / 72.0
    legend_box = identification_legends[0].get_window_extent(renderer)
    model_legend_box = model_legends[0].get_window_extent(renderer)
    legend_span_right = (PANEL_WIDTH_PT - ATLAS_RIGHT_PT) * points_to_pixels
    if legend_box.x0 < model_legend_box.x1 + 0.5:
        raise AssertionError(
            f"identification legend overlaps the model legend: {model_legend_box.extents}, {legend_box.extents}"
        )
    if legend_box.x1 > legend_span_right + 0.5:
        raise AssertionError(f"identification legend leaves the right legend band: {legend_box.extents}")
    legend_band_bottom = LEGEND_BOTTOM_PAD_PT * points_to_pixels
    legend_band_top = (LEGEND_BOTTOM_PAD_PT + LEGEND_HEIGHT_PT) * points_to_pixels
    if legend_box.y0 < legend_band_bottom - 0.5 or legend_box.y1 > legend_band_top + 0.5:
        raise AssertionError(f"identification legend leaves the bottom legend band: {legend_box.extents}")


def _hla_aligned_xlabels(row: HlaAxes, motif_label: Text) -> tuple[Text, ...]:
    group_labels = {
        text.get_gid(): text
        for text in row.identified_spectra.texts
        if text.get_gid() in IDENTIFICATION_GROUP_LABEL_GIDS
    }
    return (
        row.recall.xaxis.label,
        row.precision.xaxis.label,
        motif_label,
        row.recovery.xaxis.label,
        *(group_labels[gid] for gid in IDENTIFICATION_GROUP_LABEL_GIDS),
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


def _validate_identification_tick_labels(fig: Figure, row_index: int, row: HlaAxes) -> None:
    renderer = fig.canvas.get_renderer()
    tick_boxes = [label.get_window_extent(renderer) for label in row.identified_spectra.get_xticklabels()]
    if len(tick_boxes) != 4:
        raise AssertionError(f"HLA row {row_index} requires four identification tick labels")
    for left_index, (left_box, right_box) in enumerate(pairwise(tick_boxes)):
        right_index = left_index + 1
        if left_box.x1 + 0.5 > right_box.x0:
            raise AssertionError(
                f"HLA row {row_index} identification ticks {left_index}/{right_index} overlap: "
                f"{left_box.x1:.1f} > {right_box.x0:.1f}"
            )


def _validate_identification_panel(fig: Figure, row_index: int, row: HlaAxes) -> None:
    renderer = fig.canvas.get_renderer()
    patches = {patch.get_gid(): patch for patch in row.identified_spectra.patches if patch.get_gid()}
    labels = {text.get_gid(): text for text in row.identified_spectra.texts if text.get_gid()}
    if set(patches) != IDENTIFICATION_PATCH_GIDS:
        raise AssertionError(f"identification bars are incomplete in HLA row {row_index}")
    if set(labels) != IDENTIFICATION_TEXT_GIDS:
        raise AssertionError(f"identification labels are incomplete in HLA row {row_index}")
    _validate_identification_tick_labels(fig, row_index, row)
    if row.identified_spectra.get_title() != "Search Hits":
        raise AssertionError(f"HLA row {row_index} search-hit title is missing")
    title_tops = [axis.title.get_window_extent(renderer).y1 for axis in _hla_row_axes(row)]
    if max(title_tops) - min(title_tops) > 0.5:
        raise AssertionError(f"HLA row {row_index} title tops are misaligned: {title_tops}")
    if row.identified_spectra.get_ylabel() != "Counts":
        raise AssertionError(f"HLA row {row_index} count axis is missing")
    for label_gid, patch_gids in IDENTIFICATION_TOTAL_BAR_GIDS:
        bar_box = Bbox.union([patches[patch_gid].get_window_extent(renderer) for patch_gid in patch_gids])
        label_box = labels[label_gid].get_window_extent(renderer)
        label_center = (label_box.x0 + label_box.x1) / 2
        if label_center < bar_box.x0 - 0.5 or label_center > bar_box.x1 + 0.5 or label_box.y0 < bar_box.y1 - 0.5:
            raise AssertionError(
                f"identification total label is detached from its bar in HLA row {row_index}: "
                f"bar={bar_box.extents}, label={label_box.extents}"
            )
    rate_box = labels[IDENTIFICATION_RATE_GID].get_window_extent(renderer)
    total_label_top = max(
        labels[label_gid].get_window_extent(renderer).y1 for label_gid, _patch_gids in IDENTIFICATION_TOTAL_BAR_GIDS
    )
    axis_box = row.identified_spectra.get_window_extent(renderer)
    if rate_box.y0 < total_label_top + 0.5 or rate_box.x0 < axis_box.x0 - 0.5 or rate_box.x1 > axis_box.x1 + 0.5:
        raise AssertionError(
            f"HLA row {row_index} conversion-rate note overlaps the counts or leaves the cell: "
            f"rate={rate_box.extents}, count_top={total_label_top:.1f}"
        )


def _validate_hla_layout(fig: Figure, hla_rows: Sequence[HlaAxes]) -> None:
    renderer = fig.canvas.get_renderer()
    _validate_identification_legend(fig)
    for row_index, row in enumerate(hla_rows):
        row_axes = _hla_row_axes(row)
        tight_boxes = [axis.get_tightbbox(renderer) for axis in row_axes]
        for cell_index, (left_box, right_box) in enumerate(pairwise(tight_boxes)):
            if left_box.x1 > right_box.x0 + 0.5:
                raise AssertionError(
                    f"HLA row {row_index} cells {cell_index}/{cell_index + 1} overlap: "
                    f"{left_box.x1:.1f} > {right_box.x0:.1f}"
                )
        _validate_identification_panel(fig, row_index, row)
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
    annotations = [text for text in fig.texts if text.get_gid() == BOOTSTRAP_NOTE_GID]
    for row in benchmark_axes:
        for axis in row[:3]:
            annotations.extend(axis.texts)
    for row in hla_rows:
        for axis in (row.recall, row.precision, row.recovery, row.identified_spectra):
            annotations.extend(text for text in axis.texts if text.get_gid() not in IDENTIFICATION_GROUP_LABEL_GIDS)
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
        expected = ANNOTATION_SIZE_PT if id(text) in annotation_ids else FIGURE_TEXT_SIZE_PT
        if not np.isclose(text.get_fontsize(), expected):
            wrong_sizes.append((text.get_text(), float(text.get_fontsize()), expected))
    if wrong_sizes:
        raise AssertionError(f"figure text uses the wrong point size: {wrong_sizes[:10]}")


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
    custom_label_gids = {
        *(_motif_xlabel_gid(kind) for kind in HLA_KINDS),
        *IDENTIFICATION_GROUP_LABEL_GIDS,
    }
    labels = [axis.xaxis.label for axis in fig.axes if axis.xaxis.label.get_visible() and axis.xaxis.label.get_text()]
    labels.extend(text for text in fig.findobj(match=Text) if text.get_gid() in custom_label_gids)
    wrong_sizes = [
        (label.get_text(), float(label.get_fontsize()))
        for label in labels
        if not np.isclose(label.get_fontsize(), X_AXIS_LABEL_SIZE_PT)
    ]
    if wrong_sizes:
        raise AssertionError(f"x-axis labels must use {X_AXIS_LABEL_SIZE_PT} pt type: {wrong_sizes}")


def _validate_bar_model_labels(fig: Figure, benchmark_axes: AxesGrid) -> None:
    renderer = fig.canvas.get_renderer()
    labels_by_row: list[tuple[str, ...]] = []
    for row_index, row in enumerate(benchmark_axes):
        labels_by_axis: list[tuple[str, ...]] = []
        for column_index, axis in enumerate(row[:3]):
            panel = f"bar row {row_index}, column {column_index}"
            labels = [label for label in axis.get_xticklabels() if label.get_visible()]
            label_text = tuple(label.get_text() for label in labels)
            if not label_text:
                raise AssertionError(f"{panel} has no model labels")
            tick_locations = axis.get_xticks()
            if len(labels) != len(tick_locations):
                raise AssertionError(f"{panel} has {len(labels)} labels for {len(tick_locations)} ticks")
            visible_tick_marks = [
                line
                for tick in axis.xaxis.get_major_ticks()
                for line in (tick.tick1line, tick.tick2line)
                if line.get_visible()
            ]
            if visible_tick_marks:
                raise AssertionError(f"{panel} still shows x-axis tick marks")
            tick_centers = axis.transData.transform(np.column_stack((tick_locations, np.zeros_like(tick_locations))))[
                :, 0
            ]
            label_centers = np.fromiter(
                ((box.x0 + box.x1) / 2 for box in (label.get_window_extent(renderer) for label in labels)),
                dtype=np.float64,
                count=len(labels),
            )
            maximum_offset = float(np.max(np.abs(label_centers - tick_centers)))
            if maximum_offset > BAR_MODEL_LABEL_ALIGNMENT_TOLERANCE_PX:
                raise AssertionError(f"{panel} model labels are offset by {maximum_offset:.2f} px")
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


def _validate_bootstrap_note(fig: Figure, benchmark_axes: AxesGrid) -> None:
    renderer = fig.canvas.get_renderer()
    notes = [text for text in fig.texts if text.get_gid() == BOOTSTRAP_NOTE_GID]
    if len(notes) != 1:
        raise AssertionError(f"expected one bootstrap note, got {len(notes)}")
    upper_labels = [
        label.get_window_extent(renderer)
        for axis in benchmark_axes[0][:3]
        for label in axis.get_xticklabels()
        if label.get_visible()
    ]
    note_box = notes[0].get_window_extent(renderer)
    lower_axes_top = max(axis.get_window_extent(renderer).y1 for axis in benchmark_axes[1][:3])
    minimum_clearance = 0.5 * fig.dpi / 72.0
    if (
        note_box.y0 < lower_axes_top + minimum_clearance
        or note_box.y1 > min(label.y0 for label in upper_labels) - minimum_clearance
    ):
        raise AssertionError(f"bootstrap note does not fit between bar rows: note={note_box.extents}")


def _validate_grouped_axes_layout(
    fig: Figure,
    benchmark_axes: AxesGrid,
    hla_rows: Sequence[HlaAxes],
) -> None:
    renderer = fig.canvas.get_renderer()
    grouped_rows = (
        ("benchmark", benchmark_axes),
        ("HLA", [list(_hla_row_axes(row)) for row in hla_rows]),
    )
    for group_name, rows in grouped_rows:
        expected_x = np.array([[axis.get_position().x0, axis.get_position().x1] for axis in rows[0]])
        for row_index, row in enumerate(rows):
            actual_x = np.array([[axis.get_position().x0, axis.get_position().x1] for axis in row])
            if not np.allclose(actual_x, expected_x, atol=1e-12, rtol=0):
                raise AssertionError(f"{group_name} axis row {row_index} is not aligned on x: {actual_x.tolist()}")
            y_bounds = np.array([[axis.get_position().y0, axis.get_position().y1] for axis in row])
            if not np.allclose(y_bounds, y_bounds[0], atol=1e-12, rtol=0):
                raise AssertionError(f"{group_name} axis row {row_index} is not aligned on y: {y_bounds.tolist()}")
            tight_boxes = [axis.get_tightbbox(renderer) for axis in row]
            for column_index, (left_box, right_box) in enumerate(pairwise(tight_boxes)):
                if left_box.x1 > right_box.x0 + 0.5:
                    raise AssertionError(
                        f"{group_name} axis row {row_index} columns {column_index}/{column_index + 1} "
                        f"overlap: {left_box.x1:.1f} > {right_box.x0:.1f}"
                    )
    for row in benchmark_axes:
        for group in (row[:3], row[3:]):
            gaps = np.diff([axis.get_position().x0 for axis in group])
            if not np.allclose(gaps, gaps[0], atol=1e-12, rtol=0):
                raise AssertionError(f"benchmark group is unevenly spaced: {gaps.tolist()}")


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
    hla_plot_axes = [axis for row in hla_rows for axis in _hla_row_axes(row)]
    hla_boxes = np.array([[axis.get_window_extent().width, axis.get_window_extent().height] for axis in hla_plot_axes])
    if (
        len(hla_plot_axes) != len(hla_rows) * PANEL_COLUMNS
        or not np.allclose(hla_boxes, hla_boxes[0], atol=1e-6, rtol=0)
        or not np.allclose(hla_boxes[:, 0], hla_boxes[:, 1], atol=1e-6, rtol=0)
    ):
        raise AssertionError(f"HLA cells are not identical squares: {hla_boxes.tolist()}")
    _validate_grouped_axes_layout(fig, benchmark_axes, hla_rows)
    _validate_hla_layout(fig, hla_rows)
    validate_stroke_widths(fig)
    validate_tick_label_sizes(fig, CELL_TICK_LABEL_SIZE_PT)
    _validate_axis_title_sizes(fig, benchmark_axes)
    _validate_xaxis_label_sizes(fig)
    _validate_bar_model_labels(fig, benchmark_axes)
    _validate_bootstrap_note(fig, benchmark_axes)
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
def main() -> None:
    """Render Figure 2 and its search-yield audit tables."""
    os.environ.setdefault(PR_BAND_CACHE_ENV, str(PR_BAND_CACHE))
    benchmark_data = _load_benchmark_data()
    identification_counts = _load_identification_counts()
    hla1_data = _load_hla1_data(identification_counts["hla1"])
    hla2_data = _load_hla2_data(identification_counts["hla2"])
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
        _draw_identification_legend(fig)
        _align_hla_titles(fig, hla_rows)
        _align_hla_xlabels(fig, hla_rows)
        _draw_composite_group_labels(fig, benchmark_axes, hla_rows)
        normalize_tick_label_sizes(fig, CELL_TICK_LABEL_SIZE_PT)
        normalize_figure_strokes(fig)
        _validate_figure(fig, benchmark_axes, hla_rows, benchmark_cell_width)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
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
