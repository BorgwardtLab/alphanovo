"""Render standalone HLA figure panels (logos, binder curves, IFN-gamma, Jaccard)."""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import typer
import yaml
from loguru import logger
from matplotlib.figure import SubFigure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.text import TextPath
from matplotlib.transforms import Affine2D
from motifs import AMINO_ACIDS
from reference_binder_counts_data import (
    A375_ALLELES,
    BINDER_RECOVERY_DIR,
    DEFAULT_DATASETS,
    DEFAULT_MODELS,
    FIGURE_DATA_DIR,
    MODEL_DIRS,
    REFERENCE_DIR,
    display_allele,
    load_binder_counts,
    reference_information_matrix,
)
from scipy.stats import pearsonr

from alphanovo.utils.figures.config import EDGE_COLORS, apply_style

if TYPE_CHECKING:
    import anndata as ad

app = typer.Typer()

AA_COLORS = {
    aa: color
    for aas, color in [
        ("AFILMVWY", "#555555"),  # hydrophobic
        ("NQST", "#2CA02C"),  # polar uncharged
        ("HKR", "#1F77B4"),  # basic
        ("DE", "#D62728"),  # acidic
        ("C", "#B8860B"),  # cysteine
        ("G", "#FF7F0E"),  # glycine
        ("P", "#8C564B"),  # proline
    ]
    for aa in aas
}

Y_MAX_BITS = 4.4
MIN_LETTER_HEIGHT_BITS = 0.04
LETTER_WIDTH = 0.86

IFNGAMMA_POINT_COLOR = "#67B7C0"
IFNGAMMA_POINT_EDGE_COLOR = "#3E8F97"
IFNGAMMA_FIT_COLOR = "#555555"

_IFNGAMMA_CONFIG_PATH = Path(__file__).parent / "ifngamma_config.yaml"
with _IFNGAMMA_CONFIG_PATH.open() as _fh:
    _IFNGAMMA_CFG = yaml.safe_load(_fh)
_IFNGAMMA_PLATE1_DIR = Path(_IFNGAMMA_CFG["plate1_dir"])
IFNGAMMA_H5AD = _IFNGAMMA_PLATE1_DIR / _IFNGAMMA_CFG["h5ad"]
IFNGAMMA_PEPTIDE_REPORT = _IFNGAMMA_PLATE1_DIR / _IFNGAMMA_CFG["peptide_report"]
IFNGAMMA_REPORT_PARQUET = _IFNGAMMA_PLATE1_DIR / _IFNGAMMA_CFG["report_parquet"]
IFNGAMMA_PROTEOME_REPORT = _IFNGAMMA_PLATE1_DIR / _IFNGAMMA_CFG["proteome_report"]
IFNGAMMA_PROTEOME_METADATA = _IFNGAMMA_PLATE1_DIR / _IFNGAMMA_CFG["proteome_metadata"]
IFNGAMMA_SCORE_COLUMN: str = _IFNGAMMA_CFG["score_column"]
IFNGAMMA_SCORE_THRESHOLD: float | None = _IFNGAMMA_CFG["score_threshold"]
IFNGAMMA_PEPTIDE_SUBSET: str = _IFNGAMMA_CFG["peptide_subset"]

HYDROPHOBIC_AAS = tuple("LFYWMIVA")
HLA_CLASS_I_GENES = ("HLA-A", "HLA-B", "HLA-C")
IFNGAMMA_ROW_LABELS = {
    "all": "All peptides",
    "no_alphanovo": "Reference peptides",
    "alphanovo": "AlphaNovo peptides",
}
IFNGAMMA_ROW_ORDER: tuple[str, ...] = ("no_alphanovo", "alphanovo")

FONT_TICK = 6
FONT_LABEL = 7
FONT_TITLE = 7
FONT_TABLE = 6
AXIS_LINE_COLOR = "#888888"
AXIS_LINE_WIDTH = 0.4

XSource = Literal["proteome_hla_class_i", "norm_factor"]
RowName = Literal["all", "no_alphanovo", "alphanovo"]
FitTerminus = Literal["C", "N", "both", "none"]


@dataclass(frozen=True)
class JaccardPlotData:
    """Data and rendering parameters for the bottom-right Jaccard panel."""

    pairwise: pd.DataFrame
    summary: pd.DataFrame
    title: str
    xticklabels: tuple[str, ...]
    ymin: float
    ymax: float
    yticks: tuple[float, ...]
    yticklabels: tuple[str, ...]
    comparison_order: tuple[str, ...]
    jitter_widths: dict[str, float]
    palette: dict[str, tuple[str, str]]
    point_opacities: dict[str, float]
    brackets: tuple[tuple[int, int, str], ...] = ()
    draw_y_break: bool = False


@dataclass(frozen=True)
class IFNgammaPanelData:
    """Long-form data for the bottom-left IFN-gamma hydrophobic-shift sub-grid."""

    records: pd.DataFrame
    rows: tuple[str, ...]
    fit_terminus: FitTerminus
    x_min: float
    x_max: float
    y_min: float
    y_max: float


def safe_allele_name(allele: str) -> str:
    """Return a filesystem-safe allele name."""
    return allele.replace("*", "").replace(":", "_")


def safe_plot_name(value: str) -> str:
    """Return a filesystem-safe identifier."""
    return "".join(char if char.isalnum() else "_" for char in value)


def style_axes(ax: plt.Axes) -> None:
    """Apply the figure-wide thin axis style."""
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS_LINE_COLOR)
        ax.spines[spine].set_linewidth(AXIS_LINE_WIDTH)
    ax.tick_params(axis="both", which="both", length=2, width=AXIS_LINE_WIDTH, pad=1.5, labelsize=FONT_TICK)


def write_count_csvs(counts: pd.DataFrame, models: list[str], data_dir: Path) -> None:
    """Write one binder-count CSV per allele."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for allele in A375_ALLELES:
        ordered = counts[counts["allele"] == allele].set_index("model").loc[models].reset_index()
        table = pd.DataFrame(
            {
                "Model": ordered["model"],
                "Binders": [str(int(value)) for value in ordered["n_binders"]],
                "Ratio": [f"{value:.1%}" for value in ordered["binder_ratio"]],
            }
        )
        table.to_csv(data_dir / f"{safe_allele_name(allele)}_counts.csv", index=False)


ALPHANOVO_CURVE_SOURCE_MODELS = {
    "10ms": "ms5_2207_e13",
    "3ms": MODEL_DIRS["AlphaNovo"].removeprefix("bench/"),
}


def load_curve_data(
    curve_input: Path,
    models: list[str],
    datasets: list[str],
) -> dict[tuple[str, str], pd.DataFrame]:
    """Load per-(model, dataset) binder-curve data from the combined TSV."""
    curve_df = pd.read_csv(curve_input, sep="\t")
    out: dict[tuple[str, str], pd.DataFrame] = {}
    for dataset in datasets:
        for model in models:
            source_model = ALPHANOVO_CURVE_SOURCE_MODELS[dataset] if model == "AlphaNovo" else model
            sub = curve_df[(curve_df["dataset"] == dataset) & (curve_df["model"] == source_model)].sort_values(
                "percentile"
            )
            if sub.empty:
                raise ValueError(f"No binder-curve rows for {source_model}/{dataset} in {curve_input}")
            out[(model, dataset)] = sub[["percentile", "n_binders", "binder_ratio"]].reset_index(drop=True)
    return out


def load_cached_counts(cached_dir: Path) -> pd.DataFrame:
    """Load precomputed per-allele binder counts from the cached stage-2 TSV.

    Mirrors the schema returned by :func:`load_binder_counts` so the logo panels can
    render from the cached aggregate instead of re-reading the raw peptide tables.
    """
    return pd.read_csv(cached_dir / "reference_binder_counts_unfiltered.tsv", sep="\t")


def deterministic_jitter(count: int, width: float, seed: int) -> list[float]:
    """Return deterministic jitter offsets centered around zero."""
    if count <= 1:
        return [0.0] * count
    offsets = [((index / (count - 1)) * 2.0 - 1.0) * width for index in range(count)]
    return [offsets[(index * 37 + seed) % count] for index in range(count)]


def summarize_pairwise_jaccards(pairwise: pd.DataFrame) -> pd.DataFrame:
    """Summarize pairwise Jaccard values by comparison group."""
    return (
        pairwise.groupby("comparison", as_index=False)
        .agg(
            n_pairs=("jaccard", "size"),
            mean_intersection=("intersection", "mean"),
            median_intersection=("intersection", "median"),
            mean_jaccard=("jaccard", "mean"),
            median_jaccard=("jaccard", "median"),
            mean_overlap_coefficient=("overlap_coefficient", "mean"),
            median_overlap_coefficient=("overlap_coefficient", "median"),
        )
        .sort_values("comparison")
    )


def well_from_report_run(run_name: str) -> str | None:
    """Extract the plate well ID from a DIA-NN run name."""
    match = re.search(r"HumanP1_\d+_([A-H][0-9]{1,2})(?:_|\.|$)", str(run_name))
    return match.group(1) if match else None


def replicate_from_report_run(run_name: str) -> int | None:
    """Extract the technical replicate index from a DIA-NN run name."""
    match = re.search(r"HumanP1_(\d+)_([A-H][0-9]{1,2})(?:_|\.|$)", str(run_name))
    return int(match.group(1)) if match else None


def load_run_filtered_sequences(
    score_report: Path,
    score_column: str,
    score_threshold: float | None,
    wells: set[str],
    allowed_peptides: set[str] | None,
) -> tuple[pd.DataFrame, dict[str, set[str]], dict[tuple[str, str], float]]:
    """Return per-DIA-run peptide sets, optionally filtered by score."""
    report = pd.read_parquet(
        score_report,
        columns=["Run", "Stripped.Sequence", "Decoy", "Precursor.Quantity", score_column],
    )
    report["well"] = report["Run"].map(well_from_report_run)
    report["technical_replicate"] = report["Run"].map(replicate_from_report_run)
    run_metadata = report[["Run", "well", "technical_replicate"]].drop_duplicates()
    run_metadata = run_metadata[run_metadata["well"].isin(wells) & run_metadata["technical_replicate"].notna()].copy()
    run_metadata["technical_replicate"] = run_metadata["technical_replicate"].astype(int)
    mask = (
        report["well"].isin(wells)
        & (report["Decoy"] == 0)
        & (report["Precursor.Quantity"].fillna(0) > 0)
        & report["Stripped.Sequence"].notna()
    )
    if score_threshold is not None:
        mask &= report[score_column] > score_threshold
    report = report[mask]
    if allowed_peptides is not None:
        report = report[report["Stripped.Sequence"].astype(str).isin(allowed_peptides)]
    per_run_peptide = (
        report.groupby(["Run", "well", "technical_replicate", "Stripped.Sequence"], as_index=False)[score_column]
        .max()
        .rename(columns={"Stripped.Sequence": "peptide", score_column: "score"})
    )
    detected_sequences = {
        str(run): set(group["peptide"].astype(str)) for run, group in per_run_peptide.groupby("Run", sort=False)
    }
    for run in run_metadata["Run"]:
        detected_sequences.setdefault(str(run), set())
    scores = {(str(row.Run), str(row.peptide)): float(row.score) for row in per_run_peptide.itertuples(index=False)}
    return run_metadata, detected_sequences, scores


def parse_protein_list(value: object) -> list[str]:
    """Parse protein annotations stored as Python-list strings."""
    if isinstance(value, list):
        return [str(item) for item in value]
    if pd.isna(value):
        return []
    text = str(value)
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return [text]
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    return [str(parsed)]


def is_alphanovo_identifier(protein_id: str) -> bool:
    """Return whether a protein identifier belongs to the AlphaNovo-only FASTA entries."""
    return "alphanovo" in protein_id.lower()


def load_ifngamma_allowed_peptides(peptide_report: Path, peptide_subset: str) -> set[str] | None:
    """Return the IFN-gamma peptide subset requested for Jaccard analysis."""
    if peptide_subset == "all":
        return None
    peptide_annotations = pd.read_csv(peptide_report, sep="\t", usecols=["sequence", "Proteins"])
    protein_lists = peptide_annotations["Proteins"].map(parse_protein_list)
    if peptide_subset in {"alphanovo", "alphanovo_any"}:
        mask = protein_lists.map(lambda proteins: any(is_alphanovo_identifier(protein) for protein in proteins))
        return set(peptide_annotations.loc[mask, "sequence"].astype(str))
    if peptide_subset in {"alphanovo_only", "an_only"}:
        mask = protein_lists.map(
            lambda proteins: bool(proteins) and all(is_alphanovo_identifier(protein) for protein in proteins)
        )
        return set(peptide_annotations.loc[mask, "sequence"].astype(str))
    raise ValueError(f"Unknown IFN-gamma peptide subset: {peptide_subset}")


def score_filter_label(score_threshold: float | None) -> str:
    """Return a file-safe label for the DIA-NN score filter."""
    if score_threshold is None:
        return "all_diann"
    threshold_label = f"{score_threshold:g}".replace(".", "_")
    return f"score_gt_{threshold_label}"


def jaccard_title(peptide_subset: str, score_column: str, score_threshold: float | None) -> str:
    """Return the panel title for an IFN-gamma Jaccard comparison."""
    subset_titles = {
        "all": "IFN-gamma DIA-NN",
        "alphanovo": "AN-containing DIA-NN",
        "alphanovo_any": "AN-containing DIA-NN",
        "alphanovo_only": "AN-only DIA-NN",
        "an_only": "AN-only DIA-NN",
    }
    title = subset_titles[peptide_subset]
    if score_threshold is None:
        return f"{title} sharing"
    score_label = "Q" if score_column == "Quantity.Quality" else score_column
    return f"{title} {score_label}>{score_threshold:g}"


def significance_stars(p_value: float) -> str:
    """Return GraphPad-style significance notation for a p-value."""
    if p_value < 1e-4:
        return "****"
    if p_value < 1e-3:
        return "***"
    if p_value < 1e-2:
        return "**"
    if p_value < 5e-2:
        return "*"
    return "n.s."


def format_p_value(p_value: float) -> str:
    """Return a compact p-value label with a trailing significance marker."""
    if p_value >= 0.001:
        base = f"p = {p_value:.3f}"
    else:
        base = f"p = {p_value:.1e}".replace("e-0", "e-").replace("e+0", "e+")
    return f"{base} {significance_stars(p_value)}"


def paired_sign_flip_permutation_p_value(
    deltas: pd.Series,
    n_permutations: int = 1_000_000,
    seed: int = 0,
) -> float:
    """Return a one-sided paired sign-flip permutation p-value for positive deltas."""
    values = deltas.dropna().astype(float)
    observed = float(values.mean())
    if (values > 0).all():
        return 1.0 / (2 ** len(values))

    rng = np.random.default_rng(seed)
    delta_values = values.to_numpy()
    extreme_count = 0
    batch_size = 100_000
    for batch_start in range(0, n_permutations, batch_size):
        batch_count = min(batch_size, n_permutations - batch_start)
        signs = rng.choice((-1.0, 1.0), size=(batch_count, len(delta_values)))
        permutation_statistics = (signs * delta_values).mean(axis=1)
        extreme_count += int(np.count_nonzero(permutation_statistics >= observed))
    return (extreme_count + 1) / (n_permutations + 1)


def pairwise_jaccard_row(
    run_a: pd.Series,
    run_b: pd.Series,
    sequences_a: set[str],
    sequences_b: set[str],
    comparison: str,
) -> dict[str, object]:
    """Return one pairwise Jaccard row for two DIA technical runs."""
    shared = sequences_a & sequences_b
    union = sequences_a | sequences_b
    min_size = min(len(sequences_a), len(sequences_b))
    return {
        "run_a": run_a.Run,
        "run_b": run_b.Run,
        "well_a": run_a.well,
        "well_b": run_b.well,
        "technical_replicate_a": int(run_a.technical_replicate),
        "technical_replicate_b": int(run_b.technical_replicate),
        "sample_a": run_a.sample_id,
        "sample_b": run_b.sample_id,
        "condition_a": run_a.condition,
        "condition_b": run_b.condition,
        "pair_a": int(run_a.pair_id),
        "pair_b": int(run_b.pair_id),
        "cell_line_a": run_a.cell_line,
        "cell_line_b": run_b.cell_line,
        "comparison": comparison,
        "intersection": len(shared),
        "union": len(union),
        "jaccard": len(shared) / len(union) if union else 0.0,
        "overlap_coefficient": len(shared) / min_size if min_size else 0.0,
    }


def build_ifngamma_jaccard_data(  # noqa: C901, PLR0913
    h5ad_path: Path,
    score_report: Path,
    peptide_report: Path,
    peptide_subset: str,
    score_column: str,
    score_threshold: float | None,
    data_dir: Path,
) -> JaccardPlotData:
    """Compute IFN-gamma technical-replicate vs case-control Jaccard data and write CSVs."""
    import scanpy as sc

    adata = sc.read_h5ad(h5ad_path, backed="r")
    obs = adata.obs.reset_index(names="sample_id")
    baseline = obs[obs["condition"] == "baseline"].copy()
    treated = obs[obs["condition"] == "treated"].copy()
    paired_ids = sorted(set(baseline["pair_id"]) & set(treated["pair_id"]))
    baseline = baseline[baseline["pair_id"].isin(paired_ids)]
    treated = treated[treated["pair_id"].isin(paired_ids)]
    paired_samples = pd.concat([baseline, treated], ignore_index=True)
    allowed_peptides = load_ifngamma_allowed_peptides(peptide_report, peptide_subset)
    run_metadata, detected_sequences, _scores = load_run_filtered_sequences(
        score_report,
        score_column,
        score_threshold,
        set(paired_samples["well"]),
        allowed_peptides,
    )
    run_metadata = run_metadata.merge(
        paired_samples[["well", "sample_id", "condition", "pair_id", "cell_line"]],
        on="well",
        how="inner",
    ).sort_values(["pair_id", "condition", "well", "technical_replicate"])

    pool_a_peptides: set[str] = set()
    for _, well_runs in run_metadata.groupby("well", sort=False):
        runs = list(well_runs["Run"].astype(str))
        for run_index, run_a in enumerate(runs):
            for run_b in runs[run_index + 1 :]:
                pool_a_peptides.update(detected_sequences[run_a] & detected_sequences[run_b])

    pooled_sequences = {run: peptides & pool_a_peptides for run, peptides in detected_sequences.items()}
    pairwise_rows: list[dict[str, object]] = []

    def add_comparison(run_a: pd.Series, run_b: pd.Series, comparison: str) -> None:
        sequences_a = pooled_sequences[str(run_a.Run)]
        sequences_b = pooled_sequences[str(run_b.Run)]
        pairwise_rows.append(pairwise_jaccard_row(run_a, run_b, sequences_a, sequences_b, comparison))

    for _, well_runs in run_metadata.groupby("well", sort=False):
        rows = [pd.Series(row._asdict()) for row in well_runs.itertuples(index=False)]
        for run_index, run_a in enumerate(rows):
            for run_b in rows[run_index + 1 :]:
                add_comparison(run_a, run_b, "technical")

    for pair_id in paired_ids:
        pair_runs = run_metadata[run_metadata["pair_id"] == pair_id]
        baseline_runs = [
            pd.Series(row._asdict()) for row in pair_runs[pair_runs["condition"] == "baseline"].itertuples(index=False)
        ]
        treated_runs = [
            pd.Series(row._asdict()) for row in pair_runs[pair_runs["condition"] == "treated"].itertuples(index=False)
        ]
        for run_a in baseline_runs:
            for run_b in treated_runs:
                add_comparison(run_a, run_b, "case_control")

    pairwise = pd.DataFrame(pairwise_rows)
    summary = summarize_pairwise_jaccards(pairwise)

    paired_summary = (
        pairwise.groupby(["pair_a", "cell_line_a", "comparison"], as_index=False)
        .agg(mean_jaccard=("jaccard", "mean"))
        .rename(columns={"pair_a": "pair_id", "cell_line_a": "cell_line"})
    )
    paired_wide = (
        paired_summary.pivot_table(index=["pair_id", "cell_line"], columns="comparison", values="mean_jaccard")
        .reset_index()
        .rename(columns={"technical": "technical_mean_jaccard", "case_control": "case_control_mean_jaccard"})
    )
    paired_wide["delta_technical_minus_case_control"] = (
        paired_wide["technical_mean_jaccard"] - paired_wide["case_control_mean_jaccard"]
    )
    permutation_p_value = paired_sign_flip_permutation_p_value(paired_wide["delta_technical_minus_case_control"])

    subset_label = safe_plot_name(peptide_subset)
    filter_label = score_filter_label(score_threshold)
    output_prefix = f"ifngamma_{subset_label}_{filter_label}_technical_vs_case_control_pool_b"
    data_dir.mkdir(parents=True, exist_ok=True)
    pairwise.to_csv(data_dir / f"{output_prefix}_pairwise.tsv", sep="\t", index=False)
    summary.to_csv(data_dir / f"{output_prefix}_summary.tsv", sep="\t", index=False)
    paired_wide.to_csv(data_dir / f"{output_prefix}_paired_summary.tsv", sep="\t", index=False)

    return _jaccard_plot_data(
        pairwise, summary, peptide_subset, score_column, score_threshold, format_p_value(permutation_p_value)
    )


def _jaccard_plot_data(  # noqa: PLR0913
    pairwise: pd.DataFrame,
    summary: pd.DataFrame,
    peptide_subset: str,
    score_column: str,
    score_threshold: float | None,
    p_value_label: str,
) -> JaccardPlotData:
    """Assemble the Jaccard panel, splitting technical replicates by treatment condition."""
    del p_value_label  # superseded by per-stratum brackets computed below
    pairwise = pairwise.copy()
    pairwise["subcomparison"] = [
        ("technical_untreated" if condition == "baseline" else "technical_ifng")
        if comparison == "technical"
        else "case_control"
        for comparison, condition in zip(pairwise["comparison"], pairwise["condition_a"], strict=False)
    ]
    order = ("technical_untreated", "technical_ifng", "case_control")
    sub_summary = (
        pairwise.groupby("subcomparison", as_index=False)["jaccard"]
        .mean()
        .rename(columns={"subcomparison": "comparison", "jaccard": "mean_jaccard"})
    )
    # paired (per cell-line) sign-flip p-value for each technical stratum vs case-control
    per_pair = pairwise.pivot_table(index="pair_a", columns="subcomparison", values="jaccard", aggfunc="mean")
    p_untreated = paired_sign_flip_permutation_p_value(
        (per_pair["technical_untreated"] - per_pair["case_control"]).dropna()
    )
    p_ifng = paired_sign_flip_permutation_p_value((per_pair["technical_ifng"] - per_pair["case_control"]).dropna())
    teal_light, teal, gray = "#7cc4cc", "#308b95", "#666666"
    return JaccardPlotData(
        pairwise=pairwise,
        summary=sub_summary,
        title=jaccard_title(peptide_subset, score_column, score_threshold),
        xticklabels=("Technical\nuntreated", "Technical\nIFN-$\\gamma$", "Case-\ncontrol"),
        ymin=0.15,
        ymax=0.90,
        yticks=(0.15, 0.3, 0.4, 0.5, 0.6, 0.7),
        yticklabels=("0", "0.3", "0.4", "0.5", "0.6", "0.7"),
        comparison_order=order,
        jitter_widths={"technical_untreated": 0.085, "technical_ifng": 0.085, "case_control": 0.11},
        palette={
            "technical_untreated": (teal_light, teal_light),
            "technical_ifng": (teal, teal),
            "case_control": (gray, gray),
        },
        point_opacities={"technical_untreated": 0.8, "technical_ifng": 0.8, "case_control": 0.45},
        brackets=((1, 2, significance_stars(p_ifng)), (0, 2, significance_stars(p_untreated))),
        draw_y_break=True,
    )


def load_ifngamma_jaccard_data(
    cached_dir: Path,
    peptide_subset: str,
    score_column: str,
    score_threshold: float | None,
) -> JaccardPlotData:
    """Load the Jaccard panel from cached stage-2 TSVs instead of the AnnData.

    Reads the ``*_pairwise.tsv`` and ``*_summary.tsv`` written by
    :func:`build_ifngamma_jaccard_data` and recomputes the (cheap, deterministic)
    paired sign-flip permutation p-value from the cached ``*_paired_summary.tsv``.
    """
    subset_label = safe_plot_name(peptide_subset)
    filter_label = score_filter_label(score_threshold)
    prefix = f"ifngamma_{subset_label}_{filter_label}_technical_vs_case_control_pool_b"
    pairwise = pd.read_csv(cached_dir / f"{prefix}_pairwise.tsv", sep="\t")
    summary = pd.read_csv(cached_dir / f"{prefix}_summary.tsv", sep="\t")
    paired = pd.read_csv(cached_dir / f"{prefix}_paired_summary.tsv", sep="\t")
    p_value = paired_sign_flip_permutation_p_value(paired["delta_technical_minus_case_control"])
    return _jaccard_plot_data(pairwise, summary, peptide_subset, score_column, score_threshold, format_p_value(p_value))


def sample_vector(values: object) -> np.ndarray:
    """Return a dense 1D sample vector from an AnnData matrix slice."""
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values).ravel()


def terminal_hydrophobic_shift(adata: ad.AnnData, terminus: Literal["N", "C"]) -> pd.Series:
    """Compute treated-minus-baseline hydrophobic terminal frequency shifts."""
    sequences = adata.var["sequence"].to_numpy()
    rows = []
    for pair_id in sorted(adata.obs["pair_id"].dropna().unique()):
        if pair_id == 10:
            continue
        pair_row: dict[str, float | int] = {"pair_id": pair_id}
        for condition in ("baseline", "treated"):
            mask = (adata.obs["pair_id"] == pair_id) & (adata.obs["condition"] == condition)
            if not mask.any():
                continue
            sample_id = adata.obs.index[mask][0]
            intensities = sample_vector(adata[sample_id, :].X)
            detected_sequences = sequences[intensities > 0]
            terminal_aas = [seq[-1 if terminus == "C" else 0] for seq in detected_sequences if seq]
            counts = Counter(terminal_aas)
            total = sum(counts.values())
            for amino_acid in AMINO_ACIDS:
                pair_row[f"{condition}_{amino_acid}"] = counts[amino_acid] / total * 100 if total else 0.0
        rows.append(pair_row)

    frequencies = pd.DataFrame(rows).set_index("pair_id")
    shifts = {
        pair_id: sum(
            frequencies.loc[pair_id, f"treated_{aa}"] - frequencies.loc[pair_id, f"baseline_{aa}"]
            for aa in HYDROPHOBIC_AAS
        )
        for pair_id in frequencies.index
    }
    return pd.Series(shifts, name="aa_class_shift")


def proteome_hla_class_i_upregulation(adata: ad.AnnData, proteome_report: Path, proteome_metadata: Path) -> pd.Series:
    """Return proteome HLA-A/B/C log2 fold-change per immunopeptidome pair."""
    proteome = pd.read_csv(proteome_report, sep="\t")
    metadata = pd.read_csv(proteome_metadata)
    sample_columns = [column for column in proteome.columns if column.endswith(".raw")]
    column_by_raw_name = {column.split("\\")[-1].removesuffix(".raw"): column for column in sample_columns}
    metadata["column"] = metadata["raw_name"].map(column_by_raw_name)
    metadata = metadata.dropna(subset=["column"])

    hla_proteins = proteome[proteome["Genes"].isin(HLA_CLASS_I_GENES)]
    hla_signal = hla_proteins[sample_columns].sum(axis=0, min_count=1).replace(0, np.nan)
    metadata["hla_signal"] = metadata["column"].map(hla_signal)

    fold_changes: dict[str, float] = {}
    for cell_line in metadata["cell_line"].dropna().unique():
        baseline = metadata[(metadata["cell_line"] == cell_line) & (metadata["treatment"] == "Untreated")]
        treated = metadata[(metadata["cell_line"] == cell_line) & (metadata["treatment"] == "IFNgamma")]
        baseline_signal = baseline["hla_signal"].dropna()
        treated_signal = treated["hla_signal"].dropna()
        if baseline_signal.empty or treated_signal.empty:
            continue
        fold_changes[cell_line] = float(np.log2(treated_signal.mean() / baseline_signal.mean()))

    values: dict[int, float] = {}
    for pair_id in sorted(adata.obs["pair_id"].dropna().unique()):
        if pair_id == 10:
            continue
        cell_line = adata.obs[adata.obs["pair_id"] == pair_id]["cell_line"].iloc[0]
        if cell_line in fold_changes:
            values[pair_id] = fold_changes[cell_line]
    return pd.Series(values, name="hla_upregulation")


def norm_factor_upregulation(adata: ad.AnnData) -> pd.Series:
    """Return treated-minus-baseline AnnData norm-factor shifts per pair."""
    values: dict[int, float] = {}
    for pair_id in sorted(adata.obs["pair_id"].dropna().unique()):
        if pair_id == 10:
            continue
        baseline = adata.obs[(adata.obs["pair_id"] == pair_id) & (adata.obs["condition"] == "baseline")]
        treated = adata.obs[(adata.obs["pair_id"] == pair_id) & (adata.obs["condition"] == "treated")]
        if baseline.empty or treated.empty:
            continue
        values[pair_id] = float(treated["norm_factor"].iloc[0] - baseline["norm_factor"].iloc[0])
    return pd.Series(values, name="hla_upregulation")


def subset_adata(adata: ad.AnnData, row_name: str) -> ad.AnnData:
    """Return the peptide subset for one plot row."""
    alphanovo_mask = adata.var["protein"].str.contains("alphanovo", case=False, na=False)
    if row_name == "all":
        return adata
    if row_name == "no_alphanovo":
        return adata[:, ~alphanovo_mask]
    return adata[:, alphanovo_mask]


def build_ifngamma_panel_data(  # noqa: PLR0913
    h5ad_path: Path,
    peptide_report: Path,
    proteome_report: Path,
    proteome_metadata: Path,
    rows: tuple[str, ...],
    x_source: XSource,
    fit_terminus: FitTerminus,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    data_dir: Path,
) -> IFNgammaPanelData:
    """Build long-form IFN-gamma panel data and write the combined TSV."""
    import scanpy as sc

    adata = sc.read_h5ad(h5ad_path)
    peptide_annotations = pd.read_csv(peptide_report, sep="\t", usecols=["sequence", "Proteins"])
    adata.var["protein"] = adata.var.index.map(
        dict(zip(peptide_annotations["sequence"], peptide_annotations["Proteins"], strict=False))
    )

    if x_source == "norm_factor":
        x_values = norm_factor_upregulation(adata)
    else:
        x_values = proteome_hla_class_i_upregulation(adata, proteome_report, proteome_metadata)
    pair_metadata = adata.obs.drop_duplicates("pair_id").set_index("pair_id")[["cell_line"]]

    records: list[dict[str, object]] = []
    for row_index, row_name in enumerate(rows):
        subset = subset_adata(adata, row_name)
        for terminus_index, terminus in enumerate(("N", "C")):
            y_values = terminal_hydrophobic_shift(subset, terminus)
            panel = pd.concat([x_values, y_values, pair_metadata], axis=1, join="inner").dropna()
            for pair_id, values in panel.iterrows():
                records.append(
                    {
                        "row": row_name,
                        "row_label": IFNGAMMA_ROW_LABELS[row_name],
                        "row_index": row_index,
                        "terminus": terminus,
                        "terminus_index": terminus_index,
                        "pair_id": int(pair_id),
                        "cell_line": values["cell_line"],
                        "hla_upregulation": float(values["hla_upregulation"]),
                        "aa_class_shift": float(values["aa_class_shift"]),
                    }
                )

    records_df = pd.DataFrame(records)
    data_dir.mkdir(parents=True, exist_ok=True)
    records_df.to_csv(data_dir / "ifngamma_hydrophobic.tsv", sep="\t", index=False)
    return IFNgammaPanelData(
        records=records_df,
        rows=rows,
        fit_terminus=fit_terminus,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )


def load_ifngamma_panel_data(  # noqa: PLR0913
    cached_dir: Path,
    rows: tuple[str, ...],
    fit_terminus: FitTerminus,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> IFNgammaPanelData:
    """Load IFN-gamma panel data from the cached hydrophobic TSV instead of the h5ad.

    The records carry the per-pair coordinates; the axis bounds and fit terminus are
    render parameters passed through from the CLI, exactly as in the build path.
    """
    records_df = pd.read_csv(cached_dir / "ifngamma_hydrophobic.tsv", sep="\t")
    return IFNgammaPanelData(
        records=records_df,
        rows=rows,
        fit_terminus=fit_terminus,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )


LOGO_LETTER_FONT = FontProperties(family="sans-serif", weight="bold")


def draw_logo_letter(  # noqa: PLR0913
    ax: plt.Axes,
    letter: str,
    x: float,
    y: float,
    width: float,
    height: float,
    color: str,
) -> None:
    """Render one amino-acid letter scaled to (width, height) at (x, y)."""
    text_path = TextPath((0, 0), letter, size=1, prop=LOGO_LETTER_FONT)
    bbox = text_path.get_extents()
    if bbox.width <= 0 or bbox.height <= 0:
        return
    transform = Affine2D().translate(-bbox.x0, -bbox.y0).scale(width / bbox.width, height / bbox.height).translate(x, y)
    ax.add_patch(PathPatch(transform.transform_path(text_path), facecolor=color, edgecolor="none", linewidth=0))


def plot_logo(
    ax: plt.Axes, info: pd.DataFrame, *, show_ylabel: bool, label_fs: float = FONT_LABEL, tick_fs: float = FONT_TICK
) -> None:
    """Render a sequence logo on `ax` from an information matrix."""
    positions = list(range(1, len(info) + 1))
    for position in positions:
        cumulative = 0.0
        ordered_aas = sorted(AMINO_ACIDS, key=lambda aa: info.iloc[position - 1][aa])
        for amino_acid in ordered_aas:
            height_bits = float(info.iloc[position - 1][amino_acid])
            if height_bits < MIN_LETTER_HEIGHT_BITS:
                continue
            draw_logo_letter(
                ax,
                amino_acid,
                position - LETTER_WIDTH / 2,
                cumulative,
                LETTER_WIDTH,
                height_bits,
                AA_COLORS[amino_acid],
            )
            cumulative += height_bits
    ax.set_xlim(0.5, 9.5)
    ax.set_ylim(0, Y_MAX_BITS)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(position) for position in positions])
    ax.set_yticks([0, 2, 4])
    if show_ylabel:
        ax.set_yticklabels(["0", "2", "4"])
        ax.set_ylabel("bits", fontsize=label_fs)
    else:
        ax.set_yticklabels([])
    style_axes(ax)
    ax.tick_params(axis="both", labelsize=tick_fs)


def plot_counts_table(ax: plt.Axes, counts: pd.DataFrame, models: list[str], table_fs: float = FONT_TABLE) -> None:
    """Render the per-allele binder-count table beneath one logo.

    Model identity is a colour swatch (matching the binder-curve legend) instead of a wide
    name column, so the counts and ratios stay legible at the small on-page size.
    """
    ordered = counts.set_index("model").loc[models].reset_index()
    binder_counts = ordered["n_binders"].astype(int)
    best_count_idx = binder_counts.idxmax()
    runner_up_count_idx = binder_counts.drop(best_count_idx).idxmax()

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    n_rows = len(ordered)
    # One "count (ratio)" string per row, swatch keyed to the shared legend. Rows are spread
    # evenly across the cell so the line spacing scales with the (variable) cell height -- no
    # overlap however short the cell gets. No header: the caption gives "per-model binder
    # counts and ratios".
    top, bottom = 0.74, 0.26  # rows span a smaller band -> less whitespace between lines
    row_ys = [top - (top - bottom) * i / (n_rows - 1) for i in range(n_rows)] if n_rows > 1 else [0.5]
    swatch_h = (top - bottom) / n_rows * 0.55
    swatch_x, swatch_w = 0.03, 0.10  # swatch occupies x in [0.03, 0.13]
    x_text = 0.18  # number is LEFT-aligned starting past the swatch -> can never overlap it
    for i, row in enumerate(ordered.itertuples(index=False)):
        y = row_ys[i]
        ax.add_patch(
            Rectangle(
                (swatch_x, y - swatch_h / 2), swatch_w, swatch_h, facecolor=EDGE_COLORS[row.model], edgecolor="none"
            )
        )
        ax.text(
            x_text,
            y,
            f"{int(row.n_binders):,} ({row.binder_ratio:.1%})",
            ha="left",
            va="center",
            fontsize=table_fs,
            fontweight="bold" if i == best_count_idx else "normal",
            fontstyle="italic" if i == runner_up_count_idx else "normal",
        )


def plot_curve_axis(  # noqa: PLR0913
    ax: plt.Axes,
    curves: dict[tuple[str, str], pd.DataFrame],
    models: list[str],
    dataset: str,
    metric: str,
    ylabel: str,
    *,
    show_ylabel: bool,
    show_xlabel: bool,
    show_title: bool,
    show_xticklabels: bool = True,
    label_fs: float = FONT_LABEL,
    title_fs: float = FONT_TITLE,
    tick_fs: float = FONT_TICK,
) -> None:
    """Plot one binder-curve axis (one metric for one dataset)."""
    for model in models:
        sub = curves[(model, dataset)]
        sns.lineplot(data=sub, x="percentile", y=metric, color=EDGE_COLORS[model], linewidth=0.9, ax=ax, legend=False)
    ax.set_xlabel("")  # seaborn auto-labels the axes; clear and set explicitly below
    ax.set_ylabel("")
    ax.set_xlim(0, 100)
    ax.invert_xaxis()
    ax.set_xticks([100, 50, 0])
    if metric == "n_binders":
        ax.set_ylim(0, 65000)
        ax.set_yticks([0, 20000, 40000, 60000])
        ax.set_yticklabels(["0", "2", "4", "6"] if show_ylabel else [])
        if show_ylabel:
            ax.set_ylabel("Binder count ($10^4$)", fontsize=label_fs)
    else:
        ax.set_ylim(0, 0.9)
        ax.set_yticks([0, 0.3, 0.6, 0.9])
        ax.set_yticklabels(["0", "0.3", "0.6", "0.9"] if show_ylabel else [])
        if show_ylabel:
            ax.set_ylabel(ylabel, fontsize=label_fs)
    if show_xlabel:
        ax.set_xlabel("Confidence percentile cutoff", fontsize=label_fs)
    if not show_xticklabels:
        ax.set_xticklabels([])
    if show_title:
        ax.set_title(dataset, fontsize=title_fs, weight="bold", pad=2)
    ax.grid(visible=True, which="major", color="#dddddd", linewidth=0.3)
    ax.set_axisbelow(True)
    style_axes(ax)
    ax.tick_params(axis="both", labelsize=tick_fs)


def pearson_correlation(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Return the Pearson correlation coefficient and two-sided p-value."""
    result = pearsonr(x.to_numpy(dtype=float), y.to_numpy(dtype=float))
    return float(result.statistic), float(result.pvalue)


def plot_ifngamma_panel(  # noqa: PLR0913
    ax: plt.Axes,
    panel: pd.DataFrame,
    terminus: str,
    row_label: str,
    panel_data: IFNgammaPanelData,
    *,
    show_xlabel: bool,
    show_ylabel: bool,
    show_title: bool,
    show_row_label: bool,
    label_fs: float = FONT_LABEL,
    tick_fs: float = FONT_TICK,
    annot_fs: float = FONT_TICK,
    title_fs: float = FONT_TITLE,
) -> None:
    """Plot one IFN-gamma scatter panel (one terminus x one row)."""
    ax.scatter(
        panel["hla_upregulation"],
        panel["aa_class_shift"],
        s=8,
        facecolor=IFNGAMMA_POINT_COLOR,
        edgecolor=IFNGAMMA_POINT_EDGE_COLOR,
        linewidth=0.4,
        alpha=0.85,
    )
    ax.axhline(0, color="#cccccc", linewidth=0.4, zorder=0)
    if panel_data.fit_terminus in ("both", terminus):
        slope, intercept = np.polyfit(panel["hla_upregulation"], panel["aa_class_shift"], deg=1)
        domain = np.array([panel["hla_upregulation"].min(), panel["hla_upregulation"].max()])
        ax.plot(domain, slope * domain + intercept, color=IFNGAMMA_FIT_COLOR, linewidth=0.6, linestyle="--")
    correlation, p_value = pearson_correlation(panel["hla_upregulation"], panel["aa_class_shift"])
    ax.text(
        0.04,
        0.96,
        f"r = {correlation:.2f}\n{format_p_value(p_value)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=annot_fs,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.2},
    )
    ax.set_xlim(panel_data.x_min, panel_data.x_max)
    ax.set_ylim(panel_data.y_min, panel_data.y_max)
    ax.set_xticks([-0.5, 0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_yticks([-10, -5, 0, 5, 10, 15, 20])
    if show_title:
        ax.set_title(f"{terminus}-terminus,\nHydrophobic", fontsize=title_fs, weight="bold", pad=2, linespacing=0.95)
    if show_xlabel:
        ax.set_xlabel("HLA upregulation (log2 FC)", fontsize=label_fs)
    else:
        ax.set_xticklabels([])
    if not show_ylabel:
        ax.set_yticklabels([])
    if show_row_label:
        ax.text(
            -0.32,
            0.5,
            row_label,
            transform=ax.transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=label_fs,
        )
    style_axes(ax)
    ax.tick_params(axis="both", labelsize=tick_fs)


def plot_jaccard(ax: plt.Axes, jaccard_data: JaccardPlotData) -> None:
    """Plot the bottom-right pairwise-Jaccard panel."""
    x_positions = {comparison: float(index) for index, comparison in enumerate(jaccard_data.comparison_order)}
    for seed, (comparison, x_center) in enumerate(x_positions.items()):
        subset = jaccard_data.pairwise[jaccard_data.pairwise["subcomparison"] == comparison]
        offsets = deterministic_jitter(len(subset), jaccard_data.jitter_widths[comparison], seed)
        face, edge = jaccard_data.palette[comparison]
        ax.scatter(
            [x_center + offset for offset in offsets],
            subset["jaccard"].to_numpy(),
            s=8,
            facecolor=face,
            edgecolor=edge,
            linewidth=0.3,
            alpha=jaccard_data.point_opacities[comparison],
        )
    for row in jaccard_data.summary.itertuples(index=False):
        if row.comparison not in x_positions:
            continue
        x_center = x_positions[row.comparison]
        ax.plot(
            [x_center - 0.17, x_center + 0.17],
            [row.mean_jaccard, row.mean_jaccard],
            color="black",
            linewidth=0.9,
        )
    y_range = jaccard_data.ymax - jaccard_data.ymin
    data_top = max(jaccard_data.yticks)
    for level, (left_idx, right_idx, label) in enumerate(jaccard_data.brackets):
        base = data_top + (0.03 + 0.09 * level) * y_range
        bar = base + 0.04 * y_range
        ax.plot([left_idx, left_idx, right_idx, right_idx], [base, bar, bar, base], color="#999999", linewidth=0.4)
        ax.text(
            (left_idx + right_idx) / 2.0,
            bar + 0.004 * y_range,
            label,
            ha="center",
            va="bottom",
            fontsize=FONT_TICK,
            color="#555555",
        )
    if jaccard_data.draw_y_break:
        y_range = jaccard_data.ymax - jaccard_data.ymin
        for break_offset in (0.060, 0.085):
            y0 = jaccard_data.ymin + break_offset * y_range
            y1 = jaccard_data.ymin + (break_offset + 0.040) * y_range
            ax.plot(
                [-0.625, -0.575],
                [y0, y1],
                color="#a0a0a0",
                linewidth=0.45,
                clip_on=False,
            )
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(jaccard_data.ymin, jaccard_data.ymax)
    ax.set_xticks(list(range(len(jaccard_data.comparison_order))))
    ax.set_xticklabels(list(jaccard_data.xticklabels))
    ax.set_yticks(list(jaccard_data.yticks))
    ax.set_yticklabels(list(jaccard_data.yticklabels))
    ax.set_ylabel("Pairwise Jaccard index", fontsize=FONT_LABEL)
    ax.set_title(jaccard_data.title, fontsize=FONT_TITLE, weight="bold", pad=2)
    style_axes(ax)


ALL_PANELS = ("combined", "ifngamma", "jaccard")


def _save_panel(fig: plt.Figure, output_dir: Path, stem: str, formats: tuple[str, ...]) -> None:
    """Save one standalone panel in each requested vector/raster format."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.15)
    for fmt in formats:
        rendered_path = output_dir / f"{stem}.{fmt}"
        fig.savefig(rendered_path, dpi=400, bbox_inches="tight", pad_inches=0.02)
        logger.info(f"Saved {rendered_path}")
    plt.close(fig)


def _clean_panel_outputs(output_dir: Path) -> None:
    """Remove previous standalone panel image files from ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("*.pdf", "*.png", "*.svg"):
        for old_path in output_dir.glob(suffix):
            old_path.unlink()


def _render_logo_grid(parent: SubFigure, counts: pd.DataFrame | None, models: list[str], reference_dir: Path) -> None:
    """Panel a: a 2x3 grid of per-allele sequence logos above their binder-count tables."""
    # One sub-figure per allele; logo plot and table share the same x-extent (equal width),
    # at fixed positions so editing the table never reflows the logos. The logo sits slightly
    # below the cell top so the bold panel letter "a" clears the first logo's top y-tick.
    logo_x, logo_w = 0.18, 0.80
    logo_cells = parent.subfigures(2, 3, wspace=0.01, hspace=0.02)
    for idx, allele in enumerate(A375_ALLELES):
        block, col = divmod(idx, 3)
        cell = logo_cells[block, col]
        logo_ax = cell.add_axes((logo_x, 0.46, logo_w, 0.45))
        table_ax = cell.add_axes((logo_x, 0.02, logo_w, 0.40))
        logo_ax.set_title(display_allele(allele), fontsize=6, weight="bold", pad=1.5)
        plot_logo(
            logo_ax,
            reference_information_matrix(allele, reference_dir),
            show_ylabel=(col == 0),
            label_fs=5.5,
            tick_fs=5,
        )
        plot_counts_table(table_ax, counts[counts["allele"] == allele], models, table_fs=6.5)
    parent.text(0.0, 1.0, "a", fontsize=9, fontweight="bold", va="top", ha="left")


def render_individual_panels(  # noqa: C901, PLR0913
    output_dir: Path,
    models: list[str],
    datasets: list[str],
    counts: pd.DataFrame | None,
    curves: dict[tuple[str, str], pd.DataFrame] | None,
    reference_dir: Path,
    ifngamma_data: IFNgammaPanelData | None,
    jaccard_data: JaccardPlotData | None,
    wanted: set[str],
    formats: tuple[str, ...],
) -> None:
    """Render the requested standalone panels for manual downstream assembly."""
    apply_style()
    if set(wanted) == set(ALL_PANELS):
        _clean_panel_outputs(output_dir)

    if "ifngamma" in wanted:
        for row_name in ifngamma_data.rows:
            for terminus in ("N", "C"):
                fig, ax = plt.subplots(figsize=(2.15, 1.75))
                panel = ifngamma_data.records[
                    (ifngamma_data.records["row"] == row_name) & (ifngamma_data.records["terminus"] == terminus)
                ]
                plot_ifngamma_panel(
                    ax,
                    panel,
                    terminus,
                    IFNGAMMA_ROW_LABELS[row_name],
                    ifngamma_data,
                    show_xlabel=True,
                    show_ylabel=True,
                    show_title=False,
                    show_row_label=False,
                    label_fs=9,
                    tick_fs=8,
                    annot_fs=9,  # larger than the 7/6 default (panel is ~0.5x scaled in LaTeX)
                )
                ax.set_title(
                    f"{IFNGAMMA_ROW_LABELS[row_name]} · {terminus}-terminus",
                    fontsize=8,
                    weight="bold",
                    pad=2,
                )
                _save_panel(fig, output_dir, f"panel_ifngamma_{safe_plot_name(row_name)}_{terminus.lower()}", formats)

    if "jaccard" in wanted:
        fig, ax = plt.subplots(figsize=(2.20, 1.85))
        plot_jaccard(ax, jaccard_data)
        _save_panel(fig, output_dir, "panel_jaccard", formats)

    if "combined" in wanted:
        # The WHOLE of Fig 2 as one figure, rendered 1:1 at ~\textwidth (\includegraphics unscaled)
        # so every panel's fonts share one scale. Stacked rows: a (placeholder), b|c (logos / binder
        # curves), shared model legend, d|e (IFN-gamma / Jaccard).
        fig_w = (
            0.965 * 372.0 / 72.27
        )  # slightly under \textwidth so the tight-bbox export (which adds the edge labels) still fits
        fig = plt.figure(figsize=(fig_w, fig_w * 1.10), layout="constrained")
        sf_bc, sf_leg, sf_dark, sf_de = fig.subfigures(4, 1, height_ratios=[2.75, 0.12, 0.8, 2.75], hspace=0.0)

        # a | b -- benchmark: sequence logos (a) and binder-recovery curves (b)
        sf_b, sf_c = sf_bc.subfigures(1, 2, width_ratios=[0.60, 0.40], wspace=0.0)

        # a -- per-allele sequence logos with binder-count tables
        _render_logo_grid(sf_b, counts, models, reference_dir)

        # b -- binder-recovery curves (count / ratio x 10ms / 3ms)
        grid_curves = sf_c.add_gridspec(2, 2, hspace=0.05, wspace=0.0375)
        curve_axes = [[sf_c.add_subplot(grid_curves[r, c]) for c in range(2)] for r in range(2)]
        for col, dataset in enumerate(datasets[:2]):
            plot_curve_axis(
                curve_axes[0][col],
                curves,
                models,
                dataset,
                "n_binders",
                "",
                show_ylabel=(col == 0),
                show_xlabel=False,
                show_xticklabels=False,
                show_title=True,
                label_fs=7,
                title_fs=7,
                tick_fs=6,
            )
            plot_curve_axis(
                curve_axes[1][col],
                curves,
                models,
                dataset,
                "binder_ratio",
                "Binder ratio",
                show_ylabel=(col == 0),
                show_xlabel=False,
                show_xticklabels=True,
                show_title=False,
                label_fs=7,
                title_fs=7,
                tick_fs=6,
            )
        sf_c.supxlabel("Confidence percentile cutoff", fontsize=7)
        sf_c.align_ylabels([curve_axes[0][0], curve_axes[1][0]])
        sf_c.text(0.14, 0.99, "b", fontsize=9, fontweight="bold", va="top", ha="left")

        # shared model legend (keys both the curve colours and the table swatches)
        legend_handles = [plt.Line2D([0], [0], color=EDGE_COLORS[m], linewidth=1.6, label=m) for m in models]
        sf_leg.legend(
            handles=legend_handles,
            loc="center",
            ncol=len(models),
            frameon=False,
            fontsize=6.5,
            handlelength=1.4,
            handletextpad=0.5,
            columnspacing=1.8,
        )

        # c -- dark-proteome discovery placeholder (gray box), directly below the benchmark
        ax_c = sf_dark.add_axes((0.0, 0.0, 1.0, 1.0))
        ax_c.axis("off")
        ax_c.add_patch(
            Rectangle(
                (0.015, 0.08), 0.97, 0.84, facecolor="#f2f2f2", edgecolor="#c0c0c0", lw=0.5, transform=ax_c.transAxes
            )
        )
        ax_c.text(
            0.5,
            0.5,
            "Dark-proteome HLA ligand discovery (placeholder).\n"
            "1,069 AlphaNovo/Peptide-PRISM ligands (1% FDR, 3 cell lines)\n"
            "across sORF, 5'/3' UTR, ncRNA, off-frame and intergenic categories.\n"
            "Panel to be added.",
            transform=ax_c.transAxes,
            ha="center",
            va="center",
            fontsize=6,
            style="italic",
            color="#666666",
            linespacing=1.35,
        )
        sf_dark.text(0.005, 0.99, "c", fontsize=9, fontweight="bold", va="top", ha="left")

        # d | e
        sf_d, sf_e = sf_de.subfigures(1, 2, width_ratios=[0.58, 0.42], wspace=0.02)

        # d -- IFN-gamma hydrophobic-shift 2x2 (rows = reference / AlphaNovo, cols = N / C terminus)
        grid_ifn = sf_d.add_gridspec(2, 2, hspace=0.0, wspace=0.02)
        ifn_rows = list(ifngamma_data.rows)
        for r, row_name in enumerate(ifn_rows):
            for c, terminus in enumerate(("N", "C")):
                ax_ifn = sf_d.add_subplot(grid_ifn[r, c])
                panel = ifngamma_data.records[
                    (ifngamma_data.records["row"] == row_name) & (ifngamma_data.records["terminus"] == terminus)
                ]
                plot_ifngamma_panel(
                    ax_ifn,
                    panel,
                    terminus,
                    IFNGAMMA_ROW_LABELS[row_name],
                    ifngamma_data,
                    show_xlabel=(r == len(ifn_rows) - 1),
                    show_ylabel=(c == 0),
                    show_title=(r == 0),
                    show_row_label=(c == 0),
                    label_fs=7,
                    tick_fs=6,
                    annot_fs=6.5,
                    title_fs=7,
                )
        sf_d.text(0.0, 0.99, "d", fontsize=9, fontweight="bold", va="top", ha="left")

        # e -- pairwise Jaccard
        ax_e = sf_e.add_subplot(1, 1, 1)
        plot_jaccard(ax_e, jaccard_data)
        sf_e.text(0.0, 0.99, "e", fontsize=9, fontweight="bold", va="top", ha="left")

        output_dir.mkdir(parents=True, exist_ok=True)
        for fmt in formats:
            out_path = output_dir / f"panel_fig2.{fmt}"
            # bbox_inches="tight" keeps the manually-placed edge labels (logo titles, "Bits",
            # IFN-gamma row labels) from being clipped; fonts stay at their absolute pt size,
            # so the natural-size \includegraphics in LaTeX preserves the 1:1 sizing.
            fig.savefig(out_path, dpi=400, bbox_inches="tight", pad_inches=0.02)
            logger.info(f"Saved {out_path}")
        plt.close(fig)


@app.command()
def main(  # noqa: PLR0913
    output_dir: Path = typer.Option(
        FIGURE_DATA_DIR / "reference_binder_counts_unfiltered_panels",
        "--output-dir",
        help="Directory for standalone panel PDF/PNG files.",
    ),
    counts_output: Path | None = typer.Option(None, "--counts-output", help="Optional combined counts TSV path."),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Directory for intermediate CSV/TSV files."),
    root: Path = typer.Option(BINDER_RECOVERY_DIR, "--root", help="Root directory with per-model binder outputs."),
    curve_input: Path | None = typer.Option(None, "--curve-input", help="Optional combined binder-curve TSV path."),
    jaccard_h5ad: Path = typer.Option(IFNGAMMA_H5AD, "--jaccard-h5ad", help="IFN-gamma AnnData for Jaccard analysis."),
    jaccard_score_report: Path = typer.Option(
        IFNGAMMA_REPORT_PARQUET, "--jaccard-score-report", help="DIA-NN report.parquet for IFN-gamma Jaccard filtering."
    ),
    jaccard_peptide_report: Path = typer.Option(
        IFNGAMMA_PEPTIDE_REPORT, "--jaccard-peptide-report", help="Peptide annotation table for IFN-gamma analysis."
    ),
    jaccard_peptide_subset: str = typer.Option(
        IFNGAMMA_PEPTIDE_SUBSET, "--jaccard-peptide-subset", help="IFN-gamma peptide subset for Jaccard analysis."
    ),
    jaccard_score_column: str = typer.Option(
        IFNGAMMA_SCORE_COLUMN, "--jaccard-score-column", help="DIA-NN report column used as the peptide score."
    ),
    jaccard_score_threshold: float | None = typer.Option(
        IFNGAMMA_SCORE_THRESHOLD, "--jaccard-score-threshold", help="Optional minimum DIA-NN score."
    ),
    ifngamma_h5ad: Path = typer.Option(
        IFNGAMMA_H5AD, "--ifngamma-h5ad", help="IFN-gamma AnnData for hydrophobic panels."
    ),
    ifngamma_peptide_report: Path = typer.Option(
        IFNGAMMA_PEPTIDE_REPORT, "--ifngamma-peptide-report", help="Peptide report for hydrophobic-shift panels."
    ),
    ifngamma_proteome_report: Path = typer.Option(
        IFNGAMMA_PROTEOME_REPORT, "--ifngamma-proteome-report", help="Proteome protein-group matrix."
    ),
    ifngamma_proteome_metadata: Path = typer.Option(
        IFNGAMMA_PROTEOME_METADATA, "--ifngamma-proteome-metadata", help="Proteome sample metadata."
    ),
    ifngamma_x_source: XSource = typer.Option(
        "proteome_hla_class_i", "--ifngamma-x-source", help="HLA upregulation signal source."
    ),
    ifngamma_fit_terminus: FitTerminus = typer.Option(
        "C", "--ifngamma-fit-terminus", help="Terminus panels that receive dashed linear fits."
    ),
    ifngamma_x_min: float = typer.Option(-0.15, "--ifngamma-x-min"),
    ifngamma_x_max: float = typer.Option(2.50, "--ifngamma-x-max"),
    ifngamma_y_min: float = typer.Option(-12.0, "--ifngamma-y-min"),
    ifngamma_y_max: float = typer.Option(20.0, "--ifngamma-y-max"),
    reference_dir: Path = typer.Option(
        REFERENCE_DIR, "--reference-dir", help="Directory with DTU reference .mat files."
    ),
    dataset: list[str] | None = typer.Option(None, "--dataset", help="Dataset(s) to include."),
    model: list[str] | None = typer.Option(None, "--model", help="Model(s) to include."),
    cached_dir: Path | None = typer.Option(
        None,
        "--cached-dir",
        help="Render from cached stage-2 TSVs in this directory (counts, IFN-gamma, Jaccard, binder curve) "
        "instead of rebuilding from the upstream h5ad/peptide tables. Enables offline recompilation.",
    ),
    formats: str = typer.Option("pdf,png", "--formats", help="Comma-separated output formats (e.g. pdf,svg,png)."),
    only: str = typer.Option(
        "all", "--panels", help=f"Subset to render: comma list of {','.join(ALL_PANELS)} (default all)."
    ),
) -> None:
    """Render standalone HLA panels with no composite figure assembly."""
    datasets = dataset or list(DEFAULT_DATASETS)
    models = model or list(DEFAULT_MODELS)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = data_dir or output_dir.parent / "data"
    fmts = tuple(f.strip().lstrip(".") for f in formats.split(",") if f.strip())
    wanted = (
        set(ALL_PANELS)
        if only.strip().lower() == "all"
        else {panel.strip().lower() for panel in only.split(",") if panel.strip()}
    )
    unknown = wanted - set(ALL_PANELS)
    if unknown:
        raise typer.BadParameter(f"Unknown panel(s) {sorted(unknown)}; choose from {list(ALL_PANELS)}.")

    counts = curves = ifngamma_data = jaccard_data = None

    if "combined" in wanted:
        if cached_dir is not None:
            counts = load_cached_counts(cached_dir)
        else:
            counts = load_binder_counts(root, models, datasets, A375_ALLELES, None)
            counts_path = counts_output or output_dir.parent / "reference_binder_counts_unfiltered.tsv"
            counts_path.parent.mkdir(parents=True, exist_ok=True)
            counts.to_csv(counts_path, sep="\t", index=False)
            write_count_csvs(counts, models, csv_dir)

    if "combined" in wanted:
        curve_source = curve_input or (cached_dir or root) / "binder_curve.tsv"
        curves = load_curve_data(curve_source, models, datasets)

    if "jaccard" in wanted or "combined" in wanted:
        if cached_dir is not None:
            jaccard_data = load_ifngamma_jaccard_data(
                cached_dir, jaccard_peptide_subset, jaccard_score_column, jaccard_score_threshold
            )
        else:
            jaccard_data = build_ifngamma_jaccard_data(
                jaccard_h5ad,
                jaccard_score_report,
                jaccard_peptide_report,
                jaccard_peptide_subset,
                jaccard_score_column,
                jaccard_score_threshold,
                csv_dir,
            )

    if "ifngamma" in wanted or "combined" in wanted:
        if cached_dir is not None:
            ifngamma_data = load_ifngamma_panel_data(
                cached_dir,
                IFNGAMMA_ROW_ORDER,
                ifngamma_fit_terminus,
                ifngamma_x_min,
                ifngamma_x_max,
                ifngamma_y_min,
                ifngamma_y_max,
            )
        else:
            ifngamma_data = build_ifngamma_panel_data(
                ifngamma_h5ad,
                ifngamma_peptide_report,
                ifngamma_proteome_report,
                ifngamma_proteome_metadata,
                IFNGAMMA_ROW_ORDER,
                ifngamma_x_source,
                ifngamma_fit_terminus,
                ifngamma_x_min,
                ifngamma_x_max,
                ifngamma_y_min,
                ifngamma_y_max,
                csv_dir,
            )

    render_individual_panels(
        output_dir, models, datasets, counts, curves, reference_dir, ifngamma_data, jaccard_data, wanted, fmts
    )


if __name__ == "__main__":
    app()
