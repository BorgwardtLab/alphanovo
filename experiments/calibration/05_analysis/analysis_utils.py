"""Shared utilities for benchmark analysis.

Consolidates data loading, normalization, constants, plot styling, and
table export used by run_all.py.  Strategy-agnostic: automatically discovers
which calibration strategies have run and loads their outputs.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

# Import from the calibration common module
_CALIBRATION_DIR = str(Path(__file__).resolve().parent.parent / "03_calibration")
if _CALIBRATION_DIR not in sys.path:
    sys.path.insert(0, _CALIBRATION_DIR)
from common import (  # noqa: E402
    dataset_paths,
    normalize_sequence,
)

# ---------------------------------------------------------------------------
# Calibration strategies
# ---------------------------------------------------------------------------

# Maps strategy key -> column name in its all_calibrated.csv.
# Output dirs follow the pattern: ``{strategy_key}_{model}/all_calibrated.csv``.
STRATEGIES: dict[str, str] = {
    "winnow_prosit": "winnow_prosit_calibrated",
    "winnow_ptcm": "winnow_ptcm_calibrated",
    "tabpfn_prosit": "tabpfn_prosit_calibrated",
    "tabpfn_ptcm": "tabpfn_ptcm_calibrated",
}

STRATEGY_LABELS: dict[str, str] = {
    "winnow_prosit": "Winnow-Prosit",
    "winnow_ptcm": "Winnow-PTCM",
    "tabpfn_prosit": "TabPFN-Prosit",
    "tabpfn_ptcm": "TabPFN-PTCM",
}

STRATEGY_COLORS: dict[str, str] = {
    "winnow_prosit": "#009E73",  # Okabe-Ito green
    "winnow_ptcm": "#E69F00",  # Okabe-Ito orange
    "tabpfn_prosit": "#56B4E9",  # Okabe-Ito sky blue
    "tabpfn_ptcm": "#D55E00",  # Okabe-Ito vermillion
}

STRATEGY_LINESTYLES: dict[str, str | tuple] = {
    "winnow_prosit": "--",
    "winnow_ptcm": "-.",
    "tabpfn_prosit": (0, (3, 1, 1, 1)),
    "tabpfn_ptcm": ":",
}

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------

# Okabe-Ito colorblind-safe palette
ALPHANOVO_COLOR = "#0072B2"  # Okabe-Ito blue
INSTANOVO_COLOR = "#CC79A7"  # Okabe-Ito purple/pink
ROPE_COLOR = "#F0E442"  # Okabe-Ito yellow
MATCH_COLOR = "#009E73"  # Okabe-Ito green
NOMATCH_COLOR = "#D55E00"  # Okabe-Ito vermillion
GRAY_COLOR = "#000000"  # Okabe-Ito black

# Feature columns for discrimination analysis (13 calibration features).
# delta_mass_ppm excluded: non-discriminative for constrained-decoding models.
FEATURE_COLUMNS: list[str] = [
    "confidence",
    "sequence_coverage",
    "pif",
    "spectral_angle",
    "is_missing_spectral",
    "chimeric_sequence_coverage",
    "chimeric_pif",
    "is_missing_chimeric",
    "irt_error",
    "is_missing_irt",
    "margin",
    "median_margin",
    "entropy",
]

# Feature categories for color-coding in discrimination plot
FEATURE_CATEGORIES: dict[str, str] = {
    "confidence": "model",
    "margin": "model",
    "median_margin": "model",
    "entropy": "model",
    "sequence_coverage": "spectral",
    "pif": "spectral",
    "spectral_angle": "spectral",
    "is_missing_spectral": "spectral",
    "chimeric_sequence_coverage": "spectral",
    "chimeric_pif": "spectral",
    "is_missing_chimeric": "spectral",
    "irt_error": "retention",
    "is_missing_irt": "retention",
}

CATEGORY_COLORS: dict[str, str] = {
    "model": "#0072B2",  # Okabe-Ito blue
    "spectral": "#009E73",  # Okabe-Ito green
    "retention": "#E69F00",  # Okabe-Ito orange
}


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkData:
    """Loaded and normalized benchmark datasets.

    Attributes
    ----------
    alphanovo : pd.DataFrame
        AlphaNovo predictions with columns: raw_score, normalized_seq,
        has_search_result, matches_search_result, plus one column per
        available calibration strategy.
    instanovo : pd.DataFrame | None
        InstaNovo predictions (same schema).
    n_alphanovo : int
        Total AlphaNovo predictions loaded.
    n_instanovo : int
        Total InstaNovo predictions loaded.
    strategies : list[str]
        Strategy keys available across models (union).
    n_search_engine_results : int
        Total search engine identifications for this dataset.
    """

    alphanovo: pd.DataFrame
    alphanovo_rope: pd.DataFrame | None
    instanovo: pd.DataFrame | None
    n_alphanovo: int = 0
    n_instanovo: int = 0
    strategies: list[str] = field(default_factory=list)
    n_search_engine_results: int = 0


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _attach_fasta_mapping(
    df: pd.DataFrame,
    cache_name: str,
    cache_dir: Path,
) -> pd.DataFrame:
    """Merge FASTA mapping from cached parquet (deduplicated by sequence)."""
    parquet_path = cache_dir / f"{cache_name}_with_fasta_mapping.parquet"
    if not parquet_path.exists():
        logger.warning(f"FASTA mapping cache not found: {parquet_path}")
        df["maps_to_fasta"] = False
        return df
    fasta_df = pd.read_parquet(parquet_path)[["sequence", "maps_to_fasta"]]
    # Normalize I→L in cached sequences to match normalize_sequence() output
    fasta_df["sequence"] = fasta_df["sequence"].str.replace("I", "L", regex=False)
    # Deduplicate: if any occurrence maps to FASTA, mark the sequence as True
    fasta_df = fasta_df.groupby("sequence", as_index=False)["maps_to_fasta"].max()
    df = df.merge(
        fasta_df,
        left_on="normalized_seq",
        right_on="sequence",
        how="left",
    )
    df["maps_to_fasta"] = df["maps_to_fasta"].fillna(False).astype(bool)
    return df


def _load_model_data(
    model_key: str,
    root: Path,
    cache_dir: Path,
) -> tuple[pd.DataFrame | None, int, list[str]]:
    """Load all available calibrated data for a single model.

    Iterates over :data:`STRATEGIES` and loads every
    ``{strategy_key}_{model_key}/all_calibrated.csv`` that exists.  The
    first found CSV provides the base columns (raw_score, normalized_seq,
    maps_to_fasta); subsequent CSVs contribute only their calibrated column.

    Parameters
    ----------
    model_key : str
        Model identifier (``"alphanovo"`` or ``"instanovo"``).
    root : Path
        Dataset root directory (e.g. ``data/monodelphis``).
    cache_dir : Path
        Cache directory for FASTA mapping parquets.

    Returns
    -------
    df : pd.DataFrame | None
        Unified DataFrame, or ``None`` if no calibrated data exists.
    n : int
        Number of rows loaded (0 if skipped).
    available : list[str]
        Strategy keys that were successfully loaded.
    """
    base_df: pd.DataFrame | None = None
    available: list[str] = []

    for strat_key, cal_col in STRATEGIES.items():
        cal_path = root / f"{strat_key}_{model_key}" / "all_calibrated.csv"
        if not cal_path.exists():
            logger.debug(f"Not found: {cal_path}")
            continue

        logger.info(f"Loading {strat_key} for {model_key}: {cal_path}")

        if base_df is not None:
            # Only need the calibrated column from subsequent CSVs
            cal_df = pd.read_csv(cal_path, usecols=[cal_col])
        else:
            cal_df = pd.read_csv(cal_path)

        if cal_col not in cal_df.columns:
            logger.warning(f"Column {cal_col} missing in {cal_path} — skipping")
            continue

        if base_df is None:
            base_cols: dict[str, object] = {
                "raw_score": cal_df["confidence"],
                "normalized_seq": cal_df["preds"].apply(normalize_sequence),
            }
            # Preserve spectrum_id for cross-model alignment
            if "spectrum_id" in cal_df.columns:
                base_cols["spectrum_id"] = cal_df["spectrum_id"]
            elif "spec_idx" in cal_df.columns:
                base_cols["spectrum_id"] = cal_df["spec_idx"]
            base_df = pd.DataFrame(base_cols)
            # Rename legacy CSV column names to canonical names
            _col_renames = {
                "ion_match_rate": "sequence_coverage",
                "intensity_fraction": "pif",
                "chimeric_ion_match_rate": "chimeric_sequence_coverage",
                "chimeric_intensity_fraction": "chimeric_pif",
            }
            for old_name, new_name in _col_renames.items():
                if old_name in cal_df.columns and new_name in cal_df.columns:
                    cal_df.drop(columns=[old_name], inplace=True)
                elif old_name in cal_df.columns:
                    cal_df.rename(columns={old_name: new_name}, inplace=True)

            # Preserve feature columns for analysis figures
            _feature_cols = [
                "delta_mass_ppm",
                "sequence_coverage",
                "pif",
                "spectral_angle",
                "is_missing_spectral",
                "chimeric_sequence_coverage",
                "chimeric_pif",
                "is_missing_chimeric",
                "irt_error",
                "is_missing_irt",
                "margin",
                "median_margin",
                "entropy",
                "precursor_charge",
                "group",
                "preds",
            ]
            for fc in _feature_cols:
                if fc in cal_df.columns:
                    base_df[fc] = cal_df[fc].values
            if "maps_to_fasta" in cal_df.columns:
                base_df["maps_to_fasta"] = cal_df["maps_to_fasta"].fillna(False).astype(bool)
            else:
                base_df = _attach_fasta_mapping(base_df, f"{model_key}_raw", cache_dir=cache_dir)

        base_df[cal_col] = cal_df[cal_col].values
        available.append(strat_key)

    if base_df is None:
        logger.warning(f"No calibrated data found for {model_key}")
        return None, 0, []

    if "maps_to_fasta" not in base_df.columns:
        base_df = _attach_fasta_mapping(base_df, f"{model_key}_raw", cache_dir=cache_dir)

    # Derive experiment group from spectrum_id (raw file name).
    # E.g. "..._Chymotrypsin_GPF350_460_..." -> "Chymotrypsin"
    if "spectrum_id" in base_df.columns:
        base_df["group"] = (
            base_df["spectrum_id"]
            .astype(str)
            .str.replace(r"\.mzML", "", regex=True)
            .str.split(":")
            .str[0]
            .str.extract(r"_SA_(\w+?)_GPF", expand=False)
            .fillna("unknown")
        )

    # Rank-percentile of raw_score for cross-model comparisons.
    # Different models have incomparable raw_score distributions (e.g.
    # AlphaNovo joint-token prob ~0.008 vs InstaNovo refinement ~0.43),
    # so we add a within-model percentile rank in [0, 1].
    base_df["raw_score_pctile"] = base_df["raw_score"].rank(pct=True)

    n = len(base_df)
    logger.info(
        f"{model_key}: {n:,} predictions, "
        f"{base_df['maps_to_fasta'].sum():,} FASTA matches "
        f"({100 * base_df['maps_to_fasta'].mean():.1f}%), "
        f"strategies: {available}"
    )
    return base_df, n, available


def _parse_spectrum_id(df: pd.DataFrame) -> pd.DataFrame:
    """Parse ``spectrum_id`` into ``raw_name`` and ``scan_number`` columns.

    Handles the format ``raw_name.mzML:scan_number`` used by de novo
    predictions.  The ``.mzML`` suffix is stripped from the raw name.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``spectrum_id`` column.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with ``raw_name`` and ``scan_number`` added.
    """
    # Strip .mzML suffix, then split on ':'
    cleaned = df["spectrum_id"].astype(str).str.replace(".mzML", "", regex=False)
    parts = cleaned.str.rsplit(":", n=1)
    df["raw_name"] = parts.str[0]
    df["scan_number"] = parts.str[1].astype(int)
    return df


def _attach_search_engine_results(
    df: pd.DataFrame,
    search_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join de novo predictions with search engine results at spectrum level.

    Adds columns ``has_search_result``, ``search_sequence``, and
    ``matches_search_result`` to *df*.

    Parameters
    ----------
    df : pd.DataFrame
        De novo predictions with ``raw_name``, ``scan_number``, and
        ``normalized_seq`` columns.
    search_df : pd.DataFrame
        Search engine results with ``raw_name``, ``scan_number``, and
        ``search_sequence`` columns.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with search engine match columns added.
    """
    # Strip '+' from raw_name on both sides before joining.
    # Some datasets (e.g. phaeodactylum_tricornutum) have '+' in MaxQuant
    # raw file names that is absent from the HDF/mzML spectrum_id.
    df["raw_name"] = df["raw_name"].str.replace("+", "", regex=False)
    search_df = search_df.copy()
    search_df["raw_name"] = search_df["raw_name"].str.replace("+", "", regex=False)

    df = df.merge(
        search_df[["raw_name", "scan_number", "search_sequence"]],
        on=["raw_name", "scan_number"],
        how="left",
    )
    df["has_search_result"] = df["search_sequence"].notna()
    df["matches_search_result"] = df["has_search_result"] & (df["normalized_seq"] == df["search_sequence"])

    n_with = df["has_search_result"].sum()
    n_match = df["matches_search_result"].sum()
    match_rate = 100 * n_match / n_with if n_with > 0 else 0.0
    logger.info(
        f"Search engine join: {n_with:,}/{len(df):,} spectra have search results, {n_match:,} match ({match_rate:.1f}%)"
    )
    return df


def load_data(
    dataset: str = "monodelphis",
    alphanovo_key: str = "alphanovo",
    search_df: pd.DataFrame | None = None,
) -> BenchmarkData:
    """Load AlphaNovo and InstaNovo datasets with all available strategies.

    When both models are loaded and share a ``spectrum_id`` column, an
    inner-join restricts both DataFrames to the intersection of spectra
    predicted by both models.  This ensures cross-model comparisons are
    across the same population.

    Parameters
    ----------
    dataset : str
        Dataset name (directory under ``data/``).
    alphanovo_key : str
        Model key for AlphaNovo calibrated data.  Use
        ``"alphanovo_noconstraint"`` to load unconstrained results from
        directories like ``winnow_prosit_alphanovo_noconstraint/``.
    search_df : pd.DataFrame | None
        Pre-loaded search engine results with columns ``(raw_name,
        scan_number, search_sequence)``.  If provided, each model's
        predictions are joined at the spectrum level to produce
        ``has_search_result`` and ``matches_search_result`` columns.

    Returns
    -------
    BenchmarkData
        Container with both DataFrames and metadata.
    """
    paths = dataset_paths(dataset)
    alphanovo_df, n_alphanovo, strats_an = _load_model_data(alphanovo_key, root=paths.root, cache_dir=paths.cache)
    if alphanovo_df is None:
        raise FileNotFoundError(
            f"No calibrated data found for AlphaNovo in {paths.root}. Run at least one calibration strategy first."
        )

    instanovo_df, n_instanovo, strats_in = _load_model_data("instanovo", root=paths.root, cache_dir=paths.cache)

    rope_df: pd.DataFrame | None = None
    if not alphanovo_key.endswith("_rope"):
        rope_df, _, strats_rope = _load_model_data("alphanovo_rope", root=paths.root, cache_dir=paths.cache)
    else:
        strats_rope = []

    # Spectrum-level alignment: inner-join on spectrum_id so only spectra
    # with predictions from BOTH models are compared.
    # Normalize spectrum_id: strip .mzML suffix (AlphaNovo includes it, InstaNovo doesn't)
    if instanovo_df is not None and "spectrum_id" in alphanovo_df.columns and "spectrum_id" in instanovo_df.columns:
        alphanovo_df["spectrum_id"] = alphanovo_df["spectrum_id"].str.replace(".mzML", "", regex=False)
        instanovo_df["spectrum_id"] = instanovo_df["spectrum_id"].str.replace(".mzML", "", regex=False)
        n_an_before = len(alphanovo_df)
        n_in_before = len(instanovo_df)
        common_ids = set(alphanovo_df["spectrum_id"]) & set(instanovo_df["spectrum_id"])
        alphanovo_df = alphanovo_df[alphanovo_df["spectrum_id"].isin(common_ids)].reset_index(drop=True)
        instanovo_df = instanovo_df[instanovo_df["spectrum_id"].isin(common_ids)].reset_index(drop=True)
        n_alphanovo = len(alphanovo_df)
        n_instanovo = len(instanovo_df)
        logger.info(
            f"Spectrum alignment: {len(common_ids):,} common spectra "
            f"(discarded {n_an_before - n_alphanovo:,} AN, "
            f"{n_in_before - n_instanovo:,} IN)"
        )

    # Join with search engine results at spectrum level.
    n_search = 0
    if search_df is not None:
        n_search = len(search_df)
        if "spectrum_id" in alphanovo_df.columns:
            alphanovo_df = _parse_spectrum_id(alphanovo_df)
            alphanovo_df = _attach_search_engine_results(alphanovo_df, search_df)
        if instanovo_df is not None and "spectrum_id" in instanovo_df.columns:
            instanovo_df = _parse_spectrum_id(instanovo_df)
            instanovo_df = _attach_search_engine_results(instanovo_df, search_df)
        if rope_df is not None and "spectrum_id" in rope_df.columns:
            rope_df = _parse_spectrum_id(rope_df)
            rope_df = _attach_search_engine_results(rope_df, search_df)

    # Union of available strategies (preserving order)
    all_strategies = list(dict.fromkeys(strats_an + strats_in + strats_rope))

    return BenchmarkData(
        alphanovo=alphanovo_df,
        alphanovo_rope=rope_df,
        instanovo=instanovo_df,
        n_alphanovo=n_alphanovo,
        n_instanovo=n_instanovo,
        strategies=all_strategies,
        n_search_engine_results=n_search,
    )


# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------


def setup_plot_style() -> None:
    """Apply publication-quality matplotlib style for all analysis plots."""
    import scienceplots  # noqa: F401 — registers styles on import

    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.2,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "figure.figsize": (3.5, 2.625),  # single column default
        }
    )


# Journal figure widths (inches)
SINGLE_COL_WIDTH = 3.5  # 89 mm
DOUBLE_COL_WIDTH = 7.2  # 183 mm


# ---------------------------------------------------------------------------
# Table / CSV + LaTeX export
# ---------------------------------------------------------------------------


def _latex_column_header(col: str) -> str:
    """Turn ``snake_case`` column name into a LaTeX-friendly header."""
    return col.replace("_", " ").replace("pct", r"(\%)").title()


def _latex_format_value(v: object) -> str:
    """Format a cell value for LaTeX output."""
    if isinstance(v, float):
        if pd.isna(v):
            return "---"
        if abs(v) >= 1_000_000:
            return rf"\num{{{v:.0f}}}"
        if abs(v) >= 1_000:
            return rf"\num{{{v:.1f}}}"
        if abs(v) >= 10:
            return f"{v:.2f}"
        if abs(v) < 0.01 and v != 0:
            return f"{v:.2e}"
        return f"{v:.4f}"
    if isinstance(v, (int, np.integer)):
        return rf"\num{{{int(v)}}}"
    # Escape LaTeX special chars in strings
    s = str(v)
    for ch in ("&", "%", "$", "#", "_", "{", "}"):
        s = s.replace(ch, rf"\{ch}")
    return s


def _df_to_latex(df: pd.DataFrame, caption: str = "", label: str = "") -> str:
    """Render a DataFrame as a standalone booktabs LaTeX table.

    Parameters
    ----------
    df : pd.DataFrame
        The table data.
    caption : str
        LaTeX caption text (placed below the table).
    label : str
        LaTeX label for cross-referencing.

    Returns
    -------
    str
        Complete LaTeX ``table`` environment string.
    """
    n_cols = len(df.columns)
    col_spec = "l" + "r" * (n_cols - 1)

    headers = " & ".join(_latex_column_header(c) for c in df.columns)

    rows: list[str] = []
    for _, row in df.iterrows():
        cells = " & ".join(_latex_format_value(v) for v in row)
        rows.append(f"    {cells} \\\\")

    body = "\n".join(rows)

    caption_line = f"  \\caption{{{caption}}}\n" if caption else ""
    label_line = f"  \\label{{{label}}}\n" if label else ""

    return (
        "\\begin{table}[htbp]\n"
        "  \\centering\n"
        f"  \\begin{{tabular}}{{{col_spec}}}\n"
        "    \\toprule\n"
        f"    {headers} \\\\\n"
        "    \\midrule\n"
        f"{body}\n"
        "    \\bottomrule\n"
        "  \\end{tabular}\n"
        f"{caption_line}"
        f"{label_line}"
        "\\end{table}\n"
    )


def save_table(
    df: pd.DataFrame,
    path: Path,
    description: str = "",
    *,
    latex: bool = True,
) -> None:
    """Save a DataFrame as CSV and (optionally) a booktabs LaTeX table.

    Parameters
    ----------
    df : pd.DataFrame
        Table to save.
    path : Path
        Destination CSV path (parent dirs created automatically).
        The ``.tex`` file is written next to it with the same stem.
    description : str
        Short description logged alongside the path.
    latex : bool
        If True (default), also write a ``.tex`` file with booktabs
        formatting beside the CSV.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info(f"Saved {description}: {path} ({len(df)} rows)")

    if latex:
        tex_path = path.with_suffix(".tex")
        label = f"tab:{path.stem}"
        tex_content = _df_to_latex(df, caption=description, label=label)
        tex_path.write_text(tex_content)
        logger.info(f"Saved LaTeX: {tex_path}")


def save_figure(fig: plt.Figure, path: Path, description: str = "") -> None:
    """Save a matplotlib figure as PDF and SVG, then close it.

    Parameters
    ----------
    fig : plt.Figure
        Figure to save.
    path : Path
        Destination PDF path (parent dirs created automatically).
        An SVG copy is saved alongside with the same stem.
    description : str
        Short description logged alongside the path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=300)
    svg_path = path.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {description}: {path}, {svg_path}")


# ---------------------------------------------------------------------------
# FDR / q-value utilities
# ---------------------------------------------------------------------------


def compute_nonparametric_qvalues(scores: np.ndarray) -> np.ndarray:
    """Non-parametric q-values from calibrated P(correct) scores.

    Ranks PSMs by descending calibrated score, treats PEP = 1 - score as
    the posterior error probability, then computes q-values as the
    cumulative mean of PEP with Storey-Tibshirani monotonicity enforcement.

    Parameters
    ----------
    scores : np.ndarray
        Calibrated P(correct) scores in [0, 1], shape ``(N,)``.

    Returns
    -------
    np.ndarray
        q-values in the same order as *scores*, shape ``(N,)``.
        Monotonically non-decreasing when sorted by descending score.
    """
    order = np.argsort(-scores)
    pep = 1.0 - scores[order]
    qvals_sorted = np.cumsum(pep) / np.arange(1, len(pep) + 1)
    qvals_sorted = np.minimum.accumulate(qvals_sorted[::-1])[::-1]
    qvals = np.empty_like(scores)
    qvals[order] = qvals_sorted
    return qvals


def compute_groundtruth_fdr(
    scores: np.ndarray,
    has_label: np.ndarray,
    is_correct: np.ndarray,
) -> np.ndarray:
    """Database-grounded FDR from search engine labels.

    Ranks all PSMs by descending *scores*.  At each rank *k*, FDR is the
    cumulative number of labeled-but-incorrect PSMs divided by the
    cumulative number of labeled PSMs within ranks 1..k.

    Parameters
    ----------
    scores : np.ndarray
        Scores used for ranking, shape ``(N,)``.
    has_label : np.ndarray
        Boolean mask — True where a search engine result exists.
    is_correct : np.ndarray
        Boolean mask — True where the de novo prediction matches the
        search engine result.

    Returns
    -------
    np.ndarray
        FDR values in the same order as *scores*, shape ``(N,)``.
        Positions without a label are ``np.nan``.
    """
    order = np.argsort(-scores)
    has_label_sorted = has_label[order].astype(bool)
    is_correct_sorted = is_correct[order].astype(bool)

    cum_labeled = np.cumsum(has_label_sorted)
    cum_incorrect = np.cumsum(has_label_sorted & ~is_correct_sorted)

    fdr_sorted = np.full(len(scores), np.nan)
    valid = cum_labeled > 0
    fdr_sorted[valid] = cum_incorrect[valid] / cum_labeled[valid]
    fdr_sorted[valid] = np.minimum.accumulate(fdr_sorted[valid][::-1])[::-1]

    fdr = np.empty_like(scores)
    fdr[order] = fdr_sorted
    return fdr


def psm_count_at_fdr(
    scores: np.ndarray,
    has_label: np.ndarray,
    is_correct: np.ndarray,
    fdr_thresholds: list[float],
) -> dict[float, int]:
    """Count correct PSMs at given FDR thresholds using non-parametric FDR.

    Parameters
    ----------
    scores : np.ndarray
        Calibrated P(correct) scores, shape ``(N,)``.
    has_label : np.ndarray
        Boolean mask — True where a search engine result exists.
    is_correct : np.ndarray
        Boolean mask — True where the prediction matches.
    fdr_thresholds : list[float]
        FDR thresholds, e.g. ``[0.01, 0.05, 0.10]``.

    Returns
    -------
    dict[float, int]
        Mapping ``{threshold: n_correct_psms}``.
    """
    qvals = compute_nonparametric_qvalues(scores)
    order = np.argsort(-scores)
    qvals_sorted = qvals[order]
    is_correct_sorted = is_correct[order].astype(bool)
    has_label_sorted = has_label[order].astype(bool)

    results: dict[float, int] = {}
    for thr in fdr_thresholds:
        passing = qvals_sorted <= thr
        if not passing.any():
            results[thr] = 0
            continue
        last_idx = np.where(passing)[0][-1]
        results[thr] = int((is_correct_sorted[: last_idx + 1] & has_label_sorted[: last_idx + 1]).sum())
    return results
