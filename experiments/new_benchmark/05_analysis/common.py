"""Shared utilities for benchmark analysis.

Consolidates data loading, normalization, constants, plot styling, and
table export used by run_all.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

WORKTREE = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark")
DATA_DIR = WORKTREE / "data" / "monodelphis"
ANALYSIS_DIR = DATA_DIR / "analysis"
CACHE_DIR = DATA_DIR / "cache"

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------

ALPHANOVO_COLOR = "#3498db"
INSTANOVO_COLOR = "#9b59b6"
PTCM_COLOR = "#e67e22"
WINNOW_COLOR = "#2ecc71"
MATCH_COLOR = "#2ecc71"
NOMATCH_COLOR = "#e74c3c"
GRAY_COLOR = "#95a5a6"


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkData:
    """Loaded and normalized benchmark datasets.

    Attributes
    ----------
    alphanovo : pd.DataFrame
        AlphaNovo predictions with columns: raw_score, ptcm_calibrated,
        winnow_calibrated, maps_to_fasta, normalized_seq.
    instanovo : pd.DataFrame | None
        InstaNovo predictions with columns: raw_score, ptcm_calibrated,
        winnow_calibrated, maps_to_fasta, normalized_seq.
    n_alphanovo : int
        Total AlphaNovo predictions loaded.
    n_instanovo : int
        Total InstaNovo predictions loaded.
    """

    alphanovo: pd.DataFrame
    instanovo: pd.DataFrame | None
    n_alphanovo: int = 0
    n_instanovo: int = 0


# ---------------------------------------------------------------------------
# Sequence normalization
# ---------------------------------------------------------------------------

_VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
_UNIMOD_RE = re.compile(r"\[UNIMOD:\d+\]")


def normalize_sequence(seq: str) -> str:
    """Remove modifications and keep only standard amino-acid letters.

    Parameters
    ----------
    seq : str
        Raw peptide sequence (may contain UNIMOD annotations).

    Returns
    -------
    str
        Upper-case amino-acid-only string.
    """
    if pd.isna(seq):
        return ""
    seq = _UNIMOD_RE.sub("", str(seq))
    seq = "".join(c for c in seq.upper() if c in _VALID_AA)
    return seq.replace("I", "L")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _attach_fasta_mapping(df: pd.DataFrame, cache_name: str) -> pd.DataFrame:
    """Merge FASTA mapping from cached parquet (deduplicated by sequence)."""
    parquet_path = CACHE_DIR / f"{cache_name}_with_fasta_mapping.parquet"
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
    model_name: str,
    ptcm_dir_name: str,
    winnow_dir_name: str,
    cache_name: str,
) -> tuple[pd.DataFrame | None, int]:
    """Load PTCM + Winnow-PTCM calibrated data for a single model.

    Returns
    -------
    df : pd.DataFrame | None
        Unified DataFrame with raw_score, ptcm_calibrated, winnow_calibrated,
        normalized_seq, maps_to_fasta.  ``None`` if the PTCM source is missing.
    n : int
        Number of rows loaded (0 if skipped).
    """
    ptcm_path = DATA_DIR / ptcm_dir_name / "all_scored.csv"
    if not ptcm_path.exists():
        logger.warning(f"PTCM {model_name} file not found: {ptcm_path} — skipping")
        return None, 0
    logger.info(f"Loading {model_name} PTCM from {ptcm_path}")
    ptcm_df = pd.read_csv(ptcm_path)

    winnow_path = DATA_DIR / winnow_dir_name / "all_calibrated.csv"
    if not winnow_path.exists():
        logger.warning(f"Winnow-PTCM {model_name} file not found: {winnow_path} — winnow_calibrated will be NaN")
        winnow_col = pd.Series(np.nan, index=ptcm_df.index)
    else:
        logger.info(f"Loading {model_name} Winnow-PTCM from {winnow_path}")
        winnow_df = pd.read_csv(winnow_path)
        if len(ptcm_df) != len(winnow_df):
            raise ValueError(f"PTCM ({len(ptcm_df)}) and Winnow ({len(winnow_df)}) row counts differ for {model_name}")
        winnow_col = winnow_df["winnow_ptcm_calibrated"]

    df = pd.DataFrame(
        {
            "raw_score": ptcm_df["confidence"],
            "ptcm_calibrated": ptcm_df["calibrated_confidence"],
            "winnow_calibrated": winnow_col,
            "normalized_seq": ptcm_df["preds"].apply(normalize_sequence),
        }
    )
    df = _attach_fasta_mapping(df, cache_name)
    n = len(df)
    logger.info(
        f"{model_name}: {n:,} predictions, "
        f"{df['maps_to_fasta'].sum():,} FASTA matches "
        f"({100 * df['maps_to_fasta'].mean():.1f}%)"
    )
    return df, n


def load_data() -> BenchmarkData:
    """Load AlphaNovo and InstaNovo datasets (PTCM + Winnow-PTCM calibrations).

    Returns
    -------
    BenchmarkData
        Container with both DataFrames and metadata.
    """
    alphanovo_df, n_alphanovo = _load_model_data(
        "AlphaNovo",
        ptcm_dir_name="ptcm_alphanovo",
        winnow_dir_name="winnow_ptcm_alphanovo",
        cache_name="alphanovo_raw",
    )
    if alphanovo_df is None:
        raise FileNotFoundError("AlphaNovo PTCM data is required")

    instanovo_df, n_instanovo = _load_model_data(
        "InstaNovo",
        ptcm_dir_name="ptcm_instanovo",
        winnow_dir_name="winnow_ptcm_instanovo",
        cache_name="instanovo_raw",
    )

    return BenchmarkData(
        alphanovo=alphanovo_df,
        instanovo=instanovo_df,
        n_alphanovo=n_alphanovo,
        n_instanovo=n_instanovo,
    )


# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------


def setup_plot_style() -> None:
    """Apply consistent matplotlib style for all analysis plots."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 150,
        }
    )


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
    """Save a matplotlib figure as PDF and close it.

    Parameters
    ----------
    fig : plt.Figure
        Figure to save.
    path : Path
        Destination PDF path (parent dirs created automatically).
    description : str
        Short description logged alongside the path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info(f"Saved {description}: {path}")
