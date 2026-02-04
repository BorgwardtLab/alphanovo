#!/usr/bin/env python3
"""Final FDR analysis for AlphaNovo and InstaNovo predictions.

This script analyzes:
- Raw model confidence scores
- Beam search features (margin, entropy)
- AlphaPeptDeep spectral angle calibration
- Combined scoring strategies
- Unique peptide counts across thresholds

Ground truth: FASTA proteome matching (cached)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from rich.console import Console
from rich.table import Table

console = Console()

DATA_DIR = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis")
PLOT_DIR = DATA_DIR / "plots"


def normalize_sequence(seq: str) -> str:
    """Normalize peptide sequence by removing modifications."""
    if pd.isna(seq):
        return ""
    import re

    seq = re.sub(r"\[UNIMOD:\d+\]", "", str(seq))
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join(c.upper() for c in seq if c.upper() in valid_aa)


def compute_fdr_curve(
    df: pd.DataFrame, score_col: str, is_target_col: str, ascending: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute FDR curve for target-decoy analysis.

    Returns
    -------
    thresholds : np.ndarray
        Score thresholds
    fdr : np.ndarray
        FDR at each threshold
    n_target : np.ndarray
        Cumulative target count
    n_decoy : np.ndarray
        Cumulative decoy count
    """
    df_sorted = df.sort_values(score_col, ascending=ascending).reset_index(drop=True)

    is_target = df_sorted[is_target_col].astype(int).cumsum()
    is_decoy = (~df_sorted[is_target_col]).astype(int).cumsum()

    total = is_target + is_decoy
    fdr = np.where(total > 0, is_decoy / total, 1.0)

    return df_sorted[score_col].values, fdr, is_target.values, is_decoy.values


def find_threshold_at_fdr(thresholds: np.ndarray, fdr: np.ndarray, target_fdr: float) -> tuple[float, int]:
    """Find score threshold and number of IDs at target FDR."""
    passing = fdr <= target_fdr
    if not passing.any():
        return np.nan, 0
    last_idx = np.where(passing)[0][-1]
    return thresholds[last_idx], last_idx + 1


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and prepare both AlphaNovo and InstaNovo datasets."""
    console.print("[cyan]Loading data...[/cyan]")

    # Load AlphaNovo calibrated predictions (using Koina spectral angles)
    console.print("\n[bold]AlphaNovo:[/bold]")
    koina_path = DATA_DIR / "winnow_koina" / "all_calibrated.csv"
    if koina_path.exists():
        alphanovo_df = pd.read_csv(koina_path)
        console.print(f"  Using Koina-calibrated predictions from {koina_path}")
        # Map Koina column names to expected names
        if "koina_spectral_angle" in alphanovo_df.columns:
            alphanovo_df["spectral_angle"] = alphanovo_df["koina_spectral_angle"]
        if "winnow_koina_calibrated" in alphanovo_df.columns:
            alphanovo_df["calibrated_confidence"] = alphanovo_df["winnow_koina_calibrated"]
    else:
        alphanovo_df = pd.read_csv(DATA_DIR / "winnow_beam_with_spectra" / "all_calibrated.csv")
    alphanovo_df["normalized_seq"] = alphanovo_df["peptide_prediction_detokenized_unmodified"].apply(normalize_sequence)
    alphanovo_df["raw_score"] = alphanovo_df["score"]
    console.print(f"  Predictions: {len(alphanovo_df):,}")

    # Load AlphaNovo FASTA mapping
    alphanovo_fasta = pd.read_parquet(DATA_DIR / "cache" / "alphanovo_raw_with_fasta_mapping.parquet")
    alphanovo_df = alphanovo_df.merge(
        alphanovo_fasta[["sequence", "maps_to_fasta"]], left_on="normalized_seq", right_on="sequence", how="left"
    )
    alphanovo_df["maps_to_fasta"] = alphanovo_df["maps_to_fasta"].fillna(False).astype(bool)
    console.print(
        f"  FASTA matches: {alphanovo_df['maps_to_fasta'].sum():,} ({100 * alphanovo_df['maps_to_fasta'].mean():.1f}%)"
    )

    # Load InstaNovo calibrated predictions
    console.print("\n[bold]InstaNovo:[/bold]")
    instanovo_df = pd.read_csv(DATA_DIR / "instanovo_with_spectra" / "all_calibrated.csv")
    instanovo_df["normalized_seq"] = instanovo_df["preds"].apply(normalize_sequence)
    instanovo_df["raw_score"] = instanovo_df["confidence"]

    # Map spectral angle column
    if "alphapeptdeep_spectral_angle" in instanovo_df.columns:
        instanovo_df["spectral_angle"] = instanovo_df["alphapeptdeep_spectral_angle"]
    elif "koina_spectral_angle" in instanovo_df.columns:
        instanovo_df["spectral_angle"] = instanovo_df["koina_spectral_angle"]

    # Compute beam margin for InstaNovo
    if "log_probs_beam_1" in instanovo_df.columns and "log_probs_beam_2" in instanovo_df.columns:
        instanovo_df["beam_margin"] = instanovo_df["log_probs_beam_1"] - instanovo_df["log_probs_beam_2"]
    console.print(f"  Predictions: {len(instanovo_df):,}")

    # Load InstaNovo FASTA mapping
    instanovo_fasta = pd.read_parquet(DATA_DIR / "cache" / "instanovo_raw_with_fasta_mapping.parquet")
    instanovo_df = instanovo_df.merge(
        instanovo_fasta[["sequence", "maps_to_fasta"]], left_on="normalized_seq", right_on="sequence", how="left"
    )
    instanovo_df["maps_to_fasta"] = instanovo_df["maps_to_fasta"].fillna(False).astype(bool)
    console.print(
        f"  FASTA matches: {instanovo_df['maps_to_fasta'].sum():,} ({100 * instanovo_df['maps_to_fasta'].mean():.1f}%)"
    )

    return alphanovo_df, instanovo_df


def print_feature_statistics(df: pd.DataFrame) -> None:
    """Print feature statistics table."""
    console.print("\n[bold]Feature Statistics[/bold]")

    features = [
        ("score", "Raw Confidence"),
        ("raw_score", "Raw Confidence"),
        ("beam_margin", "Beam Margin"),
        ("beam_entropy", "Beam Entropy"),
        ("koina_ion_match_rate", "Ion Match Rate"),
        ("koina_spectral_angle", "Spectral Angle"),
        ("spectral_angle", "Spectral Angle"),
        ("calibrated_confidence", "Calibrated Confidence"),
    ]

    table = Table(title="Score Statistics")
    table.add_column("Feature", style="cyan")
    table.add_column("Mean", justify="right")
    table.add_column("Std", justify="right")
    table.add_column("Range", justify="right")
    table.add_column("Valid %", justify="right")

    seen_names = set()
    for col, name in features:
        if col in df.columns and name not in seen_names:
            seen_names.add(name)
            valid_pct = 100 * (df[col] > 0).mean()
            table.add_row(
                name,
                f"{df[col].mean():.4f}",
                f"{df[col].std():.4f}",
                f"[{df[col].min():.3f}, {df[col].max():.3f}]",
                f"{valid_pct:.1f}%",
            )

    console.print(table)


def print_discrimination_analysis(df: pd.DataFrame) -> None:
    """Print feature discrimination by FASTA match status."""
    console.print("\n[bold]Feature Discrimination (FASTA Match vs Non-Match)[/bold]")

    features = [
        ("score", "Raw Confidence"),
        ("raw_score", "Raw Confidence"),
        ("beam_margin", "Beam Margin"),
        ("calibrated_confidence", "Calibrated Confidence"),
        ("koina_spectral_angle", "Spectral Angle"),
        ("spectral_angle", "Spectral Angle"),
        ("koina_ion_match_rate", "Ion Match Rate"),
    ]

    table = Table(title="Mean Scores by Match Status")
    table.add_column("Feature", style="cyan")
    table.add_column("Match", justify="right", style="green")
    table.add_column("Non-Match", justify="right", style="red")
    table.add_column("Δ", justify="right")
    table.add_column("Ratio", justify="right")

    seen_names = set()
    for col, name in features:
        if col in df.columns and name not in seen_names:
            seen_names.add(name)
            match_mean = df.loc[df["maps_to_fasta"], col].mean()
            nomatch_mean = df.loc[~df["maps_to_fasta"], col].mean()
            diff = match_mean - nomatch_mean
            ratio = match_mean / nomatch_mean if nomatch_mean > 0 else float("inf")
            table.add_row(name, f"{match_mean:.4f}", f"{nomatch_mean:.4f}", f"{diff:+.4f}", f"{ratio:.2f}x")

    console.print(table)


def print_filtering_results(df: pd.DataFrame) -> None:
    """Print filtering results at various thresholds."""
    console.print("\n[bold]Filtering Results[/bold]")

    filters = [
        ("Raw score ≥ 0.5", df["score"] >= 0.5),
        ("Raw score ≥ 0.7", df["score"] >= 0.7),
        ("Raw score ≥ 0.9", df["score"] >= 0.9),
        (
            "Beam margin ≥ 0.3",
            df["beam_margin"] >= 0.3 if "beam_margin" in df.columns else pd.Series(False, index=df.index),
        ),
        (
            "Spectral angle ≥ 0.3",
            df["spectral_angle"] >= 0.3 if "spectral_angle" in df.columns else pd.Series(False, index=df.index),
        ),
        (
            "Calibrated ≥ 0.5",
            df["calibrated_confidence"] >= 0.5
            if "calibrated_confidence" in df.columns
            else pd.Series(False, index=df.index),
        ),
        (
            "Score ≥ 0.7 & Margin ≥ 0.3",
            (df["score"] >= 0.7) & (df["beam_margin"] >= 0.3)
            if "beam_margin" in df.columns
            else pd.Series(False, index=df.index),
        ),
        (
            "Score ≥ 0.7 & Spectral ≥ 0.3",
            (df["score"] >= 0.7) & (df["spectral_angle"] >= 0.3)
            if "spectral_angle" in df.columns
            else pd.Series(False, index=df.index),
        ),
    ]

    table = Table(title="Filtering by Score Thresholds")
    table.add_column("Filter", style="cyan")
    table.add_column("N", justify="right")
    table.add_column("Matches", justify="right")
    table.add_column("Match %", justify="right")
    table.add_column("Peptides", justify="right")

    for name, mask in filters:
        filtered = df[mask]
        n_match = filtered["maps_to_fasta"].sum()
        match_pct = 100 * n_match / len(filtered) if len(filtered) > 0 else 0
        n_peptides = filtered["normalized_seq"].nunique()

        table.add_row(name, f"{len(filtered):,}", f"{n_match:,}", f"{match_pct:.1f}%", f"{n_peptides:,}")

    console.print(table)


def create_plots(alphanovo_df: pd.DataFrame, instanovo_df: pd.DataFrame) -> None:
    """Create comprehensive analysis plots comparing AlphaNovo and InstaNovo."""
    console.print("\n[cyan]Creating plots...[/cyan]")

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # Set style
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 11
    plt.rcParams["axes.labelsize"] = 10

    # Create larger figure with 4x4 grid
    fig = plt.figure(figsize=(22, 18))
    gs = GridSpec(4, 4, figure=fig, hspace=0.35, wspace=0.35)

    # Colors
    alphanovo_color = "#3498db"
    instanovo_color = "#9b59b6"
    match_color = "#2ecc71"
    nomatch_color = "#e74c3c"

    # =========================================================================
    # Row 1: Score distributions comparison
    # =========================================================================

    # 1. Raw confidence - AlphaNovo vs InstaNovo
    ax1 = fig.add_subplot(gs[0, 0])
    bins = np.linspace(0, 1, 51)
    ax1.hist(
        alphanovo_df["raw_score"],
        bins=bins,
        alpha=0.6,
        label="AlphaNovo",
        density=True,
        color=alphanovo_color,
        edgecolor="white",
        linewidth=0.5,
    )
    ax1.hist(
        instanovo_df["raw_score"],
        bins=bins,
        alpha=0.6,
        label="InstaNovo",
        density=True,
        color=instanovo_color,
        edgecolor="white",
        linewidth=0.5,
    )
    ax1.set_xlabel("Raw Confidence")
    ax1.set_ylabel("Density")
    ax1.set_title("Raw Score Distribution")
    ax1.legend(fontsize=8)

    # 2. Calibrated confidence comparison
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(
        alphanovo_df["calibrated_confidence"],
        bins=bins,
        alpha=0.6,
        label="AlphaNovo",
        density=True,
        color=alphanovo_color,
        edgecolor="white",
        linewidth=0.5,
    )
    ax2.hist(
        instanovo_df["calibrated_confidence"],
        bins=bins,
        alpha=0.6,
        label="InstaNovo",
        density=True,
        color=instanovo_color,
        edgecolor="white",
        linewidth=0.5,
    )
    ax2.set_xlabel("Calibrated Confidence")
    ax2.set_ylabel("Density")
    ax2.set_title("Calibrated Score Distribution")
    ax2.legend(fontsize=8)

    # 3. Beam margin comparison
    ax3 = fig.add_subplot(gs[0, 2])
    margin_bins_an = np.linspace(-0.5, 1.5, 51)
    margin_bins_in = np.linspace(-2, 8, 51)  # InstaNovo has wider range
    ax3.hist(
        alphanovo_df["beam_margin"],
        bins=margin_bins_an,
        alpha=0.6,
        label="AlphaNovo",
        density=True,
        color=alphanovo_color,
        edgecolor="white",
        linewidth=0.5,
    )
    ax3_twin = ax3.twinx()
    ax3_twin.hist(
        instanovo_df["beam_margin"],
        bins=margin_bins_in,
        alpha=0.4,
        label="InstaNovo",
        density=True,
        color=instanovo_color,
        edgecolor="white",
        linewidth=0.5,
    )
    ax3.set_xlabel("Beam Margin")
    ax3.set_ylabel("AlphaNovo Density", color=alphanovo_color)
    ax3_twin.set_ylabel("InstaNovo Density", color=instanovo_color)
    ax3.set_title("Beam Margin Distribution")
    ax3.legend(loc="upper left", fontsize=8)
    ax3_twin.legend(loc="upper right", fontsize=8)

    # 4. Spectral angle comparison
    ax4 = fig.add_subplot(gs[0, 3])
    valid_an = alphanovo_df[alphanovo_df["spectral_angle"] > 0]["spectral_angle"]
    valid_in = instanovo_df[instanovo_df["spectral_angle"] > 0]["spectral_angle"]
    ax4.hist(
        valid_an,
        bins=bins,
        alpha=0.6,
        label=f"AlphaNovo (n={len(valid_an):,})",
        density=True,
        color=alphanovo_color,
        edgecolor="white",
        linewidth=0.5,
    )
    ax4.hist(
        valid_in,
        bins=bins,
        alpha=0.6,
        label=f"InstaNovo (n={len(valid_in):,})",
        density=True,
        color=instanovo_color,
        edgecolor="white",
        linewidth=0.5,
    )
    ax4.set_xlabel("Spectral Angle")
    ax4.set_ylabel("Density")
    ax4.set_title("Spectral Angle Distribution")
    ax4.legend(fontsize=8)

    # =========================================================================
    # Row 2: FDR curves and discrimination
    # =========================================================================

    # 5. FDR curves - Raw score
    ax5 = fig.add_subplot(gs[1, 0])
    for df, name, color in [(alphanovo_df, "AlphaNovo", alphanovo_color), (instanovo_df, "InstaNovo", instanovo_color)]:
        thresholds, fdr, n_target, n_decoy = compute_fdr_curve(df, "raw_score", "maps_to_fasta")
        n_ids = np.arange(1, len(df) + 1)
        ax5.plot(n_ids, fdr * 100, label=name, color=color, linewidth=2)
    ax5.axhline(y=1, color="gray", linestyle="--", alpha=0.7, linewidth=1)
    ax5.axhline(y=5, color="gray", linestyle=":", alpha=0.7, linewidth=1)
    ax5.set_xlabel("Number of IDs")
    ax5.set_ylabel("FDR (%)")
    ax5.set_title("FDR Curves - Raw Score")
    ax5.legend(fontsize=8)
    ax5.set_xlim(0, 200000)
    ax5.set_ylim(0, 50)

    # 6. FDR curves - Calibrated score
    ax6 = fig.add_subplot(gs[1, 1])
    for df, name, color in [(alphanovo_df, "AlphaNovo", alphanovo_color), (instanovo_df, "InstaNovo", instanovo_color)]:
        thresholds, fdr, n_target, n_decoy = compute_fdr_curve(df, "calibrated_confidence", "maps_to_fasta")
        n_ids = np.arange(1, len(df) + 1)
        ax6.plot(n_ids, fdr * 100, label=name, color=color, linewidth=2)
    ax6.axhline(y=1, color="gray", linestyle="--", alpha=0.7, linewidth=1)
    ax6.axhline(y=5, color="gray", linestyle=":", alpha=0.7, linewidth=1)
    ax6.set_xlabel("Number of IDs")
    ax6.set_ylabel("FDR (%)")
    ax6.set_title("FDR Curves - Calibrated Score")
    ax6.legend(fontsize=8)
    ax6.set_xlim(0, 200000)
    ax6.set_ylim(0, 50)

    # 7. FDR curves - Beam margin
    ax7 = fig.add_subplot(gs[1, 2])
    for df, name, color in [(alphanovo_df, "AlphaNovo", alphanovo_color), (instanovo_df, "InstaNovo", instanovo_color)]:
        if "beam_margin" in df.columns:
            thresholds, fdr, n_target, n_decoy = compute_fdr_curve(df, "beam_margin", "maps_to_fasta")
            n_ids = np.arange(1, len(df) + 1)
            ax7.plot(n_ids, fdr * 100, label=name, color=color, linewidth=2)
    ax7.axhline(y=1, color="gray", linestyle="--", alpha=0.7, linewidth=1)
    ax7.axhline(y=5, color="gray", linestyle=":", alpha=0.7, linewidth=1)
    ax7.set_xlabel("Number of IDs")
    ax7.set_ylabel("FDR (%)")
    ax7.set_title("FDR Curves - Beam Margin")
    ax7.legend(fontsize=8)
    ax7.set_xlim(0, 200000)
    ax7.set_ylim(0, 50)

    # 8. Feature discrimination comparison
    ax8 = fig.add_subplot(gs[1, 3])
    features = ["Raw", "Calibrated", "Beam\nMargin", "Spectral"]
    cols = ["raw_score", "calibrated_confidence", "beam_margin", "spectral_angle"]

    alphanovo_ratios = []
    instanovo_ratios = []
    for col in cols:
        # AlphaNovo
        match_mean = alphanovo_df.loc[alphanovo_df["maps_to_fasta"], col].mean()
        nomatch_mean = alphanovo_df.loc[~alphanovo_df["maps_to_fasta"], col].mean()
        alphanovo_ratios.append(match_mean / nomatch_mean if nomatch_mean > 0 else 0)
        # InstaNovo
        match_mean = instanovo_df.loc[instanovo_df["maps_to_fasta"], col].mean()
        nomatch_mean = instanovo_df.loc[~instanovo_df["maps_to_fasta"], col].mean()
        instanovo_ratios.append(match_mean / nomatch_mean if nomatch_mean > 0 else 0)

    x = np.arange(len(features))
    width = 0.35
    bars1 = ax8.bar(x - width / 2, alphanovo_ratios, width, label="AlphaNovo", color=alphanovo_color)
    bars2 = ax8.bar(x + width / 2, instanovo_ratios, width, label="InstaNovo", color=instanovo_color)
    ax8.axhline(y=1, color="gray", linestyle="--", alpha=0.7)
    ax8.set_ylabel("Match/Non-Match Ratio")
    ax8.set_title("Feature Discrimination Power")
    ax8.set_xticks(x)
    ax8.set_xticklabels(features)
    ax8.legend(fontsize=8)
    for bar in bars1:
        ax8.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            f"{bar.get_height():.1f}x",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    for bar in bars2:
        ax8.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            f"{bar.get_height():.1f}x",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    # =========================================================================
    # Row 3: Unique peptide counts vs threshold
    # =========================================================================

    # 9. Unique peptides vs raw score threshold
    ax9 = fig.add_subplot(gs[2, 0])
    thresholds = np.arange(0, 1.01, 0.05)
    for df, name, color in [(alphanovo_df, "AlphaNovo", alphanovo_color), (instanovo_df, "InstaNovo", instanovo_color)]:
        peptide_counts = []
        matched_peptide_counts = []
        for thresh in thresholds:
            filtered = df[df["raw_score"] >= thresh]
            peptide_counts.append(filtered["normalized_seq"].nunique())
            matched_peptide_counts.append(filtered[filtered["maps_to_fasta"]]["normalized_seq"].nunique())
        ax9.plot(thresholds, np.array(peptide_counts) / 1000, "-", color=color, linewidth=2, label=f"{name} (all)")
        ax9.plot(
            thresholds,
            np.array(matched_peptide_counts) / 1000,
            "--",
            color=color,
            linewidth=1.5,
            label=f"{name} (matched)",
        )
    ax9.set_xlabel("Raw Score Threshold")
    ax9.set_ylabel("Unique Peptides (thousands)")
    ax9.set_title("Unique Peptides vs Raw Score")
    ax9.legend(fontsize=7, ncol=2)

    # 10. Unique peptides vs calibrated score threshold
    ax10 = fig.add_subplot(gs[2, 1])
    for df, name, color in [(alphanovo_df, "AlphaNovo", alphanovo_color), (instanovo_df, "InstaNovo", instanovo_color)]:
        peptide_counts = []
        matched_peptide_counts = []
        for thresh in thresholds:
            filtered = df[df["calibrated_confidence"] >= thresh]
            peptide_counts.append(filtered["normalized_seq"].nunique())
            matched_peptide_counts.append(filtered[filtered["maps_to_fasta"]]["normalized_seq"].nunique())
        ax10.plot(thresholds, np.array(peptide_counts) / 1000, "-", color=color, linewidth=2, label=f"{name} (all)")
        ax10.plot(
            thresholds,
            np.array(matched_peptide_counts) / 1000,
            "--",
            color=color,
            linewidth=1.5,
            label=f"{name} (matched)",
        )
    ax10.set_xlabel("Calibrated Score Threshold")
    ax10.set_ylabel("Unique Peptides (thousands)")
    ax10.set_title("Unique Peptides vs Calibrated Score")
    ax10.legend(fontsize=7, ncol=2)

    # 11. Match rate vs raw score threshold (both models)
    ax11 = fig.add_subplot(gs[2, 2])
    for df, name, color in [(alphanovo_df, "AlphaNovo", alphanovo_color), (instanovo_df, "InstaNovo", instanovo_color)]:
        match_rates = []
        for thresh in thresholds:
            filtered = df[df["raw_score"] >= thresh]
            if len(filtered) > 0:
                match_rates.append(100 * filtered["maps_to_fasta"].mean())
            else:
                match_rates.append(0)
        ax11.plot(thresholds, match_rates, "-", color=color, linewidth=2, label=name)
    ax11.set_xlabel("Raw Score Threshold")
    ax11.set_ylabel("Match Rate (%)")
    ax11.set_title("Match Rate vs Raw Score")
    ax11.legend(fontsize=8)
    ax11.set_ylim(0, 100)

    # 12. Match rate vs calibrated score threshold
    ax12 = fig.add_subplot(gs[2, 3])
    for df, name, color in [(alphanovo_df, "AlphaNovo", alphanovo_color), (instanovo_df, "InstaNovo", instanovo_color)]:
        match_rates = []
        for thresh in thresholds:
            filtered = df[df["calibrated_confidence"] >= thresh]
            if len(filtered) > 0:
                match_rates.append(100 * filtered["maps_to_fasta"].mean())
            else:
                match_rates.append(0)
        ax12.plot(thresholds, match_rates, "-", color=color, linewidth=2, label=name)
    ax12.set_xlabel("Calibrated Score Threshold")
    ax12.set_ylabel("Match Rate (%)")
    ax12.set_title("Match Rate vs Calibrated Score")
    ax12.legend(fontsize=8)
    ax12.set_ylim(0, 100)

    # =========================================================================
    # Row 4: Summary tables and additional analysis
    # =========================================================================

    # 13. Unique peptides at specific thresholds - bar chart
    ax13 = fig.add_subplot(gs[3, 0])
    score_thresholds = [0.5, 0.7, 0.9]
    x = np.arange(len(score_thresholds))
    width = 0.2

    for i, (df, name, color) in enumerate(
        [(alphanovo_df, "AlphaNovo", alphanovo_color), (instanovo_df, "InstaNovo", instanovo_color)]
    ):
        counts = []
        for thresh in score_thresholds:
            filtered = df[df["raw_score"] >= thresh]
            counts.append(filtered["normalized_seq"].nunique() / 1000)
        bars = ax13.bar(x + i * width - width / 2, counts, width, label=name, color=color)
        for bar in bars:
            ax13.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{bar.get_height():.0f}k",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax13.set_xlabel("Raw Score Threshold")
    ax13.set_ylabel("Unique Peptides (thousands)")
    ax13.set_title("Unique Peptides at Score Thresholds")
    ax13.set_xticks(x)
    ax13.set_xticklabels([f"≥{t}" for t in score_thresholds])
    ax13.legend(fontsize=8)

    # 14. Matched peptides at specific thresholds
    ax14 = fig.add_subplot(gs[3, 1])
    for i, (df, name, color) in enumerate(
        [(alphanovo_df, "AlphaNovo", alphanovo_color), (instanovo_df, "InstaNovo", instanovo_color)]
    ):
        counts = []
        for thresh in score_thresholds:
            filtered = df[(df["raw_score"] >= thresh) & df["maps_to_fasta"]]
            counts.append(filtered["normalized_seq"].nunique() / 1000)
        bars = ax14.bar(x + i * width - width / 2, counts, width, label=name, color=color)
        for bar in bars:
            ax14.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{bar.get_height():.0f}k",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax14.set_xlabel("Raw Score Threshold")
    ax14.set_ylabel("Matched Peptides (thousands)")
    ax14.set_title("FASTA-Matched Peptides at Thresholds")
    ax14.set_xticks(x)
    ax14.set_xticklabels([f"≥{t}" for t in score_thresholds])
    ax14.legend(fontsize=8)

    # 15. Overlap analysis - Venn-like comparison
    ax15 = fig.add_subplot(gs[3, 2])
    thresh = 0.7
    alphanovo_peps = set(alphanovo_df[alphanovo_df["raw_score"] >= thresh]["normalized_seq"].unique())
    instanovo_peps = set(instanovo_df[instanovo_df["raw_score"] >= thresh]["normalized_seq"].unique())

    only_alphanovo = len(alphanovo_peps - instanovo_peps)
    only_instanovo = len(instanovo_peps - alphanovo_peps)
    both = len(alphanovo_peps & instanovo_peps)

    categories = ["AlphaNovo\nonly", "Both", "InstaNovo\nonly"]
    values = [only_alphanovo / 1000, both / 1000, only_instanovo / 1000]
    colors_bar = [alphanovo_color, "#27ae60", instanovo_color]
    bars = ax15.bar(categories, values, color=colors_bar, edgecolor="white")
    for bar in bars:
        ax15.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{bar.get_height():.0f}k",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax15.set_ylabel("Unique Peptides (thousands)")
    ax15.set_title(f"Peptide Overlap (raw score ≥ {thresh})")

    # 16. Summary statistics text
    ax16 = fig.add_subplot(gs[3, 3])
    ax16.axis("off")

    summary_text = f"""Summary Statistics (raw score ≥ 0.7)

AlphaNovo:
  Total predictions: {len(alphanovo_df[alphanovo_df["raw_score"] >= 0.7]):,}
  Unique peptides: {alphanovo_df[alphanovo_df["raw_score"] >= 0.7]["normalized_seq"].nunique():,}
  FASTA matched: {alphanovo_df[(alphanovo_df["raw_score"] >= 0.7) & alphanovo_df["maps_to_fasta"]]["normalized_seq"].nunique():,}
  Match rate: {100 * alphanovo_df[alphanovo_df["raw_score"] >= 0.7]["maps_to_fasta"].mean():.1f}%

InstaNovo:
  Total predictions: {len(instanovo_df[instanovo_df["raw_score"] >= 0.7]):,}
  Unique peptides: {instanovo_df[instanovo_df["raw_score"] >= 0.7]["normalized_seq"].nunique():,}
  FASTA matched: {instanovo_df[(instanovo_df["raw_score"] >= 0.7) & instanovo_df["maps_to_fasta"]]["normalized_seq"].nunique():,}
  Match rate: {100 * instanovo_df[instanovo_df["raw_score"] >= 0.7]["maps_to_fasta"].mean():.1f}%

Overlap:
  Shared peptides: {both:,}
  AlphaNovo unique: {only_alphanovo:,}
  InstaNovo unique: {only_instanovo:,}
"""
    ax16.text(
        0.05,
        0.95,
        summary_text,
        transform=ax16.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.suptitle("AlphaNovo vs InstaNovo: FDR Analysis Comparison", fontsize=14, fontweight="bold", y=0.99)

    # Save
    plt.savefig(PLOT_DIR / "final_fdr_analysis.pdf", bbox_inches="tight", dpi=150)
    plt.savefig(PLOT_DIR / "final_fdr_analysis.png", bbox_inches="tight", dpi=150)
    plt.close()

    console.print(f"[green]  Saved: {PLOT_DIR}/final_fdr_analysis.pdf[/green]")


def save_filtered_results(df: pd.DataFrame) -> None:
    """Save filtered prediction sets."""
    console.print("\n[cyan]Saving filtered results...[/cyan]")

    output_dir = DATA_DIR / "final_filtered"
    output_dir.mkdir(exist_ok=True)

    # Best combined filter: score >= 0.7 & beam_margin >= 0.3
    high_conf = df[(df["score"] >= 0.7) & (df["beam_margin"] >= 0.3)].copy()
    high_conf.to_csv(output_dir / "high_confidence.csv", index=False)
    console.print(
        f"  high_confidence.csv: {len(high_conf):,} predictions ({100 * high_conf['maps_to_fasta'].mean():.1f}% match)"
    )

    # Very high confidence: score >= 0.9
    very_high = df[df["score"] >= 0.9].copy()
    very_high.to_csv(output_dir / "very_high_confidence.csv", index=False)
    console.print(
        f"  very_high_confidence.csv: {len(very_high):,} predictions ({100 * very_high['maps_to_fasta'].mean():.1f}% match)"
    )

    # With spectral validation
    spectral_valid = df[(df["score"] >= 0.7) & (df["spectral_angle"] >= 0.3)].copy()
    spectral_valid.to_csv(output_dir / "spectral_validated.csv", index=False)
    console.print(
        f"  spectral_validated.csv: {len(spectral_valid):,} predictions ({100 * spectral_valid['maps_to_fasta'].mean():.1f}% match)"
    )

    console.print(f"\n[green]Results saved to {output_dir}[/green]")


def main():
    console.print("\n[bold cyan]═══ AlphaNovo vs InstaNovo FDR Analysis ═══[/bold cyan]\n")

    # Load data
    alphanovo_df, instanovo_df = load_data()

    # Print statistics for both
    console.print("\n[bold]═══ AlphaNovo Statistics ═══[/bold]")
    print_feature_statistics(alphanovo_df)
    print_discrimination_analysis(alphanovo_df)

    console.print("\n[bold]═══ InstaNovo Statistics ═══[/bold]")
    # Rename columns for InstaNovo to match expected names
    instanovo_df_stats = instanovo_df.copy()
    instanovo_df_stats["score"] = instanovo_df_stats["raw_score"]
    print_feature_statistics(instanovo_df_stats)
    print_discrimination_analysis(instanovo_df_stats)

    # Create comparison plots
    create_plots(alphanovo_df, instanovo_df)

    # Save filtered results (AlphaNovo only for now)
    alphanovo_df["score"] = alphanovo_df["raw_score"]
    save_filtered_results(alphanovo_df)

    console.print("\n[bold green]Analysis complete![/bold green]\n")


if __name__ == "__main__":
    main()
