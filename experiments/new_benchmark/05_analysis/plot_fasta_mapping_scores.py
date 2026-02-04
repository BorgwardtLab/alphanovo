#!/usr/bin/env python3
"""Plot score reliability analysis using FASTA proteome matching.

Key Insight
-----------
FASTA matching provides a **lower bound on correctness**:
- FASTA match → Likely correct (peptide exists in proteome)
- No FASTA match → Unknown (could be correct but novel, or incorrect)

This means:
- High-confidence non-matches could be NOVEL DISCOVERIES (not errors!)
- Low-confidence MATCHES indicate MODEL UNDERCONFIDENCE (calibration issue)

The visualization focuses on:
1. Match rate vs score threshold (score reliability)
2. Cumulative matched peptides at each threshold
3. Low-confidence matches (underconfident predictions)

Plot Layout (2x3 grid)
----------------------
Row 1: AlphaNovo
Row 2: InstaNovo

Column 1 - Match Rate vs Score Threshold:
    Shows how the proportion of FASTA-matched peptides increases with higher
    score thresholds. A well-calibrated model should show higher match rates
    at higher confidence levels.

Column 2 - Cumulative Peptides:
    Shows total peptides and matched peptides at each score threshold.
    Helps visualize the trade-off between stringency and coverage.

Column 3 - Score Distribution of Matched Peptides:
    Focuses only on FASTA-matched peptides (known correct).
    Low scores in this distribution indicate underconfidence.

Ground Truth Interpretation
---------------------------
- FASTA-matched peptides: High confidence these are correct
- Non-matched peptides: Unknown - could be novel, PTMs, or errors
- We cannot use non-matches as "ground truth negatives"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import ahocorasick
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

# Data paths
DATA_DIR = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis")
FASTA_PATH = DATA_DIR / "7_uniprotkb_Monodelphis_domestica_2024_11_28.fasta"
PLOTS_DIR = DATA_DIR / "plots"
CACHE_DIR = DATA_DIR / "cache"


def load_fasta_as_concatenated_string(fasta_path: Path) -> str:
    """Load all protein sequences from FASTA and concatenate into a single string."""
    logger.info(f"Loading FASTA from {fasta_path}")
    sequences = []
    current_seq = []

    with open(fasta_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_seq:
                    sequences.append("".join(current_seq))
                current_seq = []
            else:
                current_seq.append(line)
        if current_seq:
            sequences.append("".join(current_seq))

    logger.info(f"Loaded {len(sequences):,} protein sequences from FASTA")
    concatenated = "#".join(sequences)
    logger.info(f"Concatenated proteome size: {len(concatenated):,} characters")
    return concatenated


def normalize_sequence(seq: str) -> str:
    """Normalize sequence - remove modifications, keep only amino acids."""
    if pd.isna(seq):
        return ""
    seq = re.sub(r"\[UNIMOD:\d+\]", "", str(seq))
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join(c.upper() for c in seq if c.upper() in valid_aa)


def load_alphanovo_raw() -> pd.DataFrame:
    """Load AlphaNoVo predictions without Winnow calibration."""
    path = DATA_DIR / "winnow_alphapeptdeep/alphanovo_calibrated.csv"
    logger.info(f"Loading AlphaNoVo raw predictions from {path}")
    df = pd.read_csv(path, usecols=["peptide_prediction_detokenized_unmodified", "score"])
    df["sequence"] = df["peptide_prediction_detokenized_unmodified"].apply(normalize_sequence)
    df["raw_score"] = df["score"]
    logger.info(f"Loaded {len(df):,} AlphaNoVo predictions")
    return df[["sequence", "raw_score"]].dropna()


def load_alphanovo_winnow() -> pd.DataFrame:
    """Load AlphaNoVo predictions with Winnow calibration."""
    path = DATA_DIR / "winnow_results/alphanovo_calibrated/calibrated_results.csv"
    logger.info(f"Loading AlphaNoVo Winnow predictions from {path}")
    df = pd.read_csv(path, usecols=["prediction_untokenised", "confidence", "calibrated_confidence"])
    df["sequence"] = df["prediction_untokenised"].apply(normalize_sequence)
    df["raw_score"] = df["confidence"]
    df["winnow_score"] = df["calibrated_confidence"]
    logger.info(f"Loaded {len(df):,} AlphaNoVo Winnow predictions")
    return df[["sequence", "raw_score", "winnow_score"]].dropna()


def load_instanovo_raw() -> pd.DataFrame:
    """Load InstaNovo predictions without Winnow calibration."""
    path = DATA_DIR / "winnow_results/instanovo/preprocessed_predictions.csv"
    logger.info(f"Loading InstaNovo raw predictions from {path}")
    df = pd.read_csv(path, usecols=["preds", "log_probs"])
    df["sequence"] = df["preds"].apply(normalize_sequence)
    df["raw_score"] = np.exp(df["log_probs"])
    logger.info(f"Loaded {len(df):,} InstaNovo predictions")
    return df[["sequence", "raw_score"]].dropna()


def load_instanovo_winnow() -> pd.DataFrame:
    """Load InstaNovo predictions with Winnow calibration."""
    path = DATA_DIR / "winnow_results/instanovo_calibrated/calibrated_results.csv"
    logger.info(f"Loading InstaNovo Winnow predictions from {path}")
    df = pd.read_csv(
        path,
        usecols=["prediction_untokenised", "confidence", "calibrated_confidence"],
    )
    df["sequence"] = df["prediction_untokenised"].apply(normalize_sequence)
    df["raw_score"] = df["confidence"]
    df["winnow_score"] = df["calibrated_confidence"]
    logger.info(f"Loaded {len(df):,} InstaNovo Winnow predictions")
    return df[["sequence", "raw_score", "winnow_score"]].dropna()


def find_peptides_in_proteome(unique_seqs: list[str], proteome_string: str) -> set[str]:
    """Find which peptides exist in the proteome using Aho-Corasick."""
    logger.info(f"  Building Aho-Corasick automaton for {len(unique_seqs):,} sequences...")

    automaton = ahocorasick.Automaton()
    valid_seqs = [seq for seq in unique_seqs if seq and len(seq) >= 5]

    if not valid_seqs:
        logger.warning("  No valid sequences (>= 5 chars) to search for!")
        return set()

    for seq in valid_seqs:
        automaton.add_word(seq, seq)
    automaton.make_automaton()

    logger.info(f"  Scanning proteome ({len(proteome_string):,} chars) for {len(valid_seqs):,} valid sequences...")
    found_peptides = set()
    for _, peptide in automaton.iter(proteome_string):
        found_peptides.add(peptide)

    logger.info(f"  Found {len(found_peptides):,} peptides in proteome")
    return found_peptides


def annotate_fasta_mapping(df: pd.DataFrame, proteome_string: str) -> pd.DataFrame:
    """Add column indicating if peptide maps to FASTA using Aho-Corasick."""
    logger.info("Checking peptide mapping to FASTA...")
    df = df.copy()

    unique_seqs = list(df["sequence"].unique())
    logger.info(f"  {len(unique_seqs):,} unique sequences to check...")

    found_peptides = find_peptides_in_proteome(unique_seqs, proteome_string)

    seq_to_mapped = {}
    for seq in unique_seqs:
        if not seq or len(seq) < 5:
            seq_to_mapped[seq] = False
        else:
            seq_to_mapped[seq] = seq in found_peptides

    df["maps_to_fasta"] = df["sequence"].map(seq_to_mapped)

    n_mapped = df["maps_to_fasta"].sum()
    logger.info(f"  {n_mapped:,} / {len(df):,} peptides map to FASTA ({100 * n_mapped / len(df):.1f}%)")
    return df


def compute_fasta_mappings() -> dict[str, pd.DataFrame]:
    """Compute FASTA mappings for all datasets."""
    proteome_string = load_fasta_as_concatenated_string(FASTA_PATH)

    logger.info("\n=== Loading AlphaNoVo data ===")
    alphanovo_raw = load_alphanovo_raw()
    alphanovo_winnow = load_alphanovo_winnow()

    logger.info("\n=== Loading InstaNovo data ===")
    instanovo_raw = load_instanovo_raw()
    instanovo_winnow = load_instanovo_winnow()

    logger.info("\n=== Annotating FASTA mapping ===")
    alphanovo_raw = annotate_fasta_mapping(alphanovo_raw, proteome_string)
    alphanovo_winnow = annotate_fasta_mapping(alphanovo_winnow, proteome_string)
    instanovo_raw = annotate_fasta_mapping(instanovo_raw, proteome_string)
    instanovo_winnow = annotate_fasta_mapping(instanovo_winnow, proteome_string)

    return {
        "alphanovo_raw": alphanovo_raw,
        "alphanovo_winnow": alphanovo_winnow,
        "instanovo_raw": instanovo_raw,
        "instanovo_winnow": instanovo_winnow,
    }


def save_cached_results(data: dict[str, pd.DataFrame]) -> None:
    """Save computed results to cache."""
    CACHE_DIR.mkdir(exist_ok=True)
    for name, df in data.items():
        path = CACHE_DIR / f"{name}_with_fasta_mapping.parquet"
        df.to_parquet(path)
        logger.info(f"Saved {name} to {path}")


def load_cached_results() -> dict[str, pd.DataFrame] | None:
    """Load cached results if available."""
    expected_files = [
        "alphanovo_raw_with_fasta_mapping.parquet",
        "alphanovo_winnow_with_fasta_mapping.parquet",
        "instanovo_raw_with_fasta_mapping.parquet",
        "instanovo_winnow_with_fasta_mapping.parquet",
    ]

    if not CACHE_DIR.exists():
        return None

    for fname in expected_files:
        if not (CACHE_DIR / fname).exists():
            return None

    logger.info("Loading cached results...")
    return {
        "alphanovo_raw": pd.read_parquet(CACHE_DIR / "alphanovo_raw_with_fasta_mapping.parquet"),
        "alphanovo_winnow": pd.read_parquet(CACHE_DIR / "alphanovo_winnow_with_fasta_mapping.parquet"),
        "instanovo_raw": pd.read_parquet(CACHE_DIR / "instanovo_raw_with_fasta_mapping.parquet"),
        "instanovo_winnow": pd.read_parquet(CACHE_DIR / "instanovo_winnow_with_fasta_mapping.parquet"),
    }


def load_alphanovo_calibrated() -> pd.DataFrame | None:
    """Load AlphaNovo predictions with beam features and spectral calibration."""
    # Try Koina-calibrated predictions first
    koina_path = DATA_DIR / "winnow_koina" / "all_calibrated.csv"
    if koina_path.exists():
        logger.info(f"Loading AlphaNovo Koina-calibrated predictions from {koina_path}")
        df = pd.read_csv(koina_path)
        df["sequence"] = df["peptide_prediction_detokenized_unmodified"].apply(normalize_sequence)
        df["raw_score"] = df["score"]
        # Map column names
        if "koina_spectral_angle" in df.columns:
            df["spectral_angle"] = df["koina_spectral_angle"]
        if "winnow_koina_calibrated" in df.columns:
            df["calibrated_confidence"] = df["winnow_koina_calibrated"]
        logger.info(f"Loaded {len(df):,} AlphaNovo Koina-calibrated predictions")
        return df

    # Fallback to AlphaPeptDeep calibration
    path = DATA_DIR / "winnow_beam_with_spectra" / "all_calibrated.csv"
    if not path.exists():
        logger.warning(f"AlphaNovo calibrated predictions not found at {path}")
        return None

    logger.info(f"Loading AlphaNovo calibrated predictions from {path}")
    df = pd.read_csv(
        path,
        usecols=[
            "peptide_prediction_detokenized_unmodified",
            "score",
            "calibrated_confidence",
            "beam_margin",
            "alphapeptdeep_spectral_angle",
        ],
    )
    df["sequence"] = df["peptide_prediction_detokenized_unmodified"].apply(normalize_sequence)
    df["raw_score"] = df["score"]
    df["spectral_angle"] = df["alphapeptdeep_spectral_angle"]
    logger.info(f"Loaded {len(df):,} AlphaNovo calibrated predictions")
    return df


def load_instanovo_calibrated() -> pd.DataFrame | None:
    """Load InstaNovo predictions with spectral calibration and beam features."""
    path = DATA_DIR / "instanovo_with_spectra" / "all_calibrated.csv"
    if not path.exists():
        path = DATA_DIR / "winnow_alphapeptdeep_calibrated" / "instanovo" / "all_calibrated.csv"

    if not path.exists():
        logger.warning("InstaNovo calibrated predictions not found")
        return None

    logger.info(f"Loading InstaNovo calibrated predictions from {path}")

    all_cols = pd.read_csv(path, nrows=0).columns.tolist()

    usecols = [
        "preds",
        "confidence",
        "calibrated_confidence",
        "alphapeptdeep_spectral_angle",
    ]

    if "log_probs_beam_1" in all_cols and "log_probs_beam_2" in all_cols:
        usecols.extend(["log_probs_beam_1", "log_probs_beam_2"])

    df = pd.read_csv(path, usecols=usecols)
    df["sequence"] = df["preds"].apply(normalize_sequence)
    df["raw_score"] = df["confidence"]

    if "log_probs_beam_1" in df.columns and "log_probs_beam_2" in df.columns:
        df["beam_margin"] = df["log_probs_beam_1"] - df["log_probs_beam_2"]
        logger.info("  Computed beam margin from beam search outputs")

    logger.info(f"Loaded {len(df):,} InstaNovo calibrated predictions")
    return df


def compute_match_rate_curve(
    df: pd.DataFrame, score_col: str, thresholds: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute match rate, total count, and matched count at each threshold."""
    match_rates = []
    total_counts = []
    matched_counts = []

    for thresh in thresholds:
        subset = df[df[score_col] >= thresh]
        total = len(subset)
        matched = subset["maps_to_fasta"].sum()
        rate = matched / total if total > 0 else 0

        match_rates.append(rate)
        total_counts.append(total)
        matched_counts.append(matched)

    return np.array(match_rates), np.array(total_counts), np.array(matched_counts)


def plot_score_distributions(data: dict[str, pd.DataFrame]) -> None:
    """Create plots showing score reliability (match rate vs threshold)."""
    PLOTS_DIR.mkdir(exist_ok=True)

    alphanovo_raw = data["alphanovo_raw"]
    instanovo_raw = data["instanovo_raw"]

    # Load calibrated data
    alphanovo_calibrated = load_alphanovo_calibrated()
    instanovo_calibrated = load_instanovo_calibrated()

    # Annotate calibrated data
    proteome_string = load_fasta_as_concatenated_string(FASTA_PATH)
    if alphanovo_calibrated is not None:
        alphanovo_calibrated = annotate_fasta_mapping(alphanovo_calibrated, proteome_string)
    if instanovo_calibrated is not None:
        instanovo_calibrated = annotate_fasta_mapping(instanovo_calibrated, proteome_string)

    # Colors
    color_primary = "#3498db"  # Blue
    color_secondary = "#e74c3c"  # Red
    color_matched = "#27ae60"  # Green
    color_total = "#95a5a6"  # Gray

    thresholds = np.linspace(0, 0.99, 100)
    bins = np.linspace(0, 1, 51)

    fig, axes = plt.subplots(2, 4, figsize=(22, 10))

    # ========== Row 1: AlphaNovo ==========
    df = alphanovo_calibrated if alphanovo_calibrated is not None else alphanovo_raw

    # Plot 1: Match Rate vs Score Threshold
    ax = axes[0, 0]
    match_rates, total_counts, matched_counts = compute_match_rate_curve(df, "raw_score", thresholds)
    ax.plot(thresholds, match_rates * 100, color=color_primary, linewidth=2, label="Raw Score")

    if alphanovo_calibrated is not None and "calibrated_confidence" in df.columns:
        match_rates_cal, _, _ = compute_match_rate_curve(df, "calibrated_confidence", thresholds)
        ax.plot(
            thresholds,
            match_rates_cal * 100,
            color=color_secondary,
            linewidth=2,
            linestyle="--",
            label="Calibrated Score",
        )

    ax.set_xlabel("Score Threshold")
    ax.set_ylabel("Match Rate (%)")
    ax.set_title("AlphaNovo: Score Reliability\n(higher score → higher match rate)")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.axhline(y=50, color="gray", linestyle=":", alpha=0.5)
    ax.grid(True, alpha=0.3)

    # Plot 2: Cumulative Peptides vs Threshold
    ax = axes[0, 1]
    match_rates, total_counts, matched_counts = compute_match_rate_curve(df, "raw_score", thresholds)
    ax.fill_between(thresholds, total_counts / 1000, alpha=0.3, color=color_total, label="Total")
    ax.fill_between(thresholds, matched_counts / 1000, alpha=0.5, color=color_matched, label="FASTA Matched")
    ax.plot(thresholds, total_counts / 1000, color=color_total, linewidth=2)
    ax.plot(thresholds, matched_counts / 1000, color=color_matched, linewidth=2)

    ax.set_xlabel("Score Threshold")
    ax.set_ylabel("Peptides (thousands)")
    ax.set_title("AlphaNovo: Peptide Counts at Threshold\n(trade-off: stringency vs coverage)")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.3)

    # Plot 3: Score Distribution of MATCHED peptides only (underconfidence analysis)
    ax = axes[0, 2]
    matched_df = df[df["maps_to_fasta"]]

    # Highlight low-confidence matches
    low_conf_matched = matched_df[matched_df["raw_score"] < 0.5]
    high_conf_matched = matched_df[matched_df["raw_score"] >= 0.5]

    ax.hist(
        low_conf_matched["raw_score"],
        bins=bins,
        alpha=0.7,
        color=color_secondary,
        label=f"Score < 0.5: {len(low_conf_matched):,} (underconfident)",
        edgecolor="white",
    )
    ax.hist(
        high_conf_matched["raw_score"],
        bins=bins,
        alpha=0.7,
        color=color_matched,
        label=f"Score ≥ 0.5: {len(high_conf_matched):,}",
        edgecolor="white",
    )

    ax.set_xlabel("Raw Score")
    ax.set_ylabel("Count")
    ax.set_title("AlphaNovo: FASTA-Matched Peptides Only\n(low scores = model underconfidence)")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 1)

    # Plot 4: Winnow Score Distribution - Matched vs Unmatched
    ax = axes[0, 3]
    if "calibrated_confidence" in df.columns:
        matched_scores = df[df["maps_to_fasta"]]["calibrated_confidence"]
        unmatched_scores = df[~df["maps_to_fasta"]]["calibrated_confidence"]

        ax.hist(
            unmatched_scores,
            bins=bins,
            alpha=0.6,
            color=color_secondary,
            label=f"Non-matched: {len(unmatched_scores):,}",
            density=True,
            edgecolor="white",
        )
        ax.hist(
            matched_scores,
            bins=bins,
            alpha=0.6,
            color=color_matched,
            label=f"FASTA matched: {len(matched_scores):,}",
            density=True,
            edgecolor="white",
        )

        # Add median lines
        ax.axvline(matched_scores.median(), color=color_matched, linestyle="--", linewidth=2, alpha=0.8)
        ax.axvline(unmatched_scores.median(), color=color_secondary, linestyle="--", linewidth=2, alpha=0.8)

        ax.set_xlabel("Winnow Calibrated Score")
        ax.set_ylabel("Density")
        ax.set_title(
            f"AlphaNovo: Winnow Score by FASTA Match\n(median: matched={matched_scores.median():.2f}, non-matched={unmatched_scores.median():.2f})"
        )
        ax.legend(fontsize=8)
        ax.set_xlim(0, 1)
    else:
        ax.text(0.5, 0.5, "No calibrated scores", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("AlphaNovo: Winnow Score by FASTA Match")

    # ========== Row 2: InstaNovo ==========
    df = instanovo_calibrated if instanovo_calibrated is not None else instanovo_raw

    # Plot 5: Match Rate vs Score Threshold
    ax = axes[1, 0]
    match_rates, total_counts, matched_counts = compute_match_rate_curve(df, "raw_score", thresholds)
    ax.plot(thresholds, match_rates * 100, color=color_primary, linewidth=2, label="Raw Score")

    if instanovo_calibrated is not None and "calibrated_confidence" in df.columns:
        match_rates_cal, _, _ = compute_match_rate_curve(df, "calibrated_confidence", thresholds)
        ax.plot(
            thresholds,
            match_rates_cal * 100,
            color=color_secondary,
            linewidth=2,
            linestyle="--",
            label="Calibrated Score",
        )

    ax.set_xlabel("Score Threshold")
    ax.set_ylabel("Match Rate (%)")
    ax.set_title("InstaNovo: Score Reliability\n(higher score → higher match rate)")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.axhline(y=50, color="gray", linestyle=":", alpha=0.5)
    ax.grid(True, alpha=0.3)

    # Plot 6: Cumulative Peptides vs Threshold
    ax = axes[1, 1]
    match_rates, total_counts, matched_counts = compute_match_rate_curve(df, "raw_score", thresholds)
    ax.fill_between(thresholds, total_counts / 1000, alpha=0.3, color=color_total, label="Total")
    ax.fill_between(thresholds, matched_counts / 1000, alpha=0.5, color=color_matched, label="FASTA Matched")
    ax.plot(thresholds, total_counts / 1000, color=color_total, linewidth=2)
    ax.plot(thresholds, matched_counts / 1000, color=color_matched, linewidth=2)

    ax.set_xlabel("Score Threshold")
    ax.set_ylabel("Peptides (thousands)")
    ax.set_title("InstaNovo: Peptide Counts at Threshold\n(trade-off: stringency vs coverage)")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.3)

    # Plot 7: Score Distribution of MATCHED peptides only
    ax = axes[1, 2]
    matched_df = df[df["maps_to_fasta"]]

    low_conf_matched = matched_df[matched_df["raw_score"] < 0.5]
    high_conf_matched = matched_df[matched_df["raw_score"] >= 0.5]

    ax.hist(
        low_conf_matched["raw_score"],
        bins=bins,
        alpha=0.7,
        color=color_secondary,
        label=f"Score < 0.5: {len(low_conf_matched):,} (underconfident)",
        edgecolor="white",
    )
    ax.hist(
        high_conf_matched["raw_score"],
        bins=bins,
        alpha=0.7,
        color=color_matched,
        label=f"Score ≥ 0.5: {len(high_conf_matched):,}",
        edgecolor="white",
    )

    ax.set_xlabel("Raw Score")
    ax.set_ylabel("Count")
    ax.set_title("InstaNovo: FASTA-Matched Peptides Only\n(low scores = model underconfidence)")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 1)

    # Plot 8: Winnow Score Distribution - Matched vs Unmatched
    ax = axes[1, 3]
    if "calibrated_confidence" in df.columns:
        matched_scores = df[df["maps_to_fasta"]]["calibrated_confidence"]
        unmatched_scores = df[~df["maps_to_fasta"]]["calibrated_confidence"]

        ax.hist(
            unmatched_scores,
            bins=bins,
            alpha=0.6,
            color=color_secondary,
            label=f"Non-matched: {len(unmatched_scores):,}",
            density=True,
            edgecolor="white",
        )
        ax.hist(
            matched_scores,
            bins=bins,
            alpha=0.6,
            color=color_matched,
            label=f"FASTA matched: {len(matched_scores):,}",
            density=True,
            edgecolor="white",
        )

        # Add median lines
        ax.axvline(matched_scores.median(), color=color_matched, linestyle="--", linewidth=2, alpha=0.8)
        ax.axvline(unmatched_scores.median(), color=color_secondary, linestyle="--", linewidth=2, alpha=0.8)

        ax.set_xlabel("Winnow Calibrated Score")
        ax.set_ylabel("Density")
        ax.set_title(
            f"InstaNovo: Winnow Score by FASTA Match\n(median: matched={matched_scores.median():.2f}, non-matched={unmatched_scores.median():.2f})"
        )
        ax.legend(fontsize=8)
        ax.set_xlim(0, 1)
    else:
        ax.text(0.5, 0.5, "No calibrated scores", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("InstaNovo: Winnow Score by FASTA Match")

    plt.suptitle(
        "Score Reliability Analysis: FASTA Match Rate as Lower Bound on Correctness\n"
        "(Non-matching peptides could be novel discoveries, not necessarily errors)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    output_path = PLOTS_DIR / "fasta_mapping_score_distributions.pdf"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    logger.info(f"\nSaved plot to {output_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("SCORE RELIABILITY SUMMARY")
    print("=" * 70)
    print("\nInterpretation:")
    print("  - Match Rate: % of predictions at threshold that match FASTA (lower bound on precision)")
    print("  - Higher match rate at higher scores = well-calibrated model")
    print("  - Low-confidence matches = model is underconfident on these peptides")
    print("  - High-confidence non-matches = potentially novel peptides (NOT necessarily errors)")

    for name, df in [
        ("AlphaNovo", alphanovo_calibrated if alphanovo_calibrated is not None else alphanovo_raw),
        ("InstaNovo", instanovo_calibrated if instanovo_calibrated is not None else instanovo_raw),
    ]:
        total = len(df)
        matched = df["maps_to_fasta"].sum()
        overall_rate = matched / total * 100

        # At different thresholds
        high_conf = df[df["raw_score"] >= 0.7]
        high_conf_matched = high_conf["maps_to_fasta"].sum()
        high_conf_rate = high_conf_matched / len(high_conf) * 100 if len(high_conf) > 0 else 0

        low_conf = df[df["raw_score"] < 0.5]
        low_conf_matched = low_conf["maps_to_fasta"].sum()

        print(f"\n{name}:")
        print(f"  Overall: {matched:,}/{total:,} matched ({overall_rate:.1f}%)")
        print(f"  At score ≥ 0.7: {high_conf_matched:,}/{len(high_conf):,} matched ({high_conf_rate:.1f}%)")
        print(f"  Underconfident (matched but score < 0.5): {low_conf_matched:,} peptides")


def run_on_cluster() -> dict[str, pd.DataFrame]:
    """Run computation on cluster using submitit."""
    import submitit

    logger.info("Submitting job to cluster partition p.hpcl8...")

    executor = submitit.AutoExecutor(folder=str(DATA_DIR / "submitit_logs"))
    executor.update_parameters(
        slurm_partition="p.hpcl8",
        timeout_min=30,
        cpus_per_task=4,
        mem_gb=32,
        name="fasta_mapping",
    )

    job = executor.submit(compute_fasta_mappings)
    logger.info(f"Submitted job {job.job_id}")
    logger.info("Waiting for job to complete...")

    data = job.result()
    save_cached_results(data)
    return data


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Plot score reliability analysis using FASTA matching")
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="Submit computation to cluster via submitit",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Force recomputation even if cache exists",
    )
    parser.add_argument(
        "--compute-only",
        action="store_true",
        help="Only compute and cache results, don't plot",
    )
    args = parser.parse_args()

    if args.cluster or args.compute_only:
        matplotlib.use("Agg")

    data = None
    if not args.force_recompute:
        data = load_cached_results()

    if data is None:
        if args.cluster:
            data = run_on_cluster()
        else:
            logger.info("Running computation locally...")
            data = compute_fasta_mappings()
            save_cached_results(data)

    if not args.compute_only:
        plot_score_distributions(data)

    logger.info("Done!")


if __name__ == "__main__":
    main()
