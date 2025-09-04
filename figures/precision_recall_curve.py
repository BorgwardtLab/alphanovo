#!/usr/bin/env python3
"""
precision_recall_curve.py
--------------------------

Generates precision-recall curves comparing AlphaNovo performance against
competitor models (InstaNovo, PiPrimeNovo, Casanovo) for peptide sequence
prediction tasks.

The script:
1. Loads AlphaNovo inference results from the standardized directory structure
2. Loads tokenized competitor model predictions from CSV files (output from

  python alphanovo/utils/evals/eval_casanovo_predictions.py \
    /fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/casanovo_results/five_species/ \
    --mgf_dir /fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/mgf/ \
    --output /dev/null \
    --export-tokenized-with-metrics \
    --output-tokenized casanovo_pred_sequences_with_scores.csv

    and so on for the other models)
3. Merges predictions with spectral library data
4. Computes precision-recall curves based on model confidence scores
5. Generates a comparative plot showing model performance trade-offs
6. Saves the figure and displays it interactively

Usage:
    python precision_recall_curve.py
"""

import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from alphabase.spectral_library.flat import SpecLibFlat
from pyprojroot import here

from alphanovo.constants import TOKENS
from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.figures.visual_config import EDGE_COLORS, PLOT_RCPARAMS, apply_style

apply_style()

alphabet = Alphabet(TOKENS)


def decode_to_list(prediction: str) -> list[str]:
    indices = torch.Tensor(ast.literal_eval(prediction.split("(")[1].split(")")[0]))
    indices = alphabet._remove_special_tokens(indices)
    indices = alphabet._decode_to_mass_equivalent(indices)  # type: ignore
    return [alphabet.idx_to_tok[int(i.item())] for i in indices]


def decode_from_list(prediction: str) -> list[str]:
    indices = torch.Tensor(ast.literal_eval(prediction))
    indices = alphabet._remove_special_tokens(indices)
    indices = alphabet._decode_to_mass_equivalent(indices)  # type: ignore
    return [alphabet.idx_to_tok[int(i.item())] for i in indices]


def load_model_predictions(csv_path: str | Path, species: str) -> pd.DataFrame:
    """Load and filter model predictions for a specific species."""
    df = pd.read_csv(csv_path)
    if "species" in df.columns:
        df = df[df["species"] == species].copy()

    if "is_correct" not in df.columns and all(col in df.columns for col in ["pred_sequences", "mgf_sequences"]):
        for col in ["pred_sequences", "mgf_sequences"]:
            df[col] = df[col].apply(decode_from_list)
        df["is_correct"] = df["pred_sequences"] == df["mgf_sequences"]

    return df


def find_inference_files(base_path: str | Path, species: str, n_peaks: str = "475") -> tuple[Path | None, Path]:
    """Find AlphaNovo inference CSV files for a species."""
    species_dir = Path(base_path) / f"n_peaks_{n_peaks}" / species

    if not species_dir.exists():
        raise FileNotFoundError(f"Species directory not found: {species_dir}")

    prediction_files = list(species_dir.glob("*_predictions.csv"))

    if not prediction_files:
        raise FileNotFoundError(f"No prediction CSV files found in {species_dir}")

    prediction_csv = prediction_files[0]
    hdf_path = Path(f"/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.7/filtered_validation/{species}.hdf")

    return prediction_csv, hdf_path


def load_alphanovo_data(base_path: str | Path, species: str, n_peaks: str = "475") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load AlphaNovo inference results and spectral library."""
    # Find inference files
    inference_csv, hdf_path = find_inference_files(base_path, species, n_peaks)

    print(f"Loading AlphaNovo predictions from: {inference_csv}")
    df = pd.read_csv(inference_csv)

    # Load spectral library
    speclib = SpecLibFlat()
    speclib.load_hdf(hdf_path)
    speclib.precursor_df["nAA"] = speclib.precursor_df["nAA"].astype(int)

    return df, speclib.precursor_df


def merge_model_predictions(
    alphanovo_df: pd.DataFrame, precursor_df: pd.DataFrame, competitor_dfs: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Merge AlphaNovo and competitor predictions into precursor dataframe."""
    truths = alphanovo_df["truth"].apply(decode_to_list)
    preds = alphanovo_df["peptide_prediction"].apply(decode_to_list)

    prec = precursor_df.copy()
    prec["truth"] = truths
    prec["pred"] = preds
    prec["is_pred_correct"] = truths == preds
    prec["score"] = alphanovo_df["score"]

    for model_name, comp_df in competitor_dfs.items():
        model_lower = model_name.lower()
        prec[f"{model_lower}_pred"] = comp_df["pred_sequences"].to_numpy()
        prec[f"is_{model_lower}_pred_correct"] = (comp_df["pred_sequences"] == comp_df["mgf_sequences"]).to_numpy()
        prec[f"{model_lower}_score"] = comp_df["score"].to_numpy()

    return prec


def compute_precision_recall_curve(scores: np.ndarray, correct: np.ndarray) -> tuple[list[float], list[float]]:
    """Compute precision-recall curve from scores and correctness labels."""
    finite_mask = np.isfinite(scores)
    scores = scores[finite_mask]
    correct = correct[finite_mask].astype(bool)

    if len(scores) == 0:
        return [], []

    sort_idx = np.argsort(scores)[::-1]
    sorted_scores = scores[sort_idx]
    sorted_correct = correct[sort_idx]

    unique_scores = np.unique(sorted_scores)
    thr = np.sort(unique_scores)[::-1]

    acc, cov = [], []
    for t in thr:
        keep = sorted_scores >= t
        if keep.any():
            acc.append(sorted_correct[keep].mean())
            cov.append(keep.mean())

    return cov, acc


def plot_precision_recall_curves(
    merged_df: pd.DataFrame, models_config: dict[str, dict[str, str]], output_path: str | Path, plot_config: dict
) -> None:
    """Generate and save precision-recall curves plot."""

    plt.rcParams.update(PLOT_RCPARAMS)

    fig, ax = plt.subplots(figsize=plot_config["figsize"])

    for name, cfg in models_config.items():
        scores = merged_df[cfg["score_col"]].to_numpy()
        correct = merged_df[cfg["correct_col"]].to_numpy()

        cov, acc = compute_precision_recall_curve(scores, correct)

        if not cov:  # Skip if no valid data
            print(f"Warning: No finite scores for {name}, skipping curve")
            continue

        ax.plot(cov, acc, label=name, color=cfg["edge_color"], lw=2)

    # Styling
    ax.set(xlabel="Fraction of predictions retained")
    ax.set_xlim(plot_config["xlim"])
    ax.set_ylim(plot_config["ylim"])
    ax.grid(alpha=0.3)
    ax.legend(frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()


def main(species: str = "Phaeodactylum_tricornutum", n_peaks: str = "475") -> None:
    """Main function to run precision-recall analysis."""
    base_path = "/fs/pool/pool-mann-borgwardt/alphanovo/inference/five_sp_filtered"

    competitor_csvs = {
        "piprimenovo": "/fs/home/lebedev/alphapeptseq/piprimenovo_pred_sequences_with_scores.csv",
        "instanovo": "/fs/home/lebedev/alphapeptseq/instanovo_pred_sequences_with_scores.csv",
        "casanovo": "/fs/home/lebedev/alphapeptseq/casanovo_pred_sequences_with_scores.csv",
    }

    models_config = {
        "AlphaNovo": {
            "score_col": "score",
            "correct_col": "is_pred_correct",
            "edge_color": EDGE_COLORS["AlphaNovo"],
        },
        "InstaNovo": {
            "score_col": "instanovo_score",
            "correct_col": "is_instanovo_pred_correct",
            "edge_color": EDGE_COLORS["InstaNovo"],
        },
        "PiPrimeNovo": {
            "score_col": "piprimenovo_score",
            "correct_col": "is_piprimenovo_pred_correct",
            "edge_color": EDGE_COLORS["PiPrimeNovo"],
        },
        "Casanovo": {
            "score_col": "casanovo_score",
            "correct_col": "is_casanovo_pred_correct",
            "edge_color": EDGE_COLORS["CasaNovo"],
        },
    }

    plot_config = {"figsize": (10, 8), "xlim": (0, 1.01), "ylim": (0.01, 1.01)}

    print(f"Loading AlphaNovo data for {species} (n_peaks={n_peaks})...")
    alphanovo_df, precursor_df = load_alphanovo_data(base_path, species, n_peaks)

    print(f"Loading competitor predictions for {species}...")
    competitor_dfs = {}
    for model_name, csv_path in competitor_csvs.items():
        df = load_model_predictions(csv_path, species)
        if not df.empty:
            if "is_correct" in df.columns:
                df[f"is_{model_name}_pred_correct"] = df["is_correct"]
            else:
                df[f"is_{model_name}_pred_correct"] = df["pred_sequences"] == df["mgf_sequences"]
            competitor_dfs[model_name] = df
            print(f"  {model_name.title()}: {len(df)} predictions")

    print("Merging predictions...")
    merged_df = merge_model_predictions(alphanovo_df, precursor_df, competitor_dfs)
    print(f"Merged precursor entries: {len(merged_df):,}")

    output_path = here() / f"precision_recall_curve_{species}.png"
    print("Generating precision-recall curves plot...")
    plot_precision_recall_curves(merged_df, models_config, output_path, plot_config)

    print(f"Plot saved to: {output_path}")


if __name__ == "__main__":
    main()
