#!/usr/bin/env python3
"""
prec_recall_sliding.py
----------------------

Generates an animated precision-recall curve showing how model performance
varies with confidence threshold. Creates a sliding dot animation with
accompanying quantity and quality bar charts.

The script:
1. Loads model predictions from a pickle file or CSV
2. Computes precision-recall curves across different confidence thresholds
3. Creates an animated plot with a traveling dot and side bar charts
4. Saves the animation as a GIF file

The animation shows:
- Left panel: Precision-recall curve with moving dot
- Right panels: Quantity (% data retained) and Quality (% correct) bars

Usage:
    python prec_recall_sliding.py  # Uses default data source

Or import as module:
    from prec_recall_sliding import create_sliding_animation
    create_sliding_animation(df, model_name="MyModel")
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec

from alphanovo.utils.figures.visual_config import EDGE_COLORS, FONT_SIZES, PLOT_RCPARAMS, apply_style, lighten_color

apply_style()


def load_data_source(source_path: str | Path) -> pd.DataFrame:
    """Load data CSV."""
    source_path = Path(source_path)
    df = pd.read_csv(source_path)
    if "is_pred_correct" not in df.columns and "truth" in df.columns and "peptide_prediction" in df.columns:
        import ast  # noqa: PLC0415

        import torch  # noqa: PLC0415

        from alphanovo.constants import TOKENS  # noqa: PLC0415
        from alphanovo.tokenizers.tokenizers import Alphabet  # noqa: PLC0415

        alphabet = Alphabet(TOKENS)

        def decode_to_list(prediction: str) -> list[str]:
            indices = torch.Tensor(ast.literal_eval(prediction.split("(")[1].split(")", maxsplit=1)[0]))
            indices = alphabet._remove_special_tokens(indices)
            indices = alphabet._decode_to_mass_equivalent(indices)
            return [alphabet.idx_to_tok[int(i.item())] for i in indices]

        truths = df["truth"].apply(decode_to_list)
        preds = df["peptide_prediction"].apply(decode_to_list)
        df["is_pred_correct"] = truths == preds

    return df


def compute_threshold_metrics(
    df: pd.DataFrame, score_col: str = "score", correct_col: str = "is_pred_correct", n_thresholds: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute precision-recall metrics across threshold values."""
    scores = df[score_col].to_numpy()
    correct = df[correct_col].to_numpy().astype(bool)

    thresholds = np.quantile(scores, np.linspace(0, 1, n_thresholds))
    coverage = []
    accuracy = []

    for threshold in thresholds:
        keep = scores >= threshold
        coverage.append(keep.mean() if keep.any() else np.nan)  # fraction kept
        accuracy.append(correct[keep].mean() if keep.any() else np.nan)  # precision

    return thresholds, np.asarray(coverage), np.asarray(accuracy)


def create_sliding_animation(  # noqa: PLR0913
    df: pd.DataFrame,
    model_name: str = "AlphaNovo",
    score_col: str = "score",
    correct_col: str = "is_pred_correct",
    n_thresholds: int = 100,
    output_path: str | Path = "prec_recall_sliding.gif",
) -> tuple[plt.Figure, callable]:
    """Create animated precision-recall curve with sliding indicators.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing model predictions and scores
    model_name : str, optional
        Name of the model for plot title
    score_col : str, optional
        Column name containing confidence scores
    correct_col : str, optional
        Column name containing correctness labels
    n_thresholds : int, optional
        Number of threshold points for animation
    output_path : str | Path, optional
        Path to save the animation GIF

    Returns
    -------
    tuple[plt.Figure, callable]
        Figure object and update function for animation
    """
    plt.rcParams.update(PLOT_RCPARAMS)

    edge_color = EDGE_COLORS.get(model_name, EDGE_COLORS["AlphaNovo"])
    light_color = lighten_color(edge_color, 0.6)

    thresholds, coverage, accuracy = compute_threshold_metrics(df, score_col, correct_col, n_thresholds)

    # Setup figure layout: main curve + spacer + two side bars
    fig_width = 12.25  # 10-inch curve + 0.25 spacer + 1 + 1 side bars
    fig = plt.figure(figsize=(fig_width, 8))
    gs = GridSpec(1, 4, width_ratios=[10, 0.25, 1, 1], wspace=0.25)

    ax_curve = fig.add_subplot(gs[0, 0])
    fig.add_subplot(gs[0, 1]).axis("off")  # spacer
    ax_quantity = fig.add_subplot(gs[0, 2])
    ax_quality = fig.add_subplot(gs[0, 3], sharey=ax_quantity)

    ax_curve.plot(coverage, accuracy, color=edge_color, lw=2)
    (dot,) = ax_curve.plot(coverage[0], accuracy[0], "o", ms=10, color=edge_color)
    ax_curve.set(
        title=model_name,
        xlabel="How much of the data do we keep?",
        ylabel="How many of the kept peptides are right?",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax_curve.grid(alpha=0.3)

    for ax in (ax_quantity, ax_quality):
        ax.set_ylim(0, 100)
        ax.set_xlim(0, 1)
        ax.set_xticks([])

    ax_quantity.set_xlabel("Quantity\n(%)")
    ax_quality.set_xlabel("Quality\n(%)")
    ax_quality.tick_params(labelleft=False)

    fig.align_xlabels([ax_curve, ax_quantity, ax_quality])

    qty_bar = ax_quantity.bar(0.5, coverage[0] * 100, width=0.6, color=edge_color, edgecolor="black")
    txt_qty = ax_quantity.text(
        0.5,
        coverage[0] * 100 + 2,
        f"{coverage[0] * 100:.1f} %",
        ha="center",
        va="bottom",
        fontsize=FONT_SIZES["tick_label"],
    )

    correct_height = accuracy[0] * 100
    wrong_height = 100 - correct_height
    correct_bar = ax_quality.bar(0.5, correct_height, width=0.6, color=edge_color, edgecolor="black")
    wrong_bar = ax_quality.bar(
        0.5, wrong_height, bottom=correct_height, width=0.6, color=light_color, edgecolor="black"
    )
    txt_qual = ax_quality.text(
        0.5, 102, f"{accuracy[0] * 100:.1f} %", ha="center", va="bottom", fontsize=FONT_SIZES["tick_label"]
    )

    def update_frame(
        frame_idx: int,
    ) -> tuple[plt.Line2D, plt.BarContainer, plt.BarContainer, plt.BarContainer, plt.Text, plt.Text]:
        """Update animation frame to threshold index frame_idx."""
        dot.set_data([coverage[frame_idx]], [accuracy[frame_idx]])

        qty_height = coverage[frame_idx] * 100
        qty_bar[0].set_height(qty_height)
        txt_qty.set_position((0.5, float(qty_height + 2)))
        txt_qty.set_text(f"{qty_height:.1f} %")

        correct_h = accuracy[frame_idx] * 100
        wrong_h = 100 - correct_h
        correct_bar[0].set_height(correct_h)
        wrong_bar[0].set_height(wrong_h)
        wrong_bar[0].set_y(correct_h)
        txt_qual.set_text(f"{correct_h:.1f} %")

        fig.canvas.draw_idle()
        return (dot, qty_bar[0], correct_bar[0], wrong_bar[0], txt_qty, txt_qual)

    n_frames = len(thresholds)
    animation = FuncAnimation(
        fig,
        update_frame,
        frames=np.arange(n_frames - 1, -1, -1),
        interval=100,
        blit=False,
    )

    if output_path:
        animation.save(output_path, writer="pillow", dpi=150)
        print(f"Animation saved to: {output_path}")

    return fig, update_frame


def main(
    data_source: str = "/fs/pool/pool-mann-borgwardt/alphanovo/inference/five_sp_filtered/n_peaks_475/Phaeodactylum_tricornutum/Phaeodactylum_tricornutum_2025-06-13_20-49-05_predictions.csv",
    model_name: str = "AlphaNovo",
    output_path: str = "prec_recall_sliding.gif",
) -> None:
    """Main function to create sliding precision-recall animation."""
    print(f"Loading data from: {data_source}")
    df = load_data_source(data_source)

    print(f"Creating sliding animation for {model_name}...")
    _fig, _update_fn = create_sliding_animation(df, model_name=model_name, output_path=output_path)

    plt.show()


if __name__ == "__main__":
    main()
