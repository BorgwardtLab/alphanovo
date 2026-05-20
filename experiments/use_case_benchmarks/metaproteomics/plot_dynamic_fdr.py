import matplotlib.pyplot as plt
import pandas as pd
from pyprojroot import here

from alphanovo.utils.figures.visual_config import BRIGHT_PALETTE, EDGE_COLORS


def main() -> None:
    set_sizes_df = pd.read_csv(here() / "data" / "metaproteomics" / "sample_fdr" / "set_sizes_df.csv")

    colors = {
        "sage": BRIGHT_PALETTE[2],
        "alphanovo": EDGE_COLORS["AlphaNovo"],
        "instanovo": EDGE_COLORS["InstaNovo"],
        "sage_alphanovo": EDGE_COLORS["AlphaNovo"],
        "sage_instanovo": EDGE_COLORS["InstaNovo"],
        "alphanovo_instanovo": BRIGHT_PALETTE[5],
        "all_three": BRIGHT_PALETTE[6],
    }

    # Create a figure with 3 subplots
    _fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Plot 1: Individual methods only
    axes[0].plot(
        set_sizes_df["fdr"], set_sizes_df["only_sage"], label="Only Sage", marker="o", color=colors["sage"], linewidth=2
    )
    axes[0].plot(
        set_sizes_df["fdr"],
        set_sizes_df["only_alphanovo"],
        label="Only AlphaNovo",
        marker="s",
        color=colors["alphanovo"],
        linewidth=2,
    )
    axes[0].plot(
        set_sizes_df["fdr"],
        set_sizes_df["only_instanovo"],
        label="Only InstaNovo",
        marker="^",
        color=colors["instanovo"],
        linewidth=2,
    )
    axes[0].set_xlabel("FDR")
    axes[0].set_ylabel("Number of Peptides")
    axes[0].set_title("Individual Methods Only")
    axes[0].legend()
    axes[0].grid(visible=True, alpha=0.3)

    # Plot 2: Pairwise intersections
    axes[1].plot(
        set_sizes_df["fdr"],
        set_sizes_df["sage_and_alphanovo"],
        label="Sage & AlphaNovo",
        marker="o",
        color=colors["sage_alphanovo"],
        linewidth=2,
    )
    axes[1].plot(
        set_sizes_df["fdr"],
        set_sizes_df["sage_and_instanovo"],
        label="Sage & InstaNovo",
        marker="s",
        color=colors["sage_instanovo"],
        linewidth=2,
    )
    axes[1].plot(
        set_sizes_df["fdr"],
        set_sizes_df["alphanovo_and_instanovo"],
        label="AlphaNovo & InstaNovo",
        marker="^",
        color=colors["alphanovo_instanovo"],
        linewidth=2,
    )
    axes[1].set_xlabel("FDR")
    axes[1].set_ylabel("Number of Peptides")
    axes[1].set_title("Pairwise Intersections")
    axes[1].legend()
    axes[1].grid(visible=True, alpha=0.3)

    # Plot 3: All three methods
    axes[2].plot(
        set_sizes_df["fdr"],
        set_sizes_df["all_three"],
        label="All Three Methods",
        marker="o",
        color=colors["all_three"],
        linewidth=2,
    )
    axes[2].set_xlabel("FDR")
    axes[2].set_ylabel("Number of Peptides")
    axes[2].set_title("All Three Methods")
    axes[2].legend()
    axes[2].grid(visible=True, alpha=0.3)

    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(here() / "data" / "metaproteomics" / "sample_fdr" / "dynamic_fdr_comparison.pdf", bbox_inches="tight")

    print("Plots saved with color-coded overlapping sets")


if __name__ == "__main__":
    main()
