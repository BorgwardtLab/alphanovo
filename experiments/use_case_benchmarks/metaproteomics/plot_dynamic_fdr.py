import matplotlib.pyplot as plt
import pandas as pd
from pyprojroot import here

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.colors import BasePalettes
from alphanovo.utils.figures.figure import create_figure


def main() -> None:
    set_sizes_df = pd.read_csv(here() / "data" / "metaproteomics" / "sample_fdr" / "set_sizes_df.csv")

    qualitative = BasePalettes.get("qualitative")
    colors = {
        "sage": qualitative[2],
        "alphanovo": BASELINE_COLORS["AlphaNovo"],
        "instanovo": BASELINE_COLORS["InstaNovo"],
        "sage_alphanovo": BASELINE_COLORS["AlphaNovo"],
        "sage_instanovo": BASELINE_COLORS["InstaNovo"],
        "alphanovo_instanovo": qualitative[5],
        "all_three": qualitative[6],
    }

    # Create a figure with 3 subplots
    _fig, axm = create_figure(nrows=1, ncols=3, figsize=(18, 6))
    axes = [axm[0], axm[1], axm[2]]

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
