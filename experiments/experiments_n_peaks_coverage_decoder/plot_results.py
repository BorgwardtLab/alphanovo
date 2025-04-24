import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pyprojroot import here


def load_default_casanovo_results():
    default_casanovo_results = pd.read_csv(
        here()
        / "logs"
        / "nine_species_results"
        / "encoder_decoder"
        / "default_metrics_casanovo_results.csv",
        index_col=0,
    )
    return default_casanovo_results


def make_plot(dfs):
    # Define custom colors for different settings
    colors = [
        "#FF7F62",
        "#45B7C4",
        "#7FB77E",
        "#B45FD3",
        "#FFD700",  # Added gold color
        "#4169E1",  # Added royal blue color
    ]  # Add more colors if needed
    # Create a new 'settings' column by concatenating coverage, n_peaks and model
    dfs["settings"] = dfs.apply(
        lambda row: f"{row['model']} (n_peaks={row['n_peaks']}, coverage={row['coverage']})",
        axis=1,
    )

    for metric in dfs["metric"].unique():
        # Create the figure with a larger size
        plt.figure(
            figsize=(12, 6)
        )  # Set explicit figure size for better control

        # Remove top and right spines
        ax = plt.gca()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Create bar plot with thicker bars
        bars = sns.barplot(
            data=dfs[dfs["metric"] == metric],
            x="species",
            y="value",
            hue="settings",
            errorbar=None,
            palette=colors[: len(dfs["settings"].unique())],
            width=0.8,  # Increase bar width
        )

        # Add value labels on top of bars with rotation
        for container in bars.containers:
            bars.bar_label(
                container,
                fmt="%.3f",
                padding=3,
                fontsize=10,
                rotation=90,
                label_type="edge",
            )

        # Customize the plot
        plt.xticks(rotation=45, ha="right", fontsize=12)
        plt.yticks(fontsize=11)
        plt.title(f"{metric} by Species and Coverage", pad=20, fontsize=16)
        plt.xlabel("Species", fontsize=14)
        plt.ylabel(metric, fontsize=14)

        # Adjust the figure size and legend position
        plt.legend(
            fontsize=12,
            bbox_to_anchor=(1.05, 1),  # Position legend to the right
            loc="upper left",  # Align to upper left of bbox_to_anchor
            borderaxespad=0,
        )

        # Save the plot with extra width for legend
        plt.savefig(
            here()
            / "logs"
            / "nine_species_results"
            / "figures"
            / f"nine_species_coverage_n_peaks_{metric}.pdf",
            bbox_inches="tight",  # This ensures the legend is not cut off
            dpi=300,
        )
        plt.close()


def main():
    results_path = here() / "logs" / "nine_species_results" / "encoder_decoder"
    results_files = list(results_path.glob("*.csv"))
    dfs = pd.DataFrame()
    for file in results_files:
        coverage = file.stem.split("_")[3]
        n_peaks = file.stem.split("_")[2]
        df = pd.read_csv(file)
        df["coverage"] = coverage
        df["n_peaks"] = n_peaks
        dfs = pd.concat([dfs, df])
    dfs = dfs.drop(columns=["timestamp", "Unnamed: 0", "test_loss_epoch"])
    dfs["model"] = "ours"
    dfs = pd.melt(
        dfs,
        id_vars=["species", "coverage", "n_peaks", "model"],
        var_name="metric",
        value_name="value",
    )
    dfs["metric"] = dfs.metric.str.replace("_epoch", "")
    default_casanovo_results = load_default_casanovo_results()
    default_casanovo_results = default_casanovo_results.reset_index(drop=False)
    common_species = default_casanovo_results.species.unique()
    # Replace hyphens with underscores in species names for default_casanovo_results
    default_casanovo_results["species"] = default_casanovo_results[
        "species"
    ].apply(lambda spec: spec.replace("-", "_"))

    default_casanovo_results["coverage"] = 0.0
    default_casanovo_results["n_peaks"] = 150
    default_casanovo_results["model"] = "default_casanovo"
    default_casanovo_results = pd.melt(
        default_casanovo_results,
        id_vars=["species", "coverage", "n_peaks", "model"],
        var_name="metric",
        value_name="value",
    )
    default_casanovo_results["metric"] = default_casanovo_results[
        "metric"
    ].str.replace("_epoch", "")

    # Also apply the same transformation to common_species list
    common_species = [spec.replace("-", "_") for spec in common_species]
    dfs = pd.concat([dfs, default_casanovo_results])
    dfs = dfs[dfs["species"].isin(common_species)]
    make_plot(dfs)


if __name__ == "__main__":
    main()
