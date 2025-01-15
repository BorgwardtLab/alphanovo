"""
This script is used to plot the results of the nine species benchmark.
"""

from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from loguru import logger
from omegaconf import DictConfig
from pyprojroot import here

from alphapeptseq.utils.io import make_dir
from alphapeptseq.utils.plot import setup_plotting_parameters


def create_accuracy_barplot(df: pd.DataFrame, output_dir: Path) -> None:
    """Create a bar plot comparing amino acid and peptide accuracy.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the results with columns: model, species, aa_acc, pep_acc
    output_dir : Path
        Directory to save the plot
    """
    # Set up the plot style
    setup_plotting_parameters()
    for metric in ["aa_acc", "pep_acc"]:
        for leaky in ["filtered", "raw"]:
            df_subset = df[df["filter"] == leaky]
            df_subset = df_subset[df_subset["metric_name"] == metric]
            plt.figure(figsize=(15, 8))
            sns.set_style("whitegrid")
            # Use both col and row parameters for splitting
            # g = sns.FacetGrid(
            #     df_subset,
            #     col="metric_name",  # Split by metric (aa_acc vs pep_acc)
            #     # row="filter",  # Split by filter (filtered vs raw)
            #     height=6,
            #     aspect=1.2,
            # )

            sns.barplot(
                data=df_subset,
                x="species",
                y="metric_value",
                hue="model",
                palette="Set2",
            )
            plt.xticks(rotation=45, ha="right", fontsize=24)
            plt.xlabel("Species", fontsize=24)
            plt.ylabel("Accuracy", fontsize=24)
            plt.title(
                f"{metric.upper()} Accuracy by Species and Model", fontsize=24
            )

            # Customize the plot
            # g.set_xticklabels(rotation=45, ha="right")
            # g.set_axis_labels("Species", "Accuracy")
            # g.fig.suptitle(
            #     f"Accuracy by Species and Model ({metric.upper()})", y=1.05
            # )

            # Add legend with larger font
            plt.legend(
                title="Model",
                bbox_to_anchor=(1.1, 0.5),
                fontsize=24,
                title_fontsize=24,
            )

            # Adjust layout to prevent label cutoff
            plt.tight_layout()

            # Save the plot
            output_path = (
                Path(output_dir)
                / f"performance_comparison_{metric}_{leaky}.pdf"
            )
            plt.savefig(output_path, dpi=300, bbox_inches="tight")


def format_casanovo_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Format the casanovo pipeline results."""
    df = df[
        [
            "aa_precision",
            "peptide_precision",
            "valid_loss",
            "model",
            "species",
            "filter",
        ]
    ]
    df = df.rename(
        columns={
            "aa_precision": "aa_acc",
            "peptide_precision": "pep_acc",
            "valid_loss": "loss",
        }
    )
    df = df[["model", "species", "filter", "aa_acc", "pep_acc", "loss"]]
    return df


def format_alphapeptseq_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Format the alphapeptseq pipeline results."""
    df = df.reset_index(drop=True)
    df = df[
        [
            "test_acc_epoch",
            "test_pep_acc_epoch",
            "species",
            "model",
            "test_loss_epoch",
            "filter",
        ]
    ]
    df = df.rename(
        columns={
            "test_acc_epoch": "aa_acc",
            "test_pep_acc_epoch": "pep_acc",
            "test_loss_epoch": "loss",
        }
    )
    # reorder columns
    df = df[["model", "species", "filter", "aa_acc", "pep_acc", "loss"]]
    return df


def calculate_model_differences(df: pd.DataFrame, cfg: DictConfig) -> None:
    """Calculate and print mean differences between model pairs and create LaTeX table.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: model, species, metric_name, metric_value
    cfg : DictConfig
        Configuration object
    """
    # Pivot the data to get metrics in columns
    pivot_df = df.pivot_table(
        index=["species", "metric_name", "filter"],
        columns="model",
        values="metric_value",
    ).reset_index()
    pivot_df["species"] = pivot_df.species.replace("_", " ")
    # Calculate differences between all model pairs
    model_pairs = [
        ("alphapeptseq", "downloaded"),
        ("alphapeptseq", "retrained"),
        ("downloaded", "retrained"),
    ]

    # Start LaTeX table
    latex_lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Metric & Model Comparison & Mean Difference & Range \\\\",
        "\\midrule",
    ]

    print("\nMean Differences Between Models (averaged across species):")
    print("=" * 60)

    for metric in ["aa_acc", "pep_acc"]:
        metric_name = metric.upper().replace("_", " ")
        print(f"\n{metric_name}:")
        print("-" * 30)
        metric_data = pivot_df[pivot_df["metric_name"] == metric]

        for model1, model2 in model_pairs:
            diff = metric_data[model1] - metric_data[model2]
            mean_diff = diff.mean()
            std_diff = diff.std()

            print(f"{model1} vs {model2}:")
            print(f"  Mean difference: {mean_diff:.4f} ± {std_diff:.4f}")
            print(f"  Range: [{diff.min():.4f}, {diff.max():.4f}]")

            # Add row to LaTeX table
            latex_lines.append(
                f"{metric_name} & {model1} vs {model2} & "
                f"${mean_diff:.4f} \\pm {std_diff:.4f}$ & "
                f"$[{diff.min():.4f}, {diff.max():.4f}]$ \\\\"
            )

    # Complete LaTeX table
    latex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Mean differences in model performance across species.}",
            "\\label{tab:model_differences}",
            "\\end{table}",
        ]
    )

    # Save LaTeX table to file
    latex_table = "\n".join(latex_lines)
    output_path = Path(cfg.output_dir) / "model_differences_table.tex"
    with open(output_path, "w") as f:
        f.write(latex_table)

    logger.info(f"\nLaTeX table saved to: {output_path}")


def calculate_filter_differences(df: pd.DataFrame, cfg: DictConfig) -> None:
    """Calculate and print differences between filtered and raw benchmarks for each species.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: model, species, metric_name, metric_value, filter
    cfg : DictConfig
        Configuration object
    """
    df = df[df.model == "downloaded"]
    # Pivot the data to get metrics in columns
    pivot_df = df.pivot_table(
        index=["species", "metric_name"],
        columns="filter",
        values="metric_value",
    ).reset_index()
    # Print aggregate statistics first
    print("\nAggregate Statistics for Filtered vs Raw Data:")
    print("=" * 60)

    for metric in ["aa_acc", "pep_acc"]:
        print(f"\n{metric.upper()}:")
        print("-" * 30)
        metric_data = pivot_df[pivot_df["metric_name"] == metric]

        diffs = pivot_df["filtered"] - pivot_df["raw"]
        rel_changes = (diffs / pivot_df["raw"]) * 100

        print(
            f"  Mean absolute difference: {diffs.mean():.4f} ± {diffs.std():.4f}"
        )
        print(f"  Range of differences: [{diffs.min():.4f}, {diffs.max():.4f}]")
        print(
            f"  Mean relative change: {rel_changes.mean():.2f}% ± {rel_changes.std():.2f}%"
        )
        print(
            f"  Range of relative changes: [{rel_changes.min():.2f}%, {rel_changes.max():.2f}%]"
        )
        print(f"  Number of species improved: {(diffs > 0).sum()}/{len(diffs)}")
    # Create LaTeX table for aggregate statistics
    latex_lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Metric & Mean Difference & Mean Rel. Change (\\%) & Improved Species \\\\",
        "\\midrule",
    ]

    for metric in ["aa_acc", "pep_acc"]:
        metric_name = metric.upper().replace("_", " ")
        metric_data = pivot_df[pivot_df["metric_name"] == metric]

        diffs = metric_data["filtered"] - metric_data["raw"]
        rel_changes = (diffs / metric_data["raw"]) * 100

        latex_lines.append(
            f"{metric_name} & "
            f"${diffs.mean():.4f} \\pm {diffs.std():.4f}$ & "
            f"${rel_changes.mean():.2f} \\pm {rel_changes.std():.2f}$ & "
            f"{(diffs > 0).sum()}/{len(diffs)} \\\\"
        )

    # Complete LaTeX table
    latex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Aggregate differences between leaky and non-leaky data across species.}",
            "\\label{tab:filter_differences_aggregate}",
            "\\end{table}",
        ]
    )

    # Save aggregate LaTeX table
    latex_table = "\n".join(latex_lines)
    output_path = (
        Path(cfg.output_dir) / "filter_differences_aggregate_table.tex"
    )
    with open(output_path, "w") as f:
        f.write(latex_table)

    logger.info(f"\nAggregate statistics LaTeX table saved to: {output_path}")


def export_species_filter_differences(
    df: pd.DataFrame, cfg: DictConfig
) -> None:
    """Export per-species differences between filtered and raw data to a LaTeX table."""
    df = df.loc[df.model == "downloaded"]
    # Pivot the data to get metrics in columns
    pivot_df = df.pivot_table(
        index=["species", "metric_name"],
        columns="filter",
        values="metric_value",
    ).reset_index()

    # Replace underscores with spaces in species names
    pivot_df["species"] = pivot_df["species"].str.replace("_", " ")

    # Calculate differences and relative changes
    pivot_df["diff"] = pivot_df["filtered"] - pivot_df["raw"]
    pivot_df["rel_change"] = (pivot_df["diff"] / pivot_df["raw"]) * 100

    # Get species data and calculate means for sorting
    species_data = []
    for species in sorted(pivot_df["species"].unique()):
        species_data_row = pivot_df[pivot_df["species"] == species]

        aa_data = species_data_row[species_data_row["metric_name"] == "aa_acc"]
        pep_data = species_data_row[
            species_data_row["metric_name"] == "pep_acc"
        ]

        aa_diff_mean = aa_data["diff"].mean()
        pep_diff_mean = pep_data["diff"].mean()

        aa_rel_mean = aa_data["rel_change"].mean()
        pep_rel_mean = pep_data["rel_change"].mean()
        species_data.append(
            {
                "species": species,
                "raw_aa_acc": species_data_row.loc[
                    species_data_row["metric_name"] == "aa_acc"
                ]["raw"].iloc[0],
                "raw_pep_acc": species_data_row.loc[
                    species_data_row["metric_name"] == "pep_acc"
                ]["raw"].iloc[0],
                "filtered_aa_acc": species_data_row.loc[
                    species_data_row["metric_name"] == "aa_acc"
                ]["filtered"].iloc[0],
                "filtered_pep_acc": species_data_row.loc[
                    species_data_row["metric_name"] == "pep_acc"
                ]["filtered"].iloc[0],
                "aa_diff_mean": aa_diff_mean,
                "pep_diff_mean": pep_diff_mean,
                "aa_rel_mean": aa_rel_mean,
                "pep_rel_mean": pep_rel_mean,
                "max_rel_change": max(aa_rel_mean, pep_rel_mean),
            }
        )

    # Sort by maximum relative change to identify top 2
    species_data.sort(key=lambda x: x["max_rel_change"], reverse=True)
    # top_species = {species_data[0]["species"], species_data[1]["species"]}
    # Create DataFrame for LaTeX table
    table_data = []
    for data in sorted(species_data, key=lambda x: x["species"]):
        species = f"\emph{{{data['species']}}}"
        # Format absolute differences
        # aa_raw = f"${data['raw_aa_acc']:.2f}$"
        pep_raw = f"${data['raw_pep_acc']:.2f}$"
        # aa_filtered = f"${data['filtered_aa_acc']:.2f}$"
        pep_filtered = f"${data['filtered_pep_acc']:.2f}$"
        # aa_diff = f"${data['aa_diff_mean']:.2f}$"
        # pep_diff = f"${data['pep_diff_mean']:.2f}$"

        # Format relative changes
        # aa_rel = f"${data['aa_rel_mean']:.2f}$"
        pep_rel = f"${data['pep_rel_mean']:.2f}$"

        table_data.append(
            [
                species,
                # aa_raw,
                pep_raw,
                # aa_filtered,
                pep_filtered,
                # aa_rel,
                pep_rel,
            ]
        )

    # Create DataFrame
    table_df = pd.DataFrame(
        table_data,
        columns=[
            "Species",
            # "AA ACC",
            "PEP ACC (raw)",
            "PEP ACC (filtered)",
            # "$\Delta$ AA ACC",
            # "$\Delta$ PEP ACC",
            # "$\Delta$ AA ACC (\%)",
            "$\Delta$ PEP ACC (\%)",
        ],
    )
    # Export to LaTeX with updated parameters
    latex_str = table_df.style.format(precision=2).to_latex(
        caption="Per-species differences between filtered and raw data, averaged across models. Positive values indicate better performance with filtering. \\textbf{Bold} values indicate top two species by relative change.",
        label="tab:species_filter_differences",
        position="h",
        hrules=True,
        environment="table",  # Specify table environment explicitly
        column_format="lcccc",
        multicol_align="c",
    )

    # Add scalebox
    latex_lines = latex_str.split("\n")
    latex_lines.insert(1, "\\scalebox{0.8}{")
    latex_lines.insert(-1, "}")
    latex_str = "\n".join(latex_lines)

    # Save to file
    output_path = Path(cfg.output_dir) / "species_filter_differences_table.tex"
    with open(output_path, "w") as f:
        f.write(latex_str)

    logger.info(f"\nPer-species differences table saved to: {output_path}")


@hydra.main(
    version_base="1.3",
    config_path=str(here() / "figures/nine_species_casanovo"),
    config_name="nine_species_plots",
)
def main(cfg):
    df = pd.DataFrame()
    for i in ["downloaded", "retrained"]:
        for j in ["filtered", "raw"]:
            df_setup = pd.read_csv(
                cfg.figure_data_dir + f"{i}_{j}_species_metrics.csv"
            )
            df_setup["model"] = i
            df_setup["filter"] = j
            df = pd.concat([df, df_setup])

    df = format_casanovo_pipeline(df)

    for i in ["filtered", "raw"]:
        df = df
        df_alphapeptseq = pd.read_csv(
            cfg.figure_data_dir + f"alphapeptseq_{i}_species_metrics.csv"
        )
        df_alphapeptseq["filter"] = i
        df_alphapeptseq["model"] = "alphapeptseq"
        df_alphapeptseq = format_alphapeptseq_pipeline(df_alphapeptseq)
        df = pd.concat([df, df_alphapeptseq])

    make_dir(cfg.output_dir)
    df = df.melt(
        id_vars=["model", "species", "filter"],
        value_vars=["aa_acc", "pep_acc"],
        var_name="metric_name",
        value_name="metric_value",
    )
    create_accuracy_barplot(df, cfg.output_dir)

    # # Calculate and print model differences
    calculate_model_differences(df, cfg)

    # Calculate and print filter differences
    calculate_filter_differences(df, cfg)

    # Export per-species differences between filtered and raw data
    export_species_filter_differences(df, cfg)


if __name__ == "__main__":
    main()
