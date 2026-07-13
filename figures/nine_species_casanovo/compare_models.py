from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from alphanovo.utils.figures.colors import BasePalettes
from alphanovo.utils.figures.figure import create_figure, save_figure

# Read the CSV files
# df_massive = pd.read_csv('/fs/pool/pool-mann-borgwardt/alphanovo/alphanovo/casanovo-arch/ninespecies_results/species_benchmark_results_casanovo_alphanovo_pipeline_12_layers.csv')
# df_metaptcm = pd.read_csv('/fs/pool/pool-mann-borgwardt/alphanovo/alphanovo/casanovo-arch/ninespecies_results/species_benchmark_results_casanovo_alphanovo_pipeline_6_layers.csv')
df_6_layer = pd.read_csv(
    "/fs/pool/pool-mann-borgwardt/alphanovo/alphanovo/casanovo-arch/ninespecies_results/scaling_n_layers_6_inference_metrics.csv",
    index_col=0,
)
df_12_layer = pd.read_csv(
    "/fs/pool/pool-mann-borgwardt/alphanovo/alphanovo/casanovo-arch/ninespecies_results/scaling_n_layers_12_inference_metrics.csv",
    index_col=0,
)


# Prepare the data
df_massive_prep = df_12_layer[["species", "test_pep_acc_epoch"]].copy()
df_massive_prep["params"] = "198M"
df_metaptcm_prep = df_6_layer[["species", "test_pep_acc_epoch"]].copy()
df_metaptcm_prep["params"] = "25M"

# Combine the dataframes
combined_df = pd.concat([df_massive_prep, df_metaptcm_prep])

# Create output directory if it doesn't exist
output_dir = Path("figures/nine_species_casanovo")
output_dir.mkdir(exist_ok=True)

# Set up the plot
fig, axm = create_figure(figsize=(15, 8))
ax = axm.next()
sns.set_style("whitegrid")
# Replace the set_palette line with custom color mapping
_qualitative = BasePalettes.get("qualitative")
custom_palette = {
    "25M": _qualitative[0],
    "198M": _qualitative[1],
}

# Create the barplot
sns.barplot(
    data=combined_df,
    x="species",
    y="test_pep_acc_epoch",
    hue="params",
    palette=custom_palette,
    ax=ax,
)

# Customize the plot
plt.xticks(rotation=45, ha="right", fontsize=24)
plt.xlabel("Species", fontsize=24)
plt.ylabel("Peptide Accuracy", fontsize=24)
plt.title("Peptide accuracy by species and training params", fontsize=24)

# Add legend with larger font
plt.legend(
    title="Training params",
    bbox_to_anchor=(1.1, 0.5),
    fontsize=24,
    title_fontsize=24,
)

# Adjust layout to prevent label cutoff
plt.tight_layout()

# Save the plot
output_path = output_dir / "peptide_accuracy_comparison_scale.pdf"
save_figure(fig, output_path.name, output_dir, bbox_inches="tight")

print(f"Plot saved to {output_path}")
