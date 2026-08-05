import glob
import os
from datetime import datetime

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from pyprojroot import here

from alphanovo.utils.figures.colors import BasePalettes
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, label_axes

# Nature's widest figure, keeping this plot's original 7.8:5.8 aspect.
_WIDTH_IN = plot_settings.preset_sizes["double"] / 25.4
_HEIGHT_IN = _WIDTH_IN * 5.8 / 7.8


def get_model_size_mapping() -> dict[int, float]:
    """Define the mapping between number of layers and model sizes."""
    return {4: 0.5, 9: 1.0, 13: 1.5, 18: 2.0, 22: 2.5, 27: 3.0}


def find_latest_run(base_path: str) -> str | None:
    """Find the most recent experiment run in the given path."""
    run_dirs = glob.glob(os.path.join(base_path, "*/"))

    if not run_dirs:
        return None

    latest_run = None
    latest_timestamp = None

    for run_dir in run_dirs:
        dir_name = os.path.basename(os.path.dirname(run_dir))
        try:
            timestamp = datetime.strptime(dir_name, "%Y-%m-%d_%H-%M-%S")  # noqa: DTZ007
            if latest_timestamp is None or timestamp > latest_timestamp:
                latest_timestamp = timestamp
                latest_run = run_dir
        except ValueError:
            continue

    return latest_run


def load_metrics_data(run_dir: str) -> pd.DataFrame | None:
    """Load metrics data from a specific run directory."""
    metrics_file = os.path.join(run_dir, "csv/csv_logs/version_0/metrics.csv")
    if os.path.exists(metrics_file):
        return pd.read_csv(metrics_file)
    return None


def collect_all_data(layer_to_size: dict[int, float]) -> pd.DataFrame:
    """Collect data from all model sizes into a single DataFrame."""
    all_data = []

    for n_layers, size in layer_to_size.items():
        base_path = here() / f"logs/scaling/n_layers_{n_layers}"
        latest_run = find_latest_run(str(base_path))

        if latest_run:
            df = load_metrics_data(latest_run)
            if df is not None:
                # Add model information to the DataFrame
                df["model_size"] = size
                df["n_layers"] = n_layers
                df["model_label"] = f"{size}x ({n_layers} layers)"
                all_data.append(df)

    if not all_data:
        raise ValueError("No data found for any model size")

    return pd.concat(all_data, ignore_index=True)


def create_plot(data: pd.DataFrame, ax: plt.Axes) -> None:
    """Create the basic plot with data."""
    sns.lineplot(
        data=data,
        x="step",
        y="train_loss_step",
        hue="model_label",
        palette=BasePalettes.get("qualitative", n=data["model_label"].nunique()),
        ax=ax,
    )


def customize_plot(ax: plt.Axes) -> None:
    """Add labels and customize plot appearance."""
    ax.set_yscale("log")
    label_axes(ax, xlabel="Training Steps", ylabel="Training Loss", title="Training Loss vs Model Size")
    ax.grid(visible=True, alpha=0.3)


def save_plot(fig: plt.Figure, filename: str = "scaling_law.pdf") -> None:
    """Save the plot to a file."""
    fig.savefig(filename, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    """Main function to create the scaling law plot."""
    # Get data
    layer_to_size = get_model_size_mapping()
    all_data = collect_all_data(layer_to_size)

    # Keep only relevant columns
    cols_to_keep = ["step", "train_loss_step", "model_label"]
    all_data = all_data[cols_to_keep]

    # Create and save plot
    fig, axm = create_figure(figsize=(_WIDTH_IN, _HEIGHT_IN))
    ax = axm.next()
    create_plot(all_data, ax)
    customize_plot(ax)
    save_plot(fig, filename="figures/scaling_plot/scaling_law.pdf")


if __name__ == "__main__":
    main()
