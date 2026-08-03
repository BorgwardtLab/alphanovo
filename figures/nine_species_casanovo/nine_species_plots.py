"""Plotting script for comparing alphaNovo and InstaNovo on the 9 species dataset."""

import ast
from pathlib import Path
from typing import Any

import hydra
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from omegaconf import DictConfig

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.colors import BasePalettes
from alphanovo.utils.figures.figure import create_figure

SPECIES_DISPLAY: dict[str, str] = {
    "Mus_musculus": "M. musculus",
    "Vigna_mungo": "V. mungo",
    "Methanosarcina_mazei": "M. mazei",
    "Bacillus_subtilis": "B. subtilis",
    "Candidatus_endoloripes": "C. endoloripes",
    "Solanum_lycopersicum": "S. lycopersicum",
    "Saccharomyces_cerevisiae": "S. cerevisiae",
    "Apis_mellifera": "A. mellifera",
    "H._sapiens": "H. sapiens",
}

METRIC_INFO: dict[str, tuple] = {
    "test/mass_precision_recall_pep_precision": ("Peptide Precision", "Test Peptide Precision", "pep_precision"),
    "test/mass_precision_recall_pep_recall": ("Peptide Recall", "Test Peptide Recall", "pep_recall"),
    "test/mass_precision_recall_aa_prec": ("Amino Acid Precision", "Test AA Precision", "aa_prec"),
    "test/mass_precision_recall_aa_recall": ("Amino Acid Recall", "Test AA Recall", "aa_recall"),
    "test/mass_precision_recall_len_precision": ("Length Precision", "Test Length Precision", "len_precision"),
    "test/mass_precision_recall_len_recall": ("Length Recall", "Test Length Recall", "len_recall"),
    "test/pep_acc": ("Peptide Accuracy", "Test Peptide Accuracy", "test/pep_acc"),
}

N_PEAKS_VALUES: list[str] = ["150", "475", "800", "1200"]
N_PEAKS_COLORS = [BasePalettes.get("qualitative")[i] for i in (0, 2, 3, 4)]
N_PEAKS_EDGE_COLORS = N_PEAKS_COLORS
INSTANOVO_COLOR = BASELINE_COLORS["InstaNovo"]
INSTANOVO_EDGE_COLOR = BASELINE_COLORS["InstaNovo"]


def parse_tensor_value(value: Any) -> float:
    """Extract float from tensor string representation."""
    if isinstance(value, str) and "tensor" in value:
        return float(value.split("(")[1].split(")")[0])
    return float(value)


def read_metric_from_csv(csv_path: Path, metric_name: str) -> float | None:
    """Read a specific metric from a CSV file."""
    try:
        df = pd.read_csv(csv_path)
        metric_col = "index" if "index" in df.columns else "Unnamed: 0"

        if metric_col in df.columns and "value" in df.columns:
            metric_row = df[df[metric_col] == metric_name]
            if not metric_row.empty:
                return parse_tensor_value(metric_row["value"].to_numpy()[0])
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error reading {csv_path}: {e}")
    return None


def read_peptide_accuracies(base_path: str, metric_name: str) -> dict[str, dict[str, float]]:
    """Read peptide accuracies from directory structure."""
    results: dict[str, dict[str, float]] = {}
    all_species = list(SPECIES_DISPLAY.keys())
    base_path_p = Path(base_path)

    for n_peaks in N_PEAKS_VALUES:
        folder_path = base_path_p / f"n_peaks_{n_peaks}"
        if not folder_path.exists():
            logger.warning(f"{folder_path} not found")
            continue

        results[n_peaks] = {}

        for species in all_species:
            species_path = folder_path / species
            if not species_path.exists():
                continue

            metrics_files = list(species_path.glob("*_metrics.csv"))
            if metrics_files:
                value = read_metric_from_csv(metrics_files[0], metric_name)
                if value is not None:
                    results[n_peaks][species] = value
    if len(results) == 0:
        raise ValueError("No data found to plot. Please check the file paths and CSV structure.")
    return results


def read_instanovo_results(csv_path: str, metric_key: str) -> dict[str, float]:
    """Read InstaNovo results from CSV file."""
    instanovo_results: dict[str, float] = {}

    df = pd.read_csv(csv_path)
    for _, row in df.iterrows():
        species = row["species"].replace("-", "_")

        if metric_key in row and pd.notna(row[metric_key]):
            instanovo_results[species] = parse_tensor_value(row[metric_key])
        elif "test/mass_precision_recall" in row and pd.notna(row["test/mass_precision_recall"]):
            mass_pr_data = row["test/mass_precision_recall"]
            if isinstance(mass_pr_data, str):
                pr_dict = ast.literal_eval(mass_pr_data)
                if metric_key in pr_dict:
                    instanovo_results[species] = float(pr_dict[metric_key])

    return instanovo_results


def add_bar_group(  # noqa: PLR0913 # Too many arguments
    ax: Axes,
    x_pos: np.ndarray,
    values: list[float],
    width: float,
    color: str,
    edge_color: str,
    label: str,
    *,
    show_labels: bool = True,
) -> Any:
    """Add a group of bars with optional value labels."""
    bars = ax.bar(x_pos, values, width, color=color, edgecolor=edge_color, linewidth=1.5, label=label)

    if show_labels:
        for bar, val in zip(bars, values, strict=False):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.005,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    rotation=45,
                )
    return bars


def create_multi_peak_comparison_plot(
    results: dict[str, dict[str, float]],
    instanovo_results: dict[str, float] | None = None,
    metric_name: str | None = None,
) -> Figure:
    """Create grouped bar plot comparing metrics."""
    fig, axm = create_figure(figsize=(20, 10))
    ax = axm.next()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    all_species = set()
    for n_peaks_data in results.values():
        all_species.update(n_peaks_data.keys())

    species_list = [s for s in sorted(all_species) if all(s in results.get(n_peaks, {}) for n_peaks in N_PEAKS_VALUES)]

    if not species_list:
        species_list = sorted(all_species)

    x = np.arange(len(species_list))
    n_groups = len(N_PEAKS_VALUES) + (1 if instanovo_results else 0)
    width = 0.85 / n_groups

    for i, n_peaks in enumerate(N_PEAKS_VALUES):
        values = [results.get(n_peaks, {}).get(species, 0) for species in species_list]
        offset = (i - n_groups / 2 + 0.5) * width
        add_bar_group(ax, x + offset, values, width, N_PEAKS_COLORS[i], N_PEAKS_EDGE_COLORS[i], f"{n_peaks} peaks")

    if instanovo_results:
        values = [instanovo_results.get(species, 0) for species in species_list]
        offset = (len(N_PEAKS_VALUES) - n_groups / 2 + 0.5) * width
        add_bar_group(ax, x + offset, values, width, INSTANOVO_COLOR, INSTANOVO_EDGE_COLOR, "InstaNovo")

    if metric_name and metric_name in METRIC_INFO:
        metric_display, ylabel, _ = METRIC_INFO[metric_name]
    elif metric_name:
        title_cased = metric_name.split("/")[-1].replace("_", " ").title()
        metric_display, ylabel = title_cased, title_cased
    else:
        metric_display, ylabel = "Metric", "Metric"

    ax.set_title(f"{metric_display} Comparison: alphaNovo vs InstaNovo", pad=20, fontsize=26)
    ax.set_ylabel(ylabel, fontsize=24)
    ax.set_xlabel("Species", fontsize=24)

    clean_names = [SPECIES_DISPLAY.get(s, s) for s in species_list]
    ax.set_xticks(x)
    ax.set_xticklabels(clean_names, rotation=30, ha="right", fontsize=14)

    ax.tick_params(axis="y", labelsize=14)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    ax.legend(fontsize=14, loc="upper left", bbox_to_anchor=(0.02, 1.4))
    plt.tight_layout(pad=2.0)

    return fig


@hydra.main(config_path=".", config_name="nine_species_plots", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run the plotting script."""
    metric_name = cfg.plot_settings.metric_name
    base_path = cfg.plot_settings.base_path
    instanovo_csv_path = cfg.plot_settings.instanovo_csv_path

    metric_info = METRIC_INFO.get(metric_name, (metric_name, metric_name, None))
    metric_display_name, _, instanovo_metric_key = metric_info

    logger.info(f"Reading metric '{metric_name}' from directory structure...")
    results = read_peptide_accuracies(base_path, metric_name)

    logger.info(f"Reading InstaNovo results for metric '{instanovo_metric_key}'...")
    instanovo_results = read_instanovo_results(instanovo_csv_path, instanovo_metric_key)
    logger.info(f"Found InstaNovo results for {len(instanovo_results)} species")

    total_found = sum(len(species_data) for species_data in results.values())
    logger.info(f"Total alphanovo data points found: {total_found}")
    logger.info(f"Total InstaNovo data points found: {len(instanovo_results)}")

    if total_found > 0 or len(instanovo_results) > 0:
        logger.info(f"Creating grouped bar plot for {metric_display_name}...")
        _fig = create_multi_peak_comparison_plot(results, instanovo_results, metric_name)

        filename_base = metric_display_name.lower().replace(" ", "_")
        plt.savefig(f"{filename_base}_non_leaky_comparison_with_instanovo.pdf", dpi=300, bbox_inches="tight")
        plt.show()
    else:
        logger.warning("No data found to plot. Please check the file paths and CSV structure.")


if __name__ == "__main__":
    main()
