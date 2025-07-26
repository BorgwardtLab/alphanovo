#!/usr/bin/env python3
"""
five_species.py
---------------

Generates a three-panel grouped bar plot comparing AlphaNovo and InstaNovo
performance across five reference species for a selected evaluation metric.

The script:
1. Collects AlphaNovo metrics stored in a directory hierarchy grouped by
   n_peaks and species.
2. Reads corresponding InstaNovo metrics from a CSV file.
3. Arranges the five species into three biological categories.
4. Creates a grouped bar plot with one panel per category.
5. Saves the figure as PNG and PDF and shows it interactively when run as a
   stand-alone program.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgb
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from pyprojroot import here


def lighten_color(color: str, amount: float = 0.3) -> str:
    """Return a lighter shade of *color* by blending it with white.

    Parameters
    ----------
    color : str
        A hex color string.
    amount : float, optional
        Blend factor where 0 returns the original color and 1 returns white.

    Returns
    -------
    str
        The lightened color as hex string.
    """
    r, g, b = to_rgb(color)
    r += (1 - r) * amount
    g += (1 - g) * amount
    b += (1 - b) * amount
    return to_hex((r, g, b), keep_alpha=False)


N_PEAKS_VALUES = ["475"]

EDGE_COLORS = {
    "AlphaNovo": "#0d7d87",
    "InstaNovo": "#f55f74",
    "CasaNovo": "#8cc5e3",
    "PiPrimenovo": "#4a2377",
}

FACE_COLORS = {k: lighten_color(v) for k, v in EDGE_COLORS.items()}

N_PEAKS_EDGE_COLORS = [EDGE_COLORS["AlphaNovo"]]
INSTANOVO_EDGE_COLOR = EDGE_COLORS["InstaNovo"]
CASANOVO_EDGE_COLOR = EDGE_COLORS["CasaNovo"]
PIRIPRIMENOVO_EDGE_COLOR = EDGE_COLORS["PiPrimenovo"]

N_PEAKS_COLORS = [FACE_COLORS["AlphaNovo"]]
INSTANOVO_COLOR = FACE_COLORS["InstaNovo"]
CASANOVO_COLOR = FACE_COLORS["CasaNovo"]
PIRIPRIMENOVO_COLOR = FACE_COLORS["PiPrimenovo"]

SPECIES_DISPLAY = {
    "Chromera_Velia": "C. velia",
    "Monodelphis_domestica": "M. domestica",
    "N_crassa": "N. crassa",
    "Oryzias_latipes": "O. latipes",
    "Phaeodactylum_tricornutum": "P. tricornutum",
}

CATEGORY_MAP: Mapping[str, list[str]] = {
    "Tryptic": ["Phaeodactylum_tricornutum"],
    "Phospho PTM": ["N_crassa"],
    "Non-specific digest": [
        "Chromera_Velia",
        "Monodelphis_domestica",
        "Oryzias_latipes",
    ],
}

METRIC_INFO: Mapping[str, tuple[str, str, str]] = {
    "test/mass_precision_recall_pep_precision": (
        "Peptide Precision",
        "Test Peptide Precision",
        "pep_precision",
    ),
    "test/mass_precision_recall_pep_recall": (
        "Peptide Recall",
        "Test Peptide Recall",
        "pep_recall",
    ),
    "test/mass_precision_recall_aa_prec": (
        "Amino-Acid Precision",
        "Test AA Precision",
        "aa_prec",
    ),
    "test/mass_precision_recall_aa_recall": (
        "Amino-Acid Recall",
        "Test AA Recall",
        "aa_recall",
    ),
    "test/mass_precision_recall_len_precision": (
        "Length Precision",
        "Test Length Precision",
        "len_precision",
    ),
    "test/mass_precision_recall_len_recall": (
        "Length Recall",
        "Test Length Recall",
        "len_recall",
    ),
    "test/pep_acc": (
        "Peptide Accuracy",
        "Test Peptide Accuracy",
        "test/pep_acc",
    ),
}


def parse_tensor_value(value: Any) -> float:
    """Return a float extracted from strings such as ``tensor(0.123, device='cuda:0')``.

    Parameters
    ----------
    value : Any
        The value to parse.

    Returns
    -------
    float
        The extracted float.
    """
    if isinstance(value, str) and "tensor" in value:
        return float(value.split("(")[1].split(")")[0])
    return float(value)


def read_metric_from_csv(csv_path: str | Path, metric_name: str) -> float | None:
    """Return *metric_name* found in a two-column metrics CSV, else ``None``.

    Parameters
    ----------
    csv_path : str | Path
        Path to the CSV file.
    metric_name : str
        The name of the metric to read.

    Returns
    -------
    float | None
        The value of the metric, or None if not found.
    """
    df = pd.read_csv(csv_path)
    metric_col = "index" if "index" in df.columns else "Unnamed: 0"
    if metric_col in df.columns and "value" in df.columns:
        metric_row = df[df[metric_col] == metric_name]
        if not metric_row.empty:
            return parse_tensor_value(metric_row["value"].to_numpy()[0])
    return None


def read_competitor_results(csv_path: str | Path, metric_key: str) -> dict[str, float]:
    """Return a mapping of [species to metric value] from a competitor's CSV.

    Parameters
    ----------
    csv_path : str | Path
        Path to the results CSV file.
    metric_key : str
        The key for the metric in the CSV.

    Returns
    -------
    dict[str, float]
        A mapping from species to the metric value.
    """
    results: dict[str, float] = {}
    df = pd.read_csv(csv_path)

    for _, row in df.iterrows():
        species = row["species"]
        if metric_key in row and not pd.isna(row[metric_key]):
            results[species] = parse_tensor_value(row[metric_key])
            continue
        if "test/mass_precision_recall" in row and not pd.isna(row["test/mass_precision_recall"]):
            pr_dict = ast.literal_eval(row["test/mass_precision_recall"])
            if metric_key in pr_dict:
                results[species] = float(pr_dict[metric_key])
                continue
        if "test/mass_precision_recall_batched" in row and not pd.isna(row["test/mass_precision_recall_batched"]):
            mpr_raw = row["test/mass_precision_recall_batched"]
            safe_str = re.sub(r"(tensor|np\.float32)\(([^)]+)\)", r"\2", mpr_raw)
            pr_dict = ast.literal_eval(safe_str)
            if metric_key in pr_dict:
                results[species] = float(pr_dict[metric_key])
    return results


def read_peptide_accuracies(
    base_path: str | Path,
    metric_name: str,
    *,
    n_peaks_values: Iterable[str] = N_PEAKS_VALUES,
) -> dict[str, dict[str, float]]:
    """Traverse ``base_path``/n_peaks_<N>/<species>/ and collect metric values.

    Parameters
    ----------
    base_path : str | Path
        The base directory to search for metrics.
    metric_name : str
        The name of the metric to read.
    n_peaks_values : Iterable[str], optional
        The n_peaks values to consider, by default N_PEAKS_VALUES

    Returns
    -------
    dict[str, dict[str, float]]
        A nested dictionary with the collected metrics.
    """
    results: dict[str, dict[str, float]] = {}
    all_species = list(SPECIES_DISPLAY.keys())

    for n_peaks in n_peaks_values:
        folder_path = Path(base_path) / f"n_peaks_{n_peaks}"
        if not folder_path.exists():
            logger.warning("Folder not found: %s", folder_path)
            continue
        results[n_peaks] = {}
        for species in all_species:
            species_dir = folder_path / species
            if not species_dir.exists():
                continue
            metrics_files = [f for f in species_dir.iterdir() if f.name.endswith("_metrics.csv")]
            if metrics_files:
                val = read_metric_from_csv(metrics_files[0], metric_name)
                if val is not None:
                    results[n_peaks][species] = val
    return results


def add_bar_group(  # noqa: PLR0913
    ax: Axes,
    x_positions: np.ndarray,
    heights: list[float],
    width: float,
    facecolor: str,
    edgecolor: str,
    label: str | None = None,
    *,
    show_labels: bool = False,
) -> BarContainer:
    """Draw bars and optionally annotate their heights.

    Parameters
    ----------
    ax : Axes
        The matplotlib axes to draw on.
    x_positions : np.ndarray
        The x positions of the bars.
    heights : list[float]
        The heights of the bars.
    width : float
        The width of the bars.
    facecolor : str
        The face color of the bars.
    edgecolor : str
        The edge color of the bars.
    label : str | None, optional
        The label for the bar group, by default None
    show_labels : bool, optional
        Whether to show labels on top of the bars, by default False

    Returns
    -------
    BarContainer
        The container with the drawn bars.
    """
    bars = ax.bar(
        x_positions,
        heights,
        width=width,
        color=facecolor,
        edgecolor=edgecolor,
        linewidth=1.3,
        label=label,
    )
    if show_labels:
        for bar, val in zip(bars, heights, strict=False):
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


def create_three_part_plot(
    alphanovo_results: Mapping[str, Mapping[str, float]],
    competitors: Mapping[str, Mapping[str, Any]],
    metric_name: str,
    *,
    n_peaks_values: Iterable[str] = N_PEAKS_VALUES,
) -> Figure:
    """Return a matplotlib ``Figure`` with three sub-plots sharing the Y axis.

    Parameters
    ----------
    alphanovo_results : Mapping[str, Mapping[str, float]]
        A nested dictionary with the AlphaNovo results.
    competitors : Mapping[str, Mapping[str, Any]]
        A mapping from competitor name to a dict containing keys ``data`` (species→value),
        ``face`` (bar face color) and ``edge`` (bar edge color).
    metric_name : str
        The name of the metric to plot.
    n_peaks_values : Iterable[str], optional
        The n_peaks values to consider, by default N_PEAKS_VALUES

    Returns
    -------
    Figure
        The generated matplotlib Figure.
    """
    metric_display, ylabel = METRIC_INFO.get(
        metric_name,
        (
            metric_name.split("/")[-1].replace("_", " ").title(),
            metric_name.split("/")[-1].replace("_", " ").title(),
        ),
    )[:2]

    n_groups = len(list(n_peaks_values)) + len(competitors)
    spacing = 0.85 / n_groups
    bar_width = spacing * 0.973
    width_ratios = [len(v) for v in CATEGORY_MAP.values()]

    fig, axes = plt.subplots(
        1,
        3,
        sharey=True,
        figsize=(20, 8),
        gridspec_kw={"wspace": 0.05, "width_ratios": width_ratios},
    )

    axes_array = axes if isinstance(axes, np.ndarray) else np.array([axes])

    for ax, (cat_name, species_list) in zip(axes_array, CATEGORY_MAP.items(), strict=False):
        n_species = len(species_list)
        x = np.arange(n_species)

        for i, n_peaks in enumerate(n_peaks_values):
            heights = [alphanovo_results.get(n_peaks, {}).get(sp, 0) for sp in species_list]
            offset = (i - n_groups / 2 + 0.5) * spacing
            add_bar_group(
                ax,
                x + offset,
                heights,
                bar_width,
                N_PEAKS_COLORS[i % len(N_PEAKS_COLORS)],
                N_PEAKS_EDGE_COLORS[i % len(N_PEAKS_EDGE_COLORS)],
                "AlphaNovo" if cat_name == "Tryptic" else None,
                show_labels=True,
            )

        base_idx = len(list(n_peaks_values))
        for comp_offset, (comp_name, comp_info) in enumerate(competitors.items(), start=base_idx):
            comp_data: Mapping[str, float] = comp_info.get("data", {})
            facecolor: str = comp_info.get("face", "#CCCCCC")
            edgecolor: str = comp_info.get("edge", "#999999")
            heights = [comp_data.get(sp, 0) for sp in species_list]
            offset = (comp_offset - n_groups / 2 + 0.5) * spacing
            add_bar_group(
                ax,
                x + offset,
                heights,
                bar_width,
                facecolor,
                edgecolor,
                comp_name if cat_name == "Tryptic" else None,
                show_labels=True,
            )

        ax.set_title(cat_name, fontsize=18, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([SPECIES_DISPLAY.get(s, s) for s in species_list], rotation=30, ha="right", fontsize=12)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_xlim(-0.5, n_species - 0.5)
        ax.set_ylim(0, 1.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes_array[0].set_ylabel(ylabel, fontsize=14)
    handles, labels = axes_array[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.06),
            ncol=n_groups,
            frameon=False,
            fontsize=12,
        )
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    return fig


if __name__ == "__main__":
    METRIC_NAME = "test/mass_precision_recall_pep_precision"
    BASE_PATH = "/fs/pool/pool-mann-borgwardt/alphanovo/inference/five_sp_filtered/"
    instanovo_csv_path = (
        "/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/instanovo_results/five_species/instanovo_five_species.csv"
    )
    casanovo_csv_path = (
        "/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/casanovo_results/five_species/casanovo_five_species.csv"
    )
    piprimenovo_csv_path = (
        "/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/piprimenovo_results/five_species/piprimenovo_five_species.csv"
    )

    logger.info("Reading AlphaNovo metrics…")
    results = read_peptide_accuracies(BASE_PATH, METRIC_NAME, n_peaks_values=N_PEAKS_VALUES)

    metric_key = METRIC_INFO[METRIC_NAME][2]
    logger.info("Reading InstaNovo results…")
    instanovo_results = read_competitor_results(instanovo_csv_path, metric_key)
    logger.info(f"Found InstaNovo results for {len(instanovo_results)} species")

    logger.info("Reading CasaNovo results…")
    casanovo_results = read_competitor_results(casanovo_csv_path, metric_key)
    logger.info(f"Found CasaNovo results for {len(casanovo_results)} species")

    logger.info("Reading PiriPrenovo results…")
    piprimenovo_results = read_competitor_results(piprimenovo_csv_path, metric_key)
    logger.info(f"Found PiriPrenovo results for {len(piprimenovo_results)} species")

    total_found = sum(len(species_data) for species_data in results.values())
    logger.info(f"Total AlphaNovo data points found: {total_found}")
    logger.info(f"Total InstaNovo data points found: {len(instanovo_results)}")
    logger.info(f"Total CasaNovo data points found: {len(casanovo_results)}")
    logger.info(f"Total PiriPrenovo data points found: {len(piprimenovo_results)}")

    if total_found > 0 or instanovo_results or casanovo_results or piprimenovo_results:
        logger.info("Creating three-panel grouped bar plot…")
        competitors = {
            "InstaNovo": {"data": instanovo_results, "face": INSTANOVO_COLOR, "edge": INSTANOVO_EDGE_COLOR},
            "CasaNovo": {"data": casanovo_results, "face": CASANOVO_COLOR, "edge": CASANOVO_EDGE_COLOR},
            "PiPrimenovo": {"data": piprimenovo_results, "face": PIRIPRIMENOVO_COLOR, "edge": PIRIPRIMENOVO_EDGE_COLOR},
        }
        fig = create_three_part_plot(
            results,
            competitors,
            METRIC_NAME,
            n_peaks_values=N_PEAKS_VALUES,
        )

        metric_display_name = METRIC_INFO[METRIC_NAME][0].lower().replace(" ", "_")
        base_fname = f"{metric_display_name}_five_species_comparison_with_competitors_three_panel"
        output_png = here() / "figures" / f"{base_fname}.png"
        output_pdf = here() / "figures" / f"{base_fname}.pdf"

        fig.savefig(output_png, dpi=300, bbox_inches="tight")
        fig.savefig(output_pdf, dpi=300, bbox_inches="tight")
        plt.show()
    else:
        logger.warning("No data found to plot. Please check the file paths and CSV structure.")
