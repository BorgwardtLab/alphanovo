from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.panels.figure import create_figure, create_legend_figure
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    GRID_COLOR,
    IG_PRIVATE_COLOR,
    IG_PUBLIC_COLOR,
    MUTED_TEXT_COLOR,
    TEXT_COLOR,
    TITLE_SIZE,
    UNCONFIRMED_COLOR,
    X_LABEL_SIZE,
    Y_LABEL_SIZE,
)
from experiments.plasma.plasma_config import DONORS, N_DONORS, PERSONAL_ORIGINS_DIRECTORY

mpl.use("Agg")
app = typer.Typer(add_completion=False)

type AllocationMode = Literal["fractional", "incidence", "unique_source"]
ALLOCATION_MODES: tuple[AllocationMode, ...] = ("fractional", "incidence", "unique_source")
MODE_TITLES = {
    "fractional": "Other-repertoire sources - fractional allocation",
    "incidence": "Other-repertoire sources - peptide-repertoire incidences",
    "unique_source": "Other-repertoire sources - unique-source peptides",
}
MODE_Y_LABELS = {
    "fractional": "Allocated peptides",
    "incidence": "Peptide-repertoire incidences",
    "unique_source": "Peptides",
}
OUTPUT_STEMS = {
    "fractional": "plasma_cross_donor_ig_fractional",
    "incidence": "plasma_cross_donor_ig_incidence",
    "unique_source": "plasma_cross_donor_ig_unique_source",
}
DONOR_INDEX = {donor: index for index, donor in enumerate(DONORS)}


@dataclass(frozen=True)
class CrossDonorHistogram:
    """Detector-centric IG counts for one allocation rule."""

    mode: AllocationMode
    owner_only: np.ndarray
    owner_and_others: np.ndarray
    other_only: np.ndarray
    detected_peptides: np.ndarray


def _origin_donor_sets(origins: pd.DataFrame, path: Path) -> dict[str, tuple[str, ...]]:
    """Return validated repertoire-donor sets for every IG-origin peptide."""
    ig = origins[origins["origin"] == "IG"].copy()
    if ig.empty or ig["peptide"].duplicated().any():
        raise ValueError(f"{path} must contain one unique row per IG peptide")
    result = {}
    for row in ig.itertuples(index=False):
        donors = tuple(str(row.origin_donors).split(";"))
        if not donors or not set(donors) <= set(DONORS):
            raise ValueError(f"{path} has invalid repertoire donors for {row.peptide}: {donors}")
        if len(donors) != int(row.n_donors_origin):
            raise ValueError(f"{path} donor count disagrees for {row.peptide}")
        result[str(row.peptide)] = donors
    return result


def _confirmed_ig_detections(data_root: Path) -> pd.DataFrame:
    """Return one row per confirmed plasma-donor and IG-origin peptide pair."""
    origin_path = data_root / PERSONAL_ORIGINS_DIRECTORY / "peptide_origins.tsv"
    origin_columns = ["peptide", "origin", "n_donors_origin", "origin_donors"]
    origins = pd.read_csv(origin_path, sep="\t", usecols=origin_columns)
    source_sets = _origin_donor_sets(origins, origin_path)

    confirmation_path = data_root / "peptide_confirmations.tsv"
    confirmations = pd.read_csv(confirmation_path, sep="\t", usecols=["donor", "peptide", "confirmed"])
    confirmations = confirmations[confirmations["confirmed"]].copy()
    confirmations["peptide"] = confirmations["peptide"].astype(str).map(normalize_peptide_sequence)
    confirmations = confirmations[confirmations["peptide"].isin(source_sets)]
    if confirmations.duplicated(["donor", "peptide"]).any():
        raise ValueError(f"{confirmation_path} repeats a confirmed donor-peptide pair")
    unexpected = set(confirmations["donor"]) - set(DONORS)
    if unexpected:
        raise ValueError(f"{confirmation_path} has unexpected donors: {sorted(unexpected)}")
    confirmations["source_donors"] = confirmations["peptide"].map(source_sets)
    return confirmations


def load_cross_donor_histogram(data_root: Path, mode: AllocationMode) -> CrossDonorHistogram:
    """Load one detector-centric repertoire-source distribution.

    Parameters
    ----------
    data_root : pathlib.Path
        Generation-bound cohort root with origins and peptide confirmations.
    mode : {"fractional", "incidence", "unique_source"}
        Allocation rule for peptides mapping only to other donor repertoires.

    Returns
    -------
    CrossDonorHistogram
        Own-repertoire counts and an 18-by-18 other-repertoire matrix.
    """
    if mode not in ALLOCATION_MODES:
        raise ValueError(f"unknown allocation mode: {mode}")
    detections = _confirmed_ig_detections(data_root)
    owner_only = np.zeros(N_DONORS, dtype=np.float64)
    owner_and_others = np.zeros(N_DONORS, dtype=np.float64)
    other_only = np.zeros((N_DONORS, N_DONORS), dtype=np.float64)
    detected_peptides = np.zeros(N_DONORS, dtype=np.int64)

    for row in detections.itertuples(index=False):
        detector_index = DONOR_INDEX[str(row.donor)]
        source_donors = tuple(row.source_donors)
        detected_peptides[detector_index] += 1
        if row.donor in source_donors:
            target = owner_only if len(source_donors) == 1 else owner_and_others
            target[detector_index] += 1
            continue
        if mode == "unique_source" and len(source_donors) != 1:
            continue
        weight = 1.0 / len(source_donors) if mode == "fractional" else 1.0
        for source_donor in source_donors:
            other_only[detector_index, DONOR_INDEX[source_donor]] += weight

    displayed = owner_only + owner_and_others + other_only.sum(axis=1)
    if mode == "fractional" and not np.allclose(displayed, detected_peptides):
        raise RuntimeError("fractional allocation does not conserve detected IG peptides")
    if mode == "incidence" and np.any(displayed < detected_peptides):
        raise RuntimeError("incidence allocation fell below the distinct-peptide denominator")
    if mode == "unique_source" and np.any(displayed > detected_peptides):
        raise RuntimeError("unique-source allocation exceeded the distinct-peptide denominator")
    return CrossDonorHistogram(mode, owner_only, owner_and_others, other_only, detected_peptides)


def _style_axis(ax: Axes, donor_index: int, histogram: CrossDonorHistogram, y_max: float) -> None:
    positions = np.arange(1, N_DONORS + 1)
    ax.bar(positions, histogram.other_only[donor_index], width=0.82, color=UNCONFIRMED_COLOR, linewidth=0)
    own_x = donor_index + 1
    ax.bar(own_x, histogram.owner_only[donor_index], width=0.82, color=IG_PRIVATE_COLOR, linewidth=0)
    ax.bar(
        own_x,
        histogram.owner_and_others[donor_index],
        bottom=histogram.owner_only[donor_index],
        width=0.82,
        color=IG_PUBLIC_COLOR,
        linewidth=0,
    )
    ax.axvline(own_x, color=MUTED_TEXT_COLOR, linewidth=plot_settings.linewidths["small"], zorder=0)
    ax.set_title(f"Plasma {donor_index + 1}", loc="left", fontsize=plot_settings.font_sizes["medium"], pad=2)
    ax.text(
        0.98,
        0.95,
        f"n={histogram.detected_peptides[donor_index]:,}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=plot_settings.font_sizes["small"],
        color=MUTED_TEXT_COLOR,
    )
    ax.set_xlim(0.35, N_DONORS + 0.65)
    ax.set_ylim(0, y_max)
    ax.set_xticks([1, 6, 12, 18])
    ax.tick_params(axis="both", labelsize=plot_settings.font_sizes["small"], length=2)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=plot_settings.linewidths["small"])
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(plot_settings.linewidths["small"])


def draw_cross_donor_grid(histogram: CrossDonorHistogram) -> mpl.figure.Figure:
    """Draw one repertoire-source histogram for each plasma detection donor."""
    figure, axes = create_figure(
        nrows=3,
        ncols=6,
        figsize=("double", "0.75"),
        subplots_kwargs={"sharex": True, "sharey": True, "squeeze": False, "constrained_layout": False},
    )
    axis_list = [axes.next() for _ in DONORS]
    own_height = histogram.owner_only + histogram.owner_and_others
    y_max = float(max(own_height.max(), histogram.other_only.max()) * 1.10)
    if y_max <= 0:
        raise ValueError("cross-donor histogram has no peptide evidence")
    for donor_index, axis in enumerate(axis_list):
        _style_axis(axis, donor_index, histogram, y_max)
        if donor_index < 12:
            axis.tick_params(axis="x", labelbottom=False)
        if donor_index % 6:
            axis.tick_params(axis="y", labelleft=False)
    figure.suptitle(
        MODE_TITLES[histogram.mode],
        x=0.065,
        y=0.995,
        ha="left",
        fontsize=TITLE_SIZE,
        color=TEXT_COLOR,
    )
    figure.supxlabel("Repertoire donor", fontsize=X_LABEL_SIZE)
    figure.supylabel(MODE_Y_LABELS[histogram.mode], fontsize=Y_LABEL_SIZE)
    figure.subplots_adjust(left=0.07, right=0.995, bottom=0.08, top=0.94, wspace=0.16, hspace=0.38)
    return figure


def _legend_handles() -> tuple[Rectangle, ...]:
    return (
        Rectangle((0, 0), 1, 1, color=IG_PRIVATE_COLOR, label="maps only to own repertoire"),
        Rectangle((0, 0), 1, 1, color=IG_PUBLIC_COLOR, label="maps to own + other repertoires"),
        Rectangle((0, 0), 1, 1, color=UNCONFIRMED_COLOR, label="maps only to other repertoires"),
    )


@app.command()
def run(
    data_root: Path = typer.Option(..., "--data-root", help="Generation-bound plasma cohort root."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Panel output directory."),
) -> None:
    """Render all three cross-donor allocation rules and their shared legend."""
    for mode in ALLOCATION_MODES:
        histogram = load_cross_donor_histogram(data_root, mode)
        save_panel(draw_cross_donor_grid(histogram), out_dir, OUTPUT_STEMS[mode])
        logger.info(
            "{}: detected {:,}; own-only {:,}; own+others {:,}; gray total {:.1f}",
            mode,
            int(histogram.detected_peptides.sum()),
            int(histogram.owner_only.sum()),
            int(histogram.owner_and_others.sum()),
            float(histogram.other_only.sum()),
        )
    save_panel(create_legend_figure(_legend_handles(), ncols=3), out_dir, "plasma_cross_donor_ig_legend")


if __name__ == "__main__":
    app()
