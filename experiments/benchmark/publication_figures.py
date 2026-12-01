"""Publication figure builders for the de novo benchmark suite."""

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from experiments.benchmark.plotting import DISPLAY_LABELS, ordered_models
from experiments.benchmark.pr_reporting import precision_band


def validated_pr_total(benchmark: str, frames: Mapping[str, pd.DataFrame]) -> int:
    """Get the common reference PSM count for curves drawn together.

    Parameters
    ----------
    benchmark : str
        Benchmark or digest group represented by the curves.
    frames : mapping
        Saved precision curves keyed by model.

    Returns
    -------
    int
        Number of reference PSMs shared by all curves.
    """
    totals = {int(frame.attrs["n_total"]) for frame in frames.values()}
    if len(totals) != 1:
        raise ValueError(
            f"{benchmark}: expected one reference PSM count for the precision curves, got {sorted(totals)}"
        )
    return totals.pop()


def origin_anchored_curve(
    frame: pd.DataFrame,
    x_metric: Literal["recall", "coverage"],
) -> tuple[np.ndarray, np.ndarray]:
    """Anchor a saved precision curve at full precision and zero recall or coverage.

    Parameters
    ----------
    frame : pandas.DataFrame
        Saved threshold points in sweep order.
    x_metric : {"recall", "coverage"}
        Horizontal coordinates of the operating points.

    Returns
    -------
    tuple of numpy.ndarray
        Horizontal coordinates and precision, including the origin endpoint.
        Both arrays are empty when there are no finite operating points.
    """
    x_values = frame[x_metric].to_numpy(dtype=float)
    precision = frame["precision"].to_numpy(dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(x_values) & np.isfinite(precision))
    if not finite_indices.size:
        return np.array([]), np.array([])

    first, last = finite_indices[[0, -1]]
    if x_values[first] <= x_values[last]:
        if x_values[first] != 0 or precision[first] != 1:
            return np.concatenate(([0.0], x_values)), np.concatenate(([1.0], precision))
    elif x_values[last] != 0 or precision[last] != 1:
        return np.concatenate((x_values, [0.0])), np.concatenate((precision, [1.0]))
    return x_values, precision


def origin_anchored_band(
    frame: pd.DataFrame,
    x_metric: Literal["recall", "coverage"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Anchor a saved confidence band at full precision and zero recall or coverage.

    Parameters
    ----------
    frame : pandas.DataFrame
        Saved threshold points and precision bounds in sweep order.
    x_metric : {"recall", "coverage"}
        Horizontal coordinates for the precision bounds.

    Returns
    -------
    tuple of numpy.ndarray or None
        Horizontal coordinates, lower bounds and upper bounds in sweep order.
        A missing band or a band without finite bounds yields None.
    """
    band = precision_band(frame, x_metric)
    if band is None:
        return None
    x_values, low, high = band
    finite_indices = np.flatnonzero(np.isfinite(x_values) & np.isfinite(low) & np.isfinite(high))
    if not finite_indices.size:
        return None

    first, last = finite_indices[[0, -1]]
    if x_values[first] <= x_values[last]:
        return (
            np.concatenate(([0.0], x_values)),
            np.concatenate(([1.0], low)),
            np.concatenate(([1.0], high)),
        )
    return (
        np.concatenate((x_values, [0.0])),
        np.concatenate((low, [1.0])),
        np.concatenate((high, [1.0])),
    )


def draw_precision_cell(
    ax: Axes,
    frames: Mapping[str, pd.DataFrame],
    x_metric: Literal["recall", "coverage"],
) -> None:
    """Draw model precision curves with their available pointwise confidence bands.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes shared by the models.
    frames : mapping
        Saved precision curves keyed by model.
    x_metric : {"recall", "coverage"}
        Horizontal coordinates shared by each curve and its band.
    """
    for model in ordered_models(frames):
        x_values, precision = origin_anchored_curve(frames[model], x_metric)
        if not x_values.size:
            continue
        is_alphanovo = model == "AlphaNovo"
        color = BASELINE_COLORS[model]
        band = origin_anchored_band(frames[model], x_metric)
        if band is not None:
            band_x, band_low, band_high = band
            ax.fill_between(
                band_x,
                band_low,
                band_high,
                color=color,
                alpha=0.12,
                linewidth=0,
                zorder=2,
            )
        ax.plot(
            x_values,
            precision,
            color=color,
            linestyle="-",
            marker="None",
            linewidth=plot_settings.linewidths["emphasis" if is_alphanovo else "large"],
            zorder=4 if is_alphanovo else 3,
        )


def abbreviate_species(words: Sequence[str]) -> str:
    """Abbreviate the genus of a species name for a figure label.

    Parameters
    ----------
    words : sequence of str
        Genus followed by the remaining words in the species name.

    Returns
    -------
    str
        Plain text with an abbreviated genus or a capitalized single name.
    """
    genus, *rest = words
    return f"{genus[0].upper()}. {' '.join(rest)}" if rest else genus.capitalize()


def scientific_species_label(species: str) -> str:
    """Abbreviate the genus and italicize a multiword species name for a panel title.

    Parameters
    ----------
    species : str
        Species identifier with words separated by underscores or hyphens.

    Returns
    -------
    str
        Formatted species name or the display label for a single-word identifier.
    """
    words = species.replace("-", "_").split("_")
    if len(words) < 2:
        return DISPLAY_LABELS.get(species, species)
    abbreviated = abbreviate_species(words).replace(" ", r"\ ")
    return rf"$\it{{{abbreviated}}}$"
