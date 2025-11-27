"""Plotting utilities for spectra visualisation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from alphabase.peptide.fragment import LOSS_MAPPING_INV, SERIES_MAPPING_INV
from alphabase.spectral_library.flat import SpecLibFlat
from matplotlib import font_manager

DEFAULT_SERIES_COLORS = {
    "a": "#9467bd",
    "b": "#1f77b4",
    "c": "#17becf",
    "x": "#2ca02c",
    "y": "#d62728",
    "z": "#ff7f0e",
}
DEFAULT_PEAK_COLOR = "#4d4d4d"
LOSS_SUFFIXES = {
    "": "",
    "H2O": "-H2O",
    "NH3": "-NH3",
    "lossH": "-H",
    "addH": "+H",
    "modloss": "-ModLoss",
}


def setup_plotting_parameters(resolution: int = 600, size: tuple[float, float] = (7.8, 5.8)) -> None:
    """Setup plotting parameters."""
    plt.rcParams["figure.figsize"] = size
    plt.rcParams["savefig.dpi"] = resolution
    mpl.rcParams["font.family"] = "serif"
    _ = font_manager.FontProperties(fname=mpl.get_data_path() + "/fonts/ttf/cmr10.ttf")
    mpl.rcParams["font.serif"] = ["Palatino"]
    mpl.rcParams["mathtext.fontset"] = "cm"
    mpl.rcParams["axes.unicode_minus"] = False


def setup_annotations(
    p: plt.Axes,
    title: str,
    x_label: str,
    y_label: str,
    legend_title: str,
) -> plt.Axes:
    p.set_xlabel(x_label)
    p.set_ylabel(y_label)
    p.legend(title=legend_title, loc="best")
    p.set_title(title)
    p.figure.tight_layout()  # type: ignore[attr-defined]
    return p


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _decode_series(series_value: Any) -> str | None:
    if _is_missing(series_value):
        return None
    if isinstance(series_value, bytes):
        series_value = series_value.decode("utf-8")
    if isinstance(series_value, str):
        return series_value
    try:
        return SERIES_MAPPING_INV.get(int(series_value))
    except (TypeError, ValueError):
        return None


def _decode_loss(loss_value: Any) -> str | None:
    if _is_missing(loss_value):
        return None
    if isinstance(loss_value, bytes):
        loss_value = loss_value.decode("utf-8")
    if isinstance(loss_value, str):
        return loss_value
    try:
        return LOSS_MAPPING_INV.get(int(loss_value), str(int(loss_value)))
    except (TypeError, ValueError):
        return None


def _format_fragment_label(frag_row: pd.Series, loss_suffixes: Mapping[str, str] | None = None) -> tuple[str | None, str | None]:
    """Return (label, series) for a fragment row, or (None, None) if unlabelled."""
    series = _decode_series(frag_row.get("type"))
    if series is None:
        return None, None

    number = frag_row.get("number")
    frag_num = None if _is_missing(number) else int(number)

    charge_val = frag_row.get("charge")
    charge = None if _is_missing(charge_val) else int(charge_val)

    loss = _decode_loss(frag_row.get("loss_type"))
    suffix_map = dict(LOSS_SUFFIXES)
    if loss_suffixes:
        suffix_map.update(loss_suffixes)
    suffix = suffix_map.get(loss, f"-{loss}" if loss else "")

    base = f"{series}{frag_num if frag_num is not None else ''}"
    if charge and charge > 0:
        base = f"{base}{'+' * charge}"

    return f"{base}{suffix}", series


def plot_annotated_spectrum(
    fragments: pd.DataFrame,
    *,
    ax: plt.Axes | None = None,
    title: str | None = None,
    x_label: str = "m/z",
    y_label: str = "Intensity",
    color_by_series: Mapping[str, str] | None = None,
    annotate: bool = True,
    loss_suffixes: Mapping[str, str] | None = None,
) -> plt.Axes:
    """Plot a spectrum and annotate peaks with alphabase fragment types.

    Parameters
    ----------
    fragments : pandas.DataFrame
        Fragment dataframe containing at least ``mz`` and ``intensity``.
        When ``type``, ``number``, ``charge`` and ``loss_type`` columns are present,
        peaks are annotated with human-readable fragment labels.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on. If ``None``, a new figure and axes are created.
    title : str, optional
        Optional plot title.
    x_label : str, default "m/z"
        Label for the x-axis.
    y_label : str, default "Intensity"
        Label for the y-axis.
    color_by_series : Mapping[str, str], optional
        Custom colours per fragment series (e.g. ``{\"b\": \"#1f77b4\"}``).
        Falls back to ``DEFAULT_SERIES_COLORS`` and ``DEFAULT_PEAK_COLOR``.
    annotate : bool, default True
        If ``True``, annotate every peak with an assigned fragment label.
    loss_suffixes : Mapping[str, str], optional
        Override or extend the neutral-loss suffix mapping.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the plotted spectrum.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> import pandas as pd
    >>> from alphanovo.utils.plot import plot_annotated_spectrum
    >>> frags = pd.DataFrame(
    ...     {
    ...         "mz": [100.0, 150.0],
    ...         "intensity": [0.4, 1.0],
    ...         "type": ["b", "y"],
    ...         "number": [2, 3],
    ...         "charge": [1, 2],
    ...         "loss_type": ["", "NH3"],
    ...     }
    ... )
    >>> axis = plot_annotated_spectrum(frags, title="demo")  # doctest: +ELLIPSIS
    >>> axis.get_title()
    'demo'
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))

    palette = dict(DEFAULT_SERIES_COLORS)
    if color_by_series:
        palette.update(color_by_series)

    if fragments.empty:
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        if title:
            ax.set_title(title)
        return ax

    fragments_sorted = fragments.sort_values("mz")
    if fragments_sorted["intensity"].isna().all():
        max_intensity = 1.0
    else:
        max_intensity = float(np.nanmax(fragments_sorted["intensity"]))
    legend_labels: set[str] = set()

    for _, frag in fragments_sorted.iterrows():
        label, series = _format_fragment_label(frag, loss_suffixes=loss_suffixes)
        colour = palette.get(series, DEFAULT_PEAK_COLOR)
        legend_label = None
        if series and series not in legend_labels:
            legend_label = f"{series}-ions"
            legend_labels.add(series)

        mz_value = frag.get("mz")
        intensity_value = frag.get("intensity")
        if _is_missing(mz_value) or _is_missing(intensity_value):
            continue
        mz = float(mz_value)
        intensity = float(intensity_value)
        ax.vlines(mz, 0, intensity, color=colour, linewidth=1.1, alpha=0.9, label=legend_label)

        if annotate and label:
            ax.text(
                mz,
                intensity + 0.03 * max_intensity,
                label,
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=8,
                color=colour,
            )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_ylim(0, max_intensity * 1.1)
    if legend_labels:
        ax.legend()
    if title:
        ax.set_title(title)
    ax.figure.tight_layout()  # type: ignore[attr-defined]
    return ax


def plot_precursor_spectrum(
    speclib: SpecLibFlat,
    precursor_idx: int,
    *,
    ax: plt.Axes | None = None,
    title: str | None = None,
    color_by_series: Mapping[str, str] | None = None,
    annotate: bool = True,
) -> plt.Axes:
    """Plot a precursor's fragments and annotate peaks using alphabase metadata.

    Parameters
    ----------
    speclib : SpecLibFlat
        Spectral library containing precursor and fragment tables.
    precursor_idx : int
        Row index into ``speclib.precursor_df`` to plot.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on. If ``None``, a new figure and axes are created.
    title : str, optional
        Optional plot title. Defaults to ``\"{sequence} z={charge}\"`` when available.
    color_by_series : Mapping[str, str], optional
        Custom colours per fragment series.
    annotate : bool, default True
        If ``True``, annotate every peak with an assigned fragment label.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the plotted spectrum.

    Example
    -------
    >>> import pandas as pd
    >>> from alphabase.spectral_library.flat import SpecLibFlat
    >>> from alphanovo.utils.plot import plot_precursor_spectrum
    >>> lib = SpecLibFlat()
    >>> lib._precursor_df = pd.DataFrame(
    ...     {
    ...         "sequence": ["PEPTIDE"],
    ...         "charge": [2],
    ...         "precursor_mz": [500.0],
    ...         "flat_frag_start_idx": [0],
    ...         "flat_frag_stop_idx": [2],
    ...     }
    ... )
    >>> lib._fragment_df = pd.DataFrame(
    ...     {
    ...         "mz": [100.0, 150.0],
    ...         "intensity": [0.5, 1.0],
    ...         "type": ["b", "y"],
    ...         "number": [2, 3],
    ...         "charge": [1, 1],
    ...         "loss_type": ["", "H2O"],
    ...     }
    ... )
    >>> ax = plot_precursor_spectrum(lib, 0)  # doctest: +ELLIPSIS
    >>> ax.get_xlabel()
    'm/z'
    """
    precursor = speclib.precursor_df.iloc[precursor_idx]
    start = int(precursor["flat_frag_start_idx"])
    stop = int(precursor["flat_frag_stop_idx"])
    fragments = speclib.fragment_df.iloc[start:stop]

    sequence = precursor.get("sequence", "")
    charge = precursor.get("charge", "")
    plot_title = title or f"{sequence} z={charge}"

    return plot_annotated_spectrum(
        fragments,
        ax=ax,
        title=plot_title,
        color_by_series=color_by_series,
        annotate=annotate,
    )
