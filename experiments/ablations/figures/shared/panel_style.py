"""Colours, markers and intervals for ablation figures."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_hex

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings

MODEL_ORDER = ("alphanovo",)
MODEL_DISPLAY = {"alphanovo": "AlphaNovo"}
MODEL_MARKERS = {"alphanovo": "o"}
GT_COLOR = "#333333"
BASELINE_GUIDE_COLOR = "#888888"
REFERENCE_COLOR = "#000000"
ABLATION_COLORS = {
    "rope_off": "#CCB974",
    "pseudo_none": "#8C8C8C",
    "rope_off_pseudo_none": "#4C72B0",
    "loss_ce_only": "#DA8BC3",
    "direction_c_to_n_train": "#937860",
    "bootstrap_none": "#55A868",
    "peaks_200": "#0072B2",
    "massive_deleaked": "#64B5CD",
    "direction_n_to_c": "#8172B3",
    "direction_c_to_n": "#C44E52",
    "no_beam_search": "#DD8452",
}


SPECIES_COLORS = {
    "Validation: Monodelphis domestica": "#0072B2",
    "Test: Phaeodactylum tricornutum": "#009E73",
    "Test: Chromera Velia": "#D55E00",
    "Test: Oryzias latipes": "#CC79A7",
    "Test: N crassa": "#E69F00",
}
SPECIES_MARKERS = {
    "Validation: Monodelphis domestica": "o",
    "Test: Phaeodactylum tricornutum": "s",
    "Test: Chromera Velia": "^",
    "Test: Oryzias latipes": "D",
    "Test: N crassa": "v",
}


def model_color(key: str) -> str:
    """Return the canonical benchmark colour for a model.

    Parameters
    ----------
    key : str
        Model key in ``MODEL_DISPLAY``.

    Returns
    -------
    str
        Colour resolved from the repository's shared baseline palette.
    """
    return to_hex(BASELINE_COLORS[MODEL_DISPLAY[key]])


def model_marker(key: str) -> str:
    """Return the benchmark suite's canonical model glyph.

    Parameters
    ----------
    key : str
        Model key in ``MODEL_MARKERS``.

    Returns
    -------
    str
        Matplotlib marker identifier.
    """
    return MODEL_MARKERS[key]


def draw_interval(ax: Axes, endpoints: tuple[float, float], y: float, *, color: str, identity: str) -> None:
    """Draw supplied horizontal interval endpoints with vertical end caps.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Data axes containing the observed point estimate.
    endpoints : tuple of float
        Exact, finite, ordered confidence interval endpoints.
    y : float
        Row position in data coordinates.
    color : str
        Shared figure-family colour.
    identity : str
        Unique row identifier retained in the vector exports.
    """
    lower, upper = endpoints
    (interval,) = ax.plot([lower, upper], [y, y], color=color, linewidth=plot_settings.linewidths["large"])
    interval.set_gid(f"interval-{identity}")
    (caps,) = ax.plot(
        [lower, upper],
        [y, y],
        linestyle="none",
        marker="|",
        markersize=np.sqrt(plot_settings.marker_areas["medium"]),
        markeredgewidth=plot_settings.linewidths["medium"],
        color=color,
        clip_on=False,
    )
    caps.set_gid(f"caps-{identity}")
