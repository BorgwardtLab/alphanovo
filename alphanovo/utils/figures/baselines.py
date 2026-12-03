"""Model identities shared by benchmark figures."""

from collections.abc import Iterable
from pathlib import Path
from typing import NotRequired, TypedDict

import yaml
from matplotlib.colors import to_rgba
from matplotlib.text import Text


class _ModelStyle(TypedDict):
    abbreviation: str
    color: str
    marker: str
    display: NotRequired[str]
    hatch: NotRequired[str]
    linestyle: NotRequired[str]


_MODELS: dict[str, _ModelStyle] = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())
MODEL_ORDER = tuple(_MODELS)
MODEL_DISPLAY = {model: style.get("display", model) for model, style in _MODELS.items()}
MODEL_ABBREVIATIONS = {model: style["abbreviation"] for model, style in _MODELS.items()}
BASELINE_COLORS = {model: to_rgba(style["color"]) for model, style in _MODELS.items()}
BASELINE_MARKERS = {model: style["marker"] for model, style in _MODELS.items()}
BASELINE_HATCHES = {model: style.get("hatch", "") for model, style in _MODELS.items()}
BASELINE_LINESTYLES = {model: style.get("linestyle", "-") for model, style in _MODELS.items()}
# The palette also accepts this spelling in historical data.
BASELINE_COLORS["CasaNovo"] = BASELINE_COLORS["Casanovo"]

assert len(set(BASELINE_MARKERS.values())) == len(MODEL_ORDER)
assert len(set(MODEL_ABBREVIATIONS.values())) == len(MODEL_ORDER)


def ordered_models(models: Iterable[str]) -> list[str]:
    """Order unique models for display.

    Parameters
    ----------
    models : iterable of str
        Model names in the data.

    Returns
    -------
    list of str
        Registered models in manuscript order, followed by other names alphabetically.

    Examples
    --------
    >>> from alphanovo.utils.figures.baselines import ordered_models
    >>> ordered_models(["InstaNovo", "AdaNovo", "PiHelixNovo2", "AdaNovo"])
    ['InstaNovo', 'AdaNovo', 'PiHelixNovo2']
    """
    unique = set(models)
    known = [model for model in MODEL_ORDER if model in unique]
    return [*known, *sorted(unique.difference(MODEL_ORDER))]


def model_legend_label(model: str) -> str:
    """Expand a model's axis abbreviation for a figure legend.

    Parameters
    ----------
    model : str
        Canonical model name.

    Returns
    -------
    str
        Abbreviation and display name.

    Examples
    --------
    >>> from alphanovo.utils.figures.baselines import model_legend_label
    >>> model_legend_label("PiPrimeNovo")
    'PP: π-PrimeNovo'
    """
    return f"{MODEL_ABBREVIATIONS[model]}: {MODEL_DISPLAY[model]}"


def bold_alphanovo(labels: Iterable[Text]) -> None:
    """Emphasize AlphaNovo in a model legend or on a labelled axis.

    Parameters
    ----------
    labels : iterable of matplotlib.text.Text
        Model labels showing abbreviations, display names or both.
    """
    names = {MODEL_ABBREVIATIONS["AlphaNovo"], MODEL_DISPLAY["AlphaNovo"], model_legend_label("AlphaNovo")}
    for label in labels:
        if label.get_text() in names:
            label.set_fontweight("bold")
