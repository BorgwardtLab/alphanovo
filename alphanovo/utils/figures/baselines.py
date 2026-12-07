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


CALIBRATED_ALPHANOVO = "AlphaNovo-head"
UNCALIBRATED_ALPHANOVO = "AlphaNovo-uncalibrated"


def display_models(models: Iterable[str]) -> dict[str, str]:
    """Map scored model identities to the registry entries that display them.

    The calibrated entry ranks AlphaNovo's candidates by the confidence head and is shown as AlphaNovo. Beside it,
    the beam-score ranking is shown as AlphaNovo uncalibrated; without it, the beam-score ranking is AlphaNovo.

    Parameters
    ----------
    models : iterable of str
        Model names in the data of one figure.

    Returns
    -------
    dict of str to str
        Displayed registry entry for each unique model.

    Examples
    --------
    >>> from alphanovo.utils.figures.baselines import display_models
    >>> display_models(["AlphaNovo", "AlphaNovo-head", "Casanovo"])
    {'AlphaNovo': 'AlphaNovo-uncalibrated', 'AlphaNovo-head': 'AlphaNovo', 'Casanovo': 'Casanovo'}
    >>> display_models(["AlphaNovo", "Casanovo"])
    {'AlphaNovo': 'AlphaNovo', 'Casanovo': 'Casanovo'}
    """
    unique = list(dict.fromkeys(models))
    calibrated = CALIBRATED_ALPHANOVO in unique
    displayed = {
        CALIBRATED_ALPHANOVO: "AlphaNovo",
        "AlphaNovo": UNCALIBRATED_ALPHANOVO if calibrated else "AlphaNovo",
    }
    mapping = {model: displayed.get(model, model) for model in unique}
    assert len(set(mapping.values())) == len(mapping), f"models share a displayed entry: {mapping}"
    return mapping


def ordered_models(models: Iterable[str]) -> list[str]:
    """Order unique models for display.

    Parameters
    ----------
    models : iterable of str
        Model names in the data, or the registry entries displaying them.

    Returns
    -------
    list of str
        Models in the manuscript order of their displayed entries, followed by unregistered names alphabetically.

    Examples
    --------
    >>> from alphanovo.utils.figures.baselines import ordered_models
    >>> ordered_models(["InstaNovo", "AdaNovo", "PiHelixNovo2", "AdaNovo"])
    ['InstaNovo', 'AdaNovo', 'PiHelixNovo2']
    >>> ordered_models(["AlphaNovo", "Casanovo", "AlphaNovo-head"])
    ['AlphaNovo-head', 'AlphaNovo', 'Casanovo']
    """
    displayed = display_models(sorted(set(models)))
    known = sorted(
        (model for model in displayed if displayed[model] in MODEL_ORDER),
        key=lambda model: MODEL_ORDER.index(displayed[model]),
    )
    return [*known, *sorted(model for model in displayed if displayed[model] not in MODEL_ORDER)]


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
