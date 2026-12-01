"""Shared plotting conventions for benchmark publication figures."""

from collections.abc import Iterable

from matplotlib.lines import Line2D

from alphanovo.utils.figures.baselines import BASELINE_COLORS, BASELINE_MARKERS
from alphanovo.utils.figures.defaults import plot_settings

MODEL_ORDER = (
    "AlphaNovo",
    "Casanovo",
    "InstaNovo",
    "InstaNovo+",
    "PiPrimeNovo",
    "AdaNovo",
    "PiHelixNovo",
    "PiHelixNovo2",
    "RefineNovo",
    "ContraNovo",
    "ModaNovo",
    "RNoVA",
    "XuanjiNovo",
    "InstaNovo-P",
    "PrimeNovo-PTM",
)
MAIN_FIGURE_EXCLUDED_MODELS = frozenset({"InstaNovo", "PiHelixNovo"})

ATLAS_LEFT_PT = 26.0
ATLAS_RIGHT_PT = 7.0
ATLAS_XGAP_PT = 12.5

DISPLAY_LABELS = {
    "coverage": "Coverage",
    "pep_recall": "Peptide mass recall",
    "pep_precision": "Peptide mass precision",
    "PiPrimeNovo": r"$\pi$-PrimeNovo",
    "PiHelixNovo": r"$\pi$-HelixNovo",
    "PiHelixNovo2": r"$\pi$-HelixNovo 2",
    "InstaNovo-P": "InstaNovo-P",
    "PrimeNovo-PTM": r"$\pi$-PrimeNovo-PTM",
}

# Two-letter tags for axes too narrow to carry a display name: a six-column composite has
# ~69 pt per cell, which does not hold "PiPrimeNovo" at 5 pt. Paired with DISPLAY_LABELS in
# a legend that expands the tag, so the abbreviation never has to be guessed from the panel.
MODEL_ABBREVIATIONS = {
    "AlphaNovo": "AN",
    "Casanovo": "CN",
    "InstaNovo": "IN",
    "InstaNovo+": "IN+",
    "PiPrimeNovo": "PP",
    "AdaNovo": "AD",
    "PiHelixNovo": "PH",
    "PiHelixNovo2": "H2",
    "RefineNovo": "RF",
    "ContraNovo": "CT",
    "ModaNovo": "MD",
    "RNoVA": "RN",
    "XuanjiNovo": "XN",
    "InstaNovo-P": "IP",
    "PrimeNovo-PTM": "PP-P",
}


def ordered_models(models: Iterable[str]) -> list[str]:
    """Return unique model names in the stable benchmark display order.

    Parameters
    ----------
    models : Iterable[str]
        Model names to order.

    Returns
    -------
    list[str]
        Known models in :data:`MODEL_ORDER`, followed by unknown names in
        alphabetical order.
    """
    unique = set(models)
    known = [model for model in MODEL_ORDER if model in unique]
    unknown = sorted(unique.difference(MODEL_ORDER))
    return [*known, *unknown]


def model_legend_handles(models: Iterable[str], *, markers: bool = False) -> list[Line2D]:
    """Build one stable legend handle for each supplied model.

    Parameters
    ----------
    models : Iterable[str]
        Model names that appear in a figure.
    markers : bool
        Include model glyphs for figures with marker-bearing metric lines.

    Returns
    -------
    list[Line2D]
        Unique handles ordered by :func:`ordered_models`.
    """
    handles = []
    for model in ordered_models(models):
        is_alphanovo = model == "AlphaNovo"
        handles.append(
            Line2D(
                [],
                [],
                color=BASELINE_COLORS[model],
                label=DISPLAY_LABELS.get(model, model),
                linewidth=plot_settings.linewidths["emphasis" if is_alphanovo else "large"],
                marker=BASELINE_MARKERS[model] if markers else None,
                markersize=4 if is_alphanovo else 3,
            )
        )
    return handles
