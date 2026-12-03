"""Shared plotting conventions for benchmark publication figures."""

from collections.abc import Iterable

from matplotlib.lines import Line2D

from alphanovo.utils.figures.baselines import (
    BASELINE_COLORS,
    BASELINE_LINESTYLES,
    BASELINE_MARKERS,
    MODEL_DISPLAY,
    ordered_models,
)
from alphanovo.utils.figures.defaults import plot_settings

MAIN_FIGURE_EXCLUDED_MODELS = frozenset({"InstaNovo", "PiHelixNovo"})
# These rank AlphaNovo's predictions by another score, so a panel without a score cutoff would repeat AlphaNovo.
RESCORED_MODELS = frozenset({"AlphaNovo-head"})

ATLAS_LEFT_PT = 26.0
ATLAS_RIGHT_PT = 7.0
ATLAS_XGAP_PT = 12.5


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
        # A glyph would cover the short sample of a dashed line.
        glyph = markers and BASELINE_LINESTYLES[model] == "-"
        handles.append(
            Line2D(
                [],
                [],
                color=BASELINE_COLORS[model],
                linestyle=BASELINE_LINESTYLES[model],
                label=MODEL_DISPLAY.get(model, model),
                linewidth=plot_settings.linewidths["emphasis" if is_alphanovo else "large"],
                marker=BASELINE_MARKERS[model] if glyph else None,
                markersize=4 if is_alphanovo else 3,
            )
        )
    return handles
