"""Hold the plasma panel series to the three type sizes the benchmark composite renders.

The family derives every size from ``plot_settings``, which offers 5, 6 and 7 pt. The benchmark
suite's main composite fits far more on a page because it never reaches for 7: titles sit at 6,
tick labels and x axis labels at 5, and the rotated y axis label stays at 6. These panels take the
same three sizes, so this module renders one panel per plasma panel module and measures what the
figure actually carries.

Measuring the rendered artists rather than the call sites is the point: ``stylize`` re-applies its
own tick label size, so a ``tick_params`` call placed before it is silently discarded and only the
drawn figure shows which size won.
"""

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from alphanovo.utils.figures.figure import create_figure, pin_panel_axes
from experiments.plasma.panels import (
    ig_panels,
    plasma_bcr_panels,
    plasma_bcr_validation_panels,
    plasma_literature_panels,
    plasma_private_ig_panels,
)
from experiments.plasma.panels.panel_style import TICK_LABEL_SIZE, TITLE_SIZE, X_LABEL_SIZE, Y_LABEL_SIZE
from experiments.plasma.panels.plasma_panel_data import DONORS, N_DONORS

MAX_PANEL_SIZE_PT = TITLE_SIZE


def _panel_axes() -> tuple[Figure, Axes]:
    fig, axm = create_figure(figsize=("0.25", "0.25"))
    return fig, axm.next()


def _donor_spread_panel() -> Figure:
    spread = pd.Series(
        [1_600, *(120 + 10 * n for n in range(N_DONORS - 2)), 3_600],
        index=range(1, N_DONORS + 1),
    )
    fig, ax = _panel_axes()
    ig_panels.draw_donor_spread(ax, spread)
    pin_panel_axes(fig, ax)
    return fig


def _ig_by_donor_panel() -> Figure:
    counts = pd.DataFrame(
        {
            "private": [40 + 8 * index for index in range(N_DONORS)],
            "public": [6_000 + 100 * index for index in range(N_DONORS)],
        },
        index=list(DONORS),
    )
    fig, ax = _panel_axes()
    ig_panels.draw_ig_by_donor(ax, counts)
    pin_panel_axes(fig, ax)
    return fig


def _imgt_coverage_panel() -> Figure:
    positions = np.arange(plasma_bcr_panels.IMGT_POSITIONS)
    counts = np.vstack([(index + 1) * (positions % 7 + 1) for index in range(len(plasma_bcr_panels.LOCI))])
    coverage = plasma_bcr_panels._ImgtCoverage(counts=counts, mapped=152, retained=194)
    fig, axm = create_figure(figsize=("0.5", "0.25"))
    plasma_bcr_panels.draw_imgt_coverage(axm.next(), coverage)
    return fig


def _validation_funnel_panel() -> Figure:
    stages = plasma_bcr_validation_panels._ValidationStages(
        candidates=44_128,
        own_repertoire=17_785,
        own_only=194,
        retained=194,
    )
    return plasma_bcr_validation_panels._draw_validation_funnel(stages)


def _confirmation_curve_panel() -> Figure:
    coverage = np.linspace(0.01, 1.0, plasma_literature_panels.N_COVERAGE_POINTS)
    confirmed = 0.9 - 0.4 * coverage
    rates = dict.fromkeys(plasma_literature_panels.CONFIRMATION_FIELDS, confirmed)
    curve = plasma_literature_panels.ConfirmationCurve(
        coverage=coverage,
        rates=rates,
        lower=rates["confirmed"] - 0.02,
        upper=rates["confirmed"] + 0.02,
        base_rate=0.485,
        n_candidates=147_726,
    )
    return plasma_literature_panels._draw_confirmation_curve(curve)


def _detection_multiplicity_panel() -> Figure:
    counts = pd.DataFrame(
        {False: [1_274, *(20 for _ in range(N_DONORS - 1))], True: [220, *(4 for _ in range(N_DONORS - 1))]},
        index=range(1, N_DONORS + 1),
    )
    return plasma_private_ig_panels._draw_detection_multiplicity(counts)


PANELS = {
    "ig_donor_spread": _donor_spread_panel,
    "plasma_ig_by_donor": _ig_by_donor_panel,
    "plasma_bcr_imgt_coverage": _imgt_coverage_panel,
    "plasma_bcr_validation_funnel": _validation_funnel_panel,
    "plasma_alphanovo_confirmation_curve": _confirmation_curve_panel,
    "plasma_private_ig_detection_multiplicity": _detection_multiplicity_panel,
}


def _visible_tick_sizes(figure: Figure) -> set[float]:
    sizes = set()
    for ax in figure.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if not axis.get_visible():
                continue
            sizes.update(label.get_size() for label in axis.get_ticklabels() if label.get_text())
    return sizes


def _text_sizes(figure: Figure) -> set[float]:
    sizes = set()
    for ax in figure.axes:
        for artist in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label, *ax.texts):
            if artist.get_text() and artist.get_visible():
                sizes.add(artist.get_size())
        legend = ax.get_legend()
        if legend is not None:
            sizes.update(text.get_size() for text in legend.get_texts())
    sizes.update(text.get_size() for text in figure.texts if text.get_text())
    return sizes | _visible_tick_sizes(figure)


@pytest.mark.parametrize("stem", sorted(PANELS))
def test_panels_render_no_type_above_the_title_size(stem: str) -> None:
    """Nothing on the page reaches 7 pt; that headroom is what makes the family compact."""
    figure = PANELS[stem]()
    try:
        oversized = {size for size in _text_sizes(figure) if size > MAX_PANEL_SIZE_PT}
        assert not oversized, f"{stem} renders text at {sorted(oversized)} pt"
    finally:
        plt.close(figure)


@pytest.mark.parametrize("stem", sorted(PANELS))
def test_panels_render_their_axis_furniture_at_the_role_sizes(stem: str) -> None:
    """Panel title at 6, x axis label and every tick label at 5, rotated y axis label at 6."""
    figure = PANELS[stem]()
    try:
        titles = [ax._left_title for ax in figure.axes if ax._left_title.get_text()]
        assert titles, f"{stem} has no panel title"
        assert {title.get_size() for title in titles} == {TITLE_SIZE}
        assert _visible_tick_sizes(figure) == {TICK_LABEL_SIZE}
        x_labels = {ax.xaxis.label.get_size() for ax in figure.axes if ax.xaxis.label.get_text()}
        y_labels = {ax.yaxis.label.get_size() for ax in figure.axes if ax.yaxis.label.get_text()}
        assert x_labels <= {X_LABEL_SIZE}
        assert y_labels <= {Y_LABEL_SIZE}
    finally:
        plt.close(figure)
