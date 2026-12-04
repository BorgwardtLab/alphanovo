import matplotlib.pyplot as plt
import pytest
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from alphanovo.utils.figures.search_yield import SOURCES, draw_search_yield, fit_search_yield


@pytest.fixture
def ax():
    figure = plt.figure(figsize=(6.0, 2.0))
    yield figure.add_axes([0.05, 0.1, 0.9, 0.85])
    plt.close(figure)


def test_columns_stay_below_a_key_that_reaches_the_expanded_column_beside_its_change_label(ax):
    labelled = draw_search_yield(ax, [[4000, 0], [4000, 4000]], 1e3, "k", vertical=True)
    ax.legend(
        handles=[Patch(color=color, label=label) for label, color in SOURCES * 2],
        loc="upper right",
        bbox_to_anchor=(0.85, 1),
        bbox_transform=blended_transform_factory(ax.transData, ax.transAxes),
    )
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    change = ax.texts[-1].get_window_extent(renderer)
    key = ax.get_legend().get_window_extent(renderer)
    column_top = labelled[-1][0]
    assert key.x1 < change.x0
    assert key.x1 > column_top.get_window_extent(renderer).x0

    fit_search_yield(ax, labelled, vertical=True)

    assert column_top.get_window_extent(renderer).y1 <= ax.get_legend().get_window_extent(renderer).y0
