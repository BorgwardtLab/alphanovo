import itertools

import matplotlib.pyplot as plt
import pytest

from alphanovo.utils.figures import layout


@pytest.fixture
def fig():
    figure = plt.figure(figsize=(2.0, 1.0))
    yield figure
    plt.close(figure)


def test_page_rect_and_extent_round_trip_in_top_left_points(fig):
    ax = fig.add_axes(layout.page_rect(fig, 20.0, 10.0, 60.0, 40.0))
    ax.set_axis_off()
    fig.canvas.draw()
    assert layout.extent_pt(fig, [ax]) == pytest.approx((20.0, 10.0, 80.0, 50.0))


def test_check_artwork_rejects_a_figure_without_text(fig):
    fig.canvas.draw()
    with pytest.raises(ValueError, match="draws no text"):
        layout.check_artwork(fig)


def test_check_artwork_ignores_text_that_is_not_drawn(fig):
    hidden = fig.add_axes([0.1, 0.1, 0.3, 0.3])
    hidden.set_title("hidden", fontsize=12)
    hidden.set_visible(False)
    off = fig.add_axes([0.6, 0.1, 0.3, 0.3])
    off.tick_params(labelsize=12)
    off.set_axis_off()
    fig.text(0.5, 0.9, "label", fontsize=6)
    fig.canvas.draw()
    layout.check_artwork(fig)


def test_check_artwork_rejects_ink_beyond_the_page(fig):
    fig.text(1.2, 0.5, "label", fontsize=6)
    fig.canvas.draw()
    with pytest.raises(ValueError, match="ink spans"):
        layout.check_artwork(fig)


def test_check_artwork_measures_vertex_list_markers(fig):
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])
    ax.plot([0.5], [0.5], marker=[(-1, -1), (1, 1)], markeredgewidth=0.5)
    ax.set_axis_off()
    fig.text(0.5, 0.9, "label", fontsize=6)
    fig.canvas.draw()
    layout.check_artwork(fig)


def test_settle_layout_rejects_an_empty_placement(fig):
    with pytest.raises(ValueError, match="no coordinates"):
        layout.settle_layout(fig, list)


def test_settle_layout_raises_when_the_placement_keeps_moving(fig):
    counter = itertools.count()
    with pytest.raises(RuntimeError, match="did not settle"):
        layout.settle_layout(fig, lambda: [float(next(counter))])
