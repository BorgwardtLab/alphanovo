from itertools import pairwise

import pytest
from matplotlib import pyplot as plt
from matplotlib.text import Annotation

from experiments.plasma.panels import plasma_origin_donut
from experiments.plasma.panels.panel_style import ALPHANOVO_COLOR, IG_PRIVATE_COLOR
from experiments.plasma.panels.plasma_origin_donut import draw_percentage_pie


def test_percentage_pie_calls_out_every_positive_wedge_in_separate_lanes() -> None:
    segments = [
        ("Large", 99_970, "#4477AA"),
        ("Rare A", 10, "#EE6677"),
        ("Rare B", 9, "#228833"),
        ("Rare C", 6, "#CCBB44"),
        ("Rare D", 5, "#66CCEE"),
        ("Absent", 0, "#BBBBBB"),
    ]
    figure, axis = plt.subplots()
    try:
        draw_percentage_pie(axis, segments, "peptides")
        callouts = [text for text in axis.texts if isinstance(text, Annotation)]
        assert {callout.get_text() for callout in callouts} == {
            "Large\n99,970 · 100.0%",
            "Rare A\n10 · 0.01%",
            "Rare B\n9 · 0.009%",
            "Rare C\n6 · 0.006%",
            "Rare D\n5 · 0.005%",
        }
        assert all(callout.arrow_patch is not None for callout in callouts)
        assert len(axis.patches) == len(callouts)
        assert {text.get_text() for text in axis.texts if text.get_text()} - {
            callout.get_text() for callout in callouts
        } == {"100,000\npeptides"}
        lane_y = sorted(callout.get_position()[1] for callout in callouts)
        assert all(right - left >= 0.39 for left, right in pairwise(lane_y))
        assert axis.get_legend() is None
    finally:
        plt.close(figure)


def test_percentage_text_keeps_positive_rare_categories_visible() -> None:
    assert plasma_origin_donut._percentage_text(2, 41_834) == "0.005%"
    assert plasma_origin_donut._percentage_text(1, 1_000_001) == "<0.001%"


def test_percentage_pie_rejects_negative_segment_counts() -> None:
    figure, axis = plt.subplots()
    try:
        with pytest.raises(ValueError, match="nonnegative segment counts"):
            draw_percentage_pie(
                axis,
                [("Valid", 2, ALPHANOVO_COLOR), ("Invalid", -1, IG_PRIVATE_COLOR)],
                "peptides",
            )
    finally:
        plt.close(figure)
