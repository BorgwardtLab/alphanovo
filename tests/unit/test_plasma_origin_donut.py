from itertools import pairwise
from pathlib import Path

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
            "Large\n100.0%",
            "Rare A\n0.01%",
            "Rare B\n0.009%",
            "Rare C\n0.006%",
            "Rare D\n0.005%",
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


def test_partial_origin_strata_subdivide_only_strict_unassigned(tmp_path: Path) -> None:
    assignments = [
        ("STRICTCDS", "CDS", 9, "strict", "CDS"),
        ("STRICTIGP", "IG", 9, "strict", "IG"),
        ("PARTCDSXX", "unassigned", 9, "partial", "CDS"),
        ("PARTIGXXX", "unassigned", 9, "partial", "IG"),
        ("NOHITPEPT", "unassigned", 9, "unassigned", "unassigned"),
    ]
    path = tmp_path / "partial_origin_assignments.tsv"
    path.write_text(
        "peptide\tstrict_origin\tresolved_positions\tmapping\trelaxed_origin\n"
        + "".join("\t".join(map(str, row)) + "\n" for row in assignments)
    )

    strata = plasma_origin_donut.load_partial_origin_strata(tmp_path)

    assert [count for _, count, _ in strata.strict] == [3, 1, 1]
    assert [count for _, count, _, _ in strata.partial] == [1, 1, 1]
    assert [label for label, _, _ in strata.strict] == ["Unassigned", "IG", "CDS"]
    out_dir = tmp_path / "panels"
    plasma_origin_donut.render_partial_origins_pie(tmp_path, out_dir)
    assert (out_dir / "plasma_partial_origins_pie.png").is_file()
    assert (out_dir / "plasma_partial_origins_pie.pdf").is_file()
    assert not (out_dir / "plasma_grouped_origins_pie.png").exists()


def test_partial_origin_donut_omits_absent_outer_segments() -> None:
    strata = plasma_origin_donut.PartialOriginStrata(
        strict=[
            ("Unassigned", 2, "#BBBBBB"),
            ("IG strict", 1, "#44AA99"),
            ("CDS strict", 1, "#8899AA"),
        ],
        partial=[
            ("CDS partial", 0, "#8899AA", True),
            ("IG partial", 1, "#44AA99", True),
            ("Still unassigned", 1, "#BBBBBB", False),
        ],
        bracket_label="Outer ring",
    )
    figure, axis = plt.subplots()
    try:
        plasma_origin_donut.draw_partial_origin_donut(axis, strata)

        assert all("CDS partial" not in text.get_text() for text in axis.texts)
        assert len(axis.patches) == 6
    finally:
        plt.close(figure)


def test_partial_origin_donut_rejects_negative_outer_segment() -> None:
    figure, axis = plt.subplots()
    try:
        with pytest.raises(ValueError, match="nonnegative"):
            plasma_origin_donut.draw_reassigned_origin_donut(
                axis,
                [("Unassigned", 2, "#BBBBBB")],
                [
                    ("Invalid", -1, "#8899AA", True),
                    ("Assigned", 1, "#44AA99", True),
                    ("Unassigned", 2, "#BBBBBB", False),
                ],
                "Outer ring",
            )
    finally:
        plt.close(figure)
