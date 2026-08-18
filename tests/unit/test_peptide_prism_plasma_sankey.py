from itertools import pairwise
from pathlib import Path

import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.text import Annotation

from experiments.peptide_prism import plasma_sankey
from experiments.peptide_prism.plasma_sankey import (
    AlphaNovoFlow,
    draw_alphanovo_flow,
    draw_percentage_pie,
    load_alphanovo_flow,
)


def _write_flow_tables(data_root: Path) -> None:
    pd.DataFrame(
        [
            {"peptide": "PEPTIDEI", "appended_to_extended_fasta": True, "confirmed": False},
            {"peptide": "PEPTIDEL", "appended_to_extended_fasta": False, "confirmed": True},
            {"peptide": "CANONICAL", "appended_to_extended_fasta": False, "confirmed": True},
            {"peptide": "VARIANT", "appended_to_extended_fasta": True, "confirmed": True},
            {"peptide": "NOVEL", "appended_to_extended_fasta": True, "confirmed": False},
        ]
    ).to_csv(data_root / "peptide_confirmations.tsv", sep="\t", index=False)
    origin_dir = data_root / "personal_origins"
    origin_dir.mkdir()
    pd.DataFrame(
        [
            {"peptide": "PEPTIDEL", "origin": "IG", "sharing": "public"},
            {"peptide": "CANONICAL", "origin": "CDS", "sharing": "shared_reference"},
            {"peptide": "VARIANT", "origin": "CDS_variant", "sharing": "public"},
        ]
    ).to_csv(origin_dir / "peptide_origins.tsv", sep="\t", index=False)


def test_load_alphanovo_flow_collapses_il_and_conserves_each_stage(tmp_path: Path) -> None:
    _write_flow_tables(tmp_path)

    flow = load_alphanovo_flow(tmp_path)

    assert flow.total == 4
    assert flow.appended == 3
    assert flow.confirmed == 3
    assert flow.appended_confirmed == 2
    assert flow.appended_unconfirmed == 1
    assert flow.not_appended_confirmed == 1
    assert flow.not_appended_unconfirmed == 0
    assert {label: count for label, count, _ in flow.origins} == {
        "Canonical reference": 1,
        "IG public": 1,
        "IG private": 0,
        "Unassigned": 0,
    }
    # The CDS-variant peptide is disclosed as omitted instead of breaking the conservation check.
    assert flow.omitted == 1
    assert {label: count for label, count, _ in flow.omitted_origins} == {
        "Variant public": 1,
        "Variant private": 0,
    }


def test_load_alphanovo_flow_rejects_stratum_that_is_neither_drawn_nor_omitted(tmp_path: Path) -> None:
    _write_flow_tables(tmp_path)
    origin_path = tmp_path / "personal_origins" / "peptide_origins.tsv"
    origins = pd.read_csv(origin_path, sep="\t")
    origins.loc[origins["peptide"] == "VARIANT", "origin"] = "dark_proteome"
    origins.to_csv(origin_path, sep="\t", index=False)

    with pytest.raises(ValueError, match="unrecognised confirmed-origin strata"):
        load_alphanovo_flow(tmp_path)


def test_load_alphanovo_flow_rejects_unclassified_confirmed_peptide(tmp_path: Path) -> None:
    _write_flow_tables(tmp_path)
    origin_path = tmp_path / "personal_origins" / "peptide_origins.tsv"
    origins = pd.read_csv(origin_path, sep="\t")
    origins = origins[origins["peptide"] != "CANONICAL"]
    origins.to_csv(origin_path, sep="\t", index=False)

    with pytest.raises(ValueError, match="lacks 1 confirmed AlphaNovo peptides"):
        load_alphanovo_flow(tmp_path)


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


def test_percentage_pie_renderer_writes_only_the_data_panel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    saved: list[tuple[plt.Figure, Path, str]] = []
    monkeypatch.setattr(
        plasma_sankey, "save_panel", lambda figure, out_dir, stem: saved.append((figure, out_dir, stem))
    )
    try:
        plasma_sankey._render_percentage_pie(
            [("Known", 3, "#4477AA"), ("Unknown", 1, "#BBBBBB")],
            "peptides",
            tmp_path / "pie",
            ("0.38", "0.25"),
        )
        assert [(out_dir, stem) for _, out_dir, stem in saved] == [(tmp_path, "pie")]
    finally:
        for figure, _, _ in saved:
            plt.close(figure)


def test_percentage_text_keeps_positive_rare_categories_visible() -> None:
    assert plasma_sankey._percentage_text(2, 41_834) == "0.005%"
    assert plasma_sankey._percentage_text(1, 1_000_001) == "<0.001%"


def test_percentage_pie_rejects_negative_segment_counts() -> None:
    figure, axis = plt.subplots()
    try:
        with pytest.raises(ValueError, match="nonnegative segment counts"):
            draw_percentage_pie(
                axis,
                [("Valid", 2, "#4477AA"), ("Invalid", -1, "#EE6677")],
                "peptides",
            )
    finally:
        plt.close(figure)


def test_load_division_preserves_priority_and_rejects_duplicate_strata(tmp_path: Path) -> None:
    counts = {key: index + 1 for index, (key, _, _) in enumerate(plasma_sankey.STRATA)}
    counts[plasma_sankey.UNEXPLAINED_STRATUM] = 99
    path = tmp_path / "cohort_division.tsv"
    pd.DataFrame(reversed(counts.items()), columns=["stratum", "peptides"]).to_csv(path, sep="\t", index=False)

    strata, unexplained = plasma_sankey.load_division(path)

    assert strata == [(label, counts[key], color) for key, label, color in plasma_sankey.STRATA]
    assert unexplained == 99
    figure, axis = plt.subplots()
    try:
        plasma_sankey.draw_sankey(axis, strata, unexplained)
        labels = {text.get_text() for text in axis.texts}
        assert {f"{count:,}" for count in counts.values()} <= labels
    finally:
        plt.close(figure)

    first_key = next(iter(counts))
    duplicated = pd.DataFrame([*counts.items(), (f"{first_key} ", 1)], columns=["stratum", "peptides"])
    duplicated.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="repeats strata"):
        plasma_sankey.load_division(path)

    missing = dict(counts)
    missing.pop(plasma_sankey.STRATA[0][0])
    pd.DataFrame(missing.items(), columns=["stratum", "peptides"]).to_csv(path, sep="\t", index=False)
    with pytest.raises(KeyError, match="missing stratum/strata"):
        plasma_sankey.load_division(path)


def test_alphanovo_flow_draws_stage_totals_and_discloses_omitted_strata() -> None:
    flow = AlphaNovoFlow(
        appended_confirmed=40,
        appended_unconfirmed=50,
        not_appended_confirmed=2,
        not_appended_unconfirmed=8,
        origins=(
            ("Canonical reference", 2, "#9aa7b1"),
            ("IG public", 10, "#4477AA"),
            ("Unassigned", 28, "#BBBBBB"),
        ),
        omitted_origins=(("Variant public", 2, "#228833"), ("Variant private", 0, "#CCBB44")),
    )
    figure, axis = plt.subplots()
    try:
        draw_alphanovo_flow(axis, flow)
        rendered = [text.get_text() for text in axis.texts]
        labels = set(rendered)
        assert "100 AlphaNovo DDA peptides" in labels
        assert "90\nappended" in labels
        assert "42\nconfirmed" in labels
        assert "Canonical FASTA screen" in labels
        assert "Paired DIA search\nQ ≤ 0.01" in labels
        assert "Variant public" not in labels
        assert "Variant private" not in labels
        assert any("2 CDS-variant peptides omitted" in text for text in rendered)
        # The unconfirmed branch stops at the confirmation column, so its count is stated once.
        assert rendered.count("58\nnot confirmed") == 1
    finally:
        plt.close(figure)


def test_grouped_source_ribbons_are_disjoint_and_inside_source_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_ribbons: list[tuple[float, float]] = []

    def record_ribbon(
        _axis: object,
        start: tuple[float, float],
        _end: tuple[float, float],
        thickness: float,
        _color: str,
    ) -> None:
        if start[0] < 0.2:
            source_ribbons.append((start[1] - thickness / 2, start[1] + thickness / 2))

    monkeypatch.setattr(plasma_sankey, "ribbon", record_ribbon)
    groups = [
        ("Coding", "#4477AA", [("reference", 100, "#4477AA"), ("variant", 10, "#228833")]),
        ("IG", "#EE6677", [("public", 60, "#4477AA"), ("private", 40, "#EE6677")]),
        ("Unknown", "#BBBBBB", [("Unknown", 30, "#BBBBBB")]),
    ]
    figure, axis = plt.subplots()
    try:
        plasma_sankey.draw_grouped(axis, groups, total=240)
    finally:
        plt.close(figure)

    intervals = sorted(source_ribbons)
    assert len(intervals) == len(groups)
    assert intervals[0][0] >= 0.04 - 1e-12
    assert intervals[-1][1] <= 0.96 + 1e-12
    assert all(left[1] <= right[0] + 1e-12 for left, right in pairwise(intervals))
