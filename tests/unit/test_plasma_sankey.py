from itertools import pairwise
from pathlib import Path

import pandas as pd
import pytest
from matplotlib import pyplot as plt

from experiments.plasma.panels import plasma_panel_data, plasma_sankey


def test_load_division_preserves_priority_and_rejects_duplicate_strata(tmp_path: Path) -> None:
    counts = {key: index + 1 for index, key in enumerate(key for s in plasma_panel_data.STRATA for key in s.keys)}
    counts[plasma_panel_data.UNASSIGNED_STRATUM] = 99
    path = tmp_path / "cohort_division.tsv"
    pd.DataFrame(reversed(counts.items()), columns=["stratum", "peptides"]).to_csv(path, sep="\t", index=False)

    strata, unassigned = plasma_panel_data.load_division(path)

    assert strata == [
        (stratum.label, sum(counts[key] for key in stratum.keys), stratum.color) for stratum in plasma_panel_data.STRATA
    ]
    assert unassigned == 99
    figure, axis = plt.subplots()
    try:
        plasma_sankey.draw_sankey(axis, strata, unassigned)
        labels = {text.get_text() for text in axis.texts}
        # The node's own total, not the TSV rows behind it: the coding-variant node sums two.
        assert {f"{count:,}" for _, count, _ in strata} | {"99"} <= labels
    finally:
        plt.close(figure)

    first_key = next(iter(counts))
    duplicated = pd.DataFrame([*counts.items(), (f"{first_key} ", 1)], columns=["stratum", "peptides"])
    duplicated.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="repeats strata"):
        plasma_panel_data.load_division(path)

    missing = dict(counts)
    missing.pop(plasma_panel_data.STRATA[0].keys[0])
    pd.DataFrame(missing.items(), columns=["stratum", "peptides"]).to_csv(path, sep="\t", index=False)
    with pytest.raises(KeyError, match="missing stratum/strata"):
        plasma_panel_data.load_division(path)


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
        ("Unassigned", "#BBBBBB", [("Unassigned", 30, "#BBBBBB")]),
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
