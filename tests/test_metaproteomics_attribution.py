"""Attribution tiers of identified rows: the searched catalogue by source, then references the search does not index."""

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import attribution


def _rows() -> pd.DataFrame:
    norms = ["EXACTK", "BAGK", "MASSK", "DEAMK", "FINEK", "PHAGEK", "PLANTK", "BACTK", "MIXEDK", "NONEK"]
    frame = pd.DataFrame({"norm": norms, "searchable": True})
    for source in ("microbial", "human", "contaminant"):
        frame[source] = False
    frame.loc[0, "microbial"] = True
    frame.loc[1, "microbial"] = True
    frame.loc[2, ["microbial", "human"]] = True
    frame["matched_by"] = ["exact", "bag", "mass"] + ["none"] * 7
    return frame


def _hits() -> attribution.ReferenceHits:
    forward = {
        "catalogue_deamidation": {"DEAMK", "FINEK"},
        "uhgp100": {"FINEK", "PHAGEK"},
        "gpd": {"PHAGEK"},
        "diet": {"PLANTK"},
        "fungi": set(),
        "uniref100": {"BACTK", "MIXEDK", "PLANTK"},
    }
    reversed_ = {label: set() for label in forward}
    reversed_["uniref100"] = {"NONEK"}
    kingdoms = {"BACTK": {"bacteria"}, "MIXEDK": {"bacteria", "eukaryota"}, "PLANTK": {"eukaryota"}}
    deamidated_sources = {"DEAMK": {"human"}, "FINEK": {"microbial", "contaminant"}}
    return attribution.ReferenceHits(forward, reversed_, kingdoms, deamidated_sources)


def test_rows_take_the_first_tier_that_reaches_them() -> None:
    frame = _rows()
    tier = attribution.attribute_rows(frame, _hits())
    assert dict(zip(frame["norm"], tier, strict=True)) == {
        "EXACTK": "microbial",
        "BAGK": "microbial",
        "MASSK": "shared",
        "DEAMK": "human_deamidated",
        "FINEK": "shared_deamidated",
        "PHAGEK": "uhgp100",
        "PLANTK": "diet",
        "BACTK": "uniref100_bacteria",
        "MIXEDK": "uniref100_several",
        "NONEK": "unmatched",
    }


def test_controls_share_each_tiers_denominator_with_its_forward_hits() -> None:
    frame = _rows()
    hits = _hits()
    controls = attribution.tier_controls(frame, hits).set_index("tier")
    assert controls.loc["catalogue_deamidation"].tolist() == [7, 2, 0]
    assert controls.loc["uhgp100"].tolist() == [5, 1, 0]
    assert controls.loc["uniref100"].tolist() == [3, 2, 1]


def test_tier_table_lists_every_tier_with_its_group_and_share() -> None:
    frame = _rows()
    hits = _hits()
    table = attribution.tier_table(attribution.attribute_rows(frame, hits)).set_index("tier")
    assert table.index.tolist() == [key for key, _ in attribution.TIERS]
    assert table["rows"].sum() == len(frame)
    assert table.loc["human_deamidated", ["group", "rows"]].tolist() == ["human", 1]
    assert table.loc["shared_deamidated", ["group", "rows"]].tolist() == ["microbial", 1]
    assert table.loc["uniref100_several", ["group", "rows"]].tolist() == ["microbial", 1]
    assert table.loc["gpd", "rows"] == 0
    assert table["share"].sum() == pytest.approx(1.0)
