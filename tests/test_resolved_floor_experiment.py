"""Focused contracts for the no-floor resolved-position experiment."""

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import anchor_bag_map, resolved_floor_evidence


def test_pattern_population_comes_from_no_floor_predictions_not_production_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictions = pd.DataFrame(
        {
            "sample": ["run_a", "run_b", "run_c", "run_a"],
            "pattern": ["ACDE[FGHIK]", "ACDE[FGHIK]", "ACDE[FGHIK]", "ACDEFGHIK[LM]"],
            "norm": ["ACDEFGHIK", "ACDEFGHIK", "ACDEYGHIK", "ACDEFGHIKIM"],
        }
    )
    calls: list[tuple[float, int, int]] = []

    def load_predictions(_directory: Path, score: float, length: int, min_resolved: int) -> pd.DataFrame:
        calls.append((score, length, min_resolved))
        return predictions

    monkeypatch.setattr(anchor_bag_map, "load_predictions", load_predictions)
    monkeypatch.setattr(
        anchor_bag_map,
        "_matched_norm_peptides",
        lambda _root: {"microbial": {"ACDEFGHIKIM"}, "human": set(), "contaminant": set()},
    )

    table = anchor_bag_map._pattern_table(tmp_path, tmp_path / "predictions", 0.9, 9)

    assert calls == [(0.9, 9, 0)]
    assert table["pattern"].tolist() == ["ACDE[FGHIK]"]
    assert table.loc[0, "resolved_position_count"] == 4
    assert table.loc[0, "run_occurrence_count"] == 3
    assert table.loc[0, "normalized_peptide_count"] == 2
    assert json.loads(table.loc[0, "normalized_peptides"]) == ["ACDEFGHIK", "ACDEYGHIK"]
    assert not (tmp_path / "matches" / "peptide_matches.parquet").exists()


def test_bag_locations_are_mutually_exclusive_and_keep_every_occurrence() -> None:
    assert anchor_bag_map.ambiguity_bag_locations("[AC]DEFG[HI]K[LM]") == [
        "n_terminal",
        "internal",
        "c_terminal",
    ]
    assert anchor_bag_map.ambiguity_bag_locations("[ACDE]") == ["whole_peptide"]


def test_floor_table_keeps_lower_bins_and_uses_distinct_pattern_denominators() -> None:
    patterns = pd.DataFrame(
        {
            "pattern": ["LOW[AA]", "LOW[AA]", "SECOND[AA]", "NINE[AA]"],
            "resolved_position_count": [4, 4, 4, 9],
        }
    )

    evidence = resolved_floor_evidence._evidence_table(
        patterns,
        target={"LOW[AA]", "NINE[AA]"},
        decoy={"SECOND[AA]"},
    )
    table = evidence.set_index("resolved_position_count")

    assert table.loc[4, "offered_patterns"] == 2
    assert table.loc[4, "real_catalogue_hit_patterns"] == 1
    assert table.loc[4, "real_catalogue_hit_rate"] == pytest.approx(0.5)
    assert table.loc[4, "shuffled_catalogue_hit_rate"] == pytest.approx(0.5)
    assert table.loc[9, "offered_patterns"] == 1
    assert set(table["denominator"]) == {"distinct patterns"}
    thresholds = resolved_floor_evidence._threshold_table(evidence).set_index("minimum_resolved_positions")
    assert thresholds.loc[4, "offered_patterns"] == 3
    assert thresholds.loc[4, "real_catalogue_hit_patterns"] == 2
    assert thresholds.loc[4, "shuffled_catalogue_hit_patterns"] == 1
    assert thresholds.loc[9, "offered_patterns"] == 1
    assert thresholds.loc[9, "real_catalogue_hit_rate"] == 1.0
    assert thresholds.loc[9, "shuffled_catalogue_hit_rate"] == 0.0


def test_bag_distribution_uses_bag_occurrences_not_peptides() -> None:
    patterns = pd.DataFrame(
        {
            "pattern": ["[AA]BBBB[CC]", "DDDD[EE]"],
            "bag_count": [2, 1],
            "bag_location_categories": [
                json.dumps(["n_terminal", "c_terminal"]),
                json.dumps(["c_terminal"]),
            ],
        }
    )

    table = resolved_floor_evidence._bag_position_table(patterns).set_index("location")

    assert table.loc["n_terminal", "bag_occurrences"] == 1
    assert table.loc["c_terminal", "bag_occurrences"] == 2
    assert table.loc["c_terminal", "share"] == pytest.approx(2 / 3)
    assert set(table["denominator_bag_occurrences"]) == {3}
    assert set(table["counting_unit"]) == {"ambiguity bag occurrences across distinct offered patterns"}


def test_search_publishes_output_and_completion_from_the_same_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bag_dir = tmp_path / "anchor_bag"
    patterns_path = bag_dir / "patterns.txt"
    patterns_path.parent.mkdir(parents=True)
    patterns_path.write_text("ACDE[FGHIK]\n")
    (bag_dir / anchor_bag_map.PATTERN_MANIFEST_NAME).write_text(
        json.dumps(
            {
                "schema": "anchor_bag_pattern_manifest/v1",
                "pattern_count": 1,
                "pattern_digest": anchor_bag_map._sha256(patterns_path),
            }
        )
    )
    shard = tmp_path / "microbial" / "microbial_0000.faa"
    shard.parent.mkdir()
    shard.write_text(">MGYG001_001\nACDEFGHIK\n")
    result = type(
        "Result",
        (),
        {
            "pattern_to_proteins": {"ACDE[FGHIK]": {"MGYG001_001"}},
            "pattern_to_count": {"ACDE[FGHIK]": 1},
        },
    )()
    monkeypatch.setattr(
        anchor_bag_map,
        "anchor_bag_search_streaming",
        lambda *_args, **_kwargs: result,
    )
    output = bag_dir / "hits" / "bag_shard_0000.tsv"

    anchor_bag_map.search(shard, patterns_path, output)

    completion = json.loads(anchor_bag_map._completion_path(output).read_text())
    assert completion["input_pattern_digest"] == anchor_bag_map._sha256(patterns_path)
    assert completion["fasta_shard"] == anchor_bag_map._file_identity(shard)
    assert completion["source_label"] == "microbial"
    assert completion["arm"] == "target"
    assert completion["row_count"] == 1
    assert completion["output_digest"] == anchor_bag_map._sha256(output)
    assert not list(output.parent.glob(".*.tmp"))
