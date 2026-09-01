"""Focused contracts for the no-floor resolved-position experiment."""

import json
from pathlib import Path

import pandas as pd
import pytest
from matplotlib.text import Text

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
    shard.write_text(">MGYG001_002\nACDEFGHIK\n>MGYG001_001\nACDEFGHIK\n")
    output = bag_dir / "hits" / "bag_shard_0000.tsv"
    monkeypatch.setattr(anchor_bag_map, "ANCHOR_SEARCH_CHUNK_RESIDUES", 1)

    anchor_bag_map.search(shard, patterns_path, output, max_proteins_per_pattern=1)

    completion = json.loads(anchor_bag_map._completion_path(output).read_text())
    assert completion["input_pattern_digest"] == anchor_bag_map._sha256(patterns_path)
    assert completion["fasta_shard"] == anchor_bag_map._file_identity(shard)
    assert completion["source_label"] == "microbial"
    assert completion["arm"] == "target"
    assert completion["row_count"] == 1
    rows = pd.read_csv(output, sep="\t")
    assert rows["count"].tolist() == [2]
    assert rows["protein_id"].tolist() == ["MGYG001_001"]
    assert completion["output_digest"] == anchor_bag_map._sha256(output)
    assert not list(output.parent.glob(".*.tmp"))


def _resolved_floor_source_paths(tmp_path: Path) -> dict[str, Path]:
    names = (
        "predictions.csv",
        "pattern_manifest.json",
        "patterns.txt",
        "pattern_manifest.csv",
        "target_completion.json",
        "target_hits.tsv",
        "target.faa",
        "decoy_completion.json",
        "decoy_hits.tsv",
        "decoy.faa",
    )
    paths = {name: tmp_path / "inputs" / name for name in names}
    for name, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{name}\n")
    return paths


def _resolved_floor_patterns() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pattern": ["LOW[AA]", "NINE[AA]"],
            "normalized_peptides": ['["LOWAA"]', '["NINEAA"]'],
            "normalized_peptide_count": [1, 1],
            "resolved_position_count": [4, 9],
            "run_occurrence_count": [1, 1],
            "bag_count": [1, 1],
            "bag_location_categories": ['["c_terminal"]', '["c_terminal"]'],
        }
    )


def _resolved_floor_pattern_source(source_paths: dict[str, Path]) -> dict:
    return {
        "manifest_identity": resolved_floor_evidence._file_identity(source_paths["pattern_manifest.json"]),
        "manifest": {"prediction_csvs": [resolved_floor_evidence._file_identity(source_paths["predictions.csv"])]},
        "patterns_identity": resolved_floor_evidence._file_identity(source_paths["patterns.txt"]),
        "table_identity": resolved_floor_evidence._file_identity(source_paths["pattern_manifest.csv"]),
    }


def _resolved_floor_bag_rows(tag: str) -> pd.DataFrame:
    pattern = "LOW[AA]" if tag.endswith("decoy") else "NINE[AA]"
    rows = pd.DataFrame({"pattern": [pattern], "genome": ["g"]})
    rows.attrs["input_pattern_digest"] = "pattern-digest"
    return rows


def _resolved_floor_bag_graph(source_paths: dict[str, Path], tag: str) -> dict:
    prefix = "decoy" if tag.endswith("decoy") else "target"
    return {
        "tag": tag,
        "shards": [
            {
                "result": resolved_floor_evidence._file_identity(source_paths[f"{prefix}_hits.tsv"]),
                "completion": resolved_floor_evidence._file_identity(source_paths[f"{prefix}_completion.json"]),
                "validated_completion": {
                    "fasta_shard": resolved_floor_evidence._file_identity(source_paths[f"{prefix}.faa"])
                },
            }
        ],
    }


def _publish_resolved_floor_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Path]:
    source_paths = _resolved_floor_source_paths(tmp_path)
    patterns = _resolved_floor_patterns()
    monkeypatch.setattr(
        resolved_floor_evidence,
        "_pattern_source_provenance",
        lambda _root: _resolved_floor_pattern_source(source_paths),
    )
    monkeypatch.setattr(
        resolved_floor_evidence,
        "_load_pattern_table",
        lambda _root: patterns,
    )
    monkeypatch.setattr(
        resolved_floor_evidence,
        "_bag_pattern_genomes",
        lambda _root, tag: _resolved_floor_bag_rows(tag),
    )

    def graph(_root: Path, tag: str) -> dict:
        return _resolved_floor_bag_graph(source_paths, tag)

    monkeypatch.setattr(
        resolved_floor_evidence,
        "_bag_completion_graph_from_validated",
        graph,
    )
    monkeypatch.setattr(resolved_floor_evidence, "_bag_completion_graph", graph)
    resolved_floor_evidence.main(
        output_root=tmp_path,
        floor=9,
        tag="bag",
        decoy_tag="bag_decoy",
    )
    return source_paths


def test_resolved_floor_publication_is_manifest_complete_and_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish_resolved_floor_fixture(tmp_path, monkeypatch)

    provenance = resolved_floor_evidence.validate_resolved_floor_provenance(tmp_path)

    assert provenance["schema"] == resolved_floor_evidence.PROVENANCE_SCHEMA
    assert set(provenance["outputs"]) == set(resolved_floor_evidence.OUTPUT_NAMES)
    assert set(provenance["bag_arms"]) == {"target", "decoy"}
    assert provenance["parameters"] == {"floor": 9, "tag": "bag", "decoy_tag": "bag_decoy"}
    assert not list((tmp_path / "summary").glob(".*.tmp"))
    assert set(provenance["pattern_source"]) == {
        "manifest_identity",
        "manifest",
        "patterns_identity",
        "table_identity",
    }
    for arm in ("target", "decoy"):
        assert "validated_completion" in provenance["bag_arms"][arm]["shards"][0]


@pytest.mark.parametrize("input_name", ["predictions.csv", "target.faa"])
def test_resolved_floor_provenance_rejects_nested_input_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_name: str,
) -> None:
    inputs = _publish_resolved_floor_fixture(tmp_path, monkeypatch)
    inputs[input_name].write_text("changed input\n")

    with pytest.raises(ValueError, match="identity changed"):
        resolved_floor_evidence.validate_resolved_floor_provenance(tmp_path)


def test_resolved_floor_provenance_rejects_partial_output_family(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish_resolved_floor_fixture(tmp_path, monkeypatch)
    (tmp_path / "summary" / "resolved_floor_legend.svg").unlink()

    with pytest.raises(FileNotFoundError):
        resolved_floor_evidence.validate_resolved_floor_provenance(tmp_path)


def test_resolved_floor_provenance_rejects_producer_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish_resolved_floor_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(resolved_floor_evidence, "_producer_digest", lambda: "0" * 64)

    with pytest.raises(ValueError, match="producer code changed"):
        resolved_floor_evidence.validate_resolved_floor_provenance(tmp_path)


def test_resolved_floor_provenance_rejects_output_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish_resolved_floor_fixture(tmp_path, monkeypatch)
    output = tmp_path / "summary" / "resolved_floor_evidence.csv"
    output.write_text(output.read_text() + "changed\n")

    with pytest.raises(ValueError, match="identity changed"):
        resolved_floor_evidence.validate_resolved_floor_provenance(tmp_path)


def test_resolved_floor_provenance_rejects_missing_or_bad_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish_resolved_floor_fixture(tmp_path, monkeypatch)
    path = tmp_path / "summary" / resolved_floor_evidence.PROVENANCE_NAME
    provenance = json.loads(path.read_text())
    path.unlink()
    with pytest.raises(FileNotFoundError, match="missing resolved-floor provenance"):
        resolved_floor_evidence.validate_resolved_floor_provenance(tmp_path)

    provenance["schema"] = "resolved_floor_provenance/unsupported"
    path.write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match="unsupported resolved-floor provenance schema"):
        resolved_floor_evidence.validate_resolved_floor_provenance(tmp_path)


def test_resolved_floor_standalone_legend_family_is_published(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish_resolved_floor_fixture(tmp_path, monkeypatch)

    for name in resolved_floor_evidence.LEGEND_OUTPUT_NAMES:
        path = tmp_path / "summary" / name
        assert path.is_file()
        assert path.stat().st_size > 0


def test_resolved_floor_data_panels_have_no_legends_and_use_bounded_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = []
    monkeypatch.setattr(
        resolved_floor_evidence,
        "_save_figure_atomic",
        lambda figure, _path, **_kwargs: captured.append(figure),
    )
    monkeypatch.setattr(resolved_floor_evidence.plt, "close", lambda _figure: None)
    thresholds = pd.DataFrame(
        {
            "minimum_resolved_positions": [4, 9],
            "offered_patterns": [2, 1],
            "real_catalogue_hit_rate": [0.5, 1.0],
            "shuffled_catalogue_hit_rate": [0.5, 0.0],
        }
    )
    bag_positions = resolved_floor_evidence._bag_position_table(
        pd.DataFrame(
            {
                "pattern": ["NINE[AA]"],
                "bag_count": [1],
                "bag_location_categories": ['["c_terminal"]'],
            }
        )
    )

    with resolved_floor_evidence.mpl.rc_context(resolved_floor_evidence.EXPERIMENT_RCPARAMS):
        resolved_floor_evidence._draw_floor_panel(thresholds, 9, tmp_path / "floor.png")
        resolved_floor_evidence._draw_bag_panel(bag_positions, tmp_path / "bags.png")

    assert len(captured) == 2
    assert all(figure.axes[0].get_legend() is None for figure in captured)
    text = [artist for figure in captured for artist in figure.findobj(Text) if artist.get_text()]
    assert text
    assert all(5 <= artist.get_fontsize() <= 7 for artist in text)


def test_resolved_floor_generation_invalidates_previous_provenance_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish_resolved_floor_fixture(tmp_path, monkeypatch)
    path = tmp_path / "summary" / resolved_floor_evidence.PROVENANCE_NAME

    def interrupted(_root: Path) -> dict:
        raise RuntimeError("interrupted")

    monkeypatch.setattr(
        resolved_floor_evidence,
        "_pattern_source_provenance",
        interrupted,
    )

    with pytest.raises(RuntimeError, match="interrupted"):
        resolved_floor_evidence.main(output_root=tmp_path)
    assert not path.exists()
