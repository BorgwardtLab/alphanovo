from pathlib import Path

import pandas as pd

from scripts.tto_dia_union import (
    _condition_metrics,
    build_full_finetune_production_union,
    build_screen_union,
    build_union,
    rank_full_finetune_screen,
)


def test_condition_metrics_compare_configs_in_one_dia_search_space() -> None:
    membership = pd.DataFrame(
        {
            "config": ["baseline", "baseline", "config_00", "config_00"],
            "sequence": ["PEPTIDEA", "PEPTIDEB", "PEPTIDEA", "PEPTIDEC"],
        }
    )
    accepted = pd.DataFrame(
        {
            "Stripped.Sequence": ["PEPTIDEA", "PEPTIDEA", "PEPTIDEC"],
            "Run": ["rep1", "rep2", "rep1"],
        }
    )

    results = _condition_metrics(membership, accepted, "Run").set_index("config")

    assert results.loc["baseline", "confirmed"] == 1
    assert results.loc["baseline", "confirmed_2plus_replicates"] == 1
    assert results.loc["config_00", "introduced_confirmed"] == 1
    assert results.loc["config_00", "baseline_confirmed_lost"] == 0
    assert results.loc["config_00", "confirmation_rate"] == 1.0


def test_condition_metrics_treat_il_variants_as_equivalent() -> None:
    membership = pd.DataFrame({"config": ["baseline"], "sequence": ["PEPTIDEI"]})
    accepted = pd.DataFrame({"Stripped.Sequence": ["PEPTIDEL"], "Run": ["rep1"]})

    results = _condition_metrics(membership, accepted, "Run").set_index("config")

    assert results.loc["baseline", "confirmed"] == 1


def test_production_union_contains_only_frozen_three_arms(tmp_path: Path) -> None:
    class Injection:
        name = "run"
        dia_raws = (tmp_path / "run.raw",)

    class Manifest:
        fasta = tmp_path / "reference.fasta"
        injections = (Injection(),)

    Manifest.fasta.write_text(">p\nPEPTIDEK\n", encoding="utf-8")
    Injection.dia_raws[0].touch()
    production = tmp_path / "production"
    paths = {
        "baseline": production / "baseline" / "injections" / "run" / "predictions.csv",
        "config_00": production / "config_00" / "injections" / "run" / "adapted_predictions.csv",
        "config_02": production / "config_02" / "injections" / "run" / "adapted_predictions.csv",
    }
    for index, path in enumerate(paths.values()):
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"spec_idx": [index], "sequence": [f"PEPTIDE{chr(65 + index)}"], "score": [0.95]}).to_csv(
            path, index=False
        )

    build_union(Manifest(), tmp_path / "union", production_root=production)

    membership = pd.read_csv(tmp_path / "union" / "membership.csv")
    assert set(membership["config"]) == set(paths)


def test_screen_union_includes_external_vector_control(tmp_path: Path) -> None:
    class Injection:
        name = "C12"
        self_label_speclib = tmp_path / "baseline" / "adapted_speclib.hdf"
        dia_raws = (tmp_path / "C12.raw",)

    class Manifest:
        fasta = tmp_path / "reference.fasta"
        injections = (Injection(),)

    Manifest.fasta.write_text(">p\nPEPTIDEK\n", encoding="utf-8")
    Injection.dia_raws[0].touch()
    paths = {
        "baseline": Injection.self_label_speclib.parent / "adapted_predictions.csv",
        "config_00": tmp_path / "screen/folds/held_out_C12/config_00/adapted_predictions.csv",
        "vector_winner": tmp_path / "vector/held_out_C12/winner/adapted_predictions.csv",
    }
    for index, prediction_path in enumerate(paths.values()):
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"spec_idx": [index], "sequence": [f"PEPTIDE{chr(65 + index)}"], "score": [0.95]}).to_csv(
            prediction_path, index=False
        )
    grid = tmp_path / "grid.csv"
    pd.DataFrame({"name": ["config_00"]}).to_csv(grid, index=False)
    controls = tmp_path / "controls.csv"
    pd.DataFrame(
        {
            "name": ["vector_winner"],
            "prediction_path": [str(tmp_path / "vector/held_out_{condition}/winner/adapted_predictions.csv")],
        }
    ).to_csv(controls, index=False)

    build_screen_union(
        Manifest(),
        tmp_path / "screen",
        grid,
        ("C12",),
        tmp_path / "union",
        control_grid=controls,
    )

    membership = pd.read_csv(tmp_path / "union/membership.csv")
    assert set(membership["config"]) == set(paths)


def test_full_finetune_promotion_gate_is_strict_and_ranked(tmp_path: Path) -> None:
    pooled = tmp_path / "pooled.csv"
    pd.DataFrame(
        {
            "config": ["config_00", "config_01", "config_02", "vector_winner"],
            "confirmed": [18_736, 18_737, 18_740, 18_736],
            "confirmed_2plus_replicates": [17_906, 17_905, 17_904, 17_905],
            "confirmation_rate": [0.9, 0.7, 0.8, 0.75],
        }
    ).to_csv(pooled, index=False)
    grid = tmp_path / "grid.csv"
    pd.DataFrame({"name": ["config_00", "config_01", "config_02"]}).to_csv(grid, index=False)

    result = rank_full_finetune_screen(pooled, grid, tmp_path / "promotion.json")

    assert result["passing_arms"] == ["config_01"]
    assert result["selected"] == "config_01"
    assert result["promote"] is True
    ranking = pd.read_csv(tmp_path / "promotion_ranking.csv").set_index("config")
    assert not bool(ranking.loc["config_00", "passes_total"])
    assert not bool(ranking.loc["config_02", "passes_replicates"])


def test_full_finetune_promotion_gate_uses_same_union_reference(tmp_path: Path) -> None:
    pooled = tmp_path / "pooled.csv"
    pd.DataFrame(
        {
            "config": ["config_00", "config_01", "vector_config_02"],
            "confirmed": [30_101, 30_100, 30_100],
            "confirmed_2plus_replicates": [28_500, 28_501, 28_500],
            "confirmation_rate": [0.7, 0.8, 0.75],
        }
    ).to_csv(pooled, index=False)
    grid = tmp_path / "grid.csv"
    pd.DataFrame({"name": ["config_00", "config_01"]}).to_csv(grid, index=False)

    result = rank_full_finetune_screen(
        pooled,
        grid,
        tmp_path / "promotion.json",
        reference_config="vector_config_02",
    )

    assert result["total_threshold_exclusive"] == 30_100
    assert result["replicate_threshold_inclusive"] == 28_500
    assert result["reference_config"] == "vector_config_02"
    assert result["passing_arms"] == ["config_00"]
    assert result["selected"] == "config_00"


def test_full_finetune_production_union_reads_cross_root_arms(tmp_path: Path) -> None:
    class Injection:
        name = "C12"
        dia_raws = (tmp_path / "C12.raw",)

    class Manifest:
        fasta = tmp_path / "reference.fasta"
        injections = (Injection(),)

    Manifest.fasta.write_text(">p\nPEPTIDEK\n", encoding="utf-8")
    Injection.dia_raws[0].touch()
    vector_root = tmp_path / "vector"
    full_root = tmp_path / "full"
    paths = {
        "baseline": vector_root / "baseline/injections/C12/predictions.csv",
        "vector_config_02": vector_root / "config_02/injections/C12/adapted_predictions.csv",
        "full_config_07": full_root / "config_07/injections/C12/adapted_predictions.csv",
    }
    for index, prediction_path in enumerate(paths.values()):
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"spec_idx": [index], "sequence": [f"PEPTIDE{chr(65 + index)}"], "score": [0.95]}).to_csv(
            prediction_path, index=False
        )

    build_full_finetune_production_union(
        Manifest(),
        tmp_path / "union",
        vector_root,
        full_root,
        "config_07",
    )

    membership = pd.read_csv(tmp_path / "union/membership.csv")
    assert set(membership["config"]) == set(paths)
