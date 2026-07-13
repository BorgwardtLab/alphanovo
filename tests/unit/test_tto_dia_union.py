from pathlib import Path

import pandas as pd

from scripts.tto_dia_union import _condition_metrics, build_union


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
