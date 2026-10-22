"""Completed split-condition products feed the maintained Nine Species renderer."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.nine_species_products import load_condition


@pytest.fixture
def products(tmp_path):
    roots = {}
    for benchmark, correct in (("nine_species", [True, False]), ("nine_species_deleaked", [True, True])):
        root = tmp_path / benchmark
        (root / "psm").mkdir(parents=True)
        (root / "bootstrap/species_a").mkdir(parents=True)
        (root / "curves/AlphaNovo").mkdir(parents=True)
        pd.DataFrame(
            {"species": ["species_a"] * 2, "spectrum_id": ["a:0", "a:1"], "is_correct": correct, "emitted": True}
        ).to_csv(root / "psm" / f"AlphaNovo_{benchmark}.csv", index=False)
        summary = pd.DataFrame(
            [
                {
                    "model": "AlphaNovo",
                    "dataset": benchmark,
                    "species": "species_a",
                    "metric": metric,
                    "point": sum(correct) / 2,
                    "n_spectra": 2,
                    "num_replicates": 5000,
                    "seed": 42,
                }
                for metric in ("pep_recall", "pep_precision")
            ]
        )
        summary.to_csv(root / "bootstrap/species_a/bootstrap.csv", index=False)
        np.savez(
            root / "bootstrap/species_a/bootstrap.npz",
            **{f"AlphaNovo__{metric}": np.linspace(0, 1, 5000) for metric in ("pep_recall", "pep_precision")},
        )
        pd.DataFrame({"precision": [1.0, 0.5], "coverage": [0.5, 1.0]}).to_csv(
            root / "curves/AlphaNovo/species_a.csv", index=False
        )
        (root / "curves/AlphaNovo/species_a.attrs.json").write_text(
            json.dumps(
                {
                    "n_total": 2,
                    "bootstrap_seed": 42,
                    "bootstrap_replicates": 5000,
                    "bootstrap_support_rule": "all_replicates",
                }
            )
        )
        pd.DataFrame(
            [{"dataset": benchmark, "model": "AlphaNovo", "species": "species_a", "status": "observed"}]
        ).to_csv(root / "curves/AlphaNovo/availability.csv", index=False)
        roots[benchmark] = root
    return roots


def test_split_completed_products_preserve_points_draws_and_curves(products):
    for benchmark, root in products.items():
        evidence, catalog = load_condition(root, benchmark, {"species_a": 2}, ["AlphaNovo"])

        expected = 0.5 if benchmark == "nine_species" else 1.0
        assert evidence.direct.point.tolist() == [expected, expected]
        for metric in ("pep_recall", "pep_precision"):
            np.testing.assert_array_equal(
                evidence.replicates[(benchmark, "species_a", "AlphaNovo", metric)], np.linspace(0, 1, 5000)
            )
        frame = catalog.curves[benchmark]["species_a"]["AlphaNovo"]
        assert frame.precision.tolist() == [1.0, 0.5]
        assert frame.attrs["n_total"] == 2


def test_completed_products_reject_points_that_disagree_with_scored_spectra(products):
    root = products["nine_species"]
    path = root / "bootstrap/species_a/bootstrap.csv"
    summary = pd.read_csv(path)
    summary.loc[summary.metric.eq("pep_recall"), "point"] = 0.9
    summary.to_csv(path, index=False)

    with pytest.raises(ValueError, match="point disagrees with scored spectra"):
        load_condition(root, "nine_species", {"species_a": 2}, ["AlphaNovo"])


def test_completed_products_reject_wrong_reference_population(products):
    with pytest.raises(ValueError, match="population disagrees with reference spectra"):
        load_condition(products["nine_species"], "nine_species", {"species_a": 3}, ["AlphaNovo"])


def test_zero_emissions_keep_canonical_precision_one(products):
    root = products["nine_species"]
    path = root / "psm/AlphaNovo_nine_species.csv"
    predictions = pd.read_csv(path)
    predictions[["is_correct", "emitted"]] = False
    predictions.to_csv(path, index=False)
    path = root / "bootstrap/species_a/bootstrap.csv"
    summary = pd.read_csv(path)
    summary["point"] = summary.metric.map({"pep_recall": 0.0, "pep_precision": 1.0})
    summary.to_csv(path, index=False)

    evidence, _ = load_condition(root, "nine_species", {"species_a": 2}, ["AlphaNovo"])

    assert evidence.direct.set_index("metric").point.to_dict() == {"pep_recall": 0.0, "pep_precision": 1.0}


def test_duplicate_spectrum_identifier_within_species_is_rejected(products):
    root = products["nine_species"]
    path = root / "psm/AlphaNovo_nine_species.csv"
    predictions = pd.read_csv(path)
    predictions["spectrum_id"] = "a:0"
    predictions.to_csv(path, index=False)

    with pytest.raises(ValueError, match="scored spectrum population disagrees"):
        load_condition(root, "nine_species", {"species_a": 2}, ["AlphaNovo"])
