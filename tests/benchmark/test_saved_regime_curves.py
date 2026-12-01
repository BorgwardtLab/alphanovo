"""Rendering reuses analysis curves and their declared reference PSM populations."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from experiments.benchmark.curve_products import (
    curve_settings,
    load_pr_catalog,
    load_psm_counts,
    load_saved_regime_curves,
    write_pr_catalog,
)
from experiments.benchmark.gallery_figures import regime_columns
from experiments.benchmark.pr_reporting import PrCurveCatalog
from experiments.benchmark.registry import ModelSpec
from experiments.benchmark.report import expected_grid, load_long, merge_expected_results
from experiments.benchmark.score import run


@pytest.fixture
def analyzed_regimes(tmp_path, labeled_references):
    identities = {
        "dataset": ["benchmark"] * 9,
        "species": [species for species in ("first", "second", "third") for _ in range(3)],
        "input_file": "prepared.hdf",
        "input_entry_id": [str(index) for index in range(9)],
        "source_file": ["original.raw"] * 9,
        "source_spectrum_id": [str(index // 2) for index in range(9)],
    }
    references = labeled_references(pd.DataFrame({**identities, "sequence": "A"}))
    pd.DataFrame(
        {
            **identities,
            "pred_masses": [[71.0], [99.0], []] * 3,
            "score": [0.9, 0.8, np.nan] * 3,
        }
    ).to_parquet(tmp_path / "predictions.parquet", index=False)
    predictions = pd.read_parquet(tmp_path / "predictions.parquet")
    predictions.drop(columns="score").to_parquet(tmp_path / "unranked.parquet", index=False)
    configuration = {
        "references": references,
        "models": {"AlphaNovo": "predictions.parquet", "Casanovo": "unranked.parquet"},
        "output_root": "results",
        "bootstrap": {"num_replicates": 16, "seed": 7, "resampling_unit": "backbone"},
        "curves": {
            "n_points": 20,
            "bootstrap": {"num_replicates": 16, "confidence_level": 0.95, "seed": 7},
        },
        "pooled_groups": {"benchmark": {"non_tryptic": ["first", "second"]}},
    }
    config_path = tmp_path / "analysis.yaml"
    config_path.write_text(yaml.safe_dump(configuration))
    root = run(config_path)
    return (
        root,
        [("Non-tryptic", ["first", "second"]), ("Tryptic", ["third"])],
        dict.fromkeys(("first", "second", "third"), 3),
    )


def test_digest_columns_order_regimes_and_preserve_pooled_membership():
    digest = pd.DataFrame(
        [
            ("tryptic", "cterm", "K", 0.9),
            ("pooled_b", "cterm", "K", 0.1),
            ("phospho", "ptm", "Phospho", 0.8),
            ("pooled_a", "cterm", "R", 0.2),
        ],
        columns=["species", "kind", "label", "fraction"],
    )
    columns = regime_columns(digest, digest["species"].tolist())
    assert tuple(columns) == (
        ("Non-tryptic", ("pooled_b", "pooled_a")),
        ("Phospho-rich", ("phospho",)),
        ("Tryptic", ("tryptic",)),
    )


def test_rendering_preserves_saved_curves_without_prediction_inputs(analyzed_regimes):
    root, groups, counts = analyzed_regimes
    before = load_saved_regime_curves(root, "benchmark", groups, ["AlphaNovo"], counts)
    shutil.rmtree(root / "psm")

    after = load_saved_regime_curves(root, "benchmark", groups, ["AlphaNovo"], counts)

    for label, total in (("Non-tryptic", 6), ("Tryptic", 3)):
        frame = after[label]["AlphaNovo"]
        pd.testing.assert_frame_equal(frame, before[label]["AlphaNovo"])
        assert frame.attrs == before[label]["AlphaNovo"].attrs
        assert frame.attrs["n_total"] == total
        assert frame.attrs["bootstrap_replicates"] == 16
        assert frame.attrs["bootstrap_seed"] == 7
        assert frame["recall"].max() == pytest.approx(1 / 3)


def test_saved_pooled_curve_requires_the_declared_members(analyzed_regimes):
    root, groups, counts = analyzed_regimes
    attributes = root / "regime_curves/benchmark/AlphaNovo/non_tryptic.attrs.json"
    saved = json.loads(attributes.read_text())
    saved["species_members"] = ["first", "third"]
    attributes.write_text(json.dumps(saved))

    with pytest.raises(ValueError, match="members disagree"):
        load_saved_regime_curves(root, "benchmark", groups, ["AlphaNovo"], counts)


def test_missing_saved_curve_fails_without_recomputation(analyzed_regimes):
    root, groups, counts = analyzed_regimes
    (root / "curves/benchmark/AlphaNovo/third.csv").unlink()

    with pytest.raises((FileNotFoundError, ValueError)):
        load_saved_regime_curves(root, "benchmark", groups, ["AlphaNovo"], counts)


@pytest.mark.parametrize(
    "groups",
    [
        [("Tryptic", ["first"]), ("Tryptic", ["second"])],
        [("Tryptic", ["first", "second"]), ("Empty", [])],
        [],
    ],
    ids=["duplicate-labels", "empty-group", "no-groups"],
)
def test_invalid_digest_groups_cannot_overwrite_a_reference_cohort(tmp_path, groups):
    with pytest.raises(ValueError, match="unique labels and nonempty"):
        load_saved_regime_curves(tmp_path, "benchmark", groups, ["AlphaNovo"], {"first": 3, "second": 3})


def test_render_population_uses_saved_psms_for_observed_and_unsweepable_models(analyzed_regimes):
    root, _, counts = analyzed_regimes
    shutil.rmtree(root / "psm")

    assert load_psm_counts(root, "benchmark") == counts
    availability = pd.read_csv(root / "curves/availability.csv")
    assert set(availability["status"]) == {"observed", "unsweepable"}
    models = {
        "AlphaNovo": ModelSpec("AlphaNovo"),
        "Casanovo": ModelSpec("Casanovo"),
        "InstaNovo": ModelSpec("InstaNovo"),
        "InstaNovo-P": ModelSpec("InstaNovo-P", ("other",)),
    }
    table = merge_expected_results(expected_grid(models, ["benchmark"], root), load_long(root))
    assert len(table) == len(models) * len(counts)
    assert set(table["species"]) == set(counts)
    assert table.loc[table["model"].eq("AlphaNovo"), "status_pep_recall"].eq("observed").all()
    assert table.loc[table["model"].eq("Casanovo"), "status_pep_recall"].eq("observed").all()
    assert table.loc[table["model"].eq("InstaNovo"), "status_pep_recall"].eq("missing").all()
    assert table.loc[table["model"].eq("InstaNovo-P"), "status_pep_recall"].eq("not_applicable").all()


@pytest.mark.parametrize("invalid", ["model_count", "missing_benchmark"])
def test_saved_population_rejects_inconsistent_or_absent_counts(analyzed_regimes, invalid):
    root, _, _ = analyzed_regimes
    path = root / "curves/availability.csv"
    availability = pd.read_csv(path)
    if invalid == "model_count":
        availability.loc[0, "n_total"] += 1
        message = "model reference PSM counts disagree"
    else:
        availability["dataset"] = "other"
        message = "no reference population"
    availability.to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        load_psm_counts(root, "benchmark")


@pytest.mark.parametrize("species", ["001", "NA"])
def test_saved_curve_population_preserves_opaque_identities(analyzed_regimes, tmp_path, species):
    root, _, _ = analyzed_regimes
    original = load_pr_catalog(
        root, {"benchmark": ["first"]}, {"benchmark": ["AlphaNovo"]}, {"benchmark": {"first": 3}}
    )
    catalog = PrCurveCatalog(
        {"0001": {species: original.curves["benchmark"]["first"]}},
        original.availability.assign(dataset="0001", species=species),
    )
    destination = tmp_path / "opaque"
    settings = curve_settings(json.loads((root / "curves/settings.json").read_text()))
    write_pr_catalog(destination, catalog, settings)

    counts = load_psm_counts(destination, "0001")
    assert counts == {species: 3}
    loaded = load_pr_catalog(destination, {"0001": [species]}, {"0001": ["AlphaNovo"]}, {"0001": counts})
    assert loaded.availability["dataset"].tolist() == ["0001"]
    assert loaded.availability["species"].tolist() == [species]
    pd.testing.assert_frame_equal(
        loaded.curves["0001"][species]["AlphaNovo"], catalog.curves["0001"][species]["AlphaNovo"]
    )
    master = pd.read_csv(root / "master_table.csv").assign(dataset="0001", species=species)
    master.to_csv(destination / "master_table.csv", index=False)
    assert load_long(destination)["dataset"].tolist() == ["0001"] * 2
    assert load_long(destination)["species"].tolist() == [species.lower()] * 2
