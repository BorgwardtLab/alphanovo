"""Nine Species rendering consumes standard scored populations and uncertainty."""

import json

import numpy as np
import pandas as pd
import pytest
import typer
import yaml
from typer.testing import CliRunner

from experiments.benchmark import nine_species_composite
from experiments.benchmark.bootstrap_metrics import bootstrap_group
from experiments.benchmark.nine_species_products import BAR_METRICS, load_bootstrap_products
from experiments.benchmark.score import run
from experiments.benchmark.scoring import write_scores


@pytest.fixture
def products(tmp_path):
    frames = []
    for benchmark, correct in (("nine_species", [True, False]), ("nine_species_deleaked", [True, True])):
        frames.append(
            pd.DataFrame(
                {
                    "dataset": benchmark,
                    "species": ["species_a"] * 2,
                    "input_file": "prepared.hdf",
                    "input_entry_id": ["0", "1"],
                    "source_spectrum_id": ["a:0", "a:1"],
                    "source_file": "original.raw",
                    "backbone_id": ["A", "C"],
                    "model": "AlphaNovo",
                    "is_correct": correct,
                    "emitted": True,
                    "pep_match": np.asarray(correct, dtype=int),
                    "pred_nonempty": 1,
                    "aa_matches": np.asarray(correct, dtype=int),
                    "aa_target": 1,
                    "aa_predicted": 1,
                }
            )
        )
    write_scores(tmp_path, {"AlphaNovo": pd.concat(frames, ignore_index=True)})
    for frame in frames:
        bootstrap_group(
            {"AlphaNovo": frame},
            tmp_path / "bootstrap/results" / frame.dataset.iloc[0] / "species_a/bootstrap",
            num_replicates=32,
            seed=7,
        )
    counts = {benchmark: {"species_a": 2} for benchmark in ("nine_species", "nine_species_deleaked")}
    models = {benchmark: ["AlphaNovo"] for benchmark in counts}
    return tmp_path, counts, models


def test_saved_products_preserve_points_and_draws(products, monkeypatch):
    root, counts, models = products
    monkeypatch.setattr(
        "experiments.benchmark.bootstrap_metrics._draw_replicates",
        lambda *args, **kwargs: pytest.fail("rendering must read existing bootstrap draws"),
    )
    evidence = load_bootstrap_products(root, counts, models)

    for benchmark in counts:
        summary = evidence.direct.loc[evidence.direct.dataset.eq(benchmark) & evidence.direct.metric.isin(BAR_METRICS)]
        expected = 0.5 if benchmark == "nine_species" else 1.0
        assert summary.point.tolist() == [expected, expected]
        prefix = root / "bootstrap/results" / benchmark / "species_a/bootstrap.npz"
        with np.load(prefix, allow_pickle=False) as arrays:
            for metric in BAR_METRICS:
                np.testing.assert_array_equal(
                    evidence.replicates[(benchmark, "species_a", "AlphaNovo", metric)], arrays[f"AlphaNovo__{metric}"]
                )
    assert evidence.direct.num_replicates.eq(32).all()
    assert evidence.direct.seed.eq(7).all()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("point", "point disagrees with scored PSMs"),
        ("duplicate", "scored PSM population disagrees"),
        ("flag", "flags must be boolean"),
        ("abstention", "correct prediction cannot be an abstention"),
    ],
)
def test_saved_products_reject_inconsistent_scored_spectra(products, change, reason):
    root, counts, models = products
    path = root / "psm/AlphaNovo_nine_species.csv"
    predictions = pd.read_csv(path)
    if change == "point":
        predictions["is_correct"] = False
    elif change == "duplicate":
        predictions["input_entry_id"] = "0"
    elif change == "flag":
        predictions["emitted"] = "invalid"
    else:
        predictions["emitted"] = False
    predictions.to_csv(path, index=False)

    with pytest.raises(ValueError, match=reason):
        load_bootstrap_products(root, counts, models)


@pytest.mark.parametrize("change", ["count", "model"])
def test_saved_products_reject_wrong_reference_or_model_population(products, change):
    root, counts, models = products
    if change == "count":
        counts["nine_species"] = {"species_a": 3}
    else:
        models["nine_species"] = ["Casanovo"]
    with pytest.raises(ValueError, match="population disagrees|endpoint cohort disagrees"):
        load_bootstrap_products(root, counts, models)


def test_zero_emissions_keep_canonical_precision_one(products):
    root, counts, models = products
    path = root / "psm/AlphaNovo_nine_species.csv"
    predictions = pd.read_csv(path)
    predictions[["is_correct", "emitted"]] = False
    predictions[["pep_match", "pred_nonempty", "aa_matches", "aa_predicted"]] = 0
    predictions.to_csv(path, index=False)
    bootstrap_group(
        {"AlphaNovo": predictions},
        root / "bootstrap/results/nine_species/species_a/bootstrap",
        num_replicates=32,
        seed=7,
    )
    evidence = load_bootstrap_products(root, counts, models)
    summary = evidence.direct.loc[evidence.direct.dataset.eq("nine_species") & evidence.direct.metric.isin(BAR_METRICS)]
    assert summary.set_index("metric").point.to_dict() == {"pep_recall": 0.0, "pep_precision": 1.0}


def test_figure_model_selection_reuses_complete_suite_outputs(products):
    root, counts, models = products
    for benchmark in counts:
        predictions = pd.read_csv(root / "psm" / f"AlphaNovo_{benchmark}.csv")
        bootstrap_group(
            {"AlphaNovo": predictions, "Casanovo": predictions.assign(model="Casanovo")},
            root / "bootstrap/results" / benchmark / "species_a/bootstrap",
            num_replicates=32,
            seed=7,
        )
    evidence = load_bootstrap_products(root, counts, models)
    assert set(evidence.direct.model) == {"AlphaNovo"}
    assert {key[2] for key in evidence.replicates} == {"AlphaNovo"}


def test_render_entry_reads_standard_suite_products_without_sampling(tmp_path, monkeypatch, labeled_references):
    identities = [
        (benchmark, f"species_{species}", f"spectrum_{index}", backbone)
        for benchmark in ("nine_species", "nine_species_deleaked")
        for species in range(9)
        for index, backbone in enumerate(("A", "C"))
    ]
    references = pd.DataFrame(identities, columns=["dataset", "species", "source_spectrum_id", "sequence"])
    references["source_file"] = "original.raw"
    references["input_file"] = "prepared.hdf"
    references["input_entry_id"] = references["source_spectrum_id"]
    reference_entries = labeled_references(references)
    predictions = references[["dataset", "species", "input_file", "input_entry_id"]].copy()
    predictions["pred_masses"] = [[71.0], [999.0]] * 18
    predictions["score"] = [0.9, 0.5] * 18
    predictions.to_parquet(tmp_path / "predictions.parquet", index=False)
    config_score = {
        "references": reference_entries,
        "models": {"AlphaNovo": "predictions.parquet"},
        "output_root": "scored",
        "bootstrap": {"num_replicates": 32, "seed": 7, "chunk_size": 8, "resampling_unit": "backbone"},
        "curves": {
            "n_points": 10,
            "workers": 1,
            "bootstrap": {"num_replicates": 32, "seed": 7, "confidence_level": 0.95},
        },
    }
    path_score = tmp_path / "scoring.yaml"
    path_score.write_text(yaml.safe_dump(config_score))
    run(path_score)

    benchmarks = {}
    for benchmark in ("nine_species", "nine_species_deleaked"):
        directory = tmp_path / "references" / benchmark
        benchmarks[benchmark] = {"species_set": "nine", "hdf_dir": None, "mgf_dir": str(directory)}
    (tmp_path / "datasets.yaml").write_text(yaml.safe_dump({"root": ".", "cells": benchmarks}))
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"models": {"AlphaNovo": {}}}))
    config_render = tmp_path / "render.json"
    config_render.write_text(json.dumps({"scored_root": "scored", "registry_root": "."}))

    def reject_sampling(*args, **kwargs):
        pytest.fail("rendering must consume saved uncertainty and precision curves")

    monkeypatch.setattr("experiments.benchmark.bootstrap_metrics._draw_replicates", reject_sampling)
    monkeypatch.setattr("experiments.benchmark.pr_reporting.load_species_pr_curves", reject_sampling)

    def inspect_figure_inputs(catalog, evidence, counts, models, output_dir):
        direct = nine_species_composite._validate_render_inputs(catalog, evidence, counts, models)
        assert len(direct) == 36
        assert direct.point.eq(0.5).all()
        assert nine_species_composite._uncertainty_caption(catalog.curves, direct).startswith(
            "95% intervals: 32 draws, seed 7;"
        )
        assert all(len(species) == 9 for species in counts.values())
        return {"validated": {}}

    monkeypatch.setattr(nine_species_composite, "render_composites", inspect_figure_inputs)
    app = typer.Typer()
    app.command()(nine_species_composite.main)
    destination = tmp_path / "figures"
    result = CliRunner().invoke(app, ["--config", str(config_render), "--output-dir", str(destination)])
    assert result.exit_code == 0, result.output
    statistics = pd.read_csv(destination / "peptide_bar_statistics.csv")
    availability = pd.read_csv(destination / "curve_availability.csv")
    assert len(statistics) == 36
    assert statistics.num_replicates.eq(32).all()
    assert statistics.seed.eq(7).all()
    assert len(availability) == 18
    assert availability.status.eq("observed").all()
