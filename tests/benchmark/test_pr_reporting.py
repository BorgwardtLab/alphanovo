import json
import os

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark import pr_reporting


def _write_manifest_metadata(root, cell: str, counts: dict[str, int]) -> None:
    path = root / "manifests" / cell / "metadata.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "retained": sum(counts.values()),
                "outputs": {species: {"retained": count} for species, count in counts.items()},
            }
        )
    )


def _write_observed_status(root, model: str, cell: str) -> None:
    path = root / "psm" / f"{model}_{cell}.status.json"
    path.write_text(json.dumps({"status": "observed", "detail": "complete"}))


def test_load_mgf_spectrum_counts_uses_normalized_species_names(tmp_path):
    (tmp_path / "Species-A.mgf").write_text("BEGIN IONS\nEND IONS\nBEGIN IONS\nEND IONS\n")
    (tmp_path / "Species-B.mgf").write_text("BEGIN IONS\nEND IONS\n")

    counts = pr_reporting.load_mgf_spectrum_counts(tmp_path)

    assert counts == {"species_a": 2, "species_b": 1}


def test_strict_cell_curves_accept_explicit_source_mgf_counts(tmp_path):
    cell = "cell"
    psm = tmp_path / "psm"
    psm.mkdir()
    _write_observed_status(tmp_path, "Model", cell)
    pd.DataFrame(
        {
            "species": ["species_a", "species_a", "species_b"],
            "is_correct": [True, False, True],
            "score": [0.9, 0.2, 0.8],
        }
    ).to_csv(psm / f"Model_{cell}.csv", index=False)

    curves = pr_reporting.load_cell_pr_curves(
        tmp_path,
        [cell],
        requirements=pr_reporting.PrCurveRequirements(
            require_complete=True,
            expected_models={cell: ["Model"]},
            expected_counts={cell: {"species_a": 2, "species_b": 1}},
        ),
    )

    assert curves[cell]["Model"].attrs["n_total"] == 3


def test_cell_curve_workers_dispatch_models_through_one_pool(tmp_path, monkeypatch):
    cell = "cell"
    psm = tmp_path / "psm"
    psm.mkdir()
    for model, offset in (("ModelA", 0.0), ("ModelB", 0.1)):
        _write_observed_status(tmp_path, model, cell)
        pd.DataFrame(
            {
                "species": ["species_a", "species_a"],
                "is_correct": [True, False],
                "score": [0.9 + offset, 0.2 + offset],
            }
        ).to_csv(psm / f"{model}_{cell}.csv", index=False)

    pool_sizes = []
    dispatched_tasks = []

    class InlinePool:
        def __init__(self, max_workers):
            pool_sizes.append(max_workers)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def map(self, function, tasks):
            batch = list(tasks)
            dispatched_tasks.extend(batch)
            return map(function, batch)

    monkeypatch.setattr(pr_reporting, "ProcessPoolExecutor", InlinePool)
    curves = pr_reporting.load_cell_pr_curves(
        tmp_path,
        [cell],
        settings=pr_reporting.PrCurveSettings(workers=2),
        requirements=pr_reporting.PrCurveRequirements(
            require_complete=True,
            expected_models={cell: ["ModelA", "ModelB"]},
            expected_counts={cell: {"species_a": 2}},
        ),
    )

    assert pool_sizes == [2]
    assert len(dispatched_tasks) == 2
    assert list(curves[cell]) == ["ModelA", "ModelB"]


def test_strict_cell_curves_validate_exact_manifest_counts(tmp_path):
    cell = "cell"
    psm = tmp_path / "psm"
    psm.mkdir()
    _write_manifest_metadata(tmp_path, cell, {"species_a": 2, "species_b": 1})
    _write_observed_status(tmp_path, "Model", cell)
    pd.DataFrame(
        {
            "species": ["species_a", "species_a", "species_b"],
            "is_correct": [True, False, True],
            "score": [0.9, 0.2, 0.8],
        }
    ).to_csv(psm / f"Model_{cell}.csv", index=False)

    curves = pr_reporting.load_cell_pr_curves(
        tmp_path,
        [cell],
        requirements=pr_reporting.PrCurveRequirements(
            require_complete=True,
            expected_models={cell: ["Model"]},
        ),
    )

    assert curves[cell]["Model"].attrs["n_total"] == 3


def test_strict_cell_curves_keep_missing_predictions_in_spectrum_denominator(tmp_path):
    cell = "cell"
    psm = tmp_path / "psm"
    psm.mkdir()
    _write_manifest_metadata(tmp_path, cell, {"species_a": 2, "species_b": 1})
    _write_observed_status(tmp_path, "Model", cell)
    pd.DataFrame(
        {
            "species": ["species_a", "species_b"],
            "is_correct": [True, False],
            "score": [0.9, 0.2],
        }
    ).to_csv(psm / f"Model_{cell}.csv", index=False)

    curves = pr_reporting.load_cell_pr_curves(
        tmp_path,
        [cell],
        requirements=pr_reporting.PrCurveRequirements(
            require_complete=True,
            expected_models={cell: ["Model"]},
        ),
    )

    curve = curves[cell]["Model"]
    assert curve.attrs["n_total"] == 3
    assert curve.attrs["n_predictions"] == 2
    assert curve["coverage"].max() == pytest.approx(2 / 3)


def test_strict_species_curves_use_per_species_spectrum_denominators(tmp_path):
    cell = "cell"
    psm = tmp_path / "psm"
    psm.mkdir()
    _write_observed_status(tmp_path, "Model", cell)
    pd.DataFrame(
        {
            "species": ["species_a", "species_a", "species_b", "species_b"],
            "is_correct": [True, False, True, False],
            "score": [0.9, 0.2, 0.8, 0.1],
        }
    ).to_csv(psm / f"Model_{cell}.csv", index=False)

    catalog = pr_reporting.load_species_pr_curves(
        tmp_path,
        {cell: ["species_a", "species_b"]},
        ["Model"],
        requirements=pr_reporting.PrCurveRequirements(
            expected_species={cell: {"species_a", "species_b"}},
            require_complete=True,
            expected_models={cell: ["Model"]},
            expected_counts={cell: {"species_a": 3, "species_b": 2}},
        ),
    )

    species_a = catalog.curves[cell]["species_a"]["Model"]
    species_b = catalog.curves[cell]["species_b"]["Model"]
    assert species_a.attrs["n_total"] == 3
    assert species_a.attrs["n_predictions"] == 2
    assert species_a["coverage"].max() == pytest.approx(2 / 3)
    assert species_b.attrs["n_total"] == 2
    assert catalog.availability["status"].eq("observed").all()


def test_strict_cell_curves_fail_when_an_expected_species_is_absent(tmp_path):
    cell = "cell"
    psm = tmp_path / "psm"
    psm.mkdir()
    _write_manifest_metadata(tmp_path, cell, {"species_a": 2, "species_b": 1})
    _write_observed_status(tmp_path, "Model", cell)
    pd.DataFrame(
        {
            "species": ["species_a"],
            "is_correct": [True],
            "score": [0.9],
        }
    ).to_csv(psm / f"Model_{cell}.csv", index=False)

    with pytest.raises(ValueError, match="PSM export is missing expected species.*species_b"):
        pr_reporting.load_cell_pr_curves(
            tmp_path,
            [cell],
            requirements=pr_reporting.PrCurveRequirements(
                require_complete=True,
                expected_models={cell: ["Model"]},
            ),
        )


def test_strict_cell_curves_fail_when_predictions_exceed_spectrum_count(tmp_path):
    cell = "cell"
    psm = tmp_path / "psm"
    psm.mkdir()
    _write_manifest_metadata(tmp_path, cell, {"species_a": 2, "species_b": 1})
    _write_observed_status(tmp_path, "Model", cell)
    pd.DataFrame(
        {
            "species": ["species_a", "species_a", "species_a", "species_b"],
            "is_correct": [True, False, True, False],
            "score": [0.9, 0.8, 0.7, 0.2],
        }
    ).to_csv(psm / f"Model_{cell}.csv", index=False)

    with pytest.raises(ValueError, match="PSM predictions exceed the spectrum denominator"):
        pr_reporting.load_cell_pr_curves(
            tmp_path,
            [cell],
            requirements=pr_reporting.PrCurveRequirements(
                require_complete=True,
                expected_models={cell: ["Model"]},
            ),
        )


def test_strict_cell_curves_fail_when_an_expected_model_is_absent(tmp_path):
    cell = "cell"
    (tmp_path / "psm").mkdir()
    _write_manifest_metadata(tmp_path, cell, {"species_a": 1})

    with pytest.raises(ValueError, match="MissingModel/cell: missing PSM export"):
        pr_reporting.load_cell_pr_curves(
            tmp_path,
            [cell],
            requirements=pr_reporting.PrCurveRequirements(
                require_complete=True,
                expected_models={cell: ["MissingModel"]},
            ),
        )


def test_load_species_pr_curves_separates_species_and_keeps_declines(tmp_path):
    psm = tmp_path / "psm"
    psm.mkdir()
    pd.DataFrame(
        {
            "species": ["species_a", "species_a", "species_a", "species_b", "species_b"],
            "is_correct": [True, False, False, True, False],
            "score": [0.9, 0.1, np.nan, 0.8, 0.2],
        }
    ).to_csv(psm / "AlphaNovo_cell.csv", index=False)

    catalog = pr_reporting.load_species_pr_curves(
        tmp_path,
        {"cell": ["species_a", "species_b"]},
        ["AlphaNovo"],
        settings=pr_reporting.PrCurveSettings(n_points=20),
    )

    curve = catalog.curves["cell"]["species_a"]["AlphaNovo"]
    assert curve["recall"].max() == pytest.approx(1 / 3)
    assert set(catalog.availability["status"]) == {"observed"}


def test_partial_export_marks_only_absent_species_missing(tmp_path):
    psm = tmp_path / "psm"
    psm.mkdir()
    pd.DataFrame({"species": ["species_a", "species_a"], "is_correct": [True, False], "score": [0.9, 0.1]}).to_csv(
        psm / "Model_cell.csv", index=False
    )

    catalog = pr_reporting.load_species_pr_curves(
        tmp_path,
        {"cell": ["species_a", "species_b"]},
        ["Model"],
    )

    assert "Model" in catalog.curves["cell"]["species_a"]
    missing = catalog.availability.query("species == 'species_b'").iloc[0]
    assert missing.status == "missing_species"


def test_each_expected_tuple_has_one_exact_availability_status(tmp_path):
    psm = tmp_path / "psm"
    psm.mkdir()
    pd.DataFrame(
        {
            "species": ["Species-A", "Species-A", "species_b", "species_b"],
            "is_correct": [True, False, True, False],
            "score": [0.9, 0.1, 0.5, 0.5],
        }
    ).to_csv(psm / "Measured_cell.csv", index=False)
    (psm / "Unsweepable_cell.status.json").write_text(
        json.dumps(
            {
                "status": "unsweepable",
                "model": "Unsweepable",
                "cell": "cell",
                "detail": "no peptide-level confidence",
            }
        )
    )

    catalog = pr_reporting.load_species_pr_curves(
        tmp_path,
        {"cell": ["species_a", "species_b"]},
        ["Measured", "Unsweepable", "Absent", "Measured"],
    )

    expected = pd.MultiIndex.from_product(
        [["cell"], ["species_a", "species_b"], ["Measured", "Unsweepable", "Absent"]],
        names=["dataset", "species", "model"],
    )
    rows = catalog.availability.set_index(["dataset", "species", "model"])
    assert rows.index.is_unique
    assert rows.index.sort_values().equals(expected.sort_values())
    assert rows.loc[("cell", "species_a", "Measured"), "status"] == "observed"
    assert rows.loc[("cell", "species_b", "Measured"), "status"] == "insufficient_variation"
    assert set(rows.xs("Unsweepable", level="model")["status"]) == {"unsweepable"}
    assert set(rows.xs("Absent", level="model")["status"]) == {"missing_export"}


def test_unobserved_model_dataset_is_not_reported_as_missing_export(tmp_path):
    catalog = pr_reporting.load_species_pr_curves(
        tmp_path,
        {"cell": ["species_a", "species_b"]},
        ["ObservedModel", "NotEvaluatedModel"],
        requirements=pr_reporting.PrCurveRequirements(evaluated_pairs={("ObservedModel", "cell")}),
    )

    rows = catalog.availability.set_index(["dataset", "species", "model"])
    assert set(rows.xs("ObservedModel", level="model")["status"]) == {"missing_export"}
    assert set(rows.xs("NotEvaluatedModel", level="model")["status"]) == {"not_evaluated"}
    assert set(rows.xs("NotEvaluatedModel", level="model")["detail"]) == {
        "model/dataset has no observed benchmark metrics"
    }


def test_infinite_native_scores_enter_species_sweep_but_nan_stays_in_denominator(tmp_path):
    psm = tmp_path / "psm"
    psm.mkdir()
    pd.DataFrame(
        {
            "species": ["species_a"] * 5,
            "is_correct": [True, True, True, False, False],
            "score": [0.9, 0.1, np.nan, np.inf, -np.inf],
        }
    ).to_csv(psm / "Model_cell.csv", index=False)

    catalog = pr_reporting.load_species_pr_curves(tmp_path, {"cell": ["species_a"]}, ["Model"])

    curve = catalog.curves["cell"]["species_a"]["Model"]
    assert curve.attrs["n_scored"] == 4
    assert curve["threshold"].min() == -np.inf
    assert curve["threshold"].max() == np.inf
    assert curve["recall"].max() == pytest.approx(2 / 5)


def test_bottom_infinite_tie_is_complete_in_curve_and_bootstrap():
    frame = pd.DataFrame({"is_correct": [True, False], "score": [-np.inf, -np.inf]})
    recall, precision, thresholds = pr_reporting.pr_curve(frame, total=3)
    assert thresholds.tolist() == [-np.inf]
    assert recall.tolist() == pytest.approx([1 / 3])
    assert precision.tolist() == pytest.approx([1 / 2])
    hits, kept = pr_reporting._bootstrap_ranked_counts(
        [(frame, 3)], np.array([-np.inf]), pr_reporting.PrBootstrapConfig(num_replicates=2000), "bottom-tie"
    )
    assert kept.mean() == pytest.approx(2, abs=0.1)
    assert hits.mean() == pytest.approx(1, abs=0.1)
    assert (kept <= 3).all()


def test_precursor_penalized_psm_ranks_below_every_mass_valid_psm(tmp_path):
    psm = tmp_path / "psm"
    psm.mkdir()
    pd.DataFrame(
        {
            "species": ["species_a"] * 3,
            "is_correct": [True, True, False],
            "score": [0.94, 0.60, -0.05],
        }
    ).to_csv(psm / "Model_cell.csv", index=False)

    catalog = pr_reporting.load_species_pr_curves(tmp_path, {"cell": ["species_a"]}, ["Model"])
    curve = catalog.curves["cell"]["species_a"]["Model"]

    # The -0.05 PSM failed the precursor-mass tolerance, so it must sweep in
    # last: every threshold at or above zero admits only mass-valid PSMs.
    assert curve["threshold"].min() == pytest.approx(-0.05)
    assert curve["threshold"].max() == pytest.approx(0.94)
    assert curve.loc[curve["threshold"] >= 0, "precision"].min() == pytest.approx(1.0)
    assert curve["precision"].iloc[0] == pytest.approx(2 / 3)


def test_load_regime_pr_curves_pools_group_species(tmp_path):
    psm = tmp_path / "psm"
    psm.mkdir()
    pd.DataFrame(
        {
            "species": ["a", "a", "b", "c", "c"],
            "is_correct": [True, False, True, True, False],
            "score": [0.9, 0.1, 0.8, 0.6, 0.2],
        }
    ).to_csv(psm / "Model_cell.csv", index=False)

    curves = pr_reporting.load_regime_pr_curves(
        tmp_path,
        "cell",
        [("non-tryptic", ["a", "b"]), ("tryptic", ["c"]), ("phospho", ["d"])],
        ["Model"],
    )

    assert set(curves) == {"non-tryptic", "tryptic", "phospho"}
    # a + b pooled: two correct of three PSMs share one recall denominator.
    assert curves["non-tryptic"]["Model"]["recall"].max() == pytest.approx(2 / 3)
    assert curves["tryptic"]["Model"]["recall"].max() == pytest.approx(1 / 2)
    # No species matches the phospho group, so it stays empty rather than erroring.
    assert curves["phospho"] == {}


def test_complete_regime_curves_use_pooled_spectrum_denominator(tmp_path):
    cell = "cell"
    psm = tmp_path / "psm"
    psm.mkdir()
    _write_observed_status(tmp_path, "Model", cell)
    pd.DataFrame(
        {
            "species": ["a", "a", "b", "b", "c", "c"],
            "is_correct": [True, False, True, False, True, False],
            "score": [0.9, 0.2, 0.8, 0.1, 0.7, 0.3],
        }
    ).to_csv(psm / f"Model_{cell}.csv", index=False)

    curves = pr_reporting.load_complete_regime_pr_curves(
        tmp_path,
        cell,
        [("Non-tryptic", ["a", "b"]), ("Tryptic", ["c"])],
        pr_reporting.PrCurveRequirements(
            expected_species={cell: {"a", "b", "c"}},
            require_complete=True,
            expected_models={cell: ["Model"]},
            expected_counts={cell: {"a": 3, "b": 2, "c": 2}},
        ),
    )

    pooled = curves["Non-tryptic"]["Model"]
    assert pooled.attrs["n_total"] == 5
    assert pooled.attrs["n_predictions"] == 4
    assert pooled["coverage"].max() == pytest.approx(4 / 5)
    assert curves["Tryptic"]["Model"].attrs["n_total"] == 2


def test_stratified_bootstrap_bands_preserve_species_mix(tmp_path):
    cell = "cell"
    psm = tmp_path / "psm"
    psm.mkdir()
    _write_observed_status(tmp_path, "Model", cell)
    pd.DataFrame(
        {
            "species": ["a"] * 4 + ["b"] * 4,
            "is_correct": [True] * 4 + [False] * 4,
            "score": [0.9] * 4 + [0.1] * 4,
        }
    ).to_csv(psm / f"Model_{cell}.csv", index=False)
    requirements = pr_reporting.PrCurveRequirements(
        expected_species={cell: {"a", "b"}},
        require_complete=True,
        expected_models={cell: ["Model"]},
        expected_counts={cell: {"a": 4, "b": 4}},
    )
    settings = pr_reporting.PrCurveSettings(
        n_points=10,
        bootstrap=pr_reporting.PrBootstrapConfig(
            num_replicates=200,
            confidence_level=0.95,
            seed=7,
        ),
    )

    curves = pr_reporting.load_complete_regime_pr_curves(
        tmp_path,
        cell,
        [("Non-tryptic", ["a", "b"])],
        requirements,
        settings=settings,
    )
    curve = curves["Non-tryptic"]["Model"]

    for x_metric in ("recall", "coverage"):
        low = curve[f"{x_metric}_precision_ci_low"]
        high = curve[f"{x_metric}_precision_ci_high"]
        assert (low <= curve["precision"]).all()
        assert (high >= curve["precision"]).all()
        assert curve[f"{x_metric}_precision_ci_support"].eq(1).all()
    assert curve.loc[curve["coverage"].eq(1), "coverage_precision_ci_low"].item() == pytest.approx(0.5)
    assert curve.attrs["bootstrap_method"] == "species-stratified spectrum bootstrap"
    assert curve.attrs["bootstrap_replicates"] == 200
    assert curve.attrs["bootstrap_confidence_level"] == pytest.approx(0.95)
    repeated = pr_reporting.load_complete_regime_pr_curves(
        tmp_path,
        cell,
        [("Non-tryptic", ["a", "b"])],
        requirements,
        settings=settings,
    )
    pd.testing.assert_frame_equal(curve, repeated["Non-tryptic"]["Model"])


def test_load_regime_pr_curves_warns_for_a_model_without_an_export(tmp_path, caplog):
    psm = tmp_path / "psm"
    psm.mkdir()
    pd.DataFrame(
        {
            "species": ["a", "a"],
            "is_correct": [True, False],
            "score": [0.9, 0.1],
        }
    ).to_csv(psm / "Present_cell.csv", index=False)

    curves = pr_reporting.load_regime_pr_curves(tmp_path, "cell", [("non-tryptic", ["a"])], ["Present", "Absent"])

    assert set(curves["non-tryptic"]) == {"Present"}
    assert "Absent/cell: no per-PSM export" in caplog.text


def test_load_regime_pr_curves_omits_a_model_missing_a_pooled_species(tmp_path, caplog):
    psm = tmp_path / "psm"
    psm.mkdir()
    pd.DataFrame(
        {
            "species": ["a", "a", "b"],
            "is_correct": [True, False, True],
            "score": [0.9, 0.1, 0.8],
        }
    ).to_csv(psm / "Complete_cell.csv", index=False)
    pd.DataFrame(
        {
            "species": ["a", "a"],
            "is_correct": [True, False],
            "score": [0.9, 0.1],
        }
    ).to_csv(psm / "Partial_cell.csv", index=False)

    curves = pr_reporting.load_regime_pr_curves(
        tmp_path, "cell", [("non-tryptic", ["a", "b"])], ["Complete", "Partial"]
    )

    # Partial covers one of the two pooled species, so its curve would carry a
    # two-thirds-smaller recall denominator than Complete's on shared axes.
    assert set(curves["non-tryptic"]) == {"Complete"}
    assert "Partial/non-tryptic: omitting incomplete PSM export (1/2 regime species)" in caplog.text


def test_load_regime_pr_curves_warns_when_scores_have_no_variation(tmp_path, caplog):
    psm = tmp_path / "psm"
    psm.mkdir()
    pd.DataFrame(
        {
            "species": ["a", "a"],
            "is_correct": [True, False],
            "score": [0.5, 0.5],
        }
    ).to_csv(psm / "Flat_cell.csv", index=False)

    curves = pr_reporting.load_regime_pr_curves(tmp_path, "cell", [("non-tryptic", ["a"])], ["Flat"])

    assert curves["non-tryptic"] == {}
    assert "Flat/non-tryptic: insufficient score variation" in caplog.text


def test_psm_cache_serves_the_same_rows_it_parsed(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHANOVO_PSM_CACHE", str(tmp_path / "cache"))
    export = tmp_path / "Model_cell.csv"
    pd.DataFrame(
        {
            "species": ["Species-A", "Species-A", None],
            "is_correct": [True, False, True],
            "score": [0.9, 0.1, 0.5],
        }
    ).to_csv(export, index=False)

    parsed = pr_reporting._read_psm(export, require_species=True)
    cached = pr_reporting._read_psm(export, require_species=True)

    assert pr_reporting._psm_cache_path(export, require_species=True).exists()
    assert list(cached.columns) == list(parsed.columns)
    # Parquet round-trips a missing species as None where the CSV parse leaves NaN. Every
    # consumer asks .notna(), so the contract is the null mask and the values, not which
    # null sentinel survived the trip.
    pd.testing.assert_frame_equal(parsed.notna(), cached.notna())
    pd.testing.assert_frame_equal(parsed.dropna(), cached.dropna())


def test_psm_cache_does_not_survive_a_rewritten_export(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHANOVO_PSM_CACHE", str(tmp_path / "cache"))
    export = tmp_path / "Model_cell.csv"
    frame = pd.DataFrame({"species": ["a"], "is_correct": [True], "score": [0.9]})
    frame.to_csv(export, index=False)
    pr_reporting._read_psm(export, require_species=True)

    # Same row count and the same columns: only a re-scored value changes, which is exactly
    # the edit a size-only cache key would miss.
    frame.assign(score=[0.2]).to_csv(export, index=False)

    assert pr_reporting._read_psm(export, require_species=True)["score"].tolist() == [0.2]


def test_psm_cache_uses_validated_content_digest_when_file_stat_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHANOVO_PSM_CACHE", str(tmp_path / "cache"))
    export = tmp_path / "Model_cell.csv"
    frame = pd.DataFrame({"species": ["a"], "is_correct": [True], "score": [0.9]})
    frame.to_csv(export, index=False)
    original_stat = export.stat()
    pr_reporting._read_psm(export, require_species=True, content_digest="old-digest")

    frame.assign(score=[0.2]).to_csv(export, index=False)
    assert export.stat().st_size == original_stat.st_size
    os.utime(export, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    rows = pr_reporting._read_psm(export, require_species=True, content_digest="new-digest")

    assert rows["score"].tolist() == [0.2]


def test_psm_cache_keeps_the_bare_and_species_column_sets_apart(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHANOVO_PSM_CACHE", str(tmp_path / "cache"))
    export = tmp_path / "Model_cell.csv"
    pd.DataFrame({"species": ["a"], "is_correct": [True], "score": [0.9]}).to_csv(export, index=False)

    with_species = pr_reporting._read_psm(export, require_species=True)
    without_species = pr_reporting._read_psm(export, require_species=False)

    assert "species" in with_species.columns
    assert "species" not in without_species.columns


def test_shared_psm_cache_keeps_equal_named_exports_apart(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHANOVO_PSM_CACHE", str(tmp_path / "cache"))
    first = tmp_path / "suite-a" / "Model_cell.csv"
    second = tmp_path / "suite-b" / "Model_cell.csv"
    first.parent.mkdir()
    second.parent.mkdir()
    pd.DataFrame({"species": ["a"], "is_correct": [True], "score": [0.1]}).to_csv(first, index=False)
    pd.DataFrame({"species": ["a"], "is_correct": [True], "score": [0.9]}).to_csv(second, index=False)
    timestamp_ns = 1_700_000_000_000_000_000
    os.utime(first, ns=(timestamp_ns, timestamp_ns))
    os.utime(second, ns=(timestamp_ns, timestamp_ns))

    first_rows = pr_reporting._read_psm(first, require_species=True)
    second_rows = pr_reporting._read_psm(second, require_species=True)

    assert first_rows["score"].tolist() == [0.1]
    assert second_rows["score"].tolist() == [0.9]
    assert pr_reporting._psm_cache_path(first, require_species=True) != pr_reporting._psm_cache_path(
        second, require_species=True
    )


def test_an_unwritable_cache_directory_still_returns_the_rows(tmp_path, monkeypatch):
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    monkeypatch.setenv("ALPHANOVO_PSM_CACHE", str(blocked))
    export = tmp_path / "Model_cell.csv"
    pd.DataFrame({"species": ["a"], "is_correct": [True], "score": [0.9]}).to_csv(export, index=False)

    assert pr_reporting._read_psm(export, require_species=True)["score"].tolist() == [0.9]


def test_band_cache_replays_the_exact_uncached_result(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCHMARK_PR_BAND_CACHE", str(tmp_path / "bands"))
    frame = pd.DataFrame(
        {
            "score": [0.9, 0.6, 0.2, 0.1],
            "is_correct": [True, False, True, False],
        }
    )
    config = pr_reporting.PrBootstrapConfig(num_replicates=20)
    uncached = pr_reporting._curve_frame(frame, n_points=4, total=6)
    assert uncached is not None
    pr_reporting._attach_precision_bands(uncached, frame, None, config, "cell/model")

    def fail_if_recomputed(*_args, **_kwargs):
        raise AssertionError("a cache hit recomputed the bootstrap")

    monkeypatch.setattr(pr_reporting, "_bootstrap_ranked_counts", fail_if_recomputed)
    cached = pr_reporting._curve_frame(frame, n_points=4, total=6)
    assert cached is not None
    pr_reporting._attach_precision_bands(cached, frame, None, config, "cell/model")

    pd.testing.assert_frame_equal(cached, uncached, check_exact=True)
    assert cached.attrs == uncached.attrs


def test_band_cache_key_tracks_the_current_implementation(monkeypatch):
    frame = pd.DataFrame({"score": [0.9, 0.1], "is_correct": [True, False]})
    strata = [(frame, 2)]
    thresholds = np.array([0.1, 0.9])
    config = pr_reporting.PrBootstrapConfig(num_replicates=2)
    current = pr_reporting._band_cache_key(strata, thresholds, config, "cell/model")

    monkeypatch.setattr(pr_reporting, "_implementation_digest", lambda: b"different source")

    assert pr_reporting._band_cache_key(strata, thresholds, config, "cell/model") != current
