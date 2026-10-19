import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark import nine_species_composite, pr_reporting
from experiments.benchmark.bootstrap_metrics import _summary_row
from experiments.benchmark.gallery_data import BootstrapEvidence
from experiments.benchmark.registry import DatasetCell, ModelSpec

SOURCE = nine_species_composite.SOURCE_BENCHMARK
DELEAKED = nine_species_composite.DELEAKED_BENCHMARK


@pytest.fixture
def benchmark_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ALPHANOVO_MGF_COUNT_CACHE", raising=False)
    datasets = {}
    for benchmark, count in ((SOURCE, 3), (DELEAKED, 2)):
        mgf_dir = tmp_path / "configured_inputs" / benchmark
        mgf_dir.mkdir(parents=True)
        for index in range(9):
            (mgf_dir / f"species_{index}.mgf").write_text("BEGIN IONS\nEND IONS\n" * count)
        datasets[benchmark] = DatasetCell(
            key=benchmark,
            species_set="nine_v2",
            hdf_dir=None,
            mgf_dir=mgf_dir,
            execution="derived" if benchmark == DELEAKED else "direct",
            source_cell=SOURCE if benchmark == DELEAKED else None,
        )
    monkeypatch.setattr(nine_species_composite, "load_datasets", lambda path: datasets)
    return datasets


@pytest.fixture
def models():
    applicability = {
        "SharedModel": None,
        "SourceModel": (SOURCE,),
        "DeleakedModel": (DELEAKED,),
        "InstaNovo": None,
        "PiHelixNovo": None,
    }
    return {
        name: ModelSpec(
            name=name,
            kind="competitor",
            tier=1,
            output_format="csv",
            score_sub=None,
            env=None,
            checkpoint=None,
            applicable_cells=benchmarks,
        )
        for name, benchmarks in applicability.items()
    }


@pytest.fixture
def psm_exports(tmp_path: Path, benchmark_inputs, models, monkeypatch: pytest.MonkeyPatch):
    counts = nine_species_composite._benchmark_counts()
    psm_root = tmp_path / "psm"
    psm_root.mkdir()
    for benchmark, model_names in nine_species_composite._curve_models(models).items():
        for model in model_names:
            pd.DataFrame(
                [
                    {"species": species, "is_correct": index == 0, "score": 1 / (index + 1)}
                    for species, count in counts[benchmark].items()
                    for index in range(count)
                ]
            ).to_csv(psm_root / f"{model}_{benchmark}.csv", index=False)
            (psm_root / f"{model}_{benchmark}.status.json").write_text(json.dumps({"status": "observed"}))
    monkeypatch.setattr(pr_reporting, "_psm_registry", lambda: (models, benchmark_inputs))
    monkeypatch.setattr(
        nine_species_composite,
        "PrBootstrapConfig",
        lambda: pr_reporting.PrBootstrapConfig(num_replicates=2),
    )
    return counts


def test_counts_use_both_configured_mgf_directories(benchmark_inputs):
    counts = nine_species_composite._benchmark_counts()

    assert counts == {
        SOURCE: {f"species_{index}": 3 for index in range(9)},
        DELEAKED: {f"species_{index}": 2 for index in range(9)},
    }
    assert all("configured_inputs" in dataset.mgf_dir.parts for dataset in benchmark_inputs.values())


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("missing_source_species", "expected nine species"),
        ("different_deleaked_species", "paired nine-species benchmarks disagree"),
        ("larger_deleaked_count", "retained spectra 4 exceed source spectra 3"),
    ],
)
def test_counts_reject_invalid_paired_populations(benchmark_inputs, change, error):
    if change == "missing_source_species":
        (benchmark_inputs[SOURCE].mgf_dir / "species_8.mgf").unlink()
    elif change == "different_deleaked_species":
        path = benchmark_inputs[DELEAKED].mgf_dir / "species_8.mgf"
        path.rename(path.with_name("different_species.mgf"))
    else:
        (benchmark_inputs[DELEAKED].mgf_dir / "species_8.mgf").write_text("BEGIN IONS\nEND IONS\n" * 4)

    with pytest.raises(ValueError, match=error):
        nine_species_composite._benchmark_counts()


def test_curve_models_follow_each_benchmark_applicability(models):
    selected = nine_species_composite._curve_models(models)

    assert selected == {
        SOURCE: ["SharedModel", "SourceModel"],
        DELEAKED: ["SharedModel", "DeleakedModel"],
    }
    assert {"InstaNovo", "PiHelixNovo"}.isdisjoint(set().union(*map(set, selected.values())))


@pytest.mark.parametrize("valid", [True, False])
def test_curve_catalog_requires_standard_configured_provenance(
    tmp_path: Path, psm_exports, benchmark_inputs, models, monkeypatch: pytest.MonkeyPatch, valid
):
    checked = []

    def artifact_status(root, model, benchmark, predictions):
        checked.append((model.name, benchmark.key))
        assert root == tmp_path
        assert benchmark == benchmark_inputs[benchmark.key]
        assert predictions == root / "predictions" / model.name / benchmark.key
        return valid, "changed scoring inputs"

    monkeypatch.setattr(pr_reporting, "psm_artifact_status", artifact_status)
    if not valid:
        with pytest.raises(ValueError, match="unusable PSM record: changed scoring inputs"):
            nine_species_composite._load_curve_catalog(tmp_path, psm_exports, models, n_points=4, workers=1)
        assert checked == [("SharedModel", DELEAKED)]
        return

    catalog = nine_species_composite._load_curve_catalog(tmp_path, psm_exports, models, n_points=4, workers=1)

    assert set(checked) == {
        ("SharedModel", SOURCE),
        ("SourceModel", SOURCE),
        ("SharedModel", DELEAKED),
        ("DeleakedModel", DELEAKED),
    }
    assert catalog.availability["status"].eq("observed").all()
    for benchmark, species_counts in psm_exports.items():
        for species, count in species_counts.items():
            assert set(catalog.curves[benchmark][species]) == set(
                nine_species_composite._curve_models(models)[benchmark]
            )
            assert all(curve.attrs["n_total"] == count for curve in catalog.curves[benchmark][species].values())


def test_bootstrap_evidence_uses_active_paths_for_both_benchmarks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    species = [f"species_{index}" for index in range(9)]
    supplied = []
    expected_evidence = BootstrapEvidence(pd.DataFrame(), {}, pd.DataFrame())

    def load(prefixes):
        supplied.extend(prefixes)
        return expected_evidence

    monkeypatch.setattr(nine_species_composite, "load_bootstrap_evidence", load)

    assert nine_species_composite._load_bar_evidence(tmp_path, species) is expected_evidence
    assert supplied == [
        tmp_path / "bootstrap" / "results" / "backbone" / benchmark / species_name / "bootstrap"
        for benchmark in (DELEAKED, SOURCE)
        for species_name in species
    ]


@pytest.fixture
def render_inputs():
    models = {
        name: ModelSpec(
            name=name, kind="competitor", tier=1, output_format="csv", score_sub=None, env=None, checkpoint=None
        )
        for name in ("AlphaNovo", "Casanovo")
    }
    species = [f"species_{index}" for index in range(9)]
    counts = {SOURCE: dict.fromkeys(species, 10), DELEAKED: dict.fromkeys(species, 5)}
    curves = {}
    summaries, replicates = [], {}
    for benchmark, species_counts in counts.items():
        curves[benchmark] = {}
        for name, count in species_counts.items():
            curves[benchmark][name] = {}
            for model in models:
                curve = pd.DataFrame({"recall": [0.4, 0.2], "coverage": [0.8, 0.4], "precision": [0.5, 0.5]})
                curve.attrs["n_total"] = count
                curves[benchmark][name][model] = curve
                for metric in nine_species_composite.BAR_METRICS:
                    samples = np.linspace(0.2, 0.8, 5000)
                    replicates[(benchmark, name, model, metric)] = samples
                    summaries.append(
                        _summary_row(
                            model,
                            benchmark,
                            name,
                            metric,
                            0.5,
                            0.5,
                            samples,
                            n_spectra=count,
                            n_backbones=2,
                            n_units=2,
                            num_replicates=5000,
                            seed=42,
                            resampling_unit="backbone",
                        )
                    )
    catalog = pr_reporting.PrCurveCatalog(curves, pd.DataFrame())
    evidence = BootstrapEvidence(pd.DataFrame(summaries), replicates, pd.DataFrame())
    return catalog, evidence, counts, models


def test_prepared_peptide_only_evidence_preserves_ungated_points_and_ranked_curves(render_inputs):
    catalog, evidence, counts, models = render_inputs
    evidence.direct.loc[0, "point"] = 0.95

    direct = nine_species_composite._validate_render_inputs(catalog, evidence, counts, models)

    assert len(direct) == 2 * 9 * 2 * 2
    assert set(direct.metric) == {"pep_recall", "pep_precision"}
    assert direct.loc[0, "point"] == 0.95
    assert direct.loc[0, "point"] > direct.loc[0, "ci_high"]
    assert catalog.curves[SOURCE]["species_0"]["AlphaNovo"].recall.max() == 0.4


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("n_spectra", 9, "bootstrap spectrum count disagrees"),
        ("model", "OtherModel", "missing, duplicate or unexpected endpoints"),
        ("point", 1.01, "point estimate must lie"),
        ("seed", 7, "requires seed=42"),
        ("num_replicates", 100, "requires num_replicates=5000"),
        ("resampling_unit", "spectrum", "requires resampling_unit=backbone"),
        ("estimand", "equal_species", "requires estimand=spectrum_weighted"),
        ("ci_high", 0.75, "interval status or endpoints disagree"),
    ],
)
def test_prepared_evidence_rejects_changed_population_or_statistical_contract(
    render_inputs, tmp_path: Path, field, value, message
):
    catalog, evidence, counts, models = render_inputs
    evidence.direct.loc[0, field] = value

    with pytest.raises(ValueError, match=message):
        nine_species_composite.render_composites(catalog, evidence, counts, models, tmp_path / "figures")

    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize("duplicate", [False, True])
def test_prepared_evidence_requires_every_peptide_endpoint_once(render_inputs, duplicate):
    catalog, evidence, counts, models = render_inputs
    direct = (
        pd.concat([evidence.direct, evidence.direct.iloc[:1]], ignore_index=True)
        if duplicate
        else evidence.direct.iloc[1:]
    )
    changed = BootstrapEvidence(direct, evidence.replicates, evidence.provenance)

    with pytest.raises(ValueError, match="missing, duplicate or unexpected endpoints"):
        nine_species_composite._validate_render_inputs(catalog, changed, counts, models)


def test_prepared_evidence_rejects_curve_denominator_drift(render_inputs):
    catalog, evidence, counts, models = render_inputs
    catalog.curves[DELEAKED]["species_0"]["AlphaNovo"].attrs["n_total"] = 10

    with pytest.raises(ValueError, match="curve spectrum count disagrees"):
        nine_species_composite._validate_render_inputs(catalog, evidence, counts, models)


def test_prepared_evidence_keeps_unavailable_interval_as_unavailable(render_inputs):
    catalog, evidence, counts, models = render_inputs
    key = tuple(evidence.direct.loc[0, ["dataset", "species", "model", "metric"]])
    evidence.replicates[key][:] = 0.5
    evidence.direct.loc[0, ["ci_low", "ci_high"]] = np.nan
    evidence.direct.loc[0, "interval_status"] = "degenerate"

    direct = nine_species_composite._validate_render_inputs(catalog, evidence, counts, models)

    assert direct.loc[0, ["ci_low", "ci_high"]].isna().all()
    assert direct.loc[0, "interval_status"] == "degenerate"


def test_prepared_evidence_rejects_curve_model_cohort_drift(render_inputs):
    catalog, evidence, counts, models = render_inputs
    del catalog.curves[DELEAKED]["species_0"]["Casanovo"]

    with pytest.raises(ValueError, match="curves disagree with configured model roster"):
        nine_species_composite._validate_render_inputs(catalog, evidence, counts, models)


@pytest.mark.parametrize("missing", [False, True])
def test_prepared_evidence_requires_complete_stored_replicates(render_inputs, missing):
    catalog, evidence, counts, models = render_inputs
    key = tuple(evidence.direct.loc[0, ["dataset", "species", "model", "metric"]])
    if missing:
        del evidence.replicates[key]
    else:
        evidence.replicates[key][0] = np.nan

    message = "missing stored bootstrap replicates" if missing else "interval status or endpoints disagree"
    with pytest.raises(ValueError, match=message):
        nine_species_composite._validate_render_inputs(catalog, evidence, counts, models)
