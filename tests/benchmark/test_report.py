import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark import report
from experiments.benchmark.gallery_data import BootstrapEvidence
from experiments.benchmark.plotting import PR_COMPARISON_CELLS
from experiments.benchmark.pr_reporting import PrCurveCatalog
from experiments.benchmark.report import (
    HEADLINE_CELLS,
    METRICS,
    build_figure_catalog,
    build_species_race_records,
    expected_grid,
    load_quality,
    load_sequence_coverage,
    merge_expected_results,
    metric_status,
    reconcile_direct_intervals,
    species_lead_takeaway,
)
from experiments.benchmark.spectral_quality import (
    materialize_sequence_coverage,
    quality_metadata_path,
    write_quality_metadata,
)


def _grid() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": "AlphaNovo",
                "dataset": "five_deleaked",
                "variant": "deleaked",
                "species": "a",
            }
        ]
    )


def test_missing_metric_remains_nan():
    real = _grid().assign(pep_recall=np.nan)

    table = merge_expected_results(_grid(), real)

    assert pd.isna(table.loc[0, "pep_recall"])
    assert table.loc[0, "status_pep_recall"] == "missing"


def test_non_applicable_cell_discards_stale_observed_value():
    grid = _grid().assign(applicable=False)
    real = _grid().assign(pep_recall=0.9)

    table = merge_expected_results(grid, real)

    assert pd.isna(table.loc[0, "pep_recall"])
    assert table.loc[0, "status_pep_recall"] == "not_applicable"


def test_rnova_fdr_is_not_evaluated_by_policy():
    assert metric_status("RNoVA", "fdr_recall", np.nan) == "not_evaluated"


def test_rnova_stale_observed_fdr_is_rejected_by_policy():
    assert metric_status("RNoVA", "fdr_recall", 0.4) == "not_evaluated"


def test_merge_discards_stale_rnova_fdr_value():
    grid = _grid().assign(model="RNoVA")
    real = grid.assign(fdr_recall=0.4)

    table = merge_expected_results(grid, real)

    assert pd.isna(table.loc[0, "fdr_recall"])
    assert table.loc[0, "status_fdr_recall"] == "not_evaluated"


def test_policy_exclusion_is_named_explicitly_in_report_tables():
    rows = pd.DataFrame([{"status_fdr_recall": "not_evaluated"}])

    assert "Not evaluated by policy" in report._metric_status_html(rows, "fdr_recall")


def test_merge_adds_metric_statuses_without_placeholder_columns():
    table = merge_expected_results(_grid(), _grid().assign(pep_recall=0.6))

    assert set(METRICS).issubset(table.columns)
    assert {f"status_{metric}" for metric in METRICS}.issubset(table.columns)
    assert table.loc[0, "status_pep_recall"] == "observed"
    assert not any(column.startswith("ph_") for column in table.columns)
    assert "is_placeholder" not in table.columns


def test_direct_bootstrap_interval_reconciles_missing_master_metric():
    table = merge_expected_results(_grid(), _grid().assign(pep_recall=np.nan))
    direct = pd.DataFrame(
        [
            {
                "model": "AlphaNovo",
                "dataset": "five_deleaked",
                "species": "a",
                "metric": "pep_recall",
                "point": 0.115,
                "ci_low": 0.110,
                "ci_high": 0.120,
            }
        ]
    )

    reconciled = reconcile_direct_intervals(table, direct)

    assert reconciled.loc[0, "pep_recall"] == pytest.approx(0.115)
    assert reconciled.loc[0, "status_pep_recall"] == "observed"
    assert reconciled.loc[0, "status_fdr_recall"] == "missing"


def test_direct_bootstrap_interval_preserves_matching_current_master_point():
    current = 0.0646
    table = merge_expected_results(_grid(), _grid().assign(pep_recall=current))
    direct = pd.DataFrame(
        [
            {
                "model": "AlphaNovo",
                "dataset": "five_deleaked",
                "species": "a",
                "metric": "pep_recall",
                "point": 0.0645840645840645,
                "ci_low": 0.060,
                "ci_high": 0.070,
            }
        ]
    )

    reconciled = reconcile_direct_intervals(table, direct)

    assert reconciled.loc[0, "pep_recall"] == current


def test_direct_bootstrap_interval_rejects_stale_point_against_current_master():
    table = merge_expected_results(_grid(), _grid().assign(pep_recall=0.116))
    direct = pd.DataFrame(
        [
            {
                "model": "AlphaNovo",
                "dataset": "five_deleaked",
                "species": "a",
                "metric": "pep_recall",
                "point": 0.115,
                "ci_low": 0.110,
                "ci_high": 0.120,
            }
        ]
    )

    with pytest.raises(ValueError, match="stale bootstrap point.*master=0.116.*bootstrap=0.115"):
        reconcile_direct_intervals(table, direct)


def test_direct_bootstrap_interval_cannot_restore_rnova_fdr():
    grid = _grid().assign(model="RNoVA")
    table = merge_expected_results(grid, grid.assign(fdr_recall=0.4))
    direct = pd.DataFrame(
        [
            {
                "model": "RNoVA",
                "dataset": "five_deleaked",
                "species": "a",
                "metric": "fdr_recall",
                "point": 0.4,
                "ci_low": 0.3,
                "ci_high": 0.5,
            }
        ]
    )

    reconciled = reconcile_direct_intervals(table, direct)

    assert pd.isna(reconciled.loc[0, "fdr_recall"])
    assert reconciled.loc[0, "status_fdr_recall"] == "not_evaluated"


def test_exclude_bootstrap_metrics_removes_direct_and_replicate_evidence():
    direct = pd.DataFrame(
        [
            {"model": "AlphaNovo", "metric": "pep_recall"},
            {"model": "AlphaNovo", "metric": "fdr_recall"},
        ]
    )
    evidence = BootstrapEvidence(
        direct=direct,
        replicates={
            ("cell", "species", "AlphaNovo", "pep_recall"): np.array([0.4]),
            ("cell", "species", "AlphaNovo", "fdr_recall"): np.array([0.2]),
        },
        provenance=pd.DataFrame([{"dataset": "cell"}]),
    )

    filtered = report._exclude_bootstrap_metrics(evidence, ["fdr_recall"])

    assert filtered.direct["metric"].tolist() == ["pep_recall"]
    assert list(filtered.replicates) == [("cell", "species", "AlphaNovo", "pep_recall")]
    pd.testing.assert_frame_equal(filtered.provenance, evidence.provenance)
    with pytest.raises(ValueError, match="unknown excluded bootstrap metrics"):
        report._exclude_bootstrap_metrics(evidence, ["not_a_metric"])


def test_bootstrap_evidence_filter_drops_only_rnova_fdr():
    evidence = BootstrapEvidence(
        direct=pd.DataFrame(
            [
                {"model": "RNoVA", "metric": "pep_recall"},
                {"model": "RNoVA", "metric": "fdr_recall"},
                {"model": "Casanovo", "metric": "fdr_recall"},
            ]
        ),
        replicates={
            ("cell", "species", "RNoVA", "pep_recall"): np.array([0.4]),
            ("cell", "species", "RNoVA", "fdr_recall"): np.array([0.2]),
            ("cell", "species", "Casanovo", "fdr_recall"): np.array([0.3]),
        },
        provenance=pd.DataFrame(),
    )

    filtered = report._exclude_bootstrap_metrics(evidence, [])

    assert filtered.direct[["model", "metric"]].to_dict("records") == [
        {"model": "RNoVA", "metric": "pep_recall"},
        {"model": "Casanovo", "metric": "fdr_recall"},
    ]
    assert list(filtered.replicates) == [
        ("cell", "species", "RNoVA", "pep_recall"),
        ("cell", "species", "Casanovo", "fdr_recall"),
    ]


def test_expected_grid_reconstructs_observed_and_missing_species(tmp_path):
    pd.DataFrame([{"model": "AlphaNovo", "dataset": "cell", "species": "Species_A", "metric": "metric"}]).to_csv(
        tmp_path / "master_table.csv", index=False
    )
    pd.DataFrame([{"model": "AlphaNovo", "cell": "cell", "expected": 2, "missing_species": "Species_B"}]).to_csv(
        tmp_path / "coverage.csv", index=False
    )
    cells = {
        "cell": SimpleNamespace(
            key="cell",
            variant="deleaked",
            mgf_dir=tmp_path / "unavailable-mgf-directory",
        )
    }

    grid = expected_grid(["AlphaNovo", "Casanovo"], cells, tmp_path)

    assert set(grid["species"]) == {"species_a", "species_b"}
    assert len(grid) == 4


def test_expected_grid_rejects_incomplete_fallback_reconstruction(tmp_path):
    pd.DataFrame([{"model": "AlphaNovo", "dataset": "cell", "species": "Species_A", "metric": "metric"}]).to_csv(
        tmp_path / "master_table.csv", index=False
    )
    pd.DataFrame([{"model": "AlphaNovo", "cell": "cell", "expected": 2, "missing_species": np.nan}]).to_csv(
        tmp_path / "coverage.csv", index=False
    )
    cells = {
        "cell": SimpleNamespace(
            key="cell",
            variant="deleaked",
            mgf_dir=tmp_path / "unavailable-mgf-directory",
        )
    }

    with pytest.raises(ValueError, match="expected 2 species but reconstructed 1"):
        expected_grid(["AlphaNovo"], cells, tmp_path)


def test_expected_grid_reconciles_reachable_partial_mgf_directory(tmp_path):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Species_A.mgf").write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    pd.DataFrame([{"model": "AlphaNovo", "dataset": "cell", "species": "Species_A", "metric": "metric"}]).to_csv(
        tmp_path / "master_table.csv", index=False
    )
    pd.DataFrame([{"model": "AlphaNovo", "cell": "cell", "expected": 2, "missing_species": "Species_B"}]).to_csv(
        tmp_path / "coverage.csv", index=False
    )
    cells = {"cell": SimpleNamespace(key="cell", variant="deleaked", mgf_dir=mgf_dir)}

    grid = expected_grid(["AlphaNovo"], cells, tmp_path)

    assert set(grid["species"]) == {"species_a", "species_b"}


def test_species_lead_takeaway_is_derived_from_per_species_results():
    rows = []
    for index, species in enumerate(("a", "b", "c", "d", "e")):
        rows.extend(
            [
                {
                    "model": "AlphaNovo",
                    "dataset": "five_deleaked",
                    "species": species,
                    "pep_recall": 0.8 if index < 4 else 0.6,
                    "status_pep_recall": "observed",
                },
                {
                    "model": "RefineNovo",
                    "dataset": "five_deleaked",
                    "species": species,
                    "pep_recall": 0.7,
                    "status_pep_recall": "observed",
                },
            ]
        )

    takeaway = species_lead_takeaway(pd.DataFrame(rows), "five_deleaked", "pep_recall")

    assert takeaway == (
        "AlphaNovo has the highest peptide recall in 4 of 5 species; RefineNovo leads the remaining comparison."
    )


def test_load_quality_requires_matching_source_metadata(tmp_path):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Species_A.mgf").write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    quality_path = tmp_path / "spectral_quality_five_deleaked.csv"
    pd.DataFrame(
        [
            {
                "species": "Species_A",
                "cleavage_coverage": 0.8,
                "frac_tryptic": 1.0,
                "frac_phospho": 0.0,
            }
        ]
    ).to_csv(quality_path, index=False)
    write_quality_metadata(
        quality_path,
        mgf_dir,
        cell="five_deleaked",
        sample=10,
        tol=0.05,
        seed=0,
        max_read=100,
    )

    quality = load_quality(tmp_path, "five_deleaked", expected_mgf_dir=mgf_dir)

    assert quality is not None
    assert quality.attrs["source_path"] == quality_path
    quality_metadata_path(quality_path).unlink()
    assert load_quality(tmp_path, "five_deleaked", expected_mgf_dir=mgf_dir) is None


def test_load_sequence_coverage_requires_validated_full_distribution(tmp_path):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Species_A.mgf").write_text(
        "BEGIN IONS\nCHARGE=2+\nSEQ=PEPTIDER\n10.0 1.0\nEND IONS\n",
        encoding="utf-8",
    )
    artifact = tmp_path / "sequence_coverage_five_deleaked.csv"
    materialize_sequence_coverage(mgf_dir, artifact, cell="five_deleaked", tol=0.05)

    coverage = load_sequence_coverage(tmp_path, "five_deleaked", expected_mgf_dir=mgf_dir)

    assert coverage is not None
    assert coverage.attrs["source_path"] == artifact
    assert coverage.attrs["metadata"]["counts"] == {"total": 1, "scorable": 1, "skipped": 0}

    artifact.write_text(artifact.read_text(encoding="utf-8") + "corrupt,row\n", encoding="utf-8")
    assert load_sequence_coverage(tmp_path, "five_deleaked", expected_mgf_dir=mgf_dir) is None


def test_figure_catalog_keeps_violin_main_and_mean_supplement_without_fallback(tmp_path, monkeypatch):
    from experiments.benchmark import publication_figures, report

    table = pd.DataFrame(
        [
            {
                "model": "AlphaNovo",
                "dataset": "five_deleaked",
                "variant": "deleaked",
                "species": "species_a",
                **dict.fromkeys(METRICS, 0.5),
                **{f"status_{metric}": "observed" for metric in METRICS},
            }
        ]
    )
    coverage = pd.DataFrame(
        {
            "species": ["species_a"],
            "sequence_coverage": [0.5],
            "is_tryptic": [True],
            "is_phospho": [False],
        }
    )
    coverage.attrs.update(
        source_path=tmp_path / "sequence_coverage_five_deleaked.csv",
        metadata={
            "counts": {"total": 1, "scorable": 1, "skipped": 0},
            "files": [
                {
                    "name": "Species_A.mgf",
                    "counts": {"total": 1, "scorable": 1, "skipped": 0},
                }
            ],
            "tolerance_da": 0.05,
        },
    )
    quality = pd.DataFrame(
        {
            "species": ["species_a"],
            "cleavage_coverage": [0.5],
            "frac_tryptic": [1.0],
            "frac_phospho": [0.0],
        }
    )
    quality.attrs.update(
        source_path=tmp_path / "spectral_quality_five_deleaked.csv",
        metadata={"parameters": {"sample": 3000, "tol": 0.05, "seed": 0}},
    )
    monkeypatch.setattr(report, "build_species_race_records", lambda *_: [])
    monkeypatch.setattr(
        report,
        "load_datasets",
        lambda *_: {
            **{cell: SimpleNamespace(mgf_dir=tmp_path) for cell in PR_COMPARISON_CELLS},
            "five_deleaked": SimpleNamespace(mgf_dir=tmp_path),
        },
    )
    monkeypatch.setattr(report, "load_sequence_coverage", lambda *_args, **_kwargs: coverage)
    monkeypatch.setattr(report, "load_quality", lambda *_args, **_kwargs: quality)
    loaded_settings = []

    def load_cell_curves(*_args, **kwargs):
        loaded_settings.append(kwargs["settings"])
        return {"five_leaked": {"AlphaNovo": object()}}

    monkeypatch.setattr(report, "load_cell_pr_curves", load_cell_curves)
    monkeypatch.setattr(report, "load_mgf_spectrum_counts", lambda *_: {"species_a": 1})
    stack_builders = {"plot_precision_coverage_panel", "plot_precision_recall_panel"}
    for name in (
        "plot_availability_matrix",
        "plot_benchmark_landscape",
        "plot_challenging_generalization",
        "plot_challenging_generalization_means",
        "plot_precision_coverage_panel",
        "plot_precision_recall_panel",
    ):
        figure = [object()] if name in stack_builders else object()
        monkeypatch.setattr(publication_figures, name, lambda *_args, _figure=figure, **_kwargs: _figure)
    monkeypatch.setattr(
        report,
        "_export_record",
        lambda _figure, _out, **kwargs: SimpleNamespace(slug=kwargs["slug"], section=kwargs["section"]),
    )
    monkeypatch.setattr(
        report,
        "_run_panel_tasks",
        lambda tasks, _workers: [record for task in tasks for record in report._panel_export_task(task)[0]],
    )

    records = build_figure_catalog(table, tmp_path, tmp_path / "figures", workers=3)
    assert loaded_settings == [report.PrCurveSettings(n_points=400, bootstrap=report.PrBootstrapConfig(), workers=3)]

    assert any(record.slug == "benchmark-landscape" and record.section == "main" for record in records)
    assert any(record.slug == "challenging-generalization" and record.section == "main" for record in records)
    assert any(
        record.slug == "challenging-generalization-means" and record.section == "supplement" for record in records
    )
    assert {record.slug for record in records if record.slug in {"precision-coverage", "precision-recall"}} == {
        "precision-coverage",
        "precision-recall",
    }
    assert all(
        record.section == "main" for record in records if record.slug in {"precision-coverage", "precision-recall"}
    )

    monkeypatch.setattr(report, "load_sequence_coverage", lambda *_args, **_kwargs: None)
    records_without_distribution = build_figure_catalog(table, tmp_path, tmp_path / "figures-no-distribution")
    assert not any(record.slug == "challenging-generalization" for record in records_without_distribution)
    assert any(record.slug == "challenging-generalization-means" for record in records_without_distribution)


def test_species_race_catalog_contains_every_metric_and_headline_dataset(tmp_path):
    rows = []
    for cell in HEADLINE_CELLS:
        for model in ("AlphaNovo", "Casanovo", "RNoVA"):
            for species_index, species in enumerate(("a", "b")):
                row = {
                    "model": model,
                    "dataset": cell,
                    "variant": "balanced" if cell == "nine_species" else "deleaked",
                    "species": species,
                }
                for metric in METRICS:
                    unavailable = model == "RNoVA" and metric == "fdr_recall"
                    row[metric] = np.nan if unavailable else 0.5 + 0.02 * species_index
                    row[f"status_{metric}"] = "not_evaluated" if unavailable else "observed"
                rows.append(row)

    table = pd.DataFrame(rows)
    report._publish_panel_shared(table, None, None)
    records = build_species_race_records(table, tmp_path)

    expected = {
        f"race-{metric.replace('_', '-')}-{cell.replace('_', '-')}" for metric in METRICS for cell in HEADLINE_CELLS
    }
    assert {record.slug for record in records} == expected
    assert len(records) == len(METRICS) * len(HEADLINE_CELLS)
    assert {record.section for record in records} == {"race"}
    assert "benchmark-landscape" not in {record.slug for record in records}


def test_species_race_stack_export_numbers_paths_and_preserves_record_metadata(tmp_path, monkeypatch):
    figures = [object(), object(), object()]

    def export_record(_figure, output_dir, **fields):
        filename = fields["filename"]
        return SimpleNamespace(
            **fields,
            paths={"pdf": output_dir / f"{filename}.pdf", "png": output_dir / f"{filename}.png"},
        )

    monkeypatch.setattr(report, "_export_record", export_record)
    task = (
        lambda: figures,
        (),
        tmp_path,
        {
            "filename": "ptm_holdout_race_pep_recall",
            "slug": "race-pep-recall-ptm-holdout",
            "title": "PTM holdout peptide recall race",
            "section": "race",
            "dataset": "ptm_holdout",
            "species": None,
            "metric": "pep_recall",
            "variant": "race",
        },
    )

    records, _ = report._panel_export_task(task)

    assert [record.filename for record in records] == [
        "ptm_holdout_race_pep_recall_stack1",
        "ptm_holdout_race_pep_recall_stack2",
        "ptm_holdout_race_pep_recall_stack3",
    ]
    assert [record.slug for record in records] == [
        "race-pep-recall-ptm-holdout-stack1",
        "race-pep-recall-ptm-holdout-stack2",
        "race-pep-recall-ptm-holdout-stack3",
    ]
    assert all(record.dataset == "ptm_holdout" and record.metric == "pep_recall" for record in records)
    assert [record.paths["pdf"].name for record in records] == [f"{record.filename}.pdf" for record in records]


@pytest.fixture
def gallery_inputs() -> SimpleNamespace:
    dataset_species = {
        "cell_a": ["species_a", "species_b"],
        "cell_b": ["species_c"],
    }
    rows = []
    direct_rows = []
    for dataset, species_names in dataset_species.items():
        for species in species_names:
            row = {
                "model": "AlphaNovo",
                "dataset": dataset,
                "variant": "deleaked",
                "species": species,
            }
            for metric in METRICS:
                row[metric] = 0.5
                row[f"status_{metric}"] = "observed"
                direct_rows.append(
                    {
                        "dataset": dataset,
                        "species": species,
                        "model": "AlphaNovo",
                        "metric": metric,
                        "point": 0.5,
                        "bootstrap_mean": 0.5,
                        "bootstrap_std": 0.01,
                        "ci_low": 0.48,
                        "ci_high": 0.52,
                        "n_spectra": 10,
                        "num_replicates": 20,
                        "seed": 7,
                    }
                )
            rows.append(row)
    direct = pd.DataFrame(direct_rows)
    return SimpleNamespace(
        table=pd.DataFrame(rows),
        root=Path("/synthetic/benchmark"),
        evidence=BootstrapEvidence(direct=direct, replicates={}, provenance=pd.DataFrame()),
        aggregates=pd.DataFrame(
            [
                {
                    "dataset": dataset,
                    "model": "AlphaNovo",
                    "metric": metric,
                    "point": 0.5,
                    "ci_low": 0.48,
                    "ci_high": 0.52,
                    "n_observed": len(species_names),
                    "n_expected": len(species_names),
                }
                for dataset, species_names in dataset_species.items()
                for metric in METRICS
            ]
        ),
        dataset_species=dataset_species,
    )


GALLERY_VARIANTS = {
    "race",
    "model-bars",
    "bar-legend",
}


def _stub_catalog_exports(monkeypatch, tmp_path):
    from experiments.benchmark import gallery_figures, publication_figures, report

    monkeypatch.setattr(
        report,
        "_export_record",
        lambda _figure, _out, **kwargs: SimpleNamespace(**kwargs),
    )
    # Builders that split a tall figure hand back a list of stacks.
    stack_builders = {
        "plot_precision_coverage_panel",
        "plot_precision_recall_panel",
        "plot_five_species_summary",
    }
    monkeypatch.setattr(
        report,
        "load_datasets",
        lambda *_: {
            **{cell: SimpleNamespace(mgf_dir=tmp_path) for cell in PR_COMPARISON_CELLS},
            "five_deleaked": SimpleNamespace(mgf_dir=tmp_path),
        },
    )
    monkeypatch.setattr(report, "load_sequence_coverage", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(report, "load_quality", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(report, "load_cell_pr_curves", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(report, "load_mgf_spectrum_counts", lambda *_: {"species_a": 1})
    for module, names in (
        (
            publication_figures,
            (
                "plot_availability_matrix",
                "plot_benchmark_landscape",
                "plot_challenging_generalization",
                "plot_challenging_generalization_means",
                "plot_precision_coverage_panel",
                "plot_precision_recall_panel",
                "plot_species_race",
            ),
        ),
        (
            gallery_figures,
            (
                "plot_bar_legend",
                "plot_model_bars",
            ),
        ),
    ):
        for name in names:
            figure = [object()] if name in stack_builders else object()
            monkeypatch.setattr(module, name, lambda *_args, _figure=figure, **_kwargs: _figure)


def test_gallery_catalog_covers_every_cell_metric_and_species(monkeypatch, gallery_inputs, tmp_path):
    from experiments.benchmark import report

    _stub_catalog_exports(monkeypatch, tmp_path)

    records = report.build_figure_catalog(
        gallery_inputs.table,
        gallery_inputs.root,
        tmp_path,
        bootstrap_evidence=gallery_inputs.evidence,
        aggregate_intervals=gallery_inputs.aggregates,
        dataset_species=gallery_inputs.dataset_species,
    )

    expected_keys = set()
    for cell, species_names in gallery_inputs.dataset_species.items():
        expected_keys.add(("bar-legend", cell, None, None))
        for metric in report.METRICS:
            expected_keys.add(("race", cell, None, metric))
            for species in species_names:
                expected_keys.add(("model-bars", cell, species, metric))

    gallery_keys = {
        (record.variant, record.dataset, record.species, record.metric)
        for record in records
        if record.variant in GALLERY_VARIANTS
    }
    assert gallery_keys == expected_keys
    assert all(record.variant != "legacy" for record in records)
    gallery_records = [record for record in records if record.variant in GALLERY_VARIANTS]
    assert [record.dataset for record in gallery_records] == sorted(
        (record.dataset for record in gallery_records),
        key=lambda dataset: tuple(gallery_inputs.dataset_species).index(dataset),
    )
    assert [(record.dataset, record.metric) for record in gallery_records if record.variant == "race"] == [
        (dataset, metric) for dataset in gallery_inputs.dataset_species for metric in METRICS
    ]
    assert [
        (record.dataset, record.species, record.metric) for record in gallery_records if record.variant == "model-bars"
    ] == [
        (dataset, species, metric)
        for dataset, species_names in gallery_inputs.dataset_species.items()
        for species in species_names
        for metric in METRICS
    ]

    assert {
        "benchmark-landscape",
        "result-availability",
        "fdr-result-availability",
    }.issubset({record.slug for record in records})


def test_gallery_catalog_filenames_encode_hierarchy(monkeypatch, gallery_inputs, tmp_path):
    from experiments.benchmark import report

    _stub_catalog_exports(monkeypatch, tmp_path)

    records = report.build_figure_catalog(
        gallery_inputs.table,
        gallery_inputs.root,
        tmp_path,
        bootstrap_evidence=gallery_inputs.evidence,
        aggregate_intervals=gallery_inputs.aggregates,
        dataset_species=gallery_inputs.dataset_species,
    )

    gallery_records = [record for record in records if record.variant in GALLERY_VARIANTS]
    # Names lead with the dataset, then what the panel shows, so a directory listing groups by cell
    # and sorts into legend / bars / race rather than interleaving every cell under one `gallery_`.
    expected_filenames = set()
    for dataset, species_names in gallery_inputs.dataset_species.items():
        expected_filenames.add(f"{dataset}_bars_legend")
        for metric in METRICS:
            expected_filenames.add(f"{dataset}_race_{metric}")
            for species in species_names:
                expected_filenames.add(f"{dataset}_bars_{species}_{metric}")

    assert {record.filename for record in gallery_records} == expected_filenames
    for record in gallery_records:
        assert record.dataset in record.filename
        if record.species is not None:
            assert record.species in record.filename
        if record.metric is not None:
            assert record.metric in record.filename


def test_discover_bootstrap_prefixes_requires_exact_configured_coverage(tmp_path):
    expected = {
        "cell_b": ["species_c"],
        "cell_a": ["species_b", "species_a"],
    }
    for dataset, species_names in expected.items():
        for species in species_names:
            prefix = tmp_path / dataset / species / "bootstrap"
            prefix.parent.mkdir(parents=True)
            prefix.with_suffix(".json").touch()

    prefixes = report.discover_bootstrap_prefixes(tmp_path, expected)

    assert prefixes == [
        tmp_path / "cell_a" / "species_a" / "bootstrap",
        tmp_path / "cell_a" / "species_b" / "bootstrap",
        tmp_path / "cell_b" / "species_c" / "bootstrap",
    ]

    (tmp_path / "cell_b" / "species_c" / "bootstrap.json").unlink()
    with pytest.raises(ValueError, match="missing=.*cell_b/species_c"):
        report.discover_bootstrap_prefixes(tmp_path, expected)


def test_discover_bootstrap_prefixes_rejects_unconfigured_groups(tmp_path):
    expected_prefix = tmp_path / "cell_a" / "species_a" / "bootstrap"
    expected_prefix.parent.mkdir(parents=True)
    expected_prefix.with_suffix(".json").touch()
    extra_prefix = tmp_path / "cell_b" / "species_b" / "bootstrap"
    extra_prefix.parent.mkdir(parents=True)
    extra_prefix.with_suffix(".json").touch()

    with pytest.raises(ValueError, match="unexpected=.*cell_b/species_b"):
        report.discover_bootstrap_prefixes(tmp_path, {"cell_a": ["species_a"]})


def _pooled_regime_bundle(regime_root: Path, dataset: str, directory: str, regime_key: str) -> None:
    """Write one pooled bundle whose ``species`` field carries ``regime_key``."""
    prefix = regime_root / dataset / directory / "bootstrap"
    prefix.parent.mkdir(parents=True)
    replicates = np.array([0.30, 0.31, 0.32])
    npz_path = prefix.with_suffix(".npz")
    np.savez_compressed(npz_path, AlphaNovo__pep_recall=replicates)
    csv_path = prefix.with_suffix(".csv")
    pd.DataFrame(
        [
            {
                "model": "AlphaNovo",
                "dataset": dataset,
                "species": regime_key,
                "metric": "pep_recall",
                "point": 0.31,
                "bootstrap_mean": float(replicates.mean()),
                "bootstrap_std": float(replicates.std()),
                "ci_low": 0.30,
                "ci_high": 0.32,
                "num_replicates": len(replicates),
                "n_spectra": 20,
                "seed": 42,
            }
        ]
    ).to_csv(csv_path, index=False)
    prefix.with_suffix(".json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "species": regime_key,
                "num_replicates": len(replicates),
                "seed": 42,
                "n_spectra": 20,
                "replicate_keys": ["AlphaNovo__pep_recall"],
                "summary_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                "replicates_npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
            }
        )
    )


def test_load_pooled_regime_evidence_keys_summaries_by_the_requested_regime(tmp_path):
    _pooled_regime_bundle(tmp_path, "five_deleaked", "non_tryptic", "non_tryptic")

    direct = report.load_pooled_regime_evidence(tmp_path, "five_deleaked", ["non_tryptic"])

    assert set(direct["species"]) == {"non_tryptic"}


def test_load_pooled_regime_evidence_rejects_a_bundle_built_under_another_regime_key(tmp_path):
    # bootstrap_pooled_group writes its free-form --regime string into the
    # bundle, so a differently spelled key would silently match no column.
    _pooled_regime_bundle(tmp_path, "five_deleaked", "non_tryptic", "Non-tryptic")

    with pytest.raises(ValueError, match=r"\['Non-tryptic'\].*\['non_tryptic'\]"):
        report.load_pooled_regime_evidence(tmp_path, "five_deleaked", ["non_tryptic"])


def test_main_loads_bootstrap_evidence_once_and_forwards_validated_inputs(monkeypatch, tmp_path):

    table = pd.DataFrame(
        [
            {
                "model": "AlphaNovo",
                "dataset": "cell",
                "species": "species_a",
                "status_pep_recall": "observed",
            }
        ]
    )
    evidence = BootstrapEvidence(direct=pd.DataFrame(), replicates={}, provenance=pd.DataFrame())
    aggregates = pd.DataFrame({"dataset": ["cell"], "metric": ["pep_recall"]})
    pr_catalog = PrCurveCatalog(curves={"cell": {"species_a": {}}}, availability=pd.DataFrame())
    load_calls = []
    pr_calls = []
    catalog_inputs = {}
    render_inputs = {}

    monkeypatch.setattr(report, "bench_root", lambda _runtag: tmp_path)
    monkeypatch.setattr(report, "build_table", lambda _root: table)
    monkeypatch.setattr(
        report,
        "load_bootstrap_evidence",
        lambda prefixes: load_calls.append(prefixes) or evidence,
    )
    monkeypatch.setattr(report, "load_datasets", lambda _path: {"cell": object()})
    monkeypatch.setattr(report, "aggregate_dataset_intervals", lambda *_args: aggregates)
    monkeypatch.setattr(report, "load_models", lambda _path: {"AlphaNovo": object()})
    monkeypatch.setattr(
        report,
        "load_species_pr_curves",
        lambda *args, **kwargs: pr_calls.append((args, kwargs)) or pr_catalog,
    )
    monkeypatch.setattr(
        report,
        "build_figure_catalog",
        lambda *_args, **kwargs: catalog_inputs.update(kwargs) or [],
    )
    monkeypatch.setattr(
        report,
        "render_html",
        lambda *_args, **kwargs: render_inputs.update(kwargs) or "<html></html>",
    )

    prefixes = [tmp_path / "cell_species_a"]
    report.main(bootstrap_summary=prefixes, out=tmp_path / "report.html")

    assert load_calls == [prefixes]
    assert set(pr_calls[0][1]) == {"requirements", "settings"}
    assert pr_calls[0][1]["requirements"].evaluated_pairs == {("AlphaNovo", "cell")}
    assert pr_calls[0][1]["settings"] == report._PR_CURVE_SETTINGS
    # Explicit prefixes carry no pooled-regime root, so pooled evidence is deferred to the catalog,
    # which demands it only when the five-species digest profile is present.
    assert catalog_inputs == {
        "bootstrap_evidence": evidence,
        "aggregate_intervals": aggregates,
        "dataset_species": {"cell": ["species_a"]},
        "pooled_evidence": None,
    }
    assert render_inputs == {
        "direct_intervals": evidence.direct,
        "aggregate_intervals": aggregates,
        "pr_availability": pr_catalog.availability,
        "dataset_species": {"cell": ["species_a"]},
        "bootstrap_summary_path": None,
        "bootstrap_prefixes": prefixes,
        "report_path": tmp_path / "report.html",
    }


@pytest.fixture
def report_inputs(tmp_path) -> SimpleNamespace:
    table_rows = []
    for model in ("AlphaNovo", "Model <unsafe>"):
        for species in ("species_a", "species_b", "species_c"):
            row = {
                "model": model,
                "dataset": "cell",
                "variant": "deleaked",
                "species": species,
            }
            for metric in METRICS:
                row[metric] = 0.4 if model == "AlphaNovo" else np.nan
                row[f"status_{metric}"] = "observed" if model == "AlphaNovo" else "missing"
            table_rows.append(row)

    direct = pd.DataFrame(
        [
            {
                "dataset": "cell",
                "species": "species_a",
                "model": "AlphaNovo",
                "metric": metric,
                "point": 0.410,
                "bootstrap_mean": 0.411,
                "bootstrap_std": 0.010,
                "ci_low": 0.360,
                "ci_high": 0.460,
                "n_spectra": 10,
                "num_replicates": 20,
                "seed": 7,
            }
            for metric in METRICS
        ]
    )
    aggregates = pd.DataFrame(
        [
            {
                "dataset": "cell",
                "model": "AlphaNovo",
                "metric": metric,
                "point": 0.400,
                "bootstrap_mean": 0.401,
                "bootstrap_std": 0.012,
                "ci_low": 0.350,
                "ci_high": 0.450,
                "num_replicates": 20,
                "seed": 7,
                "n_observed": 2,
                "n_expected": 3,
                "coverage_status": "partial",
            }
            for metric in METRICS
        ]
    )
    pr_availability = pd.DataFrame(
        [
            {
                "dataset": "cell",
                "species": "species_a",
                "model": "AlphaNovo",
                "status": "observed",
                "detail": "curve exported",
            },
            {
                "dataset": "cell",
                "species": "species_b",
                "model": "AlphaNovo",
                "status": "unsweepable",
                "detail": "no comparable confidence score",
            },
            {
                "dataset": "cell",
                "species": "species_a",
                "model": "Model <unsafe>",
                "status": "missing_export",
                "detail": "per-PSM export is absent",
            },
            {
                "dataset": "cell",
                "species": "species_b",
                "model": "Model <unsafe>",
                "status": "not_evaluated",
                "detail": "model/dataset has no observed benchmark metrics",
            },
        ]
    )

    paths = {}
    for suffix in ("pdf", "png"):
        path = tmp_path / f"dataset_figure.{suffix}"
        path.write_bytes(b"figure")
        paths[suffix] = path
    figures = [
        report.FigureRecord(
            slug="dataset-figure",
            title="Dataset <unsafe> figure",
            question="Dataset question",
            takeaway="Dataset result",
            interpretation="Dataset interpretation",
            caveat="Dataset caveat",
            alt="Dataset <unsafe> alt",
            paths=paths,
            section="main",
            dataset="cell",
            variant="model-bars",
        ),
        report.FigureRecord(
            slug="species-figure",
            title="Species figure",
            question="Species question",
            takeaway="Species result",
            interpretation="Species interpretation",
            caveat="Species caveat",
            alt="Species alt",
            paths=paths,
            section="race",
            dataset="cell",
            species="species_a",
            variant="model-bars",
        ),
        report.FigureRecord(
            slug="legacy-figure",
            title="Legacy figure",
            question="Legacy question",
            takeaway="Legacy result",
            interpretation="Legacy interpretation",
            caveat="Legacy caveat",
            alt="Legacy alt",
            paths=paths,
            section="supplement",
            variant="legacy",
        ),
    ]
    return SimpleNamespace(
        table=pd.DataFrame(table_rows),
        root=tmp_path / "benchmark <root>",
        figures=figures,
        direct=direct,
        aggregates=aggregates,
        pr_availability=pr_availability,
        summary_path=tmp_path / "bootstrap summary.csv",
        bundle_prefixes=[tmp_path / "bundles" / f"group_{index:02d}" for index in range(46)],
        output=tmp_path / "report.html",
    )


def _render_report(report_inputs) -> str:
    return report.render_html(
        report_inputs.table,
        "20260628<script>",
        report_inputs.root,
        report_inputs.figures,
        direct_intervals=report_inputs.direct,
        aggregate_intervals=report_inputs.aggregates,
        pr_availability=report_inputs.pr_availability,
        dataset_species={"cell": ["species_a", "species_b", "species_c"]},
        bootstrap_summary_path=report_inputs.summary_path,
        bootstrap_prefixes=report_inputs.bundle_prefixes,
        report_path=report_inputs.output,
    )


def test_render_html_nests_datasets_and_species(report_inputs):
    page = _render_report(report_inputs)

    assert 'id="dataset-cell"' in page
    assert 'id="dataset-cell-species-species-a"' in page
    assert page.index('id="dataset-cell"') < page.index('id="dataset-cell-species-species-a"')
    assert "0.400 [0.350, 0.450]" in page
    assert "2/3 partial" in page
    assert 'loading="lazy"' in page


def test_dataset_and_species_tables_render_all_direct_intervals(report_inputs):
    page = _render_report(report_inputs)

    assert "0.410 [0.360, 0.460]" in page
    for label in report.METRIC_LABELS.values():
        assert label in page
    assert "No result" in page


def test_report_renderers_exclude_stale_rnova_fdr_intervals_but_keep_other_models(tmp_path):
    table = pd.DataFrame(
        [
            {
                "model": "RNoVA",
                "dataset": "cell",
                "species": "species_a",
                "fdr_recall": np.nan,
                "status_fdr_recall": "not_evaluated",
            },
            {
                "model": "Casanovo",
                "dataset": "cell",
                "species": "species_a",
                "fdr_recall": 0.7,
                "status_fdr_recall": "observed",
            },
        ]
    )
    intervals = pd.DataFrame(
        [
            {
                "dataset": "cell",
                "species": "species_a",
                "model": model,
                "metric": "fdr_recall",
                "point": point,
                "bootstrap_mean": point,
                "bootstrap_std": 0.02,
                "ci_low": point - 0.1,
                "ci_high": point + 0.1,
                "n_spectra": 10,
                "n_observed": 1,
                "n_expected": 1,
                "num_replicates": 20,
                "seed": 7,
            }
            for model, point in (("RNoVA", 0.2), ("Casanovo", 0.7))
        ]
    )

    aggregate = report._results_table_html(table, intervals, "cell")
    species = report._species_table_html(table, intervals, "cell", "species_a")
    appendix = report._bootstrap_appendix_html(intervals, None, [])
    page = report.render_html(
        table,
        "run",
        tmp_path,
        [],
        direct_intervals=intervals,
        aggregate_intervals=intervals,
        dataset_species={"cell": ["species_a"]},
        report_path=tmp_path / "report.html",
    )

    stale = "0.200 [0.100, 0.300]"
    safe = "0.700 [0.600, 0.800]"
    assert all(stale not in rendered for rendered in (aggregate, species, page))
    assert all(safe in rendered for rendered in (aggregate, species, page))
    assert all("Not evaluated by policy" in rendered for rendered in (aggregate, species))
    assert appendix.count('class="bootstrap-row"') == 1
    assert ">RNoVA<" not in appendix
    assert "<td>0.200</td>" not in appendix
    assert ">Casanovo<" in appendix
    assert "<td>0.700</td>" in appendix


def test_overview_renders_model_by_dataset_pr_availability_matrix(report_inputs):
    page = _render_report(report_inputs)

    assert "Precision-recall availability" in page
    assert "AlphaNovo" in page
    assert "Observed 1/2" in page
    assert "Unsweepable 1/2" in page
    assert "Missing Export 1/2" in page
    assert "Not Evaluated 1/2" in page
    assert "no comparable confidence score" in page


def test_render_html_has_nested_deterministic_toc_and_retains_legacy_records(report_inputs):
    page = _render_report(report_inputs)

    dataset_link = page.index('href="#dataset-cell"')
    species_link = page.index('href="#dataset-cell-species-species-a"')
    legacy_link = page.index('href="#legacy"')
    appendix_link = page.index('href="#bootstrap-appendix"')
    assert dataset_link < species_link < legacy_link < appendix_link
    assert 'id="legacy-figure"' in page
    assert page.count('id="legacy-figure"') == 1
    assert page.count('id="dataset-figure"') == 1
    assert page.count('id="species-figure"') == 1


def test_render_html_escapes_labels_and_uses_linked_lazy_previews(report_inputs):
    page = _render_report(report_inputs)
    png = "dataset_figure.png"

    assert "<script>" not in page
    assert "Dataset &lt;unsafe&gt; figure" in page
    assert "Model &lt;unsafe&gt;" in page
    assert f'<a class="preview-link" href="{png}">' in page
    assert f'<img loading="lazy" src="{png}"' in page
    assert "data:image/png;base64" not in page
    for suffix in ("pdf", "png"):
        path = f"dataset_figure.{suffix}"
        assert f'<a href="{path}"><code>{path}</code></a>' in page


def test_bootstrap_appendix_contains_every_direct_row(report_inputs):
    appendix = report._bootstrap_appendix_html(
        report_inputs.direct,
        report_inputs.summary_path,
        report_inputs.bundle_prefixes,
    )

    assert appendix.count('class="bootstrap-row"') == len(report_inputs.direct)
    for value in ("bootstrap_mean", "bootstrap_std", "ci_low", "ci_high", "n_spectra", "num_replicates", "seed"):
        assert value.replace("_", " ").title() in appendix


def test_bootstrap_appendix_supports_complete_2623_row_table(report_inputs):
    complete = pd.concat([report_inputs.direct.iloc[[0]]] * 2_623, ignore_index=True)

    appendix = report._bootstrap_appendix_html(
        complete,
        report_inputs.summary_path,
        report_inputs.bundle_prefixes,
    )

    assert appendix.count('class="bootstrap-row"') == 2_623


def test_bootstrap_appendix_links_summary_and_all_46_group_bundles(report_inputs):
    appendix = report._bootstrap_appendix_html(
        report_inputs.direct,
        report_inputs.summary_path,
        report_inputs.bundle_prefixes,
    )

    assert report_inputs.summary_path.resolve().as_posix() in appendix
    for prefix in report_inputs.bundle_prefixes:
        for suffix in (".csv", ".npz", ".json"):
            assert prefix.with_suffix(suffix).resolve().as_posix() in appendix


def test_bootstrap_appendix_withholds_policy_stale_rnova_fdr_sources(report_inputs):
    stale_prefix, safe_prefix = report_inputs.bundle_prefixes[:2]
    stale_prefix.parent.mkdir(parents=True, exist_ok=True)
    stale_rows = pd.DataFrame([{"model": "RNoVA", "metric": "fdr_recall", "point": 0.2}])
    safe_rows = pd.DataFrame([{"model": "AlphaNovo", "metric": "pep_recall", "point": 0.4}])
    stale_rows.to_csv(report_inputs.summary_path, index=False)
    stale_rows.to_csv(stale_prefix.with_suffix(".csv"), index=False)
    safe_rows.to_csv(safe_prefix.with_suffix(".csv"), index=False)
    np.savez(stale_prefix.with_suffix(".npz"), RNoVA__fdr_recall=np.array([0.2]))
    np.savez(safe_prefix.with_suffix(".npz"), AlphaNovo__pep_recall=np.array([0.4]))
    stale_prefix.with_suffix(".json").write_text(json.dumps({"replicate_keys": ["RNoVA__fdr_recall"]}))
    safe_prefix.with_suffix(".json").write_text(json.dumps({"replicate_keys": ["AlphaNovo__pep_recall"]}))

    appendix = report._bootstrap_appendix_html(
        report_inputs.direct,
        report_inputs.summary_path,
        [stale_prefix, safe_prefix],
    )

    assert report_inputs.summary_path.resolve().as_posix() not in appendix
    for suffix in (".csv", ".npz", ".json"):
        assert stale_prefix.with_suffix(suffix).resolve().as_posix() not in appendix
        assert safe_prefix.with_suffix(suffix).resolve().as_posix() in appendix
    assert appendix.count("Source withheld: regenerate under the current publication policy") == 2


def test_render_html_is_an_exhaustive_gallery_without_editorial_primary_copy(report_inputs):
    page = _render_report(report_inputs)
    lowered = page.lower()

    assert "exhaustive engineering gallery" in lowered
    assert "leaked controls are first-class diagnostic cells" in lowered
    assert "take-home findings" not in lowered
    assert "main-text candidates" not in lowered
    assert "headline evidence is restricted" not in lowered
