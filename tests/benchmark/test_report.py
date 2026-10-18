from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark import bootstrap_metrics, report
from experiments.benchmark.gallery_data import BootstrapEvidence
from experiments.benchmark.plotting import PR_COMPARISON_CELLS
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


@pytest.mark.parametrize(("low", "high"), [(np.nan, np.nan), (0.6, 0.8)])
def test_nonestimable_or_noncontaining_interval_preserves_the_observed_point(low, high):
    table = merge_expected_results(_grid(), _grid().assign(pep_recall=0.5))
    direct = _grid().assign(metric="pep_recall", point=0.5, ci_low=low, ci_high=high)

    reconciled = reconcile_direct_intervals(table, direct)

    assert reconciled.loc[0, "pep_recall"] == 0.5
    assert reconciled.loc[0, "status_pep_recall"] == "observed"
    np.testing.assert_allclose(direct[["ci_low", "ci_high"]].to_numpy(), [[low, high]], equal_nan=True)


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
        monkeypatch.setattr(report, name, lambda *_args, _figure=figure, **_kwargs: _figure)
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
                        "resampling_unit": "backbone",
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
    for name in (
        "plot_availability_matrix",
        "plot_benchmark_landscape",
        "plot_challenging_generalization",
        "plot_challenging_generalization_means",
        "plot_precision_coverage_panel",
        "plot_precision_recall_panel",
        "plot_species_race",
        "plot_bar_legend",
        "plot_model_bars",
    ):
        figure = [object()] if name in stack_builders else object()
        monkeypatch.setattr(report, name, lambda *_args, _figure=figure, **_kwargs: _figure)


def test_gallery_catalog_covers_every_cell_metric_and_species(monkeypatch, gallery_inputs, tmp_path):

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
    """Generate a pooled bundle through the real scorer and bootstrap producer."""
    prefix = regime_root / dataset / directory / "bootstrap"
    prefix.parent.mkdir(parents=True)
    target = prefix.parent / "reference.mgf"
    target.write_text(
        "".join(
            f"BEGIN IONS\nTITLE=Index={index}\nPEPMASS={500 + index}.0\nCHARGE=2+\nSEQ={peptide}\n100.0 1.0\nEND IONS\n"
            for index, peptide in enumerate(("AAA", "CCC", "DDD"))
        )
    )
    prediction = prefix.parent / "predictions.csv"
    pd.DataFrame({"preds": ["AAA", "AAA", "DDD"], "log_probabilities": [-0.1, -0.2, -0.3]}).to_csv(
        prediction, index=False
    )
    cache = prefix.parent / "source.npz"
    bootstrap_metrics.build_cache(
        prediction,
        target,
        cache,
        model="InstaNovo",
        dataset=dataset,
        species="species_a",
        model_kind="competitor",
        score_sub="instanovo",
        prediction_column="preds",
    )
    bootstrap_metrics.bootstrap_pooled_group(
        [cache],
        prefix,
        regime=regime_key,
        species_order=["species_a"],
        num_replicates=20,
        seed=42,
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


def test_cleavage_coverage_definition_describes_observable_backbone_evidence() -> None:
    definition = report.CLEAVAGE_COVERAGE_DEFINITION

    assert definition.startswith("Sequence coverage")
    assert "fraction of peptide backbone cleavage sites" in definition
    assert "matching b- or y-ion" in definition
    assert "not a model score" in definition


def test_supplementary_discovery_excludes_legacy_validation_species_bundle(tmp_path: Path) -> None:
    stem = tmp_path / "five_species_v08" / "peptide_recall_five_species_v08"
    stem.parent.mkdir(parents=True)
    for suffix in ("pdf", "png"):
        stem.with_suffix(f".{suffix}").write_bytes(b"figure")

    assert report.discover_supplementary_records(tmp_path) == []
