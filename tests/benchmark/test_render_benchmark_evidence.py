from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from experiments.benchmark.compositing import render_benchmark
from experiments.benchmark.plotting import MODEL_ORDER
from experiments.benchmark.registry import DatasetCell, load_models
from experiments.benchmark.report import expected_grid, merge_expected_results, reconcile_direct_intervals
from experiments.immunopeptidomics.shared import panel_style


@pytest.fixture
def benchmark_model_table(tmp_path):
    registry = load_models(Path(render_benchmark.__file__).parents[1] / "config/models.yaml")
    names = ("AlphaNovo", "Casanovo", "RNoVA", "InstaNovo", "InstaNovo-P", "PrimeNovo-PTM")
    models = {name: registry[name] for name in names}
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "species_a.mgf").write_text("BEGIN IONS\nTITLE=one\nPEPMASS=500\nCHARGE=2+\nEND IONS\n")
    cell = DatasetCell(render_benchmark.DATASET, "five", None, mgf_dir)
    grid = expected_grid(models, {cell.key: cell}, tmp_path)
    observed = pd.DataFrame([{"model": "AlphaNovo", "dataset": cell.key, "species": "species_a", "pep_recall": 0.5}])
    return models, merge_expected_results(grid, observed)


def test_figure_benchmark_roster_uses_dataset_applicability(benchmark_model_table):
    registry, table = benchmark_model_table

    models = render_benchmark._benchmark_models(registry)
    requirements = render_benchmark._strict_requirements(
        {render_benchmark.DATASET: {"species_a": 1}}, models, render_benchmark.DATASET
    )
    filtered = render_benchmark._filter_model_rows(table, models)

    assert set(models) == {"AlphaNovo", "Casanovo", "RNoVA"}
    assert set(requirements.expected_models[render_benchmark.DATASET]) == set(models)
    assert set(filtered["model"]) == set(models)
    specialists = table.loc[table["model"].isin(["InstaNovo-P", "PrimeNovo-PTM"])]
    assert specialists["status_pep_recall"].tolist() == ["not_applicable", "not_applicable"]
    unavailable = filtered.loc[filtered["model"].eq("Casanovo")].iloc[0]
    assert unavailable["status_pep_recall"] == "missing"
    assert pd.isna(unavailable["pep_recall"])


def test_figure_applicability_filter_preserves_unavailable_model_failure(benchmark_model_table):
    registry, table = benchmark_model_table
    models = render_benchmark._benchmark_models(registry)
    direct = pd.DataFrame(
        [
            {
                "model": model,
                "dataset": render_benchmark.DATASET,
                "species": "species_a",
                "metric": "pep_recall",
                "point": 0.5,
                "ci_low": 0.4,
                "ci_high": 0.6,
            }
            for model in ("AlphaNovo", "InstaNovo-P", "PrimeNovo-PTM")
        ]
    )
    pooled = direct.assign(species=render_benchmark.POOLED_REGIME)

    direct = render_benchmark._filter_model_rows(direct, models)
    pooled = render_benchmark._filter_model_rows(pooled, models)
    table = reconcile_direct_intervals(render_benchmark._filter_model_rows(table, models), direct)

    assert direct["model"].tolist() == ["AlphaNovo"]
    assert pooled["model"].tolist() == ["AlphaNovo"]
    assert set(table["model"]) == {"AlphaNovo", "Casanovo", "RNoVA"}
    with pytest.raises(ValueError, match="species_a/Casanovo/pep_recall has unresolved status missing"):
        render_benchmark._validate_bootstrap_coverage(direct, pooled, table, [("Pooled", ["species_a"], False)])


def test_figure_rejects_failed_scientific_hla_audit(monkeypatch):
    monkeypatch.setattr(render_benchmark, "load_datasets", lambda _path: {})
    monkeypatch.setattr(render_benchmark, "load_models", lambda _path: {})
    monkeypatch.setattr(render_benchmark, "audit_variant", lambda _key, deleaked: {"ok": False})

    with pytest.raises(ValueError, match="unverified HLA evidence"):
        render_benchmark._validate_figure_evidence()


def test_figure_motifs_move_population_counts_out_of_logo_axes():
    fig, ax = plt.subplots()
    try:
        annotations = [ax.text(0.5, 0.5, text) for text in ("missing input: 0", "N=10/12", "N=10/12")]
        for annotation, gid in zip(
            annotations,
            ("mirror-input-coverage", "mirror-population-up", "mirror-population-down"),
            strict=True,
        ):
            annotation.set_gid(gid)
        render_benchmark._remove_motif_overlay_text(ax, {"n_missing_input": 0})
        assert not any(annotation in ax.texts for annotation in annotations)
    finally:
        plt.close(fig)


def test_figure_legend_capacity_covers_every_retained_model():
    registry = load_models(Path(render_benchmark.__file__).parents[1] / "config/models.yaml")
    retained = render_benchmark._benchmark_models(registry)
    assert len(retained) <= 2 * render_benchmark.LEGEND_COLUMNS


def test_composite_legend_is_centered_and_stacks_refinenovo_above_contranovo():
    registry = load_models(Path(render_benchmark.__file__).parents[1] / "config/models.yaml")
    applicable = render_benchmark._benchmark_models(registry)
    models = [model for model in MODEL_ORDER if model in applicable and model != "RNoVA"]
    with plt.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure(figsize=(render_benchmark.PANEL_WIDTH_PT / 72, render_benchmark.PAGE_HEIGHT_PT / 72))
        try:
            legend = render_benchmark._draw_model_legend(fig, models)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            texts = {text.get_text(): text for text in legend.get_texts()}
            assert list(texts) == [render_benchmark._model_legend_label(model) for model in models]
            legend_box = legend.get_window_extent(renderer)
            assert (legend_box.x0 + legend_box.x1) / 2 == pytest.approx(fig.bbox.width / 2)
            assert 0 <= legend_box.x0 < legend_box.x1 <= fig.bbox.width
            boxes = {
                model: texts[render_benchmark._model_legend_label(model)].get_window_extent(renderer)
                for model in ("RefineNovo", "ContraNovo", "ModaNovo")
            }
            assert boxes["RefineNovo"].x0 == pytest.approx(boxes["ContraNovo"].x0)
            assert boxes["RefineNovo"].y0 >= boxes["ContraNovo"].y1
            assert boxes["ModaNovo"].x0 > max(boxes[model].x1 for model in ("RefineNovo", "ContraNovo"))
            assert boxes["ModaNovo"].y0 == pytest.approx(boxes["RefineNovo"].y0)
        finally:
            plt.close(fig)


def test_recovery_abbreviations_use_registry_identity_instead_of_display_spelling():
    assert render_benchmark._recovery_model_abbreviations(["primenovo", "helixnovo2", "primenovoptm"]) == tuple(
        render_benchmark.MODEL_ABBREVIATIONS[name] for name in ("PiPrimeNovo", "PiHelixNovo2", "PrimeNovo-PTM")
    )


def test_composite_accepts_semantic_labels_and_rejects_embedded_panel_letters():
    fig = plt.figure()
    try:
        fig.text(0.1, 0.8, "HLA-I")
        fig.text(0.1, 0.4, "HLA-II")
        render_benchmark._validate_unlettered_panels(fig)
        fig.text(0.1, 0.9, "a")
        with pytest.raises(AssertionError, match="panel letters must be applied during assembly"):
            render_benchmark._validate_unlettered_panels(fig)
    finally:
        plt.close(fig)
