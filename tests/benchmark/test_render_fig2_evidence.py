import matplotlib.pyplot as plt
import pytest

from experiments.benchmark.compositing import render_fig2
from experiments.benchmark.plotting import MODEL_ORDER


def test_figure_rejects_failed_scientific_hla_audit(monkeypatch):
    monkeypatch.setattr(render_fig2, "load_datasets", lambda _path: {})
    monkeypatch.setattr(render_fig2, "load_models", lambda _path: {})
    monkeypatch.setattr(render_fig2, "audit_variant", lambda _key, deleaked: {"ok": False})

    with pytest.raises(ValueError, match="unverified HLA evidence"):
        render_fig2._validate_figure_evidence()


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
        render_fig2._remove_motif_overlay_text(ax, {"n_missing_input": 0})
        assert not any(annotation in ax.texts for annotation in annotations)
    finally:
        plt.close(fig)


def test_figure_legend_capacity_covers_every_retained_model():
    retained = [model for model in MODEL_ORDER if render_fig2._keep_model(model)]
    assert len(retained) <= 2 * render_fig2.LEGEND_COLUMNS
