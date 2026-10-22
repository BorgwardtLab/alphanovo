from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text

from alphanovo.utils.figures.defaults import plot_settings
from experiments.spectra_peptides_distances import ms_ms_peptide_distance
from experiments.use_case_benchmarks.metaproteomics import fdr_control, plot_dynamic_fdr

STATIC_FORMATS = ("pdf", "png")


@pytest.fixture
def dynamic_fdr_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fdr": [0.01, 0.02],
            "only_sage": [0.10, 0.11],
            "only_alphanovo": [0.20, 0.21],
            "only_instanovo": [0.08, 0.09],
            "sage_and_alphanovo": [0.15, 0.16],
            "sage_and_instanovo": [0.07, 0.08],
            "alphanovo_and_instanovo": [0.12, 0.13],
            "all_three": [0.18, 0.19],
        }
    )


def _assert_static_bundle(output_dir: Path, stem: str) -> None:
    for extension in STATIC_FORMATS:
        output = output_dir / f"{stem}.{extension}"
        assert output.exists()
        assert output.stat().st_size > 0


def test_distance_correlation_plot_exports_static_bundle(tmp_path: Path) -> None:
    peptide_distances = np.array([0.0, 1.0, 2.0, 3.0])
    spectrum_distances = np.array([0.1, 0.2, 0.4, 0.8])

    ms_ms_peptide_distance.plot_distance_correlation(
        spectrum_distances,
        peptide_distances,
        correlation=0.8,
        output_path=tmp_path,
    )

    _assert_static_bundle(tmp_path, "distance_correlation_plot")


@pytest.mark.filterwarnings("ignore:Downcasting object dtype arrays.*:FutureWarning")
@pytest.mark.filterwarnings("ignore:A value is trying to be set on a copy.*:FutureWarning")
def test_fdr_control_exports_distinct_upset_and_venn_bundles(tmp_path: Path) -> None:
    fdr_control.full_venn_upset_plot(
        {"SEARCH", "SHARED"},
        {"ALPHANOVO", "SHARED"},
        {"INSTANOVO", "SHARED"},
        output_dir=tmp_path,
    )

    _assert_static_bundle(tmp_path, "fdr_peptide_upset")
    _assert_static_bundle(tmp_path, "fdr_peptide_venn")


@pytest.mark.filterwarnings("ignore:Downcasting object dtype arrays.*:FutureWarning")
@pytest.mark.filterwarnings("ignore:A value is trying to be set on a copy.*:FutureWarning")
def test_fdr_control_retains_manuscript_canvas_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved = {}

    def capture(fig, filename, *args, **kwargs):
        saved[filename] = (fig, kwargs)

    monkeypatch.setattr(fdr_control, "save_figure", capture)
    fdr_control.full_venn_upset_plot(
        {"SEARCH", "SHARED"},
        {"ALPHANOVO", "SHARED"},
        {"INSTANOVO", "SHARED"},
        output_dir=tmp_path,
    )

    preset_inches = {name: width / 25.4 for name, width in plot_settings.preset_sizes.items()}
    upset_fig, upset_kwargs = saved["fdr_peptide_upset.pdf"]
    venn_fig, venn_kwargs = saved["fdr_peptide_venn.pdf"]
    np.testing.assert_allclose(upset_fig.get_size_inches(), (preset_inches["1"], preset_inches["0.5"]))
    np.testing.assert_allclose(venn_fig.get_size_inches(), (preset_inches["0.75"], preset_inches["0.5"]))
    assert "bbox_inches" not in upset_kwargs
    assert "bbox_inches" not in venn_kwargs


@pytest.mark.filterwarnings("ignore:Downcasting object dtype arrays.*:FutureWarning")
@pytest.mark.filterwarnings("ignore:A value is trying to be set on a copy.*:FutureWarning")
def test_fdr_control_uses_manuscript_text_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved = {}

    def capture(fig, filename, *args, **kwargs):
        saved[filename] = fig

    monkeypatch.setattr(fdr_control, "save_figure", capture)
    fdr_control.full_venn_upset_plot(
        {"SEARCH", "SHARED"},
        {"ALPHANOVO", "SHARED"},
        {"INSTANOVO", "SHARED"},
        output_dir=tmp_path,
    )

    upset_fig = saved["fdr_peptide_upset.pdf"]
    manuscript_sizes = set(plot_settings.font_sizes.values())
    upset_text = [text for text in upset_fig.findobj(match=Text) if text.get_visible() and text.get_text()]
    assert upset_text
    assert {text.get_fontsize() for text in upset_text} <= manuscript_sizes
    upset_title = next(text for text in upset_fig.texts if text.get_text() == "Peptide-set overlap in PXD006939")
    assert upset_title.get_fontsize() == plot_settings.font_sizes["large"]

    venn_fig = saved["fdr_peptide_venn.pdf"]
    venn_ax = venn_fig.axes[0]
    set_labels = {"Search", "AlphaNovo", "InstaNovo"}
    assert venn_ax.title.get_fontsize() == plot_settings.font_sizes["large"]
    assert {text.get_fontsize() for text in venn_ax.texts if text.get_text() in set_labels} == {
        plot_settings.font_sizes["medium"]
    }
    assert {text.get_fontsize() for text in venn_ax.texts if text.get_text() not in set_labels} == {
        plot_settings.font_sizes["small"]
    }


def test_dynamic_fdr_plot_exports_static_bundle(tmp_path: Path, dynamic_fdr_frame: pd.DataFrame) -> None:
    plot_dynamic_fdr.plot_dynamic_fdr(dynamic_fdr_frame, output_dir=tmp_path)

    _assert_static_bundle(tmp_path, "dynamic_fdr_comparison")


def test_dynamic_fdr_plot_uses_one_figure_level_legend(
    tmp_path: Path,
    dynamic_fdr_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_figures = []
    monkeypatch.setattr(plot_dynamic_fdr, "save_figure", lambda fig, *args, **kwargs: saved_figures.append(fig))

    plot_dynamic_fdr.plot_dynamic_fdr(dynamic_fdr_frame, output_dir=tmp_path)

    figure = saved_figures[0]
    assert all(saved is figure for saved in saved_figures)
    assert len(figure.legends) == 1
    assert all(axis.get_legend() is None for axis in figure.axes)
    plt.close(figure)
