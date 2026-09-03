from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from experiments.experiments_n_peaks_coverage_decoder import plot_results
from experiments.spectra_peptides_distances import ms_ms_peptide_distance
from experiments.use_case_benchmarks.metaproteomics import fdr_control, plot_dynamic_fdr

SCRIPT_PATHS = (
    Path("experiments/experiments_n_peaks_coverage_decoder/plot_results.py"),
    Path("experiments/spectra_peptides_distances/ms_ms_peptide_distance.py"),
    Path("experiments/use_case_benchmarks/metaproteomics/fdr_control.py"),
    Path("experiments/use_case_benchmarks/metaproteomics/plot_dynamic_fdr.py"),
)
STATIC_FORMATS = ("pdf", "png")


@pytest.fixture
def peak_coverage_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "species": ["Mus_musculus"] * 4,
            "coverage": [0.0, 0.8, 0.95, 0.0],
            "n_peaks": [150, 150, 800, 150],
            "model": ["ours", "ours", "ours", "default_casanovo"],
            "metric": ["pep_recall"] * 4,
            "value": [0.6, 0.55, 0.5, 0.4],
        }
    )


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


@pytest.mark.parametrize("script_path", SCRIPT_PATHS)
def test_experiment_script_uses_pr276_figure_toolkit(script_path: Path) -> None:
    source = script_path.read_text()

    assert "from alphanovo.utils.figures.figure import" in source
    assert "create_figure" in source
    assert "save_figure" in source


def test_peak_coverage_plot_exports_static_bundle(tmp_path: Path, peak_coverage_frame: pd.DataFrame) -> None:
    plot_results.make_plot(peak_coverage_frame, output_dir=tmp_path)

    _assert_static_bundle(tmp_path, "nine_species_coverage_n_peaks_pep_recall")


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


def test_peak_coverage_plot_uses_one_figure_level_legend(
    tmp_path: Path,
    peak_coverage_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_figures = []
    monkeypatch.setattr(plot_results, "save_figure", lambda fig, *args, **kwargs: saved_figures.append(fig))

    plot_results.make_plot(peak_coverage_frame, output_dir=tmp_path)

    figure = saved_figures[0]
    assert all(saved is figure for saved in saved_figures)
    assert len(figure.legends) == 1
    assert all(axis.get_legend() is None for axis in figure.axes)
    plt.close(figure)


def test_peak_coverage_settings_use_solid_unhatched_bars_with_model_hues(
    tmp_path: Path,
    peak_coverage_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_figures = []
    monkeypatch.setattr(plot_results, "save_figure", lambda fig, *args, **kwargs: saved_figures.append(fig))

    plot_results.make_plot(peak_coverage_frame, output_dir=tmp_path)

    containers = saved_figures[0].axes[0].containers
    alpha_patches = [container.patches[0] for container in containers[:3]]
    casanovo_patch = containers[3].patches[0]
    assert {patch.get_linestyle() for container in containers for patch in container.patches} <= {"solid", "-"}
    assert len({patch.get_facecolor() for patch in alpha_patches}) == 3
    assert all(patch.get_facecolor()[:3] == BASELINE_COLORS["AlphaNovo"][:3] for patch in alpha_patches)
    assert casanovo_patch.get_facecolor()[:3] == BASELINE_COLORS["Casanovo"][:3]
    assert all(patch.get_hatch() is None for container in containers for patch in container.patches)
    plt.close(saved_figures[0])


def test_peak_coverage_legend_concisely_describes_setting_encoding(
    tmp_path: Path,
    peak_coverage_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_figures = []
    monkeypatch.setattr(plot_results, "save_figure", lambda fig, *args, **kwargs: saved_figures.append(fig))

    plot_results.make_plot(peak_coverage_frame, output_dir=tmp_path)

    legend = saved_figures[0].legends[0]
    assert legend.get_title().get_text() == "Model · peaks · coverage"
    assert [text.get_text() for text in legend.texts] == [
        "AlphaNovo · 150 · 0%",
        "AlphaNovo · 150 · 80%",
        "AlphaNovo · 800 · 95%",
        "Casanovo · 150 · 0%",
    ]
    plt.close(saved_figures[0])


def test_peak_coverage_layout_is_frozen_before_static_exports(
    tmp_path: Path,
    peak_coverage_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshots = []
    original_save = plot_results.save_figure

    def capture_layout(fig, filename, *args, **kwargs):
        snapshots.append(
            (
                filename,
                fig.get_layout_engine(),
                tuple(fig.axes[0].get_position().bounds),
                tuple(fig.get_size_inches()),
            )
        )
        original_save(fig, filename, *args, **kwargs)

    monkeypatch.setattr(plot_results, "save_figure", capture_layout)

    plot_results.make_plot(peak_coverage_frame, output_dir=tmp_path)

    assert [Path(filename).suffix for filename, *_ in snapshots] == [".pdf", ".png"]
    assert all(layout_engine is None for _, layout_engine, *_ in snapshots)
    assert len({bounds for _, _, bounds, _ in snapshots}) == 1
    assert len({size for _, _, _, size in snapshots}) == 1


def test_peak_coverage_plot_uses_readable_labels_and_annotation_headroom(
    tmp_path: Path,
    peak_coverage_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_figures = []
    monkeypatch.setattr(plot_results, "save_figure", lambda fig, *args, **kwargs: saved_figures.append(fig))

    plot_results.make_plot(peak_coverage_frame, output_dir=tmp_path)

    axis = saved_figures[0].axes[0]
    assert axis.get_title() == "Peptide recall by species"
    assert axis.get_ylabel() == "Peptide recall"
    assert [label.get_text() for label in axis.get_xticklabels()] == ["Mus musculus"]
    assert all(label.get_fontstyle() == "italic" for label in axis.get_xticklabels())
    assert axis.get_ylim()[1] >= peak_coverage_frame["value"].max() * 1.12
    plt.close(saved_figures[0])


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
