from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from alphanovo.utils.figures.defaults import plot_settings
from experiments.benchmark import gallery_figures
from experiments.benchmark.bootstrap_metrics import RACE_METRICS


@pytest.fixture
def ci_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    models = ("RNoVA", "Casanovo", "AlphaNovo")
    species = ("species_a", "species_b")
    points = {
        "species_a": {"AlphaNovo": 0.4, "RNoVA": 0.2},
        "species_b": {"AlphaNovo": 0.6, "RNoVA": 0.3},
    }
    widths = {
        "pep_recall": 0.1,
        "pep_precision": 0.2,
        "aa_recall": 0.25,
        "aa_precision": 0.4,
        "fdr_recall": 0.15,
    }

    direct_rows = []
    table_rows = []
    for species_name in species:
        for model in models:
            table_row: dict[str, object] = {
                "dataset": "cell",
                "species": species_name,
                "model": model,
            }
            for metric_index, metric in enumerate(RACE_METRICS):
                if model == "Casanovo":
                    status = "missing" if species_name == "species_a" else "not_applicable"
                    table_row[metric] = np.nan
                    table_row[f"status_{metric}"] = status
                    continue

                point = points[species_name][model] + 0.01 * metric_index
                table_row[metric] = point + 0.3  # Bars must use direct bootstrap points.
                table_row[f"status_{metric}"] = "observed"
                low_error = widths[metric] * 0.3
                direct_rows.append(
                    {
                        "dataset": "cell",
                        "species": species_name,
                        "model": model,
                        "metric": metric,
                        "point": point,
                        "ci_low": point - low_error,
                        "ci_high": point + widths[metric] - low_error,
                    }
                )
            table_rows.append(table_row)

    return pd.DataFrame(direct_rows), pd.DataFrame(table_rows)


def _tick_text(ax) -> list[str]:
    return [tick.get_text() for tick in ax.get_xticklabels()]


def _whisker_bounds(ax) -> list[tuple[float, float]]:
    segments = [segment for collection in ax.collections for segment in collection.get_segments()]
    return [(float(segment[:, 1].min()), float(segment[:, 1].max())) for segment in segments if len(segment) == 2]


def _label_clearance(fig) -> tuple[float, float]:
    """Perpendicular gap between adjacent 45-degree labels and their line height."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ticks = [tick for tick in fig.axes[0].get_xticklabels() if tick.get_text()]
    anchors = [tick.get_window_extent(renderer).x1 / fig.dpi for tick in ticks]
    gaps = [(right - left) / np.sqrt(2) for left, right in pairwise(anchors)]
    line_height = 1.2 * fig.axes[0].xaxis.get_ticklabels()[0].get_fontsize() / 72
    return min(gaps), line_height


def _ink_axis_fractions(fig) -> tuple[float, float]:
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    rows, columns = np.nonzero(np.any(pixels[..., :3] < 250, axis=2))
    return (
        (columns.max() - columns.min() + 1) / pixels.shape[1],
        (rows.max() - rows.min() + 1) / pixels.shape[0],
    )


def test_model_bars_use_points_and_percentile_whiskers(ci_fixture):
    direct, table = ci_fixture
    fig = gallery_figures.plot_model_bars(direct, table, "cell", "species_a", "pep_recall")

    assert len(fig.axes) == 1
    heights = [patch.get_height() for patch in fig.axes[0].patches]
    assert heights == pytest.approx([0.4, 0.2])
    assert not any(np.isclose(height, 0.0) for height in heights)
    np.testing.assert_allclose(_whisker_bounds(fig.axes[0]), [(0.37, 0.47), (0.17, 0.27)])
    plt.close(fig)


def test_percentile_interval_excluding_point_keeps_actual_endpoints(ci_fixture):
    direct, table = (frame.copy() for frame in ci_fixture)
    selected = direct.species.eq("species_a") & direct.model.eq("AlphaNovo") & direct.metric.eq("pep_recall")
    direct.loc[selected, ["point", "ci_low", "ci_high"]] = [0.4, 0.5, 0.7]
    fig = gallery_figures.plot_model_bars(direct, table, "cell", "species_a", "pep_recall")
    assert fig.axes[0].patches[0].get_height() == pytest.approx(0.4)
    assert _whisker_bounds(fig.axes[0])[0] == pytest.approx((0.5, 0.7))
    plt.close(fig)


def test_non_estimable_interval_retains_point_with_visible_unavailability(ci_fixture):
    direct, table = (frame.copy() for frame in ci_fixture)
    selected = direct.species.eq("species_a") & direct.model.eq("AlphaNovo") & direct.metric.eq("pep_recall")
    direct.loc[selected, ["ci_low", "ci_high"]] = np.nan
    fig = gallery_figures.plot_model_bars(direct, table, "cell", "species_a", "pep_recall")
    assert fig.axes[0].patches[0].get_height() == pytest.approx(0.4)
    assert any(text.get_text() == "CI N/A" and text.get_rotation() == 90 for text in fig.axes[0].texts)
    plt.close(fig)


def test_valid_direct_intervals_override_stale_missing_statuses(ci_fixture):
    direct, table = (frame.copy() for frame in ci_fixture)
    stale = table["species"].eq("species_a") & table["model"].eq("RNoVA")
    table.loc[stale, ["status_pep_recall", "status_fdr_recall"]] = "missing"
    near_zero = direct["species"].eq("species_a") & direct["model"].eq("RNoVA") & direct["metric"].eq("fdr_recall")
    direct.loc[near_zero, ["point", "ci_low", "ci_high"]] = [0.0, 0.0, 0.003]

    pep_fig = gallery_figures.plot_model_bars(direct, table, "cell", "species_a", "pep_recall")
    fdr_fig = gallery_figures.plot_model_bars(direct, table, "cell", "species_a", "fdr_recall")

    assert [patch.get_height() for patch in pep_fig.axes[0].patches] == pytest.approx([0.4, 0.2])
    assert all(text.get_position()[0] != 2 for text in pep_fig.axes[0].texts)
    assert all(text.get_position()[0] != 2 for text in fdr_fig.axes[0].texts)
    assert any(bounds == pytest.approx((0.0, 0.003)) for bounds in _whisker_bounds(fdr_fig.axes[0]))
    plt.close(pep_fig)
    plt.close(fdr_fig)


def test_rnova_policy_exclusion_overrides_stale_fdr_interval_and_has_distinct_key(ci_fixture):
    direct, table = (frame.copy() for frame in ci_fixture)
    rnova = table["species"].eq("species_a") & table["model"].eq("RNoVA")
    table.loc[rnova, "status_fdr_recall"] = "not_evaluated"

    bars = gallery_figures.plot_model_bars(direct, table, "cell", "species_a", "fdr_recall")
    legend = gallery_figures.plot_bar_legend([], ["missing", "not_evaluated", "not_applicable"])

    marks = {text.get_position()[0]: text.get_text() for text in bars.axes[0].texts}
    assert marks == {1: "\N{MULTIPLICATION SIGN}", 2: "\N{LOZENGE}"}
    assert [patch.get_height() for patch in bars.axes[0].patches] == pytest.approx([0.44])
    assert [text.get_text() for text in legend.legends[0].get_texts()] == [
        "No result",
        "Not evaluated by policy",
        "Not applicable",
    ]
    plt.close(bars)
    plt.close(legend)


def test_model_bars_fix_axes_order_and_annotate_unavailable(ci_fixture):
    direct, table = ci_fixture
    missing_fig = gallery_figures.plot_model_bars(direct, table, "cell", "species_a", "pep_recall")
    not_applicable_fig = gallery_figures.plot_model_bars(direct, table, "cell", "species_b", "pep_recall")

    assert missing_fig.axes[0].get_ylim() == pytest.approx((0.0, 1.0))
    assert _tick_text(missing_fig.axes[0]) == ["AlphaNovo", "Casanovo", "RNoVA"]
    assert [text.get_text() for text in missing_fig.axes[0].texts] == ["\N{MULTIPLICATION SIGN}"]
    assert [text.get_text() for text in not_applicable_fig.axes[0].texts] == ["—"]
    plt.close(missing_fig)
    plt.close(not_applicable_fig)


def test_model_bars_carry_no_legend_so_the_key_stays_detachable(ci_fixture):
    direct, table = ci_fixture
    fig = gallery_figures.plot_model_bars(direct, table, "cell", "species_a", "pep_recall")

    assert fig.legends == []
    plt.close(fig)


def test_model_bar_labels_are_anchored_at_forty_five_degrees_without_touching(ci_fixture):
    direct, table = ci_fixture
    fig = gallery_figures.plot_model_bars(direct, table, "cell", "species_a", "pep_recall")

    ticks = fig.axes[0].get_xticklabels()
    assert all(tick.get_rotation() == pytest.approx(45.0) for tick in ticks)
    assert all(tick.get_horizontalalignment() == "right" for tick in ticks)
    assert all(tick.get_rotation_mode() == "anchor" for tick in ticks)
    clearance, line_height = _label_clearance(fig)
    assert clearance > line_height
    plt.close(fig)


def test_model_bar_atlas_fits_nine_species_and_twelve_readable_model_labels(ci_fixture):
    direct, table = ci_fixture
    source_direct = direct[direct["species"].eq("species_a") & direct["model"].eq("AlphaNovo")]
    source_table = table[table["species"].eq("species_a") & table["model"].eq("AlphaNovo")]
    models = (
        "AlphaNovo",
        "Casanovo",
        "InstaNovo",
        "InstaNovo+",
        "PiPrimeNovo",
        "AdaNovo",
        "PiHelixNovo",
        "PiHelixNovo2",
        "RefineNovo",
        "ContraNovo",
        "ModaNovo",
        "RNoVA",
    )
    species_order = [f"species_{index}" for index in range(9)]
    direct_frames = []
    table_frames = []
    for index, species in enumerate(species_order):
        for model in models:
            species_direct = source_direct.copy()
            species_direct["species"] = species
            species_direct["model"] = model
            species_direct["n_spectra"] = 100 + index
            direct_frames.append(species_direct)
            species_table = source_table.copy()
            species_table["species"] = species
            species_table["model"] = model
            table_frames.append(species_table)

    fig = gallery_figures.plot_model_bar_atlas(
        pd.concat(direct_frames, ignore_index=True),
        pd.concat(table_frames, ignore_index=True),
        "cell",
        species_order,
        "pep_recall",
    )
    axes = [ax for ax in fig.axes if ax.get_visible()]
    fig.canvas.draw()
    bottom_ticks = axes[-1].get_xticklabels()
    axis_width_pt = axes[-1].get_window_extent(fig.canvas.get_renderer()).width * 72 / fig.dpi
    normal_clearance_pt = axis_width_pt / len(models) * np.sin(np.deg2rad(60))

    assert len(axes) == 9
    assert all(ax.get_ylim() == pytest.approx((0.0, 1.0)) for ax in axes)
    assert all(f"$N$ = {100 + index} spectra" in ax.get_title() for index, ax in enumerate(axes))
    assert all(not any(tick.get_text() for tick in ax.get_xticklabels()) for ax in axes[:6])
    assert all(any(tick.get_text() for tick in ax.get_xticklabels()) for ax in axes[6:])
    assert normal_clearance_pt > bottom_ticks[0].get_fontsize()
    assert fig.legends == []
    assert fig.get_size_inches()[0] * 25.4 <= plot_settings.preset_sizes["double"]
    assert fig.get_size_inches()[1] * 25.4 <= plot_settings.max_figure_height_mm
    plt.close(fig)


def test_bar_legend_is_a_single_column_of_models_then_statuses():
    fig = gallery_figures.plot_bar_legend(["Casanovo", "AlphaNovo"], ["not_applicable", "missing"])

    assert len(fig.legends) == 1
    legend = fig.legends[0]
    assert [text.get_text() for text in legend.get_texts()] == [
        "AlphaNovo",
        "Casanovo",
        "No result",
        "Not applicable",
    ]
    assert legend._ncols == 1
    assert next(text.get_fontweight() for text in legend.get_texts() if text.get_text() == "AlphaNovo") == "bold"
    assert not any(ax.get_visible() and ax.axison for ax in fig.axes)
    assert min(_ink_axis_fractions(fig)) >= 0.92
    plt.close(fig)


def test_plot_builders_do_not_write_files(
    ci_fixture,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    direct, table = ci_fixture
    monkeypatch.chdir(tmp_path)

    figures = [
        gallery_figures.plot_model_bars(direct, table, "cell", "species_a", "pep_recall"),
        gallery_figures.plot_bar_legend(["AlphaNovo"], ["missing"]),
    ]

    assert list(tmp_path.iterdir()) == []
    for fig in figures:
        plt.close(fig)


def test_five_species_summary_stacks_metric_and_enrichment_rows(ci_fixture):
    direct, table = ci_fixture
    digest = pd.DataFrame(
        [
            {"species": "species_a", "kind": "ptm", "label": "Phospho", "fraction": 0.9, "count": 9, "n_peptides": 10},
            {
                "species": "species_a",
                "kind": "ptm",
                "label": "Unmodified",
                "fraction": 0.1,
                "count": 1,
                "n_peptides": 10,
            },
            {"species": "species_a", "kind": "cterm", "label": "R", "fraction": 0.8, "count": 8, "n_peptides": 10},
            {"species": "species_a", "kind": "cterm", "label": "K", "fraction": 0.2, "count": 2, "n_peptides": 10},
            {
                "species": "species_b",
                "kind": "ptm",
                "label": "Unmodified",
                "fraction": 1.0,
                "count": 10,
                "n_peptides": 10,
            },
            {"species": "species_b", "kind": "cterm", "label": "L", "fraction": 0.6, "count": 6, "n_peptides": 10},
            {"species": "species_b", "kind": "cterm", "label": "F", "fraction": 0.4, "count": 4, "n_peptides": 10},
        ]
    )

    metrics, digest_stack = gallery_figures.plot_five_species_summary(
        direct, table, digest, "cell", ["species_a", "species_b"]
    )

    n_species = 2
    assert len(metrics.axes) == len(RACE_METRICS) * n_species
    assert len(digest_stack.axes) == 2 * n_species
    assert [metrics.axes[index].get_title() for index in range(n_species)] == [
        gallery_figures._species_panel_label("species_a"),
        gallery_figures._species_panel_label("species_b"),
    ]
    assert all(not any(label.get_text() for label in axis.get_xticklabels()) for axis in metrics.axes)
    ptm_species_a, cterm_species_a = digest_stack.axes[0], digest_stack.axes[n_species]
    assert ptm_species_a.patches[0].get_height() == pytest.approx(0.9)
    assert len(cterm_species_a.patches) == len(gallery_figures._AA_ORDER)
    assert cterm_species_a.patches[gallery_figures._AA_ORDER.index("R")].get_height() == pytest.approx(0.8)
    assert metrics._suptitle.get_text() == "cell"
    assert digest_stack._suptitle.get_text() == "cell"
    ceiling = plot_settings.max_figure_height_mm
    assert all(fig.get_size_inches()[1] * 25.4 <= ceiling for fig in (metrics, digest_stack))
    plt.close(metrics)
    plt.close(digest_stack)


def _error_bar_extent(ax) -> tuple[float, float]:
    """Return the value span of an axis' error bars, drawn as errorbar line collections.

    Regime bars are vertical, so the value axis is y; x carries the model position.
    """
    ys = [y for collection in ax.collections for segment in collection.get_segments() for _x, y in segment]
    assert ys, "axis carries no error bars"
    return min(ys), max(ys)


def _bar_values(ax) -> list[float]:
    """Bar heights, i.e. the plotted metric. ``get_width`` is the 0.7 bar thickness."""
    return sorted(patch.get_height() for patch in ax.patches)


def test_five_species_regime_summary_pools_non_tryptic(ci_fixture):
    direct, table = ci_fixture
    digest = pd.DataFrame(
        [
            {"species": "species_a", "kind": "cterm", "label": "L", "fraction": 0.6, "count": 60, "n_peptides": 100},
            {"species": "species_a", "kind": "cterm", "label": "F", "fraction": 0.4, "count": 40, "n_peptides": 100},
            {
                "species": "species_a",
                "kind": "ptm",
                "label": "Unmodified",
                "fraction": 0.9,
                "count": 90,
                "n_peptides": 100,
            },
            {
                "species": "species_a",
                "kind": "ptm",
                "label": "Oxidation",
                "fraction": 0.1,
                "count": 10,
                "n_peptides": 100,
            },
            {"species": "species_b", "kind": "cterm", "label": "R", "fraction": 0.7, "count": 70, "n_peptides": 100},
            {"species": "species_b", "kind": "cterm", "label": "K", "fraction": 0.3, "count": 30, "n_peptides": 100},
            {
                "species": "species_b",
                "kind": "ptm",
                "label": "Unmodified",
                "fraction": 0.2,
                "count": 20,
                "n_peptides": 100,
            },
            {
                "species": "species_b",
                "kind": "ptm",
                "label": "Phospho",
                "fraction": 0.8,
                "count": 80,
                "n_peptides": 100,
            },
        ]
    )

    pooled = pd.DataFrame(
        [
            {
                "dataset": "cell",
                "species": gallery_figures.POOLED_REGIME,
                "model": model,
                "metric": metric,
                "point": 0.5,
                "ci_low": 0.45,
                "ci_high": 0.57,
            }
            for model in ("AlphaNovo", "RNoVA")
            for metric in RACE_METRICS
        ]
    )

    metrics_stack, digest_stack = gallery_figures.plot_five_species_regime_summary(
        direct, pooled, table, digest, "cell", ["species_a", "species_b"]
    )

    # species_a is non-tryptic (pooled column); species_b is phospho/tryptic (own column) -> 2 columns.
    assert len(metrics_stack.axes) == len(RACE_METRICS) * 2
    assert len(digest_stack.axes) == 2 * 2
    assert "Non-tryptic" in metrics_stack.axes[0].get_title()

    pooled_axis = metrics_stack.axes[0]
    assert _bar_values(pooled_axis) == pytest.approx([0.5, 0.5])
    pooled_low, pooled_high = _error_bar_extent(pooled_axis)
    assert pooled_low == pytest.approx(0.45)
    assert pooled_high == pytest.approx(0.57)

    # The single-species column keeps that species' own direct interval.
    species_axis = metrics_stack.axes[1]
    species_b = direct[direct["species"].eq("species_b") & direct["metric"].eq(RACE_METRICS[0])]
    assert _bar_values(species_axis) == pytest.approx(sorted(species_b["point"].tolist()))
    species_low, species_high = _error_bar_extent(species_axis)
    assert species_low == pytest.approx(species_b["ci_low"].min())
    assert species_high == pytest.approx(species_b["ci_high"].max())
    assert len(digest_stack.axes[0].patches) >= 1
    assert len(digest_stack.axes[2].patches) >= 1
    ceiling = plot_settings.max_figure_height_mm
    assert all(fig.get_size_inches()[1] * 25.4 <= ceiling for fig in (metrics_stack, digest_stack))
    plt.close(metrics_stack)
    plt.close(digest_stack)


def _axes_aspect(fig) -> float:
    fig.canvas.draw()
    width, height = fig.get_size_inches()
    box = fig.axes[0].get_position()
    return (box.height * height) / (box.width * width)


def test_regime_metric_panel_names_models_and_keeps_the_composite_aspect(ci_fixture):
    direct, table = ci_fixture
    pooled = pd.DataFrame(
        [
            {
                "dataset": "cell",
                "species": gallery_figures.POOLED_REGIME,
                "model": "AlphaNovo",
                "metric": "pep_recall",
                "point": 0.5,
                "ci_low": 0.45,
                "ci_high": 0.57,
            }
        ]
    )
    column = ("Non-tryptic\n(1 species)", ["species_a"], False)

    fig = gallery_figures.plot_regime_metric_panel(direct, pooled, table, "cell", column, "pep_recall")

    # The composite hides model names on every column but the first; standalone panels must not.
    # Bars are vertical, so models sit on x and the metric scale on y.
    assert [text.get_text() for text in fig.axes[0].get_xticklabels()] == ["AlphaNovo", "Casanovo", "RNoVA"]
    assert fig.axes[0].get_ylim() == (0.0, 1.0)
    assert _bar_values(fig.axes[0]) == pytest.approx([0.5])
    assert _error_bar_extent(fig.axes[0]) == pytest.approx((0.45, 0.57))
    assert _axes_aspect(fig) == pytest.approx(gallery_figures.REGIME_PANEL_ASPECT, abs=1e-4)
    assert min(_ink_axis_fractions(fig)) >= 0.92
    plt.close(fig)


def test_regime_metric_panel_uses_direct_evidence_for_a_species_column(ci_fixture):
    direct, table = ci_fixture
    column = ("species_b", ["species_b"], True)

    empty_pooled = direct.iloc[0:0]

    fig = gallery_figures.plot_regime_metric_panel(direct, empty_pooled, table, "cell", column, "pep_recall")

    expected = direct[direct["species"].eq("species_b") & direct["metric"].eq("pep_recall")]
    assert _bar_values(fig.axes[0]) == pytest.approx(sorted(expected["point"].tolist()))
    low, high = _error_bar_extent(fig.axes[0])
    assert low == pytest.approx(expected["ci_low"].min())
    assert high == pytest.approx(expected["ci_high"].max())
    plt.close(fig)


@pytest.mark.parametrize("kind", ["cterm", "ptm"])
def test_regime_digest_panel_matches_the_short_composite_row(kind):
    digest = pd.DataFrame(
        [
            {"species": "species_a", "kind": "cterm", "label": "L", "fraction": 0.6, "count": 60, "n_peptides": 100},
            {"species": "species_a", "kind": "cterm", "label": "F", "fraction": 0.4, "count": 40, "n_peptides": 100},
            {
                "species": "species_a",
                "kind": "ptm",
                "label": "Unmodified",
                "fraction": 0.25,
                "count": 25,
                "n_peptides": 100,
            },
        ]
    )
    column = ("Non-tryptic\n(1 species)", ["species_a"], False)

    fig = gallery_figures.plot_regime_digest_panel(digest, column, kind)

    expected_aspect = gallery_figures.REGIME_PANEL_ASPECT * gallery_figures.REGIME_DIGEST_ROW_RATIO
    assert _axes_aspect(fig) == pytest.approx(expected_aspect, abs=1e-4)
    assert min(_ink_axis_fractions(fig)) >= 0.92
    if kind == "cterm":
        assert fig.axes[0].get_ylabel() == "C-term"
        drawn = sorted(patch.get_width() for patch in fig.axes[0].patches if patch.get_width() > 0)
        assert drawn == pytest.approx([0.4, 0.6])
    else:
        assert fig.axes[0].get_ylabel() == "Modified"
        assert [patch.get_width() for patch in fig.axes[0].patches] == pytest.approx([0.75])
    plt.close(fig)
