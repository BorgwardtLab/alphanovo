from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

from alphanovo.utils.figures.baselines import CANONICAL_NAMES, baseline_color
from alphanovo.utils.figures.config import MODEL_MARKERS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from experiments.benchmark import publication_figures, report
from experiments.benchmark.plotting import (
    DISPLAY_LABELS,
    HEADLINE_CELLS,
    MISSING_GLYPH_COLOR,
    MODEL_ORDER,
    PR_COMPARISON_CELLS,
    PR_COMPARISON_ROWS,
    add_shared_model_legend,
    add_status_legend,
    draw_missing_mark,
    export_figure_bundle,
    model_legend_handles,
    ordered_models,
)
from experiments.benchmark.publication_figures import (
    plot_availability_matrix,
    plot_benchmark_landscape,
    plot_challenging_generalization,
    plot_challenging_generalization_means,
    plot_precision_coverage_panel,
    plot_precision_recall_panel,
    plot_regime_precision_coverage_panel,
    plot_regime_precision_recall_panel,
    plot_species_precision_coverage_panel,
    plot_species_precision_recall_panel,
)


@pytest.fixture
def real_only_table() -> pd.DataFrame:
    rows = []
    species = ("a_species", "b_species", "c_species")
    for cell_index, cell in enumerate((*HEADLINE_CELLS, "nine_species")):
        for model_index, model in enumerate(("AlphaNovo", "Casanovo", "RNoVA")):
            for species_index, name in enumerate(species):
                observed = not (
                    model == "Casanovo" and cell in {HEADLINE_CELLS[0], "five_deleaked"} and name != "a_species"
                )
                if model == "RNoVA" and cell == HEADLINE_CELLS[-1]:
                    observed = False
                rows.append(
                    {
                        "model": model,
                        "dataset": cell,
                        "variant": "balanced" if cell == "nine_species" else "deleaked",
                        "species": name,
                        "pep_recall": 0.35 + 0.1 * (2 - model_index) + 0.02 * cell_index + 0.01 * species_index
                        if observed
                        else np.nan,
                        "status_pep_recall": "observed" if observed else "missing",
                    }
                )
    rows.append(
        {
            "model": "AlphaNovo",
            "dataset": "five_leaked",
            "variant": "leaked",
            "species": "a_species",
            "pep_recall": 0.99,
            "status_pep_recall": "observed",
        }
    )
    return pd.DataFrame(rows)


@pytest.fixture
def quality() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "species": ["a_species", "b_species", "c_species", "outside_species"],
            "cleavage_coverage": [0.85, 0.72, 0.64, 0.99],
            "frac_tryptic": [0.95, 0.10, 0.98, 0.99],
            "frac_phospho": [0.01, 0.00, 0.90, 0.00],
        }
    )


@pytest.fixture
def coverage() -> pd.DataFrame:
    rows = []
    values = {
        "a_species": [0.10, 0.25, 0.50, 0.80, 0.95],
        "b_species": [0.05, 0.20, 0.35, 0.55, 0.70],
        "c_species": [0.15, 0.30, 0.45, 0.60, 0.75],
        "outside_species": [0.99],
    }
    for species, coverages in values.items():
        for spectrum_index, value in enumerate(coverages, start=1):
            rows.append(
                {
                    "species": species,
                    "spectrum_index": spectrum_index,
                    "sequence_coverage": value,
                    "is_tryptic": species != "b_species",
                    "is_phospho": species == "c_species",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def pr_frames() -> dict[str, dict[str, pd.DataFrame]]:
    alpha = pd.DataFrame(
        {
            "is_correct": [True, True, False, False],
            "score": [0.9, 0.8, 0.2, np.nan],
        }
    )
    return {
        "nine_species": {"AlphaNovo": alpha},
        "five_deleaked": {"AlphaNovo": alpha},
    }


def test_model_handles_are_unique_and_alphanovo_first():
    handles = model_legend_handles(["Casanovo", "AlphaNovo", "Casanovo"])

    assert [handle.get_label() for handle in handles] == ["AlphaNovo", "Casanovo"]
    assert [handle.get_marker() for handle in handles] == [MODEL_MARKERS["AlphaNovo"], MODEL_MARKERS["Casanovo"]]


@pytest.mark.parametrize("name", ["CasaNovo", "Modanovo", "RNovA", "alphanovo"])
def test_model_legend_rejects_noncanonical_names(name):
    with pytest.raises(KeyError, match="no registered colour"):
        model_legend_handles([name])


def test_ordered_models_keeps_config_order_then_unknown_names():
    models = ordered_models(["unknown-b", "RNoVA", "AlphaNovo", "unknown-a", "RNoVA"])

    assert models == ["AlphaNovo", "RNoVA", "unknown-a", "unknown-b"]


def test_headline_cells_are_the_deleaked_five_and_the_nine_species_control():
    assert HEADLINE_CELLS == (
        "five_deleaked",
        "nine_species",
    )


def test_pr_comparison_pairs_the_deleaked_cell_with_its_leaked_source():
    assert PR_COMPARISON_ROWS == (
        ("five_leaked", "five_deleaked"),
        ("nine_species",),
    )
    assert PR_COMPARISON_CELLS == (
        "five_leaked",
        "five_deleaked",
        "nine_species",
    )


def test_shared_legend_belongs_to_the_figure():
    fig, axm = create_figure(figsize=("0.5", "0.5"))
    ax = axm.next()

    legend = add_shared_model_legend(fig, ["Casanovo", "AlphaNovo"])

    assert fig.legends == [legend]
    assert ax.get_legend() is None
    assert [text.get_text() for text in legend.get_texts()] == ["AlphaNovo", "Casanovo"]
    plt.close(fig)


def test_status_legend_is_separate_from_model_identity():
    fig, _ = create_figure(figsize=("0.5", "0.5"))

    model_legend = add_shared_model_legend(fig, ["AlphaNovo"])
    status_legend = add_status_legend(
        fig,
        ["missing", "not_applicable", "partial"],
        loc="outside upper right",
    )

    assert fig.legends == [model_legend, status_legend]
    assert [text.get_text() for text in status_legend.get_texts()] == [
        "No result",
        "Not applicable",
        "Partial coverage",
    ]
    plt.close(fig)


def test_missing_marks_use_only_status_glyphs():
    fig, axm = create_figure(figsize=("0.5", "0.5"))
    ax = axm.next()

    draw_missing_mark(ax, 0.2, 0.4, "missing")
    draw_missing_mark(ax, 0.6, 0.8, "not_applicable")

    assert [text.get_text() for text in ax.texts] == ["\N{MULTIPLICATION SIGN}", "—"]
    assert all(to_rgba(text.get_color()) == pytest.approx(to_rgba(MISSING_GLYPH_COLOR)) for text in ax.texts)
    plt.close(fig)


def test_export_bundle_writes_editable_and_preview_formats(tmp_path: Path):
    fig, _ = create_figure(figsize=("0.5", "0.5"))

    paths = export_figure_bundle(fig, "example", tmp_path)

    assert set(paths) == {"pdf", "png"}
    assert all(path.exists() and path.stat().st_size for path in paths.values())
    plt.close(fig)


def test_species_race_uses_expected_species_rows_and_only_finite_marks(real_only_table: pd.DataFrame):
    assert hasattr(publication_figures, "plot_species_race")
    intervals = pd.DataFrame(
        [
            {
                "model": "AlphaNovo",
                "dataset": "five_deleaked",
                "species": "a_species",
                "metric": "pep_recall",
                "ci_low": 0.5,
                "ci_high": 0.6,
            }
        ]
    )
    fig = publication_figures.plot_species_race(
        real_only_table,
        "pep_recall",
        "five_deleaked",
        species_order=("c_species", "b_species", "a_species"),
        intervals=intervals,
    )
    ax = fig.axes[0]
    offsets = np.concatenate([collection.get_offsets() for collection in ax.collections])

    assert [tick.get_text() for tick in ax.get_yticklabels()] == ["c species", "b species", "a species"]
    assert np.isfinite(offsets).all()
    assert not any(text.get_text() in {"\N{MULTIPLICATION SIGN}", "—", "1/3"} for text in ax.texts)
    assert ax.get_xlim() == pytest.approx((0.0, 1.0))
    segments = [
        segment
        for collection in ax.collections
        if hasattr(collection, "get_segments")
        for segment in collection.get_segments()
    ]
    assert any(np.allclose(segment[:, 0], [0.5, 0.6]) for segment in segments)
    assert "reference spectra" in ax.get_xlabel()
    plt.close(fig)


def test_species_race_splits_75_ordered_strata_into_aligned_journal_pages():
    species_order = [f"stratum_{index:02d}_with_a_long_annotation_label" for index in range(74, -1, -1)]
    rows = []
    intervals = []
    for source_index, species in enumerate(reversed(species_order)):
        for model, value in (("AlphaNovo", 0.6), ("Casanovo", 0.3)):
            observed = model == "AlphaNovo" or source_index < 35
            rows.append(
                {
                    "model": model,
                    "dataset": "ptm_holdout",
                    "species": species,
                    "pep_recall": value if observed else np.nan,
                    "status_pep_recall": "observed" if observed else "missing",
                }
            )
        rows.append(
            {
                "model": "ModaNovo",
                "dataset": "ptm_holdout",
                "species": species,
                "pep_recall": np.nan,
                "status_pep_recall": "missing",
            }
        )
        intervals.append(
            {
                "model": "AlphaNovo",
                "dataset": "ptm_holdout",
                "species": species,
                "metric": "pep_recall",
                "ci_low": 0.10 + source_index / 1000,
                "ci_high": 0.105 + source_index / 1000,
            }
        )

    figures = publication_figures.plot_species_race(
        pd.DataFrame(rows),
        "pep_recall",
        "ptm_holdout",
        species_order=species_order,
        intervals=pd.DataFrame(intervals),
    )
    assert isinstance(figures, list)
    try:
        plotted_species = []
        for page_index, figure in enumerate(figures, start=1):
            assert figure.get_size_inches()[1] * 25.4 <= plot_settings.max_figure_height_mm
            assert [text.get_text() for text in figure.legends[0].get_texts()] == ["AlphaNovo", "Casanovo"]
            assert any(f"page {page_index}/{len(figures)}" in text.get_text() for text in figure.texts)
            assert any(
                "Cell-wide availability · Partial · Casanovo 35/75 strata" in text.get_text() for text in figure.texts
            )
            ax = figure.axes[0]
            page_labels = [tick.get_text().replace(" ", "_") for tick in ax.get_yticklabels()]
            plotted_species.extend(page_labels)
            expected_intervals = {
                species: (0.10 + int(species.split("_")[1]) / 1000, 0.105 + int(species.split("_")[1]) / 1000)
                for species in page_labels
            }
            interval_segments = [
                tuple(segment[:, 0])
                for collection in ax.collections
                if hasattr(collection, "get_segments")
                for segment in collection.get_segments()
                if max(segment[:, 0]) < 0.3
            ]
            assert sorted(interval_segments) == pytest.approx(sorted(expected_intervals.values()))
            assert all(
                max(collection.get_linewidths()) <= plot_settings.linewidths["large"]
                for collection in ax.collections
                if hasattr(collection, "get_linewidths") and len(collection.get_linewidths())
            )
        assert plotted_species == species_order
        assert len(plotted_species) == len(set(plotted_species)) == 75
    finally:
        for figure in figures:
            plt.close(figure)


def test_species_race_rejects_duplicate_explicit_order(real_only_table: pd.DataFrame):
    with pytest.raises(ValueError, match="each expected species exactly once"):
        publication_figures.plot_species_race(
            real_only_table,
            "pep_recall",
            "five_deleaked",
            species_order=("a_species", "a_species", "c_species"),
        )


def test_species_race_precision_names_emitted_prediction_denominator():
    table = pd.DataFrame(
        [
            {
                "model": "AlphaNovo",
                "dataset": "cell",
                "species": "species",
                "pep_precision": 0.5,
                "status_pep_precision": "observed",
            }
        ]
    )

    fig = publication_figures.plot_species_race(table, "pep_precision", "cell")

    assert "emitted predictions" in fig.axes[0].get_xlabel()
    plt.close(fig)


def test_species_race_reports_missingness_once_in_header_and_legend_is_observed_only():
    rows = []
    for species_index, species in enumerate(("a", "b", "c")):
        for model, n_observed, unavailable_status in (
            ("AlphaNovo", 3, "missing"),
            ("Casanovo", 1, "missing"),
            ("ModaNovo", 0, "missing"),
            ("RNoVA", 0, "not_evaluated"),
        ):
            observed = species_index < n_observed
            rows.append(
                {
                    "model": model,
                    "dataset": "five_deleaked",
                    "species": species,
                    "fdr_recall": 0.6 + 0.02 * species_index if observed else np.nan,
                    "status_fdr_recall": "observed" if observed else unavailable_status,
                }
            )
    table = pd.DataFrame(rows)

    assert hasattr(publication_figures, "availability_header")
    assert hasattr(publication_figures, "plot_species_race")
    header, observed_models = publication_figures.availability_header(table, "fdr_recall", "five_deleaked")
    fig = publication_figures.plot_species_race(table, "fdr_recall", "five_deleaked")

    assert header == ("Partial · Casanovo 1/3 species\nNo result · ModaNovo\nNot evaluated by policy · RNoVA")
    assert observed_models == {"AlphaNovo", "Casanovo"}
    assert any(text.get_text() == header for text in fig.texts)
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["AlphaNovo", "Casanovo"]
    assert not any(text.get_text() in {"\N{MULTIPLICATION SIGN}", "—"} for ax in fig.axes for text in ax.texts)
    plt.close(fig)


def test_landscape_uses_only_complete_headline_aggregates(real_only_table: pd.DataFrame):
    fig = plot_benchmark_landscape(real_only_table)
    partial_ax = fig.axes[0]
    scatter_offsets = np.concatenate([collection.get_offsets() for collection in partial_ax.collections])
    partial_annotations = [text for text in partial_ax.texts if text.get_text() == "1/3"]

    assert [ax.get_title() for ax in fig.axes] == [DISPLAY_LABELS[cell] for cell in HEADLINE_CELLS]
    assert all(not patch.get_hatch() for ax in fig.axes for patch in ax.patches)
    assert not np.isclose(scatter_offsets[:, 1], 1.0).any()
    assert len(partial_annotations) == 1
    assert any(
        text.get_text() == "1/3" and text.get_position() == pytest.approx((0.03, 1.0)) for text in partial_ax.texts
    )
    assert not any(
        text.get_text() == "\N{MULTIPLICATION SIGN}" and text.get_position() == pytest.approx((0.03, 1.0))
        for text in partial_ax.texts
    )
    assert any(text.get_text() == "\N{MULTIPLICATION SIGN}" for ax in fig.axes for text in ax.texts)
    assert len(fig.legends) == 2
    assert [text.get_text() for text in fig.legends[1].get_texts()] == ["No result", "Partial coverage"]
    assert all(ax.get_legend() is None for ax in fig.axes)
    plt.close(fig)


def test_challenging_generalization_pairs_recall_with_neutral_regime_context(
    real_only_table: pd.DataFrame, coverage: pd.DataFrame
):
    fig = plot_challenging_generalization(real_only_table, coverage)

    assert len(fig.axes) == 2
    context_ax = fig.axes[1]
    assert context_ax.get_xlabel() == "Sequence coverage"
    assert context_ax.get_xlim() == pytest.approx((0.0, 1.0))
    digest_texts = [text for text in context_ax.texts if text.get_text() in {"tryptic", "non-tryptic", "phospho-rich"}]
    assert {text.get_text() for text in digest_texts} == {"tryptic", "non-tryptic", "phospho-rich"}
    assert all(text.get_bbox_patch() is not None and text.get_bbox_patch().get_alpha() == 1.0 for text in digest_texts)
    assert len([artist for artist in context_ax.collections if artist.get_gid() == "sequence-coverage-violin"]) == 3
    assert len([artist for artist in context_ax.collections if artist.get_gid() == "sequence-coverage-iqr"]) == 3
    assert len([artist for artist in context_ax.collections if artist.get_gid() == "sequence-coverage-median"]) == 3
    violin_faces = [
        artist.get_facecolor()[0] for artist in context_ax.collections if artist.get_gid() == "sequence-coverage-violin"
    ]
    assert all(face == pytest.approx(violin_faces[0]) for face in violin_faces)
    assert np.array_equal(fig.axes[0].get_yticks(), context_ax.get_yticks())
    assert len(fig.legends) == 1
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["AlphaNovo", "Casanovo", "RNoVA"]
    assert "Partial · Casanovo 1/3 species" in fig._suptitle.get_text()
    assert not any(text.get_text() in {"\N{MULTIPLICATION SIGN}", "—"} for ax in fig.axes for text in ax.texts)
    assert all(ax.get_legend() is None for ax in fig.axes)
    plt.close(fig)


def test_challenging_generalization_retains_species_missing_quality(
    real_only_table: pd.DataFrame, coverage: pd.DataFrame
):
    coverage = coverage[coverage["species"].ne("b_species")]

    fig = plot_challenging_generalization(real_only_table, coverage)
    labels = [tick.get_text() for tick in fig.axes[0].get_yticklabels()]

    assert set(labels) == {"a species", "b species", "c species"}
    assert "No scorable sequence coverage · b species" in fig._suptitle.get_text()
    assert len([artist for artist in fig.axes[1].collections if artist.get_gid() == "sequence-coverage-violin"]) == 2
    assert not any(text.get_text() == "\N{MULTIPLICATION SIGN}" for text in fig.axes[1].texts)
    plt.close(fig)


def test_challenging_generalization_mean_bars_remain_available_as_supplement(
    real_only_table: pd.DataFrame, quality: pd.DataFrame
):
    fig = plot_challenging_generalization_means(real_only_table, quality)

    assert len(fig.axes[1].patches) == 3
    assert fig.axes[1].get_xlabel() == "Sequence coverage"
    assert fig.axes[1].get_xlim() == pytest.approx((0.0, 1.0))
    plt.close(fig)


def test_challenging_generalization_preserves_established_test_species_order():
    species = (
        "n_crassa",
        "chromera_velia",
        "oryzias_latipes",
        "phaeodactylum_tricornutum",
    )
    table = pd.DataFrame(
        [
            {
                "model": "AlphaNovo",
                "dataset": "five_deleaked",
                "species": name,
                "pep_recall": 0.5,
                "status_pep_recall": "observed",
            }
            for name in reversed(species)
        ]
    )
    coverage = pd.DataFrame(
        [
            {
                "species": name,
                "sequence_coverage": value,
                "is_tryptic": True,
                "is_phospho": False,
            }
            for name, value in zip(species, [0.9, 0.8, 0.2, 0.7], strict=True)
            for _ in range(3)
        ]
    )

    fig = plot_challenging_generalization(table, coverage)

    assert [tick.get_text() for tick in fig.axes[0].get_yticklabels()] == [name.replace("_", " ") for name in species]
    plt.close(fig)


def test_pr_panel_splits_into_one_stack_per_dataset_pair(pr_frames):
    figures = plot_precision_recall_panel(pr_frames)

    assert len(figures) == len(PR_COMPARISON_ROWS)
    titles = []
    for fig, row in zip(figures, PR_COMPARISON_ROWS, strict=True):
        data_axes = [ax for ax in fig.axes if ax.get_visible()]
        assert len(data_axes) == len(row)
        titles.extend(ax.get_title() for ax in data_axes)
        assert len(fig.legends) == 1
        assert all(ax.get_legend() is None for ax in data_axes)
        assert all(ax.get_box_aspect() == pytest.approx(1.0) for ax in data_axes)
        # One shared limit across the split stacks keeps them comparable.
        assert all(ax.get_xlim() == pytest.approx((0.0, 0.6)) for ax in data_axes)
        assert all(ax.get_ylim() == pytest.approx((0.0, 1.0)) for ax in data_axes)
        positions = [ax.get_position() for ax in data_axes]
        for left, right in pairwise(positions):
            assert left.x0 < right.x0
            assert left.y0 == pytest.approx(right.y0)
    assert titles == [DISPLAY_LABELS[cell] for cell in PR_COMPARISON_CELLS]
    for fig in figures:
        plt.close(fig)


def test_singleton_precision_stack_uses_a_compact_complete_canvas(pr_frames):
    curve = pr_frames["nine_species"]["AlphaNovo"]
    frames = {"nine_species": {model: curve.copy() for model in MODEL_ORDER[:12]}}
    fig = plot_precision_recall_panel(frames)[1]
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    rows, columns = np.nonzero(np.any(pixels[..., :3] < 250, axis=2))
    fractions = (
        (columns.max() - columns.min() + 1) / pixels.shape[1],
        (rows.max() - rows.min() + 1) / pixels.shape[0],
    )

    assert fig.get_size_inches()[0] * 25.4 in plot_settings.preset_sizes.values()
    assert fig.get_size_inches()[0] * 25.4 < plot_settings.preset_sizes["double"]
    assert min(fractions) >= 0.92
    plt.close(fig)


def test_every_precision_stack_fits_natures_height_ceiling(pr_frames):
    figures = [*plot_precision_recall_panel(pr_frames), *plot_precision_coverage_panel(pr_frames)]

    assert figures
    assert all(fig.get_size_inches()[1] * 25.4 <= plot_settings.max_figure_height_mm for fig in figures)
    for fig in figures:
        plt.close(fig)


def test_precision_coverage_panel_uses_full_spectrum_axis():
    frame = pd.DataFrame(
        {
            "is_correct": [True, False],
            "score": [0.9, 0.1],
        }
    )
    frame.attrs["n_total"] = 4

    figures = plot_precision_coverage_panel({"five_leaked": {"AlphaNovo": frame}})
    data_axes = [ax for fig in figures for ax in fig.axes if ax.get_visible()]
    drawn = [ax for ax in data_axes if ax.lines]

    assert all(ax.get_xlim() == pytest.approx((0.0, 1.0)) for ax in data_axes)
    assert max(drawn[0].lines[0].get_xdata()) == pytest.approx(0.5)
    assert data_axes[-1].get_xlabel() == "Coverage"
    for fig in figures:
        plt.close(fig)


@pytest.mark.parametrize(
    "builder",
    [plot_species_precision_coverage_panel, plot_species_precision_recall_panel],
)
def test_species_precision_panels_group_species_and_share_full_percentage_axes(builder):
    curve = pd.DataFrame(
        {
            "recall": [0.5, 0.25],
            "coverage": [0.5, 0.25],
            "precision": [0.5, 1.0],
            "threshold": [0.1, 0.9],
        }
    )
    curve.attrs["n_total"] = 4
    frames = {
        "species_a": {"AlphaNovo": curve.copy()},
        "species_b": {"AlphaNovo": curve.copy()},
    }

    figures = builder(
        frames,
        "five_leaked",
        ["species_a", "species_b"],
        [("Non-tryptic", ["species_b"]), ("Tryptic", ["species_a"])],
    )
    assert len(figures) == 1
    axes = [ax for ax in figures[0].axes if ax.get_visible()]

    assert [ax.get_title().splitlines()[0] for ax in axes] == ["Non-tryptic", "Tryptic"]
    assert all("$N$ = 4 spectra" in ax.get_title() for ax in axes)
    assert all(ax.get_xlim() == pytest.approx((0.0, 1.0)) for ax in axes)
    assert all(ax.get_ylim() == pytest.approx((0.0, 1.0)) for ax in axes)
    plt.close(figures[0])


@pytest.mark.parametrize("builder", [plot_species_precision_coverage_panel, plot_species_precision_recall_panel])
def test_nine_species_precision_uses_one_three_by_three_atlas(builder):
    curve = pd.DataFrame(
        {
            "recall": [0.5, 0.25],
            "coverage": [0.5, 0.25],
            "precision": [0.5, 1.0],
            "threshold": [0.1, 0.9],
        }
    )
    curve.attrs["n_total"] = 100
    species_order = [f"species_{index}" for index in range(9)]
    frames = {species: {"AlphaNovo": curve.copy()} for species in species_order}

    figures = builder(frames, "nine_species", species_order)
    try:
        assert len(figures) == 1
        fig = figures[0]
        fig.set_dpi(plot_settings.resolution["dpi"])
        fig.canvas.draw()
        axes = [ax for ax in fig.axes if ax.get_visible()]
        assert len(axes) == 9
        assert len({round(ax.get_position().x0, 6) for ax in axes}) == 3
        assert len({round(ax.get_position().y0, 6) for ax in axes}) == 3
        assert len(fig.legends) == 1
        assert [text.get_text() for text in fig.legends[0].get_texts()] == ["AlphaNovo"]
        assert all("100%" not in {label.get_text() for label in ax.get_xticklabels()} for ax in axes[-3:-1])
        assert axes[-1].get_xticklabels()[-1].get_text() == "100%"
        assert fig.get_size_inches()[0] * 72 == pytest.approx(259)
        assert fig.get_size_inches()[1] * 25.4 <= plot_settings.max_figure_height_mm
        renderer = fig.canvas.get_renderer()
        for ax in axes:
            assert ax.get_position().width * fig.get_size_inches()[0] * 72 == pytest.approx(67)
            assert ax.get_xlim() == pytest.approx((0.0, 1.0))
            assert ax.get_ylim() == pytest.approx((0.0, 1.0))
            for label in ax.get_xticklabels():
                bounds = label.get_window_extent(renderer)
                assert fig.bbox.x0 <= bounds.x0 < bounds.x1 <= fig.bbox.x1
                assert fig.bbox.y0 <= bounds.y0 < bounds.y1 <= fig.bbox.y1
    finally:
        for figure in figures:
            plt.close(figure)


@pytest.mark.parametrize(
    "builder",
    [plot_regime_precision_coverage_panel, plot_regime_precision_recall_panel],
)
def test_regime_precision_panels_show_one_pooled_non_tryptic_curve(builder):
    curve = pd.DataFrame(
        {
            "recall": [0.5, 0.25],
            "coverage": [0.5, 0.25],
            "precision": [0.5, 1.0],
            "threshold": [0.1, 0.9],
            "recall_precision_ci_low": [0.4, 0.9],
            "recall_precision_ci_high": [0.6, 1.0],
            "coverage_precision_ci_low": [0.4, 0.9],
            "coverage_precision_ci_high": [0.6, 1.0],
        }
    )
    curve.attrs["n_total"] = 6
    curve.attrs["bootstrap_method"] = "species-stratified spectrum bootstrap"
    curve.attrs["bootstrap_replicates"] = 200
    curve.attrs["bootstrap_confidence_level"] = 0.95
    frames = {
        "Non-tryptic": {"AlphaNovo": curve.copy()},
        "Tryptic": {"AlphaNovo": curve.copy()},
    }

    figures = builder(
        frames,
        "five_deleaked",
        [("Non-tryptic", ["species_a", "species_b"]), ("Tryptic", ["species_c"])],
    )
    assert len(figures) == 1
    axes = [ax for ax in figures[0].axes if ax.get_visible()]

    assert [ax.get_title().splitlines()[0] for ax in axes] == ["Non-tryptic", "Tryptic"]
    assert axes[0].get_title().splitlines()[1] == "(2 species)"
    assert all("$N$ = 6 spectra" in ax.get_title() for ax in axes)
    assert all(len(ax.collections) == 1 for ax in axes)
    fig = figures[0]
    # Each exported atlas owns the model key needed to read it in isolation.
    assert fig._suptitle is None
    assert len(fig.legends) == 1
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["AlphaNovo"]
    plt.close(fig)


def test_pr_panel_preserves_internal_nan_break_and_adds_no_prediction_origin():
    curve = pd.DataFrame(
        {
            "recall": [0.1, 0.4, np.nan, 0.8],
            "precision": [1.0, 0.9, np.nan, 0.6],
        }
    )

    figures = plot_precision_recall_panel({"five_leaked": {"AlphaNovo": curve}})
    line = figures[0].axes[0].lines[0]

    np.testing.assert_array_equal(line.get_xdata(), np.array([0.0, 0.1, 0.4, np.nan, 0.8]))
    np.testing.assert_array_equal(line.get_ydata(), np.array([1.0, 1.0, 0.9, np.nan, 0.6]))
    for fig in figures:
        plt.close(fig)


@pytest.mark.parametrize("plot_panel", [plot_precision_recall_panel, plot_precision_coverage_panel])
def test_precision_curves_are_continuous_and_shared_legend_retains_model_markers(plot_panel):
    curve = pd.DataFrame({"recall": [0.1, 0.5], "coverage": [0.2, 0.8], "precision": [1.0, 0.6]})
    figures = plot_panel({"five_leaked": {name: curve.copy() for name in CANONICAL_NAMES}})
    try:
        fig = figures[0]
        fig.canvas.draw()
        expected = {baseline_color(name): MODEL_MARKERS[name] for name in CANONICAL_NAMES}
        assert {
            to_rgba(line.get_color()): (line.get_linestyle(), line.get_marker()) for line in fig.axes[0].lines
        } == dict.fromkeys(expected, ("-", "None"))
        assert {
            to_rgba(handle.get_color()): handle.get_marker() for handle in fig.legends[0].legend_handles
        } == expected
    finally:
        for fig in figures:
            plt.close(fig)


def test_pr_panel_labels_validated_spectrum_count_and_percentage_axes():
    curve = pd.DataFrame({"recall": [0.5, 0.1], "precision": [0.5, 1.0]})
    curve.attrs["n_total"] = 5_908

    figures = plot_precision_recall_panel({"five_deleaked": {"AlphaNovo": curve}})
    ax = figures[0].axes[1]

    assert "$N$ = 5,908 spectra" in ax.get_title()
    assert ax.xaxis.get_major_formatter()(0.5) == "50%"
    assert ax.yaxis.get_major_formatter()(1.0) == "100%"
    for fig in figures:
        plt.close(fig)


def test_export_freezes_layout_with_legends_and_tick_labels_inside_canvas(
    tmp_path: Path,
    real_only_table: pd.DataFrame,
    coverage: pd.DataFrame,
):
    fig = plot_challenging_generalization(real_only_table, coverage)

    export_figure_bundle(fig, "challenge", tmp_path)
    fig.canvas.draw()
    canvas = fig.bbox
    artists = [*fig.legends, *fig.axes[0].get_yticklabels()]

    assert fig.get_layout_engine() is None
    for artist in artists:
        bounds = artist.get_window_extent(fig.canvas.get_renderer())
        assert bounds.x0 >= canvas.x0
        assert bounds.y0 >= canvas.y0
        assert bounds.x1 <= canvas.x1
        assert bounds.y1 <= canvas.y1
    plt.close(fig)


def test_availability_matrix_is_categorical_and_discloses_partial_coverage(real_only_table: pd.DataFrame):
    fig = plot_availability_matrix(real_only_table)
    ax = fig.axes[0]

    assert any(text.get_text() == "1/3" for text in ax.texts)
    assert any(text.get_text() == "\N{MULTIPLICATION SIGN}" for text in ax.texts)
    assert ax.images[0].get_cmap().name == "benchmark_availability"
    plt.close(fig)


def test_availability_matrix_distinguishes_policy_exclusion_from_missing_and_not_applicable():
    table = pd.DataFrame(
        [
            {
                "model": "RNoVA",
                "dataset": "five_deleaked",
                "species": "species_a",
                "fdr_recall": np.nan,
                "status_fdr_recall": "not_evaluated",
            }
        ]
    )

    fig = plot_availability_matrix(table, metric="fdr_recall")

    assert [text.get_text() for text in fig.axes[0].texts] == ["\N{LOZENGE}"]
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "observed",
        "Partial coverage",
        "No result",
        "Not evaluated by policy",
        "Not applicable",
    ]
    plt.close(fig)


def test_report_export_preserves_hierarchy_metadata(monkeypatch, tmp_path):

    paths = {suffix: tmp_path / f"figure.{suffix}" for suffix in ("pdf", "png")}
    monkeypatch.setattr(report, "export_figure_bundle", lambda *_args: paths)
    monkeypatch.setattr(report.plt, "close", lambda _figure: None)

    record = report._export_record(
        object(),
        tmp_path,
        filename="gallery_cell_species_a_pep_recall",
        slug="cell-species-a-pep-recall",
        title="Title",
        question="Question?",
        takeaway="Takeaway.",
        interpretation="Interpretation.",
        caveat="Caveat.",
        alt="Alternative text.",
        section="supplement",
        dataset="cell",
        species="species_a",
        metric="pep_recall",
        variant="model-bars",
    )

    assert record.paths == paths
    assert (record.dataset, record.species, record.metric, record.variant) == (
        "cell",
        "species_a",
        "pep_recall",
        "model-bars",
    )
