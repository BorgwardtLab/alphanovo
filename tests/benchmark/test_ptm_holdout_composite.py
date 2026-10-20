"""Invariants of the PTM-holdout tick labels and the unlettered composite's page budget.

Every defect these cover shipped once and was caught by looking at the PNG, not by a test: five
different modifications printed as an identical ``...@Any_N-term``, a row's tick stack running
through the next row's title, and names still ending in an ellipsis after the collision was fixed.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from experiments.benchmark import ptm_holdout_composite as composite
from experiments.benchmark import ptm_holdout_panels as panels
from experiments.benchmark.ptm_holdout_panels import (
    _capability_series,
    _decoder_modification_labels,
    _interval_bounds,
    coverage_labels,
    decoder_capability,
    filter_main_figure_models,
    measure_name_column_pt,
    measure_tick_band_pt,
    panel_legend_entries,
    stratum_labels,
)


@pytest.fixture
def n_terminal_modifications() -> list[str]:
    """Modifications whose site is longer than a tight label budget.

    ``Any_N-term`` is 10 characters, so a fixed-width truncation spends the whole budget on the
    site and erases the name that distinguishes them.
    """
    return [
        "Acetyl@Any_N-term",
        "TMT6plex@Any_N-term",
        "mTRAQ@Any_N-term",
        "Propionyl@Any_N-term",
        "Formyl@Any_N-term",
    ]


class TestFullModificationNames:
    """A tick label names one modification in full, or it names a chemistry the reader cannot read."""

    @pytest.fixture
    def strata_frame(self, n_terminal_modifications: list[str]) -> pd.DataFrame:
        """A frame whose slugs and display names differ, as the built cell's do."""
        return pd.DataFrame(
            {
                "stratum": [name.lower().replace("@", "_").replace("-", "_") for name in n_terminal_modifications],
                "modification": n_terminal_modifications,
            }
        )

    def test_labels_are_the_modification_verbatim(self, strata_frame: pd.DataFrame) -> None:
        labels = stratum_labels(strata_frame, list(strata_frame.stratum))
        assert labels == list(strata_frame.modification)

    def test_no_label_is_elided(self) -> None:
        # The 61-character `Pro->` substitution is the one that used to lose its stereochemistry to
        # a width budget. Height is spent on it instead; see `measure_tick_band_pt`.
        longest = "Pro->(1R,3S,5R)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P"
        frame = pd.DataFrame({"stratum": ["pro_azabicyclo_p"], "modification": [longest]})
        assert stratum_labels(frame, ["pro_azabicyclo_p"]) == [longest]

    def test_labels_match_what_the_axis_draws(self) -> None:
        # Strata are filesystem slugs while ticks show modification names, so measuring the slugs
        # would size the band on strings the figure never renders.
        frame = pd.DataFrame(
            {
                "stratum": ["dimethyl_2h_4_13c_2_any_n_term"],
                "modification": ["Dimethyl:2H(4)13C(2)@Any_N-term"],
            }
        )
        labels = stratum_labels(frame, ["dimethyl_2h_4_13c_2_any_n_term"])
        assert labels == ["Dimethyl:2H(4)13C(2)@Any_N-term"]


class TestModificationAliases:
    """Long axis labels stay compact while their chemistry remains explicit in the figure."""

    def test_axis_alias_and_key_share_one_stable_mapping(self) -> None:
        full_name = "Pro->(1R,3S,5R)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P"
        frame = pd.DataFrame({"stratum": ["pro_azabicyclo_p"], "modification": [full_name]})

        aliased = composite._aliased_frame(frame)

        assert stratum_labels(aliased, ["pro_azabicyclo_p"]) == ["M1"]
        assert composite._alias_entries(frame, ["pro_azabicyclo_p"]) == [("M1", full_name)]

    def test_alias_does_not_change_decoder_capability(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(composite.MODIFICATION_ALIASES, "Phospho@S", "PX")
        frame = pd.DataFrame({"stratum": ["phospho_s"], "modification": ["Phospho@S"]})

        aliased = composite._aliased_frame(frame)

        assert stratum_labels(aliased, ["phospho_s"]) == ["PX"]
        assert _decoder_modification_labels(aliased, ["phospho_s"]) == ["Phospho@S"]
        assert decoder_capability("instanovoplus", "Phospho@S") == "fixed"

    def test_alias_key_spells_out_the_full_name(self) -> None:
        full_name = "Pro->(1R,3S,5R)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P"
        fig = plt.figure()

        composite._draw_alias_key(fig, 300.0, [("M1", full_name)], 19.0)

        assert f"M1 = {full_name}" in [text.get_text() for text in fig.texts]
        plt.close(fig)


class TestMeasuredBands:
    """Bands are derived from the artists they hold, so content changes move them."""

    def test_tick_band_grows_with_label_length(self) -> None:
        short = measure_tick_band_pt(["GG@K"])
        long = measure_tick_band_pt(["GG@K", "Dimethyl:2H(4)13C(2)@Any_N-term"])
        assert long > short

    def test_tick_band_measures_the_widest_not_the_longest(self) -> None:
        # The face is proportional: taking the label with the most characters can under-measure.
        assert measure_tick_band_pt(["MMMMMMMMMM"]) > measure_tick_band_pt(["iiiiiiiiiii"])

    def test_name_column_grows_with_label_length(self) -> None:
        # The row-per-modification layout spends width on the same names the stacked layout spends
        # height on, and a pinned reservation clips the first name that outgrows it.
        assert measure_name_column_pt(["Glc-TA-Succinamide@Any_N-term"]) > measure_name_column_pt(["GG@K"])

    def test_title_band_covers_matplotlib_title_pad(self) -> None:
        # The gap between rows holds the next row's title; sizing it as bare breathing room ran a
        # tick stack through the title above it.
        band = composite.measure_title_band_pt(["AlphaNovo vs RNoVA, 1/3 (16 mods)"])
        assert band > mpl.rcParams["axes.titlepad"]


class TestMainFigureModelRoster:
    """Modification panels use the same competitor roster as the species/HLA benchmark composite."""

    def test_legacy_model_generations_are_removed(self) -> None:
        frame = pd.DataFrame(
            {
                "model": [
                    "AlphaNovo",
                    "InstaNovo",
                    "InstaNovo+",
                    "PiHelixNovo",
                    "PiHelixNovo2",
                ]
            }
        )

        filtered = filter_main_figure_models(frame)

        assert filtered.model.tolist() == ["AlphaNovo", "InstaNovo+", "PiHelixNovo2"]


class TestDecoderCapability:
    """Capability states come from decoder vocabularies, not from nonzero scores."""

    @pytest.mark.parametrize(
        ("model", "modification", "expected"),
        [
            ("alphanovo", "TMT6plex@K", "fixed"),
            ("rnova", "TMT6plex@K", "open"),
            ("casanovo", "Acetyl@Any_N-term", "fixed"),
            ("casanovo", "Phospho@S", "unsupported"),
            ("instanovoplus", "Phospho@S", "fixed"),
            ("instanovoplus", "GG@K", "unsupported"),
            ("instanovop", "Phospho@S", "fixed"),
            ("primenovoptm", "Phospho@S", "mass_only"),
            ("modanovo", "GG@K", "fixed"),
            ("modanovo", "TMT6plex@K", "unsupported"),
        ],
    )
    def test_pinned_decoder_support(self, model: str, modification: str, expected: str) -> None:
        assert decoder_capability(model, modification) == expected

    def test_unknown_model_fails_loudly(self) -> None:
        with pytest.raises(ValueError, match="no decoder capability contract"):
            decoder_capability("new_model", "Oxidation@M")

    def test_capability_composite_compares_only_representable_decoders(self) -> None:
        assert {"alphanovo", "rnova"} == composite.CAPABILITY_COMPARISON_MODELS


class TestCapabilityLegendAndMissingValues:
    """Every layout explains capability markers, and missing results stay marker-free."""

    def test_missing_value_stays_nan_in_every_capability_series(self) -> None:
        values = np.array([np.nan, 0.5])
        series = _capability_series("casanovo", ["Phospho@S", "Oxidation@M"], values)
        plotted = [state_values for _, _, _, state_values in series]

        assert len(plotted) == 2
        assert all(np.isnan(state_values[0]) for state_values in plotted)


class TestCoverageLabels:
    """A model missing strata must say so, or its number is read as the others' equal."""

    @pytest.fixture
    def uneven_coverage(self) -> pd.DataFrame:
        """Two models over three strata; one ran on all of them, one on a single stratum."""
        rows = [{"panel_key": "alphanovo", "stratum": slug} for slug in ("oxidation_m", "tmt6plex_k", "nitro_y")]
        rows.append({"panel_key": "pihelixnovo", "stratum": "oxidation_m"})
        return pd.DataFrame(rows)

    def test_partial_model_is_annotated(self, uneven_coverage: pd.DataFrame) -> None:
        labels = coverage_labels(uneven_coverage, ["pihelixnovo"], 3)
        assert "(1/3 strata)" in labels[0]

    def test_complete_model_is_not_annotated(self, uneven_coverage: pd.DataFrame) -> None:
        # The suffix has to be rare to carry meaning; annotating everything annotates nothing.
        labels = coverage_labels(uneven_coverage, ["alphanovo"], 3)
        assert "strata)" not in labels[0]

    def test_panel_legend_uses_only_drawn_strata(self, uneven_coverage: pd.DataFrame) -> None:
        scoped = uneven_coverage[uneven_coverage.stratum == "oxidation_m"]
        _, labels = panel_legend_entries(scoped, ["alphanovo", "pihelixnovo"])
        assert all("strata)" not in label for label in labels[:2])

    def test_absent_model_reports_zero(self, uneven_coverage: pd.DataFrame) -> None:
        labels = coverage_labels(uneven_coverage, ["casanovo"], 3)
        assert "(0/3 strata)" in labels[0]


def test_percentile_bounds_are_not_clipped_to_the_point():

    intervals = pd.DataFrame(
        {
            "panel_key": ["alphanovo"],
            "stratum": ["rare"],
            "pep_recall": [0.1],
            "pep_recall_lo": [0.2],
            "pep_recall_hi": [0.4],
            "interval_status": ["estimable"],
        }
    )
    bounds = _interval_bounds(intervals, "alphanovo", "pep_recall", ["rare"], np.array([0.1]))
    np.testing.assert_allclose(bounds[:, 0], [0.2, 0.4])
    with pytest.raises(ValueError, match="stale bootstrap points"):
        _interval_bounds(intervals, "alphanovo", "pep_recall", ["rare"], np.array([0.8]))


def test_non_estimable_bounds_are_unavailable_not_point_intervals():

    intervals = pd.DataFrame(
        {
            "panel_key": ["alphanovo"],
            "stratum": ["rare"],
            "pep_recall": [0.1],
            "pep_recall_lo": [np.nan],
            "pep_recall_hi": [np.nan],
            "interval_status": ["insufficient_units"],
        }
    )
    bounds = _interval_bounds(intervals, "alphanovo", "pep_recall", ["rare"], np.array([0.1]))
    assert np.isnan(bounds).all()
    intervals[["pep_recall_lo", "pep_recall_hi"]] = 0.1
    with pytest.raises(ValueError, match="non-estimable"):
        _interval_bounds(intervals, "alphanovo", "pep_recall", ["rare"], np.array([0.1]))


def test_standalone_ptm_data_and_model_status_key_are_separate(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        [
            {
                "panel_key": key,
                "stratum": stratum,
                "modification": modification,
                "short_metric": metric,
                "value": 0.5,
                "psms_emitted": 500,
            }
            for key in ("alphanovo", "modanovo")
            for stratum, modification in (("oxidation_m", "Oxidation@M"), ("nitro_y", "Nitro@Y"))
            for metric in panels.METRICS
        ]
    )
    with plt.rc_context():
        panels.apply_panel_style()
        figure, keys = panels._draw_standalone_panel(
            frame, "pep_recall", ["oxidation_m", "nitro_y"], None, "Peptide mass recall"
        )
        assert set(keys) == {"alphanovo", "modanovo"}
        assert not figure.legends
        assert all(axis.get_legend() is None for axis in figure.axes)
        assert {text.get_text() for axis in figure.axes for text in axis.texts} >= {"500"}
        path = panels.save_figure_formats(figure, tmp_path, "data")
        with Image.open(path) as image:
            np.testing.assert_allclose(image.size, figure.get_size_inches() * 300, atol=1)
        plt.close(figure)
        legend_path = panels.save_panel_legend(frame, keys, tmp_path, "key")
        with Image.open(legend_path) as image:
            pixels = np.asarray(image)
            ys, xs = np.where(pixels[:, :, :3].min(axis=2) < 240)
            assert (xs.max() - xs.min() + 1) / image.width >= 0.92
            assert (ys.max() - ys.min() + 1) / image.height >= 0.92


def test_assembled_ptm_page_has_no_letter_artists(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        [
            {
                "panel_key": "alphanovo",
                "stratum": stratum,
                "modification": modification,
                "short_metric": metric,
                "value": 0.5,
                "psms_emitted": 500,
            }
            for stratum, modification in (("nitro_y", "Nitro@Y"), ("nitro_s", "Nitro@S"), ("nitro_t", "Nitro@T"))
            for metric in panels.METRICS
        ]
    )
    with plt.rc_context():
        panels.apply_panel_style()
        rows = composite.row_specs(frame, per_row=1, family="capability")
        assert [stratum for strata, _ in rows for stratum in strata] == panels.ordered_strata(frame, "capability")
        bands = [panels.measure_tick_band_pt(panels.stratum_labels(frame, strata)) for strata, _ in rows]
        title_band = composite.measure_title_band_pt([rows[0][1]])
        legend_height = composite._measure_legend_height_pt(frame, None, performance_only=True)
        figure, _, _ = composite._draw_page(
            frame,
            None,
            rows,
            bands,
            list(panels.METRICS),
            title_band,
            [],
            performance_only=True,
            legend_height_pt=legend_height,
        )
        assert not any(text.get_gid() and text.get_gid().startswith("panel-label-") for text in figure.texts)
        assert not any(text.get_text() in tuple("abcdefghijklmnopqrstuvwxyz") for text in figure.texts)
        composite.save_figure_formats(figure, tmp_path, "unlettered")
        titles = [axis.get_title() for axis in figure.axes if axis.get_title()]
        assert len(titles) == 6
        assert all("AlphaNovo" in title for title in titles)
        plt.close(figure)


class TestPageBudget:
    """The page is sized and populated in one pass, and refuses to exceed the artwork ceiling."""

    @pytest.mark.parametrize(
        ("models", "caption"),
        [(["alphanovo"], "AlphaNovo (1 mods)"), (["alphanovo", "rnova"], "AlphaNovo vs RNoVA (1 mods)")],
    )
    def test_capability_caption_names_only_available_results(self, models: list[str], caption: str) -> None:
        frame = pd.DataFrame(
            {
                "stratum": ["nitro_y"] * len(models),
                "modification": ["Nitro@Y"] * len(models),
                "psms_emitted": [3000] * len(models),
                "short_metric": ["pep_recall"] * len(models),
                "panel_key": models,
            }
        )

        assert composite.row_specs(frame, family="capability")[0][1] == caption

    def test_short_rows_share_one_page(self) -> None:
        assert composite.paginate([40.0, 40.0], 13.0, 19.0) == [[0, 1]]

    def test_tall_bands_get_another_page_rather_than_a_squashed_axis(self) -> None:
        # The answer to "these names need a 140 pt tick band" is a second sheet, never a shorter
        # name: every page still leaves each row at least MIN_ROW_H_PT of plot height.
        bands = [140.0] * 3
        pages = composite.paginate(bands, 13.0, 19.0)
        assert [index for page in pages for index in page] == [0, 1, 2]
        assert len(pages) > 1
        for page in pages:
            assert composite.row_height_pt([bands[index] for index in page], 13.0, 19.0) >= composite.MIN_ROW_H_PT

    def test_a_row_that_cannot_fit_alone_raises(self) -> None:
        ceiling_pt = composite.MAX_FIGURE_HEIGHT_MM / 25.4 * composite.POINTS_PER_INCH
        with pytest.raises(ValueError, match="row-per-modification"):
            composite.paginate([ceiling_pt], 13.0, 19.0)
