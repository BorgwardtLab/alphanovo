"""Tests for the manuscript figure infrastructure."""

import io
import xml.etree.ElementTree as ET
from unittest import mock

import matplotlib.pyplot as plt
import pytest
from matplotlib import font_manager

from alphanovo.utils.figures import fonts
from alphanovo.utils.figures.bands import validate_stroke_widths
from alphanovo.utils.figures.baselines import BASELINE_COLORS, CANONICAL_NAMES, baseline_color, baseline_hex
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from alphanovo.utils.figures.fonts import MANUSCRIPT_FONT_FAMILY
from experiments.immunopeptidomics.shared.panel_style import MODEL_ORDER, count_backdrop, model_color


def test_all_models_have_colors():
    for m in [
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
    ]:
        assert m in BASELINE_COLORS
        assert len(BASELINE_COLORS[m]) == 4


def test_every_model_has_a_distinct_colour():
    """Two models sharing a hue is indistinguishable from a plotting bug in a finished panel."""
    assigned = [baseline_hex(name) for name in CANONICAL_NAMES]

    assert len(set(assigned)) == len(assigned), f"duplicate baseline colours: {sorted(assigned)}"


def test_model_name_spellings_resolve_to_one_colour():
    """Panels now spell every model one way, but the registry stays spelling-insensitive.

    The HLA panels once printed CasaNovo/Modanovo while the species panels printed Casanovo/ModaNovo,
    so one model reached print in two spellings. The text is unified; normalization is kept because it
    is what stops a re-divergence from silently costing a model its colour.
    """
    for left, right in (("Casanovo", "CasaNovo"), ("ModaNovo", "Modanovo"), ("RNoVA", "RNovA")):
        assert baseline_color(left) == baseline_color(right), f"{left} and {right} disagree"
    # InstaNovo+ is a different model from InstaNovo, so normalization must NOT fold them together.
    assert baseline_color("InstaNovo") != baseline_color("InstaNovo+")


def test_unregistered_model_raises_instead_of_defaulting():
    """A silently grey series in a finished panel reads as a real result, so this must be loud."""
    with pytest.raises(KeyError):
        baseline_color("NotARealModel")


def test_hla_panels_resolve_the_same_registry_as_benchmark_panels():
    """The HLA family must draw from the registry palette exactly, with no private assignment.

    Set equality both ways is the invariant that matters: it catches an extra hue invented locally
    AND two HLA models collapsing onto one colour, which is how InstaNovo and InstaNovo+ came to
    share ``#EE6677`` before the registries were merged.
    """
    hla_palette = {model_color(key) for key in MODEL_ORDER}

    assert hla_palette == {baseline_hex(name) for name in CANONICAL_NAMES}
    assert len(hla_palette) == len(MODEL_ORDER), "two HLA models resolve to the same colour"


def test_presets_expose_natures_published_column_widths():
    fig, _ = create_figure(figsize=("double", "single"))

    assert plot_settings.preset_sizes["single"] == 89.0
    assert plot_settings.preset_sizes["one_and_half"] == 136.0
    assert plot_settings.preset_sizes["double"] == 183.0
    assert plot_settings.page_depth_mm == 247.0
    # A figure has to leave room for its legend on the same page.
    assert plot_settings.max_figure_height_mm == 170.0
    assert fig.get_size_inches()[0] == pytest.approx(183.0 / 25.4)
    assert fig.get_size_inches()[1] == pytest.approx(89.0 / 25.4)
    plt.close(fig)


def test_fractional_presets_divide_the_double_column_measure():
    presets = plot_settings.preset_sizes

    assert presets["1"] == presets["double"]
    assert 2 * presets["0.5"] == pytest.approx(presets["1"])
    assert 4 * presets["0.25"] == pytest.approx(presets["1"])
    assert plot_settings.preset_sizes["0.63"] < plot_settings.preset_sizes["0.72"]
    assert plot_settings.preset_sizes["0.72"] < plot_settings.preset_sizes["0.75"]


def test_column_and_a_half_stays_inside_natures_published_band():
    assert 120.0 <= plot_settings.preset_sizes["one_and_half"] <= 136.0


def test_strokes_stay_inside_natures_printable_band():
    # Nature: line weights between 0.25 pt and 1 pt at final size, because
    # anything thinner than 0.25 pt can vanish in print.
    assert all(0.25 <= width <= 1.0 for width in plot_settings.linewidths.values())


def test_text_sizes_respect_natures_floor_and_ceiling():
    sizes = [
        *plot_settings.font_sizes.values(),
        *plot_settings.axes.values(),
        *plot_settings.legend.values(),
        plot_settings.panel_label["size"],
    ]

    assert all(5 <= size <= 7 for size in sizes)
    assert plot_settings.panel_label == {"size": plot_settings.font_sizes["large"], "weight": "bold", "style": "normal"}


def test_vector_count_labels_remain_editable_text():
    with plt.rc_context():
        fig, axes = create_figure(figsize=("single", "single"))
        ax = axes.next()
        count_backdrop(ax, [137, 389, 521])
        ax.set_ylabel("Recall")
        output = io.StringIO()
        try:
            fig.savefig(output, format="svg")
        finally:
            plt.close(fig)
    document = ET.fromstring(output.getvalue())  # noqa: S314 - SVG generated in this test, not external XML
    text = {"".join(element.itertext()) for element in document.iter("{http://www.w3.org/2000/svg}text")}

    assert {"Recall", "137", "389", "521"} <= text


def test_manuscript_family_resolves_to_an_installed_arimo_face():
    """The rcParam is a request. Panels embedded TeX Gyre Heros while the declaration said otherwise."""
    create_figure(figsize=("single", "single"))
    resolved = font_manager.findfont(font_manager.FontProperties(family=MANUSCRIPT_FONT_FAMILY))

    assert font_manager.get_font(resolved).family_name == MANUSCRIPT_FONT_FAMILY


def test_missing_face_raises_instead_of_substituting():
    """A silent fallback reaches print as DejaVu Sans and is caught only by auditing embedded fonts."""
    without_arimo = [font for font in font_manager.fontManager.ttflist if font.name != MANUSCRIPT_FONT_FAMILY]
    with (
        pytest.raises(AssertionError, match="is not installed"),
        mock.patch.object(font_manager.fontManager, "ttflist", without_arimo),
    ):
        fonts.assert_manuscript_font()


def test_rendered_text_never_exceeds_natures_ceiling():
    """Every unstyled text slot must land in 5-7 pt, not matplotlib's 10 pt default."""
    fig, axm = create_figure(figsize=("single", "single"))
    ax = axm.next()
    ax.plot([0, 1], [0, 1], label="AlphaNovo")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Peptide recall")
    ax.set_title("Nine species")
    figure_title = fig.suptitle("Four test species")
    ax.legend()
    fig.canvas.draw()

    rendered = [figure_title, ax.xaxis.label, ax.yaxis.label, ax.title, *ax.get_xticklabels(), *ax.get_yticklabels()]
    rendered += ax.get_legend().get_texts()
    assert all(5 <= text.get_fontsize() <= 7 for text in rendered if text.get_text())
    validate_stroke_widths(fig)
    plt.close(fig)


def test_default_figure_size_stays_inside_natures_envelope():
    """A figure built without an explicit figsize must still be submittable."""
    fig, _ = create_figure()
    width_mm, height_mm = (value * 25.4 for value in fig.get_size_inches())

    assert width_mm <= plot_settings.preset_sizes["double"]
    assert height_mm <= plot_settings.max_figure_height_mm
    plt.close(fig)
