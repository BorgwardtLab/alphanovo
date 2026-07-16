"""Tests for the shared figure toolkit (palettes, AxisManager, figure factory)."""

import matplotlib as mpl
import pytest

mpl.use("Agg")

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.colors import BaseColors, BasePalettes
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import AxisManager, create_figure, label_axes, save_figure


def test_palette_cycles_to_requested_length():
    assert len(BasePalettes.get("qualitative", n=12)) == 12
    assert len(BasePalettes.get("qualitative_spectral", n=4)) == 4
    assert len(BaseColors.get("red")) == 4


def test_baseline_colors_are_distinct_rgba():
    colors = list(BASELINE_COLORS.values())
    assert set(BASELINE_COLORS) == {"AlphaNovo", "InstaNovo", "CasaNovo", "PiPrimeNovo"}
    assert len({tuple(c) for c in colors}) == len(colors)


def test_create_figure_presets_scale_from_template_width():
    full_width_mm = 372 * 25.4 / 72.27

    assert plot_settings.preset_sizes == {
        "1": pytest.approx(full_width_mm),
        "0.75": pytest.approx(full_width_mm * 0.75),
        "0.5": pytest.approx(full_width_mm * 0.5),
        "0.25": pytest.approx(full_width_mm * 0.25),
    }

    fig, axm = create_figure(nrows=1, ncols=2, figsize=("1", "0.5"))
    width_in, height_in = fig.get_size_inches()
    assert width_in == pytest.approx(full_width_mm / 25.4)
    assert height_in == pytest.approx(full_width_mm * 0.5 / 25.4)
    assert (axm.rows, axm.cols) == (1, 2)


def test_create_figure_sets_editable_vector_fonttype():
    create_figure(figsize=(3, 3))
    assert mpl.rcParams["pdf.fonttype"] == 42
    assert mpl.rcParams["svg.fonttype"] == "none"


def test_create_figure_uses_computer_modern_serif():
    create_figure(figsize=(3, 3))
    assert mpl.rcParams["font.family"] == ["serif"]
    assert mpl.rcParams["mathtext.fontset"] == "cm"
    assert "Latin Modern Roman" in mpl.rcParams["font.serif"]


def test_axismanager_sequential_indexing_and_exhaustion():
    _, axm = create_figure(nrows=2, ncols=2, figsize=(4, 4))
    seen = [axm.next() for _ in range(4)]
    assert len({id(ax) for ax in seen}) == 4
    with pytest.raises(StopIteration):
        axm.next()
    assert axm[1, 1] is axm[3]
    assert isinstance(axm, AxisManager)


def test_axismanager_normalizes_single_axes():
    _, axm = create_figure(figsize=(3, 3))
    assert (axm.rows, axm.cols) == (1, 1)


def test_label_axes_draws_bold_enumeration():
    _, axm = create_figure(figsize=(3, 3))
    ax = axm.next()
    label_axes(ax, xlabel="m/z", ylabel="intensity", enumeration="a")
    assert [t.get_text() for t in ax.texts] == ["a"]


def test_save_figure_writes_vector_pdf(tmp_path):
    fig, axm = create_figure(figsize=(3, 3))
    axm.next().plot([0, 1, 2], [0, 1, 0])
    save_figure(fig, "panel.pdf", tmp_path)
    assert (tmp_path / "panel.pdf").exists()
