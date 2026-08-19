"""Contracts of the redrawn dark-immunopeptidome panels.

The repository does not carry the published workbook, so these tests exercise the
derivations and the panel geometry instead of the rendered figures.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from alphanovo.utils.figures.defaults import COLUMN_WIDTHS_MM, MAX_FIGURE_HEIGHT_MM
from figures.dark_immunopeptidome.data import AMINO_ACIDS, BINDER_LOG2FC_THRESHOLD, binder_motifs
from figures.dark_immunopeptidome.logo import information_matrix
from figures.dark_immunopeptidome.panels import PANEL_SIZES_MM, _significance_stars, render_panel

MM_PER_INCH = 25.4


@pytest.fixture(autouse=True)
def _headless_backend():
    """Render off-screen. Window backends snap the canvas and change panel sizes."""
    plt.switch_backend("Agg")
    yield
    plt.close("all")


@pytest.fixture
def screen() -> pd.DataFrame:
    """A minimal library screen straddling the binder threshold at every length."""
    rows = [
        ("AAAAAAAAA", 9, BINDER_LOG2FC_THRESHOLD + 0.1),
        ("CCCCCCCCC", 9, BINDER_LOG2FC_THRESHOLD + 0.5),
        ("DDDDDDDDD", 9, BINDER_LOG2FC_THRESHOLD),
        ("EEEEEEEEEE", 10, BINDER_LOG2FC_THRESHOLD + 0.2),
        ("FFFFFFFFFF", 10, BINDER_LOG2FC_THRESHOLD - 0.2),
        ("GGGGGGGGGGG", 11, BINDER_LOG2FC_THRESHOLD + 0.3),
    ]
    frame = pd.DataFrame(rows, columns=["peptide", "length", "weighted_log2fc"])
    frame["is_binder"] = frame["weighted_log2fc"] > BINDER_LOG2FC_THRESHOLD
    return frame


def test_binder_threshold_is_strict(screen: pd.DataFrame) -> None:
    """A peptide sitting exactly on the threshold is not a binder."""
    motifs = binder_motifs(screen)
    assert motifs[9] == ["AAAAAAAAA", "CCCCCCCCC"]
    assert motifs[10] == ["EEEEEEEEEE"]
    assert motifs[11] == ["GGGGGGGGGGG"]


def test_binder_motifs_only_returns_requested_lengths(screen: pd.DataFrame) -> None:
    """The function drops lengths outside the requested set instead of regrouping them."""
    assert binder_motifs(screen, lengths=(9,)) == {9: ["AAAAAAAAA", "CCCCCCCCC"]}


def test_information_matrix_saturates_on_a_conserved_position() -> None:
    """A fully conserved position carries log2(20) bits, all on the observed residue."""
    info = information_matrix(["AC", "AD", "AE"])
    assert info.loc[1, "A"] == pytest.approx(np.log2(len(AMINO_ACIDS)))
    assert info.loc[1].drop("A").to_numpy() == pytest.approx(0.0)


def test_information_matrix_is_flat_on_a_uniform_position() -> None:
    """An evenly split position carries the entropy deficit, not the full 4.32 bits."""
    info = information_matrix([f"{first}{second}" for first in "AC" for second in "AC"])
    assert float(info.loc[1].sum()) == pytest.approx(np.log2(len(AMINO_ACIDS)) - 1.0)


@pytest.mark.parametrize("peptides", [[], ["ACDEF", "ACDE"]])
def test_information_matrix_rejects_unusable_input(peptides: list[str]) -> None:
    """Empty input and ragged lengths fail loudly instead of producing a skewed logo."""
    with pytest.raises(ValueError, match=r"peptides|length"):
        information_matrix(peptides)


@pytest.mark.parametrize(
    ("pvalue", "expected"),
    [(1e-4, "***"), (1e-3, "**"), (9e-3, "**"), (1e-2, "*"), (4.9e-2, "*"), (5e-2, "n.s."), (0.5, "n.s.")],
)
def test_significance_stars_respect_their_boundaries(pvalue: float, expected: str) -> None:
    """Thresholds are exclusive, so a p-value exactly on a boundary takes the weaker mark."""
    assert _significance_stars(pvalue) == expected


@pytest.mark.parametrize("name", list(PANEL_SIZES_MM))
def test_panel_renders_at_its_declared_physical_size(name: str) -> None:
    """Panels must land at their declared mm size so Illustrator can place them at 100 %."""
    figure = render_panel(name, lambda ax: ax.plot([0, 1], [0, 1]))
    width_in, height_in = figure.get_size_inches()
    expected_width_mm, expected_height_mm = PANEL_SIZES_MM[name]
    assert width_in * MM_PER_INCH == pytest.approx(expected_width_mm)
    assert height_in * MM_PER_INCH == pytest.approx(expected_height_mm)


@pytest.mark.parametrize(("name", "size_mm"), list(PANEL_SIZES_MM.items()))
def test_panel_fits_the_artwork_envelope(name: str, size_mm: tuple[float, float]) -> None:
    """No panel may exceed a double-column width or the figure-height ceiling."""
    width_mm, height_mm = size_mm
    assert 0 < width_mm <= COLUMN_WIDTHS_MM["double"], name
    assert 0 < height_mm <= MAX_FIGURE_HEIGHT_MM, name
