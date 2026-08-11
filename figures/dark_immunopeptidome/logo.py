"""Pure-matplotlib sequence-logo primitives for the motif panel (HL2e).

Glyphs are drawn as scaled :class:`~matplotlib.text.TextPath` outlines rather
than through ``logomaker``, so the panel renders with the same font stack and
line weights as the rest of the figure and needs no extra dependency.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.text import TextPath
from matplotlib.transforms import Affine2D

from alphanovo.utils.figures.colors import BaseColors
from figures.dark_immunopeptidome.data import AMINO_ACIDS

AA_COLORS = {
    amino_acid: color
    for residues, color in (
        ("AFILMVWY", BaseColors.get("grey", lighten=-0.55)),
        ("NQST", BaseColors.get("green", lighten=-0.15)),
        ("HKR", BaseColors.get("blue")),
        ("DE", BaseColors.get("red")),
        ("C", BaseColors.get("yellow", lighten=-0.35)),
        ("G", BaseColors.get("orange")),
        ("P", BaseColors.get("orange", lighten=-0.4)),
    )
    for amino_acid in residues
}

# Glyphs thinner than this are invisible at 5-7 pt but still cost vector nodes.
MIN_GLYPH_BITS = 0.02
GLYPH_WIDTH = 0.88

_GLYPH_FONT = FontProperties(family="sans-serif", weight="bold")


def information_matrix(peptides: list[str]) -> pd.DataFrame:
    """Shannon information heights for a set of equal-length peptides.

    Each letter's height is ``p * (log2(20) - H)``, the convention used
    elsewhere in the project, so a column's total height is the position's
    information content in bits.

    Parameters
    ----------
    peptides : list of str
        Equal-length sequences over the 20 standard amino acids.

    Returns
    -------
    pandas.DataFrame
        One row per position (index ``1..L``), one column per amino acid, values
        in bits.

    Raises
    ------
    ValueError
        If ``peptides`` is empty or the sequences differ in length.

    Example
    -------
    >>> from figures.dark_immunopeptidome.logo import information_matrix
    >>> info = information_matrix(["AC", "AC", "AD"])
    >>> round(float(info.loc[1, "A"]), 3)
    4.322
    """
    if not peptides:
        raise ValueError("Cannot build an information matrix from zero peptides")
    lengths = {len(peptide) for peptide in peptides}
    if len(lengths) != 1:
        raise ValueError(f"Peptides must share one length, got {sorted(lengths)}")

    length = lengths.pop()
    counts = np.zeros((length, len(AMINO_ACIDS)))
    index_of = {amino_acid: i for i, amino_acid in enumerate(AMINO_ACIDS)}
    for peptide in peptides:
        for position, amino_acid in enumerate(peptide):
            counts[position, index_of[amino_acid]] += 1

    probabilities = counts / counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(probabilities > 0, probabilities * np.log2(probabilities), 0.0)
    entropy = -terms.sum(axis=1)
    heights = probabilities * (np.log2(len(AMINO_ACIDS)) - entropy)[:, None]
    return pd.DataFrame(heights, index=range(1, length + 1), columns=list(AMINO_ACIDS))


def _draw_glyph(ax: plt.Axes, letter: str, rect: tuple[float, float, float, float], color: tuple) -> None:
    """Render one amino-acid letter stretched to fill ``rect`` = (x, y, width, height)."""
    x, y, width, height = rect
    path = TextPath((0, 0), letter, size=1, prop=_GLYPH_FONT)
    bbox = path.get_extents()
    transform = Affine2D().translate(-bbox.x0, -bbox.y0).scale(width / bbox.width, height / bbox.height).translate(x, y)
    ax.add_patch(PathPatch(transform.transform_path(path), facecolor=color, edgecolor="none", linewidth=0))


def draw_logo(ax: plt.Axes, info: pd.DataFrame) -> float:
    """Stack amino-acid glyphs per position, tallest on top.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    info : pandas.DataFrame
        Output of :func:`information_matrix`.

    Returns
    -------
    float
        The tallest stack in bits, for setting a shared y limit.
    """
    tallest = 0.0
    for position, row in info.iterrows():
        cumulative = 0.0
        for amino_acid in row.sort_values().index:
            height = float(row[amino_acid])
            if height < MIN_GLYPH_BITS:
                continue
            rect = (position - GLYPH_WIDTH / 2, cumulative, GLYPH_WIDTH, height)
            _draw_glyph(ax, str(amino_acid), rect, AA_COLORS[amino_acid])
            cumulative += height
        tallest = max(tallest, cumulative)
    ax.set_xlim(0.5, len(info) + 0.5)
    return tallest
