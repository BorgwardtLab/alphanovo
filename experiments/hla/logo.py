"""Pure-matplotlib sequence-logo primitives shared across HLA figure panels.

Extracted from ``plot_reference_binder_counts.py`` so the binder-count figure and the
motif-logo figure draw glyphs identically, without depending on ``logomaker``: the
logo renderer stays matplotlib + numpy only so the panels recompile with matplotlib alone.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.text import TextPath
from matplotlib.transforms import Affine2D
from motifs import AMINO_ACIDS

AA_COLORS = {
    aa: color
    for aas, color in [
        ("AFILMVWY", "#555555"),  # hydrophobic
        ("NQST", "#2CA02C"),  # polar uncharged
        ("HKR", "#1F77B4"),  # basic
        ("DE", "#D62728"),  # acidic
        ("C", "#B8860B"),  # cysteine
        ("G", "#FF7F0E"),  # glycine
        ("P", "#8C564B"),  # proline
    ]
    for aa in aas
}

Y_MAX_BITS = 4.4
MIN_LETTER_HEIGHT_BITS = 0.04
LETTER_WIDTH = 0.86

AXIS_LINE_COLOR = "#888888"
AXIS_LINE_WIDTH = 0.4
FONT_TICK = 6
FONT_LABEL = 7

LOGO_LETTER_FONT = FontProperties(family="sans-serif", weight="bold")


def style_axes(ax: plt.Axes) -> None:
    """Apply the figure-wide thin axis style."""
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS_LINE_COLOR)
        ax.spines[spine].set_linewidth(AXIS_LINE_WIDTH)
    ax.tick_params(axis="both", which="both", length=2, width=AXIS_LINE_WIDTH, pad=1.5, labelsize=FONT_TICK)


def draw_logo_letter(  # noqa: PLR0913
    ax: plt.Axes,
    letter: str,
    x: float,
    y: float,
    width: float,
    height: float,
    color: str,
) -> None:
    """Render one amino-acid letter scaled to (width, height) at (x, y)."""
    text_path = TextPath((0, 0), letter, size=1, prop=LOGO_LETTER_FONT)
    bbox = text_path.get_extents()
    if bbox.width <= 0 or bbox.height <= 0:
        return
    transform = Affine2D().translate(-bbox.x0, -bbox.y0).scale(width / bbox.width, height / bbox.height).translate(x, y)
    ax.add_patch(PathPatch(transform.transform_path(text_path), facecolor=color, edgecolor="none", linewidth=0))


def draw_logo_stack(  # noqa: PLR0913
    ax: plt.Axes,
    info: pd.DataFrame,
    *,
    baseline: float = 0.0,
    direction: int = 1,
    min_height: float = MIN_LETTER_HEIGHT_BITS,
    letter_width: float = LETTER_WIDTH,
) -> float:
    """Stack amino-acid glyphs per position, growing away from ``baseline``.

    Glyphs are stacked smallest-first so the tallest sits farthest from the
    baseline (big-on-top). ``direction=+1`` grows upward; ``direction=-1`` grows
    downward (for a mirrored logo below the axis). Glyph heights stay positive in
    both cases, so a downward stack reflects the layout without vertically
    flipping individual letters.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    info : pandas.DataFrame
        One row per position (positions ``1..len(info)``), columns are amino
        acids, values are letter heights in bits.
    baseline : float, optional
        Stack origin on the y axis.
    direction : int, optional
        ``+1`` to grow up, ``-1`` to grow down.
    min_height : float, optional
        Skip glyphs shorter than this (bits).
    letter_width : float, optional
        Glyph width in position units.

    Returns
    -------
    float
        The tallest stacked height (bits) over all positions.

    Example
    -------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import pandas as pd
    >>> from logo import draw_logo_stack
    >>> info = pd.DataFrame({aa: [0.0] for aa in "ACDEFGHIKLMNPQRSTVWY"})
    >>> info.loc[0, "A"] = 2.0
    >>> _fig, ax = plt.subplots()
    >>> round(draw_logo_stack(ax, info), 1)
    2.0
    """
    max_total = 0.0
    for position in range(1, len(info) + 1):
        cumulative = baseline
        ordered_aas = sorted(AMINO_ACIDS, key=lambda aa: info.iloc[position - 1][aa])
        for amino_acid in ordered_aas:
            height_bits = float(info.iloc[position - 1][amino_acid])
            if height_bits < min_height:
                continue
            y = cumulative if direction > 0 else cumulative - height_bits
            draw_logo_letter(
                ax, amino_acid, position - letter_width / 2, y, letter_width, height_bits, AA_COLORS[amino_acid]
            )
            cumulative += direction * height_bits
        max_total = max(max_total, abs(cumulative - baseline))
    return max_total


def plot_logo(
    ax: plt.Axes, info: pd.DataFrame, *, show_ylabel: bool, label_fs: float = FONT_LABEL, tick_fs: float = FONT_TICK
) -> None:
    """Render an upward 9-mer sequence logo on ``ax`` from an information matrix."""
    draw_logo_stack(ax, info)
    positions = list(range(1, len(info) + 1))
    ax.set_xlim(0.5, 9.5)
    ax.set_ylim(0, Y_MAX_BITS)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(position) for position in positions])
    ax.set_yticks([0, 2, 4])
    if show_ylabel:
        ax.set_yticklabels(["0", "2", "4"])
        ax.set_ylabel("bits", fontsize=label_fs)
    else:
        ax.set_yticklabels([])
    style_axes(ax)
    ax.tick_params(axis="both", labelsize=tick_fs)
