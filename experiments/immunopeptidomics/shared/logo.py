"""Pure-matplotlib sequence-logo primitives shared across HLA figure panels.

Extracted from ``plot_reference_binder_counts.py`` so the binder-count figure and the
motif-logo figure draw glyphs identically, without depending on ``logomaker``: the
logo renderer stays matplotlib + numpy only so the panels recompile with matplotlib alone.
"""

import math
from collections.abc import Iterable

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.text import TextPath
from matplotlib.transforms import Affine2D

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared.motifs import AMINO_ACIDS, cores_to_heights, ic_weighted_similarity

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
FONT_TICK = plot_settings.axes["tick_size"]
FONT_LABEL = plot_settings.axes["label_size"]

LOGO_LETTER_FONT = FontProperties(family="sans-serif", weight="bold")


def style_axes(ax: plt.Axes) -> None:
    """Apply the manuscript's thin axis style."""
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS_LINE_COLOR)
        ax.spines[spine].set_linewidth(plot_settings.linewidths["medium"])
    ax.tick_params(
        axis="both",
        which="both",
        length=2,
        width=plot_settings.linewidths["small"],
        pad=1.5,
        labelsize=FONT_TICK,
    )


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
        row = info.iloc[position - 1]
        ordered_aas = sorted(AMINO_ACIDS, key=row.__getitem__)
        for amino_acid in ordered_aas:
            height_bits = float(row[amino_acid])
            if height_bits < min_height:
                continue
            y = cumulative if direction > 0 else cumulative - height_bits
            draw_logo_letter(
                ax, amino_acid, position - letter_width / 2, y, letter_width, height_bits, AA_COLORS[amino_acid]
            )
            cumulative += direction * height_bits
        max_total = max(max_total, abs(cumulative - baseline))
    return max_total


def shared_mirror_ylim(
    sequence_pairs: Iterable[tuple[list[str], list[str]]],
    *,
    isoleucine_as_leucine: bool = False,
) -> float:
    """Return the exact tallest rendered stack across mirrored sequence pairs.

    Letter heights below :data:`MIN_LETTER_HEIGHT_BITS` are not rendered, so
    they must not reserve invisible vertical space. One shared limit preserves
    the bits scale across every facet while letting the tallest visible stack
    reach the edge of its half-axis.

    Parameters
    ----------
    sequence_pairs : collections.abc.Iterable
        Upper/lower 9-mer sequence lists for every facet sharing the scale.
    isoleucine_as_leucine : bool, optional
        Combine isoleucine glyph heights into leucine before measuring the rendered stacks.

    Returns
    -------
    float
        Positive symmetric y-axis limit in bits.

    Raises
    ------
    ValueError
        If no pair contains a valid 9-mer.

    Example
    -------
    >>> from experiments.immunopeptidomics.shared.logo import shared_mirror_ylim
    >>> round(shared_mirror_ylim([(["AAAAAAAAA"], ["CCCCCCCCC"])]), 3)
    4.322
    """
    peak = 0.0
    found = False
    for up, down in sequence_pairs:
        for sequences in (up, down):
            if _stacked(sequences) == 0:
                continue
            heights, _ = cores_to_heights(sequences)
            if isoleucine_as_leucine:
                heights = _display_isoleucine_as_leucine(heights)
            rendered_height = heights.where(heights >= MIN_LETTER_HEIGHT_BITS, 0.0).sum(axis=1).max()
            peak = max(peak, float(rendered_height))
            found = True
    if not found:
        raise ValueError("at least one mirrored side must contain a valid 9-mer")
    return max(peak, MIN_LETTER_HEIGHT_BITS)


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


def _display_isoleucine_as_leucine(info: pd.DataFrame) -> pd.DataFrame:
    shown = info.copy()
    shown["L"] += shown["I"]
    shown["I"] = 0.0
    return shown


def draw_mirror_logo(  # noqa: PLR0913
    ax: plt.Axes,
    up: list[str],
    down: list[str],
    *,
    open_groove: bool = False,
    ylim: float = Y_MAX_BITS,
    label_fs: float = FONT_LABEL,
    tick_fs: float = FONT_TICK,
    isoleucine_as_leucine: bool = False,
) -> dict[str, float]:
    """Two 9-mer logos back to back about y=0: ``up`` above, ``down`` mirrored below.

    The mirror is the whole point: one motif per side on a shared register and a shared bits scale, so a
    reader compares glyph against glyph at each position instead of eyeballing two separate panels. Both
    sides are drawn with positive glyph heights, so the lower logo reads normally rather than upside down.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    up, down : list[str]
        Sequences for the upper and lower logo. Non-9mers are dropped by :func:`motifs.cores_to_heights`.
    open_groove : bool, optional
        Mark the register as a core excised from a longer ligand rather than the whole peptide: class-II
        ligands are ragged 9-25mers whose flanks hang out of an open-ended groove, so a bare 1-9 axis would
        imply a closed class-I-style pocket that ends at P1 and P9.
    ylim : float, optional
        Bits ceiling, applied symmetrically.
    label_fs, tick_fs : float, optional
        Font sizes for the axis label and ticks.
    isoleucine_as_leucine : bool, optional
        Render all isoleucine height as leucine without changing the underlying similarity statistic.

    Returns
    -------
    dict[str, float]
        ``n_up``, ``n_down`` (sequences actually stacked) and ``similarity`` (IC-weighted Spearman of the
        lower motif against the upper one).

    Example
    -------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> from experiments.immunopeptidomics.shared.logo import draw_mirror_logo
    >>> fig, ax = plt.subplots()
    >>> stats = draw_mirror_logo(ax, ["APRTEINGY"] * 4, ["APRTEINGY"] * 3)
    >>> int(stats["n_up"]), int(stats["n_down"]), round(stats["similarity"], 3)
    (4, 3, 1.0)
    >>> plt.close(fig)
    """
    if not math.isfinite(ylim) or ylim <= 0:
        raise ValueError(f"ylim must be positive and finite, got {ylim}")
    up_heights, up_freq = cores_to_heights(up)
    down_heights, down_freq = cores_to_heights(down)
    if isoleucine_as_leucine:
        up_heights = _display_isoleucine_as_leucine(up_heights)
        down_heights = _display_isoleucine_as_leucine(down_heights)
    draw_logo_stack(ax, up_heights, baseline=0.0, direction=1)
    draw_logo_stack(ax, down_heights, baseline=0.0, direction=-1)
    ax.axhline(0.0, color="#444444", linewidth=plot_settings.linewidths["large"])

    ax.set_ylim(-ylim, ylim)
    half = ylim / 2
    ax.set_yticks([-ylim, -half, 0, half, ylim])
    # Mirrored magnitudes: both sides measure bits away from the shared baseline, so a signed tick would
    # read as "negative information".
    ax.set_yticklabels(
        [f"{value:.2f}".rstrip("0").rstrip(".") for value in (ylim, half, 0, half, ylim)],
        fontsize=tick_fs,
    )
    ax.set_xticks(range(1, 10))
    ax.set_xticklabels([str(p) for p in range(1, 10)], fontsize=tick_fs)
    if open_groove:
        _mark_open_groove(ax, ylim, label_fs)
    else:
        ax.set_xlim(0.5, 9.5)
    style_axes(ax)
    sim, _ = ic_weighted_similarity(down_freq, up_freq)
    return {"n_up": float(_stacked(up)), "n_down": float(_stacked(down)), "similarity": sim}


def _stacked(sequences: list[str]) -> int:
    """How many sequences survive the 9-mer filter and therefore contribute glyphs."""
    valid = set(AMINO_ACIDS)
    return sum(1 for s in sequences if len(s) == 9 and set(s) <= valid)


def _mark_open_groove(ax: plt.Axes, ylim: float, label_fs: float) -> None:
    """Flag both flanks as continuing outside the drawn register (class-II open-ended groove).

    Three cues rather than one, because a single thin arrow reads as part of the baseline: a shaded band
    outside each terminal core position, an outward arrow in it, and an ellipsis at glyph height.
    """
    # Widened so the flank marks live outside the core rather than on top of P1/P9.
    ax.set_xlim(0.0, 10.0)
    for lo, hi in ((0.0, 0.5), (9.5, 10.0)):
        ax.axvspan(lo, hi, color="#f2f2f2", linewidth=0, zorder=0)
    for x_text, x_tip, x_mid in ((0.46, 0.04, 0.25), (9.54, 9.96, 9.75)):
        ax.annotate(
            "",
            xy=(x_tip, 0.0),
            xytext=(x_text, 0.0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#9a9a9a",
                "linewidth": plot_settings.linewidths["large"],
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        # ASCII dots, not U+22EF: the manuscript's Latin Modern Roman has no midline-ellipsis glyph.
        for y in (ylim * 0.5, -ylim * 0.5):
            ax.text(x_mid, y, "...", ha="center", va="center", fontsize=label_fs, color="#9a9a9a")
    ax.text(
        5.0,
        -ylim * 0.99,
        # Terse on purpose: this lands inside a text-width composite panel, where a full sentence collides
        # with the y label. The bands, arrows and dots carry the meaning; the words only name it.
        "open groove",
        ha="center",
        va="bottom",
        fontsize=label_fs,
        color="#9a9a9a",
    )
