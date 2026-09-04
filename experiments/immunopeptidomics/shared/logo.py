"""Pure-matplotlib sequence-logo primitives shared across HLA figure panels.

Extracted from ``plot_reference_binder_counts.py`` so the binder-count figure and the
motif-logo figure draw glyphs identically, without depending on ``logomaker``: the
logo renderer stays matplotlib + numpy only so the panels recompile with matplotlib alone.
"""

import math
from collections.abc import Iterable, Sequence
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.text import TextPath
from matplotlib.transforms import Affine2D, Bbox

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared.motifs import AA_TO_IDX, AMINO_ACIDS, ic_weighted_similarity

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
MIRROR_CONTEXT_COLOR = "#9a9a9a"
MIRROR_CONTEXT_ALPHA = 0.55
MIRROR_CONTEXT_Y_FRACTION = 0.86
MIRROR_CONTEXT_GID_PREFIX = "mirror-context-"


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


@cache
def _logo_letter_path(letter: str) -> tuple[TextPath, Bbox]:
    text_path = TextPath((0, 0), letter, size=1, prop=LOGO_LETTER_FONT)
    return text_path, text_path.get_extents()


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
    text_path, bbox = _logo_letter_path(letter)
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


def _sequence_width(*sequence_groups: list[str]) -> int | None:
    widths = {len(sequence) for sequences in sequence_groups for sequence in sequences}
    if not widths:
        return None
    if len(widths) != 1:
        raise ValueError(f"aligned motif sequences have inconsistent widths: {sorted(widths)}")
    return widths.pop()


def _aligned_sequences_to_heights(
    sequences: list[str],
    width: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    counts = np.zeros((width, len(AMINO_ACIDS)), dtype=np.float64)
    valid = set(AMINO_ACIDS) | {"-"}
    for sequence in sequences:
        if len(sequence) != width:
            raise ValueError(f"aligned motif sequence has width {len(sequence)}, expected {width}: {sequence!r}")
        if invalid := set(sequence) - valid:
            raise ValueError(f"aligned motif sequence contains invalid residues {sorted(invalid)}: {sequence!r}")
        for position, amino_acid in enumerate(sequence):
            if amino_acid != "-":
                counts[position, AA_TO_IDX[amino_acid]] += 1
    observed = counts.sum(axis=1)
    frequencies = np.divide(
        counts,
        observed[:, None],
        out=np.zeros_like(counts),
        where=observed[:, None] > 0,
    )
    safe = np.where(frequencies > 0, frequencies, 1.0)
    information = np.log2(len(AMINO_ACIDS)) + np.sum(frequencies * np.log2(safe), axis=1)
    coverage = observed / len(sequences) if sequences else np.zeros(width, dtype=np.float64)
    heights = pd.DataFrame(frequencies * information[:, None], columns=list(AMINO_ACIDS))
    return heights, frequencies, coverage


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
        Upper/lower aligned sequence lists for every facet sharing the scale. ``-`` marks a missing terminal
        residue and is excluded from the per-position amino-acid distribution.
    isoleucine_as_leucine : bool, optional
        Combine isoleucine glyph heights into leucine before measuring the rendered stacks.

    Returns
    -------
    float
        Positive symmetric y-axis limit in bits.

    Raises
    ------
    ValueError
        If no pair contains a sequence or the aligned widths differ.

    Example
    -------
    >>> from experiments.immunopeptidomics.shared.logo import shared_mirror_ylim
    >>> round(shared_mirror_ylim([(["AAAAAAAAA"], ["CCCCCCCCC"])]), 3)
    4.322
    """
    peak = 0.0
    found = False
    for up, down in sequence_pairs:
        width = _sequence_width(up, down)
        if width is None:
            continue
        for sequences in (up, down):
            if not sequences:
                continue
            heights, _frequencies, _coverage = _aligned_sequences_to_heights(sequences, width)
            if isoleucine_as_leucine:
                heights = _display_isoleucine_as_leucine(heights)
            rendered_height = heights.where(heights >= MIN_LETTER_HEIGHT_BITS, 0.0).sum(axis=1).max()
            peak = max(peak, float(rendered_height))
            found = True
    if not found:
        raise ValueError("at least one mirrored side must contain an aligned sequence")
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


def _draw_mirror_context_labels(ax: plt.Axes, x: float, ylim: float, fontsize: float, alignment: str) -> None:
    for position, label, y in (
        ("up", "Search", ylim * MIRROR_CONTEXT_Y_FRACTION),
        ("down", "AlphaNovo", -ylim * MIRROR_CONTEXT_Y_FRACTION),
    ):
        text = ax.text(
            x,
            y,
            label,
            ha=alignment,
            va="center",
            color=MIRROR_CONTEXT_COLOR,
            alpha=MIRROR_CONTEXT_ALPHA,
            fontsize=fontsize,
            fontweight="bold",
            zorder=0.5,
        )
        text.set_gid(f"{MIRROR_CONTEXT_GID_PREFIX}{position}")


def draw_mirror_logo(  # noqa: PLR0913
    ax: plt.Axes,
    up: list[str],
    down: list[str],
    *,
    open_groove: bool = False,
    core_start: int = 0,
    core_length: int = 9,
    position_labels: Sequence[str] | None = None,
    context_x: float | None = None,
    context_alignment: str = "center",
    ylim: float = Y_MAX_BITS,
    label_fs: float = FONT_LABEL,
    tick_fs: float = FONT_TICK,
    isoleucine_as_leucine: bool = False,
) -> dict[str, float]:
    """Draw aligned sequence logos back to back about y=0.

    The mirror puts one motif per side on a shared register and bits scale. Class-II inputs may include
    gap-padded peptide flanks around the predicted binding core; missing termini do not enter the residue
    frequencies. Similarity is always calculated over the declared binding core, not its flanks.
    Gray in-panel labels identify the Search and AlphaNovo halves behind the amino-acid stacks.
    ``context_x`` and ``context_alignment`` may move both labels when centered text would obscure a stack.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    up, down : list[str]
        Equal-width aligned sequences for the upper and lower logo. ``-`` represents a missing terminal
        residue.
    open_groove : bool, optional
        Shade the observed residues outside the declared binding core.
    core_start : int, optional
        Zero-based position where the binding core begins.
    core_length : int, optional
        Number of positions in the binding core.
    position_labels : collections.abc.Sequence[str] or None, optional
        Labels for every aligned position. Defaults to one-based consecutive positions.
    context_x : float or None, optional
        Shared x position for the gray Search and AlphaNovo labels. Defaults to the axis center.
    context_alignment : str, optional
        Horizontal alignment of both context labels: ``"left"``, ``"center"``, or ``"right"``.
    ylim : float, optional
        Bits ceiling, applied symmetrically.
    label_fs, tick_fs : float, optional
        Font sizes for the context labels and ticks.
    isoleucine_as_leucine : bool, optional
        Render all isoleucine height as leucine without changing the underlying similarity statistic.

    Returns
    -------
    dict[str, float]
        Sequence counts, core-motif similarity, and minimum observed coverage across the displayed flanks.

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
    width = _sequence_width(up, down)
    if width is None:
        raise ValueError("at least one mirrored side must contain an aligned sequence")
    core_stop = core_start + core_length
    if core_start < 0 or core_length <= 0 or core_stop > width:
        raise ValueError(f"binding core {core_start}:{core_stop} is outside aligned width {width}")
    if open_groove and (core_start == 0 or core_stop == width):
        raise ValueError("open-groove logos require observed positions on both sides of the binding core")
    labels = (
        tuple(str(position) for position in range(1, width + 1)) if position_labels is None else tuple(position_labels)
    )
    if len(labels) != width:
        raise ValueError(f"received {len(labels)} position labels for aligned width {width}")
    context_x = (width + 1) / 2 if context_x is None else context_x
    if not 0.5 <= context_x <= width + 0.5:
        raise ValueError(f"context label position {context_x} is outside aligned width {width}")
    if context_alignment not in {"left", "center", "right"}:
        raise ValueError(f"invalid context label alignment: {context_alignment!r}")

    up_heights, up_freq, up_coverage = _aligned_sequences_to_heights(up, width)
    down_heights, down_freq, down_coverage = _aligned_sequences_to_heights(down, width)
    if isoleucine_as_leucine:
        up_heights = _display_isoleucine_as_leucine(up_heights)
        down_heights = _display_isoleucine_as_leucine(down_heights)
    draw_logo_stack(ax, up_heights, baseline=0.0, direction=1)
    draw_logo_stack(ax, down_heights, baseline=0.0, direction=-1)
    ax.axhline(0.0, color="#444444", linewidth=plot_settings.linewidths["large"])

    ax.set_ylim(-ylim, ylim)
    half = ylim / 2
    ax.set_yticks([-ylim, -half, 0, half, ylim])
    ax.set_yticklabels(
        [f"{value:.2f}".rstrip("0").rstrip(".") for value in (ylim, half, 0, half, ylim)],
        fontsize=tick_fs,
    )
    ax.set_xticks(range(1, width + 1))
    ax.set_xticklabels(labels, fontsize=tick_fs)
    ax.set_xlim(0.5, width + 0.5)
    if open_groove:
        _mark_open_groove(ax, core_start, core_stop, width)
    _draw_mirror_context_labels(ax, context_x, ylim, label_fs, context_alignment)
    style_axes(ax)

    core = slice(core_start, core_stop)
    sim, _ = ic_weighted_similarity(down_freq[core], up_freq[core])
    flank_positions = (*range(core_start), *range(core_stop, width))
    min_up_flank_coverage = min((float(up_coverage[position]) for position in flank_positions), default=1.0)
    min_down_flank_coverage = min((float(down_coverage[position]) for position in flank_positions), default=1.0)
    return {
        "n_up": float(len(up)),
        "n_down": float(len(down)),
        "similarity": sim,
        "min_up_flank_coverage": min_up_flank_coverage,
        "min_down_flank_coverage": min_down_flank_coverage,
    }


def _mark_open_groove(ax: plt.Axes, core_start: int, core_stop: int, width: int) -> None:
    """Shade observed peptide positions outside an open-ended class-II binding groove."""
    left_boundary = core_start + 0.5
    right_boundary = core_stop + 0.5
    for lo, hi in ((0.5, left_boundary), (right_boundary, width + 0.5)):
        ax.axvspan(lo, hi, color="#f2f2f2", linewidth=0, zorder=0)
    for boundary in (left_boundary, right_boundary):
        ax.axvline(
            boundary,
            color="#9a9a9a",
            linewidth=plot_settings.linewidths["medium"],
            linestyle="--",
            zorder=1,
        )
