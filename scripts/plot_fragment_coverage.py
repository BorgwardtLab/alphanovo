#!/usr/bin/env python3
"""Plot fragment-ion zigzag coverage over a peptide sequence.

Uses alphabase fragment annotations to visualize b/y ion coverage
and highlight resolved vs unresolved (bag) regions.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).parent.parent))

from alphanovo.utils.anchor_bag import AnchorBagSequence, bond_coverage_from_dense, resolved_mask_from_bonds

if TYPE_CHECKING:
    from alphabase.spectral_library.flat import SpecLibFlat

# Ion type constants from alphabase (ASCII codes)
B_ION_TYPE = 98  # ord('b')
Y_ION_TYPE = 121  # ord('y')

# Colors
ION_COLORS = {
    "b": "#1f77b4",  # blue
    "y": "#d62728",  # red
}
RESOLVED_COLOR = "#c7e9c0"  # light green
UNRESOLVED_COLOR = "#fee0d2"  # light red/pink
DEFAULT_COLOR = "#7f7f7f"

# Layout constants
_BASE_CHAR_WIDTH = 0.8
_SPACING_HEIGHT = 1.2
_TICK_LENGTH = 0.3


def _infer_ions_from_coverage(bond_coverage: np.ndarray, pep_len: int) -> tuple[dict[int, float], dict[int, float]]:
    """Infer b and y ions from bond coverage array."""
    b_ions = {i + 1: 1.0 for i, observed in enumerate(bond_coverage) if observed}
    y_ions = {pep_len - 1 - i: 1.0 for i, observed in enumerate(bond_coverage) if observed}
    return b_ions, y_ions


def _compute_layout(pep_len: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute residue boundaries, centers, and total width."""
    residue_widths = [_BASE_CHAR_WIDTH] * pep_len
    residue_boundaries = np.concatenate(([0.0], np.cumsum(residue_widths)))
    residue_centers = residue_boundaries[:-1] + np.array(residue_widths) / 2.0
    return residue_boundaries, residue_centers, residue_boundaries[-1]


def _draw_background(
    ax: plt.Axes,
    resolved_mask: np.ndarray,
    residue_boundaries: np.ndarray,
    residue_widths: list[float],
) -> None:
    """Draw background highlighting for resolved/unresolved regions."""
    for i, resolved in enumerate(resolved_mask):
        color = RESOLVED_COLOR if resolved else UNRESOLVED_COLOR
        rect = Rectangle(
            (residue_boundaries[i], -_SPACING_HEIGHT - 0.5),
            residue_widths[i],
            2 * _SPACING_HEIGHT + 1.0,
            facecolor=color,
            edgecolor="none",
            alpha=0.5,
            zorder=0,
        )
        ax.add_patch(rect)


def _build_cleavage_map(
    b_ions: dict[int, float], y_ions: dict[int, float], pep_len: int
) -> tuple[dict[int, dict[str, int | None]], set[str]]:
    """Build cleavage position map and track which ion series are present."""
    cleavage_map: dict[int, dict[str, int | None]] = {i: {"b": None, "y": None} for i in range(pep_len - 1)}
    legend_series: set[str] = set()

    for b_num in b_ions:
        cleavage_pos = b_num - 1
        if 0 <= cleavage_pos < pep_len - 1:
            cleavage_map[cleavage_pos]["b"] = b_num
            legend_series.add("b")

    for y_num in y_ions:
        cleavage_pos = pep_len - y_num - 1
        if 0 <= cleavage_pos < pep_len - 1:
            cleavage_map[cleavage_pos]["y"] = y_num
            legend_series.add("y")

    return cleavage_map, legend_series


def _draw_ion_annotation(ax: plt.Axes, x_center: float, ion_num: int, ion_type: str) -> None:
    """Draw a single ion annotation (b or y)."""
    color = ION_COLORS[ion_type]
    if ion_type == "y":
        # y-ion: top, pointing right
        ax.add_line(Line2D([x_center, x_center], [0.0, _SPACING_HEIGHT], color=color, linewidth=2.0, zorder=2))
        ax.add_line(
            Line2D(
                [x_center, x_center + _TICK_LENGTH],
                [_SPACING_HEIGHT, _SPACING_HEIGHT],
                color=color,
                linewidth=2.0,
                zorder=2,
            )
        )
        ax.text(
            x_center + _TICK_LENGTH + 0.05,
            _SPACING_HEIGHT,
            rf"$y_{{{ion_num}}}$",
            ha="left",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=color,
        )
    else:
        # b-ion: bottom, pointing left
        ax.add_line(Line2D([x_center, x_center], [0.0, -_SPACING_HEIGHT], color=color, linewidth=2.0, zorder=2))
        ax.add_line(
            Line2D(
                [x_center, x_center - _TICK_LENGTH],
                [-_SPACING_HEIGHT, -_SPACING_HEIGHT],
                color=color,
                linewidth=2.0,
                zorder=2,
            )
        )
        ax.text(
            x_center - _TICK_LENGTH - 0.05,
            -_SPACING_HEIGHT,
            rf"$b_{{{ion_num}}}$",
            ha="right",
            va="top",
            fontsize=10,
            fontweight="bold",
            color=color,
        )


def _draw_residue_labels(ax: plt.Axes, residue_centers: np.ndarray, sequence: str) -> None:
    """Draw amino acid labels at residue centers."""
    for pos, aa in zip(residue_centers, sequence, strict=False):
        ax.text(pos, 0, aa, ha="center", va="center", fontsize=14, fontweight="bold", family="monospace", zorder=3)


def _draw_unobserved_bonds(ax: plt.Axes, bond_coverage: np.ndarray, residue_boundaries: np.ndarray) -> None:
    """Draw dotted lines for unobserved bonds."""
    for i, observed in enumerate(bond_coverage):
        if not observed:
            x = residue_boundaries[i + 1]
            ax.plot([x, x], [-0.15, 0.15], ":", color="gray", linewidth=1, zorder=1)


def _configure_axes(
    ax: plt.Axes, total_width: float, bond_coverage: np.ndarray, resolved_mask: np.ndarray, title: str | None
) -> None:
    """Configure axes limits, ticks, and title."""
    ax.set_xlim(-0.2, total_width + 0.2)
    ylim = _SPACING_HEIGHT + 0.8
    ax.set_ylim(-ylim, ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    coverage = bond_coverage.mean() if len(bond_coverage) > 0 else 0.0
    resolution = resolved_mask.mean() if len(resolved_mask) > 0 else 0.0
    stats = f"Bond coverage: {coverage:.0%}, Residue resolution: {resolution:.0%}"
    final_title = f"{title}\n{stats}" if title else stats
    ax.set_title(final_title, fontsize=12, pad=10)


def _add_legend(ax: plt.Axes, legend_series: set[str], *, show_bags: bool) -> None:
    """Add legend to the axes."""
    legend_handles = [Line2D([0], [0], color=ION_COLORS[s], lw=2, label=f"{s}-ions") for s in sorted(legend_series)]
    if show_bags:
        legend_handles.extend(
            [
                Rectangle((0, 0), 1, 1, facecolor=RESOLVED_COLOR, alpha=0.5, label="Resolved"),
                Rectangle((0, 0), 1, 1, facecolor=UNRESOLVED_COLOR, alpha=0.5, label="Unresolved"),
            ]
        )
    ax.legend(handles=legend_handles, loc="upper right", frameon=False, fontsize=9)


def plot_fragment_coverage(  # noqa: PLR0913
    sequence: str,
    bond_coverage: np.ndarray,
    b_ions: dict[int, float] | None = None,
    y_ions: dict[int, float] | None = None,
    *,
    ax: plt.Axes | None = None,
    title: str | None = None,
    show_legend: bool = True,
    show_bags: bool = True,
    figsize: tuple[float, float] | None = None,
) -> plt.Axes:
    """Draw fragment-ion zigzag coverage over a peptide sequence."""
    pep_len = len(sequence)
    if pep_len == 0:
        raise ValueError("Empty sequence")

    # Infer ions if not provided
    if b_ions is None or y_ions is None:
        inferred_b, inferred_y = _infer_ions_from_coverage(bond_coverage, pep_len)
        b_ions = b_ions or inferred_b
        y_ions = y_ions or inferred_y

    resolved_mask = resolved_mask_from_bonds(bond_coverage)
    residue_boundaries, residue_centers, total_width = _compute_layout(pep_len)
    residue_widths = [_BASE_CHAR_WIDTH] * pep_len

    if ax is None:
        if figsize is None:
            figsize = (max(6.0, total_width * 0.8), 4)
        _, ax = plt.subplots(figsize=figsize)

    if show_bags:
        _draw_background(ax, resolved_mask, residue_boundaries, residue_widths)

    cleavage_map, legend_series = _build_cleavage_map(b_ions, y_ions, pep_len)

    for cleavage_pos, ions in cleavage_map.items():
        x_center = float(residue_boundaries[cleavage_pos + 1])
        if ions["y"] is not None:
            _draw_ion_annotation(ax, x_center, ions["y"], "y")
        if ions["b"] is not None:
            _draw_ion_annotation(ax, x_center, ions["b"], "b")

    _draw_residue_labels(ax, residue_centers, sequence)
    _draw_unobserved_bonds(ax, bond_coverage, residue_boundaries)
    _configure_axes(ax, total_width, bond_coverage, resolved_mask, title)

    if show_legend and legend_series:
        _add_legend(ax, legend_series, show_bags=show_bags)

    return ax


def plot_from_speclib(
    speclib: SpecLibFlat,
    precursor_idx: int,
    *,
    ax: plt.Axes | None = None,
    title: str | None = None,
    **kwargs,
) -> plt.Axes:
    """Plot fragment coverage for a precursor from a SpecLibFlat.

    Args:
        speclib: SpecLibFlat with dense fragment matrices (after add_dense_lib).
        precursor_idx: Index into precursor_df.
        ax: Optional matplotlib Axes.
        title: Optional title (defaults to sequence).
        **kwargs: Additional arguments passed to plot_fragment_coverage.

    Returns:
        Matplotlib Axes.
    """
    row = speclib.precursor_df.iloc[precursor_idx]
    sequence = row["sequence"]
    frag_start = int(row["frag_start_idx"])
    frag_stop = int(row["frag_stop_idx"])

    bond_coverage = bond_coverage_from_dense(speclib._fragment_intensity_df, frag_start, frag_stop)

    # Extract actual b/y ions from fragment_df if available
    b_ions = {}
    y_ions = {}

    if "flat_frag_start_idx" in row and "flat_frag_stop_idx" in row:
        flat_start = int(row["flat_frag_start_idx"])
        flat_stop = int(row["flat_frag_stop_idx"])
        frags = speclib.fragment_df.iloc[flat_start:flat_stop]

        # Filter matched fragments
        matched = frags[frags["type"] != 255]

        for _, frag in matched.iterrows():
            ion_type = int(frag["type"])
            number = int(frag["number"])
            intensity = float(frag["intensity"])

            if ion_type == B_ION_TYPE:
                b_ions[number] = max(b_ions.get(number, 0), intensity)
            elif ion_type == Y_ION_TYPE:
                y_ions[number] = max(y_ions.get(number, 0), intensity)

    if title is None:
        title = sequence

    return plot_fragment_coverage(sequence, bond_coverage, b_ions=b_ions, y_ions=y_ions, ax=ax, title=title, **kwargs)


def plot_from_anchor_bag(
    ab: AnchorBagSequence,
    *,
    ax: plt.Axes | None = None,
    title: str | None = None,
    **kwargs,
) -> plt.Axes:
    """Plot fragment coverage from an AnchorBagSequence.

    Args:
        ab: AnchorBagSequence object.
        ax: Optional matplotlib Axes.
        title: Optional title.
        **kwargs: Additional arguments passed to plot_fragment_coverage.

    Returns:
        Matplotlib Axes.
    """
    if title is None:
        title = f"{ab.original_sequence} → {ab.to_string()}"

    return plot_fragment_coverage(ab.original_sequence, ab.bond_coverage, ax=ax, title=title, **kwargs)


def plot_multiple(
    speclib: SpecLibFlat,
    indices: list[int],
    *,
    ncols: int = 2,
    figsize_per_plot: tuple[float, float] = (6, 3),
    **kwargs,
) -> plt.Figure:
    """Plot fragment coverage for multiple precursors.

    Args:
        speclib: SpecLibFlat with dense fragment matrices.
        indices: List of precursor indices to plot.
        ncols: Number of columns in subplot grid.
        figsize_per_plot: Size per individual plot.
        **kwargs: Additional arguments passed to plot_from_speclib.

    Returns:
        Matplotlib Figure.
    """
    n = len(indices)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        squeeze=False,
    )

    for i, idx in enumerate(indices):
        row, col = divmod(i, ncols)
        plot_from_speclib(speclib, idx, ax=axes[row, col], **kwargs)

    # Hide empty subplots
    for i in range(n, nrows * ncols):
        row, col = divmod(i, ncols)
        axes[row, col].set_visible(False)

    plt.tight_layout()
    return fig


# ============================================================================
# Demo / Test
# ============================================================================


def demo_synthetic() -> None:
    """Demo with synthetic data."""
    print("=" * 60)
    print("Demo: Synthetic examples")
    print("=" * 60)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # Example 1: PEPTIDE with partial coverage
    seq1 = "PEPTIDE"
    bonds1 = np.array([True, True, False, False, True, True])
    plot_fragment_coverage(seq1, bonds1, ax=axes[0, 0], title="PEPTIDE (partial)")

    # Example 2: Full coverage
    seq2 = "ACDEFGH"
    bonds2 = np.ones(len(seq2) - 1, dtype=bool)
    plot_fragment_coverage(seq2, bonds2, ax=axes[0, 1], title="Full coverage")

    # Example 3: Alternating bonds
    seq3 = "ABCDEFGH"
    bonds3 = np.array([True, False, True, False, True, False, True])
    plot_fragment_coverage(seq3, bonds3, ax=axes[1, 0], title="Alternating bonds")

    # Example 4: N-terminal coverage only
    seq4 = "KLMNOPQ"
    bonds4 = np.array([True, True, True, False, False, False])
    plot_fragment_coverage(seq4, bonds4, ax=axes[1, 1], title="N-terminal coverage")

    plt.tight_layout()
    plt.savefig("fragment_coverage_demo.png", dpi=150, bbox_inches="tight")
    print("Saved: fragment_coverage_demo.png")
    plt.close()


def demo_monodelphis() -> None:
    """Demo with real Monodelphis data."""
    from alphabase.spectral_library.flat import SpecLibFlat

    print("\n" + "=" * 60)
    print("Demo: Monodelphis HDF")
    print("=" * 60)

    hdf_path = Path("outputs_monodelphis/1beams/Monodelphis_domestica.hdf")
    if not hdf_path.exists():
        print(f"⚠ HDF not found: {hdf_path}")
        return

    speclib = SpecLibFlat()
    speclib.load_hdf(str(hdf_path))
    print(f"Loaded {len(speclib.precursor_df)} precursors")

    # Find interesting examples
    from alphanovo.utils.anchor_bag import compute_anchor_bag_for_library

    anchor_bags = compute_anchor_bag_for_library(speclib, use_dense=True)

    # Select diverse examples
    examples = []
    for i, ab in enumerate(anchor_bags):
        if ab.resolution_ratio == 1.0 and len(examples) < 1:
            examples.append((i, "fully resolved"))
        elif 0.4 < ab.resolution_ratio < 0.6 and ab.n_bags == 1 and len(examples) < 2:
            examples.append((i, "one bag (~50%)"))
        elif ab.n_bags >= 2 and 0.3 < ab.resolution_ratio < 0.5 and len(examples) < 3:
            examples.append((i, "multiple bags"))
        elif ab.resolution_ratio < 0.3 and len(examples) < 4:
            examples.append((i, "low resolution"))

    if not examples:
        examples = [(0, "first"), (10, "tenth")]

    indices = [idx for idx, _ in examples]
    fig = plot_multiple(speclib, indices, ncols=2)
    fig.savefig("fragment_coverage_monodelphis.png", dpi=150, bbox_inches="tight")
    print(f"Saved: fragment_coverage_monodelphis.png ({len(indices)} examples)")
    plt.close()


if __name__ == "__main__":
    demo_synthetic()
    demo_monodelphis()
