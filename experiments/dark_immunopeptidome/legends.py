"""Standalone, unlettered keys for the Figure 6 composite."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

from alphanovo.utils.figures.defaults import plot_settings
from experiments.dark_immunopeptidome import data, figure6
from experiments.dark_immunopeptidome.evidence import _ion_label, _parse_fragment_label, fragment_ramp
from experiments.dark_immunopeptidome.shared.panel_style import BLUE, INK, MUTED

MM = 25.4
BUBBLE_SCALE = 0.03


def _ink_bounds(fig: plt.Figure) -> tuple[int, int, int, int]:
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    rows, columns = np.nonzero(pixels[:, :, 3] > 25)
    if not len(rows):
        raise ValueError("Legend contains no visible ink")
    return int(columns.min()), int(rows.min()), int(columns.max() + 1), int(rows.max() + 1)


def _content_bounds(fig: plt.Figure, key: Legend) -> Bbox:
    x0, y0, x1, y1 = _ink_bounds(fig)
    boxes = [Bbox.from_extents(x0, fig.bbox.height - y1, x1, fig.bbox.height - y0)]
    renderer = fig.canvas.get_renderer()
    for line in key.get_lines():
        padding = max(line.get_markeredgewidth(), line.get_linewidth()) * fig.dpi / 144
        boxes.append(line.get_window_extent(renderer).padded(padding))
    return Bbox.union(boxes)


def _save_legend(  # noqa: PLR0913
    output_dir: Path,
    name: str,
    handles: list[Line2D],
    columns: int,
    *,
    title: str | None = None,
    font_size: float = plot_settings.legend["font_size"],
) -> dict:
    dpi = plot_settings.resolution["dpi"]
    compact = font_size == plot_settings.font_sizes["small"]
    margin_px = 1 + plot_settings.linewidths["small"] * dpi / 72 if compact else 1
    fig = plt.figure(figsize=(plot_settings.preset_sizes["0.5"] / MM, 40 / MM), dpi=dpi)
    fig.patch.set_alpha(0)
    key = fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.05, 0.9),
        bbox_transform=fig.transFigure,
        ncols=columns,
        frameon=False,
        title=title,
        title_fontsize=plot_settings.legend["title_size"],
        fontsize=font_size,
        handlelength=0.7 if compact else 1.2,
        handletextpad=0.4,
        columnspacing=0.8,
        labelspacing=0.5,
        borderpad=0,
        borderaxespad=0,
    )
    bounds = _content_bounds(fig, key)
    width_px, height_px = np.ceil([bounds.width + 2 * margin_px, bounds.height + 2 * margin_px])
    fig.set_size_inches((width_px + 0.01) / dpi, (height_px + 0.01) / dpi)
    for _ in range(3):
        bounds = _content_bounds(fig, key)
        anchor = key.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        key.set_bbox_to_anchor(
            (
                anchor.x0 + (margin_px - bounds.x0) / fig.bbox.width,
                anchor.y0 + (fig.bbox.height - margin_px - bounds.y1) / fig.bbox.height,
            )
        )
    bounds = _content_bounds(fig, key)
    x0, y0, x1, y1 = _ink_bounds(fig)
    if bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > fig.bbox.width or bounds.y1 > fig.bbox.height:
        raise ValueError(f"Legend {name} extends outside its measured canvas")
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output_dir / f"{name}.{extension}", bbox_inches=None, transparent=True)
    result = {
        "name": name,
        "size_mm": [width_px / dpi * MM, height_px / dpi * MM],
        "ink_fraction": [(x1 - x0) / width_px, (y1 - y0) / height_px],
    }
    plt.close(fig)
    return result


def export_legends(output_dir: Path, response: pd.DataFrame, fragments: pd.DataFrame) -> list[dict]:
    """Export condition, residue-class, bubble-size and fragment keys at measured size.

    Parameters
    ----------
    output_dir : pathlib.Path
        Directory for the independent PDF, SVG and PNG keys.
    response : pandas.DataFrame
        C-terminal response table indexed by residue class.
    fragments : pandas.DataFrame
        Recorded DIA fragment extraction, including fragment labels and m/z.

    Returns
    -------
    list of dict
        Artifact names, physical sizes and measured ink fractions.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    classes = [
        Line2D([], [], marker="s", ls="none", ms=3, color=data.RESIDUE_CLASS_HEX[name], label=name)
        for name in response.index
    ]
    bubbles = [
        Line2D([], [], marker="o", ls="none", color=INK, ms=np.sqrt(2 + BUBBLE_SCALE * n), label=f"{n:,}")
        for n in (50, 250, 1000)
    ]
    conditions = {
        name: [
            Line2D([], [], color=color, lw=plot_settings.linewidths["large"], label=figure6.FLOW_LABELS[condition])
            for condition, color in (("control", MUTED), (treatment, BLUE))
        ]
        for name, treatment in (("pooled_conditions", "library"), ("pulsed_conditions", "ILWPVEITL"))
    }
    ordered = fragments.sort_values("library_mz")
    ions = [
        Line2D([], [], color=color, lw=plot_settings.linewidths["large"], label=_ion_label(*_parse_fragment_label(ion)))
        for ion, color in zip(ordered.fragment, fragment_ramp(len(ordered)), strict=True)
    ]
    return [
        _save_legend(output_dir, "residue_classes", classes, 1),
        _save_legend(output_dir, "cterm_residue_classes", classes, 1, font_size=plot_settings.font_sizes["small"]),
        _save_legend(output_dir, "detection_sizes", bubbles, 3, title="peptide detections"),
        *[_save_legend(output_dir, name, handles, 1) for name, handles in conditions.items()],
        _save_legend(output_dir, "dia_fragments", ions, 2),
    ]
