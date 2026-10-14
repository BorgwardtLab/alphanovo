"""Compare native AlphaNovo metrics with the saved public ProteoBench submissions."""

import hashlib
import json
import re
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from matplotlib.lines import Line2D
from PIL import Image

from alphanovo.utils.figures.bands import validate_stroke_widths, validate_text_sizes
from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared.panel_style import (
    MODEL_DISPLAY,
    MODEL_ORDER,
    apply_panel_style,
    model_color,
)

_SOFTWARE_KEYS = {
    "Casanovo": "casanovo",
    "ContraNovo": "contranovo",
    "AdaNovo": "adanovo",
    "Pi-PrimeNovo": "primenovo",
    "Pi-HelixNovo": "helixnovo",
    "PepNet": "pepnet",
    "DeepNovo": "deepnovo",
}


def _label(row: dict) -> str:
    name = MODEL_DISPLAY[row["key"]]
    return name if row["key"] == "alphanovo" else f"{name} {row['version']}".strip()


def _denovo(root: Path, metrics: Path) -> list[dict]:
    paths = sorted(
        path
        for path in (root / "references/comparison_dda").glob("*.json")
        if re.fullmatch(r"[a-f0-9]{40}\.json", path.name)
    )
    assert len(paths) == 7
    rows = []
    for path in paths:
        point = json.loads(path.read_text())
        version = "" if pd.isna(point["software_version"]) else str(point["software_version"]).strip()
        rows.append(
            {
                "id": point["id"],
                "key": _SOFTWARE_KEYS[point["software_name"]],
                "version": version,
                "source": str(path),
                **point["results"]["peptide"]["mass"],
            }
        )
    ours = json.loads(metrics.read_text())
    assert ours["spectra"] == 779879
    rows.append(
        {
            "id": "AlphaNovo",
            "key": "alphanovo",
            "version": "epoch08 / beam 10",
            "source": str(metrics),
            **ours["peptide"]["mass"],
        }
    )
    assert {row["key"] for row in rows} == {"alphanovo", *_SOFTWARE_KEYS.values()}
    return sorted(rows, key=lambda row: MODEL_ORDER.index(row["key"]))


def _draw_precision_coverage(ax: plt.Axes, rows: list[dict]) -> None:
    for row in rows:
        coverage = np.asarray(row["curve"]["coverage"])
        precision = np.asarray(row["curve"]["precision"])
        assert coverage.shape == precision.shape
        assert np.all(np.diff(coverage) >= 0)
        assert np.isfinite([coverage, precision]).all()
        ax.plot(
            100 * coverage,
            100 * precision,
            color=model_color(row["key"]),
            zorder=4 if row["key"] == "alphanovo" else 2,
        )
    ax.set(
        xlim=(0, 100),
        ylim=(0, 101),
        xlabel="Coverage (% of 779,879 benchmark spectra)",
        ylabel="Peptide precision (% of called spectra)",
        title="De novo DDA HCD · native peptide mass metric",
    )
    ax.grid(alpha=0.25)


def _draw_recall(ax: plt.Axes, rows: list[dict]) -> None:
    ordered = sorted(rows, key=lambda row: row["recall"], reverse=True)
    values = [100 * row["recall"] for row in ordered]
    ax.barh(range(len(ordered)), values, color=[model_color(row["key"]) for row in ordered], height=0.7)
    ax.set_yticks(range(len(ordered)), [_label(row) for row in ordered])
    ax.invert_yaxis()
    for index, value in enumerate(values):
        ax.text(value + 0.8, index, f"{value:.2f}%", va="center", fontsize=plot_settings.font_sizes["medium"])
    ax.set(
        xlim=(0, 88),
        xlabel="Peptide recall (% of 779,879 benchmark spectra)",
        title="De novo DDA HCD · native peptide mass metric",
    )
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _save_tile(fig: plt.Figure, path: Path) -> None:
    """Export editable fixed-size figures and audit their rendered canvas."""
    width, height = fig.get_size_inches() * 25.4
    assert width <= plot_settings.preset_sizes["double"] + 0.01
    assert height <= plot_settings.max_figure_height_mm
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    assert bbox.x0 >= -0.002, f"Content outside {path.name}: {bbox}"
    assert bbox.y0 >= -0.002, f"Content outside {path.name}: {bbox}"
    assert bbox.x1 <= width / 25.4 + 0.002, f"Content outside {path.name}: {bbox}"
    assert bbox.y1 <= height / 25.4 + 0.002, f"Content outside {path.name}: {bbox}"
    texts = [artist for artist in fig.findobj(mpl.text.Text) if artist.get_visible() and artist.get_text()]
    validate_text_sizes(texts)
    validate_stroke_widths(fig)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix(f".{extension}"), dpi=plot_settings.resolution["dpi"], bbox_inches=None)
    with Image.open(path.with_suffix(".png")) as picture:
        pixels = np.asarray(picture.convert("RGB"))
    y, x = np.where(np.any(pixels < 245, axis=2))
    assert len(x) > 0
    fill = [(int(x.max()) - int(x.min()) + 1) / pixels.shape[1], (int(y.max()) - int(y.min()) + 1) / pixels.shape[0]]
    assert min(fill) >= 0.92, f"Unused canvas in {path.name}: {fill}"
    sizes = [text.get_fontsize() for text in texts]
    audit = {
        "width_mm": float(width),
        "height_mm": float(height),
        "dpi": plot_settings.resolution["dpi"],
        "ink_bbox_fill": fill,
        "font_min_pt": min(sizes),
        "font_max_pt": max(sizes),
        "editable_pdf_text": True,
        "editable_svg_text": True,
        "content_inside_canvas": True,
    }
    path.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    plt.close(fig)


def _legend(output: Path, handles: list[Line2D]) -> None:
    fig = plt.figure(
        figsize=(plot_settings.preset_sizes["one_and_half"] / 25.4, 1), dpi=plot_settings.resolution["dpi"]
    )
    options = {
        "ncols": 2,
        "loc": "center",
        "columnspacing": 1,
        "handletextpad": 0.5,
        "labelspacing": 0.5,
        "fontsize": plot_settings.legend["font_size"],
    }
    legend = fig.legend(handles=handles, borderpad=0, **options)
    fig.canvas.draw()
    bbox = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    margin = 2 / 72
    width_mm = next(
        width for width in sorted(set(plot_settings.preset_sizes.values())) if width / 25.4 >= bbox.width + 2 * margin
    )
    fig.set_size_inches(width_mm / 25.4, bbox.height + 2 * margin)
    fig.canvas.draw()
    bbox = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    pixels = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    ink_y, _ = np.where(np.any(pixels < 245, axis=2))
    ink_height = (int(ink_y.max()) - int(ink_y.min()) + 1) / fig.dpi
    blank_leading = (bbox.height - ink_height) / 2
    # Arimo's text cells include blank leading; size this panel from its rendered glyphs.
    margin = max(plot_settings.linewidths["large"] / 72, -blank_leading + plot_settings.linewidths["small"] / 72)
    fig.set_size_inches(fig.get_figwidth(), ink_height + 2 * margin)
    legend.remove()
    anchor_margin = margin + blank_leading
    fig.legend(
        handles=handles,
        borderaxespad=0,
        borderpad=-blank_leading * 72 / plot_settings.legend["font_size"],
        mode="expand",
        bbox_to_anchor=(anchor_margin / fig.get_figwidth(), 0, 1 - 2 * anchor_margin / fig.get_figwidth(), 1),
        **options,
    )
    _save_tile(fig, output / "denovo_legend")


def _comparison(output: Path, rows: list[dict], handles: list[Line2D]) -> None:
    width = plot_settings.preset_sizes["double"] / 25.4
    panel_height = plot_settings.preset_sizes["0.4"] / 25.4
    fig, (recall_ax, curve_ax) = plt.subplots(
        ncols=2, figsize=(width, panel_height), dpi=plot_settings.resolution["dpi"]
    )
    _draw_recall(recall_ax, rows)
    _draw_precision_coverage(curve_ax, rows)
    recall_ax.set_title("Peptide recall")
    curve_ax.set_title("Precision versus coverage")
    fig.suptitle("De novo DDA HCD · native peptide mass metric", fontsize=plot_settings.axes["title_size"])
    legend = fig.legend(
        handles=handles,
        ncols=3,
        loc="lower center",
        borderaxespad=0,
        borderpad=0,
        columnspacing=1.5,
        handletextpad=0.5,
        labelspacing=0.5,
        fontsize=plot_settings.legend["font_size"],
    )
    fig.canvas.draw()
    bbox = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    margin = 2 / 72
    assert bbox.width + 2 * margin < width
    height = panel_height + bbox.height + 2 * margin
    fig.set_size_inches(width, height)
    legend.set_bbox_to_anchor((0.5, margin / height))
    fig.tight_layout(pad=0.3, w_pad=1, rect=(0, (bbox.height + 2 * margin) / height, 1, 1))
    _save_tile(fig, output / "denovo_comparison")


def main(
    root: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path("outputs/proteobench"),
    output: Annotated[Path, typer.Option()] = Path("outputs/proteobench/results/comparison"),
    metrics: Annotated[Path, typer.Option(help="AlphaNovo metrics JSON, relative to --root unless absolute.")] = Path(
        "results/dda/metrics.json"
    ),
) -> None:
    """Render the DDA comparison from native metrics and public submissions.

    Parameters
    ----------
    root : pathlib.Path
        Benchmark artifact root containing references/comparison_dda.
    output : pathlib.Path
        New ignored directory for figures, tables, input digests and render audits.
    metrics : pathlib.Path
        AlphaNovo metrics JSON, relative to root unless absolute.
    """
    output.mkdir(parents=True, exist_ok=False)
    apply_panel_style()
    mpl.rcParams.update({"savefig.bbox": None, "svg.hashsalt": "proteobench-comparison"})
    rows = _denovo(root, root / metrics)
    for name, draw in (("recall", _draw_recall), ("precision_coverage", _draw_precision_coverage)):
        fig, ax = plt.subplots(
            figsize=(plot_settings.preset_sizes["single"] / 25.4, plot_settings.preset_sizes["0.4"] / 25.4)
        )
        draw(ax, rows)
        fig.tight_layout(pad=0.3)
        _save_tile(fig, output / f"denovo_{name}")
    handles = [
        Line2D([], [], color=model_color(row["key"]), label=f"{_label(row)} · AUC {row['auc']:.3f}") for row in rows
    ]
    _legend(output, handles)
    _comparison(output, rows, handles)
    pd.DataFrame([{key: value for key, value in row.items() if key != "curve"} for row in rows]).to_csv(
        output / "denovo.csv", index=False
    )
    inputs = {Path(row["source"]) for row in rows}
    summary = {"input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(inputs)}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    typer.echo(str(output.resolve()))


if __name__ == "__main__":
    typer.run(main)
