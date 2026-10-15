"""Plot allele-specific presentation ranks against preserved EpiScan responses."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator
from matplotlib.transforms import Bbox

from alphanovo.utils.figures.defaults import plot_settings
from experiments.dark_immunopeptidome.shared.panel_style import (
    BLUE,
    INK,
    MUTED,
    apply_panel_style,
)

MM = 25.4
IDENTITIES = ("I/L-identical", "isobaric-only")
MARKERS = {"I/L-identical": "o", "isobaric-only": "^"}
FORMATS = ("pdf", "svg", "png")
app = typer.Typer(add_completion=False)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _boolean(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.lower()
    if not values.isin(("true", "false")).all():
        raise ValueError(f"Invalid boolean values in {series.name}")
    return values.eq("true")


def _load_tables(  # noqa: PLR0913
    predictions: Path,
    responses: Path,
    identities: Path,
    allele: str,
    response_threshold: float,
    expected_count: int,
    expected_positive: int,
) -> pd.DataFrame:
    binding = pd.read_csv(predictions, keep_default_na=False)
    screen = pd.read_csv(responses, keep_default_na=False)
    identity = pd.read_csv(identities, keep_default_na=False).rename(columns={"screened_peptide": "peptide"})
    if not binding["allele"].eq(allele).all():
        raise ValueError("Prediction table contains an unexpected allele")
    for frame, name in ((binding, "predictions"), (screen, "responses"), (identity, "identities")):
        if len(frame) != expected_count or frame["peptide"].duplicated().any():
            raise ValueError(f"Unexpected peptide count or duplicate peptide in {name}")
    if set(binding["peptide"]) != set(screen["peptide"]) or set(identity["peptide"]) != set(screen["peptide"]):
        raise ValueError("Encoded peptide identities differ across the three input tables")
    identity["identity_positive"] = _boolean(identity["positive"])
    frame = screen.merge(binding, on="peptide", validate="one_to_one").merge(
        identity[["peptide", "identity", "identity_positive"]], on="peptide", validate="one_to_one"
    )
    _validate_responses(frame, response_threshold, expected_positive)
    return frame


def _validate_responses(frame: pd.DataFrame, response_threshold: float, expected_positive: int) -> None:
    numeric = ["rank_el_percent", "score_el", "replicate_1", "replicate_2", "weighted_log2fc"]
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("The plotting input contains a nonfinite prediction or response")
    if not frame["rank_el_percent"].between(0, 100).all():
        raise ValueError("EL presentation ranks are outside the percentile range")
    if not frame["identity"].isin(IDENTITIES).all():
        raise ValueError("Unexpected sequence correspondence label")
    frame["is_binder"] = _boolean(frame["is_binder"])
    if not frame["is_binder"].equals(frame["identity_positive"]):
        raise ValueError("Original positivity labels disagree with the identity audit")
    if not frame["weighted_log2fc"].gt(response_threshold).equals(frame["is_binder"]):
        raise ValueError("Supplied positivity labels disagree with the inherited response threshold")
    if int(frame["is_binder"].sum()) != expected_positive:
        raise ValueError("The expected positive population changed")
    if not np.allclose((frame["replicate_1"] + frame["replicate_2"]) / 2, frame["weighted_log2fc"]):
        raise ValueError("Mean response differs from the supplied replicate average")


def _style_axis(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, pad=2, width=plot_settings.linewidths["small"])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def _points(ax: Axes, frame: pd.DataFrame, x: str, y: str) -> None:
    for positive in (False, True):
        for identity in IDENTITIES:
            subset = frame.loc[frame["is_binder"].eq(positive) & frame["identity"].eq(identity)]
            ax.scatter(
                subset[x],
                subset[y],
                s=plot_settings.marker_sizes["medium"],
                marker=MARKERS[identity],
                color=BLUE if positive else MUTED,
                linewidths=0,
                alpha=0.9 if positive else 0.55,
                zorder=3 if positive else 2,
            )


def _prediction_panel(ax: Axes, frame: pd.DataFrame, threshold: float, xscale: str) -> None:
    if xscale == "log" and frame["rank_el_percent"].le(0).any():
        raise ValueError("Zero EL ranks cannot be shown on a log axis; choose a display explicitly")
    _points(ax, frame, "rank_el_percent", "weighted_log2fc")
    ax.axhline(threshold, color=INK, linestyle=":", linewidth=plot_settings.linewidths["medium"], zorder=1)
    ax.set_xscale(xscale)
    if xscale == "log":
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=[]))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_xlabel("NetMHCpan EL rank (%)")
    ax.set_ylabel("EpiScan mean weighted log2 FC")
    ax.set_title(f"HLA-A*02:01 (n = {len(frame)})", pad=4)
    _style_axis(ax)


def _replicate_panel(ax: Axes, frame: pd.DataFrame, threshold: float) -> None:
    values = frame[["replicate_1", "replicate_2"]].to_numpy(dtype=float)
    lower, upper = float(values.min()), float(values.max())
    padding = (upper - lower) * 0.07
    limits = (lower - padding, upper + padding)
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.plot(limits, limits, color=MUTED, linewidth=plot_settings.linewidths["medium"], zorder=1)
    ax.plot(
        limits,
        [2 * threshold - value for value in limits],
        color=INK,
        linestyle=":",
        linewidth=plot_settings.linewidths["medium"],
        zorder=1,
    )
    _points(ax, frame, "replicate_1", "replicate_2")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Replicate 1 weighted log2 FC")
    ax.set_ylabel("Replicate 2 weighted log2 FC")
    ax.set_title(f"EpiScan (n = {len(frame)})", pad=4)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    _style_axis(ax)


def _ink_fraction(fig: Figure) -> list[float]:
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    ink = pixels[:, :, :3].min(axis=2) < 245
    y, x = np.nonzero(ink)
    if len(x) == 0:
        raise ValueError("Figure contains no visible ink")
    return [float((x.max() - x.min() + 1) / pixels.shape[1]), float((y.max() - y.min() + 1) / pixels.shape[0])]


def _save(fig: Figure, output: Path, stem: str) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes]
    boxes += [text.get_window_extent(renderer) for text in fig.texts]
    boxes += [key.get_window_extent(renderer) for key in fig.legends]
    if boxes:
        bounds = Bbox.union(boxes)
        if (
            bounds.x0 < -0.5
            or bounds.y0 < -0.5
            or bounds.x1 > fig.bbox.width + 0.5
            or bounds.y1 > fig.bbox.height + 0.5
        ):
            raise ValueError(f"{stem} content extends beyond its fixed canvas: {bounds}")
    size = (fig.get_size_inches() * MM).tolist()
    geometry = {"stem": stem, "size_mm": size, "ink_fraction": _ink_fraction(fig)}
    for extension in FORMATS:
        fig.savefig(output / f"{stem}.{extension}", dpi=plot_settings.resolution["dpi"], bbox_inches=None)
    plt.close(fig)
    return geometry


def _legend_handles(frame: pd.DataFrame, threshold: float) -> list[Line2D]:
    positive = int(frame["is_binder"].sum())
    below = len(frame) - positive
    handles = [
        Line2D([], [], marker="o", ls="none", color=BLUE, label=f"Mean > {threshold:g} ({positive}/{len(frame)})"),
        Line2D([], [], marker="o", ls="none", color=MUTED, label=f"Mean ≤ {threshold:g} ({below}/{len(frame)})"),
        *[
            Line2D(
                [],
                [],
                marker=MARKERS[identity],
                ls="none",
                color=INK,
                label=f"{identity} ({int(frame['identity'].eq(identity).sum())})",
            )
            for identity in IDENTITIES
        ],
    ]
    for handle in handles:
        handle.set_markersize(np.sqrt(plot_settings.marker_sizes["medium"]))
        handle.set_markeredgewidth(0)
    return handles


def _legend(frame: pd.DataFrame, threshold: float, output: Path) -> dict:
    handles = _legend_handles(frame, threshold)
    fig = plt.figure(figsize=(plot_settings.preset_sizes["0.725"] / MM, 12 / MM), dpi=plot_settings.resolution["dpi"])
    key = fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0, 1),
        ncols=2,
        borderaxespad=0,
        borderpad=0,
        handlelength=0.8,
        handletextpad=0.5,
        columnspacing=1.0,
        frameon=False,
    )
    fig.canvas.draw()
    bounds = key.get_window_extent(fig.canvas.get_renderer())
    margin = 1.5
    fig.set_size_inches((bounds.width + 2 * margin) / fig.dpi, (bounds.height + 2 * margin) / fig.dpi)
    key.set_bbox_to_anchor((margin / fig.bbox.width, 1 - margin / fig.bbox.height))
    return _save(fig, output, "legend")


def _standalone(frame: pd.DataFrame, threshold: float, xscale: str, output: Path) -> list[dict]:
    width = plot_settings.preset_sizes["0.33"]
    height = width * 1.04
    results = []
    for name in ("prediction_response", "replicate_responses"):
        fig = plt.figure(figsize=(width / MM, height / MM), dpi=plot_settings.resolution["dpi"])
        ax = fig.add_axes((0.18, 0.13, 0.80, 0.78))
        if name == "prediction_response":
            _prediction_panel(ax, frame, threshold, xscale)
        else:
            _replicate_panel(ax, frame, threshold)
        results.append(_save(fig, output, name))
    return results


def _composite(frame: pd.DataFrame, threshold: float, xscale: str, output: Path) -> dict:
    width = plot_settings.preset_sizes["0.725"]
    height = width * 0.57
    fig = plt.figure(figsize=(width / MM, height / MM), dpi=plot_settings.resolution["dpi"])
    left = fig.add_axes((0.12, 0.25, 0.36, 0.62))
    right = fig.add_axes((0.61, 0.25, 0.36, 0.62))
    _prediction_panel(left, frame, threshold, xscale)
    _replicate_panel(right, frame, threshold)
    fig.legend(
        handles=_legend_handles(frame, threshold),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncols=2,
        frameon=False,
        borderpad=0,
        borderaxespad=0,
        handlelength=0.8,
        handletextpad=0.5,
        columnspacing=1.0,
    )
    for letter, x in (("a", 1 / width), ("b", 0.5 + 1 / width)):
        fig.text(
            x,
            1 - 1 / height,
            letter,
            ha="left",
            va="top",
            fontsize=plot_settings.panel_label["size"],
            weight=plot_settings.panel_label["weight"],
        )
    return _save(fig, output, "episcan_binding")


def _caption(frame: pd.DataFrame, threshold: float, xscale: str) -> str:
    return (
        "Allele-specific presentation prediction and EpiScan responses. "
        f"All {len(frame)} assay-encoded peptides matching the accepted noncanonical MS population are retained. "
        "a, NetMHCpan 4.2 HLA-A*02:01 eluted-ligand (EL) percentile rank versus the supplied mean weighted "
        f"log2 fold change. The EL rank axis is {xscale}; lower ranks indicate higher predicted presentation. "
        "These are presentation ranks, not experimentally measured binding affinities. "
        "b, Supplied weighted log2 fold changes from the two EpiScan replicates; the solid line denotes equality. "
        f"Blue denotes the original positive criterion, mean weighted log2 fold change > {threshold:g}, "
        "and grey denotes other screened peptides. The dotted lines show this same mean-response criterion; "
        "no separate replicate threshold is applied. Circles indicate I/L-identical correspondence to a DIA "
        "assignment and triangles indicate correspondence requiring additional isobaric substitutions. "
        "Predictions use the actual assay-encoded spelling, including its isoleucine/leucine identities. "
        "No prediction cutoff or sequence exclusion is applied.\n"
    )


@app.command()
def render(  # noqa: PLR0913
    predictions: Path = typer.Option(..., exists=True, dir_okay=False),
    responses: Path = typer.Option(..., exists=True, dir_okay=False),
    identities: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = typer.Option(...),
    allele: str = typer.Option(...),
    response_threshold: float = typer.Option(...),
    expected_count: int = typer.Option(...),
    expected_positive: int = typer.Option(...),
    rank_axis: str = typer.Option("log"),
) -> None:
    """Render preserved responses without introducing prediction cutoffs or statistics."""
    if rank_axis not in ("log", "linear"):
        raise ValueError("rank-axis must be log or linear")
    frame = _load_tables(
        predictions, responses, identities, allele, response_threshold, expected_count, expected_positive
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    apply_panel_style()
    frame.to_csv(output_dir / "plot_data.csv", index=False)
    geometry = _standalone(frame, response_threshold, rank_axis, output_dir)
    geometry.append(_legend(frame, response_threshold, output_dir))
    geometry.append(_composite(frame, response_threshold, rank_axis, output_dir))
    (output_dir / "caption.txt").write_text(_caption(frame, response_threshold, rank_axis))
    fonts = {
        weight: font_manager.findfont(font_manager.FontProperties(family="Arimo", weight=weight))
        for weight in ("normal", "bold")
    }
    receipt = {
        "input_sha256": {str(path.resolve()): _sha256(path) for path in (predictions, responses, identities)},
        "producer_sha256": _sha256(Path(__file__)),
        "allele": allele,
        "response_threshold": response_threshold,
        "expected_count": expected_count,
        "expected_positive": expected_positive,
        "rank_axis": rank_axis,
        "scientific_statistics": "none",
        "prediction_filter": "none",
        "sequence_exclusions": "none",
        "fonts": fonts,
        "geometry": geometry,
    }
    artifacts = sorted(output_dir.glob("*"))
    receipt["output_sha256"] = {path.name: _sha256(path) for path in artifacts if path.is_file()}
    (output_dir / "render_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info(f"Rendered {len(frame)} encoded peptides to {output_dir}")


if __name__ == "__main__":
    app()
