"""Render intact-search Figure 5 and prepare truthful fresh validation inputs."""

import copy
import importlib.util
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from types import ModuleType
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer
from loguru import logger
from lxml import etree
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import Bbox
from PIL import Image

from alphanovo.utils import entrapment
from alphanovo.utils.figures.defaults import plot_settings
from experiments.metaproteomics_explorations import (
    figure5_assessments,
    figure5_search_results,
    figure5_validation_artwork,
    figures,
    file_relations,
    reinjection_catalog,
    reinjection_index,
    reinjection_provenance,
)
from experiments.metaproteomics_explorations import reinjection_raw_cache as raw_cache
from experiments.metaproteomics_explorations import reinjection_results as results
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations import reinjection_screen_workflow as screen_workflow
from experiments.metaproteomics_explorations import uhgp_clustering_population as population
from experiments.metaproteomics_explorations.manuscript import manuscript_style
from scripts.dda_search import peptide_inputs

app = typer.Typer(add_completion=False, no_args_is_help=True)
SHARED = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping")
CFROOT = SHARED.parent / "reinjection_crossfit_20260927T093746Z_29242c16"
PT = plot_settings.font_sizes["small"]
BLUE = figures.ASSIGNMENT_ALPHANOVO_FILL
GREY = figures.ASSIGNMENT_BASIS_FILL
INK = figures.TREE_INK
SVG = "{http://www.w3.org/2000/svg}"
MAIN_ORDER = ("heldout", "assignment", "resolution", "provenance", "foods", "taxonomy")
QUALIFICATION = (
    "Frozen historical discovery screening is reused without rescreening or recertification. "
    "Fresh search acceptance and validation observations belong to the intact search generation. "
    "Incomplete or invalid assessment cannot certify absence or non-recovery. "
    "The all-twelve discovery condition includes evaluation injections; technical injections are not biological replicates."
)
PREFIX = "experiments.metaproteomics_explorations."
MINUS = "AN\u2212"


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _numpy_json(value: np.ndarray | np.generic) -> list | float | int | bool:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False, default=_numpy_json)
        handle.write("\n")


def _publish_guarded(source: Path, output: Path, validate: Callable[[], None]) -> dict:
    validate()
    receipt = file_relations.publish_completed_directory(source, output)
    published = output.lstat()
    try:
        validate()
    except BaseException:
        current = output.lstat()
        if (current.st_dev, current.st_ino) != (published.st_dev, published.st_ino):
            raise RuntimeError("Failed publication destination was replaced; refusing unrelated cleanup") from None
        shutil.rmtree(output)
        raise
    return receipt


def _external_identities(value: object, private: Path, *, outputs: bool = False) -> Iterator[dict]:
    if isinstance(value, dict):
        if {"path", "sha256", "size"} <= value.keys():
            path = Path(value["path"])
            if not path.is_absolute():
                target = (private / "artwork" / path).resolve()
                if not outputs or not target.is_relative_to(private):
                    raise ValueError("Relative artwork identities must name declared internal outputs")
                actual = peptide_inputs.file_identity(target)
                if any(actual[key] != value[key] for key in ("sha256", "size")):
                    raise ValueError(f"Relative artwork output changed: {path}")
            elif not path.resolve().is_relative_to(private):
                yield value
        for key, child in value.items():
            yield from _external_identities(child, private, outputs=outputs or key == "outputs")
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _external_identities(child, private, outputs=outputs)


def _staged_render(callback: Callable, output: Path, scratch_root: Path) -> dict:
    if output.exists() or output.resolve().is_relative_to((SHARED / "summary").resolve()):
        raise ValueError("Artwork publication requires a new generation destination")
    with TemporaryDirectory(prefix="figure5-artwork-", dir=scratch_root) as temporary:
        root = Path(temporary)
        log = root / "stage.log"
        sink = logger.add(log)
        producers = [
            peptide_inputs.file_identity(Path(module.__file__))
            for module in (
                sys.modules[__name__],
                figure5_validation_artwork,
                figures,
                file_relations,
                peptide_inputs,
                entrapment,
            )
        ]
        try:
            record = callback(root / "family", root)
        finally:
            logger.remove(sink)
        shutil.move(log, root / "family/stage.log")

        def unchanged() -> None:
            for identity in [*producers, *_external_identities(record, root / "family")]:
                peptide_inputs.validate_file_identity(identity, "unchanged artwork publication input")

        return _publish_guarded(root / "family", output, unchanged)


def _fresh(output: Path, run_root: Path, staging_root: Path | None = None) -> Path:
    output, run_root = output.resolve(), (staging_root or run_root).resolve()
    if staging_root is not None and (run_root.stat().st_mode & 0o077):
        raise ValueError("Artwork staging must use a private directory")
    if not output.is_relative_to(run_root) or output == run_root:
        raise ValueError("Output must be a new child of the intact run root")
    if output.is_relative_to((SHARED / "summary").resolve()):
        raise ValueError("Canonical artwork is not a stage output")
    output.mkdir(parents=True, exist_ok=False)
    return output


def _completed(directory: Path, required: set[str]) -> tuple[dict, dict[str, Path]]:
    marker = directory / "COMPLETE.json"
    record = _json(marker)
    if record.get("status") != "complete" and record.get("complete") is not True:
        raise ValueError(f"Stage is not complete: {marker}")
    if required and required - set(record["outputs"]):
        raise ValueError(f"Completed stage omits required outputs: {required - set(record['outputs'])}")
    paths = {}
    for name in required:
        identity = record["outputs"][name]
        peptide_inputs.validate_file_identity(identity, f"Figure 5 input {name}")
        paths[name] = Path(identity["path"])
    return record, paths


def validate_endpoints(endpoints: dict, yields: dict) -> None:
    """Validate source partitions and ratio denominators before drawing.

    Parameters
    ----------
    endpoints : dict
        Qualifying pooled PSM and supported peptide-report group counts.
    yields : dict
        Matched reinjection AN-only group yields for A, B and C.
    """
    for label in ("AN\u2212", "AN+"):
        psm, groups = endpoints["psm"][label], endpoints["ambiguity_groups"][label]
        for row in (psm, groups):
            if any(type(value) is not int or value < 0 for value in row.values()):
                raise ValueError("Endpoint counts must be nonnegative integers")
        if sum(psm[key] for key in ("reference", "appended", "unresolved")) != psm["total"]:
            raise ValueError("PSM source partition does not reconcile")
        known = sum(groups[key] for key in ("reference_only", "appended_only", "shared_source"))
        if not 0 <= groups["total"] - known <= groups["unresolved"]:
            raise ValueError("Peptide-report group sources do not reconcile with the unresolved audit")
        if groups["any_appended"] != groups["appended_only"] + groups["shared_source"]:
            raise ValueError("Any-appended count does not reconcile")
    _validate_yields(yields)


def _validate_yields(yields: dict) -> None:
    rows = yields["per_fold"]
    if len(rows) != 3 or {row["fold"] for row in rows} != {"A", "B", "C"}:
        raise ValueError("Require exactly the three matched reinjection folds")
    for row in rows:
        numerator, denominator = row["heldout_an_only_groups"], row["all12_an_only_groups"]
        if numerator < 0 or denominator < 0:
            raise ValueError("Negative group yield")
        if denominator == 0:
            if row["yield_percent"] is not None:
                raise ValueError("Zero denominator must have explicitly undefined yield")
        elif row["yield_percent"] is None or not math.isclose(row["yield_percent"], 100 * numerator / denominator):
            raise ValueError("Yield percentage does not match its denominator")


def food_display(rows: pd.DataFrame, canonical: dict) -> list[dict]:
    """Preserve named taxa and recompute complete AN-supported food tails.

    Parameters
    ----------
    rows : pandas.DataFrame
        Fresh counts for the unchanged FoodOn-associated species catalogue.
    canonical : dict
        Bound current artwork defining the named displayed taxa.

    Returns
    -------
    list of dict
        Named rows and pooled tails with explicit member identities.
    """
    if rows.species_taxid.duplicated().any() or rows.appended_peptides.lt(0).any():
        raise ValueError("Food counts repeat species or contain negative values")
    groups = canonical["checks"]["food_panels"]["main_bars"]["groups"]
    display = []
    for group, definition in groups.items():
        current = rows.loc[rows.food_group.eq(group)].set_index("species_taxid")
        named = [row for row in definition["display_rows"] if row["represented_species"] == 1]
        named_ids = {int(row["member_taxids"][0]) for row in named}
        if named_ids - set(current.index):
            raise ValueError("Frozen named food taxa are missing from the new catalogue")
        for row in named:
            taxid = int(row["member_taxids"][0])
            display.append(
                {
                    "food_group": group,
                    "food_name": row["food_name"],
                    "member_taxids": [taxid],
                    "appended_peptides": int(current.loc[taxid, "appended_peptides"]),
                    "represented_species": 1,
                }
            )
        tail = current.loc[~current.index.isin(named_ids) & current.appended_peptides.gt(0)]
        display.append(
            {
                "food_group": group,
                "food_name": f"Other {group}s ({len(tail)})",
                "member_taxids": sorted(map(int, tail.index)),
                "represented_species": len(tail),
                "appended_peptides": int(tail.appended_peptides.sum()),
            }
        )
    represented = [taxid for row in display for taxid in row["member_taxids"]]
    positive = set(rows.loc[rows.appended_peptides.gt(0), "species_taxid"])
    if len(represented) != len(set(represented)) or not positive <= set(represented):
        raise ValueError("Food display omits or duplicates AN-supported catalogue taxa")
    return display


def _axes(fig: plt.Figure, box: tuple, panel: tuple, *, polar: bool = False) -> plt.Axes:
    x, top, _, height = panel
    left, bottom, span, rise = box
    total_width, total_height = fig.get_size_inches() * 25.4
    return fig.add_axes(
        (
            (x + left) / total_width,
            (total_height - top - height + bottom) / total_height,
            span / total_width,
            rise / total_height,
        ),
        projection="polar" if polar else None,
    )


def _title(fig: plt.Figure, panel: tuple, text: str) -> None:
    if fig.get_label() == "canonical-assembly" or any(artist.get_text() == text for artist in fig.texts):
        return
    x, top, _, _ = panel
    width, height = fig.get_size_inches() * 25.4
    fig.text((x + 3) / width, 1 - (top + 0.35) / height, text, va="top", fontsize=PT, color=INK)


def _heldout(fig: plt.Figure, panel: tuple, yields: dict) -> None:
    _, _, width, height = panel
    _title(fig, panel, "Reference building and search")
    ax = _axes(fig, (0.35, 0.35, width - 0.7, height - 4), panel)
    ax.set(xlim=(0, width - 0.7), ylim=(height - 4, 0))
    ax.set_axis_off()
    inset, row_height = 8.5, 2.6
    span = (width - 0.7 - inset) / 3
    for column, (fold, injections) in enumerate((("A", "1/4/7/10"), ("B", "2/5/8/11"), ("C", "3/6/9/12"))):
        ax.text(inset + (column + 0.5) * span, 0, fold + "\n" + injections, ha="center", va="top", fontsize=PT)
    for row, fold in enumerate("ABC"):
        y = 5 + row * row_height
        ax.text(0, y + row_height / 2, f"Split {fold}", va="center", fontsize=PT)
        for column in range(3):
            ax.add_patch(
                Rectangle(
                    (inset + column * span, y),
                    span,
                    row_height,
                    facecolor=BLUE if row == column else "white",
                    alpha=0.25 if row == column else 1,
                    edgecolor=INK,
                    linewidth=plot_settings.linewidths["small"],
                )
            )
            ax.text(
                inset + (column + 0.5) * span,
                y + row_height / 2,
                "S" if row == column else "R",
                ha="center",
                va="center",
                fontsize=PT,
            )
    ax.text(0, 13.3, "R: Reference building (8 injections)\nS: Search (4 injections)", va="top", fontsize=PT)
    maximum = max(100, *(row["yield_percent"] or 0 for row in yields["per_fold"]))
    for number, row in enumerate(sorted(yields["per_fold"], key=lambda value: value["fold"])):
        y = 19 + number * 3.5
        ax.text(0, y + 1, f"Split {row['fold']}", va="center", fontsize=PT)
        value = row["yield_percent"]
        if value is None:
            ax.text(inset, y + 1, "Undefined (denominator 0)", va="center", fontsize=PT)
        else:
            length = value / maximum * (width - 0.7 - inset)
            ax.barh(y + 1, length, left=inset, height=2.1, color=BLUE)
            ax.text(inset + length / 2, y + 1, f"{value:.1f}%", va="center", ha="center", color="white", fontsize=PT)
    line = inset + 100 / maximum * (width - 0.7 - inset)
    ax.plot([line, line], [18, 29], color=INK, linestyle="--", linewidth=plot_settings.linewidths["small"])
    ax.text((width - 0.7) / 2, height - 4, "AN-only group yield / all-12 (%)", ha="center", va="bottom", fontsize=PT)


def _assignment_row_geometry(height: float) -> tuple[float, float]:
    row_height = (height - 4) / 2
    label_height = figures._text_extent_mm("Hg", PT, 1)[1]
    clearance = label_height / 4
    gaps = (
        0.28 * row_height - label_height - 1.2,
        0.32 * row_height - 2.4,
        0.4 * row_height - label_height - 1.6,
    )
    if not math.isfinite(row_height) or min(gaps) < clearance:
        raise ValueError("Search-yield panel rows cannot fit their labels, bars and scale")
    return row_height, label_height


def _assignment_scale(ax: plt.Axes, geometry: tuple[float, float, float], maximum: int, units: str) -> None:
    inset, span, tick_top = geometry
    baseline = tick_top - 0.4
    ax.plot([inset, inset + span], [baseline, baseline], color=INK, linewidth=plot_settings.linewidths["small"])
    for x, text, anchor in (
        (inset, "0", "left"),
        (inset + span / 2, units, "center"),
        (inset + span, str(maximum), "right"),
    ):
        ax.text(x, tick_top, text, va="top", ha=anchor, fontsize=PT)


def _assignment(fig: plt.Figure, panel: tuple, endpoints: dict) -> None:
    endpoints = copy.deepcopy(endpoints)
    for groups in endpoints["ambiguity_groups"].values():
        groups["unresolved_only"] = groups["total"] - sum(
            groups[key] for key in ("reference_only", "appended_only", "shared_source")
        )
    _, _, width, height = panel
    _title(fig, panel, "Search yield")
    ax = _axes(fig, (0.35, 0.35, width - 0.7, height - 4), panel)
    ax.set(xlim=(0, width - 0.7), ylim=(height - 4, 0))
    ax.set_axis_off()
    specifications = (
        ("psm", "PSMs", ("reference", "appended", "unresolved"), 1e6, "million PSMs"),
        (
            "ambiguity_groups",
            "Peptides",
            ("reference_only", "appended_only", "shared_source", "unresolved_only"),
            1e3,
            "thousand groups",
        ),
    )
    row_height, label_height = _assignment_row_geometry(height)
    for number, (key, heading, columns, unit, units) in enumerate(specifications):
        rows = endpoints[key]
        top = number * row_height
        maximum = max(rows[label]["total"] for label in ("AN\u2212", "AN+")) / unit
        maximum = max(1, math.ceil(maximum))
        inset, span = 4.5, width - 0.7 - 4.5
        change = (
            None if rows["AN\u2212"]["total"] == 0 else 100 * (rows["AN+"]["total"] / rows["AN\u2212"]["total"] - 1)
        )
        ax.text(0, top, heading, va="top", fontsize=PT)
        ax.text(
            width - 0.7, top, "Undefined" if change is None else f"{change:+.1f}%", ha="right", va="top", fontsize=PT
        )
        for y, label in ((top + row_height * 0.28, "AN\u2212"), (top + row_height * 0.6, "AN+")):
            ax.text(0, y, label, va="center", fontsize=PT)
            offset = 0
            for category in columns:
                count = rows[label][category]
                length = count / unit / maximum * span
                fill = (
                    GREY if category.startswith("reference") else BLUE if category.startswith("appended") else "white"
                )
                ax.barh(
                    y,
                    length,
                    left=inset + offset,
                    height=2.4,
                    color=fill,
                    hatch="////"
                    if category == "shared_source"
                    else ".."
                    if category.startswith("unresolved")
                    else None,
                    edgecolor=INK if fill == "white" else "none",
                    linewidth=plot_settings.linewidths["small"] if fill == "white" else 0,
                )
                if length > 8 and fill != "white":
                    ax.text(
                        inset + offset + length / 2,
                        y,
                        f"{count / unit:.2f}{'M' if unit == 1e6 else 'k'}",
                        ha="center",
                        va="center",
                        fontsize=PT,
                        color="white" if fill == BLUE else INK,
                    )
                offset += length
        _assignment_scale(ax, (inset, span, top + row_height - label_height), maximum, units)


def _percentages(fig: plt.Figure, panel: tuple, rows: list[dict], title: str, denominator: int) -> None:
    _, _, width, height = panel
    _title(fig, panel, title)
    ax = _axes(fig, (0.35, 0.35, width - 0.7, height - 4), panel)
    ax.set(xlim=(0, width - 0.7), ylim=(height - 4, 0))
    ax.set_axis_off()
    pitch = (height - 7) / len(rows)
    gap = figures._text_extent_mm("Hg", PT, 1)[1]
    start = max(figures._text_extent_mm(row["display"], PT, 1)[0] for row in rows) + gap
    span = width - 0.7 - start - figures._text_extent_mm("100.0%", PT, 1)[0] - gap
    if span <= 0:
        raise ValueError("Percentage labels leave no room for bars in the preserved panel")
    for number, row in enumerate(rows):
        y = pitch * (number + 0.35)
        value = 100 * row["count"] / denominator if denominator else 0
        ax.text(0, y, row["display"], va="center", fontsize=PT)
        ax.barh(y, span * value / 100, left=start, height=min(1.6, pitch * 0.7), color=row["color"])
        ax.text(
            width - 0.7,
            y,
            f"{value:.1f}%" if value >= 0.1 or value == 0 else f"{value:.3f}%",
            ha="right",
            va="center",
            fontsize=PT,
        )
    ax.text(0, height - 4, f"N = {denominator:,} UniRef hits", va="bottom", fontsize=PT)


def _foods(fig: plt.Figure, panel: tuple, rows: list[dict]) -> None:
    _, _, width, height = panel
    _title(fig, panel, "Food-associated AlphaNovo hits")
    groups = sorted({row["food_group"] for row in rows})
    maximum = max(1, *(row["appended_peptides"] for row in rows))
    gap = figures._text_extent_mm("Hg", PT, 1)[1]
    start = max(figures._text_extent_mm(row["food_name"], PT, 1)[0] for row in rows) + gap
    count_width = figures._text_extent_mm(f"{maximum:,}", PT, 1)[0]
    for number, group in enumerate(groups):
        selected = [row for row in rows if row["food_group"] == group]
        ax = _axes(fig, (0.35 + number * width / 2, 0.35, width / 2 - 0.7, height - 4), panel)
        span = width / 2 - 0.7
        ax.set(xlim=(0, span), ylim=(height - 4, 0))
        ax.set_axis_off()
        bar_span = span - start - count_width - gap
        if bar_span <= 0:
            raise ValueError("Food labels leave no room for bars in the preserved panel")
        pitch = (height - 8) / max(1, len(selected))
        ax.text(0, 0, group.title() + "s", va="top", fontsize=PT)
        for index, row in enumerate(selected):
            y = 3 + index * pitch
            label = row["food_name"]
            ax.text(0, y, label, va="center", fontsize=PT)
            count = row["appended_peptides"]
            ax.barh(y, bar_span * count / maximum, left=start, height=min(1.5, pitch * 0.7), color=BLUE)
            ax.text(span, y, f"{count:,}", ha="right", va="center", fontsize=PT)
        ax.text(0, height - 4, "Distinct AN-appended peptides", va="bottom", fontsize=PT)


def _taxonomy(fig: plt.Figure, panel: tuple, micro: pd.DataFrame) -> None:
    _, _, width, height = panel
    _title(fig, panel, "Common NCBI taxonomy")
    ax = _axes(fig, (0.35, 0.35, width - 0.7, height - 4), panel, polar=True)
    root = figures._build_taxonomy_tree(micro)
    figures._draw_taxonomy_tree(
        ax, root, micro, label_pt=PT, hub_text=f"Phylum identified\n{root.n_peptides:,} peptides"
    )


def _ink(path: Path) -> dict:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
        y, x = np.where(pixels.min(axis=2) < 235)
        if not len(x):
            raise ValueError(f"Empty artwork: {path}")
        return {
            "width": float((x.max() - x.min() + 1) / image.width),
            "height": float((y.max() - y.min() + 1) / image.height),
            "pixels": list(image.size),
        }


def _check_strokes(fig: plt.Figure) -> None:
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for artist in [*ax.lines, *ax.spines.values(), *ax.patches, *ax.collections]:
            if not artist.get_visible() or artist.get_alpha() == 0:
                continue
            if isinstance(artist, Patch) and to_rgba(artist.get_edgecolor())[3] == 0:
                continue
            widths = np.atleast_1d(artist.get_linewidth())
            if any(value > 0 and not 0.25 <= value <= 1 for value in widths):
                raise ValueError("Visible stroke outside 0.25-1 pt")


def _check_figure(fig: plt.Figure) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [*fig.texts, *(text for ax in fig.axes if ax.get_visible() for text in ax.texts)]
    texts.extend(text for legend in fig.legends for text in legend.get_texts())
    for ax in fig.axes:
        if ax.get_visible() and ax.axison:
            texts.extend([ax.title, ax.xaxis.label, ax.yaxis.label])
            for ticks, labels, bounds in (
                (ax.get_xticks(), ax.get_xticklabels(), ax.get_xlim()),
                (ax.get_yticks(), ax.get_yticklabels(), ax.get_ylim()),
            ):
                texts.extend(
                    label for value, label in zip(ticks, labels, strict=True) if min(bounds) <= value <= max(bounds)
                )
        if ax.get_visible() and ax.get_legend() is not None:
            texts.extend(ax.get_legend().get_texts())
    for text in texts:
        if not text.get_visible() or not text.get_text():
            continue
        if not 5 <= float(text.get_fontsize()) <= 7:
            raise ValueError(f"Text outside 5-7 pt: {text.get_text()}")
        box = text.get_window_extent(renderer)
        if box.x0 < -0.5 or box.y0 < -0.5 or box.x1 > fig.bbox.width + 0.5 or box.y1 > fig.bbox.height + 0.5:
            raise ValueError(f"Clipped text: {text.get_text()}")
    _check_strokes(fig)
    width, height = fig.get_size_inches() * 25.4
    if width > 183.01 or height > 170.01:
        raise ValueError("Figure exceeds publication dimensions")
    return {
        "width_mm": float(width),
        "height_mm": float(height),
        "text_clipping": False,
        "text_band_pt": [5, 7],
        "stroke_band_pt": [0.25, 1],
        "dpi": plot_settings.resolution["dpi"],
    }


def _save(fig: plt.Figure, stem: Path, *, minimum_ink: bool = True) -> dict:
    stem.parent.mkdir(parents=True, exist_ok=True)
    checked = _check_figure(fig)
    outputs = {}
    for suffix in ("pdf", "svg", "png"):
        path = stem.with_suffix("." + suffix)
        fig.savefig(path, dpi=plot_settings.resolution["dpi"], bbox_inches=None, pad_inches=0)
        outputs[suffix] = peptide_inputs.file_identity(path)
    ink = _ink(stem.with_suffix(".png"))
    if minimum_ink and min(ink["width"], ink["height"]) < 0.92:
        raise ValueError(f"Artwork ink fill below 92%: {stem.name}: {ink}")
    return checked | {"ink": ink, "outputs": outputs}


def _panel_export(fig: plt.Figure, axes: list, texts: list, stem: Path) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = Bbox.union(
        [ax.get_tightbbox(renderer) for ax in axes] + [text.get_window_extent(renderer) for text in texts]
    )
    bounds = bounds.transformed(fig.dpi_scale_trans.inverted())
    pad = plot_settings.linewidths["small"] / 72
    width = min(value for value in plot_settings.preset_sizes.values() if value / 25.4 >= bounds.width + 2 * pad) / 25.4
    scale = (width - 2 * pad) / bounds.width
    height = bounds.height * scale + 2 * pad
    original = fig.get_size_inches().copy()
    positions = [(ax, ax.get_position().frozen()) for ax in axes]
    text_positions = [
        (text, text.get_position(), text.get_transform(), text.get_transform().transform(text.get_position()) / fig.dpi)
        for text in texts
    ]
    visible = [(artist, artist.get_visible()) for artist in [*fig.axes, *fig.texts]]
    dx, dy = pad - bounds.x0 * scale, pad - bounds.y0 * scale
    try:
        for artist, _ in visible:
            artist.set_visible(artist in axes or artist in texts)
        fig.set_size_inches(width, height)
        for ax, box in positions:
            ax.set_position(
                (
                    (box.x0 * original[0] * scale + dx) / width,
                    (box.y0 * original[1] * scale + dy) / height,
                    box.width * original[0] * scale / width,
                    box.height * original[1] * scale / height,
                )
            )
        for text, _, _, xy in text_positions:
            text.set_transform(fig.dpi_scale_trans)
            text.set_position((xy[0] * scale + dx, xy[1] * scale + dy))
        return _save(fig, stem)
    finally:
        fig.set_size_inches(*original)
        for ax, box in positions:
            ax.set_position(box)
        for text, xy, transform, _ in text_positions:
            text.set_transform(transform)
            text.set_position(xy)
        for artist, state in visible:
            artist.set_visible(state)


def _workflow_legend(output: Path) -> dict:
    fig = _figure(plot_settings.preset_sizes["0.5"], 30)
    handles = [
        Line2D(
            [],
            [],
            color=figures.TREE_POOLED_FILL,
            linewidth=plot_settings.linewidths["medium"],
            label="Shared upstream stage",
        ),
        Patch(
            facecolor=figures.SCHEMATIC_VARIANT_COLOR,
            alpha=0.18,
            edgecolor="none",
            label="Varying stage and downstream replication",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=1.5,
            color=BLUE,
            alpha=0.55,
            label="One within-group run pair (unique AN+ peptides)",
        ),
        Patch(
            facecolor="none",
            edgecolor=INK,
            linewidth=plot_settings.linewidths["large"],
            label="Box: interquartile range; line: median",
        ),
        Line2D(
            [],
            [],
            color=INK,
            linewidth=plot_settings.linewidths["large"],
            label="Whiskers: observations within 1.5 interquartile ranges",
        ),
    ]
    legend = fig.legend(handles=handles, loc="center", frameon=False, fontsize=PT, borderpad=0)
    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    ink_width = box.width / fig.dpi * 25.4
    pad = plot_settings.linewidths["small"] * 25.4 / 72
    width = min(value for value in plot_settings.preset_sizes.values() if value >= ink_width + 2 * pad)
    size = PT * (width - 2 * pad) / ink_width
    if not plot_settings.font_sizes["small"] <= size <= plot_settings.font_sizes["large"]:
        raise ValueError("Workflow legend cannot fill a preset within the text band")
    legend.remove()
    legend = fig.legend(handles=handles, loc="center", frameon=False, fontsize=size, borderpad=0)
    fig.canvas.draw()
    height = legend.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi * 25.4 + 2 * pad
    fig.set_size_inches(width / 25.4, height / 25.4)
    result = _save(fig, output / "fig5_workflow_jaccard_legend")
    plt.close(fig)
    return result


def _letter_layer(fig: plt.Figure, positions: dict[str, tuple], stem: Path, *, baseline: bool = True) -> dict:
    width, height = fig.get_size_inches() * 25.4
    layer = plt.figure(figsize=fig.get_size_inches(), dpi=plot_settings.resolution["dpi"])
    layer.patch.set_alpha(0)
    for letter, (x, top) in positions.items():
        layer.text(
            x / width,
            1 - top / height,
            letter,
            va="baseline" if baseline else "top",
            fontsize=plot_settings.font_sizes["large"],
            weight=plot_settings.panel_label["weight"],
            gid=f"assembly-letter:{letter}",
        )
        fig.text(
            x / width,
            1 - top / height,
            letter,
            va="baseline" if baseline else "top",
            fontsize=plot_settings.font_sizes["large"],
            weight=plot_settings.panel_label["weight"],
            gid=f"assembly-letter:{letter}",
        )
    record = _save(layer, stem, minimum_ink=False)
    plt.close(layer)
    return record


def _group_letters(path: Path) -> None:
    tree = etree.parse(str(path))
    layer = etree.Element(SVG + "g", id="assembly-lettering")
    for node in list(tree.getroot().iter(SVG + "g")):
        if (node.get("id") or "").startswith("assembly-letter:"):
            node.getparent().remove(node)
            layer.append(node)
    tree.getroot().append(layer)
    tree.write(str(path), encoding="utf-8", xml_declaration=True)


def _figure(width: float, height: float) -> plt.Figure:
    return plt.figure(figsize=(width / 25.4, height / 25.4), dpi=plot_settings.resolution["dpi"])


def _canonical_layout(directory: Path) -> dict:
    metadata = _json(directory / "MAIN_ARTWORK.json")
    layout = _json(directory / "layout.json")
    tree = etree.parse(str(directory / "fig5.svg"))
    svg = tree.getroot()
    groups = {node.get("id"): node for node in svg.iter(SVG + "g") if node.get("id")}
    clips = {node.get("id"): node for node in svg.iter(SVG + "clipPath")}
    names = {
        "heldout": ("similarity", ["heldout-panel", "heldout-design-panel"]),
        "assignment": ("assignment", ["assignment-panel", "assignment-groups-panel"]),
        "resolution": ("specificity", ["specificity-panel"]),
        "provenance": ("provenance", ["provenance-panel"]),
        "foods": ("foods", ["food-bars-plant", "food-bars-animal"]),
    }
    point, placements, titles = 25.4 / 72, {}, {}
    line = figures._text_extent_mm("Hg", PT, 1)[1]
    for name, (title_id, axes) in names.items():
        title = groups["panel-title:" + title_id].find(SVG + "text")
        title_x, title_y = float(title.get("x")) * point, float(title.get("y")) * point
        rectangles = []
        for axis in axes:
            references = {node.get("clip-path") for node in groups[axis].iter() if node.get("clip-path")}
            for reference in references:
                clip = clips[reference.removeprefix("url(#").removesuffix(")")]
                rectangles.extend(
                    [
                        [float(rectangle.get(key)) * point for key in ("x", "y", "width", "height")]
                        for rectangle in clip.iter(SVG + "rect")
                    ]
                )
        if not rectangles:
            raise ValueError("Canonical data panel has no recorded clipping rectangle")
        left, top = min(row[0] for row in rectangles), max(0, title_y - line)
        right, bottom = max(row[0] + row[2] for row in rectangles), max(row[1] + row[3] for row in rectangles)
        placements[name] = (left, top, right - left, bottom - top + plot_settings.linewidths["small"] * point)
        titles[name] = (title_x, title_y, title.text)
    area = metadata["checks"]["taxonomy_layout"]["available_region_mm"]
    title = groups["panel-title:tree"].find(SVG + "text")
    title_y = float(title.get("y")) * point
    placements["taxonomy"] = (
        area["left"],
        max(0, title_y - line),
        area["width"],
        area["top"] + area["height"] - max(0, title_y - line),
    )
    titles["taxonomy"] = (float(title.get("x")) * point, title_y, title.text)
    dimensions = tuple(float(value) * point for value in svg.get("viewBox").split()[2:])
    return {
        "metadata": metadata,
        "dimensions": dimensions,
        "placements": placements,
        "titles": titles,
        "letters": {
            letter: tuple(value * point for value in position) for letter, position in layout["letters"].items()
        },
        "bindings": {
            path.name: peptide_inputs.file_identity(path)
            for path in directory.iterdir()
            if path.name in {"MAIN_ARTWORK.json", "layout.json", "fig5.svg"}
        },
    }


def _main_layout(drawers: dict[str, Callable], output: Path, canonical: Path) -> dict:
    control = _canonical_layout(canonical)
    panels = {}
    for name in MAIN_ORDER:
        original = control["metadata"]["artifacts"][name]
        width = next(
            value for value in sorted(set(plot_settings.preset_sizes.values())) if value >= original["width_mm"]
        )
        height = original["height_mm"]
        fig = _figure(width, height)
        drawers[name](fig, (0, 0, width, height))
        panels[name] = _save(fig, output / "panels" / f"fig5_{name}")
        plt.close(fig)
    width, height = control["dimensions"]
    fig = _figure(width, height)
    fig.set_label("canonical-assembly")
    for x, y, title in control["titles"].values():
        fig.text(x / width, 1 - y / height, title, va="baseline", fontsize=PT, color=INK)
    for name in MAIN_ORDER:
        drawers[name](fig, control["placements"][name])
    lettering = _letter_layer(fig, control["letters"], output / "assembly/fig5_letters")
    composite = _save(fig, output / "fig5")
    plt.close(fig)
    _group_letters(output / "fig5.svg")
    composite["outputs"]["svg"] = peptide_inputs.file_identity(output / "fig5.svg")
    return {
        "panels": panels,
        "composite": composite,
        "lettering": lettering,
        "placements_mm": control["placements"],
        "canonical_controls": control["bindings"],
        "panel_scaling": "none",
    }


def _svg_ink_bounds(path: Path, svg_renderer: Path) -> Bbox:
    identity = peptide_inputs.file_identity(svg_renderer)
    point_pad = plot_settings.font_sizes["small"]
    dpi = plot_settings.resolution["dpi"]
    tree = etree.parse(str(path))
    root = tree.getroot()
    width, height = (float(root.attrib[name].removesuffix("pt")) for name in ("width", "height"))
    root.attrib.update(
        {
            "width": f"{width + 2 * point_pad}pt",
            "height": f"{height + 2 * point_pad}pt",
            "viewBox": f"{-point_pad} {-point_pad} {width + 2 * point_pad} {height + 2 * point_pad}",
        }
    )
    with TemporaryDirectory(prefix="legend-glyphs-") as temporary:
        padded, raster = Path(temporary) / "padded.svg", Path(temporary) / "padded.png"
        tree.write(str(padded), encoding="utf-8", xml_declaration=True)
        subprocess.run(  # noqa: S603 -- explicit SHA-bound renderer supplied to the publication stage
            [
                str(svg_renderer),
                "--format=png",
                "--dpi-x",
                str(dpi),
                "--dpi-y",
                str(dpi),
                "--output",
                str(raster),
                str(padded),
            ],
            check=True,
        )
        with Image.open(raster) as image:
            pixels = np.asarray(image.convert("RGBA"))
            ys, xs = np.where((pixels[:, :, 3] > 20) & (pixels[:, :, :3].min(axis=2) < 235))
        if not len(xs):
            raise ValueError("Legend SVG has no rendered glyphs")
    peptide_inputs.validate_file_identity(identity, "legend SVG renderer after glyph measurement")
    pad_pixels = point_pad / 72 * dpi
    return Bbox.from_extents(
        (xs.min() - pad_pixels) / dpi,
        (ys.min() - pad_pixels) / dpi,
        (xs.max() + 1 - pad_pixels) / dpi,
        (ys.max() + 1 - pad_pixels) / dpi,
    )


def _fit_legend(fig: plt.Figure, output: Path, svg_renderer: Path) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inverse = fig.dpi_scale_trans.inverted()
    texts = [(text, inverse.transform(text.get_transform().transform(text.get_position()))) for text in fig.texts]
    anchors = [(legend, legend.get_bbox_to_anchor().transformed(inverse).frozen()) for legend in fig.legends]
    bounds = Bbox.union(
        [artist.get_window_extent(renderer).transformed(inverse) for artist in [*fig.texts, *fig.legends]]
    )
    measured = output / "legend_measurement.svg"
    fig.savefig(measured, bbox_inches=None, pad_inches=0)
    glyphs = _svg_ink_bounds(measured, svg_renderer)
    old_height = fig.get_size_inches()[1]
    glyphs = Bbox.from_extents(glyphs.x0, old_height - glyphs.y1, glyphs.x1, old_height - glyphs.y0)
    bounds = Bbox.union([bounds, glyphs])
    pad = max(plot_settings.linewidths["small"] / 72, 1 / fig.dpi)
    width = min(value / 25.4 for value in plot_settings.preset_sizes.values() if value / 25.4 >= bounds.width + 2 * pad)
    height = bounds.height + 2 * pad
    dx, dy = (width - bounds.width) / 2 - bounds.x0, pad - bounds.y0
    fig.set_size_inches(width, height)
    for text, position in texts:
        text.set_transform(fig.dpi_scale_trans)
        text.set_position((position[0] + dx, position[1] + dy))
    for legend, anchor in anchors:
        legend.set_bbox_to_anchor(
            (anchor.x0 + dx, anchor.y0 + dy, anchor.width, anchor.height), transform=fig.dpi_scale_trans
        )
    measured.unlink()
    return {
        "unscaled_native_artists": True,
        "measured_bounds_inches": list(bounds.bounds),
        "clearance_points": pad * 72,
        "svg_renderer": peptide_inputs.file_identity(svg_renderer),
    }


def _legend(micro: pd.DataFrame, output: Path, svg_renderer: Path) -> dict:
    root = figures._build_taxonomy_tree(micro)
    fig = figures._taxonomy_legend_figure(root)
    handles = [
        Patch(facecolor=GREY, label="Reference primary assignment"),
        Patch(facecolor=BLUE, label="AlphaNovo primary assignment"),
        Patch(facecolor="white", hatch="////", label="Shared-source peptide group"),
        Patch(facecolor="white", hatch="..", label="Unresolved assignment"),
    ]
    legend = fig.legend(
        handles=handles, loc="upper center", ncol=1, frameon=False, fontsize=PT, borderpad=0, borderaxespad=0
    )
    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    fig.set_size_inches(width, height + box.height / fig.dpi + 0.7 / 25.4)
    fit = _fit_legend(fig, output, svg_renderer)
    record = _save(fig, output / "fig5_legend")
    record["glyph_fit"] = fit
    plt.close(fig)
    return record


def _main_caption(endpoints: dict, yields: dict, lca: pd.DataFrame) -> str:
    micro = figures._complete_uniref_hits(lca)
    ratios = []
    for row in sorted(yields["per_fold"], key=lambda value: value["fold"]):
        ratio = "undefined" if row["yield_percent"] is None else f"{row['yield_percent']:.1f}%"
        ratios.append(f"{row['fold']}: {row['heldout_an_only_groups']:,}/{row['all12_an_only_groups']:,} ({ratio})")
    psm, groups = endpoints["psm"], endpoints["ambiguity_groups"]
    incomplete = int(lca.status.str.startswith("incomplete").sum())
    phylum = int((micro.phylum_taxid.notna() & micro.phylum.notna()).sum())
    return (
        "**AlphaNovo search yields and taxonomic evidence in complex metaproteomes.**\n\n"
        "**Acceptance.** Every target search condition requires reported PSM Probability >= 0.99 inclusively "
        "before counting or peptide aggregation. Peptide-report membership requires qualifying PSM support.\n\n"
        "**a, Reference building and search.** Twelve technical injections of one digest form three disjoint "
        "four-injection evaluation groups. Extensions built from eight or all twelve injections are searched "
        "against the same evaluation group. AN-only group yields relative to the all-twelve extension are "
        + "; ".join(ratios)
        + ". These are yield ratios, not accuracy or recovery estimates; the sets need not be nested.\n\n"
        f"**b, Search yield.** Independently accepted {MINUS} and AN+ searches contain {psm[MINUS]['total']:,} "
        f"and {psm['AN+']['total']:,} target PSMs and {groups[MINUS]['total']:,} and {groups['AN+']['total']:,} "
        "peptide mass-equivalence groups. PSM attribution uses primary assignments; group attribution aggregates "
        "accepted peptide-ID source flags. Shared-source and unresolved groups remain explicit. AN-only groups "
        "exclude reference or unresolved members. The sequence-only mass grouping has no group-specific FDR estimate.\n\n"
        f"**c, Taxonomic resolution.** Named-rank coverage among {len(micro):,} distinct I/L-normalized AN+ "
        "peptides with completed UniRef100 hits. Every percentage uses this denominator; ranks overlap.\n\n"
        f"**d, Peptide source and evidence.** NCBI lineage/evidence categories partition the same {len(micro):,} "
        "completed-hit peptides; broad UniRef LCAs remain separate.\n\n"
        "**e, Food-associated AlphaNovo hits.** Species-resolved appended-peptide counts retain the reviewed "
        "named foods and recompute all remaining AN-supported catalogue taxa into Other categories. Plant and "
        "animal scales are independent. These counts do not establish dietary intake or species-unique evidence.\n\n"
        "**f, Taxonomic containment.** The NCBI hierarchy shows catalogue/appended contributions within AN+. "
        f"The hub contains {phylum:,} phylum-identified peptides.\n\n"
        f"**Coverage.** {incomplete:,} distinct peptide summaries retain incomplete search or taxonomy states "
        "in the underlying tables and remain outside the completed-hit denominator. Incomplete evidence never "
        "establishes reference absence or exhaustive LCA resolution.\n\n"
        "**Qualification.** Reference proteins are digested under the frozen MSFragger settings; AlphaNovo "
        "entries are intact, retaining internal cleavage sites and leading methionines. Targets and decoys "
        "compete together. Native peptide-to-protein ownership is corrected before confidence estimation on "
        "each complete search population. Search-level error control does not establish an AlphaNovo-specific "
        "or recovered-subset FDR. " + QUALIFICATION + "\n"
    )


def render_main(  # noqa: PLR0913 -- separate science inputs and private publication staging
    run_root: Path,
    results_root: Path,
    taxonomy_root: Path,
    output: Path,
    producer_root: Path,
    staging_root: Path | None = None,
    svg_renderer: Path | None = None,
) -> dict:
    """Regenerate all main panels from completed intact-search populations.

    Parameters
    ----------
    run_root, results_root, taxonomy_root, output, producer_root : Path
        Intact generation, completed reporting stages, fresh artwork destination
        and immutable assets directory containing ``canonical/MAIN_ARTWORK.json``.

    Returns
    -------
    dict
        Input, panel, scientific endpoint and output bindings.
    """
    if svg_renderer is None:
        raise ValueError("Main legend requires an explicit existing SVG renderer for glyph bounds")
    result_record, rp = _completed(results_root, {"pooled_endpoints", "reinjection_yields"})
    taxonomy_record, tp = _completed(taxonomy_root, {"peptide_lca", "identifications_by_run", "food_counts"})
    if result_record["policy"] != figure5_search_results.POLICY:
        raise ValueError("Main artwork requires current probability-filtered reports")
    if taxonomy_record["acceptance"] != entrapment.REPORTED_PSM_ACCEPTANCE:
        raise ValueError("Main artwork requires probability-filtered taxonomy")
    endpoints, yields = _json(rp["pooled_endpoints"]), _json(rp["reinjection_yields"])
    validate_endpoints(endpoints, yields)
    lca, pm = pd.read_parquet(tp["peptide_lca"]), pd.read_parquet(tp["identifications_by_run"])
    if lca.norm.duplicated().any() or set(pm.norm) != set(lca.norm) or pm["sample"].nunique() != 48:
        raise ValueError("Taxonomy and per-run tables do not describe the same pooled 48-run cohort")
    assets = producer_root / "canonical/MAIN_ARTWORK.json"
    foods = food_display(pd.read_csv(tp["food_counts"]), _json(assets))
    micro = figures._complete_uniref_hits(lca)
    ranks = figures._rank_assignment_rows(figures._taxonomy_specificity_summary(micro))
    sources = figures._provenance_summary(figures._source_counts(micro))
    rank_rows = [{"display": row.display, "count": int(row.resolved), "color": BLUE} for row in ranks.itertuples()]
    source_rows = [
        {"display": row.display, "count": int(row.n_peptides), "color": figures.SOURCE_COLORS[row.deepest_lca_rank]}
        for row in sources.itertuples()
    ]
    drawers = {
        "heldout": lambda fig, panel: _heldout(fig, panel, yields),
        "assignment": lambda fig, panel: _assignment(fig, panel, endpoints),
        "resolution": lambda fig, panel: _percentages(fig, panel, rank_rows, "Taxonomic resolution", len(micro)),
        "provenance": lambda fig, panel: _percentages(fig, panel, source_rows, "Peptide source / evidence", len(micro)),
        "foods": lambda fig, panel: _foods(fig, panel, foods),
        "taxonomy": lambda fig, panel: _taxonomy(fig, panel, micro),
    }
    output = _fresh(output, run_root, staging_root)
    with manuscript_style():
        artwork = _main_layout(drawers, output, producer_root / "canonical")
        artwork["legend"] = _legend(micro, output, svg_renderer)
    (output / "MAIN_CAPTION.md").write_text(_main_caption(endpoints, yields, lca))
    with Image.open(output / "fig5.png") as image:
        image.resize((round(image.width * 2 / 3), round(image.height * 2 / 3)), Image.Resampling.LANCZOS).save(
            output / "fig5_preview.png", dpi=(200, 200)
        )
    record = {
        "status": "complete",
        "publication": "candidate_pending_visual_review",
        "qualification": QUALIFICATION,
        "inputs": {
            "prepared": peptide_inputs.file_identity(run_root / "PREPARED.json"),
            "results": peptide_inputs.file_identity(results_root / "COMPLETE.json"),
            "taxonomy": peptide_inputs.file_identity(taxonomy_root / "COMPLETE.json"),
            "result_outputs": {name: result_record["outputs"][name] for name in rp},
            "taxonomy_outputs": {name: taxonomy_record["outputs"][name] for name in tp},
            "canonical_display": peptide_inputs.file_identity(assets),
        },
        "producer": peptide_inputs.file_identity(Path(__file__)),
        "endpoints": endpoints,
        "reinjection_yields": yields,
        "food_display": foods,
        "taxonomy_denominator": len(micro),
        "artwork": artwork,
        "upstream_qualification": {
            "results": result_record.get("qualification"),
            "taxonomy": taxonomy_record.get("qualification"),
        },
        "acceptance": entrapment.REPORTED_PSM_ACCEPTANCE,
        "outputs": {
            path.name: peptide_inputs.file_identity(path)
            for path in [*output.glob("fig5.*"), output / "MAIN_CAPTION.md"]
        },
    }
    _write(output / "MAIN_ARTWORK.json", record)
    _write(output / "COMPLETE.json", record)
    _write(
        output / "READY.json",
        {
            "status": "complete",
            "publication": record["publication"],
            "manifest": peptide_inputs.file_identity(output / "MAIN_ARTWORK.json"),
            "preview": peptide_inputs.file_identity(output / "fig5_preview.png"),
        },
    )
    return record


@app.command("render")
def render_cli(  # noqa: PLR0913 -- explicit science, layout and staging paths
    run_root: Annotated[Path, typer.Option()],
    results_root: Annotated[Path, typer.Option()],
    taxonomy_root: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    producer_root: Annotated[Path, typer.Option(envvar="FIGURE5_SOURCE_ASSETS")],
    svg_renderer: Annotated[Path, typer.Option(exists=True, dir_okay=False, envvar="FIGURE5_SVG_RENDERER")],
    scratch_root: Annotated[Path, typer.Option()] = Path(gettempdir()),
) -> None:
    """Render all main panels into a new reviewable artifact bundle."""
    _staged_render(
        lambda private, root: render_main(
            run_root, results_root, taxonomy_root, private, producer_root, root, svg_renderer
        ),
        output,
        scratch_root,
    )


def adopt_reference(run_root: Path, source_index: Path, output: Path) -> dict:
    """Certify immutable complete occurrence/catalog reuse under current chemistry.

    Parameters
    ----------
    run_root, source_index, output : Path
        Intact generation, complete existing descriptor and fresh certificate root.

    Returns
    -------
    dict
        Native definition and full partition provenance, without observation states.
    """
    source_identity = peptide_inputs.file_identity(source_index)
    metadata = reinjection_index.reference_metadata(source_index)
    if metadata["status"] != "complete" or len(metadata["partitions"]) != 64:
        raise ValueError("Require the complete reference with exactly 64 occurrence partitions")
    definitions = screen.reference_index_scientific_definitions(screen.current_scientific_definitions())
    settings = screen.ScreenSettings(**metadata["settings"])
    screen.validate_native_digest(metadata["native_digest"], settings)
    prepared = _json(run_root / "PREPARED.json")
    catalog = _json(Path(prepared["catalog"]["path"]))
    component_path = Path(catalog["reference_component"])
    peptide_inputs.validate_file_identity(catalog["reference_component_identity"], "common reference proof")
    component = _json(component_path)
    if metadata["inputs"][0]["sha256"] != component["reference"]["fasta"]["identity"]["sha256"]:
        raise ValueError("Cached reference differs from the searched common target component")
    reinjection_index._validate_published_parts(metadata)
    for part in metadata["partitions"]:
        if part["metadata"]["scientific_definitions"] != definitions:
            raise ValueError("Cached partition has a different current numerical domain")
        if part["metadata"]["native_digest"] != metadata["native_digest"]:
            raise ValueError("Cached native digestion differs across partitions")
        for key in ("completion", "catalog_completion"):
            peptide_inputs.validate_file_identity(part[key], "reference partition certificate")
        reinjection_catalog.validate_catalog(Path(part["index"]["path"]), Path(part["catalog_completion"]["path"]))
    for key in ("reference_equivalence", "physical_partition_equivalence", "physical_index_validation"):
        peptide_inputs.validate_file_identity(metadata[key], "full cached reference validation")
    native_source = Path(__file__).with_name("NativeSearchSpace.java")
    if (
        metadata["native_digest"]["origin"]["producer"]["sha256"]
        != peptide_inputs.file_identity(native_source)["sha256"]
    ):
        raise ValueError("Native digest exporter content differs from the certified exporter")
    peptide_inputs.validate_file_identity(source_identity, "consumed source descriptor")
    output = _fresh(output, run_root)
    _write(output / "reference.json", metadata)
    record = {
        "status": "complete",
        "reuse_scope": "complete immutable physical occurrences and catalogs; no observation results",
        "source": source_identity,
        "prepared": peptide_inputs.file_identity(run_root / "PREPARED.json"),
        "common_reference": peptide_inputs.file_identity(component_path),
        "native_definition": metadata["native_digest"],
        "scientific_definitions": definitions,
        "partitions": len(metadata["partitions"]),
        "producer": peptide_inputs.file_identity(Path(__file__)),
        "outputs": {"reference.json": peptide_inputs.file_identity(output / "reference.json")},
    }
    _write(output / "COMPLETE.json", record)
    return record


@app.command("adopt-reference")
def adopt_reference_cli(
    run_root: Annotated[Path, typer.Option()],
    source_index: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Certify existing full native-domain reference partitions for fresh consumers."""
    adopt_reference(run_root, source_index, output)


def render_workflow(run_root: Path, taxonomy_root: Path, output: Path, staging_root: Path | None = None) -> dict:
    """Regenerate workflow schematic and all descriptive within-group Jaccards.

    Parameters
    ----------
    run_root, taxonomy_root, output : Path
        Intact generation, completed fresh taxonomy and a new artwork directory.

    Returns
    -------
    dict
        Complete run-pair coverage and artwork provenance.
    """
    completed, inputs = _completed(taxonomy_root, {"identifications_by_run"})
    if completed["acceptance"] != entrapment.REPORTED_PSM_ACCEPTANCE:
        raise ValueError("Workflow artwork requires probability-filtered identifications")
    frame = pd.read_parquet(inputs["identifications_by_run"])
    counts = figures._arm_run_counts(frame)
    expected = {"Technical replicates": 12, "Workflow replicates": 15, "Intra-individual": 11, "Inter-individual": 10}
    if counts != expected or frame["sample"].nunique() != 48:
        raise ValueError("Workflow supplement must preserve the complete four-group cohort")
    pairs = figures._source_similarity_rows(frame)
    if pairs.groupby("group").size().to_dict() != {group: math.comb(size, 2) for group, size in expected.items()}:
        raise ValueError("Jaccards do not exhaust all within-group run pairs")
    output = _fresh(output, run_root, staging_root)
    pairs.to_csv(output / "descriptive_jaccard_pairs.csv", index=False, float_format="%.17g")
    width, height = plot_settings.preset_sizes["0.75"], 49
    with manuscript_style():
        fig = _figure(width, height)
        design = fig.add_axes((0.35 / width, 0.35 / height, 77 / width, 42 / height))
        overlap = fig.add_axes((94 / width, 6 / height, (width - 94.35) / width, 36 / height))
        figures._draw_design_schematic(design, counts, label_pt=PT)
        figures._draw_source_similarity(overlap, pairs)
        design_title = fig.text(
            3 / width,
            1 - 0.35 / height,
            "Four-group replicate design",
            va="top",
            fontsize=plot_settings.font_sizes["medium"],
        )
        overlap_title = fig.text(
            94 / width,
            1 - 0.35 / height,
            "Descriptive peptide overlap",
            va="top",
            fontsize=plot_settings.font_sizes["medium"],
        )
        lettering = _letter_layer(
            fig, {"a": (0, 0), "b": (91, 0)}, output / "assembly/workflow_letters", baseline=False
        )
        artwork = _save(fig, output / "fig5_workflow_jaccard")
        panels = {
            "workflow_design": _panel_export(fig, [design], [design_title], output / "panels/fig5_workflow_design"),
            "descriptive_jaccard": _panel_export(
                fig, [overlap], [overlap_title], output / "panels/fig5_descriptive_jaccard"
            ),
        }
        plt.close(fig)
        legend = _workflow_legend(output)
    _group_letters(output / "fig5_workflow_jaccard.svg")
    artwork["outputs"]["svg"] = peptide_inputs.file_identity(output / "fig5_workflow_jaccard.svg")
    caption = (
        "**Four-group replicate design and descriptive peptide overlap.**\n\n"
        "**a, Replicate design.** Donor, stool, digest and LC-MS/MS stages distinguish the four groups; "
        "icons are schematic and group sizes denote acquisitions.\n\n"
        "**b, Descriptive overlap.** Within-group Jaccard similarity is the shared/union ratio of distinct "
        "PSM-derived I/L-normalized AN+ peptide sets. Reported target PSM Probability >= 0.99 is required "
        "inclusively in every search condition before peptide aggregation. All within-group pairs are retained: "
        + "; ".join(f"{name}: {math.comb(count, 2)} pairs from {count} acquisitions" for name, count in counts.items())
        + ". Pairs share acquisitions and are not independent biological replicates. AN+ denotes the augmented "
        "search, not necessarily appended-only attribution.\n"
    )
    (output / "CAPTION.md").write_text(caption)
    record = {
        "status": "complete",
        "qualification": "Descriptive shared/union peptide-set overlap; run pairs share acquisitions and are not independent biological replicates.",
        "run_counts": counts,
        "pair_counts": pairs.groupby("group").size().to_dict(),
        "artwork": artwork,
        "lettering": lettering,
        "panels": panels,
        "legend": legend,
        "inputs": {
            "taxonomy": peptide_inputs.file_identity(taxonomy_root / "COMPLETE.json"),
            "identifications_by_run": completed["outputs"]["identifications_by_run"],
        },
        "producer": peptide_inputs.file_identity(Path(__file__)),
        "acceptance": entrapment.REPORTED_PSM_ACCEPTANCE,
        "outputs": {
            "descriptive_jaccard_pairs.csv": peptide_inputs.file_identity(output / "descriptive_jaccard_pairs.csv"),
            "CAPTION.md": peptide_inputs.file_identity(output / "CAPTION.md"),
            **artwork["outputs"],
        },
    }
    _write(output / "MANIFEST.json", record)
    _write(output / "COMPLETE.json", record)
    return record


@app.command("workflow")
def workflow_cli(
    run_root: Annotated[Path, typer.Option()],
    taxonomy_root: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    scratch_root: Annotated[Path, typer.Option()] = Path(gettempdir()),
) -> None:
    """Render fresh descriptive workflow overlap into a new output directory."""
    _staged_render(lambda private, root: render_workflow(run_root, taxonomy_root, private, root), output, scratch_root)


def _preparation(run_root: Path) -> tuple[dict, dict, dict]:
    prepared = _json(run_root / "PREPARED.json")
    if prepared["status"] != "complete":
        raise ValueError("Search inputs have not completed preparation")
    peptide_inputs.validate_file_identity(prepared["catalog"], "frozen search catalog")
    catalog = _json(Path(prepared["catalog"]["path"]))
    return prepared, catalog, {row["name"]: row for row in prepared["searches"]}


def _run_identities(row: dict) -> dict:
    acquisitions = {
        Path(value["path"]).stem: value for key, value in row["frozen_inputs"].items() if key.startswith("acquisition_")
    }
    if set(acquisitions) != set(row["run_stems"]):
        raise ValueError("Prepared acquisitions differ from the search cohort")
    return acquisitions


def _copy_certificate(source: Path, target: Path) -> dict:
    before = peptide_inputs.file_identity(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    shutil.copyfile(source, target)
    after = peptide_inputs.file_identity(target)
    if any(before[key] != after[key] for key in ("sha256", "size")):
        raise ValueError("Certificate changed during copying")
    peptide_inputs.validate_file_identity(before, "copied source certificate")
    return after


def _reference_bridge(reference_root: Path, destination: Path) -> dict:
    record, paths = _completed(reference_root, {"reference.json"})
    metadata = reinjection_index.reference_metadata(paths["reference.json"])
    if metadata["status"] != "complete":
        raise ValueError("Reference adoption is incomplete")
    _copy_certificate(paths["reference.json"], destination)
    return record


def _frozen_product_ids(offered: pd.DataFrame, retained: pd.DataFrame) -> pd.DataFrame:
    if retained.candidate_id.duplicated().any() or retained.protein_id.duplicated().any():
        raise ValueError("Frozen candidate/accession ownership is ambiguous")
    if not offered.candidate_id.eq(offered.protein_id).all():
        raise ValueError("Generic native report candidate IDs must be the reported FASTA accessions")
    if set(offered.protein_id) - set(retained.protein_id):
        raise ValueError("Native products contain a candidate outside the retained population")
    products = offered.copy()
    products["native_report_candidate_id"] = products.candidate_id
    products["candidate_id"] = products.protein_id.map(retained.set_index("protein_id").candidate_id)
    results.validate_candidate_products(products, retained)
    return products


def _discovery_literals(row: dict, retained: pd.DataFrame, fold: str) -> tuple[pd.Series, dict]:
    construction = row["expected_source_identities"]["construction_proof"]
    peptide_inputs.validate_file_identity(construction, "frozen candidate construction")
    proof = _json(Path(construction["path"]))
    discovery_identity = proof["database_binding"]["discovery"]
    preflight_identity = proof["database_binding"]["preflight"]
    peptide_inputs.validate_file_identity(discovery_identity, "frozen candidate discovery")
    peptide_inputs.validate_file_identity(preflight_identity, "frozen discovery cohort")
    frozen = _json(Path(discovery_identity["path"]))
    if proof["database_binding"]["fold"] != fold or frozen["fold"] != fold:
        raise ValueError("Literal discovery provenance belongs to another fold")
    split = _json(Path(preflight_identity["path"]))["folds"][fold]
    discovery_runs = set(split["discovery"])
    if set(frozen["discovery_runs"]) != discovery_runs:
        raise ValueError("Literal discovery provenance belongs to another cohort")
    if len(discovery_runs) != 8 or len(split["heldout"]) != 4 or discovery_runs.intersection(split["heldout"]):
        raise ValueError("Literal discovery ownership does not preserve the eight/four technical split")
    owners_identity = frozen["outputs"]["observations"]
    peptide_inputs.validate_file_identity(owners_identity, "frozen literal candidate owners")
    owners = pd.read_parquet(owners_identity["path"], columns=["candidate_id", "sequence", "run"])
    if not set(owners.run) <= discovery_runs or set(retained.candidate_id) - set(owners.candidate_id):
        raise ValueError("Frozen candidate lacks a discovery owner or leaks a held-out injection")
    owners = owners.loc[owners.candidate_id.isin(retained.candidate_id)]
    parents = owners.candidate_id.map(retained.set_index("candidate_id").sequence)
    if not owners.sequence.map(screen.normalize_peptide_sequence).eq(parents).all():
        raise ValueError("Literal discovery spelling changed its frozen normalized parent")
    literals = owners.groupby("candidate_id").sequence.agg(lambda values: json.dumps(sorted(set(values))))
    peptide_inputs.validate_file_identity(owners_identity, "consumed literal candidate owners")
    return literals, {
        "construction": construction,
        "discovery": discovery_identity,
        "preflight": preflight_identity,
        "owners": owners_identity,
        "criterion": "Every retained frozen candidate, exact original discovery spellings; no held-out owners",
    }


def _retained_candidates(catalog: dict, report_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    candidates, products, bindings = [], [], {}
    sources = {row["name"]: row for row in catalog["searches"]}
    for fold in "ABC":
        name = f"crossfit_{fold}_augmented"
        row = sources[name]
        identity = row["expected_source_identities"]["retention"]
        peptide_inputs.validate_file_identity(identity, "historical retained candidates")
        retained = pd.read_parquet(identity["path"])
        retained = retained.loc[retained.retained].copy()
        report, paths = _completed(report_root / name, {"searchable_products"})
        if report["schema"] != "figure5_intact_report/v1":
            raise ValueError("Candidate bridge requires the fresh generic native report schema")
        offered = pd.read_parquet(paths["searchable_products"])
        offered = _frozen_product_ids(offered, retained)
        literals, literal_binding = _discovery_literals(row, retained, fold)
        retained["literal_sequences"] = retained.candidate_id.map(literals)
        retained["fold"], offered["fold"] = fold, fold
        results.validate_candidate_products(offered, retained)
        retained["full_length_searchable"] = retained.protein_id.isin(offered.loc[offered.searchable, "protein_id"])
        retained["has_searchable_product"] = retained["full_length_searchable"]
        candidates.append(retained)
        products.append(offered)
        bindings[name] = {
            "retention": identity,
            "products": peptide_inputs.file_identity(paths["searchable_products"]),
            "literal_ownership": literal_binding,
            "candidate_id_mapping": "Unique native reported protein_id -> frozen retained candidate_id; original native ID preserved as native_report_candidate_id",
        }
    return pd.concat(candidates, ignore_index=True), pd.concat(products, ignore_index=True), bindings


def _reinjection_bridge(run_root: Path, results_root: Path, output: Path, reference_root: Path) -> dict:
    prepared, catalog, rows = _preparation(run_root)
    report, paths = _completed(results_root, {"reinjection_observations"})
    frame = pd.read_parquet(paths["reinjection_observations"])
    names = {f"crossfit_{fold}_{mode}" for fold in "ABC" for mode in ("standard", "augmented")}
    frame = frame.loc[frame.search_name.isin(names)].copy()
    if frame.observation_id.duplicated().any() or set(frame.search_name) != names:
        raise ValueError("Fresh reinjection observations do not cover the six matched searches")
    historical_preflight = CFROOT / "preflight/COMPLETE.json"
    preflight = copy.deepcopy(_json(historical_preflight))
    acquisitions = {}
    for name in sorted(names):
        for run, identity in _run_identities(rows[name]).items():
            if run in acquisitions and acquisitions[run] != identity:
                raise ValueError("Matched searches disagree about acquisition identity")
            acquisitions[run] = identity
    for row in preflight["runs"]:
        row["mzml"] = acquisitions[row["run"]]
    if {row["run"] for row in preflight["runs"]} != set(acquisitions) or len(acquisitions) != 12:
        raise ValueError("Fresh held-out cohort differs from the frozen twelve injections")
    preflight["root"] = str(output)
    preflight["orchestrator_at_freeze"] = peptide_inputs.file_identity(Path(__file__))
    preflight["bridge"] = {
        "schema": "figure5_intact_validation_inputs/v1",
        "status": "complete",
        "historical_preflight": peptide_inputs.file_identity(historical_preflight),
        "prepared": peptide_inputs.file_identity(run_root / "PREPARED.json"),
        "qualification": prepared["qualification"],
        "acceptance": report["policy"],
    }
    index_path = output / "screen/index/reference.json"
    _reference_bridge(reference_root, index_path)
    if preflight["basis"]["sha256"] != _json(index_path)["inputs"][0]["sha256"]:
        raise ValueError("Held-out validation reference differs from the frozen basis")
    _write(output / "preflight/COMPLETE.json", preflight)
    search_bindings = []
    for name in sorted(names):
        _, fold, mode = name.split("_")
        search_bindings.append(
            _copy_certificate(
                run_root / f"searches/{name}/COMPLETE.json", output / f"searches/{fold}/{mode}/COMPLETE.json"
            )
        )
    candidates, products, retention = _retained_candidates(catalog, run_root / "reporting/searches")
    destination = output / "results/accepted"
    destination.mkdir(parents=True)
    tables = {"observations": frame, "candidates": candidates, "searchable_products": products}
    for label, table in tables.items():
        table.to_parquet(destination / f"{label}.parquet", index=False)
    record = {
        "schema": "figure5_intact_validation_inputs/v1",
        "status": "complete",
        "preflight": peptide_inputs.file_identity(output / "preflight/COMPLETE.json"),
        "searches": search_bindings,
        "producer": peptide_inputs.file_identity(Path(__file__)),
        "acceptance": preflight["settings"]["acceptance"],
        "retention": retention,
        "source": peptide_inputs.file_identity(results_root / "COMPLETE.json"),
        "qualification": QUALIFICATION,
        "outputs": {label: peptide_inputs.file_identity(destination / f"{label}.parquet") for label in tables},
    }
    _write(destination / "COMPLETE.json", record)
    results._accepted_inputs(output)
    return record


def _pooled_row(row: dict, parent: dict) -> tuple[dict, dict]:
    ids, supported = json.loads(row["protein_ids"]), json.loads(row["appended_protein_ids"])
    literal = bool(supported) and any(parent[protein] == row["sequence"] for protein in supported)
    normalized = bool(supported)
    mode = "AN+" if row["arm"] == "augmented" else "AN-"
    flags = {
        "appended_assignment": bool(row["appended_assignment"]),
        "primary_appended_assignment": bool(row["primary_appended_assignment"]),
        "full_length_appended_literal": literal,
        "full_length_appended_normalized": normalized,
        "appended_subsequence": False,
    }
    obs = {
        key: row[key]
        for key in (
            "observation_id",
            "run",
            "scan",
            "charge",
            "spectrum",
            "sequence",
            "modified_form",
            "target",
            "peptide_report_member",
            "accepted",
            "primary_protein",
            "psm_report_row",
            "psm_raw",
        )
    }
    obs.update(arm=mode, norm=row["normalized_sequence"], protein_ids=ids, **flags)
    recoveries = [
        "full_length_literal" if parent[protein] == row["sequence"] else "full_length_normalized_only"
        for protein in supported
    ]
    assignment = {
        "observation_id": row["observation_id"],
        "norm": row["normalized_sequence"],
        "arm": mode,
        "accepted": row["accepted"],
        "primary_protein": row["primary_protein"],
        "mapped_proteins": [value for value in ids if value != row["primary_protein"]],
        "appended_proteins": supported,
        "appended_recovery": recoveries,
    }
    return obs, assignment


def _pooled_population(source: Path, offered: pd.DataFrame, output: Path) -> tuple[dict, dict]:
    parent = offered.set_index("protein_id").parent_sequence.to_dict()
    census, counts = {}, Counter()
    with (
        pq.ParquetWriter(output / "observations.parquet", population.OBS_SCHEMA, compression="zstd") as ow,
        pq.ParquetWriter(output / "assignments.parquet", population.ASSIGN_SCHEMA, compression="zstd") as aw,
    ):
        for batch in pq.ParquetFile(source).iter_batches(batch_size=8192):
            observations, assignments = [], []
            for row in batch.to_pylist():
                obs, assignment = _pooled_row(row, parent)
                observations.append(obs)
                assignments.append(assignment)
                counts[obs["arm"]] += 1
                item = census.setdefault(
                    obs["norm"], {"minus": 0, "plus": 0, "literals": set(), **dict.fromkeys(population.FLAGS, False)}
                )
                item["minus" if obs["arm"] == "AN-" else "plus"] += 1
                item["literals"].add(obs["sequence"])
                for key in population.FLAGS:
                    item[key] |= obs[key]
            ow.write_table(pa.Table.from_pylist(observations, schema=population.OBS_SCHEMA))
            aw.write_table(pa.Table.from_pylist(assignments, schema=population.ASSIGN_SCHEMA))
    peptides = [
        {
            "norm": norm,
            "accepted_an_minus": row["minus"] > 0,
            "accepted_an_plus": row["plus"] > 0,
            "an_plus_exclusive": row["plus"] > 0 and row["minus"] == 0,
            **{key: row[key] for key in population.FLAGS},
            "accepted_psms_an_minus": row["minus"],
            "accepted_psms_an_plus": row["plus"],
            "literal_sequences": sorted(row["literals"]),
            "baseline_exact_status": "not_screened",
            "baseline_spectrum_status": "not_screened",
            "incomplete_screening": True,
        }
        for norm, row in sorted(census.items())
    ]
    pq.write_table(
        pa.Table.from_pylist(peptides, schema=population.PEPTIDE_SCHEMA),
        output / "peptides.parquet",
        compression="zstd",
    )
    return dict(counts), {
        "union_norms": len(peptides),
        "appended_norms": sum(row["appended_assignment"] for row in peptides),
    }


def _copy_example_criteria(output: Path) -> dict:
    source = SHARED / "outputs/uhgp_clustering_mechanism_20260927T095422Z/EXAMPLE_CRITERIA.json"
    if _json(source)["declared_before_population_results"] is not True:
        raise ValueError("Pooled example criteria must retain their original predeclared policy")
    original = peptide_inputs.file_identity(source)
    copied = _copy_certificate(source, output / "EXAMPLE_CRITERIA.json")
    record = {"status": "complete", "source": original, "copy": copied}
    _write(output / "EXAMPLE_CRITERIA_PROVENANCE.json", record)
    return record


def _pooled_bridge(run_root: Path, results_root: Path, output: Path, reference_root: Path) -> dict:
    prepared, catalog, rows = _preparation(run_root)
    _, paths = _completed(results_root, {"pooled_observations"})
    plus, minus = rows["pooled_augmented"], rows["pooled_standard"]
    acquisitions = _run_identities(plus)
    if acquisitions != _run_identities(minus) or len(acquisitions) != 48:
        raise ValueError("Pooled validation inputs do not preserve the matched 48 acquisitions")
    criteria = _copy_example_criteria(output)
    _, report_paths = _completed(run_root / "reporting/searches/pooled_augmented", {"searchable_products"})
    offered = pd.read_parquet(report_paths["searchable_products"])
    destination = output / "population"
    destination.mkdir(parents=True)
    counts, summary = _pooled_population(paths["pooled_observations"], offered, destination)
    basis = _json(Path(catalog["reference_component"]))["reference"]["fasta"]["identity"]
    inputs = {
        "schema": "figure5_intact_clustering_inputs/v1",
        "runs": sorted(acquisitions),
        "mzml": acquisitions,
        "acceptance": population.ACCEPTANCE,
        "psm_probability": peptide_inputs.file_identity(entrapment.__file__),
        "references": {"baseline": basis, "augmented_target_decoy": plus["database"]},
        "search_settings": {
            "anplus_workflow": plus["frozen_inputs"]["fragpipe_workflow"],
            "baseline_workflow": minus["frozen_inputs"]["fragpipe_workflow"],
            "anplus_fragger_params": peptide_inputs.file_identity(
                run_root / "searches/pooled_augmented/fragger.params"
            ),
            "baseline_fragger_params": peptide_inputs.file_identity(
                run_root / "searches/pooled_standard/fragger.params"
            ),
        },
        "provenance": {
            "prepared": peptide_inputs.file_identity(run_root / "PREPARED.json"),
            "reporting": peptide_inputs.file_identity(results_root / "COMPLETE.json"),
            "example_criteria": criteria,
        },
        "qualification": prepared["qualification"],
        "producer": peptide_inputs.file_identity(Path(__file__)),
        "unmeasured_mapping": "not_screened; no historical observation-level states are copied",
    }
    _write(destination / "INPUTS.json", inputs)
    record = {
        "complete": True,
        "status": "complete",
        "schema": "figure5_intact_clustering_inputs/v1",
        "acceptance": population.ACCEPTANCE,
        "psm_probability": peptide_inputs.file_identity(entrapment.__file__),
        "inputs": peptide_inputs.file_identity(destination / "INPUTS.json"),
        "counts": counts,
        "summary": summary,
        "outputs": {path.name: peptide_inputs.file_identity(path) for path in destination.glob("*.parquet")},
    }
    _write(destination / "COMPLETE.json", record)
    _reference_bridge(reference_root, output / "spectra/catalog_reference.json")
    descriptor = _json(output / "spectra/catalog_reference.json")
    _write(output / "spectra/native_digest.json", descriptor["native_digest"])
    _copy_certificate(Path(descriptor["partitioning"]["path"]), output / "spectra/PARTITION.json")
    return record


@dataclass
class _PlanBuilder:
    root: Path
    plan: Path
    stages: list
    actions: dict

    def add(self, name: str, command: list, needs: list, limits: tuple, native: list) -> None:
        certificate = self.root / "execution" / name / "COMPLETE.json"
        self.stages.append(
            {
                "name": name,
                "argv": ["-m", PREFIX + "figure5_artwork", "execute", "--plan", str(self.plan), "--stage", name],
                "needs": needs,
                "resources": dict(zip(("cpus", "memory_gb", "hours"), limits, strict=True)),
                "certificates": [str(certificate)],
            }
        )
        self.actions[name] = {
            "argv": ["-m", PREFIX + str(command[0]), *map(str, command[1:])],
            "native_certificates": list(map(str, native)),
            "certificate": str(certificate),
        }

    def add_batch(self, name: str, blocks: list[str], workers: int, needs: list[str], resources: dict) -> dict:
        certificate = str(self.root / "execution" / name / "COMPLETE.json")
        specification = {"blocks": blocks, "workers": min(workers, len(blocks)), "certificate": certificate}
        self.stages.append(
            {
                "name": name,
                "argv": [
                    "-m",
                    PREFIX + "figure5_assessments",
                    "execute",
                    "--plan",
                    str(self.plan),
                    "--batch",
                    name,
                    "--scratch",
                    "{scratch}",
                ],
                "needs": needs,
                "resources": resources,
                "certificates": [certificate],
            }
        )
        return specification


def _release_stage(name: str, definition: Path, previous: str, generation: str, receipt: Path) -> dict:
    return {
        "name": name,
        "argv": [
            "-m",
            PREFIX + "figure5_pipeline",
            "release",
            "--parent",
            "{plan}",
            "--definition",
            str(definition),
            "--generation",
            generation,
            "--receipt",
            str(receipt),
        ],
        "needs": [previous],
        "resources": {"cpus": 1, "memory_gb": 4, "hours": 1},
        "certificates": [str(receipt)],
    }


def _reinjection_plan(run_root: Path, root: Path) -> dict:
    plan, stages, actions = root / "VALIDATION_PLAN.json", [], {}
    builder = _PlanBuilder(root, plan, stages, actions)
    preflight = _json(root / "preflight/COMPLETE.json")
    runs = sorted(row["run"] for row in preflight["runs"])
    raw_names = []
    for index, run in enumerate(runs):
        name = f"reinjection-raw-{index:02d}"
        raw_names.append(name)
        builder.add(
            name,
            ["reinjection_results", "cache-assessment", root, "--run", run],
            ["prepare-validation-reinjection"],
            (1, 12, 2),
            [root / f"results/raw/{run}/COMPLETE.json"],
        )
    proof = root / "provenance/SCREEN_VALIDATION.json"
    index = root / "screen/index/reference.json"
    builder.add(
        "reinjection-science",
        ["figure5_artwork", "validate-science", "--run-root", run_root, "--root", root],
        raw_names,
        (8, 48, 3),
        [proof],
    )
    builder.add(
        "reinjection-owners",
        ["reinjection_results", "prepare-assessment", root, index, proof, "--block-size", 2048],
        ["reinjection-science"],
        (8, 96, 3),
        [root / "results/assessment_inputs/COMPLETE.json"],
    )
    builder.add(
        "expand-reinjection",
        ["figure5_artwork", "expand-validation", "--scope", "reinjection", "--root", root],
        ["reinjection-owners"],
        (1, 4, 1),
        [root / "EXPANDED_PLAN.json"],
    )
    stages.append(
        _release_stage(
            "release-reinjection-assessments",
            root / "EXPANDED_PLAN.json",
            "expand-reinjection",
            "assessments",
            root / "ASSESSMENTS_QUEUED.json",
        )
    )
    return {
        "schema": "figure5_validation_plan/v1",
        "status": "complete",
        "scope": "reinjection",
        "stages": stages,
        "actions": actions,
        "scientific_qualification": QUALIFICATION,
    }


def _pooled_plan(root: Path) -> dict:
    historical = SHARED / "outputs/uhgp_clustering_mechanism_20260927T095422Z"
    mapping = _json(historical / "mapping/COMPLETE.json")
    uhgp100 = mapping["uhgp100"]["reference"]
    baseline = _json(root / "population/INPUTS.json")["references"]["baseline"]
    plan, stages, actions = root / "VALIDATION_PLAN.json", [], {}
    builder = _PlanBuilder(root, plan, stages, actions)
    audit90, audit100 = (historical / f"linkage/uhgp-{size}/AUDIT.json" for size in (90, 100))
    for path in (audit90, audit100):
        if _json(path)["complete"] is not True:
            raise ValueError("UHGP archive content certification is incomplete")
    builder.add(
        "clustering-matcher-validation",
        [
            "uhgp_clustering_mapping",
            "validate",
            "--output",
            root / "mapping_validation",
            "--reference",
            baseline["path"],
        ],
        ["prepare-validation-pooled"],
        (2, 16, 1),
        [root / "mapping_validation/COMPLETE.json"],
    )
    builder.add(
        "clustering-exact-mapping",
        [
            "uhgp_clustering_mapping",
            "run",
            "--root",
            root,
            "--baseline",
            baseline["path"],
            "--uhgp100",
            uhgp100["path"],
            "--workers",
            32,
        ],
        ["clustering-matcher-validation"],
        (32, 96, 8),
        [root / "mapping/COMPLETE.json"],
    )
    builder.add(
        "clustering-links",
        [
            "uhgp_clustering_links",
            "extract-links",
            "--hits",
            root / "mapping/uhgp100_hits.parquet",
            "--eligible",
            root / "mapping/eligible.parquet",
            "--mapping-completion",
            root / "mapping/COMPLETE.json",
            "--audit90",
            audit90,
            "--audit100",
            audit100,
            "--output",
            root / "linkage/extracted",
            "--threads",
            16,
            "--memory-gb",
            64,
        ],
        ["clustering-exact-mapping"],
        (16, 96, 12),
        [root / "linkage/extracted/COMPLETE.json"],
    )
    builder.add(
        "clustering-alignments",
        [
            "uhgp_clustering_align",
            "--output-root",
            root,
            "--workers",
            32,
            "--batch-size",
            8,
            "--max-alignment-cells",
            25_000_000,
        ],
        ["clustering-links"],
        (32, 128, 24),
        [root / "alignments/COMPLETE.json"],
    )
    builder.add(
        "clustering-link-audit",
        ["figure5_artwork", "audit-links", "--root", root],
        ["clustering-links"],
        (4, 32, 2),
        [root / "linkage/direct_lookup_audit.json"],
    )
    builder.add(
        "clustering-local-inputs",
        [
            "uhgp_clustering_spectra",
            "prepare-local",
            "--root",
            root,
            "--native-digest",
            root / "spectra/native_digest.json",
        ],
        ["clustering-alignments"],
        (8, 64, 3),
        [root / "spectra/NATIVE_LOCAL_INPUTS.json"],
    )
    raw_names = []
    for index in range(48):
        name = f"clustering-raw-{index:02d}"
        raw_names.append(name)
        builder.add(
            name,
            ["uhgp_clustering_spectra", "raw", "--root", root, "--run-index", index],
            ["clustering-exact-mapping"],
            (1, 12, 2),
            [root / f"spectra/raw/{index:03d}.json"],
        )
    builder.add(
        "clustering-reconcile",
        ["figure5_artwork", "reconcile-owners", "--root", root],
        raw_names,
        (8, 64, 2),
        [root / "spectra/RAW_RECONCILIATION.json"],
    )
    builder.add(
        "clustering-owners",
        ["uhgp_clustering_spectra", "owners", "--root", root, "--block-size", 2048],
        ["clustering-reconcile"],
        (8, 96, 3),
        [root / "spectra/MASS_OWNER_INPUTS.json"],
    )
    builder.add(
        "expand-clustering",
        ["figure5_artwork", "expand-validation", "--scope", "pooled", "--root", root],
        ["clustering-owners", "clustering-local-inputs", "clustering-link-audit"],
        (1, 4, 1),
        [root / "EXPANDED_PLAN.json"],
    )
    stages.append(
        _release_stage(
            "release-clustering-assessments",
            root / "EXPANDED_PLAN.json",
            "expand-clustering",
            "assessments",
            root / "ASSESSMENTS_QUEUED.json",
        )
    )
    return {
        "schema": "figure5_validation_plan/v1",
        "status": "complete",
        "scope": "pooled",
        "stages": stages,
        "actions": actions,
        "scientific_qualification": QUALIFICATION,
        "immutable_reference_reuse": {
            "uhgp100": uhgp100,
            "archive90": peptide_inputs.file_identity(audit90),
            "archive100": peptide_inputs.file_identity(audit100),
        },
        "mapping": "Fresh uncapped complete baseline/UHGP100 occurrences; no historical constrained negatives reused",
    }


def _load_asset(name: str, path: Path) -> ModuleType:
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    if not Path(module.__file__).resolve().is_relative_to(path.parent.resolve()):
        raise ValueError("Artwork helper imported outside the certified private source assets")
    return module


def _validation_assets(source: Path, output: Path) -> tuple[dict, dict]:
    names = (
        "common",
        "assembly_letters",
        "heldout_panels",
        "clustering_panel",
        "spectral_panels",
        "render_supplementary",
    )
    identities = {
        name: _copy_certificate(source / "source" / (name + ".py"), output / "source" / (name + ".py"))
        for name in names
    }
    identities["style"] = _copy_certificate(source / "STYLE.json", output / "STYLE.json")
    modules = {name: _load_asset(name, output / "source" / (name + ".py")) for name in names[:-1]}
    return modules, identities


def select_validation_example(examples: list[dict], peptides: pd.DataFrame) -> dict:
    """Select a fresh verified omission with actual measured local exclusion evidence.

    Parameters
    ----------
    examples : list of dict
        Completed fresh observation-owned local spectral examples.
    peptides : pandas.DataFrame
        Fresh completed clustering interpretation table indexed by ``norm``.

    Returns
    -------
    dict
        Deterministically selected qualifying example, with its global state preserved.
    """
    candidates = []
    for example in examples:
        norm = example["norm"]
        if (
            norm not in peptides.index
            or not peptides.loc[norm, "any_verified_omission"]
            or not example["distinguishes_reference"]
        ):
            continue
        peaks = set(example["peak_mz"])
        ions = [
            ion for form in example["local_distinguishing_ions"] for ion in form["ions"] if ion["observed_mz"] in peaks
        ]
        if ions:
            candidates.append(example)
    if not candidates:
        raise ValueError(
            "Fresh clustering evidence has no qualifying publication example; historical examples cannot be reused"
        )
    return min(
        candidates,
        key=lambda example: (
            not bool(peptides.loc[example["norm"], "strongest_claim"]),
            len(example["norm"]),
            example["norm"],
            example["locus_id"],
            example["observation_id"],
        ),
    )


def _fresh_spectrum(example: dict, output: Path, colors: dict) -> dict:
    peaks, intensity = np.asarray(example["peak_mz"]), np.asarray(example["peak_intensity"])
    if not len(peaks) or intensity.max() <= 0:
        raise ValueError("Fresh example lacks measured nonzero spectrum peaks")
    intensity = intensity / intensity.max() * 100
    ions = [ion for form in example["local_distinguishing_ions"] for ion in form["ions"] if ion["observed_mz"] in peaks]
    ion = min(ions, key=lambda item: (item["ion_type"], item["ion_number"], item["observed_mz"]))
    observed, alternative = ion["observed_mz"], ion["reference_nearest_mz"]
    height = float(intensity[peaks == observed].max())
    label = f"{ion['ion_type']}:{ion['ion_number']}"
    with manuscript_style():
        fig = _figure(plot_settings.preset_sizes["0.5"], 35)
        fig.text(
            0.006,
            0.99,
            "Observed fragment supports the omitted peptide",
            va="top",
            fontsize=plot_settings.font_sizes["medium"],
            weight="bold",
        )
        fig.text(
            0.006,
            0.91,
            f"Scan {example['scan']} · precursor {example['precursor_mz']:.4f} m/z · charge {example['charge']}+",
            va="top",
            fontsize=PT,
        )
        ax = fig.add_axes((0.09, 0.24, 0.87, 0.55))
        ax.vlines(peaks, 0, intensity, color=colors["neutral"], linewidth=plot_settings.linewidths["small"])
        ax.vlines(observed, 0, height, color=colors["primary"], linewidth=plot_settings.linewidths["large"])
        ax.vlines(
            alternative, -23, 0, color=colors["ink"], linestyles="dashed", linewidth=plot_settings.linewidths["medium"]
        )
        arrows = {"arrowstyle": "-", "color": colors["ink"], "linewidth": plot_settings.linewidths["small"]}
        ax.annotate(
            f"{label} observed\n{observed:.4f}",
            xy=(observed, height),
            xytext=(0.27, 0.99),
            textcoords="axes fraction",
            ha="center",
            va="top",
            fontsize=PT,
            color=colors["primary"],
            arrowprops=arrows,
        )
        ax.annotate(
            f"Hypothetical expected\n{alternative:.4f}",
            xy=(alternative, -20),
            xytext=(0.7, 0.72),
            textcoords="axes fraction",
            ha="center",
            va="top",
            fontsize=PT,
            color=colors["ink"],
            arrowprops=arrows,
        )
        ax.set(xlim=(min(0, peaks.min()), peaks.max() * 1.015), ylim=(-25, 145), yticks=[0, 100])
        ax.set_xlabel("m/z", fontsize=PT, labelpad=1)
        ax.set_ylabel("Relative intensity (%)", fontsize=PT, labelpad=1)
        ax.tick_params(labelsize=PT, width=plot_settings.linewidths["small"], length=2, pad=1)
        for spine in ax.spines.values():
            spine.set_linewidth(plot_settings.linewidths["small"])
        fig.text(
            0.006,
            0.065,
            "Measured fragment is a positive constraint, not a missing-peak argument.",
            fontsize=PT,
            va="bottom",
        )
        fig.text(
            0.006,
            0.015,
            "Alternative position is hypothetical; precursor and baseline screen also apply.",
            fontsize=PT,
            va="bottom",
        )
        checked = _save(fig, output / "example_spectrum")
        plt.close(fig)
    return {
        "width_pt": checked["width_mm"] / 25.4 * 72,
        "height_pt": checked["height_mm"] / 25.4 * 72,
        "ink": checked["ink"],
        "outputs": checked["outputs"],
        "observation_id": example["observation_id"],
        "displayed_excluding_ions": [ion],
        "raw_peak_count": len(peaks),
        "global_status": example["global_status"],
    }


def render_validation(  # noqa: PLR0913 -- independent scientific populations, assets and export resources
    run_root: Path,
    reinjection_root: Path,
    clustering_root: Path,
    output: Path,
    producer_root: Path,
    staging_root: Path | None = None,
    svg_renderer: Path | None = None,
) -> dict:
    """Render the canonical validation families from completed fresh assessments.

    Parameters
    ----------
    run_root, reinjection_root, clustering_root, output, producer_root : Path
        Intact generation, fresh held-out and pooled validation roots, new artifact
        destination and immutable copied canonical artwork producer assets.

    Returns
    -------
    dict
        Review-ready bundle with current observations, example and endpoint bindings.
    """
    if svg_renderer is None:
        raise ValueError("Validation PDF export requires an explicit existing SVG renderer")
    reinjection, _ = _completed(reinjection_root / "results/report", {"candidate_recovery.parquet"})
    clustering, _ = _completed(clustering_root / "summary", set())
    if any(value["acceptance"] != entrapment.REPORTED_PSM_ACCEPTANCE for value in (reinjection, clustering)):
        raise ValueError("Validation artwork requires probability-filtered owner assessments")
    example_inputs = {
        name: peptide_inputs.file_identity(clustering_root / name)
        for name in (
            "summary/peptides.parquet",
            "spectra/examples.json",
            "alignments/pairs.parquet",
            "alignments/loci.parquet",
        )
    }
    peptides = pd.read_parquet(clustering_root / "summary/peptides.parquet").set_index("norm", verify_integrity=True)
    examples = _json(clustering_root / "spectra/examples.json")["examples"]
    example = select_validation_example(examples, peptides)
    pair = pd.read_parquet(
        clustering_root / "alignments/pairs.parquet", filters=[("pair_id", "==", example["pair_id"])]
    )
    locus = pd.read_parquet(
        clustering_root / "alignments/loci.parquet", filters=[("locus_id", "==", example["locus_id"])]
    )
    if len(pair) != 1 or len(locus) != 1 or not locus.iloc[0].verified_omission:
        raise ValueError("Fresh example lacks a unique completed verified pair/locus")
    output = _fresh(output, run_root, staging_root)
    data = output / "data"
    data.mkdir()
    bindings = {
        "source_fold_summary": peptide_inputs.file_identity(reinjection_root / "results/report/per_fold.csv"),
        "source_population_flow": peptide_inputs.file_identity(clustering_root / "summary/population_flow.csv"),
        "source_folds": peptide_inputs.file_identity(reinjection_root / "preflight/COMPLETE.json"),
        "fold_summary": _copy_certificate(reinjection_root / "results/report/per_fold.csv", data / "per_fold.csv"),
        "population_flow": _copy_certificate(
            clustering_root / "summary/population_flow.csv", data / "population_flow.csv"
        ),
        "reinjection": peptide_inputs.file_identity(reinjection_root / "results/report/COMPLETE.json"),
        "clustering": peptide_inputs.file_identity(clustering_root / "summary/COMPLETE.json"),
        "example_inputs": example_inputs,
    }
    folds = _json(reinjection_root / "preflight/COMPLETE.json")["folds"]
    _write(data / "folds.json", folds)
    _write(
        data / "selected_alignment.json",
        {"example_norm": example["norm"], "pairs": pair.iloc[0].to_dict(), "loci": locus.iloc[0].to_dict()},
    )
    _write(
        data / "fresh_examples.json",
        {
            "examples": [example],
            "selection": "Fresh verified omission, actual measured distinguishing ion; strongest completed tier preferred",
        },
    )
    modules, producers = _validation_assets(producer_root / "validation", output)
    artwork = output / "artwork"
    modules["common"].configure_output(artwork)
    panels = modules["heldout_panels"].render(artwork / "panels")
    panels.update(modules["clustering_panel"].render(artwork / "panels"))
    with modules["common"].manuscript_style():
        panels["example_alignment"] = modules["spectral_panels"]._alignment(
            artwork / "panels", example, pair.iloc[0], locus.iloc[0]
        )
    panels["example_spectrum"] = _fresh_spectrum(example, artwork / "panels", modules["common"].COLORS)
    assembled = figure5_validation_artwork.assemble(panels, artwork, modules, svg_renderer)
    composite_svg = artwork / "figure5_supplementary.svg"
    tree = etree.parse(str(composite_svg))
    tree.getroot()[-1].set("id", "assembly-lettering")
    tree.write(str(composite_svg), encoding="utf-8", xml_declaration=True)
    assembled["outputs"] = [
        modules["common"].identity(artwork / f"figure5_supplementary.{suffix}") for suffix in ("pdf", "svg", "png")
    ]
    legend = figure5_validation_artwork.legend(artwork, modules)
    qualifier = (
        "All assessment owners completed."
        if reinjection["scientific_coverage_complete"] and clustering["scientific_coverage_complete"]
        else "Invalid/incomplete assessment owners remain explicit; exhaustive non-recovery is not certified for those owners."
    )
    caption = (
        "Technical-injection validation and catalogue-linked clustering evidence. "
        "a, The unchanged twelve-injection technical crossfit design. b, Full intact-parent recovery among every frozen candidate; "
        "exact and additional compatible-only support are disjoint. c-d, A fresh pooled verified omission and its linked raw measured spectrum. "
        f"Example {example['norm']}, observation {example['observation_id']}; displayed ion {panels['example_spectrum']['displayed_excluding_ions'][0]['ion_type']}:"
        f"{panels['example_spectrum']['displayed_excluding_ions'][0]['ion_number']}. Its global assessment state is {example['global_status']}. "
        "e, Nested descriptive clustering-evidence tiers in the separate pooled all-accession PSM-derived population; "
        "reference-compatible cases remain separate. Target PSMs require reported Probability >= 0.99 inclusively before counting and peptide aggregation in every search condition; peptide identities require qualifying PSM support and retain their declared report membership. Counts and denominators are bound in data/population_flow.csv and data/per_fold.csv. "
        + qualifier
        + " "
        + QUALIFICATION
    )
    recovered = panels["candidate_recovery"]["numeric_rows"]
    flow = panels["clustering_evidence"]
    caption += "\n\nCandidate recoveries: " + "; ".join(
        f"{row['fold']}: {row['exact_full_length_recovered']:,} exact plus "
        f"{row['additional_compatible_only']:,} compatible-only = "
        f"{row['full_length_recovered_at_least_once']:,}/{row['frozen_candidate_denominator']:,} "
        f"({row['total_percent']:.1f}%)"
        for row in recovered
    )
    caption += (
        f". Pooled evidence: {flow['appended']:,} appended-assigned peptides; "
        f"{flow['eligible']:,} exact-supported, full-baseline-absent eligible peptides; "
        f"{flow['omission']:,}/{flow['eligible']:,} verified omissions and "
        f"{flow['strongest']:,}/{flow['eligible']:,} additionally supported peptides. "
        f"The {flow['reference_compatible']:,}/{flow['eligible']:,} reference-compatible peptides remain separate."
    )
    (artwork / "CAPTION.md").write_text(caption + "\n")
    for identity in example_inputs.values():
        peptide_inputs.validate_file_identity(identity, "fresh validation example input")
    record = {
        "status": "complete",
        "publication": "candidate_pending_visual_review",
        "acceptance": entrapment.REPORTED_PSM_ACCEPTANCE,
        "qualification": qualifier + " " + QUALIFICATION,
        "inputs": bindings,
        "source_assets": producers,
        "producer": peptide_inputs.file_identity(Path(__file__)),
        "fresh_data": {path.name: peptide_inputs.file_identity(path) for path in data.iterdir()},
        "selected_example": {
            key: example[key] for key in ("norm", "observation_id", "pair_id", "locus_id", "global_status")
        },
        "panels": panels,
        "composite": assembled,
        "legend": legend,
        "outputs": {path.name: peptide_inputs.file_identity(path) for path in artwork.iterdir() if path.is_file()},
    }
    _write(output / "COMPLETE.json", record)
    _write(
        output / "READY.json",
        {
            "status": "complete",
            "publication": record["publication"],
            "manifest": peptide_inputs.file_identity(output / "COMPLETE.json"),
            "preview": peptide_inputs.file_identity(artwork / "figure5_supplementary.png"),
        },
    )
    return record


@app.command("render-validation")
def render_validation_cli(  # noqa: PLR0913 -- explicit source populations, assets and existing renderer
    run_root: Annotated[Path, typer.Option()],
    reinjection_root: Annotated[Path, typer.Option()],
    clustering_root: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    producer_root: Annotated[Path, typer.Option(envvar="FIGURE5_SOURCE_ASSETS")],
    svg_renderer: Annotated[Path, typer.Option(exists=True, dir_okay=False, envvar="FIGURE5_SVG_RENDERER")],
    scratch_root: Annotated[Path, typer.Option()] = Path(gettempdir()),
) -> None:
    """Render fresh validation panels, separate legend and canonical assembly order."""
    _staged_render(
        lambda private, root: render_validation(
            run_root, reinjection_root, clustering_root, private, producer_root, root, svg_renderer
        ),
        output,
        scratch_root,
    )


def _scientific_result(result: dict) -> dict:
    computational = {"forms_examined", "forms_compatible_precursor", "forms_compatible_nominal", "graph_states"}
    value = copy.deepcopy(result)
    for key in ("coverage", "package_coverage"):
        value[key] = {name: item for name, item in value[key].items() if name not in computational}
    return value


def _probe_observations(root: Path, count: int) -> tuple[list, dict]:
    preflight, accepted, accepted_identity = results._accepted_inputs(root)
    frame = pd.read_parquet(accepted["outputs"]["observations"]["path"])
    plus = frame.loc[frame.accepted & frame.arm.eq("augmented")]
    caches = results._assessment_caches(root, preflight, accepted_identity, frame, set(plus.run))
    settings = screen_workflow.settings(preflight)
    observations, invalid = [], []
    for run, group in plus.groupby("run", sort=True):
        selected = group.sort_values("observation_id").head(count * 2)
        translated = results._translated(selected)
        cache = caches[run]
        for spectrum in raw_cache.read_cached(
            Path(cache["cache"]["path"]),
            set(map(int, selected.scan)),
            expected=cache["cache"],
            validated_binding=cache["validated_binding"],
        ):
            for row in selected.loc[selected.scan.eq(spectrum["scan"])].to_dict("records"):
                value = translated[row["observation_id"]] | {"precursor_mz": spectrum["precursor_mz"]}
                observation = screen.observation_from_evidence(value, row["fold"], spectrum)
                try:
                    results.validate_psm_precursor(json.loads(row["psm_raw"]), spectrum, observation, settings)
                except (ValueError, KeyError) as error:
                    invalid.append({"observation_id": row["observation_id"], "reason": str(error)})
                    continue
                observations.append(observation)
                if len(observations) == count:
                    raw_cache.validate_cache_unchanged(Path(cache["cache"]["path"]))
                    return observations, {"raw_caches": caches, "invalid_probe_candidates": invalid}
        raw_cache.validate_cache_unchanged(Path(cache["cache"]["path"]))
    raise ValueError("Fresh accepted cohort has too few valid owners for the resource probe")


def _scientific_producers() -> list[dict]:
    paths = set(screen.scientific_producer_paths()) | set(raw_cache.scientific_producer_paths())
    paths.update(
        str(Path(__file__).with_name(name))
        for name in (
            "reinjection_spectra.py",
            "reinjection_screen_workflow.py",
            "reinjection_index.py",
            "reinjection_catalog.py",
            "reinjection_cohort.py",
            "reinjection_search_space.py",
            "NativeSearchSpace.java",
            "reinjection_provenance.py",
        )
    )
    paths.add(str(Path(__file__).parents[2] / "alphanovo/tokenizers/tokenizers.py"))
    return [peptide_inputs.file_identity(Path(path)) for path in sorted(paths)]


def _fresh_digest(run_root: Path, destination: Path) -> tuple[dict, dict]:
    _, _, rows = _preparation(run_root)
    bindings = rows["crossfit_A_standard"]["frozen_inputs"]
    parameters = run_root / "searches/crossfit_A_standard/fragger.params"
    inputs = {
        "engine": peptide_inputs.file_identity(Path(bindings["msfragger"]["path"])),
        "parameters": peptide_inputs.file_identity(parameters),
        "producer": peptide_inputs.file_identity(Path(__file__).with_name("NativeSearchSpace.java")),
    }
    command = [
        bindings["java"]["path"],
        "-cp",
        bindings["msfragger"]["path"],
        inputs["producer"]["path"],
        "--digest-definition",
        str(parameters),
        str(destination),
    ]
    with destination.with_suffix(".log").open("x") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)  # noqa: S603 -- validated native producer command
    definition = _json(destination)
    if definition["origin"] != inputs:
        raise ValueError("Actual native digestion export consumed different sources")
    for identity in inputs.values():
        peptide_inputs.validate_file_identity(identity, "native export input after execution")
    proof = {
        "status": "complete",
        "output": peptide_inputs.file_identity(destination),
        "inputs_before": inputs,
        "inputs_after": definition["origin"],
        "actual_search_parameters": inputs["parameters"],
        "only_computational_parameter_changes": [],
        "command": command,
    }
    return definition, proof


@app.command("validate-science")
def validate_science(run_root: Annotated[Path, typer.Option()], root: Annotated[Path, typer.Option()]) -> None:
    """Revalidate current chemistry, finite oracles and complete real-owner screening."""
    destination = root / "provenance"
    destination.mkdir(exist_ok=False)
    producers = _scientific_producers()
    native, exported = _fresh_digest(run_root, destination / "NATIVE_DIGEST.json")
    settings = screen_workflow.settings(_json(root / "preflight/COMPLETE.json"))
    screen.validate_native_digest(native, settings)
    cached = _json(root / "screen/index/reference.json")["native_digest"]
    if {key: value for key, value in native.items() if key != "origin"} != {
        key: value for key, value in cached.items() if key != "origin"
    }:
        raise ValueError("Fresh native chemistry differs from the complete cached reference definition")
    _write(destination / "NATIVE_DIGEST_EXPORT.json", exported)
    _write(destination / "SCIENTIFIC_DEFINITIONS.json", screen.current_scientific_definitions())
    repository = Path(__file__).parents[2]
    test_command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        str(repository / "tests/unit/test_reinjection_screen.py"),
        str(repository / "tests/test_reinjection_cohort.py"),
        "--junitxml",
        str(destination / "oracle.xml"),
    ]
    with (destination / "oracle.log").open("x") as log:
        subprocess.run(test_command, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=repository)  # noqa: S603 -- fixed oracle test command
    cases = etree.parse(str(destination / "oracle.xml")).findall(".//testcase")
    direct = [case for case in cases if "direct_" in case.get("name", "")]
    exhaustive = [
        case
        for case in cases
        if "exhaustive_quotient" in case.get("name", "") or "native_residues_preserve" in case.get("name", "")
    ]
    if not direct or not exhaustive or any(list(case) for case in direct + exhaustive):
        raise ValueError("Finite/direct package oracle tests were absent, skipped or failed")
    observations, ownership = _probe_observations(root, 8)
    index = root / "screen/index/reference.json"
    started = time.monotonic()
    try:
        cohort, counters = reinjection_index.screen_complete_cohort(observations, index, settings)
        scalar = [
            reinjection_index.screen_complete_reference(observation, index, settings) for observation in observations
        ]
        if list(map(_scientific_result, cohort)) != list(map(_scientific_result, scalar)):
            raise AssertionError("Complete cohort screening differs from complete scalar native screening")
    finally:
        reinjection_index.finalize_reference(index)
    probe = {
        "passed": True,
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "observation_ids": [observation.observation_id for observation in observations],
        "reference": peptide_inputs.file_identity(index),
        "counters": counters,
        "ownership": ownership,
        "cohort": cohort,
        "scalar": scalar,
    }
    _write(destination / "RESOURCE_PROBE.json", probe)
    if producers != _scientific_producers():
        raise ValueError("Scientific producers changed during validation")
    record = {
        "status": "complete",
        "producers": producers,
        "package_boundary": {
            "rewrites": "Current ordered package substitutions with inert native U/O barriers",
            "chemistry": "Current AlphaBase fragments and enabled frozen chemistry",
            "ownership": "Fresh raw native scan, charge, precursor and isotope windows",
            "coverage": "Full occurrence/catalog union; resource bounds never certify negative results",
        },
        "scientific_definitions": peptide_inputs.file_identity(destination / "SCIENTIFIC_DEFINITIONS.json"),
        "native_digest": exported["output"],
        "native_digest_export": peptide_inputs.file_identity(destination / "NATIVE_DIGEST_EXPORT.json"),
        "direct_comparison": {"passed": True, "cases": len(direct)},
        "exhaustive_small_cases": {"passed": True, "cases": len(exhaustive), "domain_exhausted": True},
        "resource_probe": {key: probe[key] for key in ("passed", "elapsed_seconds", "peak_rss_kib")},
        "evidence": {
            "oracle": peptide_inputs.file_identity(destination / "oracle.xml"),
            "probe": peptide_inputs.file_identity(destination / "RESOURCE_PROBE.json"),
        },
    }
    _write(destination / "SCREEN_VALIDATION.json", record)
    reinjection_provenance.validate_screen_proof(root)


@app.command("reconcile-owners")
def reconcile_owners(root: Annotated[Path, typer.Option()]) -> None:
    """Certify exhaustive raw-owner coverage without changing invalid observations."""
    inputs = _json(root / "population/INPUTS.json")
    eligible = set(pd.read_parquet(root / "mapping/eligible.parquet", columns=["norm"]).norm)
    expected = pd.read_parquet(
        root / "population/observations.parquet", columns=["observation_id", "norm", "arm", "accepted"]
    )
    expected = expected.loc[expected.norm.isin(eligible) & expected.arm.eq("AN+") & expected.accepted]
    identities, seen, states = [], set(), Counter()
    for index in range(len(inputs["runs"])):
        path = root / f"spectra/raw/{index:03d}.parquet"
        frame = pd.read_parquet(path, columns=["observation_id", "status"])
        if frame.observation_id.duplicated().any() or seen.intersection(frame.observation_id):
            raise ValueError("Raw acquisition owners repeat")
        seen.update(frame.observation_id)
        states.update(frame.status)
        identities.append(peptide_inputs.file_identity(path))
    if seen != set(expected.observation_id):
        raise ValueError("Fresh raw acquisitions do not cover every eligible accepted owner")
    _write(
        root / "spectra/RAW_RECONCILIATION.json",
        {
            "complete": True,
            "status": "complete",
            "observations": len(seen),
            "states": dict(states),
            "raw_inputs": identities,
            "coverage_complete": not (states["invalid"] or states["incomplete"]),
            "criterion": "Every eligible owner preserved exactly once; invalid/incomplete owners remain explicit",
        },
    )


@app.command("audit-links")
def audit_links(root: Annotated[Path, typer.Option()]) -> None:
    """Recompute the original-member join audit from fresh eligible links."""
    path = root / "linkage/extracted/links.parquet"
    identity = peptide_inputs.file_identity(path)
    started = time.monotonic()
    with TemporaryDirectory(prefix="direct_lookup_audit-") as scratch:
        directory = Path(scratch)
        budget = 256 * 1024**2
        pair_schema = pa.schema([("member_id", pa.string()), ("representative_id", pa.string())])

        def pairs(*, direct_only: bool = False) -> Iterator[pa.RecordBatch]:
            for original in file_relations.scan_batches(path, columns=[*pair_schema.names, "original_member_id"]):
                batch = (
                    original.filter(pc.equal(original.column("member_id"), original.column("original_member_id")))
                    if direct_only
                    else original
                )
                yield pa.RecordBatch.from_arrays([batch.column(name) for name in pair_schema.names], schema=pair_schema)

        all_links = file_relations.sort_relation(
            pairs(), pair_schema, tuple(pair_schema.names), directory / "all.parquet", memory_bytes=budget, unique=True
        )
        direct = file_relations.sort_relation(
            pairs(direct_only=True),
            pair_schema,
            tuple(pair_schema.names),
            directory / "direct.parquet",
            memory_bytes=budget,
            unique=True,
        )
        additional = file_relations.sort_relation(
            file_relations.merge_join(
                all_links,
                direct,
                tuple(pair_schema.names),
                tuple(pair_schema.names),
                pair_schema,
                how="left_anti",
                memory_bytes=budget,
            ),
            pair_schema,
            tuple(pair_schema.names),
            directory / "additional.parquet",
            memory_bytes=budget,
        )
        member_schema = pa.schema([("member_id", pa.string())])

        def members(relation: file_relations.Relation) -> Iterator[pa.RecordBatch]:
            return (
                pa.RecordBatch.from_arrays([batch.column(0)], schema=member_schema)
                for batch in file_relations.scan_batches(relation, columns=member_schema.names)
            )

        all_members = file_relations.sort_relation(
            members(all_links),
            member_schema,
            ("member_id",),
            directory / "all_members.parquet",
            memory_bytes=budget,
            unique=True,
        )
        direct_members = file_relations.sort_relation(
            members(direct),
            member_schema,
            ("member_id",),
            directory / "direct_members.parquet",
            memory_bytes=budget,
            unique=True,
        )
        no_direct = file_relations.merge_join(
            all_members,
            direct_members,
            ("member_id",),
            ("member_id",),
            member_schema,
            how="left_anti",
            memory_bytes=budget,
        )
        row = (
            direct.rows,
            additional.rows,
            sum(
                member is not None
                for member, _ in groupby(file_relations.scan_rows(additional), key=lambda item: item["member_id"])
            ),
            sum(len(batch) - batch.column(0).null_count for batch in no_direct),
        )
        conflict_schema = pa.schema([("original_member_id", pa.string()), ("member_id", pa.string())])
        conflict_batches = (
            batch.cast(conflict_schema) for batch in file_relations.scan_batches(path, columns=conflict_schema.names)
        )
        conflict_pairs = file_relations.sort_relation(
            conflict_batches,
            conflict_schema,
            tuple(conflict_schema.names),
            directory / "conflicts.parquet",
            memory_bytes=budget,
            unique=True,
        )
        conflicts = sum(
            sum(item["member_id"] is not None for item in rows) > 1
            for _, rows in groupby(
                file_relations.scan_rows(conflict_pairs), key=lambda item: item["original_member_id"]
            )
        )
    peptide_inputs.validate_file_identity(identity, "fresh linkage audit input")
    _write(
        root / "linkage/direct_lookup_audit.json",
        {
            "complete": True,
            "status": "complete",
            "input": identity,
            "direct_lookup_distinct_links": row[0],
            "links_found_only_via_other_original_members": row[1],
            "query_proteins_with_additional_links": row[2],
            "query_proteins_without_direct_self_link": row[3],
            "original_members_assigned_to_multiple_queried_uhgp100_representatives": conflicts,
            "original_member_join_required_for_all_valid_links": True,
            "comparison": "Every fresh distinct representative pair versus pairs witnessed by the queried protein itself",
            "seconds": time.monotonic() - started,
        },
    )


@app.command("expand-validation")
def expand_validation(
    scope: Annotated[str, typer.Option()],
    root: Annotated[Path, typer.Option()],
    workers: Annotated[int, typer.Option(min=1, max=64)] = 8,
    blocks_per_job: Annotated[int, typer.Option(min=1, max=256)] = 16,
) -> None:
    """Preserve owner units while gating larger allocations on complete profiles."""
    if not 1 <= workers <= 64 or not 1 <= blocks_per_job <= 256:
        raise ValueError("Assessment workers and job size must respect their resource bounds")
    plan, stages, actions = root / "EXPANDED_PLAN.json", [], {}
    builder = _PlanBuilder(root, plan, stages, actions)
    if scope == "reinjection":
        owners = _json(root / "results/assessment_inputs/COMPLETE.json")
        blocks, previous = owners["blocks"], "expand-reinjection"
        index, proof = root / "screen/index/reference.json", root / "provenance/SCREEN_VALIDATION.json"
        for shard in range(blocks):
            builder.add(
                f"reinjection-assess-{shard:04d}",
                [
                    "reinjection_results",
                    "assess",
                    root,
                    index,
                    proof,
                    "--shard",
                    shard,
                    "--block-size",
                    2048,
                    "--resume",
                ],
                [previous],
                (1, 8, 2),
                [root / f"results/assessment_parts/{shard}/COMPLETE.json"],
            )
        builder.add(
            "reinjection-merge",
            ["reinjection_results", "merge-assessment", root, index, proof, "--block-size", 2048],
            [row["name"] for row in stages] or [previous],
            (8, 96, 3),
            [root / "results/assessment/COMPLETE.json"],
        )
        builder.add(
            "reinjection-validation-report",
            ["figure5_artwork", "validation-report", "--root", root],
            ["reinjection-merge"],
            (8, 64, 3),
            [root / "results/report/COMPLETE.json"],
        )
    elif scope == "pooled":
        owners = _json(root / "spectra/MASS_OWNER_INPUTS.json")
        previous = "expand-clustering"
        for shard in range(owners["shards"]):
            builder.add(
                f"clustering-assess-{shard:04d}",
                ["uhgp_clustering_spectra", "assess", "--root", root, "--shard", shard],
                [previous],
                (1, 64, 12),
                [root / f"spectra/catalog_assess/{shard:03d}.json"],
            )
        builder.add(
            "clustering-merge",
            ["uhgp_clustering_spectra", "merge", "--root", root],
            [row["name"] for row in stages] or [previous],
            (8, 96, 3),
            [root / "spectra/COMPLETE.json"],
        )
        builder.add(
            "clustering-report",
            ["uhgp_clustering_report", "--root", root],
            ["clustering-merge"],
            (8, 64, 3),
            [root / "summary/COMPLETE.json"],
        )
    else:
        raise ValueError("Unknown validation scope")
    assessments = [stage for stage in stages if "-assess-" in stage["name"]]
    if not assessments:
        raise ValueError("No full owner block is available for representative resource profiling")
    profile = assessments[(len(assessments) - 1) // 2]
    remaining = [stage["name"] for stage in assessments if stage is not profile]
    final_stages = [stage for stage in stages if stage not in assessments]
    stages = [profile]
    builder = _PlanBuilder(root, plan, stages, actions)
    name = scope + "-profile-complete"
    definition = root / ("BATCH_PROFILE_PLAN.json" if remaining else "FANOUT_PLAN.json")
    builder.add(
        name,
        ["figure5_artwork", "finish-profile", "--scope", scope, "--root", root],
        [profile["name"]],
        (1, 4, 1),
        [definition],
    )
    if remaining:
        stages.append(
            _release_stage(
                scope + "-release-batch-profile",
                definition,
                name,
                "assessment-batch-profile",
                root / "BATCH_PROFILE_QUEUED.json",
            )
        )
    else:
        stages.extend(_fanout_release(scope, root, name))
    _write(
        plan,
        {
            "schema": "figure5_validation_plan/v1",
            "status": "complete",
            "scope": scope,
            "stages": stages,
            "remaining_blocks": remaining,
            "final_stages": final_stages,
            "actions": actions,
            "batch_policy": {"workers": min(workers, blocks_per_job), "blocks_per_job": blocks_per_job},
            "full_block_profile_gate": profile["name"],
            "profile_selection": "Complete middle native-mass owner block, then a fresh parallel batch spanning remaining masses",
            "resource_policy": "Complete aggregate batch memory, CPU and wall measurements gate remaining allocations",
            "owners": peptide_inputs.file_identity(
                root
                / (
                    "results/assessment_inputs/COMPLETE.json"
                    if scope == "reinjection"
                    else "spectra/MASS_OWNER_INPUTS.json"
                )
            ),
        },
    )


def _fanout_release(scope: str, root: Path, previous: str) -> list[dict]:
    return [
        _release_stage(
            scope + "-release-fanout",
            root / "FANOUT_PLAN.json",
            previous,
            "assessment-fanout",
            root / "FANOUT_QUEUED.json",
        ),
        {
            "name": scope + "-register-validation",
            "argv": [
                "-m",
                PREFIX + "figure5_pipeline",
                "register-validation",
                "--parent",
                "{plan}",
                "--receipt",
                str(root / "FANOUT_QUEUED.json"),
                "--scope",
                scope,
                "--output",
                str(root / "ARTWORK_REGISTERED.json"),
            ],
            "needs": [scope + "-release-fanout"],
            "resources": {"cpus": 1, "memory_gb": 4, "hours": 1},
            "certificates": [str(root / "ARTWORK_REGISTERED.json")],
        },
    ]


def _final_validation_stages(initial: dict, destination: Path, assessments: list[str]) -> list[dict]:
    stages = copy.deepcopy(initial["final_stages"])
    for stage in stages:
        stage["argv"][stage["argv"].index("--plan") + 1] = str(destination)
        if stage["name"].endswith("-merge"):
            stage["needs"] = assessments
    return stages


@app.command("finish-profile")
def finish_profile(scope: Annotated[str, typer.Option()], root: Annotated[Path, typer.Option()]) -> None:
    """Qualify a complete parallel batch after the initial whole-block profile."""
    initial_path = root / "EXPANDED_PLAN.json"
    initial = _json(initial_path)
    if initial["scope"] != scope:
        raise ValueError("Full-block pilot belongs to another validation population")
    gate = initial["full_block_profile_gate"]
    completed = figure5_assessments.validate_unit(initial, peptide_inputs.file_identity(initial_path), gate)
    if completed["native_reused"]:
        raise ValueError("Initial resource profiling requires fresh full-block execution")
    remaining = initial["remaining_blocks"]
    actions = copy.deepcopy(initial["actions"])
    stages, batches = [], {}
    destination = root / ("BATCH_PROFILE_PLAN.json" if remaining else "FANOUT_PLAN.json")
    policy = initial["batch_policy"]
    selected = []
    if remaining:
        count = min(policy["blocks_per_job"], len(remaining))
        selected = [remaining[offset] for offset in np.linspace(0, len(remaining) - 1, count, dtype=int)]
        name = scope + "-assess-batch-profile"
        resources = figure5_assessments.batch_resources(
            completed["execution_profile"],
            policy["workers"],
            len(selected),
            measured_batch=False,
        )
        builder = _PlanBuilder(root, destination, stages, actions)
        batches[name] = builder.add_batch(name, selected, policy["workers"], [gate], resources)
        finish = scope + "-batch-profile-complete"
        builder.add(
            finish,
            ["figure5_artwork", "finish-batch-profile", "--scope", scope, "--root", root],
            [name],
            (1, 4, 1),
            [root / "FANOUT_PLAN.json"],
        )
        stages.extend(_fanout_release(scope, root, finish))
    else:
        stages = _final_validation_stages(initial, destination, [gate])
    _write(
        destination,
        {
            "schema": "figure5_validation_plan/v1",
            "status": "complete",
            "scope": scope,
            "stages": stages,
            "actions": actions,
            "batches": batches,
            "initial_plan": peptide_inputs.file_identity(initial_path),
            "full_block_profile_gate": gate,
            "parallel_profile_gate": scope + "-assess-batch-profile" if remaining else None,
            "remaining_blocks": [name for name in remaining if name not in selected],
            "completed_full_block": peptide_inputs.file_identity(Path(initial["actions"][gate]["certificate"])),
            "resource_profile": completed["execution_profile"],
            "coverage": "Every remaining whole owner block; no sampling or scientific truncation",
            "reserve_policy": "Bounded whole-block workers; provisional parallel reserve followed by complete batch measurements",
        },
    )


@app.command("finish-batch-profile")
def finish_batch_profile(scope: Annotated[str, typer.Option()], root: Annotated[Path, typer.Option()]) -> None:
    """Size larger assessment allocations from a complete fresh concurrent batch."""
    path = root / "BATCH_PROFILE_PLAN.json"
    measured = _json(path)
    if measured["scope"] != scope:
        raise ValueError("Parallel profile belongs to another validation population")
    peptide_inputs.validate_file_identity(measured["initial_plan"], "initial whole-block assessment plan")
    initial = _json(Path(measured["initial_plan"]["path"]))
    completed = figure5_assessments.validate_batch(
        measured, peptide_inputs.file_identity(path), measured["parallel_profile_gate"]
    )
    profile = completed["execution_profile"]
    figure5_assessments.batch_resources(profile, profile["workers"], profile["blocks"], measured_batch=True)
    policy = initial["batch_policy"]
    destination, stages, batches = root / "FANOUT_PLAN.json", [], {}
    builder = _PlanBuilder(root, destination, stages, initial["actions"])
    gates = [initial["full_block_profile_gate"], measured["parallel_profile_gate"]]
    for index, blocks in enumerate(
        figure5_assessments.group_blocks(measured["remaining_blocks"], policy["blocks_per_job"])
    ):
        name = f"{scope}-assess-batch-{index:04d}"
        resources = figure5_assessments.batch_resources(profile, policy["workers"], len(blocks), measured_batch=True)
        batches[name] = builder.add_batch(name, blocks, policy["workers"], [gates[-1]], resources)
    stages.extend(_final_validation_stages(initial, destination, [*gates, *batches]))
    _write(
        destination,
        {
            "schema": "figure5_validation_plan/v1",
            "status": "complete",
            "scope": scope,
            "stages": stages,
            "actions": initial["actions"],
            "batches": batches,
            "batch_policy": policy,
            "initial_plan": measured["initial_plan"],
            "parallel_plan": peptide_inputs.file_identity(path),
            "completed_parallel_batch": peptide_inputs.file_identity(
                Path(measured["batches"][gates[-1]]["certificate"])
            ),
            "resource_profile": profile,
            "coverage": "Every remaining whole owner block exactly once, alongside both completed profile workloads",
            "reserve_policy": "Measured process-tree memory and wall margins, worker CPU topology and smaller tail allocations",
        },
    )


@app.command("validation-report")
def validation_report(root: Annotated[Path, typer.Option()]) -> None:
    """Publish fresh recovery and explanation tables with explicit coverage states."""
    _preflight, accepted, accepted_identity = results._accepted_inputs(root)
    assessment = _json(root / "results/assessment/COMPLETE.json")
    if assessment["accepted"] != accepted_identity:
        raise ValueError("Assessment belongs to another fresh accepted population")
    reinjection_provenance.validate_screen_proof(root)
    for identity in assessment["outputs"].values():
        peptide_inputs.validate_file_identity(identity, "fresh assessment output")
    observations = pd.read_parquet(assessment["outputs"]["observations"]["path"])
    original = pd.read_parquet(accepted["outputs"]["observations"]["path"])
    if observations.observation_id.duplicated().any() or not original.sort_values("observation_id").reset_index(
        drop=True
    ).equals(observations[list(original)].sort_values("observation_id").reset_index(drop=True)):
        raise ValueError("Assessment changed the accepted observation ownership or fields")
    candidates = pd.read_parquet(accepted["outputs"]["candidates"]["path"])
    support = pd.read_parquet(assessment["outputs"]["recovery_support"]["path"])
    plus = observations.loc[observations.accepted & observations.arm.eq("augmented")]
    coverage = {fold: results.recovery_coverage_state(frame.recovery_state) for fold, frame in plus.groupby("fold")}
    candidates["recovery_coverage_state"] = candidates.fold.map(coverage).fillna("complete_no_hit")
    recovery = results.candidate_recovery(candidates, observations, support)
    folds = [
        results.conventional_summary(observations, fold)
        | results.comparison_counts(observations, fold)
        | results.source_counts(observations, fold)
        for fold in "ABC"
    ]
    for row in folds:
        selected = recovery.loc[recovery.fold.eq(row["fold"])]
        row.update(
            frozen_candidate_denominator=len(selected),
            full_length_searchable_candidate_denominator=int(selected.full_length_searchable.sum()),
        )
        for key in (
            "exact_full_length_recovered",
            "ambiguous_full_length_support",
            "fully_screened_reference_absent_recovery",
            "full_length_recovered_at_least_once",
        ):
            row[key] = int(selected[key].sum())
    output = root / "results/report"
    output.mkdir(exist_ok=False)
    observations.to_parquet(output / "observations.parquet", index=False)
    recovery.to_parquet(output / "candidate_recovery.parquet", index=False)
    pd.DataFrame(folds).to_csv(output / "per_fold.csv", index=False)
    results.peptide_table(observations).to_parquet(output / "peptides.parquet", index=False)
    states = plus[["reference_state", "comparison_state", "recovery_state"]]
    scientific_complete = not states.isin({"incomplete", "invalid"}).any().any()
    _write(
        output / "COMPLETE.json",
        {
            "status": "complete",
            "scientific_coverage_complete": bool(scientific_complete),
            "qualification": QUALIFICATION,
            "preflight": accepted["preflight"],
            "assessment": peptide_inputs.file_identity(root / "results/assessment/COMPLETE.json"),
            "state_counts": {column: states[column].value_counts().to_dict() for column in states},
            "outputs": {path.name: peptide_inputs.file_identity(path) for path in output.glob("*.parquet")},
            "fold_summary": peptide_inputs.file_identity(output / "per_fold.csv"),
        },
    )


def prepare_validation(run_root: Path, results_root: Path, output: Path, reference_root: Path, scope: str) -> dict:
    """Freeze fresh accepted observations for existing exhaustive scientific helpers.

    Parameters
    ----------
    run_root, results_root, output, reference_root : Path
        Completed intact generation, scoped reports, new consumer root and certified
        complete reference occurrence/index adoption.
    scope : str
        ``reinjection`` or ``pooled``; populations retain their own acceptance rules.

    Returns
    -------
    dict
        Fresh input bridge and executable machine-readable downstream stage plan.
    """
    if scope not in {"reinjection", "pooled"}:
        raise ValueError("Unknown validation scope")
    output = _fresh(output, run_root)
    binding = (_reinjection_bridge if scope == "reinjection" else _pooled_bridge)(
        run_root, results_root, output, reference_root
    )
    plan = _reinjection_plan(run_root, output) if scope == "reinjection" else _pooled_plan(output)
    _write(output / "VALIDATION_PLAN.json", plan)
    record = {
        "status": "complete",
        "scope": scope,
        "scientific_qualification": QUALIFICATION,
        "binding": binding,
        "producer": peptide_inputs.file_identity(Path(__file__)),
        "outputs": {"plan": peptide_inputs.file_identity(output / "VALIDATION_PLAN.json")},
    }
    _write(output / "COMPLETE.json", record)
    return record


@app.command("prepare-validation")
def prepare_validation_cli(
    run_root: Annotated[Path, typer.Option()],
    results_root: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    reference_root: Annotated[Path, typer.Option()],
    scope: Annotated[str, typer.Option()],
) -> None:
    """Prepare scoped fresh validation inputs and downstream execution plan."""
    prepare_validation(run_root, results_root, output, reference_root, scope)


def _assessment_action(action: dict) -> bool:
    return action["argv"][:3] in (
        ["-m", PREFIX + "reinjection_results", "assess"],
        ["-m", PREFIX + "uhgp_clustering_spectra", "assess"],
    )


def _native_outputs(action: dict, native: dict) -> dict:
    if not _assessment_action(action):
        return {}
    if action["argv"][1] == PREFIX + "reinjection_results":
        record = _json(Path(action["native_certificates"][0]))
        return {item["path"]: item for item in record["outputs"].values()}
    path = Path(next(iter(native)))
    outputs = [
        path.with_suffix(".parquet"),
        path.with_name(path.stem + "_local.parquet"),
        path.with_name(path.stem + "_examples.json"),
    ]
    return {str(path.resolve()): peptide_inputs.file_identity(path) for path in outputs}


@app.command()
def execute(
    plan: Annotated[Path, typer.Option()],
    stage: Annotated[str, typer.Option()],
    *,
    resume: Annotated[bool, typer.Option()] = False,
) -> None:
    """Execute one frozen helper stage and certify execution separately from science."""
    identity = peptide_inputs.file_identity(plan)
    record = _json(plan)
    action = record["actions"][stage]
    destination = Path(action["certificate"])
    root = destination.parent.parent.parent
    binding = {"plan": identity, "stage": stage, "action": action}
    reinjection_provenance.start_workspace(destination.parent, root, binding, resume=resume)
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    reused = _assessment_action(action) and all(Path(path).is_file() for path in action["native_certificates"])
    with (destination.parent / "stage.log").open("x") as log:
        if not reused:
            subprocess.run([sys.executable, *action["argv"]], check=True, stdout=log, stderr=subprocess.STDOUT)  # noqa: S603 -- provenance-bound producer action
    native = {}
    for path in map(Path, action["native_certificates"]):
        value = _json(path)
        if value.get("complete") is False or value.get("status") in {"failed", "invalid"}:
            raise ValueError(f"Scientific helper did not successfully execute: {path}")
        native[str(path)] = {
            "identity": peptide_inputs.file_identity(path),
            "reported_status": value.get("status"),
            "reported_complete": value.get("complete"),
            "coverage": value.get("coverage"),
            "states": value.get("states"),
        }
    peptide_inputs.validate_file_identity(identity, "consumed immutable stage plan")
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    profile = {
        "elapsed_seconds": time.monotonic() - started,
        "cpu_user_seconds": used.ru_utime - before.ru_utime,
        "cpu_system_seconds": used.ru_stime - before.ru_stime,
        "peak_rss_kib": used.ru_maxrss,
        "filesystem_blocks_in": used.ru_inblock - before.ru_inblock,
        "filesystem_blocks_out": used.ru_oublock - before.ru_oublock,
        "allocated_cpus": len(os.sched_getaffinity(0)),
        "cpu_topology": figure5_assessments.cpu_topology(),
    }
    completed = {
        "status": "complete",
        "completion_scope": "successful helper execution; scientific states remain upstream",
        "plan": identity,
        "stage": stage,
        "native": native,
        "command": action["argv"],
        "execution_profile": profile,
        "native_reused": reused,
        "validated_outputs": _native_outputs(action, native),
        "wall_seconds": time.monotonic() - started,
        "qualification": QUALIFICATION,
    }
    if _assessment_action(action):
        figure5_assessments.validate_unit(record, identity, stage, receipt=completed)
    _write(destination, completed)


if __name__ == "__main__":
    app()
