"""Explicit food associations and their species-resolved peptide support."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.axes
import matplotlib.figure
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.patches import Wedge
from mpl_toolkits.axes_grid1.inset_locator import AnchoredSizeLocator

from alphanovo.utils.figures.colors import BaseColors
from alphanovo.utils.figures.defaults import plot_settings
from experiments.metaproteomics_explorations import species_contribution

_FOOD_COLUMNS = [
    "species_taxid",
    "species",
    "food_name",
    "catalogue_peptides",
    "appended_peptides",
    "an_only_detected",
]


def select_food_highlights(lca: pd.DataFrame, labels: dict[int, str]) -> pd.DataFrame:
    """Count peptide support for an explicit food-associated species whitelist.

    Parameters
    ----------
    lca : pandas.DataFrame
        Species-resolved peptide evidence accepted by ``species_counts``.
    labels : dict[int, str]
        Exact NCBI species taxids mapped to display food names. Neither names nor
        taxonomic membership are used to infer additional eligible taxa.

    Returns
    -------
    pandas.DataFrame
        Species taxid, species, food name, catalogue-only and appended AN+ unique
        peptide counts, and the nullable independent ``an_only_detected`` flag.
        Unknown flags mean no comparison was performed. Taxa are ordered by AN-only status, decreasing
        appended support, then increasing taxid. Food association does not
        establish dietary intake or absence from a reference catalogue.
    """
    selected = lca.loc[lca["species_taxid"].isin(labels)]
    if selected.empty:
        return pd.DataFrame(columns=_FOOD_COLUMNS)
    counts = species_contribution.species_counts(selected)
    counts["food_name"] = counts["species_taxid"].map(labels)
    return (
        counts[_FOOD_COLUMNS]
        .sort_values(
            ["an_only_detected", "appended_peptides", "species_taxid"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )


def add_food_inset(  # noqa: PLR0913
    fig: mpl.figure.Figure,
    rows: pd.DataFrame,
    *,
    right_mm: float,
    bottom_mm: float,
    label_pt: float,
    an_color: str,
) -> tuple[mpl.axes.Axes, float, float]:
    """Add a measured, bottom-anchored table of food-associated peptide support.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Target figure with a renderer, authored in the caller's manuscript style.
    rows : pandas.DataFrame
        Nonempty output of ``select_food_highlights``, in display order.
    right_mm, bottom_mm : float
        Physical location of the inset's bottom-right corner in the figure.
    label_pt : float
        Point size for every text artist, including the title and headers.
    an_color : str
        Additional-AN count and AN-only taxon emphasis colour.

    Returns
    -------
    axes : matplotlib.axes.Axes
        Axes-off table with gid ``food-inset`` and millimetre data coordinates.
    width_mm, height_mm : float
        Authored physical footprint, excluding the external placement offsets.
        Native physical anchoring preserves these dimensions and the requested
        location when the figure is resized.

    Raises
    ------
    ValueError
        If no rows are supplied.

    Notes
    -----
    An asterisk and bold row text indicate species without independent AN- peptide
    support, not proven dietary intake. The last row's line boxes are anchored
    with ``va='bottom'`` at y=0; no padding is added beneath them. Measurements
    use the figure's renderer and DPI, which should remain fixed during layout.
    """
    if rows.empty:
        raise ValueError("food inset requires at least one supported taxon")

    fig_width_mm, fig_height_mm = fig.get_size_inches() * 25.4
    ax = fig.add_axes((right_mm / fig_width_mm, bottom_mm / fig_height_mm, 1 / fig_width_mm, 1 / fig_height_mm))
    ax.set_axis_off()
    ax.set_gid("food-inset")
    ink = to_hex(BaseColors.get("black"))
    text_style = {"fontsize": label_pt, "va": "bottom", "color": ink, "linespacing": 1.0}
    title = ax.text(0, 0, "Selected food-associated taxa", weight="bold", **text_style)
    unit = ax.text(0, 0, "Unique peptides: reference / appended", **text_style)
    body = []
    for row in rows.itertuples(index=False):
        an_only = pd.notna(row.an_only_detected) and bool(row.an_only_detected)
        weight = "bold" if an_only else "normal"
        name_style = text_style | {"weight": weight, "color": an_color if an_only else ink}
        count_style = text_style | {"weight": weight}
        body.append(
            (
                ax.text(0, 0, f"{row.food_name}{'*' if an_only else ''}", **name_style),
                ax.text(0, 0, f"{int(row.catalogue_peptides):,}", ha="right", **count_style),
                ax.text(0, 0, "/", ha="right", **count_style),
                ax.text(
                    0,
                    0,
                    f"{int(row.appended_peptides):,}",
                    ha="right",
                    **(count_style | {"color": an_color}),
                ),
            )
        )

    renderer = fig.canvas.get_renderer()
    mm_per_pixel = 25.4 / fig.dpi
    extents = {text: text.get_window_extent(renderer) for text in ax.texts}
    em_mm = label_pt * 25.4 / 72.0
    label_gap, number_gap, row_gap = 0.8 * em_mm, 0.2 * em_mm, 0.3 * em_mm
    n_columns = min(2, len(body))
    n_rows = (len(body) + n_columns - 1) // n_columns
    fields = [
        [max(extents[texts[index]].width for texts in body[column::n_columns]) * mm_per_pixel for index in range(4)]
        for column in range(n_columns)
    ]
    column_widths = [sum(widths) + label_gap + 2 * number_gap for widths in fields]
    width_mm = max(
        sum(column_widths) + (n_columns - 1) * 2 * em_mm,
        extents[title].width * mm_per_pixel,
        extents[unit].width * mm_per_pixel,
    )
    row_pitch = max(extents[text].height for texts in body for text in texts) * mm_per_pixel + row_gap
    for index, texts in enumerate(body):
        column = index % n_columns
        left = 0 if column == 0 else width_mm - column_widths[column]
        right = column_widths[0] if column == 0 and n_columns > 1 else width_mm
        slash_right = right - fields[column][3] - number_gap
        catalogue_right = slash_right - fields[column][2] - number_gap
        y = (n_rows - 1 - index // n_columns) * row_pitch
        for text, x in zip(texts, (left, catalogue_right, slash_right, right), strict=True):
            text.set_position((x, y))
    y = n_rows * row_pitch
    unit.set_position((0, y))
    y += extents[unit].height * mm_per_pixel + row_gap
    title.set_position((0, y))
    height_mm = y + extents[title].height * mm_per_pixel
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, height_mm)
    ax.set_axes_locator(
        AnchoredSizeLocator(
            (right_mm / 25.4, bottom_mm / 25.4),
            width_mm / 25.4,
            height_mm / 25.4,
            loc="lower right",
            borderpad=0,
            bbox_transform=fig.dpi_scale_trans,
        )
    )
    return ax, width_mm, height_mm


class _FoodWheelFitError(ValueError):
    """The measured labels do not fit the requested physical tile."""


def _food_wheel_records(rows: pd.DataFrame) -> list[dict]:
    """Keep the supplied food membership; check the partition before plotting."""
    columns = (
        "species_taxid",
        "species",
        "food_name",
        "food_group",
        "catalogue_peptides",
        "appended_peptides",
        "total_peptides",
    )
    missing = set(columns).difference(rows.columns)
    if missing:
        raise ValueError(f"food-wheel table lacks columns: {sorted(missing)}")
    records = []
    for row in rows.loc[:, list(columns)].to_dict("records"):
        if row["food_group"] not in ("plant", "animal"):
            raise ValueError(f"unknown food group: {row['food_group']!r}")
        for column in ("catalogue_peptides", "appended_peptides", "total_peptides"):
            value = row[column]
            if pd.isna(value) or value < 0 or int(value) != value:
                raise ValueError(f"{column} must contain nonnegative integer counts")
            row[column] = int(value)
        if row["total_peptides"] != row["catalogue_peptides"] + row["appended_peptides"]:
            raise ValueError("food-wheel source counts must partition total_peptides")
        row["species_taxid"] = int(row["species_taxid"])
        row["food_name"] = str(row["food_name"])
        row["species"] = str(row["species"])
        records.append(row)
    return sorted(records, key=lambda row: (-row["total_peptides"], row["food_name"], row["species_taxid"]))


@dataclass(frozen=True)
class _WheelGeometry:
    width: float
    height: float
    pad: float
    gap: float
    em: float
    radius: float
    cx: float
    cy: float
    low: float
    high: float

    def _validate(self, n: int) -> None:
        if self.radius < 2 * self.em:
            raise _FoodWheelFitError("tile has insufficient room for a food wheel")
        if n and 2 * math.pi * self.radius < n * self.em:
            raise _FoodWheelFitError("food sectors are narrower than the label-height scale")


def _wrap_food_label(text: str, available: float, measure: Callable[[str], tuple[float, float]]) -> str:
    """Wrap measured words, preserving every character of long labels."""
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}" if line else word
        if measure(candidate)[0] <= available:
            line = candidate
            continue
        if line:
            lines.append(line)
            line = ""
        for character in word:
            if line and measure(line + character)[0] > available:
                lines.append(line)
                line = ""
            if measure(character)[0] > available:
                raise _FoodWheelFitError("tile is narrower than one label character")
            line += character
    if line:
        lines.append(line)
    return "\n".join(lines)


def _food_wheel_labels(
    ax: mpl.axes.Axes,
    records: list[dict],
    geometry: _WheelGeometry,
    style: dict,
    wrap: Callable[[str, float], str],
) -> tuple[list[dict], dict[str, float]]:
    """Measure food/count pairs before distributing them around the ring."""
    g = geometry
    renderer = ax.figure.canvas.get_renderer()
    mm_per_pixel = 25.4 / ax.figure.dpi
    column_width = g.width / 2 - g.radius - 1.2 * g.gap - g.pad
    labels, occupied_by_side = [], {"left": -g.gap, "right": -g.gap}
    for index, record in enumerate(records):
        angle = 90 - (index + 0.5) * 360 / len(records)
        radians = math.radians(angle)
        side = "right" if math.cos(radians) >= 0 else "left"
        counts = f"R {record['catalogue_peptides']:,} / AN {record['appended_peptides']:,}"
        label = wrap(record["food_name"], column_width) + "\n" + wrap(counts, column_width)
        text = ax.text(
            g.width - g.pad if side == "right" else g.pad,
            g.cy,
            label,
            ha="right" if side == "right" else "left",
            va="center",
            **style,
        )
        extent = text.get_window_extent(renderer)
        occupied_by_side[side] += extent.height * mm_per_pixel + g.gap
        if occupied_by_side[side] > g.high - g.low:
            raise _FoodWheelFitError("food labels exceed tile height")
        labels.append(
            {
                "text": text,
                "height": extent.height * mm_per_pixel,
                "width": extent.width * mm_per_pixel,
                "side": side,
                "angle": angle,
                "anchor_y": g.cy + g.radius * math.sin(radians),
                "record": record,
            }
        )
    return labels, occupied_by_side


def _position_food_labels(labels: list[dict], geometry: _WheelGeometry) -> None:
    """Distribute labels in angular order without crossing their vertical order."""
    g = geometry
    for side in ("left", "right"):
        column = sorted((label for label in labels if label["side"] == side), key=lambda item: -item["anchor_y"])
        occupied = sum(label["height"] for label in column)
        if occupied + max(0, len(column) - 1) * g.gap > g.high - g.low:
            raise _FoodWheelFitError("food labels exceed tile height")
        spacing = (g.high - g.low - occupied) / (len(column) - 1) if len(column) > 1 else 0
        top = g.high if len(column) > 1 else g.cy + occupied / 2
        for label in column:
            label["y"] = top - label["height"] / 2
            label["text"].set_y(label["y"])
            top -= label["height"] + spacing


def _food_wheel_sectors(
    ax: mpl.axes.Axes,
    labels: list[dict],
    geometry: _WheelGeometry,
    reference_color: str,
    an_color: str,
) -> None:
    """Split equal sectors by source fraction without inflating small counts."""
    g = geometry
    ink = to_hex(BaseColors.get("black"))
    n = len(labels)
    for index, label in enumerate(labels):
        row = label["record"]
        theta_high = 90 - index * 360 / n
        theta_low = theta_high - 360 / n
        fraction = row["catalogue_peptides"] / row["total_peptides"] if row["total_peptides"] else 0
        split = theta_low + (theta_high - theta_low) * fraction
        for start, end, color in ((theta_low, split, reference_color), (split, theta_high, an_color)):
            if end > start and row["total_peptides"]:
                ax.add_patch(
                    Wedge((g.cx, g.cy), g.radius, start, end, width=0.38 * g.radius, facecolor=color, edgecolor="none")
                )
        ax.add_patch(
            Wedge(
                (g.cx, g.cy),
                g.radius,
                theta_low,
                theta_high,
                width=0.38 * g.radius,
                facecolor="none",
                edgecolor=ink,
                linewidth=plot_settings.linewidths["small"],
            )
        )
        radians = math.radians(label["angle"])
        direction = 1 if label["side"] == "right" else -1
        text_edge = g.width - g.pad - label["width"] if direction == 1 else g.pad + label["width"]
        ax.plot(
            [
                g.cx + g.radius * math.cos(radians),
                g.cx + direction * (g.radius + g.gap / 2),
                text_edge - direction * g.gap / 3,
            ],
            [label["anchor_y"], label["y"], label["y"]],
            color=ink,
            linewidth=plot_settings.linewidths["small"],
            zorder=0,
        )


def _food_text_bounds(ax: mpl.axes.Axes, width: float, height: float) -> list[dict]:
    """Reject food text overflow and pairwise overlap in physical coordinates."""
    renderer = ax.figure.canvas.get_renderer()
    bounds = []
    for text in ax.texts:
        extent = text.get_window_extent(renderer)
        x0, y0 = ax.transData.inverted().transform((extent.x0, extent.y0))
        x1, y1 = ax.transData.inverted().transform((extent.x1, extent.y1))
        bounds.append({"text": text.get_text(), "bounds_mm": [float(x0), float(y0), float(x1), float(y1)]})
    for i, first in enumerate(bounds):
        x0, y0, x1, y1 = first["bounds_mm"]
        if x0 < -0.01 or y0 < -0.01 or x1 > width + 0.01 or y1 > height + 0.01:
            raise _FoodWheelFitError(f"food-wheel text exceeds tile: {first['text']!r}")
        for second in bounds[i + 1 :]:
            a0, b0, a1, b1 = second["bounds_mm"]
            if min(x1, a1) > max(x0, a0) + 0.01 and min(y1, b1) > max(y0, b0) + 0.01:
                raise _FoodWheelFitError(f"food-wheel text overlaps: {first['text']!r}, {second['text']!r}")
    return bounds


def _draw_food_wheel(  # noqa: PLR0913
    fig: mpl.figure.Figure,
    records: list[dict],
    *,
    group: str,
    left_mm: float,
    bottom_mm: float,
    width_mm: float,
    height_mm: float,
    label_pt: float,
    an_color: str,
    reference_color: str,
    page: tuple[int, int] | None = None,
    radius_scale: float = 1.0,
) -> tuple[mpl.axes.Axes, dict]:
    """Draw measured food labels, optionally reducing only the circular marks."""
    if width_mm <= 0 or height_mm <= 0 or label_pt <= 0:
        raise ValueError("food-wheel dimensions and label_pt must be positive")
    if not 0 < radius_scale <= 1:
        raise ValueError("food-wheel radius_scale must be in (0, 1]")
    fig_width, fig_height = fig.get_size_inches() * 25.4
    ax = fig.add_axes((left_mm / fig_width, bottom_mm / fig_height, width_mm / fig_width, height_mm / fig_height))
    ax.set(xlim=(0, width_mm), ylim=(0, height_mm))
    ax.set_axis_off()
    ax.set_gid(f"food-wheel-{group}")
    ax.set_axes_locator(
        AnchoredSizeLocator(
            (left_mm / 25.4, bottom_mm / 25.4),
            width_mm / 25.4,
            height_mm / 25.4,
            loc="lower left",
            borderpad=0,
            bbox_transform=fig.dpi_scale_trans,
        )
    )
    renderer = fig.canvas.get_renderer()
    mm_per_pixel = 25.4 / fig.dpi
    em = label_pt * 25.4 / 72
    pad, gap = 0.3 * em, 0.5 * em
    ink = to_hex(BaseColors.get("black"))
    style = {"fontsize": label_pt, "color": ink, "linespacing": 1.05}
    probe = ax.text(0, 0, "", **style)

    def measure(text: str) -> tuple[float, float]:
        probe.set_text(text)
        box = probe.get_window_extent(renderer)
        return box.width * mm_per_pixel, box.height * mm_per_pixel

    def wrap(text: str, available: float) -> str:
        return _wrap_food_label(text, available, measure)

    try:
        heading = f"{group.capitalize()} food-associated taxa"
        if page is not None:
            heading += f" · {page[0]}/{page[1]}"
        title = ax.text(
            width_mm / 2,
            height_mm - pad,
            wrap(heading, width_mm - 2 * pad),
            ha="center",
            va="top",
            weight="bold",
            **style,
        )
        title_height = title.get_window_extent(renderer).height * mm_per_pixel
        subtitle = ax.text(
            width_mm / 2,
            height_mm - pad - title_height - gap / 2,
            wrap("Peptides: R reference-only; AN any appended", width_mm - 2 * pad),
            ha="center",
            va="top",
            **style,
        )
        subtitle_height = subtitle.get_window_extent(renderer).height * mm_per_pixel
        footer = ax.text(
            width_mm / 2,
            pad,
            wrap("Equal food sectors; source share within each", width_mm - 2 * pad),
            ha="center",
            va="bottom",
            **style,
        )
        footer_height = footer.get_window_extent(renderer).height * mm_per_pixel
        low = pad + footer_height + gap
        high = height_mm - pad - title_height - subtitle_height - 1.5 * gap
        available_height = high - low
        radius = radius_scale * min(0.14 * width_mm, 0.34 * available_height)
        cx, cy = width_mm / 2, (high + low) / 2
        geometry = _WheelGeometry(width_mm, height_mm, pad, gap, em, radius, cx, cy, low, high)
        geometry._validate(len(records))
        labels, occupied_by_side = _food_wheel_labels(ax, records, geometry, style, wrap)
        if not records:
            ax.text(cx, cy, "No assigned peptides", ha="center", va="center", **style)
        _position_food_labels(labels, geometry)
        _food_wheel_sectors(ax, labels, geometry, reference_color, an_color)
        probe.remove()
        bounds = _food_text_bounds(ax, width_mm, height_mm)
        ink_bounds = [
            min(cx - radius, *(item["bounds_mm"][0] for item in bounds)),
            min(cy - radius, *(item["bounds_mm"][1] for item in bounds)),
            max(cx + radius, *(item["bounds_mm"][2] for item in bounds)),
            max(cy + radius, *(item["bounds_mm"][3] for item in bounds)),
        ]
        return ax, {
            "group": group,
            "tile_mm": [width_mm, height_mm],
            "label_pt": label_pt,
            "radius_mm": radius,
            "radius_scale": radius_scale,
            "minimum_height_mm": (
                2 * pad
                + title_height
                + subtitle_height
                + footer_height
                + 2.5 * gap
                + max(
                    max(2 * em, len(records) * em / (2 * math.pi)) / (0.34 * radius_scale), *occupied_by_side.values()
                )
                + plot_settings.linewidths["small"] * 25.4 / 72
            ),
            "display_rows": records,
            "text_bounds": bounds,
            "text_overlaps": [],
            "ink_bounds_mm": ink_bounds,
            "ink_extent_fraction": [
                (ink_bounds[2] - ink_bounds[0]) / width_mm,
                (ink_bounds[3] - ink_bounds[1]) / height_mm,
            ],
            "catalogue_peptides": sum(row["catalogue_peptides"] for row in records),
            "appended_peptides": sum(row["appended_peptides"] for row in records),
            "total_peptides": sum(row["total_peptides"] for row in records),
            "encoding": "Equal-angle food sectors; constant annular thickness; angular source fraction within each food. Sector size does not encode peptide abundance.",
            "source_partition": "R = catalogue-only (catalogue and not appended); AN = any appended, including shared-source peptides. Distinct normalized peptide assignments, not separate-search recovery or dietary intake.",
        }
    except _FoodWheelFitError:
        fig.delaxes(ax)
        raise


def add_food_wheels(  # noqa: PLR0913
    fig: mpl.figure.Figure,
    rows: pd.DataFrame,
    *,
    left_mm: float,
    bottom_mm: float,
    width_mm: float,
    height_mm: float,
    label_pt: float,
    an_color: str,
    reference_color: str,
) -> tuple[list[mpl.axes.Axes], dict]:
    """Add measured plant/animal wheels; preserve all supplied food membership.

    Each wheel uses equal food sectors, split by reference-only versus
    any-appended peptide fraction. Exact counts accompany each food label.
    This is neither
    abundance nor dietary intake. All text uses the caller's font family.

    If labels do not fit, pool the least-supported foods into an explicitly
    labelled ``Other catalogued ... (N taxa)`` sector. Metadata ``display_rows``
    contains its complete ``members`` list and both source totals. No supplied
    species is silently removed. Use :func:`food_wheel_figures` for unpooled
    companion panels. Returned text bounds are tile-local millimetres; all text
    is checked for overflow and pairwise overlap at the current renderer/DPI.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Target figure with the publication renderer and style already applied.
    rows : pandas.DataFrame
        Exact species, food names/groups and disjoint reference-only/AN counts.
    left_mm, bottom_mm, width_mm, height_mm : float
        Physical position and available footprint of the paired wheels.
    label_pt : float
        Text size selected from the shared plot settings.
    an_color, reference_color : str
        Shared AlphaNovo and reference assignment colours.

    Returns
    -------
    axes : list[matplotlib.axes.Axes]
        One axis per food group.
    metadata : dict
        Source totals, complete display membership and measured layout bounds.
    """
    records = _food_wheel_records(rows)
    gutter = label_pt * 25.4 / 72
    tile_width = (width_mm - gutter) / 2
    axes, metadata = [], {"groups": {}, "strip_mm": [width_mm, height_mm]}
    for index, group in enumerate(("plant", "animal")):
        selected = [row for row in records if row["food_group"] == group]
        for keep in range(len(selected), -1, -1):
            display = selected[:keep]
            if keep < len(selected):
                members = selected[keep:]
                display = [
                    *display,
                    {
                        "species_taxid": None,
                        "species": None,
                        "food_group": group,
                        "food_name": f"Other catalogued {group} foods ({len(members)} taxa)",
                        **{
                            key: sum(row[key] for row in members)
                            for key in ("catalogue_peptides", "appended_peptides", "total_peptides")
                        },
                        "members": members,
                    },
                ]
            try:
                ax, details = _draw_food_wheel(
                    fig,
                    display,
                    group=group,
                    left_mm=left_mm + index * (tile_width + gutter),
                    bottom_mm=bottom_mm,
                    width_mm=tile_width,
                    height_mm=height_mm,
                    label_pt=label_pt,
                    an_color=an_color,
                    reference_color=reference_color,
                )
            except _FoodWheelFitError:
                if keep:
                    continue
                for previous in axes:
                    fig.delaxes(previous)
                raise
            axes.append(ax)
            details["input_taxa"] = len(selected)
            metadata["groups"][group] = details
            break
    return axes, metadata


def _smallest_food_page(
    selected: list[dict],
    group: str,
    presets: list[tuple[float, float]],
    draw: Callable[..., tuple[mpl.figure.Figure, dict]],
    page: tuple[int, int] | None = None,
) -> tuple[mpl.figure.Figure, dict]:
    """Choose the smallest readable preset without discarding any page rows."""
    for size in presets:
        try:
            return draw(selected, group, size, page=page)
        except _FoodWheelFitError:
            continue
    raise _FoodWheelFitError("food labels exceed the largest companion preset")


def _food_wheel_pages(
    selected: list[dict],
    group: str,
    size: tuple[float, float],
    draw: Callable[..., tuple[mpl.figure.Figure, dict]],
) -> list[list[dict]]:
    """Paginate the complete ordered population; wrapping can make fit non-monotonic."""
    pages, start = [], 0
    while start < len(selected):
        for stop in range(len(selected), start, -1):
            try:
                probe_fig, _ = draw(selected[start:stop], group, size, page=(len(selected), len(selected)))
            except _FoodWheelFitError:
                continue
            probe_fig.clear()
            pages.append(selected[start:stop])
            start = stop
            break
        else:
            raise _FoodWheelFitError(f"a single {group} food label cannot fit the largest companion preset")
    return pages


def food_wheel_figures(
    rows: pd.DataFrame,
    *,
    label_pt: float,
    an_color: str,
    reference_color: str,
) -> list[tuple[str, mpl.figure.Figure, dict]]:
    """Return complete unpooled companion wheels as ``(name, figure, metadata)``.

    The smallest fitting shared width preset is selected, with height measured
    from the label rows. Every food has its own labelled sector and exact R/AN
    counts. If the largest page cannot fit all labels, deterministically paginate
    descending support/name/taxid order without truncation or aggregation.
    Names are ``plant_01`` etc.
    Metadata retains the full group's counts and taxon count on every page.
    The caller exports/closes the returned figures; no files are written here.

    Parameters
    ----------
    rows : pandas.DataFrame
        Exact species, food names/groups and disjoint reference-only/AN counts.
    label_pt : float
        Text size selected from the shared plot settings.
    an_color, reference_color : str
        Shared AlphaNovo and reference assignment colours.

    Returns
    -------
    list[tuple[str, matplotlib.figure.Figure, dict]]
        Named vector figures and layout/source metadata, including every input
        species exactly once across each group's pages.
    """
    records = _food_wheel_records(rows)
    presets = [
        (width, plot_settings.max_figure_height_mm)
        for width in sorted(set(plot_settings.preset_sizes.values()))
        if width >= plot_settings.preset_sizes["0.125"]
    ]
    output = []

    def draw(
        selected: list[dict], group: str, size: tuple[float, float], page: tuple[int, int] | None = None
    ) -> tuple[mpl.figure.Figure, dict]:
        width, height = size
        fig = mpl.figure.Figure(figsize=(width / 25.4, height / 25.4), dpi=plot_settings.resolution["dpi"])
        FigureCanvasAgg(fig)
        _, metadata = _draw_food_wheel(
            fig,
            selected,
            group=group,
            left_mm=0,
            bottom_mm=0,
            width_mm=width,
            height_mm=height,
            label_pt=label_pt,
            an_color=an_color,
            reference_color=reference_color,
            page=page,
        )
        compact_height = metadata["minimum_height_mm"]
        if compact_height > height:
            raise _FoodWheelFitError("measured food labels exceed the maximum page height")
        fig.clear()
        fig.set_size_inches(width / 25.4, compact_height / 25.4)
        _, metadata = _draw_food_wheel(
            fig,
            selected,
            group=group,
            left_mm=0,
            bottom_mm=0,
            width_mm=width,
            height_mm=compact_height,
            label_pt=label_pt,
            an_color=an_color,
            reference_color=reference_color,
            page=page,
        )
        return fig, metadata

    for group in ("plant", "animal"):
        selected = [row for row in records if row["food_group"] == group]
        group_totals = {
            "taxa": len(selected),
            **{
                key: sum(row[key] for row in selected)
                for key in ("catalogue_peptides", "appended_peptides", "total_peptides")
            },
        }
        try:
            fig, metadata = _smallest_food_page(selected, group, presets, draw)
        except _FoodWheelFitError:
            pages = _food_wheel_pages(selected, group, presets[-1], draw)
        else:
            metadata.update(group_totals=group_totals, page=1, pages=1)
            output.append((f"{group}_01", fig, metadata))
            continue
        for index, page_rows in enumerate(pages, 1):
            fig, metadata = _smallest_food_page(page_rows, group, presets, draw, page=(index, len(pages)))
            metadata.update(group_totals=group_totals, page=index, pages=len(pages))
            output.append((f"{group}_{index:02d}", fig, metadata))
    return output
