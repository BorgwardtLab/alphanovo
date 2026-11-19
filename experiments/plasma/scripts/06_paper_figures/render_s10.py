"""Render Supplementary Figure S10 from the prepared plasma donor counts."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from matplotlib.axes import Axes
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, StrMethodFormatter
from matplotlib.transforms import blended_transform_factory
from omegaconf import OmegaConf
from PIL import Image

from alphanovo.utils.figures.colors import INK, LIGHT_GREY, MUTED, tint
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.layout import page_point, page_rect, page_size_pt, panel_letter, save_artwork, text_width
from alphanovo.utils.figures.plasma_palette import SEARCH_COLORS
from alphanovo.utils.figures.units import MM_PER_INCH

PEPTIDE_COUNT_LABELS = {
    "all_private_peptides": "All plasma-private peptides",
    "private_reference_or_shared_peptides": "Plasma-private peptides with a reference or shared search assignment",
    "private_peptides": "Private IG peptides",
    "private_unique_airr_peptides": "Private IG peptides matching only donor's repertoire",
    "inferred_private_peptides": "Plasma-private putative IG peptides",
    "public_peptides": "Public IG peptides",
    "private_airr_peptides": "Private IG matching own repertoire",
}

PANELS = (
    (
        "Public and private plasma peptides",
        {"public_peptides": "Public", "private_peptides": "Private"},
    ),
    (
        "Antibody support for private peptides",
        {
            "all_private_peptides": "All private",
            "private_reference_or_shared_peptides": "Of which reference/shared",
            "private_peptides": "BCR match or framework support",
            "inferred_private_peptides": "Framework support",
        },
    ),
    (
        "Repertoire matches for private peptides",
        {
            "private_airr_peptides": "Matches this donor",
            "private_unique_airr_peptides": "Matches only this donor",
        },
    ),
)

COUNT_MARKERS = {
    "public_peptides": "D",
    "private_peptides": "o",
    "all_private_peptides": "s",
    "inferred_private_peptides": "^",
    "private_airr_peptides": "P",
    "private_unique_airr_peptides": "v",
}


def main(
    config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml"), exists=True, dir_okay=False),
) -> None:
    """Render S10 beside its prepared donor count table."""
    directory = Path(OmegaConf.load(config_path).figure4.output_dir) / "supplementary"
    render(directory)


def render(directory: Path) -> None:
    """Draw the donor populations from ig_private_peptides.tsv and save the PDF and PNG."""
    stem = "ig_private_peptides"
    pdf = directory / f"{stem}.pdf"
    png = pdf.with_suffix(".png")
    manifest = directory / f"{stem}_manifest.json"
    for path in (pdf, png, manifest):
        if path.exists():
            raise typer.BadParameter(f"S10 output must not already exist: {path}")
    counts = pd.read_csv(directory / f"{stem}.tsv", sep="\t")
    figure = supplement_panel(counts)
    try:
        save_artwork(figure, pdf)
        _check_ink(png)
    finally:
        plt.close(figure)
    receipt = {
        "populations": PEPTIDE_COUNT_LABELS,
        "definition": (
            "Plasma-private peptides are detected in one donor and public peptides in at least two. "
            "The row below All private counts private peptides with reference or shared search assignments by donor. "
            "Panels a and c and the BCR match or framework support series in panel b require exclusive "
            "assignment to AlphaNovo entries. Each peptide must directly match a B-cell receptor sequence "
            "from any of the 18 donors or have a putative immunoglobulin assignment from framework matches. "
            "Framework support in panel b "
            "counts plasma-private peptides assigned to putative IG by framework matching. "
            "Matches only this donor requires a match to exactly one sequenced repertoire."
        ),
    }
    manifest.write_text(json.dumps(receipt, indent=2) + "\n")


def supplement_panel(counts: pd.DataFrame) -> plt.Figure:
    """Draw plasma sharing, antibody support and donor repertoire matches.

    Parameters
    ----------
    counts : pandas.DataFrame
        One row per donor with the plotted peptide counts and the reference/shared subset.

    Returns
    -------
    matplotlib.figure.Figure
        Three dot plots with donor-aligned count rows and independent linear axes.
    """
    values = _private_values(counts)
    values.index = values.index.str.removeprefix("Ind").astype(int)
    apply_panel_style()
    figure = plt.figure(figsize=(plot_settings.preset_sizes["0.75"] / MM_PER_INCH, 118 / MM_PER_INCH))
    width_pt, height_pt = page_size_pt(figure)
    padding = plot_settings.axes["title_pad"]
    key_size = plot_settings.font_sizes["medium"]
    row_height = key_size + padding
    key_left = padding + row_height
    key_width = max(text_width(label, key_size) for _, labels in PANELS for label in labels.values())
    plot_left = key_left + key_width + padding
    plot_width = width_pt - plot_left - padding
    letter_size = float(plot_settings.panel_label["size"])
    title_band = letter_size + 2 * padding
    panel_gap = 2 * padding
    strip_rows = [len(labels) for _, labels in PANELS]
    strip_rows[-1] += 1  # The shared donor axis is the last row.
    plot_space = (
        height_pt
        - 2 * padding
        - len(PANELS) * (title_band + padding)
        - sum(strip_rows) * row_height
        - (len(PANELS) - 1) * panel_gap
    )
    top = padding
    for letter, (title, labels), fraction, rows in zip("abc", PANELS, (0.25, 0.5, 0.25), strip_rows, strict=True):
        baseline = top + letter_size
        panel_letter(figure, padding, baseline, letter)
        figure.text(
            *page_point(figure, key_left, baseline),
            title,
            va="baseline",
            fontweight="bold",
            fontsize=plot_settings.axes["title_size"],
        )
        top += title_band
        plot_height = fraction * plot_space
        axis = figure.add_axes(page_rect(figure, plot_left, top, plot_width, plot_height))
        panel_counts = values[[column for column in labels if column in COUNT_MARKERS]]
        _set_count_axis(axis, panel_counts)
        axis.vlines(
            values.index,
            panel_counts.min(axis=1),
            panel_counts.max(axis=1),
            colors=MUTED,
            linewidths=plot_settings.linewidths["medium"],
            zorder=2,
        )
        if letter == "b":
            axis.set_ylabel("Distinct peptides per donor")
        top += plot_height + padding
        strip_height = rows * row_height
        strip = figure.add_axes(page_rect(figure, plot_left, top, plot_width, strip_height), sharex=axis)
        strip.set_ylim(rows - 0.5, -0.5)
        strip.set_axis_off()
        _draw_series_and_counts(axis, strip, values, labels, key_left)
        if letter == "c":
            _draw_donor_axis(strip, values.index, key_left, rows - 1)
        top += strip_height + panel_gap
    return figure


def _private_values(counts: pd.DataFrame) -> pd.DataFrame:
    donors = [f"Ind{index}" for index in range(1, 19)]
    if len(counts) != len(donors) or set(counts.plasma_donor) != set(donors):
        raise ValueError("Require exactly one count for every donor Ind1 through Ind18")
    if not counts.workflow.eq(counts.workflow.iloc[0]).all():
        raise ValueError("Plasma-peptide panels must contain exactly one workflow")
    values = counts.set_index("plasma_donor").loc[donors, list(PEPTIDE_COUNT_LABELS)]
    numbers = values.to_numpy(dtype=float)
    if not np.isfinite(numbers).all() or (numbers < 0).any() or (numbers != np.floor(numbers)).any():
        raise ValueError("Peptide counts must be finite nonnegative integers")
    if (values.private_airr_peptides > values.private_peptides).any():
        raise ValueError("Private peptides with own-donor AIRR support must be a subset of private peptides")
    if (values.private_unique_airr_peptides > values.private_airr_peptides).any():
        raise ValueError("Donor-private AIRR peptides must be a subset of private peptides with own-donor AIRR support")
    private_subsets = ["private_peptides", "inferred_private_peptides", "private_reference_or_shared_peptides"]
    if values[private_subsets].gt(values.all_private_peptides, axis=0).any().any():
        raise ValueError("Private peptide groups must be subsets of all plasma-private peptides")
    return values


def _set_count_axis(axis: Axes, values: pd.DataFrame) -> None:
    axis.set_xlim(values.index[0] - 0.5, values.index[-1] + 0.5)
    axis.set_ylim(0, max(10, values.to_numpy().max()) * 1.08)
    axis.set_xticks(values.index)
    axis.tick_params(axis="x", labelbottom=False, length=plot_settings.ticks["minor"]["size"])
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, steps=(1, 2, 2.5, 5, 10)))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.yaxis.set_minor_locator(AutoMinorLocator(2))
    axis.set_axisbelow(True)
    axis.grid(axis="y", which="major", color=LIGHT_GREY, linewidth=plot_settings.linewidths["small"])


def _draw_series_and_counts(
    axis: Axes, strip: Axes, values: pd.DataFrame, labels: dict[str, str], key_left: float
) -> None:
    figure = axis.get_figure()
    key_transform = blended_transform_factory(figure.transFigure, strip.transData)
    width, _ = page_size_pt(figure)
    marker_x = (key_left - 2 * plot_settings.axes["title_pad"]) / width
    strip.vlines(
        values.index[2:-1:3] + 0.5,
        -0.35,
        len(labels) - 0.65,
        colors=LIGHT_GREY,
        linewidth=plot_settings.linewidths["small"],
    )
    for row, (column, label) in enumerate(labels.items()):
        if column in COUNT_MARKERS:
            style = {
                "marker": COUNT_MARKERS[column],
                "color": tint(INK, 0.25) if column == "all_private_peptides" else SEARCH_COLORS["alphanovo"],
                "s": plot_settings.marker_areas["medium"],
                "linewidths": 0,
                "clip_on": False,
                "zorder": 3,
            }
            axis.scatter(values.index, values[column], **style)
            strip.scatter(marker_x, row, transform=key_transform, **style)
        strip.text(
            key_left / width,
            row,
            label,
            transform=key_transform,
            fontsize=plot_settings.font_sizes["medium"],
            va="center",
        )
        for donor, count in values[column].items():
            strip.text(
                donor, row, f"{count:,.0f}", ha="center", va="center", fontsize=plot_settings.font_sizes["small"]
            )


def _draw_donor_axis(strip: Axes, donors: pd.Index, key_left: float, row: int) -> None:
    figure = strip.get_figure()
    width, _ = page_size_pt(figure)
    style = {"fontsize": plot_settings.axes["tick_size"], "fontweight": "bold", "va": "center"}
    strip.text(
        key_left / width,
        row,
        "Plasma donor ID",
        transform=blended_transform_factory(figure.transFigure, strip.transData),
        **style,
    )
    for donor in donors:
        strip.text(donor, row, str(donor), ha="center", **style)


def _check_ink(path: Path) -> None:
    with Image.open(path) as rendered:
        pixels = np.asarray(rendered.convert("RGB"))
        rows, columns = np.nonzero(np.any(pixels < 245, axis=2))
        fill = [(columns.max() - columns.min() + 1) / rendered.width, (rows.max() - rows.min() + 1) / rendered.height]
    if min(fill) < 0.92:
        raise ValueError(f"Excess empty margin in {path}: {fill}")


if __name__ == "__main__":
    typer.run(main)
