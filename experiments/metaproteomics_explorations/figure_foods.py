"""Explicit food associations and their species-resolved peptide support."""

import matplotlib as mpl
import matplotlib.axes
import matplotlib.figure
import pandas as pd
from matplotlib.colors import to_hex
from mpl_toolkits.axes_grid1.inset_locator import AnchoredSizeLocator

from alphanovo.utils.figures.colors import BaseColors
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
