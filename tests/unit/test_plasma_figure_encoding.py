"""Encoding invariants for the plasma personal-proteome composite.

These guard three properties that are invisible to a rendering test and regress silently: that one
colour never carries two meanings in the figure, that no two meanings are closer than the eye can
split at print size, and that a colour key is placed without consuming a panel letter.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels import figure4, panel_style
from experiments.plasma.panels.panel_style import (
    ALPHANOVO_COLOR,
    BCR_FRAMEWORK_COLOR,
    BCR_LOCUS_COLORS,
    CANONICAL_COLOR,
    CHANCE_COLOR,
    DARK_TRUNK_COLOR,
    GRID_COLOR,
    IG_PRIVATE_COLOR,
    IG_PUBLIC_COLOR,
    UNASSIGNED_COLOR,
)
from experiments.plasma.panels.plasma_composite import (
    BLOCKS,
    LEGEND_STEMS,
    PANEL_LETTERS,
    Placement,
    _millimetres_to_pixels,
    compose,
    lettered_figure,
)

# Every distinct meaning the composite encodes with colour, and the constant carrying it. Written
# out rather than derived so that giving two meanings the same hex fails here instead of shipping.
COMPOSITE_ENCODINGS: dict[str, str] = {
    "AlphaNovo-only": ALPHANOVO_COLOR,
    "reference-compatible": DARK_TRUNK_COLOR,
    "coding sequence": CANONICAL_COLOR,
    "unassigned by the search": UNASSIGNED_COLOR,
    "IG public": IG_PUBLIC_COLOR,
    "IG private": IG_PRIVATE_COLOR,
    "IGH": BCR_LOCUS_COLORS["IGH"],
    "IGK": BCR_LOCUS_COLORS["IGK"],
    "IGL": BCR_LOCUS_COLORS["IGL"],
    # One meaning, two places: the pseudo-reversed pool's bars in the substitution-distance plot
    # and the invented residues in the misread family. Both are what the evidence does not support,
    # which is why they may share a hue; see the constant's own comment.
    "unsupported by the evidence": CHANCE_COLOR,
}


def test_every_composite_meaning_has_its_own_colour() -> None:
    """No hex may carry two meanings: that is the ambiguity the palette was untangled to remove."""
    by_colour: dict[str, list[str]] = {}
    for meaning, colour in COMPOSITE_ENCODINGS.items():
        by_colour.setdefault(colour.lower(), []).append(meaning)
    shared = {colour: meanings for colour, meanings in by_colour.items() if len(meanings) > 1}
    assert not shared, f"one colour carries several meanings: {shared}"


# Separation is measured in CIE Lab dE76, because RGB distance does not predict it: #9aa7b1 and
# #91a5af are 24 apart across RGB and indistinguishable on paper.
#
# The pairs that forced the split: the IGH wine sat 15.6 dE from the pseudo-reversed null and the
# IG public teal 18.6 from the IGK green, and a reader reported each pair as one colour.
# Three floors, because one number was wrong in both directions. Hue-against-hue is the hard case
# and gets the big number. Neutral-against-neutral is separated by lightness, which the eye reads
# well: the coding-sequence slate and the pool grey sit 19 dE apart and nobody has confused them.
# Hue-against-neutral is separated by chroma itself, so it needs little: the AlphaNovo blue sits
# 23 dE from that same slate in panel a and reads instantly.
CHROMATIC_SEPARATION_MIN_DE = 45.0
MIXED_SEPARATION_MIN_DE = 20.0
NEUTRAL_SEPARATION_MIN_DE = 18.0
CHROME_SEPARATION_MIN_DE = 12.0
# Chroma above which a colour is a hue rather than a step on the neutral ramp.
CHROMATIC_MIN_C = 20.0
# Not data: the antibody track's framework backdrop and the gridlines. Both are behind data marks
# and neither appears in a legend, so they are checked against the data rather than each other.
COMPOSITE_CHROME: dict[str, str] = {
    "framework backdrop": BCR_FRAMEWORK_COLOR,
    "gridlines": GRID_COLOR,
}


def _lab(colour: str) -> tuple[float, float, float]:
    """Return the CIE Lab coordinates of an sRGB hex string under a D65 white point."""
    red, green, blue = (
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in to_rgb(colour)
    )
    x = (0.4124 * red + 0.3576 * green + 0.1805 * blue) / 0.95047
    y = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    z = (0.0193 * red + 0.1192 * green + 0.9505 * blue) / 1.08883
    fx, fy, fz = (value ** (1 / 3) if value > 0.008856 else 7.787 * value + 16 / 116 for value in (x, y, z))
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def _delta_e(first: str, second: str) -> float:
    """Return the CIE76 colour difference between two sRGB hex strings."""
    return float(np.linalg.norm(np.array(_lab(first)) - np.array(_lab(second))))


def test_lab_conversion_matches_known_values() -> None:
    """The floors are only meaningful if the metric is right, so pin it to published values."""
    assert _lab("#ffffff")[0] == pytest.approx(100.0, abs=0.05)
    assert _lab("#000000")[0] == pytest.approx(0.0, abs=0.05)
    assert _lab("#808080")[0] == pytest.approx(53.6, abs=0.2)
    assert _delta_e("#ffffff", "#ffffff") == pytest.approx(0.0)


def _chroma(colour: str) -> float:
    """Return the CIE Lab chroma of an sRGB hex string."""
    _, a_star, b_star = _lab(colour)
    return float(np.hypot(a_star, b_star))


def test_every_pair_of_composite_meanings_is_separable_by_eye() -> None:
    """Distinct hex is not enough: two fills a few dE apart are one colour on paper.

    A pair must meet the chromatic minimum as soon as either side is a hue, because that is the pair
    a reader has to distinguish without a lightness cue. Only a neutral-against-neutral pair may
    use the lower neutral minimum.
    """
    too_close = []
    for first, second in combinations(sorted(COMPOSITE_ENCODINGS), 2):
        one, two = COMPOSITE_ENCODINGS[first], COMPOSITE_ENCODINGS[second]
        hues = (_chroma(one) >= CHROMATIC_MIN_C) + (_chroma(two) >= CHROMATIC_MIN_C)
        minimum = (NEUTRAL_SEPARATION_MIN_DE, MIXED_SEPARATION_MIN_DE, CHROMATIC_SEPARATION_MIN_DE)[hues]
        gap = _delta_e(one, two)
        if gap < minimum:
            too_close.append((first, second, round(gap, 1), minimum))
    assert not too_close, f"pairs below their minimum (meaning, meaning, dE, minimum): {too_close}"


def test_chrome_never_reads_as_a_data_colour() -> None:
    """A backdrop or a gridline that lands on a data colour turns page furniture into a category."""
    too_close = [
        (chrome, meaning, round(_delta_e(chrome_colour, data_colour), 1))
        for chrome, chrome_colour in COMPOSITE_CHROME.items()
        for meaning, data_colour in COMPOSITE_ENCODINGS.items()
        if _delta_e(chrome_colour, data_colour) < CHROME_SEPARATION_MIN_DE
    ]
    assert not too_close, f"chrome under {CHROME_SEPARATION_MIN_DE} dE from data: {too_close}"


def test_blue_is_reserved_for_alphanovo() -> None:
    """AlphaNovo keeps blue, so no other palette constant may carry that hex.

    Scanned over the palette module rather than over ``COMPOSITE_ENCODINGS``, because inside that
    dict the claim is already implied by the one-hex-one-meaning test and so could never fail.
    """
    aliases = {"PAIRED_PREP_COLOR"}
    duplicates = [
        name
        for name, value in vars(panel_style).items()
        if name.isupper()
        and name != "ALPHANOVO_COLOR"
        and name not in aliases
        and isinstance(value, str)
        and value.lower() == ALPHANOVO_COLOR.lower()
    ]
    assert not duplicates, f"these also carry AlphaNovo's blue: {duplicates}"


# The three loci stack inside one bar, where two fills touch along an edge rather than sitting in
# separate panels, so they use a higher minimum than figure-wide comparisons.
STACKED_SEPARATION_MIN_DE = 40.0


def test_locus_colours_are_separable_from_each_other() -> None:
    """The three loci stack in one bar, so they need real distance, not merely different hex."""
    too_close = [
        (first, second, round(_delta_e(BCR_LOCUS_COLORS[first], BCR_LOCUS_COLORS[second]), 1))
        for first, second in combinations(sorted(BCR_LOCUS_COLORS), 2)
        if _delta_e(BCR_LOCUS_COLORS[first], BCR_LOCUS_COLORS[second]) < STACKED_SEPARATION_MIN_DE
    ]
    assert not too_close, f"stacked loci under {STACKED_SEPARATION_MIN_DE} dE apart: {too_close}"


def test_legend_strips_are_placed_but_never_lettered() -> None:
    """A key is not a panel: lettering one would renumber every panel after it."""
    assert LEGEND_STEMS, "the figure declares no legend strip"
    lettered = [stem for block in BLOCKS for column in block for stem in column if stem not in LEGEND_STEMS]
    assert list(PANEL_LETTERS) == lettered
    assert list(PANEL_LETTERS.values()) == [chr(ord("a") + index) for index in range(len(lettered))]


def test_legend_strip_hangs_off_the_left_edge_of_the_block_above() -> None:
    """The key sits under the column it explains rather than centred on the page."""
    wide = np.zeros((10, 400, 3), dtype=np.float32)
    narrow = np.zeros((4, 60, 3), dtype=np.float32)
    legend_stem = min(LEGEND_STEMS)
    _, placements = compose(
        [
            [[("plasma_search_yield", wide)], [("plasma_origin_strata_pie", wide)]],
            [[(legend_stem, narrow)]],
        ]
    )
    by_stem = {placement.stem: placement for placement in placements}
    assert by_stem[legend_stem].x == by_stem["plasma_search_yield"].x
    assert by_stem[legend_stem].letter == ""
    assert by_stem["plasma_search_yield"].letter == "a"


def test_a_column_stacks_its_panels_and_letters_them_downward() -> None:
    """The three-column block reads down one column before advancing to the next."""
    # Tiling the page exactly leaves no gutter, so this test sees stacking and nothing else. The
    # double column is an odd pixel count, hence the asymmetric split.
    page = _millimetres_to_pixels(plot_settings.preset_sizes["double"])
    tall = np.zeros((40, page - page // 2, 3), dtype=np.float32)
    short = np.zeros((20, page // 2, 3), dtype=np.float32)
    _, placements = compose([[[("top", short), ("bottom", short)], [("side", tall)]]])
    by_stem = {placement.stem: placement for placement in placements}

    assert by_stem["bottom"].y == by_stem["top"].y + short.shape[0]
    assert by_stem["side"].x == short.shape[1]
    assert by_stem["side"].y == by_stem["top"].y
    assert [by_stem[stem].letter for stem in ("top", "bottom", "side")] == ["a", "b", "c"]


def test_vector_cells_follow_the_raster_block_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(figure4.plasma_sample_panels, "load_search_yield", lambda _path: object())
    monkeypatch.setattr(figure4.plasma_origin_donut, "load_partial_origin_strata", lambda _path: object())
    monkeypatch.setattr(figure4.ig_panels, "load_private_pair_counts", lambda _path: object())
    monkeypatch.setattr(figure4.plasma_bcr_panels, "_load_imgt_coverage", lambda _results, _fasta: object())
    monkeypatch.setattr(figure4.vc_junction_mirror_panel, "load_junction_mirrors", lambda _path: object())

    blocks = figure4.blocks_for(Path("data"), Path("results"), Path("fasta"))
    stems = tuple(tuple(tuple(cell.stem for cell in column) for column in block) for block in blocks)

    assert stems == BLOCKS


def test_figure4_top_columns_have_equal_height_and_balanced_outer_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(figure4.plasma_sample_panels, "load_search_yield", lambda _path: object())
    monkeypatch.setattr(figure4.plasma_origin_donut, "load_partial_origin_strata", lambda _path: object())
    monkeypatch.setattr(figure4.ig_panels, "load_private_pair_counts", lambda _path: object())
    monkeypatch.setattr(figure4.plasma_bcr_panels, "_load_imgt_coverage", lambda _results, _fasta: object())
    monkeypatch.setattr(figure4.vc_junction_mirror_panel, "load_junction_mirrors", lambda _path: object())

    top = figure4.blocks_for(Path("data"), Path("results"), Path("fasta"))[0]
    legend_height_pt = figure4.millimetres_to_points(6.0)
    heights = [sum(figure4.cell_size_pt(cell, legend_height_pt)[1] for cell in column) for column in top]
    widths = [max(figure4.cell_size_pt(cell, legend_height_pt)[0] for cell in column) for column in top]
    row_height_pt = figure4.millimetres_to_points(plot_settings.preset_sizes["0.4"])

    assert heights == pytest.approx([row_height_pt] * len(top))
    assert widths[0] == pytest.approx(widths[-1])


def test_unpinned_titled_cell_reserves_its_title_inside_the_page() -> None:
    figure, _axes = figure4.create_figure(figsize=(2.0, 2.0))
    for axis in list(figure.axes):
        axis.remove()
    cell = figure4.Cell("panel", "0.25", "0.25", lambda _axis: [], pin=False)
    try:
        [(placed_cell, axis, rect)] = figure4.place_cells(figure, (((cell,),),), legend_height_pt=0.0)
        _page_width_pt, page_height_pt = figure4.page_size_pt(figure)
        axis_height_pt = axis.get_position().height * page_height_pt

        assert placed_cell is cell
        assert rect[3] - axis_height_pt == pytest.approx(figure4.PANEL_TOP_FLOOR_PT)
    finally:
        plt.close(figure)


def test_composite_letters_use_the_shared_panel_label_style() -> None:
    figure = lettered_figure(
        np.zeros((10, 10, 3), dtype=np.float32),
        [Placement(stem="panel", letter="a", x=0, y=0)],
    )
    try:
        label = figure.texts[0]
        assert label.get_fontsize() == plot_settings.panel_label["size"]
        assert label.get_fontweight() == plot_settings.panel_label["weight"]
        assert label.get_fontstyle() == plot_settings.panel_label["style"]
    finally:
        plt.close(figure)


def test_a_blocks_slack_becomes_gutters_not_a_ragged_right_edge() -> None:
    """A block ending short of the others is the first thing a reader sees; the gap goes between."""
    page = _millimetres_to_pixels(plot_settings.preset_sizes["double"])
    narrow = np.zeros((10, page // 4, 3), dtype=np.float32)
    full = np.zeros((10, page, 3), dtype=np.float32)
    _, placements = compose([[[("left", narrow)], [("right", narrow)]], [[("flush", full)]]])
    by_stem = {placement.stem: placement for placement in placements}
    gutter = page - 2 * narrow.shape[1]
    assert gutter > 0
    assert by_stem["right"].x == narrow.shape[1] + gutter
    # Both columns together reach the same right edge as the block that tiles the page exactly.
    assert by_stem["right"].x + narrow.shape[1] == by_stem["flush"].x + page


def test_a_block_wider_than_the_page_is_an_error_not_a_rescale() -> None:
    """Scaling here would change the printed point size of text baked in at 5-7 pt."""
    page = np.zeros((10, _millimetres_to_pixels(plot_settings.preset_sizes["double"]), 3), dtype=np.float32)

    with pytest.raises(ValueError, match=r"over the \d+ px canvas"):
        compose([[[("left", page)], [("right", page)]]])
