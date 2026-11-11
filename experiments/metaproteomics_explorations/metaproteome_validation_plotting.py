"""Draw the Figure 5 supplement from technical-injection recovery, pooled clustering and source attribution.

The panels are drawn first, then placed in three rows whose boxes fit the measured ticks, labels and titles,
as the main figure is. Panels in a row share their top and bottom edges, and the axes of each column share
their left edge. The sequence alignment is drawn in points and redrawn at every placement.
"""

from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from alphanovo.utils.figures import layout, spectra
from alphanovo.utils.figures.colors import BLUE, INK, ION_COLORS, MUTED
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.units import MM_PER_INCH, PT_PER_INCH
from experiments.metaproteomics_explorations import metaproteome_plotting as plotting

TEXT_PT = plot_settings.font_sizes["medium"]
LW = plot_settings.linewidths
PAIRED_BAR_HEIGHT = 0.38
WINDOW_MARGIN = 0.6
ALIGNMENT_LABELS = ("identified peptide", "UHGP-100 member", "UHGP-90 representative")
ATTRIBUTION_ASSIGNMENTS = (("All-hit LCA", MUTED), ("Human first", BLUE))
ATTRIBUTION_KEYS = {"All-hit LCA": "common ancestor of all matches", "Human first": "human if any match is human"}
ATTRIBUTION_GROUPS = (
    ("human", "human"),
    ("microbial", "bacteria and archaea"),
    ("plants", "plants"),
    ("fungi", "fungi"),
    ("viral", "viruses"),
    ("eukaryota", "other eukaryotes"),
    ("broad_lca", "several groups"),
    ("no_uniref_hit", "no UniRef100 match"),
    ("incomplete_evidence", "unresolved order or taxon"),
)
MAPPING_STATES = (("mapped", "match"), ("unmapped", "no match"), ("incomplete_search", "unresolved residue order"))
MAPPING_REFERENCES = "UHGP-90, human, cRAP or UniRef100"
POPULATION = "peptides in the expanded search"
CLUSTERING_STAGES = {
    "eligible": "Exact full-baseline absence (eligible)",
    "omission": "Verified omission (at least one)",
}
CLUSTERING_ROWS = (
    ("eligible", "not in searched references"),
    ("omission", "not in the UHGP-90\nrepresentative"),
)


def recovery_rows(table: pd.DataFrame) -> list[dict]:
    """Express each fold's same-sequence recovery as a share of all its candidates.

    Parameters
    ----------
    table : pandas.DataFrame
        Per-fold ``candidates`` and ``recovered`` counts.

    Returns
    -------
    list of dict
        Fold, candidate count and the recovered percentage of each fold's candidates, in fold order.
    """
    table = table.sort_values("fold")
    return [
        {"fold": row.fold, "candidates": int(row.candidates), "percent": 100 * row.recovered / row.candidates}
        for row in table.itertuples()
    ]


def clustering_values(table: pd.DataFrame) -> dict[str, int]:
    """Read the eligible and verified-omission peptide counts from the clustering population flow.

    Parameters
    ----------
    table : pandas.DataFrame
        Population flow with one row per ``stage`` and its ``peptides``.

    Returns
    -------
    dict of str to int
        Peptides in each of ``CLUSTERING_STAGES``.
    """
    peptides = table.set_index("stage")["peptides"]
    return {key: int(peptides[stage]) for key, stage in CLUSTERING_STAGES.items()}


def attribution_rows(source_counts: pd.DataFrame) -> list[dict]:
    """Count each source group under all-hit LCA and human-first assignment.

    Parameters
    ----------
    source_counts : pandas.DataFrame
        Long counts with ``assignment``, ``source_group`` and ``distinct_peptides``.
        Each assignment partitions the same complete AN+ peptide population.

    Returns
    -------
    list of dict
        One row per source group with a count per assignment.
    """
    source = source_counts.set_index(["assignment", "source_group"])["distinct_peptides"].reindex(
        pd.MultiIndex.from_product(
            ([name for name, _ in ATTRIBUTION_ASSIGNMENTS], [group for group, _ in ATTRIBUTION_GROUPS])
        ),
        fill_value=0,
    )
    return [
        {
            "category": group,
            "display": display,
            **{name: int(source.loc[name, group]) for name, _ in ATTRIBUTION_ASSIGNMENTS},
        }
        for group, display in ATTRIBUTION_GROUPS
    ]


def mapping_rows(mapping_counts: pd.DataFrame, definition: str) -> list[dict]:
    """Count mapped, unmapped and incompletely searched peptides under one reference definition.

    Parameters
    ----------
    mapping_counts : pandas.DataFrame
        Counts with ``definition``, ``state`` and ``distinct_peptides``.
    definition : str
        ``any_reference`` or ``uniref100``.

    Returns
    -------
    list of dict
        One row per mapping state.
    """
    mapping = mapping_counts.loc[mapping_counts.definition.eq(definition)].set_index("state")
    return [
        {"category": state, "display": label, "Peptides": int(mapping.loc[state, "distinct_peptides"])}
        for state, label in MAPPING_STATES
    ]


def example_peaks(example: dict) -> pd.DataFrame:
    """Normalize the example's measured peaks to the tallest one.

    Parameters
    ----------
    example : dict
        Selected example with ``peak_mz`` and ``peak_intensity``.

    Returns
    -------
    pandas.DataFrame
        ``mz`` and ``intensity`` of every measured peak.
    """
    peaks = pd.DataFrame({"mz": example["peak_mz"], "intensity": example["peak_intensity"]})
    return peaks.assign(intensity=peaks.intensity / peaks.intensity.max())


def example_fragments(example: dict) -> pd.DataFrame:
    """List the identified peptide's b and y fragments matched to measured peaks.

    Parameters
    ----------
    example : dict
        Selected example whose ``fragments`` record each annotated peak's ``observed_mz``.

    Returns
    -------
    pandas.DataFrame
        Series, number, charge, measured m/z and normalized intensity, keeping the most intense
        peak of a fragment matched to several.
    """
    peaks = example_peaks(example).set_index("mz").intensity
    fragments = pd.DataFrame(example["fragments"])[["series", "number", "charge", "observed_mz"]]
    fragments = fragments.rename(columns={"observed_mz": "mz"}).assign(
        intensity=lambda frame: peaks.loc[frame.mz].to_numpy()
    )
    return fragments.sort_values("intensity").drop_duplicates(["series", "number", "charge"], keep="last")


def differing_residues(alignment: dict, window: dict) -> tuple[str, str]:
    """Return the member and representative residues that a fragment spans where the two differ.

    Parameters
    ----------
    alignment : dict
        Member and representative spellings of the selected locus.
    window : dict
        Fragment ``series`` and ``number``.

    Returns
    -------
    tuple of (str, str)
        Member residues and representative residues, in sequence order.
    """
    member, representative = alignment["member_sequence"], alignment["representative_sequence"]
    number = int(window["number"])
    span = range(number) if window["series"] == "b" else range(len(member) - number, len(member))
    positions = [index for index in span if member[index] != representative[index]]
    if not positions:
        raise ValueError("The distinguishing fragment spans no residue where member and representative differ")
    return "".join(member[index] for index in positions), "".join(representative[index] for index in positions)


def _draw_recovery(ax: Axes, rows: list[dict]) -> None:
    """Bar the share of each fold's candidates whose sequence the held-out search reports."""
    positions = np.arange(len(rows))[::-1]
    bars = ax.barh(positions, [row["percent"] for row in rows], height=plotting.BAR_HEIGHT, color=BLUE)
    labels = [f"{row['percent']:.1f}% of {row['candidates']:,}" for row in rows]
    ax.bar_label(bars, labels=labels, padding=layout.BAR_LABEL_PAD_PT)
    ax.set_yticks(positions, [f"fold {row['fold']}" for row in rows])
    ax.set(
        xlim=(0, 100),
        ylim=(-0.5, len(rows) - 0.5),
        xticks=[0, 50, 100],
        xlabel="% of candidates from discovery injections",
    )
    ax.set_title("candidates recovered in held-out injections")


def _alignment_grid() -> tuple[float, float]:
    """Width of the label column and pitch of one residue in the sequence alignment, in points."""
    start = max(layout.text_width(label, TEXT_PT) for label in ALIGNMENT_LABELS) + TEXT_PT
    return start, 1.2 * layout.text_width("W", TEXT_PT)


def _draw_alignment(ax: Axes, width: float, height: float, spellings: tuple[str, str, str]) -> None:
    """Align the identified peptide with its UHGP-100 member and UHGP-90 representative, in points with y down.

    Rows sit at the centres of three equal bands, where a three-bar chart of the same height puts its bars.
    """
    ax.clear()
    ax.set_axis_off()
    ax.set(xlim=(0, width), ylim=(height, 0))
    start, cell = _alignment_grid()
    _, member, representative = spellings
    left = (width - start - len(member) * cell) / 2
    pitch = height / len(ALIGNMENT_LABELS)
    for row, (label, sequence) in enumerate(zip(ALIGNMENT_LABELS, spellings, strict=True)):
        y = (row + 0.5) * pitch
        ax.text(left, y, label, va="center")
        for column, residue in enumerate(sequence):
            differs = member[column] != representative[column]
            ax.text(
                left + start + (column + 0.5) * cell,
                y,
                residue,
                ha="center",
                va="center",
                color=BLUE if differs else INK,
                weight="bold" if differs else "normal",
            )
    ax.set_title("example omitted by UHGP-90 clustering")


def _window_labels(window: dict, residues: tuple[str, str]) -> tuple[str, str]:
    """Labels of the observed fragment and of the position the representative's residues would give it."""
    name = spectra.ion_label(window["series"], int(window["number"]), int(window["charge"]))
    member, representative = residues
    return f"{name} ({member})\nobserved", f"{name} ({representative})\nexpected"


def _window_width_pt(window: dict, residues: tuple[str, str]) -> float:
    """Width at which the two window labels sit a legend gap apart and inside the axes.

    The two fragments lie a third of the window's margins apart, so the widest label plus one gap
    between their centres keeps neighbouring labels and the outer edges clear.
    """
    widest = max(
        layout.text_width(line, spectra.FRAGMENT_LABEL_SIZE)
        for label in _window_labels(window, residues)
        for line in label.splitlines()
    )
    return (1 + 2 * WINDOW_MARGIN) * (widest + layout.LEGEND_GAP_PT)


def _draw_window(ax: Axes, peaks: pd.DataFrame, window: dict, residues: tuple[str, str]) -> None:
    """Show the measured fragment beside the position the representative's residues would move it to.

    Intensities are scaled to the measured fragment, so the window has no intensity axis.
    """
    series = window["series"]
    observed, alternative = window["observed_mz"], window["representative_mz"]
    low, high = sorted((observed, alternative))
    margin = WINDOW_MARGIN * (high - low)
    inside = peaks.loc[peaks.mz.between(low - margin, high + margin)]
    scale = float(peaks.loc[peaks.mz.eq(observed), "intensity"].max())
    ax.vlines(inside.mz, 0, inside.intensity / scale, colors=MUTED, linewidth=LW["small"])
    ax.vlines(observed, 0, 1, colors=ION_COLORS[series], linewidth=LW["large"])
    ax.vlines(alternative, 0, 1, colors=INK, linestyles="dashed", linewidth=LW["medium"])
    observed_label, expected_label = _window_labels(window, residues)
    for x, text, color in ((observed, observed_label, ION_COLORS[series]), (alternative, expected_label, INK)):
        ax.annotate(
            text,
            (x, 1),
            xytext=(0, 1.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=color,
            fontsize=spectra.FRAGMENT_LABEL_SIZE,
        )
    ax.set_xlim(low - margin, high + margin)
    ax.xaxis.set_major_locator(MaxNLocator(2, integer=True))
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("m/z")


def _draw_omissions(ax: Axes, values: dict) -> None:
    """Bar the nested AlphaNovo peptide sets found in UHGP-100, labelled with shares of the first."""
    eligible = values["eligible"]
    positions = np.arange(len(CLUSTERING_ROWS))[::-1]
    counts = [values[key] for key, _ in CLUSTERING_ROWS]
    bars = ax.barh(positions, counts, height=plotting.BAR_HEIGHT, color=BLUE)
    labels = [f"{counts[0]:,}", *(f"{count:,} ({100 * count / eligible:.1f}%)" for count in counts[1:])]
    ax.bar_label(bars, labels=labels, padding=layout.BAR_LABEL_PAD_PT)
    ax.set_yticks(positions, [label for _, label in CLUSTERING_ROWS])
    ax.set(ylim=(-0.5, len(CLUSTERING_ROWS) - 0.5), xlabel=f"peptides (% of {eligible:,})")
    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title("AlphaNovo peptides found in UHGP-100")


def _share(count: int, denominator: int) -> str:
    percent = 100 * count / denominator
    return f"{percent:.1f}%" if percent == 0 or percent >= 0.1 else f"{percent:.2g}%"


def _draw_census(ax: Axes, rows: list[dict], series: tuple[tuple[str, str], ...], denominator: int, title: str) -> None:
    """Bar each category's distinct peptides per series, labelled with counts and shares of the population."""
    positions = np.arange(len(rows))[::-1]
    height = plotting.BAR_HEIGHT if len(series) == 1 else PAIRED_BAR_HEIGHT
    for index, (name, color) in enumerate(series):
        offset = ((len(series) - 1) / 2 - index) * height * 1.1
        values = [row[name] for row in rows]
        bars = ax.barh(positions + offset, values, height=height, color=color)
        labels = [f"{value:,} ({_share(value, denominator)})" for value in values]
        ax.bar_label(bars, labels=labels, padding=layout.BAR_LABEL_PAD_PT)
    ax.set_yticks(positions, [row["display"] for row in rows])
    ax.set(ylim=(-0.5, len(rows) - 0.5), xlabel=f"{POPULATION} (% of {denominator:,})")
    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title(title)


def _layout(
    fig: plt.Figure, axes: dict[str, Axes], settings: dict, row_counts: tuple[int, int], window: float
) -> tuple[dict[str, tuple[float, float, float, float]], dict[str, float]]:
    """Boxes of every axes and the left edge of each panel letter, in page points.

    The rows hold candidate recovery and reference matches, the example alignment and the UHGP-100
    omissions, then the example spectrum with its fragment window and the taxonomic sources. The left
    column holds the recovery, the alignment and the spectrum; the alignment spans the column's ticks.
    The first two rows hold their most numerous bar or text rows at the padded-label bar pitch, and the
    third row takes the rest of the page.
    """
    page_w, page_h = layout.page_size_pt(fig)
    dec = {name: layout.decorations_pt(ax) for name, ax in axes.items()}
    left_dec, top_dec, right_dec, bottom_dec = ({name: values[i] for name, values in dec.items()} for i in range(4))
    lead = layout.letter_lead(fig)

    def most(values: dict, names: str) -> float:
        return max(values[name] for name in names.split())

    right_names = "mapping clustering attribution"
    (left_ink, left_box, left_width), (right_ink, right_box, right_width) = layout.columns(
        page_w,
        settings["column_gap_pt"],
        [
            (most(left_dec, "recovery spectrum"), most(right_dec, "recovery window"), None, settings["widths"]["left"]),
            (most(left_dec, right_names), most(right_dec, right_names), None, settings["widths"]["right"]),
        ],
    )
    rows = ("recovery mapping", "alignment clustering", "spectrum window attribution")
    pitch = plotting.labelled_bar_pitch_pt(fig)
    tops, bottoms, cursor = [], [], 0.0
    for index, names in enumerate(rows):
        top = cursor + (layout.ROW_GAP_PT if index else 0.0) + lead + most(top_dec, names)
        bottom = top + row_counts[index] * pitch if index < len(rows) - 1 else page_h - most(bottom_dec, names)
        tops.append(top)
        bottoms.append(bottom)
        cursor = bottom + most(bottom_dec, names)
    heights = [bottom - top for top, bottom in zip(tops, bottoms, strict=True)]
    spectrum_width = left_width - window - left_dec["window"] - settings["window_gap_pt"] - right_dec["spectrum"]
    boxes = {
        "recovery": (left_box, tops[0], left_width, heights[0]),
        "mapping": (right_box, tops[0], right_width, heights[0]),
        "alignment": (left_ink, tops[1], left_box + left_width - left_ink, heights[1]),
        "clustering": (right_box, tops[1], right_width, heights[1]),
        "spectrum": (left_box, tops[2], spectrum_width, heights[2]),
        "window": (left_box + left_width - window, tops[2], window, heights[2]),
        "attribution": (right_box, tops[2], right_width, heights[2]),
    }
    if min(*heights, spectrum_width, left_width, right_width) <= 0:
        raise ValueError(f"The Figure 5 supplement does not fit its page: rows {heights}, spectrum {spectrum_width}")
    return boxes, dict(zip("abcdef", (left_ink, right_ink) * 3, strict=True))


def render(  # noqa: PLR0913
    output: Path,
    recovery: list[dict],
    example: dict,
    alignment: dict,
    clustering: dict,
    attribution: list[dict],
    mapping: list[dict],
    denominator: int,
    settings: dict,
) -> None:
    """Draw every supplementary panel, fit the rows to the measured decorations and save the lettered figure.

    Parameters
    ----------
    output : Path
        Directory receiving ``figure5_supplementary.pdf`` and its 300 dpi PNG preview.
    recovery : list of dict
        Rows from :func:`recovery_rows`.
    example : dict
        Selected pooled example with its measured peaks, annotated fragments and window fragment.
    alignment : dict
        Accepted, member and representative spellings of the selected locus.
    clustering : dict
        Tiers from :func:`clustering_values`.
    attribution, mapping : list of dict
        Rows from :func:`attribution_rows` and :func:`mapping_rows`.
    denominator : int
        Distinct I/L-normalized AN+ peptides, the population of both census panels.
    settings : dict
        Page size, gaps, column weights, fragment label offsets and letter rows.
    """
    fig = plt.figure(figsize=np.array(settings["size_mm"]) / MM_PER_INCH, dpi=plot_settings.export["dpi"])
    page_w, page_h = layout.page_size_pt(fig)
    names = ("recovery", "mapping", "alignment", "clustering", "spectrum", "window", "attribution")
    axes = {name: fig.add_axes(layout.page_rect(fig, 0, 0, page_w / 2, page_h / 2)) for name in names}
    _draw_recovery(axes["recovery"], recovery)
    peaks, window = example_peaks(example), example["window"]
    coverage = spectra.draw_spectrum(
        axes["spectrum"],
        peaks,
        example_fragments(example),
        example["source_sequence"],
        settings["fragment_label_offsets_pt"],
    )
    axes["spectrum"].set_title(f"measured spectrum of {example['source_sequence']}")
    _draw_window(axes["window"], peaks, window, differing_residues(alignment, window))
    _draw_omissions(axes["clustering"], clustering)
    _draw_census(axes["mapping"], mapping, (("Peptides", BLUE),), denominator, f"match to {MAPPING_REFERENCES}")
    _draw_census(axes["attribution"], attribution, ATTRIBUTION_ASSIGNMENTS, denominator, "taxonomic source")
    attribution_key = plotting.key(
        axes["attribution"], [(ATTRIBUTION_KEYS[name], color) for name, color in ATTRIBUTION_ASSIGNMENTS], ncols=1
    )
    spellings = (alignment["accepted_sequence"], alignment["member_sequence"], alignment["representative_sequence"])
    _draw_alignment(axes["alignment"], page_w / 2, page_h / 2, spellings)
    row_counts = (max(len(recovery), len(mapping)), max(len(spellings), len(CLUSTERING_ROWS)))
    window_width = _window_width_pt(window, differing_residues(alignment, window))

    def place() -> list[float]:
        boxes, _ = _layout(fig, axes, settings, row_counts, window_width)
        for name, ax in axes.items():
            ax.set_position(layout.page_rect(fig, *boxes[name]))
        _draw_alignment(axes["alignment"], *boxes["alignment"][2:], spellings)
        spectra.fit_spectrum_headroom(axes["spectrum"], coverage)
        spectra.fit_spectrum_headroom(axes["window"])
        plotting.reserve_key(axes["attribution"], attribution_key, len(attribution))
        for name in ("mapping", "clustering", "attribution"):
            layout.fit_bar_labels(axes[name])
        return [value for box in boxes.values() for value in box]

    layout.settle_layout(fig, place)
    _, letters = _layout(fig, axes, settings, row_counts, window_width)
    start, cell = _alignment_grid()
    if start + len(alignment["member_sequence"]) * cell > axes["alignment"].bbox.width * PT_PER_INCH / fig.dpi:
        raise ValueError("The Figure 5 supplement alignment does not fit its column")
    for row, reference in settings["letter_rows"]:
        baseline = layout.title_baseline_pt(axes[reference])
        for letter in row:
            layout.panel_letter(fig, letters[letter], baseline, letter)
    layout.save_artwork(fig, output / "figure5_supplementary.pdf")
    plt.close(fig)


def alignment_record(example: dict, pair: SimpleNamespace, locus: SimpleNamespace) -> dict[str, str]:
    """Cut the selected locus from the member and representative alignment.

    Parameters
    ----------
    example : dict
        Selected example with its accepted ``source_sequence``.
    pair : SimpleNamespace
        Member and representative alignment of the selected pair.
    locus : SimpleNamespace
        Alignment coordinates of the selected locus.

    Returns
    -------
    dict of str to str
        Accepted, member and representative spellings of the locus.
    """
    start, end = int(locus.alignment_start0), int(locus.alignment_end0)
    return {
        "accepted_sequence": example["source_sequence"],
        "member_sequence": pair.member_alignment[start:end],
        "representative_sequence": pair.representative_alignment[start:end],
    }
