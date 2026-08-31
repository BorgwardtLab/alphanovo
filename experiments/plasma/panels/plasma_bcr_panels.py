"""Re-render the Plasma BCR-V analyses as standalone Nature panels.

The scientific tables come from the canonical DIA-confirmed, mass-equivalent Plasma BCR
run. ``plasma_bcr_panels`` renders five unlettered data panels with inline encoding keys.
The score >= 0.90 and minimum nine-resolved-residue definition of that run are preserved; no
peptide is reclassified here.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import batched
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import stylize
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.fasta_match import MATCH_LAYERS, anchored_positions, matched_span
from experiments.plasma.panels.figure import create_figure, set_panel_title
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    BCR_CATEGORY_COLORS as CATEGORY_COLORS,
)
from experiments.plasma.panels.panel_style import (
    BCR_LOCUS_COLORS as LOCUS_COLORS,
)
from experiments.plasma.panels.panel_style import (
    BCR_OVERLAP_COLOR as OVERLAP_COLOR,
)
from experiments.plasma.panels.panel_style import (
    BCR_OVERLAP_PEPTIDE_COLORS as OVERLAP_PEPTIDE_COLORS,
)
from experiments.plasma.panels.panel_style import (
    BCR_PEPTIDE_COLOR as PEPTIDE_COLOR,
)
from experiments.plasma.panels.panel_style import (
    BCR_PEPTIDE_FACE_COLOR,
    DEFAULT_OUT_DIR,
    GRID_COLOR,
    MUTED_TEXT_COLOR,
    TEXT_COLOR,
    TICK_LABEL_SIZE,
    TITLE_SIZE,
    X_LABEL_SIZE,
    Y_LABEL_SIZE,
)
from experiments.plasma.panels.panel_style import (
    BCR_REGION_COLORS as REGION_COLORS,
)
from experiments.plasma.panels.plasma_panel_data import DEFAULT_BCR_IG_FASTA_DIR, DEFAULT_BCR_RESULTS_DIR
from experiments.plasma.plasma_config import DONOR_INDICES, MIN_RESOLVED_RESIDUES

mpl.use("Agg")

app = typer.Typer(add_completion=False)

LOCI = ("IGH", "IGK", "IGL")
REGIONS = ("framework", "cdr1", "cdr2", "cdr3", "uncertain")
AIRR_REGIONS = ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")
CATEGORIES = ("canonical_ig_constant", "canonical_ig_variable")
MIN_SCORE = 0.90
TRACK_MATCHES_MAX = 1_024
OVERLAP_PATTERNS_MAX = 4
PANEL_FORMATS = ("pdf", "png", "svg")
IMGT_STRATA_PATH = Path("05_place_regions/peptide_regions.tsv")
REPERTOIRE_MATCHES_PATH = Path("04_match_repertoires/peptide_matches.tsv")
VC_JUNCTION_PATH = Path("23_vc_junction/junction_peptides.tsv")

# IMGT unique numbering for the V-DOMAIN gives every antibody chain one shared 128-position
# frame, which is the only way to place IGH, IGK and IGL peptides on a single axis.
IMGT_POSITIONS = 128
IMGT_REGION_WINDOWS: tuple[tuple[str, str, int, int], ...] = (
    ("fwr1", "FR1", 1, 26),
    ("cdr1", "CDR1", 27, 38),
    ("fwr2", "FR2", 39, 55),
    ("cdr2", "CDR2", 56, 65),
    ("fwr3", "FR3", 66, 104),
    ("cdr3", "CDR3", 105, 117),
    ("fwr4", "FR4", 118, 128),
)
# FR1-FR3 are encoded by V and FR4 by J. The region strip itself names CDR3; the panel header
# explains that its rearrangement is V-D-J in heavy chains and V-J in light chains. Keeping D out
# of the shared brackets avoids implying that IGK or IGL has a D gene segment.
IMGT_SEGMENT_BRACKETS: tuple[tuple[str, int, int], ...] = (
    ("V", 1, 104),
    ("J", 118, 128),
)
STRIP_BOTTOM = 0.80
STRIP_TOP = 0.88
BRACKET_Y = 0.925

REGION_LABELS = {
    "framework": "FWR",
    "cdr1": "CDR1",
    "cdr2": "CDR2",
    "cdr3": "CDR3",
    "uncertain": "Uncertain",
}
CATEGORY_LABELS = {"canonical_ig_constant": "Ig constant", "canonical_ig_variable": "Ig variable"}

FONT_SMALL = plot_settings.font_sizes["small"]
FONT_MEDIUM = plot_settings.font_sizes["medium"]
LINE_SMALL = plot_settings.linewidths["small"]
LINE_LARGE = plot_settings.linewidths["large"]


@dataclass(frozen=True)
class _TrackExample:
    individual: int
    peptide: str
    expected_region: str


@dataclass(frozen=True)
class _Track:
    individual: int
    peptide: str
    expected_region: str
    locus: str
    v_call: str
    sequence: str
    spans: tuple[tuple[int, int, str], ...]
    peptide_start: int
    peptide_end: int


@dataclass(frozen=True)
class _PeptideSpan:
    peptide: str
    start: int
    end: int


@dataclass(frozen=True)
class _OverlapTrack:
    individual: int
    sequence_id: str
    locus: str
    v_call: str
    sequence: str
    spans: tuple[tuple[int, int, str], ...]
    peptides: tuple[_PeptideSpan, ...]
    supporting_reads: int = 1


# One example per donor, each an unambiguous single-region call (consensus fraction 1.0) in the
# population these panels render. Tracks are selected by exact peptide string, so an example does
# not survive a change of population: Ind8/AGQSPVLVIHR was the CDR2 example until the
# joint-bidirectional population stopped retaining it, and Ind11/GDATEYADSVEGR replaces it as the
# CDR2 call with the most scored records behind it.
TRACK_EXAMPLES = (
    _TrackExample(14, "NYYFAWYQQK", "cdr1"),
    _TrackExample(11, "GDATEYADSVEGR", "cdr2"),
    _TrackExample(5, "DRPGTEVVPAAK", "cdr3"),
)
AIRR_COLUMNS = (
    "sequence_id",
    "locus",
    "v_call",
    "sequence_alignment_aa",
    *(f"{region}_aa" for region in AIRR_REGIONS),
)


def _validate_donors(table: pd.DataFrame, source: Path, *, require_all: bool) -> None:
    """Reject donors the cohort does not have, and optionally demand every donor be present.

    Absence is only an error where a table is a per-donor census. In a retained-peptide table it is
    a measurement: a donor whose peptides fall below the minimum resolved residues, or whose only
    matches are shared, contributes no row and is drawn as zero.
    """
    donors = set(table["individual"].astype(int))
    unexpected = donors - set(DONOR_INDICES)
    if unexpected:
        raise ValueError(f"{source} contains unexpected donors: {sorted(unexpected)}")
    if require_all and donors != set(DONOR_INDICES):
        missing = sorted(set(DONOR_INDICES) - donors)
        raise ValueError(f"{source} lacks donors: {missing}")


def _load_cdr_counts(results_dir: Path) -> pd.DataFrame:
    """Load consensus FR/CDR counts by antibody locus."""
    path = results_dir / IMGT_STRATA_PATH
    table = pd.read_csv(path, sep="\t", usecols=["individual", "peptide", "locus", "consensus_region"])
    if table.empty:
        raise ValueError(f"{path} is empty")
    _validate_donors(table, path, require_all=False)
    if table.duplicated(["individual", "peptide"]).any():
        raise ValueError(f"{path} repeats donor-peptide rows")
    unexpected_loci = set(table["locus"]) - set(LOCI)
    unexpected_regions = set(table["consensus_region"]) - set(REGIONS)
    if unexpected_loci:
        raise ValueError(f"{path} contains unexpected loci: {sorted(unexpected_loci)}")
    if unexpected_regions:
        raise ValueError(f"{path} contains unexpected consensus regions: {sorted(unexpected_regions)}")
    counts = pd.crosstab(table["locus"], table["consensus_region"])
    counts = counts.reindex(index=LOCI, columns=REGIONS, fill_value=0)
    if int(counts.to_numpy().sum()) != len(table):
        raise ValueError(f"{path} consensus counts do not partition its rows")
    return counts


def _load_retained_counts(results_dir: Path) -> pd.DataFrame:
    """Load I/L-collapsed retained peptide counts by donor and locus."""
    path = results_dir / "donor_specific_peptides.tsv"
    table = pd.read_csv(path, sep="\t", usecols=["individual", "peptide", "locus"])
    if table.empty:
        raise ValueError(f"{path} is empty")
    _validate_donors(table, path, require_all=False)
    unexpected_loci = set(table["locus"]) - set(LOCI)
    if unexpected_loci:
        raise ValueError(f"{path} contains unexpected loci: {sorted(unexpected_loci)}")
    table["peptide_il"] = table["peptide"].map(normalize_peptide_sequence)
    counts = table.pivot_table(
        index="individual",
        columns="locus",
        values="peptide_il",
        aggfunc="nunique",
        fill_value=0,
    )
    counts = counts.reindex(index=DONOR_INDICES, columns=LOCI, fill_value=0)
    counts["total"] = counts.loc[:, LOCI].sum(axis=1)
    # A donor with no retained peptide is a result. The minimum resolved residues can leave a donor
    # with no donor-specific peptide.
    return counts


def _sharing_rows(category: str, pairs: pd.DataFrame) -> list[dict[str, float | int | str]]:
    donor_counts = pairs.groupby("peptide")["individual"].nunique()
    histogram = donor_counts.value_counts().reindex(DONOR_INDICES, fill_value=0).astype(int)
    unique_peptides = len(donor_counts)
    median_donors = float(donor_counts.median())
    if int(histogram.sum()) != unique_peptides:
        raise ValueError(f"sharing histogram for {category} does not partition its peptides")
    return [
        {
            "category": category,
            "n_donors": n_donors,
            "n_peptides": int(histogram.loc[n_donors]),
            "unique_peptides": unique_peptides,
            "median_donors": median_donors,
        }
        for n_donors in DONOR_INDICES
    ]


def _load_ig_sharing(results_dir: Path) -> pd.DataFrame:
    """Load cross-donor Ig sharing after the shared scientific filters."""
    path = results_dir / "peptides_classified.parquet"
    filters = [("score", ">=", MIN_SCORE), ("category", "in", CATEGORIES)]
    table = pd.read_parquet(
        path,
        columns=["individual", "peptide", "score", "category", "sequence_with_bags"],
        filters=filters,
    )
    resolved = [
        anchored_positions(peptide, None if pd.isna(pattern) else str(pattern))
        for peptide, pattern in zip(table["peptide"], table["sequence_with_bags"], strict=True)
    ]
    table = table.loc[np.asarray(resolved) >= MIN_RESOLVED_RESIDUES]
    if table.empty:
        raise ValueError(f"{path} has no Ig rows at the score and minimum resolved residues")
    _validate_donors(table, path, require_all=False)
    missing_categories = set(CATEGORIES) - set(table["category"])
    if missing_categories:
        raise ValueError(f"{path} lacks categories: {sorted(missing_categories)}")
    rows: list[dict[str, float | int | str]] = []
    for category in CATEGORIES:
        pairs = table.loc[table["category"] == category, ["individual", "peptide"]].drop_duplicates()
        rows.extend(_sharing_rows(category, pairs))
    return pd.DataFrame(rows)


def _region_spans(record: Mapping[str, object], collapsed_sequence: str) -> tuple[tuple[int, int, str], ...]:
    spans: list[tuple[int, int, str]] = []
    offset = 0
    for region in AIRR_REGIONS:
        region_sequence = record.get(f"{region}_aa")
        if not isinstance(region_sequence, str) or not region_sequence:
            continue
        normalized_region = normalize_peptide_sequence(region_sequence)
        start = collapsed_sequence.find(normalized_region, offset)
        if start < 0:
            continue
        end = start + len(normalized_region)
        spans.append((start, end, region))
        offset = end
    return tuple(spans)


def _framed_regions(record: Mapping[str, object], read: str) -> tuple[tuple[int, int, str], ...]:
    """Return the read's annotated regions when they carry a frame, and nothing when they do not.

    Placement stretches each region onto its IMGT window, which only says where a residue sits if
    the region's extent was observed. Three conditions make it observed: the annotated regions run
    consecutively in V-DOMAIN order, they tile the stretch of read they cover, and there are at
    least two of them. The last matters in practice because a read annotated as one region and
    nothing else is unbounded at both ends. Stretching it onto that region's window would invent a
    frame for a read that starts past the V gene.
    """
    spans = _region_spans(record, read)
    if len(spans) < 2:
        return ()
    first = AIRR_REGIONS.index(spans[0][2])
    named = tuple(region for _start, _end, region in spans)
    if named != AIRR_REGIONS[first : first + len(spans)]:
        return ()
    tiled = all(spans[index][1] == spans[index + 1][0] for index in range(len(spans) - 1))
    if not tiled:
        return ()
    return spans


def _imgt_positions(record: Mapping[str, object], spelling: str, layer: str) -> tuple[int, ...]:
    """Place the matched repertoire spelling on the read's IMGT V-DOMAIN frame.

    AIRR stores ungapped region sequences, so a residue cannot be assigned an IMGT position
    directly. Each region is stretched onto its IMGT window, which is what IMGT numbering itself
    does with gaps and insertions, and is exact at the region boundaries that carry the biological
    meaning here. A peptide extending into a constant domain contributes its V-DOMAIN positions;
    residues outside this frame are not drawn.
    """
    sequence = record.get("sequence_alignment_aa")
    if not isinstance(sequence, str) or not sequence:
        return ()
    read = normalize_peptide_sequence(sequence)
    located = matched_span(read, normalize_peptide_sequence(spelling), layer)
    if located is None:
        return ()
    peptide_start, peptide_end = located
    spans = {region: (start, end) for start, end, region in _framed_regions(record, read)}
    if not spans:
        return ()
    positions: set[int] = set()
    for region, _label, imgt_start, imgt_end in IMGT_REGION_WINDOWS:
        if region not in spans:
            continue
        span_start, span_end = spans[region]
        overlap_start = max(span_start, peptide_start)
        overlap_end = min(span_end, peptide_end)
        if overlap_start >= overlap_end:
            continue
        span_length = span_end - span_start
        window_length = imgt_end - imgt_start + 1
        # A residue spans a whole IMGT interval when its region is shorter than the window,
        # so mark the interval rather than one position; otherwise the map shows false gaps.
        first = imgt_start + (overlap_start - span_start) * window_length // span_length
        last = imgt_start + ((overlap_end - span_start) * window_length - 1) // span_length
        positions.update(range(first, min(last, imgt_end) + 1))
    return tuple(sorted(positions))


@dataclass(frozen=True)
class _ImgtCoverage:
    """Donor-peptide-pair counts per locus and IMGT position."""

    counts: np.ndarray
    total_pairs: int
    placed_pairs: int
    unplaced_pairs: int


def _load_imgt_rows(results_dir: Path) -> tuple[pd.DataFrame, Path, int]:
    """Join stage 05 donor-peptide pairs to every repertoire record that explains them."""
    strata_path = results_dir / IMGT_STRATA_PATH
    strata = pd.read_csv(strata_path, sep="\t", usecols=["individual", "peptide", "locus"])
    if strata.empty:
        raise ValueError(f"{strata_path} is empty")
    if strata.duplicated(["individual", "peptide"]).any():
        raise ValueError(f"{strata_path} repeats donor-peptide rows")
    evidence_path = results_dir / REPERTOIRE_MATCHES_PATH
    evidence = pd.read_csv(
        evidence_path,
        sep="\t",
        usecols=["individual", "peptide", "sequence_id", "matched_spelling", "match_layer"],
    )
    retained = strata.merge(evidence, on=["individual", "peptide"], how="left", validate="one_to_many")
    missing_evidence = retained["sequence_id"].isna()
    if missing_evidence.any():
        missing = retained.loc[missing_evidence, ["individual", "peptide"]].to_dict("records")
        raise ValueError(f"{evidence_path} lacks stage 05 donor-peptide pairs: {missing}")
    unexpected_loci = sorted(set(retained["locus"]) - set(LOCI))
    if unexpected_loci:
        raise ValueError(f"{strata_path} contains unplotted loci: {unexpected_loci}")
    unexpected_layers = sorted(set(retained["match_layer"]) - set(MATCH_LAYERS))
    if unexpected_layers:
        raise ValueError(f"{evidence_path} contains unknown match types: {unexpected_layers}")
    return retained, strata_path, len(strata)


def _load_vc_junction_positions(results_dir: Path) -> dict[tuple[int, str], tuple[str, tuple[int, ...]]]:
    """Place the V-DOMAIN prefix of DIA-confirmed variable-to-constant junction peptides."""
    path = results_dir / VC_JUNCTION_PATH
    if not path.is_file():
        return {}
    table = pd.read_csv(
        path,
        sep="\t",
        usecols=["individual", "peptide", "locus", "v_residues", "dia_confirmed"],
    )
    confirmed = table[table["dia_confirmed"].astype(str).str.lower() == "true"]
    positions: dict[tuple[int, str], tuple[str, tuple[int, ...]]] = {}
    for pair, rows in confirmed.groupby(["individual", "peptide"], sort=True):
        loci = set(rows["locus"])
        variable_counts = set(rows["v_residues"].astype(int))
        if len(loci) != 1 or len(variable_counts) != 1:
            raise ValueError(f"{path} has conflicting V-C placement for {pair}")
        variable_count = variable_counts.pop()
        if not 0 < variable_count <= IMGT_POSITIONS:
            raise ValueError(f"{path} has invalid variable residue count {variable_count} for {pair}")
        positions[int(pair[0]), str(pair[1])] = (
            loci.pop(),
            tuple(range(IMGT_POSITIONS - variable_count + 1, IMGT_POSITIONS + 1)),
        )
    return positions


def _pair_imgt_positions(
    _pair: tuple[object, object],
    rows: pd.DataFrame,
    records: Mapping[str, Mapping[str, object]],
) -> tuple[int, ...]:
    """Return one donor-peptide placement agreed on by every usable matching record."""
    placements: set[tuple[int, ...]] = set()
    for row in rows.itertuples(index=False):
        record = records.get(row.sequence_id)
        if record is None:
            continue
        positions = _imgt_positions(record, row.matched_spelling, row.match_layer)
        if positions:
            placements.add(positions)
    if not placements:
        return ()
    placement_iter = iter(placements)
    shared = set(next(placement_iter))
    for positions in placement_iter:
        shared.intersection_update(positions)
    return tuple(sorted(shared))


def _place_vc_junction_pairs(
    counts: np.ndarray,
    unplaced: list[tuple[int, str]],
    results_dir: Path,
) -> tuple[int, list[tuple[int, str]]]:
    """Place unframed V-C pairs by pinning their variable prefix to the frame end."""
    junction_positions = _load_vc_junction_positions(results_dir)
    placed = 0
    remaining = []
    for pair in unplaced:
        fallback = junction_positions.get(pair)
        if fallback is None:
            remaining.append(pair)
            continue
        locus, positions = fallback
        counts[LOCI.index(locus), [position - 1 for position in positions]] += 1
        placed += 1
    return placed, remaining


def _load_imgt_coverage(results_dir: Path, ig_fasta_dir: Path) -> _ImgtCoverage:
    """Count every retained donor-peptide pair once on the IMGT V-DOMAIN frame."""
    retained, _strata_path, pair_count = _load_imgt_rows(results_dir)
    counts = np.zeros((len(LOCI), IMGT_POSITIONS), dtype=np.int64)
    placed_pairs = 0
    unplaced: list[tuple[int, str]] = []
    for individual, rows in retained.groupby("individual", sort=True):
        records_path = ig_fasta_dir / f"Ind{int(individual)}.ig.records.parquet"
        sequence_ids = rows["sequence_id"].drop_duplicates().tolist()
        records = _load_airr_records_all(records_path, sequence_ids)
        for _pair_key, pair_rows in rows.groupby(["individual", "peptide"], sort=True):
            pair = (int(pair_rows["individual"].iloc[0]), str(pair_rows["peptide"].iloc[0]))
            positions = _pair_imgt_positions(pair, pair_rows, records)
            if not positions:
                unplaced.append(pair)
                continue
            locus = str(pair_rows["locus"].iloc[0])
            counts[LOCI.index(locus), [position - 1 for position in positions]] += 1
            placed_pairs += 1
    remaining = unplaced
    if unplaced and (results_dir / VC_JUNCTION_PATH).is_file():
        fallback_count, remaining = _place_vc_junction_pairs(counts, unplaced, results_dir)
        placed_pairs += fallback_count
    if placed_pairs + len(remaining) != pair_count:
        raise RuntimeError(f"placed {placed_pairs} and left {len(remaining)} unplaced against {pair_count} input pairs")
    return _ImgtCoverage(
        counts=counts,
        total_pairs=pair_count,
        placed_pairs=placed_pairs,
        unplaced_pairs=len(remaining),
    )


def _draw_domain_schematic(ax: Axes, height: float) -> None:
    """Draw the V(D)J segment brackets and the framework/CDR strip above the coverage."""
    transform = ax.get_xaxis_transform()
    for _region, label, imgt_start, imgt_end in IMGT_REGION_WINDOWS:
        ax.add_patch(
            Rectangle(
                (imgt_start - 0.5, STRIP_BOTTOM),
                imgt_end - imgt_start + 1,
                STRIP_TOP - STRIP_BOTTOM,
                transform=transform,
                facecolor=REGION_COLORS[_region],
                edgecolor="white",
                linewidth=LINE_SMALL,
                clip_on=False,
                zorder=3,
            )
        )
        ax.text(
            (imgt_start + imgt_end) / 2,
            (STRIP_BOTTOM + STRIP_TOP) / 2,
            label,
            transform=transform,
            ha="center",
            va="center",
            fontsize=FONT_SMALL,
            color=TEXT_COLOR,
            zorder=4,
        )
    for label, imgt_start, imgt_end in IMGT_SEGMENT_BRACKETS:
        ax.plot(
            (imgt_start - 0.5, imgt_end + 0.5),
            (BRACKET_Y, BRACKET_Y),
            transform=transform,
            color=MUTED_TEXT_COLOR,
            linewidth=LINE_SMALL,
            clip_on=False,
            zorder=3,
        )
        ax.text(
            (imgt_start + imgt_end) / 2,
            BRACKET_Y + 0.015,
            label,
            transform=transform,
            ha="center",
            va="bottom",
            fontsize=FONT_SMALL,
            color=MUTED_TEXT_COLOR,
            zorder=4,
        )
    ax.set_ylim(0, height)


def draw_imgt_coverage(ax: Axes, coverage: _ImgtCoverage) -> None:
    """Draw donor-peptide-pair coverage of the IMGT V-DOMAIN frame, stacked by locus.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw into. The caller owns the figure, its size and its margins.
    coverage : _ImgtCoverage
        Per-locus donor-peptide-pair counts.
    """
    positions = np.arange(1, IMGT_POSITIONS + 1)
    bottom = np.zeros(IMGT_POSITIONS)
    for locus_index, locus in enumerate(LOCI):
        locus_counts = coverage.counts[locus_index].astype(float)
        ax.bar(positions, locus_counts, bottom=bottom, width=1.0, color=LOCUS_COLORS[locus], linewidth=0, zorder=2)
        bottom += locus_counts
    ax.set_xlim(0.5, IMGT_POSITIONS + 0.5)
    ax.set_xticks((1, 27, 56, 105, IMGT_POSITIONS))
    ax.set_xlabel("IMGT V-DOMAIN position", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Donor-peptide pairs", fontsize=Y_LABEL_SIZE)
    _add_panel_header(ax, "Antibody V-domain coverage", note="CDR3 rearrangement: IGH V-D-J; IGK/IGL V-J")
    locus_handles = [Patch(color=LOCUS_COLORS[locus], label=locus) for locus in LOCI]
    ax.legend(
        handles=locus_handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.76),
        ncols=len(LOCI),
        frameon=False,
        borderpad=0,
        borderaxespad=0,
        handletextpad=0.4,
        handleheight=1.0,
        columnspacing=0.8,
        fontsize=FONT_MEDIUM,
    )
    ax.text(
        0.99,
        0.73,
        f"{coverage.placed_pairs:,}/{coverage.total_pairs:,} pairs placed",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=FONT_SMALL,
        color=MUTED_TEXT_COLOR,
    )
    ax.grid(axis="y", color=GRID_COLOR)
    ax.set_axisbelow(True)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    _draw_domain_schematic(ax, float(bottom.max()) / STRIP_BOTTOM * 1.02)
    ax.set_yticks([tick for tick in ax.get_yticks() if 0 <= tick <= bottom.max()])


def _track_from_record(
    record: Mapping[str, object], peptide: str, individual: int, expected_region: str
) -> _Track | None:
    sequence = record.get("sequence_alignment_aa")
    if not isinstance(sequence, str) or not sequence:
        return None
    collapsed_sequence = normalize_peptide_sequence(sequence)
    normalized_peptide = normalize_peptide_sequence(peptide)
    peptide_start = collapsed_sequence.find(normalized_peptide)
    if peptide_start < 0:
        return None
    peptide_end = peptide_start + len(normalized_peptide)
    spans = _region_spans(record, collapsed_sequence)
    overlaps_expected = any(
        region == expected_region and max(start, peptide_start) < min(end, peptide_end) for start, end, region in spans
    )
    if not overlaps_expected:
        return None
    v_call = str(record.get("v_call", "")).split(",", 1)[0].split("*", 1)[0]
    return _Track(
        individual=individual,
        peptide=peptide,
        expected_region=expected_region,
        locus=str(record.get("locus", "")),
        v_call=v_call,
        sequence=sequence,
        spans=spans,
        peptide_start=peptide_start,
        peptide_end=peptide_end,
    )


def _overlapping_peptide_spans(sequence: str, peptides: tuple[str, ...]) -> tuple[_PeptideSpan, ...]:
    """Return distinct I/L-collapsed peptides that overlap another peptide."""
    collapsed_sequence = normalize_peptide_sequence(sequence)
    candidates = []
    normalized_peptides = sorted({normalize_peptide_sequence(peptide) for peptide in peptides})
    for peptide in normalized_peptides:
        start = collapsed_sequence.find(peptide)
        if start >= 0:
            candidates.append(_PeptideSpan(peptide, start, start + len(peptide)))
    candidates.sort(key=lambda span: (span.start, -(span.end - span.start), span.peptide))

    overlapping = set()
    for left_index, left in enumerate(candidates):
        for right_index in range(left_index + 1, len(candidates)):
            right = candidates[right_index]
            if max(left.start, right.start) < min(left.end, right.end):
                overlapping.update((left_index, right_index))
    return tuple(span for index, span in enumerate(candidates) if index in overlapping)


def _overlap_track_from_record(
    record: Mapping[str, object],
    *,
    individual: int,
    sequence_id: str,
    peptides: tuple[str, ...],
) -> _OverlapTrack | None:
    sequence = record.get("sequence_alignment_aa")
    if not isinstance(sequence, str) or not sequence:
        return None
    collapsed_sequence = normalize_peptide_sequence(sequence)
    spans = _region_spans(record, collapsed_sequence)
    if tuple(region for _, _, region in spans) != AIRR_REGIONS:
        return None
    peptide_spans = _overlapping_peptide_spans(collapsed_sequence, peptides)
    if len(peptide_spans) < 2:
        return None
    locus = str(record.get("locus", ""))
    if locus not in LOCI:
        raise ValueError(f"{sequence_id} has unexpected locus {locus!r}")
    v_call = str(record.get("v_call", "")).split(",", 1)[0].split("*", 1)[0]
    return _OverlapTrack(
        individual=individual,
        sequence_id=sequence_id,
        locus=locus,
        v_call=v_call,
        sequence=collapsed_sequence,
        spans=spans,
        peptides=peptide_spans,
    )


def _load_airr_records(records_path: Path, sequence_ids: list[str]) -> dict[str, dict[str, object]]:
    if len(sequence_ids) > TRACK_MATCHES_MAX:
        raise ValueError(f"{records_path} request has {len(sequence_ids):,} records; limit is {TRACK_MATCHES_MAX:,}")
    records = pd.read_parquet(records_path, columns=list(AIRR_COLUMNS), filters=[("sequence_id", "in", sequence_ids)])
    if records["sequence_id"].duplicated().any():
        raise ValueError(f"{records_path} repeats requested sequence IDs")
    return records.set_index("sequence_id").to_dict("index")


def _load_airr_records_all(records_path: Path, sequence_ids: list[str]) -> dict[str, dict[str, object]]:
    """Load available records from an unbounded request through bounded parquet filters."""
    records: dict[str, dict[str, object]] = {}
    for batch in batched(sequence_ids, TRACK_MATCHES_MAX, strict=False):
        records.update(_load_airr_records(records_path, list(batch)))
    return records


def _load_tracks(results_dir: Path, ig_fasta_dir: Path) -> list[_Track]:
    match_path = results_dir / REPERTOIRE_MATCHES_PATH
    matches = pd.read_csv(match_path, sep="\t", usecols=["individual", "peptide", "sequence_id"])
    tracks: list[_Track] = []
    for example in TRACK_EXAMPLES:
        selected = matches[(matches["individual"] == example.individual) & (matches["peptide"] == example.peptide)]
        sequence_ids = selected["sequence_id"].dropna().drop_duplicates().tolist()
        if not sequence_ids:
            raise ValueError(f"{match_path} has no records for Ind{example.individual:02d} {example.peptide}")
        records_path = ig_fasta_dir / f"Ind{example.individual}.ig.records.parquet"
        records = _load_airr_records(records_path, sequence_ids)
        track: _Track | None = None
        for sequence_id in sequence_ids:
            record = records.get(sequence_id)
            if record is None:
                continue
            track = _track_from_record(record, example.peptide, example.individual, example.expected_region)
            if track is not None:
                break
        if track is None:
            raise ValueError(
                f"no {example.expected_region} track found for Ind{example.individual:02d} {example.peptide}"
            )
        tracks.append(track)
    return tracks


def _load_overlap_tracks(results_dir: Path, ig_fasta_dir: Path) -> list[_OverlapTrack]:
    """Load every distinct same-donor overlap pattern on a fully annotated IG read."""
    match_path = results_dir / REPERTOIRE_MATCHES_PATH
    matches = pd.read_csv(match_path, sep="\t", usecols=["individual", "peptide_il", "sequence_id"])
    matches = matches.dropna().drop_duplicates()
    if matches.empty:
        raise ValueError(f"{match_path} has no peptide-to-IG matches")
    _validate_donors(matches, match_path, require_all=False)

    peptides_by_sequence = matches.groupby(["individual", "sequence_id"], observed=True)["peptide_il"].agg(
        lambda peptides: tuple(sorted(set(peptides)))
    )
    peptides_by_sequence = peptides_by_sequence[peptides_by_sequence.map(len) >= 2]
    candidate_tracks = []
    individuals = sorted(peptides_by_sequence.index.get_level_values("individual").unique())
    for individual in individuals:
        donor_candidates = peptides_by_sequence.xs(individual, level="individual")
        sequence_ids = donor_candidates.index.tolist()
        records_path = ig_fasta_dir / f"Ind{int(individual)}.ig.records.parquet"
        records = _load_airr_records(records_path, sequence_ids)
        missing_records = set(sequence_ids) - set(records)
        if missing_records:
            raise ValueError(f"{records_path} lacks {len(missing_records)} requested AIRR records")
        for sequence_id, peptides in donor_candidates.items():
            track = _overlap_track_from_record(
                records[sequence_id],
                individual=int(individual),
                sequence_id=sequence_id,
                peptides=peptides,
            )
            if track is not None:
                candidate_tracks.append(track)

    patterns: dict[tuple[int, tuple[str, ...]], list[_OverlapTrack]] = {}
    for track in candidate_tracks:
        key = (track.individual, tuple(span.peptide for span in track.peptides))
        patterns.setdefault(key, []).append(track)
    if not patterns:
        return []
    if len(patterns) > OVERLAP_PATTERNS_MAX:
        raise ValueError(
            f"{match_path} has {len(patterns)} distinct overlap patterns; panel limit is {OVERLAP_PATTERNS_MAX}"
        )

    tracks = []
    for pattern_tracks in patterns.values():
        representative = min(pattern_tracks, key=lambda track: (-len(track.sequence), track.sequence_id))
        tracks.append(replace(representative, supporting_reads=len(pattern_tracks)))
    return sorted(tracks, key=lambda track: (-len(track.peptides), -track.supporting_reads, track.individual))


def _draw_one_track(ax: Axes, track: _Track, y_position: int) -> None:
    for start, end, region in track.spans:
        ax.add_patch(
            Rectangle(
                (start, y_position - 0.17),
                end - start,
                0.34,
                facecolor=REGION_COLORS[region],
                edgecolor="none",
            )
        )
    ax.add_patch(
        Rectangle(
            (0, y_position - 0.17),
            len(track.sequence),
            0.34,
            facecolor="none",
            edgecolor=TEXT_COLOR,
            linewidth=LINE_SMALL,
        )
    )
    ax.add_patch(
        Rectangle(
            (track.peptide_start, y_position - 0.27),
            track.peptide_end - track.peptide_start,
            0.54,
            facecolor=BCR_PEPTIDE_FACE_COLOR,
            edgecolor=PEPTIDE_COLOR,
            linewidth=LINE_LARGE,
        )
    )
    ax.text(
        -0.02,
        y_position,
        f"Ind{track.individual:02d}  {track.locus}  {track.v_call}\n{track.expected_region.upper()} · {len(track.peptide)} aa",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="center",
        color=LOCUS_COLORS[track.locus],
        fontsize=TICK_LABEL_SIZE,
        linespacing=1.45,
    )
    ax.text(
        1.02,
        y_position,
        track.peptide,
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        color=PEPTIDE_COLOR,
        fontsize=TICK_LABEL_SIZE,
        fontweight="bold",
    )


def _add_panel_header(ax: Axes, title: str, *, note: str | None = None) -> None:
    # The note goes first: `Axes.set_title` rebuilds every title transform from its pad, which
    # would drop the primary title back onto axes coordinates if it were set the other way round.
    if note is not None:
        ax.set_title(note, loc="right", fontsize=FONT_SMALL, color=MUTED_TEXT_COLOR)
    set_panel_title(ax.get_figure(), ax, title, fontsize=TITLE_SIZE)


def _add_inline_legend(
    ax: Axes,
    handles: list[Patch],
    *,
    ncols: int,
    fontsize: float = FONT_MEDIUM,
    right_aligned: bool = False,
) -> None:
    """Place a compact encoding key inside a panel's reserved whitespace."""
    if not handles:
        raise ValueError("inline legend requires at least one handle")
    if ncols < 1:
        raise ValueError("inline legend ncols must be positive")
    ax.legend(
        handles=handles,
        loc="upper right" if right_aligned else "upper center",
        bbox_to_anchor=(0.99, 0.99) if right_aligned else (0.5, 0.99),
        ncols=ncols,
        frameon=False,
        borderpad=0,
        borderaxespad=0,
        handletextpad=0.4,
        handleheight=1.0,
        columnspacing=0.8,
        fontsize=fontsize,
    )


def _residue_ticks(max_length: int, step: int) -> tuple[np.ndarray, list[str]]:
    """Return zero-based drawing coordinates with one-based residue labels."""
    positions = np.arange(0, max_length, step)
    return positions, [str(int(position) + 1) for position in positions]


def _draw_tracks(tracks: list[_Track]) -> Figure:
    if len(tracks) != len(TRACK_EXAMPLES):
        raise ValueError(f"expected {len(TRACK_EXAMPLES)} representative tracks, received {len(tracks)}")
    fig, axm = create_figure(figsize=("double", "0.33"))
    ax = axm.next()
    max_length = max(len(track.sequence) for track in tracks)
    for y_position, track in zip(range(len(tracks) - 1, -1, -1), tracks, strict=True):
        _draw_one_track(ax, track, y_position)
    ax.set_xlim(0, max_length)
    ax.set_ylim(-0.65, len(tracks) + 0.15)
    ax.set_yticks([])
    tick_positions, tick_labels = _residue_ticks(max_length, 50)
    ax.set_xticks(tick_positions, tick_labels)
    ax.set_xlabel("Amino-acid position in V(D)J alignment", fontsize=X_LABEL_SIZE)
    ax.spines["left"].set_visible(False)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    _add_panel_header(ax, "Representative peptides on antibody V(D)J reads")
    region_handles = [Patch(color=REGION_COLORS[region], label=region.upper()) for region in AIRR_REGIONS]
    region_handles.append(
        Patch(
            facecolor=BCR_PEPTIDE_FACE_COLOR,
            edgecolor=PEPTIDE_COLOR,
            linewidth=LINE_LARGE,
            label="Retained peptide",
        )
    )
    _add_inline_legend(ax, region_handles, ncols=len(region_handles), fontsize=FONT_MEDIUM)
    return fig


def _draw_overlap_peptides(ax: Axes, track: _OverlapTrack, y_positions: list[float]) -> None:
    if len(track.peptides) < 2:
        raise ValueError(f"{track.sequence_id} has fewer than two overlapping peptides")
    if len(track.peptides) > len(OVERLAP_PEPTIDE_COLORS):
        raise ValueError(f"{track.sequence_id} has too many overlapping peptides to label")

    common_start = max(span.start for span in track.peptides)
    common_end = min(span.end for span in track.peptides)
    if common_start < common_end:
        ax.add_patch(
            Rectangle(
                (common_start, y_positions[0] - 0.11),
                common_end - common_start,
                y_positions[-1] - y_positions[0] + 0.22,
                facecolor=f"{OVERLAP_COLOR}55",
                edgecolor="none",
                zorder=1,
            )
        )
    for y_position, peptide, color in zip(
        y_positions,
        track.peptides,
        OVERLAP_PEPTIDE_COLORS,
        strict=False,
    ):
        ax.add_patch(
            Rectangle(
                (peptide.start, y_position - 0.09),
                peptide.end - peptide.start,
                0.18,
                facecolor=f"{color}22",
                edgecolor=color,
                linewidth=LINE_LARGE,
                zorder=2,
            )
        )
        ax.text(
            1.02,
            y_position,
            peptide.peptide,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            color=color,
            fontsize=FONT_SMALL,
        )


def _draw_one_overlap_track(ax: Axes, track: _OverlapTrack, y_base: float) -> float:
    for start, end, region in track.spans:
        ax.add_patch(
            Rectangle(
                (start, y_base - 0.12),
                end - start,
                0.24,
                facecolor=REGION_COLORS[region],
                edgecolor="none",
            )
        )
    ax.add_patch(
        Rectangle(
            (0, y_base - 0.12),
            len(track.sequence),
            0.24,
            facecolor="none",
            edgecolor=TEXT_COLOR,
            linewidth=LINE_SMALL,
        )
    )

    peptide_y = [y_base + 0.27 + 0.26 * index for index in range(len(track.peptides))]
    _draw_overlap_peptides(ax, track, peptide_y)
    label_y = (y_base + peptide_y[-1]) / 2
    record_label = "record" if track.supporting_reads == 1 else "records"
    ax.text(
        -0.02,
        label_y,
        f"Ind{track.individual:02d}  {track.locus}  {track.v_call}\n"
        f"{track.supporting_reads} AIRR {record_label} with this pattern",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="center",
        color=LOCUS_COLORS[track.locus],
        fontsize=FONT_SMALL,
        linespacing=1.3,
    )
    return peptide_y[-1]


def _draw_overlap_tracks(tracks: list[_OverlapTrack]) -> Figure:
    """Draw all fully annotated AIRR patterns with overlapping peptides."""
    fig, axm = create_figure(figsize=("double", "0.33"))
    ax = axm.next()
    if not tracks:
        ax.set_axis_off()
        _add_panel_header(ax, "Overlapping peptides on the same donor IG sequence")
        ax.text(
            0.5,
            0.45,
            "No overlapping retained peptides in the current population",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=FONT_MEDIUM,
            color=MUTED_TEXT_COLOR,
        )
        return fig
    reversed_bases: list[float] = []
    next_base = 0.0
    for track in reversed(tracks):
        reversed_bases.append(next_base)
        last_peptide_top = next_base + 0.27 + 0.26 * (len(track.peptides) - 1) + 0.09
        next_base = last_peptide_top + 0.46 + 0.12
    y_bases = reversed_bases[::-1]
    top = 0.0
    for y_base, track in zip(y_bases, tracks, strict=True):
        top = max(top, _draw_one_overlap_track(ax, track, y_base))
    max_length = max(len(track.sequence) for track in tracks)
    ax.set_xlim(0, max_length)
    ax.set_ylim(-0.35, top + 0.85)
    ax.set_yticks([])
    tick_positions, tick_labels = _residue_ticks(max_length, 25)
    ax.set_xticks(tick_positions, tick_labels)
    ax.set_xlabel("Amino-acid position in V(D)J alignment", fontsize=X_LABEL_SIZE)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    _add_panel_header(
        ax,
        "Overlapping peptides on the same donor IG sequence",
        note="I/L collapsed; yellow = shared residues",
    )
    region_handles = [Patch(color=REGION_COLORS[region], label=region.upper()) for region in AIRR_REGIONS]
    _add_inline_legend(ax, region_handles, ncols=len(region_handles))
    return fig


def _draw_cdr_counts(counts: pd.DataFrame) -> Figure:
    fig, axm = create_figure(figsize=("single", "0.25"))
    ax = axm.next()
    y_positions = np.arange(len(LOCI))[::-1]
    left = np.zeros(len(LOCI), dtype=float)
    for region in REGIONS:
        values = counts[region].to_numpy()
        ax.barh(
            y_positions,
            values,
            left=left,
            color=REGION_COLORS[region],
            edgecolor="white",
            linewidth=LINE_SMALL,
            height=0.76,
        )
        for y_position, value, start in zip(y_positions, values, left, strict=True):
            if value >= 8:
                ax.text(start + value / 2, y_position, f"{int(value)}", ha="center", va="center", fontsize=FONT_MEDIUM)
        left += values
    region_handles = [Patch(color=REGION_COLORS[region], label=REGION_LABELS[region]) for region in REGIONS]
    _add_inline_legend(ax, region_handles, ncols=3, fontsize=FONT_MEDIUM)
    ax.set_ylim(-0.55, len(LOCI) + 0.4)
    totals = counts.sum(axis=1)
    cdr_total = int(counts.loc[:, ["cdr1", "cdr2", "cdr3"]].to_numpy().sum())
    total = int(totals.sum())
    ax.set_yticks(y_positions, [f"{locus} (n={int(totals.loc[locus])})" for locus in LOCI])
    ax.set_xlabel("Retained antibody-V peptides", fontsize=X_LABEL_SIZE)
    _add_panel_header(
        ax,
        "Antibody regions",
        note=f"{cdr_total}/{total} ({100 * cdr_total / total:.0f}%) CDR",
    )
    ax.grid(axis="x", color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    return fig


def _draw_retained_counts(counts: pd.DataFrame) -> Figure:
    # This half-width cell sits beside the antibody-domain coverage panel and leaves each donor bar
    # enough room for its total label.
    fig, axm = create_figure(figsize=("0.5", "0.25"))
    ax = axm.next()
    x_positions = np.arange(len(DONOR_INDICES))
    bottom = np.zeros(len(DONOR_INDICES), dtype=float)
    for locus in LOCI:
        values = counts[locus].to_numpy()
        ax.bar(
            x_positions,
            values,
            bottom=bottom,
            width=0.78,
            color=LOCUS_COLORS[locus],
            edgecolor="white",
            linewidth=LINE_SMALL,
        )
        bottom += values
    for x_position, total in zip(x_positions, counts["total"], strict=True):
        ax.text(x_position, total + 0.6, f"{int(total)}", ha="center", va="bottom", fontsize=FONT_MEDIUM)
    ax.set_xticks(x_positions, DONOR_INDICES)
    ax.set_xlabel("Donor", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Retained peptides", fontsize=Y_LABEL_SIZE)
    _add_panel_header(
        ax,
        "Antibody-V peptides by donor",
        note=f"total = {int(counts['total'].sum())}",
    )
    ax.set_ylim(0, max(float(counts["total"].max()) * 1.25, 1.0))
    locus_handles = [Patch(color=LOCUS_COLORS[locus], label=locus) for locus in LOCI]
    _add_inline_legend(ax, locus_handles, ncols=len(locus_handles))
    ax.grid(axis="y", color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    return fig


def _draw_ig_sharing(sharing: pd.DataFrame) -> Figure:
    fig, axm = create_figure(figsize=("single", "0.25"))
    ax = axm.next()
    x_positions = np.arange(1, len(DONOR_INDICES) + 1)
    width = 0.38
    for offset, category in zip((-width / 2, width / 2), CATEGORIES, strict=True):
        subset = sharing[sharing["category"] == category].set_index("n_donors").reindex(DONOR_INDICES)
        ax.bar(
            x_positions + offset,
            subset["n_peptides"],
            width=width,
            color=CATEGORY_COLORS[category],
            edgecolor="white",
            linewidth=LINE_SMALL,
        )
    sharing_handles = []
    for category in CATEGORIES:
        category_rows = sharing[sharing["category"] == category]
        sharing_handles.append(
            Patch(
                color=CATEGORY_COLORS[category],
                label=(
                    f"{CATEGORY_LABELS[category]} "
                    f"(n={int(category_rows['unique_peptides'].iloc[0])}, "
                    f"median={float(category_rows['median_donors'].iloc[0]):g})"
                ),
            )
        )
    tick_positions = [*range(1, len(DONOR_INDICES) + 1, 2), len(DONOR_INDICES)]
    ax.set_xticks(tick_positions)
    ax.set_xlim(0.4, len(DONOR_INDICES) + 0.6)
    ax.set_xlabel("Donors containing peptide", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Unique peptides", fontsize=Y_LABEL_SIZE)
    _add_panel_header(ax, "Cross-donor sharing of germline Ig peptides")
    _add_inline_legend(
        ax,
        sharing_handles,
        ncols=1,
        right_aligned=True,
    )
    ax.set_ylim(0, max(float(sharing["n_peptides"].max()) * 1.3, 1.0))
    ax.grid(axis="y", color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    return fig


@app.command("imgt-coverage")
def render_imgt_coverage(
    results_dir: Path = typer.Option(DEFAULT_BCR_RESULTS_DIR, help="Resolved-nine BCR result directory."),
    ig_fasta_dir: Path = typer.Option(DEFAULT_BCR_IG_FASTA_DIR, help="Per-donor repertoire record tables."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Standalone panel output directory."),
) -> None:
    """Render donor-peptide-pair coverage on the IMGT V-DOMAIN frame."""
    coverage = _load_imgt_coverage(results_dir, ig_fasta_dir)
    figure, axes = create_figure(figsize=("0.5", "0.25"))
    draw_imgt_coverage(axes.next(), coverage)
    save_panel(figure, out_dir, "plasma_bcr_imgt_coverage", formats=PANEL_FORMATS)


@app.command()
def run(
    results_dir: Path = typer.Option(DEFAULT_BCR_RESULTS_DIR, help="Canonical DIA-confirmed BCR result directory."),
    ig_fasta_dir: Path = typer.Option(DEFAULT_BCR_IG_FASTA_DIR, help="Per-donor repertoire record tables."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Standalone panel output directory."),
) -> None:
    """Render six self-explanatory data panels.

    Parameters
    ----------
    results_dir : Path
        DIA-confirmed, mass-equivalent Plasma BCR result directory.
    ig_fasta_dir : Path
        Record tables used for the representative and overlap tracks.
    out_dir : Path
        Destination for PDF, PNG, SVG, and self-contained HTML panels.
    """
    cdr_counts = _load_cdr_counts(results_dir)
    retained_counts = _load_retained_counts(results_dir)
    sharing = _load_ig_sharing(results_dir)
    tracks = _load_tracks(results_dir, ig_fasta_dir)
    overlap_tracks = _load_overlap_tracks(results_dir, ig_fasta_dir)
    imgt_coverage = _load_imgt_coverage(results_dir, ig_fasta_dir)

    save_panel(_draw_tracks(tracks), out_dir, "plasma_bcr_cdr_tracks", formats=PANEL_FORMATS)
    save_panel(_draw_overlap_tracks(overlap_tracks), out_dir, "plasma_bcr_overlapping_peptides", formats=PANEL_FORMATS)
    save_panel(_draw_cdr_counts(cdr_counts), out_dir, "plasma_bcr_cdr_localization", formats=PANEL_FORMATS)
    save_panel(_draw_retained_counts(retained_counts), out_dir, "plasma_bcr_retained_by_donor", formats=PANEL_FORMATS)
    save_panel(_draw_ig_sharing(sharing), out_dir, "plasma_bcr_ig_germline_sharing", formats=PANEL_FORMATS)
    # Two half-width cells tile this composite row. The coverage panel needs its half to label the
    # IMGT regions inside the shared type band.
    coverage_figure, coverage_axm = create_figure(figsize=("0.5", "0.25"))
    draw_imgt_coverage(coverage_axm.next(), imgt_coverage)
    save_panel(coverage_figure, out_dir, "plasma_bcr_imgt_coverage", formats=PANEL_FORMATS)
    logger.info(
        "Rendered {:,} retained peptides; {:,} have CDR consensus; {} overlap patterns span {:,} AIRR records.",
        int(retained_counts["total"].sum()),
        int(cdr_counts.loc[:, ["cdr1", "cdr2", "cdr3"]].to_numpy().sum()),
        len(overlap_tracks),
        sum(track.supporting_reads for track in overlap_tracks),
    )


if __name__ == "__main__":
    app()
