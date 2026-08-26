"""Render preparation-replication and search-yield panels for plasma samples.

Each Typer command reads finalized 18-donor cohort tables and writes one
unlettered PDF, PNG, and self-contained HTML panel.
"""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import median

import matplotlib as mpl
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import (
    PANEL_TITLE_PAD_PT,
    create_figure,
    create_legend_figure,
    draw_legend,
    set_panel_title,
    stylize,
)
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    ALPHANOVO_COLOR,
    DARK_TRUNK_COLOR,
    DEFAULT_OUT_DIR,
    GRID_COLOR,
    IG_PUBLIC_COLOR,
    PAIRED_PREP_COLOR,
    TEXT_COLOR,
    TITLE_SIZE,
)
from experiments.plasma.panels.plasma_panel_data import DEFAULT_DATA_ROOT, DONORS, N_DONORS

mpl.use("Agg")

app = typer.Typer(add_completion=False)

PREPARATIONS = ("Neat", "SPEC")
N_SAMPLES = N_DONORS * len(PREPARATIONS)
Q_VALUE_MAX = 0.01
NOVEL_FASTA_ENTRIES_FIELD = "Novel FASTA entries"
CONFIRMED_ALPHANOVO_PEPTIDES_FIELD = "Confirmed AlphaNovo peptides"
DONOR_TICK_LABELS = tuple(donor.removeprefix("Ind") for donor in DONORS)
PREP_REPLICATION_TITLE = "Within-donor preparation replication"
# Two lines: the single-line form measured 141.5 pt against this cell's 129.7 pt canvas.
SEARCH_YIELD_TITLE = "Search-confirmed\nplasma peptides"


FONT_SMALL = plot_settings.font_sizes["small"]
FONT_MEDIUM = plot_settings.font_sizes["medium"]
FONT_LARGE = plot_settings.font_sizes["large"]
LINE_SMALL = plot_settings.linewidths["small"]
LINE_MEDIUM = plot_settings.linewidths["medium"]
LINE_LARGE = plot_settings.linewidths["large"]


def _group_sample_peptides(identified: pd.DataFrame, report_path: Path) -> dict[tuple[str, str], frozenset[str]]:
    """Group normalized peptide strings by validated donor and preparation keys."""
    sample_sets: dict[tuple[str, str], frozenset[str]] = {}
    for sample, block in identified.groupby("sample", sort=False, observed=True):
        if not isinstance(sample, tuple):
            raise TypeError(f"{report_path} produced a non-tuple sample key: {sample!r}")
        if len(sample) != 2:
            raise ValueError(f"{report_path} produced an invalid sample key: {sample!r}")
        donor, preparation = sample
        if not isinstance(donor, str):
            raise TypeError(f"{report_path} produced a non-string donor: {donor!r}")
        if not isinstance(preparation, str):
            raise TypeError(f"{report_path} produced a non-string preparation: {preparation!r}")
        sample_sets[(donor, preparation)] = frozenset(str(peptide) for peptide in block["peptide"])
    return sample_sets


def _sample_peptide_sets(data_root: Path) -> dict[tuple[str, str], frozenset[str]]:
    """Load every accepted peptide set using the frozen cohort roster and DIA report."""
    manifest_path = data_root / "cohort_manifest.tsv"
    report_path = data_root / "combined_search_diann" / "report.parquet"
    manifest = pd.read_csv(manifest_path, sep="\t", usecols=["donor", "neat_raw", "spec_raw"])
    roster = manifest["donor"].tolist()
    if len(roster) != N_DONORS or len(set(roster)) != N_DONORS or set(roster) != set(DONORS):
        raise ValueError(f"{manifest_path} does not contain the unique {N_DONORS}-donor roster")

    sample_by_run: dict[str, tuple[str, str]] = {}
    for row in manifest.itertuples(index=False):
        for prep, raw_path in zip(PREPARATIONS, (row.neat_raw, row.spec_raw), strict=True):
            run = Path(str(raw_path)).stem
            if run in sample_by_run:
                raise ValueError(f"duplicate DIA run in {manifest_path}: {run}")
            sample_by_run[run] = (str(row.donor), prep)
    if len(sample_by_run) != N_SAMPLES:
        raise ValueError(f"{manifest_path} maps {len(sample_by_run)} runs; expected {N_SAMPLES}")

    report = pd.read_parquet(report_path, columns=["Run", "Stripped.Sequence", "Q.Value"])
    if not report["Q.Value"].between(0, Q_VALUE_MAX).all():
        raise ValueError(f"{report_path} contains rows outside the frozen {Q_VALUE_MAX:.0%} FDR population")
    sample_keys = report["Run"].map(sample_by_run)
    if sample_keys.isna().any():
        unexpected = sorted(report.loc[sample_keys.isna(), "Run"].astype(str).unique())
        raise ValueError(f"{report_path} contains DIA runs absent from {manifest_path}: {unexpected}")

    peptides = report["Stripped.Sequence"].astype(str).map(normalize_peptide_sequence)
    identified = pd.DataFrame({"sample": sample_keys, "peptide": peptides})
    sample_sets = _group_sample_peptides(identified, report_path)
    expected = {(donor, prep) for donor in DONORS for prep in PREPARATIONS}
    if set(sample_sets) != expected or any(not peptides for peptides in sample_sets.values()):
        raise ValueError(f"{report_path} does not contain a non-empty peptide set for every cohort sample")
    return sample_sets


def _peptide_distance_matrix(
    sample_sets: dict[tuple[str, str], frozenset[str]],
) -> pd.DataFrame:
    """Return symmetric all-peptide Jaccard distances in paired-donor order."""
    sample_order = tuple((donor, prep) for donor in DONORS for prep in PREPARATIONS)
    if set(sample_sets) != set(sample_order):
        raise ValueError("sample peptide sets do not match the paired cohort roster")

    distances = np.empty((N_SAMPLES, N_SAMPLES), dtype=float)
    for row_index, row_sample in enumerate(sample_order):
        row_peptides = sample_sets[row_sample]
        for column_index in range(row_index, N_SAMPLES):
            column_peptides = sample_sets[sample_order[column_index]]
            shared = len(row_peptides & column_peptides)
            union = len(row_peptides) + len(column_peptides) - shared
            if union == 0:
                raise ValueError(f"cannot measure two empty peptide sets: {row_sample}, {sample_order[column_index]}")
            distance = 1 - shared / union
            distances[row_index, column_index] = distance
            distances[column_index, row_index] = distance

    index = pd.MultiIndex.from_tuples(sample_order, names=["donor", "preparation"])
    return pd.DataFrame(distances, index=index, columns=index)


def _distance_groups(matrix: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Split unique sample pairs into paired-preparation and different-donor distances."""
    samples = matrix.index.tolist()
    values = matrix.to_numpy()
    within_donor = []
    between_donor = []
    for row_index, row_sample in enumerate(samples):
        for column_index in range(row_index + 1, len(samples)):
            distance = float(values[row_index, column_index])
            if row_sample[0] == samples[column_index][0]:
                within_donor.append(distance)
            else:
                between_donor.append(distance)
    if len(within_donor) != N_DONORS:
        raise ValueError(f"distance matrix has {len(within_donor)} paired-preparation comparisons; expected {N_DONORS}")
    return np.asarray(within_donor), np.asarray(between_donor)


def _paired_preparation_minima(matrix: pd.DataFrame) -> tuple[tuple[int, ...], float, float]:
    """Find the samples whose nearest neighbour is their own other preparation.

    The diagonal compares a sample with itself and is always 0, so it is masked out
    before taking each row's minimum.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Symmetric sample-by-sample distance matrix in paired-donor order.

    Returns
    -------
    tuple[tuple[int, ...], float, float]
        Row indices whose minimum is not their paired preparation, the largest
        paired-preparation distance, and the smallest different-donor distance.
    """
    values = matrix.to_numpy().copy()
    np.fill_diagonal(values, np.inf)
    partners = np.arange(N_SAMPLES) ^ 1
    exceptions = tuple(int(row) for row in np.flatnonzero(np.argmin(values, axis=1) != partners))
    within_donor, between_donor = _distance_groups(matrix)
    return exceptions, float(within_donor.max()), float(between_donor.min())


def _draw_prep_distance_matrix(matrix: pd.DataFrame) -> Figure:
    """Draw all-peptide distances with each donor's preparations adjacent."""
    if matrix.shape != (N_SAMPLES, N_SAMPLES):
        raise ValueError(f"distance matrix has shape {matrix.shape}; expected {(N_SAMPLES, N_SAMPLES)}")
    within_donor, between_donor = _distance_groups(matrix)
    # Every observed distance in this cohort falls in roughly [0.25, 0.70]; a fixed 0-1
    # scale would spend most of its contrast on values that never occur and flatten the
    # one comparison this panel exists to show. Stretching to the observed range is what
    # makes the paired-preparation cells visibly lighter than the rest of their row.
    vmin = float(min(within_donor.min(), between_donor.min()))
    vmax = float(max(within_donor.max(), between_donor.max()))
    gap_boundary = (float(within_donor.max()) + float(between_donor.min())) / 2
    # 0.25 preset (45.7 mm square): this panel is a main-figure cell now, replacing the
    # private-IG owner heatmap in plasma_composite's row 2, so it has to tile at that cell's
    # width. 36 samples in 45.7 mm is 1.27 mm per cell -- the paired-preparation pattern is
    # what has to read at this size, not an individual sample lookup.
    fig, axm = create_figure(figsize=("0.25", "0.25"))
    ax = axm.next()
    image = ax.imshow(matrix.to_numpy(), cmap="Blues", interpolation="nearest", aspect="equal", vmin=vmin, vmax=vmax)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.047, pad=0.025, ticks=(vmin, gap_boundary, vmax))
    colorbar.set_ticklabels([f"{vmin:.0%}", f"{gap_boundary:.0%}", f"{vmax:.0%}"])
    # The line marks the midpoint between the worst paired-preparation distance and the
    # best different-donor distance -- the empirical split, not a chosen threshold.
    colorbar.ax.axhline(gap_boundary, color=TEXT_COLOR, linewidth=LINE_SMALL)
    colorbar.ax.tick_params(labelsize=FONT_SMALL, width=LINE_SMALL, length=2)

    for donor_index in range(N_DONORS):
        neat = 2 * donor_index
        spec = neat + 1
        for column, row in ((spec, neat), (neat, spec)):
            ax.add_patch(
                Rectangle(
                    (column - 0.5, row - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor=PAIRED_PREP_COLOR,
                    linewidth=LINE_LARGE,
                )
            )

    # No per-sample tick labels: 36 samples across a 45.7 mm cell is 1.27 mm each, far under
    # what the 5-7 pt band can label. The white minor grid still separates each donor's
    # Neat/SPEC pair, so the block structure and the pink paired cells read without naming
    # individual samples; the per-donor replication detail lives in this command's log line
    # and in the narrative's panel note.
    ax.set_xticks([])
    ax.set_yticks([])
    separators = np.arange(1.5, N_SAMPLES - 0.5, 2)
    ax.set_xticks(separators, minor=True)
    ax.set_yticks(separators, minor=True)
    ax.grid(visible=False)
    ax.grid(which="minor", color="white", linewidth=LINE_SMALL)
    ax.set_xlabel("Plasma sample; pink = paired prep")
    ax.set_ylabel("Plasma sample")
    set_panel_title(fig, ax, "All-peptide Jaccard distance", fontsize=TITLE_SIZE)
    return fig


@app.command("prep-replication-matrix")
def prep_replication_matrix(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render all-peptide distances among paired plasma samples.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory.
    out_dir : Path
        Panel output directory.
    """
    matrix = _peptide_distance_matrix(_sample_peptide_sets(data_root))
    within_donor, between_donor = _distance_groups(matrix)
    save_panel(_draw_prep_distance_matrix(matrix), out_dir, "plasma_all_peptide_sample_distance_matrix")
    exceptions, paired_max, unpaired_min = _paired_preparation_minima(matrix)
    labels = [f"{donor.removeprefix('Ind')}{prep[0]}" for donor, prep in matrix.index]
    minimality = (
        "not the minimum for " + ", ".join(labels[row] for row in exceptions)
        if exceptions
        else f"every sample's own minimum: {paired_max:.1%} at worst vs {unpaired_min:.1%} between donors"
    )
    logger.info(
        "Jaccard distance: paired preparations median {:.1%} (range {:.1%}-{:.1%}); "
        "different donors median {:.1%} (range {:.1%}-{:.1%}); paired preparation is {}",
        np.median(within_donor),
        within_donor.min(),
        within_donor.max(),
        np.median(between_donor),
        between_donor.min(),
        between_donor.max(),
        minimality,
    )


def load_prep_replication(data_root: Path) -> pd.DataFrame:
    """Load each donor's paired-preparation counts and their Jaccard overlap.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.

    Returns
    -------
    pandas.DataFrame
        Columns ``neat``, ``spec``, ``both`` and ``jaccard``, indexed by donor in cohort order.
    """
    path = data_root / "personal_origins" / "prep_replication.tsv"
    table = pd.read_csv(path, sep="\t", usecols=["donor", "neat", "spec", "both", "jaccard"])
    table = table.set_index("donor").reindex(DONORS)
    if table.isna().any().any():
        missing = table.index[table["jaccard"].isna()].tolist()
        raise ValueError(f"donors lack preparation-replication values in {path}: {missing}")
    if not table["jaccard"].between(0, 1).all():
        raise ValueError(f"Jaccard values outside [0, 1] in {path}")
    return table


def draw_prep_replication(ax: Axes, table: pd.DataFrame) -> None:
    """Draw one Jaccard point per donor against the cohort median.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    table : pandas.DataFrame
        Per-donor preparation-replication counts and Jaccard overlap, indexed by donor.
    """
    y = np.arange(N_DONORS)
    jaccard = table["jaccard"].to_numpy()
    median = float(np.median(jaccard))

    ax.scatter(jaccard, y, s=plot_settings.marker_sizes["large"], color=IG_PUBLIC_COLOR, linewidths=0, zorder=2)
    ax.axvline(median, color=TEXT_COLOR, linewidth=LINE_MEDIUM, linestyle=(0, (3, 2)))
    ax.text(
        0.98,
        0.985,
        f"median {100 * median:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=FONT_SMALL,
        color=TEXT_COLOR,
    )
    ax.set_yticks(y, DONOR_TICK_LABELS)
    ax.invert_yaxis()
    ax.set_xlim(max(0, jaccard.min() - 0.02), min(1, jaccard.max() + 0.025))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Shared peptides / union of Neat and SPEC (Jaccard)")
    ax.set_ylabel("Donor")
    # An axes-level title so the composite reserves and moves it with this cell; the standalone
    # command re-places it at the figure-wide inset afterwards.
    ax.set_title(PREP_REPLICATION_TITLE, loc="left", pad=PANEL_TITLE_PAD_PT, y=1.0, fontsize=TITLE_SIZE)
    ax.grid(axis="x", color=GRID_COLOR)
    stylize(ax)


@app.command("prep-replication")
def prep_replication(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render within-donor overlap of the paired Neat and SPEC preparations.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.
    out_dir : Path
        Destination directory.
    """
    table = load_prep_replication(data_root)
    fig, axm = create_figure(figsize=("0.5", "0.33"))
    ax = axm.next()
    draw_prep_replication(ax, table)
    set_panel_title(fig, ax, PREP_REPLICATION_TITLE, fontsize=TITLE_SIZE)
    save_panel(fig, out_dir, "plasma_prep_replication")


@dataclass(frozen=True)
class SearchYieldCounts:
    """Search yields plus donor conversion rates for any AlphaNovo FASTA assignment."""

    control_identifications: int
    extended_canonical_identifications: int
    extended_alphanovo_identifications: int
    control_peptides: int
    extended_canonical_peptides: int
    extended_alphanovo_peptides: int
    conversion_minimum: float
    conversion_median: float
    conversion_maximum: float


def _alphanovo_only(protein_ids: pd.Series) -> pd.Series:
    """Mark protein groups whose every reported accession is AlphaNovo-derived."""
    accession_lists = protein_ids.fillna("").astype(str).str.split(";")
    return accession_lists.map(
        lambda accessions: all(accession and "alphanovo" in accession.casefold() for accession in accessions)
    )


def _accepted_search_hits(path: Path) -> pd.DataFrame:
    """Load accepted precursor-run rows and classify AlphaNovo proteins."""
    if not path.is_file():
        raise FileNotFoundError(f"DIA-NN report not found: {path}")
    columns = set(pq.ParquetFile(path).schema_arrow.names)
    q_value_column = "Q.Value" if "Q.Value" in columns else "Global.Q.Value"
    required = {q_value_column, "Stripped.Sequence", "Protein.Ids"}
    if not required.issubset(columns):
        missing = ", ".join(sorted(required - columns))
        raise ValueError(f"DIA-NN report is missing required columns: {missing}")

    hits = pd.read_parquet(path, columns=list(required))
    hits = hits[hits[q_value_column] <= Q_VALUE_MAX].copy()
    if hits.empty:
        raise ValueError(f"DIA-NN report has no rows accepted at {Q_VALUE_MAX:.0%} FDR: {path}")
    hits["peptide"] = hits["Stripped.Sequence"].astype(str).map(normalize_peptide_sequence)
    hits["is_alphanovo_only"] = _alphanovo_only(hits["Protein.Ids"])
    return hits[["peptide", "is_alphanovo_only"]]


def _search_report_conversion_counts(report_path: Path) -> tuple[int, int]:
    """Read the two exact integer fields that define donor FASTA conversion."""
    if not report_path.is_file():
        raise FileNotFoundError(f"DIA search report not found: {report_path}")
    fields = (NOVEL_FASTA_ENTRIES_FIELD, CONFIRMED_ALPHANOVO_PEPTIDES_FIELD)
    values: dict[str, int] = {}
    for line in report_path.read_text(encoding="utf-8").splitlines():
        for field in fields:
            prefix = f"{field}: "
            if not line.startswith(prefix):
                continue
            if field in values:
                raise ValueError(f"{report_path} contains duplicate {field!r} fields")
            value_text = line.removeprefix(prefix)
            try:
                value = int(value_text.replace(",", ""))
            except ValueError as error:
                raise ValueError(f"{report_path} has a non-integer {field!r}: {value_text!r}") from error
            if value_text != f"{value:,}":
                raise ValueError(f"{report_path} has a non-canonical integer {field!r}: {value_text!r}")
            values[field] = value
    missing = [field for field in fields if field not in values]
    if missing:
        raise ValueError(f"{report_path} is missing exact conversion fields: {', '.join(missing)}")
    return values[NOVEL_FASTA_ENTRIES_FIELD], values[CONFIRMED_ALPHANOVO_PEPTIDES_FIELD]


def _search_conversion_summary(data_root: Path) -> tuple[float, float, float]:
    """Summarize exact per-donor confirmed-peptide / novel-FASTA-entry ratios."""
    conversion_rates: list[Fraction] = []
    for donor in DONORS:
        report_path = data_root / donor / "dia_search_report.txt"
        novel_fasta_entries, confirmed_alphanovo_peptides = _search_report_conversion_counts(report_path)
        if novel_fasta_entries <= 0:
            raise ValueError(f"{report_path} must report a positive {NOVEL_FASTA_ENTRIES_FIELD!r}")
        if confirmed_alphanovo_peptides < 0 or confirmed_alphanovo_peptides > novel_fasta_entries:
            raise ValueError(
                f"{report_path} must report {CONFIRMED_ALPHANOVO_PEPTIDES_FIELD!r} between zero and "
                f"{NOVEL_FASTA_ENTRIES_FIELD!r}"
            )
        conversion_rates.append(Fraction(confirmed_alphanovo_peptides, novel_fasta_entries))
    return (
        float(min(conversion_rates)),
        float(median(conversion_rates)),
        float(max(conversion_rates)),
    )


def load_search_yield(data_root: Path) -> SearchYieldCounts:
    """Count search yield; the blue stratum requires AlphaNovo-only protein groups.

    Parameters
    ----------
    data_root : Path
        Cohort directory containing both combined searches and the per-donor
        ``dia_search_report.txt`` files.

    Returns
    -------
    SearchYieldCounts
        Control and extended search yields plus the per-donor conversion range.
    """
    control_path = data_root / "canonical_control" / "combined_search_diann" / "report.parquet"
    extended_path = data_root / "combined_search_diann" / "report.parquet"
    control = _accepted_search_hits(control_path)
    extended = _accepted_search_hits(extended_path)
    if control["is_alphanovo_only"].any():
        raise ValueError(f"canonical-only control contains AlphaNovo-only proteins: {control_path}")

    extended_origin = extended.groupby("peptide", sort=False)["is_alphanovo_only"].all()
    alphanovo_peptides = int(extended_origin.sum())
    if alphanovo_peptides == 0:
        raise ValueError(f"extended search contains no AlphaNovo-only peptides: {extended_path}")
    conversion_minimum, conversion_median, conversion_maximum = _search_conversion_summary(data_root)
    return SearchYieldCounts(
        control_identifications=len(control),
        extended_canonical_identifications=int((~extended["is_alphanovo_only"]).sum()),
        extended_alphanovo_identifications=int(extended["is_alphanovo_only"].sum()),
        control_peptides=control["peptide"].nunique(),
        extended_canonical_peptides=int((~extended_origin).sum()),
        extended_alphanovo_peptides=alphanovo_peptides,
        conversion_minimum=conversion_minimum,
        conversion_median=conversion_median,
        conversion_maximum=conversion_maximum,
    )


def _compact_count(value: float, _position: int | None = None) -> str:
    if np.isclose(value, 0):
        return "0"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.3g}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.3g}k"
    return f"{value:g}"


def _draw_search_yield_bar(ax: Axes, x: float, canonical: int, alphanovo: int) -> None:
    if canonical <= 0 or alphanovo < 0:
        raise ValueError("search-yield bars require positive canonical and nonnegative AlphaNovo counts")
    ax.bar(x, canonical, width=0.52, color=DARK_TRUNK_COLOR)
    if alphanovo:
        ax.bar(x, alphanovo, bottom=canonical, width=0.52, color=ALPHANOVO_COLOR)


def _label_search_yield_total(ax: Axes, x: float, total: int, y_max: float) -> None:
    ax.text(
        x,
        total + 0.015 * y_max,
        _compact_count(total),
        ha="center",
        va="bottom",
        fontsize=FONT_MEDIUM,
        color=TEXT_COLOR,
    )


def draw_search_yield(ax: Axes, counts: SearchYieldCounts) -> None:
    """Draw search yield; blue requires AlphaNovo-only groups, unlike FASTA conversion.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes, carrying the precursor-run identification scale. The unique-peptide scale
        is drawn on a twin created here, because the two counts differ by orders of magnitude.
    counts : SearchYieldCounts
        Control and extended search yields plus the per-donor conversion range.
    """
    peptide_axis = ax.twinx()
    identification_positions = (0.0, 0.8)
    peptide_positions = (2.0, 2.8)
    identification_values = (
        (counts.control_identifications, 0),
        (counts.extended_canonical_identifications, counts.extended_alphanovo_identifications),
    )
    peptide_values = (
        (counts.control_peptides, 0),
        (counts.extended_canonical_peptides, counts.extended_alphanovo_peptides),
    )
    identification_y_max = max(sum(values) for values in identification_values) / 0.58
    peptide_y_max = max(sum(values) for values in peptide_values) / 0.58

    for axis, positions, values, y_max in (
        (ax, identification_positions, identification_values, identification_y_max),
        (peptide_axis, peptide_positions, peptide_values, peptide_y_max),
    ):
        for x, (canonical, alphanovo) in zip(positions, values, strict=True):
            _draw_search_yield_bar(axis, x, canonical, alphanovo)
            _label_search_yield_total(axis, x, canonical + alphanovo, y_max)
        axis.set_ylim(0, y_max)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        axis.yaxis.set_major_formatter(FuncFormatter(_compact_count))

    # Four tick labels across a 45.75 mm cell: the bar centres are 0.8 apart, which "No AN" and
    # "With AN" overrun at 6 pt -- they rendered overlapping. The sign carries the same contrast
    # and the axis is named by the group labels below it.
    ax.set_xticks(
        (*identification_positions, *peptide_positions),
        ("\u2212AN", "+AN", "\u2212AN", "+AN"),
    )
    ax.set_xlim(-0.38, 3.18)
    peptide_axis.set_xlim(ax.get_xlim())
    ax.set_ylabel("Precursor-run IDs")
    peptide_axis.set_ylabel("Unique peptides")
    # An axes-level title so the composite reserves and moves it with this cell; the standalone
    # command re-places it at the figure-wide inset afterwards.
    ax.set_title(SEARCH_YIELD_TITLE, loc="left", pad=PANEL_TITLE_PAD_PT, y=1.0, fontsize=TITLE_SIZE)
    # The conversion range and the colour key both used to sit inside the axes. At 45.75 mm they
    # overlap the bars, and neither is lost by moving out: the conversion numbers are in this
    # command's log line and in the panel's narrative note, and the key is emitted as its own
    # legend panel, which is where AGENTS.md puts a legend for a figure family anyway.
    #
    # The two group names stay inside the axes, in the headroom above the bars. Below the tick
    # labels they are free text that no band reserves -- `pin_panel_axes` measures the axis, not
    # loose artists -- so on a composite page they escaped this panel's cell and landed on the one
    # beneath it.
    for x, label in ((0.4, "Spectra"), (2.4, "Sequences")):
        ax.text(
            x,
            0.97,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=FONT_MEDIUM,
        )
    ax.grid(axis="y", color=GRID_COLOR)
    ax.set_axisbelow(True)
    stylize(ax)
    peptide_axis.spines["top"].set_visible(False)
    peptide_axis.spines["left"].set_visible(False)
    peptide_axis.tick_params(axis="x", bottom=False, labelbottom=False)


def _search_yield_legend_handles() -> tuple[Rectangle, Rectangle]:
    """Build the two swatches that name the search-yield bar strata."""
    return (
        Rectangle((0, 0), 1, 1, color=DARK_TRUNK_COLOR, label="Reference-compatible"),
        Rectangle((0, 0), 1, 1, color=ALPHANOVO_COLOR, label="AlphaNovo-only"),
    )


def draw_search_yield_legend(ax: Axes) -> None:
    """Draw the search-yield colour key alone on frameless axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes; its frame is hidden so the key is the only ink, and the legend is placed
        without border padding so the key occupies the axes rather than being inset within it.
    """
    # One entry per row, not two side by side. The composite places this key inside the column it
    # explains rather than as a full-width strip, and at this type size the two labels on one row
    # measure wider than that column, which would make the block wider than the page.
    draw_legend(ax, _search_yield_legend_handles(), ncols=1)


@app.command("search-yield")
def search_yield(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Matched-search figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render search yield and any-assignment AlphaNovo FASTA conversion.

    Parameters
    ----------
    data_root : Path
        Cohort directory containing combined searches and per-donor ``dia_search_report.txt`` files.
    out_dir : Path
        Destination directory.
    """
    counts = load_search_yield(data_root)
    # 0.25 x 0.33 (45.75 x 60.4 mm): the composite's left column of the hinge block, whose height is
    # set by the origin donut beside it. Held at a quarter cell this panel left 22 mm of white under
    # its colour key that nothing else in that column could absorb; the extra depth goes to the bars
    # rather than to the margins, because the panel carries twin axes and both margins are already
    # paying for tick labels and a rotated axis label. The key and the conversion note are what give
    # here, not the bars.
    fig, axm = create_figure(figsize=("0.25", "0.33"))
    ax = axm.next()
    draw_search_yield(ax, counts)
    set_panel_title(fig, ax, SEARCH_YIELD_TITLE, fontsize=TITLE_SIZE)
    save_panel(fig, out_dir, "plasma_search_yield")
    # The colour key lives in its own file: the panel is a 45.75 mm quarter cell and an inline
    # legend overlaps its bars there. One shared key per figure family, placed during assembly.
    # create_legend_figure crops its canvas to the key's ink, which a plain create_figure cell
    # cannot do, so this panel is built from the handles rather than through the draw function.
    save_panel(
        create_legend_figure(_search_yield_legend_handles(), ncols=1),
        out_dir,
        "plasma_search_yield_legend",
    )
    logger.info(
        "Search yield: {:,} -> {:,} precursor-run IDs; {:,} -> {:,} unique peptides; "
        "{:,} AlphaNovo-only peptides; any-assignment FASTA conversion {:.1%} median "
        "({:.1%}-{:.1%}, {} donors)",
        counts.control_identifications,
        counts.extended_canonical_identifications + counts.extended_alphanovo_identifications,
        counts.control_peptides,
        counts.extended_canonical_peptides + counts.extended_alphanovo_peptides,
        counts.extended_alphanovo_peptides,
        counts.conversion_median,
        counts.conversion_minimum,
        counts.conversion_maximum,
        N_DONORS,
    )


if __name__ == "__main__":
    app()
