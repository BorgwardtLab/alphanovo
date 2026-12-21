"""Append peptide predictions that the reference does not explain to a FASTA.

A prediction is explained when its I/L-normalised sequence, one of its anchor-bag patterns or a
mass-equivalent variant occurs in the reference, and one of its predicted modification forms can
be placed on that reference spelling. Unexplained predictions above the score cutoff are appended
as ``{prefix}_{n}`` entries. ``<output>.extend_manifest.json`` maps every appended entry to the
predicted sequences and samples behind it. ``<output>.reference_forms.tsv`` lists, for every
explained prediction, the reference spelling with the modifications that make it weigh what the
predicted form weighs, so a spectral library can search the reference peptide as it was predicted.

Pass several prediction files by repeating ``--predictions`` or by one quoted glob pattern.
"""

import gzip
import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from glob import glob, has_magic
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.data import (
    PREDICTION_COLUMN_ACQUISITION,
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_CALIBRATED_SCORE,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
)
from alphanovo.utils.fasta_mapping import appended_accession, load_reference_fasta
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.plate_wells import row_samples
from alphanovo.utils.reference_matching import (
    REFERENCE_FORM_COLUMNS,
    FilterOptions,
    PeptideEvidence,
    ReferenceMatch,
    build_peptide_bag_map,
    match_reference,
    noncanonical_matches,
    reference_form_rows,
)


def resolve_prediction_paths(patterns: Iterable[str]) -> list[Path]:
    """Expand glob patterns into unique, existing file paths.

    Parameters
    ----------
    patterns : Iterable[str]
        Paths or glob-style patterns supplied on the command line.

    Returns
    -------
    list[pathlib.Path]
        Resolved prediction file paths. Paths that do not exist generate a
        warning and are excluded from the result.
    """
    paths: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        expanded = [Path(p) for p in (glob(pattern) if has_magic(pattern) else [pattern])]
        if not expanded:
            logger.warning(f"Pattern produced no files: {pattern}")
        for path in expanded:
            if path.is_file():
                resolved = path.resolve()
                if resolved not in seen:
                    paths.append(resolved)
                    seen.add(resolved)
            else:
                logger.warning(f"Ignoring non-file path: {path}")
    return paths


def _scored_prediction_rows(path: Path, options: FilterOptions) -> tuple[pd.DataFrame, int, pd.Series]:
    """Read rows passing the score filter and mark the fully covered observations."""
    sequence_columns = [PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_PEPTIDE_MODIFIED]
    columns = [*sequence_columns, PREDICTION_COLUMN_UNCALIBRATED_SCORE]
    if options.use_anchor_bags or options.require_full_coverage:
        columns.append(PREDICTION_COLUMN_BAGS)
    available_columns = set(pd.read_csv(path, nrows=0).columns)
    if PREDICTION_COLUMN_ACQUISITION in available_columns:
        columns.append(PREDICTION_COLUMN_ACQUISITION)
    if options.score_min is not None:
        if PREDICTION_COLUMN_CALIBRATED_SCORE not in available_columns:
            raise ValueError(
                f"{path} has no {PREDICTION_COLUMN_CALIBRATED_SCORE} column, which the score cutoff reads. "
                "Predict with a checkpoint that holds a confidence head (scripts/fit_confidence_head.py)."
            )
        columns.append(PREDICTION_COLUMN_CALIBRATED_SCORE)

    df = pd.read_csv(path, usecols=columns)
    df = df.dropna(subset=sequence_columns)

    rows_total = len(df)
    if options.score_min is not None:
        df = df[df[PREDICTION_COLUMN_CALIBRATED_SCORE] >= options.score_min]
    covered = pd.Series(data=True, index=df.index)
    if options.require_full_coverage:
        bags_column = df[PREDICTION_COLUMN_BAGS]
        missing_bags = bags_column.isna() | (bags_column.astype(str).str.strip() == "")
        if missing_bags.any():
            logger.warning(
                f"{int(missing_bags.sum())} predictions without {PREDICTION_COLUMN_BAGS} count as not covered; "
                "coverage cannot be established for them."
            )
        covered = ~missing_bags & ~bags_column.astype(str).str.contains("[", regex=False)
    return df, rows_total, covered


def load_filtered_prediction_rows(path: Path, options: FilterOptions) -> pd.DataFrame:
    """Read score- and coverage-filtered prediction rows."""
    frame, _, covered = _scored_prediction_rows(path, options)
    return frame[covered]


def prediction_sequences(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Return aligned normalized sequences, recorded anchor bags and modified sequences."""
    peptides = [normalize_peptide_sequence(peptide) for peptide in df[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].astype(str)]
    bags = df[PREDICTION_COLUMN_BAGS].astype(str).str.strip().tolist() if PREDICTION_COLUMN_BAGS in df else []
    modified = df[PREDICTION_COLUMN_PEPTIDE_MODIFIED].astype(str).str.strip().tolist()
    return peptides, bags, modified


def _format_samples(samples: set[str] | None) -> str:
    """Format samples set as sorted comma-separated string for FASTA header."""
    if not samples:
        return ""
    return ",".join(sorted(samples, key=lambda s: (s[0], int(s[1:]) if s[1:].isdigit() else 0)))


def _appended_entries(
    peptides: list[str],
    peptide_to_samples: dict[str, set[str]] | None,
    prefix: str,
    noncanonical: dict[str, ReferenceMatch],
    spellings: dict[str, list[str]],
) -> dict[str, dict]:
    """Number novel peptides, then the distinct reference spellings of the noncanonical matches."""
    samples = peptide_to_samples or {}
    entries = {
        f"{prefix}_{index}": {
            "class": "novel",
            "sequence": spellings.get(peptide, [peptide])[0],
            "predicted_sequences": spellings.get(peptide, [peptide]),
            "matched_protein": None,
            "noncanonical_proteins": [],
            "samples": sorted(samples.get(peptide, ())),
        }
        for index, peptide in enumerate(peptides, start=1)
    }
    by_spelling: dict[str, list[str]] = defaultdict(list)
    for peptide, match in noncanonical.items():
        by_spelling[match.sequence].append(peptide)
    for index, (sequence, predicted) in enumerate(by_spelling.items(), start=1):
        entries[f"{prefix}_nc_{index}"] = {
            "class": "noncanonical",
            "sequence": sequence,
            "predicted_sequences": [spelling for p in predicted for spelling in spellings.get(p, [p])],
            "matched_protein": noncanonical[predicted[0]].protein,
            "noncanonical_proteins": sorted({protein for p in predicted for protein in noncanonical[p].proteins}),
            "forms": [
                {"mods": ";".join(name for _, name in form), "mod_sites": ";".join(str(site) for site, _ in form)}
                for form in sorted(set().union(*(noncanonical[p].forms for p in predicted)))
            ],
            "samples": sorted(set().union(*(samples.get(p, set()) for p in predicted))),
        }
    return entries


def _append_to_fasta(  # noqa: PLR0913
    input_fasta_paths: list[Path],
    output_fasta_path: Path,
    peptides: list[str],
    peptide_to_samples: dict[str, set[str]] | None = None,
    prefix: str = "alphanovo",
    noncanonical: dict[str, ReferenceMatch] | None = None,
    spellings: dict[str, list[str]] | None = None,
) -> dict[str, dict]:
    """Write an augmented FASTA containing the original records and new peptides.

    Parameters
    ----------
    input_fasta_paths : list[pathlib.Path]
        Source FASTAs copied in order before the new peptides.
    output_fasta_path : pathlib.Path
        Destination FASTA file to (re)write.
    peptides : list[str]
        Normalized peptide sequences that should be appended with synthetic
        headers of the form ``>a|{prefix}_{n}|{prefix}_{n}``.
    peptide_to_samples : dict[str, set[str]] | None
        Optional mapping of peptide -> set of sample IDs for header annotation.
    prefix : str
        Prefix for the FASTA header identifiers (default: "alphanovo").
    noncanonical : dict[str, ReferenceMatch] | None
        Predicted peptides explained only by noncanonical entries, appended once per
        reference spelling as ``{prefix}_nc_{n}``.
    spellings : dict[str, list[str]] | None
        Predicted I/L spellings of each peptide; a novel peptide is written in the first.

    Returns
    -------
    dict of str to dict
        Appended accession mapped to its class, sequence, predicted sequences,
        matched entries and samples.
    """
    entries = _appended_entries(peptides, peptide_to_samples, prefix, noncanonical or {}, spellings or {})
    with output_fasta_path.open("w", encoding="utf-8") as handle:
        for input_fasta_path in input_fasta_paths:
            if str(input_fasta_path).lower().endswith(".gz"):
                with gzip.open(input_fasta_path, "rt", encoding="utf-8") as source:
                    input_text = source.read()
            else:
                input_text = input_fasta_path.read_text(encoding="utf-8")
            handle.write(input_text)
            if not input_text.endswith("\n"):
                handle.write("\n")
        for tag, entry in entries.items():
            samples_str = _format_samples(set(entry["samples"]))
            if samples_str:
                handle.write(f">{appended_accession(tag)} samples={samples_str}\n{entry['sequence']}\n")
            else:
                handle.write(f">{appended_accession(tag)}\n{entry['sequence']}\n")
    return entries


def build_summary_line(
    label: str, rows_total: int, rows_passed_score: int, rows_passed_coverage: int | None = None
) -> str:
    """Format a summary line describing how many predictions passed filtering.

    Parameters
    ----------
    label : str
        Identifier for the prediction batch, typically the filename.
    rows_total : int
        Number of rows inspected in the CSV.
    rows_passed_score : int
        Number of rows retained after applying the score threshold.
    rows_passed_coverage : int | None
        Rows whose prediction has no unresolved anchor bag (None when coverage is not required).

    Returns
    -------
    str
        Human-readable summary string suitable for printing.
    """
    if rows_passed_coverage is not None and rows_passed_coverage != rows_passed_score:
        return (
            f"- {label}: rows_total={rows_total:,} | rows_passed_score={rows_passed_score:,}"
            f" | rows_passed_coverage={rows_passed_coverage:,}"
        )
    return f"- {label}: rows_total={rows_total:,} | rows_passed_score={rows_passed_score:,}"


@dataclass
class _AggregatedData:
    """Container for aggregated prediction data."""

    peptides: list[str]
    bags: list[str]
    summary_entries: list[str]
    rows_total: int
    rows_passed_score: int
    rows_passed_coverage: int
    peptide_to_samples: dict[str, set[str]] = field(default_factory=dict)
    peptide_to_modified: dict[str, set[str]] = field(default_factory=dict)
    spelling_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    covered: set[str] = field(default_factory=set)


def _aggregate_predictions(
    prediction_paths: list[Path],
    options: FilterOptions,
) -> _AggregatedData:
    """Aggregate peptides from all prediction files."""
    peptides: list[str] = []
    bags: list[str] = []
    summary_entries: list[str] = []
    peptide_to_samples: dict[str, set[str]] = defaultdict(set)
    peptide_to_modified: dict[str, set[str]] = defaultdict(set)
    spelling_scores: dict[str, dict[str, float]] = defaultdict(dict)
    covered: set[str] = set()
    rows_total = 0
    rows_passed_score = 0
    rows_passed_coverage = 0

    for path in prediction_paths:
        frame, file_rows, coverage = _scored_prediction_rows(path, options)
        file_peptides, file_bags, file_modified = prediction_sequences(frame)
        file_samples = row_samples(frame, path)
        file_passed_score = len(frame)
        file_passed_coverage = int(coverage.sum())
        covered.update(peptide for peptide, full in zip(file_peptides, coverage, strict=True) if full)
        for pep, sample in zip(file_peptides, file_samples, strict=True):
            if pep:
                peptide_to_samples[pep].add(sample)
        for unmodified, modified in zip(file_peptides, file_modified, strict=True):
            if unmodified:
                peptide_to_modified[unmodified].add(modified)
        unscored = int(frame[PREDICTION_COLUMN_UNCALIBRATED_SCORE].isna().sum())
        if unscored:
            raise ValueError(f"{unscored} predictions in {path} have no {PREDICTION_COLUMN_UNCALIBRATED_SCORE}.")
        file_spellings = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].astype(str).str.strip().str.upper()
        for spelling, score in frame[PREDICTION_COLUMN_UNCALIBRATED_SCORE].groupby(file_spellings).max().items():
            scores = spelling_scores[normalize_peptide_sequence(spelling)]
            scores[spelling] = max(score, scores.get(spelling, score))
        peptides.extend(file_peptides)
        bags.extend(file_bags)
        summary_entries.append(
            build_summary_line(
                path.name,
                file_rows,
                file_passed_score,
                file_passed_coverage if options.require_full_coverage else None,
            )
        )
        rows_total += file_rows
        rows_passed_score += file_passed_score
        rows_passed_coverage += file_passed_coverage

    if bags:
        assert len(bags) == len(peptides)
        kept = [(pep, bag) for pep, bag in zip(peptides, bags, strict=True) if pep]
        peptides = [pep for pep, _ in kept]
        bags = [bag for _, bag in kept]
    else:
        peptides = [pep for pep in peptides if pep]

    return _AggregatedData(
        peptides=peptides,
        bags=bags,
        summary_entries=summary_entries,
        rows_total=rows_total,
        rows_passed_score=rows_passed_score,
        rows_passed_coverage=rows_passed_coverage,
        peptide_to_samples=dict(peptide_to_samples),
        peptide_to_modified=dict(peptide_to_modified),
        spelling_scores=dict(spelling_scores),
        covered=covered,
    )


@dataclass
class FilterStats:
    """Statistics from the filtering pipeline."""

    rows_total: int
    rows_passed_score: int
    rows_passed_coverage: int
    peptide_count_unique: int
    match_exact: int
    match_bag: int
    bag_patterns_searched: int
    unsearchable_skipped: int
    match_mass_equiv: int
    match_without_form: int
    match_noncanonical: int
    reference_forms: int
    reference_forms_left_out: int
    appended: int


@dataclass
class FilterResult:
    """Result of the peptide filtering pipeline."""

    novel_peptides: list[str]
    peptide_to_samples: dict[str, set[str]]
    spellings: dict[str, list[str]]
    stats: FilterStats
    noncanonical: dict[str, ReferenceMatch]
    reference_forms: pd.DataFrame
    summary_entries: list[str]
    options: FilterOptions


def filter_novel_peptides(
    prediction_paths: list[Path],
    fasta: dict[str, str],
    options: FilterOptions,
    workers: int = 1,
) -> FilterResult:
    """Run the full peptide filtering pipeline.

    Loads predictions, deduplicates identical normalized sequences, then filters
    each peptide independently against the reference FASTA via subsequence search,
    anchor-bag matching, and mass-equivalent variant search.

    Parameters
    ----------
    prediction_paths : list[Path]
        Resolved paths to prediction CSV files.
    fasta : dict[str, str]
        Parsed FASTA as ``{header: sequence}`` mapping.
    options : FilterOptions
        Filtering options controlling the score threshold and anchor-bag,
        mass-equivalent, and coverage behavior.
    workers : int, optional
        Processes scanning disjoint slices of the reference in each search.

    Returns
    -------
    FilterResult
        Novel peptides, sample mapping, statistics, and summary entries.
    """
    data = _aggregate_predictions(prediction_paths, options)
    peptide_to_bag = build_peptide_bag_map(data.peptides, data.bags)

    if not data.peptides:
        logger.warning("No peptides passed the filters.")
        empty_stats = FilterStats(
            rows_total=data.rows_total,
            rows_passed_score=data.rows_passed_score,
            rows_passed_coverage=data.rows_passed_coverage,
            peptide_count_unique=0,
            match_exact=0,
            match_bag=0,
            bag_patterns_searched=0,
            unsearchable_skipped=0,
            match_mass_equiv=0,
            match_without_form=0,
            match_noncanonical=0,
            reference_forms=0,
            reference_forms_left_out=0,
            appended=0,
        )
        return FilterResult(
            novel_peptides=[],
            peptide_to_samples={},
            spellings={},
            stats=empty_stats,
            noncanonical={},
            reference_forms=pd.DataFrame(columns=REFERENCE_FORM_COLUMNS),
            summary_entries=data.summary_entries,
            options=options,
        )

    unique_peptides = [p for p in dict.fromkeys(data.peptides) if p]
    prefixes = None if options.canonical_prefixes is None else tuple(options.canonical_prefixes)
    explaining, other = fasta, {}
    if prefixes is not None:
        explaining = {}
        for key, sequence in fasta.items():
            (explaining if key.startswith(prefixes) else other)[key] = sequence

    canonical = match_reference(
        PeptideEvidence(unique_peptides, peptide_to_bag, data.peptide_to_modified), explaining, options, workers
    )
    forms, formed, left_out = reference_form_rows(canonical, data.peptide_to_modified, explaining, options)
    unexplained = [
        peptide for peptide in unique_peptides if peptide not in formed and peptide not in canonical.unsearchable
    ]
    noncanonical = (
        {}
        if prefixes is None
        else noncanonical_matches(
            PeptideEvidence(unexplained, peptide_to_bag, data.peptide_to_modified), other, options, workers
        )
    )
    novel_peptides = [
        peptide
        for peptide in unexplained
        if peptide not in noncanonical and (not options.require_full_coverage or peptide in data.covered)
    ]

    stats = FilterStats(
        rows_total=data.rows_total,
        rows_passed_score=data.rows_passed_score,
        rows_passed_coverage=data.rows_passed_coverage,
        peptide_count_unique=len(unique_peptides),
        match_exact=len(canonical.exact),
        match_bag=len(canonical.bag),
        bag_patterns_searched=canonical.bag_patterns_searched,
        unsearchable_skipped=len(canonical.unsearchable),
        match_mass_equiv=len(canonical.mass_equiv),
        match_without_form=len(canonical.queries.keys() - formed),
        match_noncanonical=len(noncanonical),
        reference_forms=len(forms),
        reference_forms_left_out=left_out,
        appended=len(novel_peptides) + len({match.sequence for match in noncanonical.values()}),
    )

    return FilterResult(
        novel_peptides=novel_peptides,
        peptide_to_samples={peptide: data.peptide_to_samples[peptide] for peptide in [*novel_peptides, *noncanonical]},
        spellings={
            peptide: sorted(scores, key=lambda spelling: (-scores[spelling], spelling))
            for peptide in [*novel_peptides, *noncanonical]
            for scores in [data.spelling_scores[peptide]]
        },
        stats=stats,
        noncanonical=noncanonical,
        reference_forms=forms,
        summary_entries=data.summary_entries,
        options=options,
    )


def _log_filter_summary(result: FilterResult, output_path: Path) -> None:
    """Log the filtering summary report."""
    logger.info("Summary:")
    for line in result.summary_entries:
        logger.info(line)

    stats = result.stats
    if result.options.require_full_coverage:
        filter_str = (
            f"rows_total={stats.rows_total:,} | rows_passed_score={stats.rows_passed_score:,}"
            f" | rows_passed_coverage={stats.rows_passed_coverage:,}"
        )
    else:
        filter_str = f"rows_total={stats.rows_total:,} | rows_passed_score={stats.rows_passed_score:,}"

    parts = [
        f"Overall: {filter_str}",
        f"peptide_count_unique={stats.peptide_count_unique:,}",
        f"match_exact={stats.match_exact:,}",
    ]
    if result.options.use_anchor_bags:
        parts.append(f"match_bag={stats.match_bag:,} (of {stats.bag_patterns_searched:,} searched)")
        parts.append(f"unsearchable_skipped={stats.unsearchable_skipped:,}")
    parts.append(f"match_mass_equiv={stats.match_mass_equiv:,}")
    parts.append(f"match_without_form={stats.match_without_form:,}")
    if result.options.canonical_prefixes is not None:
        parts.append(f"match_noncanonical={stats.match_noncanonical:,}")
    parts.append(f"reference_forms={stats.reference_forms:,} (left out {stats.reference_forms_left_out:,})")
    parts.append(f"appended={stats.appended:,}")
    logger.info(" | ".join(parts))
    logger.info(f"Wrote augmented FASTA to {output_path}")


def extend_fasta(  # noqa: PLR0913
    prediction_patterns: Iterable[str],
    input_fasta_paths: list[Path],
    output_fasta_path: Path,
    options: FilterOptions,
    prefix: str = "alphanovo",
    workers: int = 1,
) -> FilterResult:
    """Combine reference FASTAs and append filtered novel peptide predictions.

    With canonical prefixes, only entries whose ID starts with one of them explain a peptide. A
    peptide that reaches only other entries is appended once per reference spelling of the matched
    window as ``{prefix}_nc_{n}``, so the search scores the reference peptide itself.

    Parameters
    ----------
    prediction_patterns : Iterable[str]
        Prediction CSV paths or glob patterns.
    input_fasta_paths : list[pathlib.Path]
        Reference FASTAs, including any contaminant databases, in output order.
        Plain and gzip-compressed inputs can be mixed.
    output_fasta_path : pathlib.Path
        Destination for the augmented FASTA.
    options : FilterOptions
        Controls for filtering and reference matching.
    prefix : str
        Prefix used in synthetic FASTA headers.
    workers : int, optional
        Processes scanning disjoint slices of the reference in each search.

    Returns
    -------
    FilterResult
        Filtering result for the peptides appended to ``output_fasta_path``.

    Raises
    ------
    FileNotFoundError
        If any reference FASTA does not exist.
    ValueError
        If no prediction files resolve, no references are given, a FASTA is
        invalid, references disagree on a protein ID's sequence, or the output
        would overwrite an input.
    """
    prediction_paths = resolve_prediction_paths(prediction_patterns)
    if not prediction_paths:
        raise ValueError("No prediction files matched the supplied paths or glob patterns.")
    for input_fasta_path in input_fasta_paths:
        if output_fasta_path.resolve() == input_fasta_path.resolve() or (
            output_fasta_path.exists() and output_fasta_path.samefile(input_fasta_path)
        ):
            raise ValueError(f"Output FASTA must not overwrite a reference: {input_fasta_path}")

    reference = load_reference_fasta(input_fasta_paths)
    result = filter_novel_peptides(prediction_paths, reference, options, workers)
    entries = _append_to_fasta(
        input_fasta_paths,
        output_fasta_path,
        result.novel_peptides,
        result.peptide_to_samples,
        prefix=prefix,
        noncanonical=result.noncanonical,
        spellings=result.spellings,
    )
    output_fasta_path.with_suffix(".extend_manifest.json").write_text(json.dumps(entries, indent=1) + "\n")
    result.reference_forms.to_csv(output_fasta_path.with_suffix(".reference_forms.tsv"), sep="\t", index=False)
    return result


app = typer.Typer()


@app.command()
def main(  # noqa: PLR0913
    predictions: list[str] = typer.Option(
        ...,
        help="Paths or glob patterns to predictions.csv files. Repeat the flag for "
        "multiple files, or pass a single quoted glob pattern.",
    ),
    fasta: list[Path] = typer.Option(
        ...,
        help="Reference FASTA files to combine and extend. Repeat for multiple references or contaminant databases.",
    ),
    output_fasta: Path = typer.Option(..., help="Destination FASTA file with appended peptides."),
    score_min: float = typer.Option(..., help="Minimum calibrated_score of a prediction, from 0 to 1."),
    use_anchor_bags: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Use anchor-bag matching to find partial matches in FASTA. "
        "Requires sequence_with_bags column in predictions CSV.",
    ),
    require_full_coverage: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Only include peptides with full sequence coverage (no brackets in sequence_with_bags). "
        "Implies loading the sequence_with_bags column.",
    ),
    prefix: str = typer.Option(
        "alphanovo",
        help="Prefix for FASTA header identifiers. Headers are written as >a|{prefix}_{n}|{prefix}_{n}.",
    ),
    mass_equiv: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Remove peptides whose mass-equivalent variant is a subsequence of the reference FASTA.",
    ),
    mass_equiv_max_substitutions: int = typer.Option(
        2,
        help="Substitutions composed per mass-equivalent variant. Two catches reference peptides differing "
        "by two confusions, such as doubly deamidated peptidoforms; each further level multiplies the "
        "variant count by roughly an order of magnitude.",
    ),
    carbamidomethyl_amines: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="The sample is alkylated with iodoacetamide or chloroacetamide. Remove peptides that are a "
        "reference sequence plus one glycine at the start or beside a lysine or histidine, the "
        "spelling of carbamidomethyl on these sites; the glycine takes one of the mass-equivalent "
        "substitutions. A predicted carbamidomethyl cysteine is not read as CG or GC. Turn it off for samples "
        "without alkylation.",
    ),
    log_file: Path | None = typer.Option(
        None,
        help="Log file destination. Defaults to <output-fasta> with an .extend_fasta.log suffix.",
    ),
    workers: int = typer.Option(1, min=1, help="Processes scanning disjoint slices of the reference."),
) -> None:
    """Filter high-confidence peptides independently and append novel sequences to a FASTA."""
    output_fasta_path = output_fasta.resolve()
    configure_logging(log_file or output_fasta_path.with_suffix(".extend_fasta.log"))

    options = FilterOptions(
        score_min=score_min,
        use_anchor_bags=use_anchor_bags,
        use_mass_equiv=mass_equiv,
        mass_equiv_max_substitutions=mass_equiv_max_substitutions,
        carbamidomethyl_amines=carbamidomethyl_amines,
        require_full_coverage=require_full_coverage,
    )

    try:
        result = extend_fasta(
            predictions, [path.resolve() for path in fasta], output_fasta_path, options, prefix=prefix, workers=workers
        )
    except (FileNotFoundError, ValueError) as error:
        logger.error(str(error))
        raise typer.Exit(code=1) from error
    _log_filter_summary(result, output_fasta_path)


if __name__ == "__main__":
    app()
