"""CLI to extend a FASTA file with de novo peptide predictions the reference does not explain.

A spectrum takes part only if at least one of its candidates passes the score and length gate and,
under coverage scope ``all``, carries no unresolved anchor bag; every candidate of a participating
spectrum (all beams, at any score) is matched against the reference through three layers: exact
I/L-normalised substring, anchor-bag pattern, and mass-equivalent variants. A candidate carrying the
decoder's precursor penalty (negative stored score) does not fit the precursor and, by default,
takes no part in the explanation check. A spectrum whose candidates reach a canonical reference
entry or a contaminant is discarded whole. A spectrum reaching only non-canonical entries
contributes its best matching candidate in the reference's own spelling, tagged with the entries it
reached, under a ``{prefix}_nc_{n}`` accession. An unexplained spectrum contributes its best
candidate as a novel ``{prefix}_{n}`` entry. Appended candidates must pass the score gate and the
length bounds. The coverage scope decides which class may be built from a candidate with an
unresolved anchor bag: ``all`` bars bagged candidates from both classes, ``novel`` bars them from
novel entries only, since a non-canonical match is written in the reference's spelling and that
resolves the bag, and ``none`` never gates on bags. Within each class identical sequences are merged
across spectra.

Pass multiple prediction files by repeating ``--predictions`` once per file, or by giving a single
quoted glob pattern (e.g. ``--predictions "results/*/predictions.csv"``) which the tool expands
internally.

``--candidate-table`` additionally writes a parquet table with one row per candidate the run looked
at: every candidate of every participating spectrum and the top-ranked candidate of every spectrum
that was skipped, each with its reference match (layer, kind, entries reached), its spectrum's
verdict, and the sequence it was appended as. The skipped spectra's top candidates are classified
for the table only; they never change the appended entries.
"""

import gzip
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.anchor_bag_matcher import anchor_bag_search, is_searchable_pattern, parse_pattern
from alphanovo.utils.fasta_mapping import parse_fasta, peptide_search, validate_fasta_format
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import (
    CAM_MODIFICATION,
    DEAMIDATION_COLLAPSE,
    build_same_mass_table,
    collapse_deamidation,
    count_deamidation_reversions,
    generate_modified_mass_equivalent_variants,
    generate_variants,
)
from alphanovo.utils.peptides import normalize_peptide_sequence

REQUIRED_COLUMNS = ("peptide_prediction_detokenized_unmodified", "score", "spec_idx")
OPTIONAL_COLUMNS = ("beam_rank", "sequence_with_bags", "peptide_prediction_detokenized")
DETAIL_COLUMNS = ("prec_charge", "prec_mz")
CAM_MARKER = f"[{CAM_MODIFICATION}]"
UNKNOWN_MARKER = "<"
DEFAULT_CANONICAL_PREFIXES = ("sp|", "tr|", "NP_")
MASS_EQUIV_CHUNK_SIZE = 150_000
MAX_DEAMIDATION_REVERSIONS = 3
MAX_HEADER_PROTEINS = 5
LAYERS = ("exact", "anchor_bag", "mass_equiv")

UNMATCHED = 0
NONCANONICAL = 1
CANONICAL = 2
KIND_LABELS = {UNMATCHED: "unmatched", NONCANONICAL: "noncanonical", CANONICAL: "canonical"}
VERDICT_LABELS = {UNMATCHED: "unexplained", NONCANONICAL: "explained_noncanonical", CANONICAL: "discarded_canonical"}

WELL_POSITION_PATTERN = re.compile(r"_([A-H]\d{1,2})(?:_|$)")


class CoverageScope(StrEnum):
    """Which appended classes require a candidate without unresolved anchor bags.

    ``ALL`` also bars bagged candidates from letting their spectrum take part, so a spectrum
    whose every gated candidate is bagged is skipped before classification. ``NOVEL`` lets
    such spectra take part and appends a bagged candidate only when a non-canonical entry
    resolves it. ``NONE`` never gates on bags.
    """

    ALL = "all"
    NOVEL = "novel"
    NONE = "none"


def _extract_sample_id(path: Path) -> str:
    """Extract sample ID (well position) from prediction file path.

    Looks for well position pattern (A1-H12) first in the parent directory
    name, then in the filename stem (before ``_predictions``).  Falls back
    to the parent directory name if no well position is found in either.

    Examples:
        .../HumanP1_B3/predictions.csv -> "B3"
        .../20251126_OA3_Eno03_16p3min_MW_DDA_HumanP1_B3/... -> "B3"
        .../sample_A12/... -> "A12"
        .../alphanovo/Mouse_A10_predictions.csv -> "A10"
        .../unknown_dir/... -> "unknown_dir"
    """
    parent_name = path.parent.name
    match = WELL_POSITION_PATTERN.search(parent_name)
    if match:
        return match.group(1)
    file_stem = path.stem.replace("_predictions", "")
    match = WELL_POSITION_PATTERN.search(file_stem)
    if match:
        return match.group(1)
    return parent_name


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
        if any(ch in pattern for ch in "*?[]"):
            expanded_iter = sorted(glob(pattern))
        else:
            expanded_iter = [pattern]
        expanded = [Path(p) for p in expanded_iter]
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


@dataclass(slots=True)
class FilterOptions:
    """Options for the peptide filtering pipeline.

    Parameters
    ----------
    use_anchor_bags : bool
        Search partial sequence anchor bags against the reference FASTA.
    mass_equiv : bool
        Match candidates through mass-equivalent reference sequences.
    mass_equiv_max_substitutions : int
        Same-mass rewritings that may be composed when generating mass-equivalent
        variants. Raising it reaches reference peptides differing by several
        independent confusions, at a steeply higher variant count. Deamidation
        reversions are matched on top and do not count against it.
    require_full_coverage : CoverageScope
        Classes whose appended candidate must carry no unresolved anchor bag; see
        :class:`CoverageScope`.
    remove_precursor_penalty : bool
        Remove the negative precursor-mass penalty before score gating.
    sibling_requires_precursor_fit : bool
        Ignore candidates carrying the precursor penalty (negative stored score) in the
        explanation check, so a penalised candidate neither discards nor explains its
        spectrum. Independent of ``remove_precursor_penalty``, which only concerns the gate
        on the appended candidate; a penalised candidate that itself reaches the reference
        is still never appended as a novel entry.
    min_length : int | None
        Shortest appended sequence, inclusive: the prediction for a novel entry,
        the reference spelling for a non-canonical-supported one.
    max_length : int | None
        Longest appended sequence, inclusive, measured the same way.
    canonical_prefixes : tuple[str, ...]
        Header-ID prefixes marking canonical reference entries. Every other
        reference entry is non-canonical; contaminants are always canonical.
    """

    use_anchor_bags: bool = True
    mass_equiv: bool = True
    mass_equiv_max_substitutions: int = 2
    require_full_coverage: CoverageScope = CoverageScope.NONE
    remove_precursor_penalty: bool = False
    sibling_requires_precursor_fit: bool = True
    min_length: int | None = None
    max_length: int | None = None
    canonical_prefixes: tuple[str, ...] = DEFAULT_CANONICAL_PREFIXES

    def __post_init__(self) -> None:
        self.require_full_coverage = CoverageScope(self.require_full_coverage)


@dataclass(slots=True)
class AppendedPeptide:
    """One entry appended to the output FASTA.

    Parameters
    ----------
    sequence : str
        Sequence written to the FASTA: the I/L-normalised de novo spelling of a novel
        entry, or the reference's own spelling of a non-canonical-supported one.
    predicted_sequence : str
        I/L-normalised de novo spelling of the first candidate that produced the entry.
    matched_protein : str | None
        Non-canonical entry the appended spelling was sliced from, if any.
    samples : set[str]
        Sample IDs of the prediction files whose spectra selected this sequence.
    best_score : float
        Highest gated score among the spectra that selected this sequence.
    best_beam_rank : int
        Lowest beam rank among the spectra that selected this sequence.
    n_spectra : int
        Number of spectra that selected this sequence.
    noncanonical_layer : str | None
        Matching layer that reached non-canonical reference entries, if any.
    noncanonical_proteins : list[str]
        Sorted IDs of the non-canonical reference entries reached.
    bag_pattern : str | None
        Anchor-bag pattern of the candidate behind ``predicted_sequence``, when it carried
        an unresolved bag.
    n_bagged_spectra : int
        Number of the ``n_spectra`` whose selected candidate carried an unresolved bag.
    """

    sequence: str
    predicted_sequence: str
    matched_protein: str | None
    samples: set[str]
    best_score: float
    best_beam_rank: int
    n_spectra: int
    noncanonical_layer: str | None
    noncanonical_proteins: list[str]
    bag_pattern: str | None
    n_bagged_spectra: int

    @property
    def entry_class(self) -> str:
        """``noncanonical`` when a non-canonical entry supports the sequence, else ``novel``."""
        return "noncanonical" if self.noncanonical_layer is not None else "novel"


class _Interner:
    """Map strings to dense integer codes; code 0 is reserved for the empty string."""

    def __init__(self) -> None:
        self.strings: list[str] = [""]
        self._index: dict[str, int] = {"": 0}

    def encode(self, series: pd.Series) -> np.ndarray:
        for value in pd.unique(series):
            if value not in self._index:
                self._index[value] = len(self.strings)
                self.strings.append(value)
        return series.map(self._index).to_numpy(dtype=np.int64)


@dataclass
class _CandidateTable:
    """Candidate rows of every prediction file, with strings interned to codes."""

    rows: pd.DataFrame
    peptides: _Interner
    bags: _Interner
    modified: _Interner
    predictions: _Interner
    samples: list[str]
    files: list[str]
    summary_entries: list[str]
    total_rows: int


def _optional_text(frame: pd.DataFrame, column: str, marker: str) -> np.ndarray:
    """Return the column's values that carry ``marker``; everything else, including a missing column, is empty."""
    if column not in frame:
        return np.full(len(frame), "", dtype=object)
    text = frame[column].fillna("").astype(str).str.strip()
    return text.where(text.str.contains(marker, regex=False), "").to_numpy()


def _read_prediction_rows(path: Path, options: FilterOptions, *, details: bool = False) -> tuple[pd.DataFrame, int]:
    """Load the candidate rows of one prediction CSV.

    Rows with a missing sequence, score or spectrum index and rows whose sequence
    carries the unknown token are not candidates. Anchor-bag patterns and modified
    strings are kept only when they carry a bag or a carbamidomethyl token, since
    those are the only forms the matching layers use. The precursor penalty is
    recorded from the stored score before ``remove_precursor_penalty`` lifts it.
    With ``details`` the rows also carry the prediction as written and the precursor
    charge and m/z, which only the candidate table reads.
    """
    available = set(pd.read_csv(path, nrows=0).columns)
    missing = [column for column in REQUIRED_COLUMNS if column not in available]
    if missing:
        raise ValueError(f"{path} lacks required prediction columns: {', '.join(missing)}")
    optional = [*OPTIONAL_COLUMNS, *(DETAIL_COLUMNS if details else ())]
    columns = [*REQUIRED_COLUMNS, *(column for column in optional if column in available)]
    frame = pd.read_csv(path, usecols=columns)
    total = len(frame)
    frame = frame.dropna(subset=list(REQUIRED_COLUMNS))

    # Vectorised normalize_peptide_sequence: strip, upper-case, collapse L onto I.
    peptide = frame["peptide_prediction_detokenized_unmodified"].astype(str).str.strip().str.upper()
    keep = (peptide != "") & ~peptide.str.contains(UNKNOWN_MARKER, regex=False)
    frame = frame[keep]
    peptide = peptide[keep].str.replace("L", "I", regex=False)

    score = frame["score"].astype(float)
    penalised = (score < 0).to_numpy()
    if options.remove_precursor_penalty:
        score = score.where(score >= 0, score + 1)
    beam_rank = frame["beam_rank"].astype(int).to_numpy() if "beam_rank" in frame else np.zeros(len(frame), dtype=int)

    rows = pd.DataFrame(
        {
            "spec_idx": frame["spec_idx"].astype(int).to_numpy(),
            "beam_rank": beam_rank,
            "score": score.to_numpy(),
            "penalised": penalised,
            "peptide": peptide.to_numpy(),
            "bag": _optional_text(frame, "sequence_with_bags", "["),
            "modified": _optional_text(frame, "peptide_prediction_detokenized", CAM_MARKER),
        }
    )
    if details:
        written = frame.get("peptide_prediction_detokenized", frame["peptide_prediction_detokenized_unmodified"])
        rows["prediction"] = written.astype(str).str.strip().to_numpy()
        for column in DETAIL_COLUMNS:
            rows[column] = frame[column].astype(float).to_numpy() if column in frame else np.nan
    return rows, total


def build_summary_line(label: str, total: int, candidates: int, spectra: int) -> str:
    """Format a summary line describing one prediction file.

    Parameters
    ----------
    label : str
        Identifier for the prediction batch, typically the filename.
    total : int
        Number of rows inspected in the CSV.
    candidates : int
        Number of rows retained as candidates.
    spectra : int
        Number of distinct spectra among the candidates.

    Returns
    -------
    str
        Human-readable summary string suitable for printing.
    """
    return f"- {label}: rows={total:,} | candidates={candidates:,} | spectra={spectra:,}"


def _aggregate_candidates(
    prediction_paths: list[Path], options: FilterOptions, *, details: bool = False
) -> _CandidateTable:
    """Load every prediction file into one interned candidate table."""
    peptides, bags, modified, predictions = _Interner(), _Interner(), _Interner(), _Interner()
    frames: list[pd.DataFrame] = []
    samples: list[str] = []
    files: list[str] = []
    summary_entries: list[str] = []
    total_rows = 0
    for file_code, path in enumerate(prediction_paths):
        rows, file_total = _read_prediction_rows(path, options, details=details)
        columns = {
            "file": np.full(len(rows), file_code, dtype=np.int64),
            "spec_idx": rows["spec_idx"].to_numpy(),
            "beam_rank": rows["beam_rank"].to_numpy(),
            "score": rows["score"].to_numpy(),
            "penalised": rows["penalised"].to_numpy(),
            "peptide": peptides.encode(rows["peptide"]),
            "bag": bags.encode(rows["bag"]),
            "modified": modified.encode(rows["modified"]),
        }
        if details:
            columns["prediction"] = predictions.encode(rows["prediction"])
            for column in DETAIL_COLUMNS:
                columns[column] = rows[column].to_numpy()
        frames.append(pd.DataFrame(columns))
        samples.append(_extract_sample_id(path))
        files.append(path.name)
        summary_entries.append(build_summary_line(path.name, file_total, len(rows), rows["spec_idx"].nunique()))
        total_rows += file_total
        logger.info(f"Loaded {path.name}: {len(rows):,} candidates from {file_total:,} rows")
    return _CandidateTable(
        rows=pd.concat(frames, ignore_index=True),
        peptides=peptides,
        bags=bags,
        modified=modified,
        predictions=predictions,
        samples=samples,
        files=files,
        summary_entries=summary_entries,
        total_rows=total_rows,
    )


@dataclass
class _ReferenceHits:
    """Reference protein IDs reached by each interned code, per matching layer."""

    exact: dict[int, set[str]]
    anchor_bag: dict[int, set[str]]
    mass_equiv: dict[int, set[str]]
    mass_equiv_variants: dict[int, set[str]]
    bag_patterns_searched: int
    mass_equiv_searched: int


def _search_anchor_bags(patterns: Sequence[str], reference: Mapping[str, str]) -> tuple[dict[str, set[str]], int]:
    """Match searchable anchor-bag patterns against the reference.

    Parameters
    ----------
    patterns : Sequence[str]
        Anchor-bag patterns such as ``ABCD[EFGH]IJ``. Patterns without a long
        enough anchor are skipped.
    reference : Mapping[str, str]
        Parsed FASTA as ``{protein_id: sequence}``.

    Returns
    -------
    tuple[dict[str, set[str]], int]
        Matched pattern -> protein IDs, and the number of patterns searched.
    """
    searchable = [pattern for pattern in patterns if is_searchable_pattern(pattern)]
    if not searchable:
        return {}, 0
    _, pattern_to_proteins, _ = anchor_bag_search(searchable, dict(reference))
    return dict(pattern_to_proteins), len(searchable)


def _match_allowing_deamidation(
    variant: str,
    proteins: Iterable[str],
    reference: Mapping[str, str],
    normalized_cache: dict[str, tuple[str, str]],
) -> dict[str, set[str]]:
    """Reference spellings that ``variant`` reaches through deamidation reversions alone.

    ``proteins`` hold ``variant`` once N/D and Q/E are collapsed. A site counts when
    every differing residue is a written D at a reference N or a written E at a
    reference Q, and at most ``MAX_DEAMIDATION_REVERSIONS`` residues differ.
    """
    collapsed_variant = variant.translate(DEAMIDATION_COLLAPSE)
    spellings: dict[str, set[str]] = defaultdict(set)
    for protein in proteins:
        cached = normalized_cache.get(protein)
        if cached is None:
            normalized = normalize_peptide_sequence(reference[protein])
            cached = normalized_cache[protein] = (normalized, normalized.translate(DEAMIDATION_COLLAPSE))
        normalized, collapsed = cached
        index = collapsed.find(collapsed_variant)
        while index >= 0:
            spelling = normalized[index : index + len(variant)]
            reversions = count_deamidation_reversions(variant, spelling)
            if reversions is not None and reversions <= MAX_DEAMIDATION_REVERSIONS:
                spellings[spelling].add(protein)
            index = collapsed.find(collapsed_variant, index + 1)
    return spellings


def _search_mass_equivalents(
    forms: Sequence[tuple[int, str, str]],
    reference: Mapping[str, str],
    max_substitutions: int,
    chunk_size: int = MASS_EQUIV_CHUNK_SIZE,
) -> dict[int, dict[str, set[str]]]:
    """Find peptides whose mass-equivalent variants occur in the reference.

    Two kinds of variants are generated: same-mass rewritings (GG/N, AG/Q, ...) of the
    unmodified peptide, and CG/GC expansions of carbamidomethylated cysteines from the
    modified prediction strings. Every variant, and the peptide itself, may in addition
    differ from the reference by deamidation: a written D at a reference N or a written
    E at a reference Q, at up to ``MAX_DEAMIDATION_REVERSIONS`` residues. These
    reversions do not count against ``max_substitutions``. They are found by searching
    with N/D and Q/E collapsed and checking each hit against the reference residues,
    which adds no variants. Variants are generated and searched in chunks so the variant
    table never holds the whole panel at once.

    Parameters
    ----------
    forms : Sequence[tuple[int, str, str]]
        Mass-form code, I/L-normalised peptide and optional carbamidomethyl-carrying
        modified string for each distinct candidate form.
    reference : Mapping[str, str]
        Parsed FASTA as ``{protein_id: sequence}``.
    max_substitutions : int
        Maximum same-mass rewritings or carbamidomethyl-site conversions
        per variant. The two variant families are generated separately.
    chunk_size : int
        Peptides whose variants are searched together.

    Returns
    -------
    dict[int, dict[str, set[str]]]
        Matched mass-form code -> I/L-normalised reference spelling of the match ->
        protein IDs containing that spelling.
    """
    swap_table = build_same_mass_table()
    hits: dict[int, dict[str, set[str]]] = defaultdict(dict)
    normalized_cache: dict[str, tuple[str, str]] = {}
    for start in range(0, len(forms), chunk_size):
        block = forms[start : start + chunk_size]
        variant_to_forms: dict[str, set[int]] = defaultdict(set)
        peptides: dict[int, str] = {}
        for form, peptide, modified in block:
            peptides[form] = peptide
            variant_to_forms[peptide].add(form)
            for variant in generate_variants(peptide, swap_table, max_substitutions):
                variant_to_forms[variant].add(form)
            if modified:
                for variant in generate_modified_mass_equivalent_variants(modified, max_substitutions):
                    variant_to_forms[normalize_peptide_sequence(variant)].add(form)
        logger.info(
            f"Mass-equivalent chunk {start // chunk_size + 1}: {len(block):,} candidate forms, "
            f"{len(variant_to_forms):,} variants"
        )
        _, variant_to_proteins, _ = peptide_search(
            list(variant_to_forms), dict(reference), normalizer=collapse_deamidation
        )
        for variant, proteins in variant_to_proteins.items():
            spellings = _match_allowing_deamidation(variant, proteins, reference, normalized_cache)
            for spelling, matched in spellings.items():
                for form in variant_to_forms[variant]:
                    if spelling != peptides[form]:
                        hits[form].setdefault(spelling, set()).update(matched)
    return dict(hits)


def _flag_codes(codes: Iterable[int], size: int) -> np.ndarray:
    flags = np.zeros(size, dtype=bool)
    flags[list(codes)] = True
    return flags


def _classify_candidates(
    table: _CandidateTable, rows: pd.DataFrame, reference: Mapping[str, str], options: FilterOptions
) -> _ReferenceHits:
    """Explain every candidate form of ``rows`` through the three matching layers in order.

    A row is handed to the next layer unless the previous one reached a canonical
    entry for it, so a non-canonical match is still checked for a canonical
    explanation: the exact layer works on the peptide, the anchor-bag layer on the
    row's own bag pattern, and the mass-equivalent layer on the peptide together with
    its carbamidomethylated forms. ``rows`` are interned against ``table`` and may
    extend beyond ``table.rows``.
    """
    peptide_values = table.peptides.strings

    def canonical_hits(hits: dict[int, set[str]]) -> dict[int, set[str]]:
        return {
            code: ids for code, ids in hits.items() if any(name.startswith(options.canonical_prefixes) for name in ids)
        }

    peptide_codes = np.unique(rows["peptide"].to_numpy())
    _, exact_by_name, _ = peptide_search(
        [peptide_values[code] for code in peptide_codes], dict(reference), normalizer=normalize_peptide_sequence
    )
    exact = {
        code: exact_by_name[peptide_values[code]] for code in peptide_codes if peptide_values[code] in exact_by_name
    }
    logger.info(f"Exact layer: {len(exact):,} of {len(peptide_codes):,} peptides reach the reference")
    pending = ~_flag_codes(canonical_hits(exact), len(peptide_values))[rows["peptide"].to_numpy()]

    anchor_bag: dict[int, set[str]] = {}
    bag_patterns_searched = 0
    if options.use_anchor_bags:
        bag_values = table.bags.strings
        bag_codes = np.unique(rows.loc[pending & (rows["bag"].to_numpy() != 0), "bag"])
        bag_by_name, bag_patterns_searched = _search_anchor_bags([bag_values[code] for code in bag_codes], reference)
        anchor_bag = {code: bag_by_name[bag_values[code]] for code in bag_codes if bag_values[code] in bag_by_name}
        logger.info(f"Anchor-bag layer: {len(anchor_bag):,} of {bag_patterns_searched:,} searched patterns match")
        pending &= ~_flag_codes(canonical_hits(anchor_bag), len(bag_values))[rows["bag"].to_numpy()]

    mass_equiv: dict[int, set[str]] = {}
    mass_equiv_variants: dict[int, set[str]] = {}
    mass_equiv_searched = 0
    if options.mass_equiv:
        remaining = rows.loc[pending, ["peptide", "modified"]].drop_duplicates()
        form_offset = len(peptide_values)
        forms = [
            (
                peptide_code if modified_code == 0 else form_offset + modified_code,
                peptide_values[peptide_code],
                table.modified.strings[modified_code],
            )
            for peptide_code, modified_code in remaining.itertuples(index=False)
        ]
        mass_equiv_searched = len(forms)
        logger.info(f"Mass-equivalent layer: {mass_equiv_searched:,} candidate forms pending")
        hits_by_form = _search_mass_equivalents(
            forms,
            reference,
            options.mass_equiv_max_substitutions,
        )
        for code, _, _ in forms:
            by_variant = hits_by_form.get(code)
            if by_variant:
                mass_equiv[code] = set().union(*by_variant.values())
                mass_equiv_variants[code] = set(by_variant)
        logger.info(f"Mass-equivalent layer: {len(mass_equiv):,} candidate forms reach the reference")

    return _ReferenceHits(
        exact, anchor_bag, mass_equiv, mass_equiv_variants, bag_patterns_searched, mass_equiv_searched
    )


def _locate_query(query: str, layer: str, normalized_protein: str) -> tuple[int, int] | None:
    """Offset and length where ``query`` first satisfies a normalised protein sequence.

    Exact peptides and mass-equivalent variants are plain substrings. An anchor-bag
    pattern matches where its anchors occur verbatim and each bag covers a window with
    the same residue multiset, so the reference ordering inside a bag is recovered from
    the position.
    """
    if layer != "anchor_bag":
        index = normalized_protein.find(query)
        return (index, len(query)) if index >= 0 else None
    elements = parse_pattern(query)
    lengths = [len(element) if isinstance(element, str) else sum(element.values()) for element in elements]
    total = sum(lengths)
    for start in range(len(normalized_protein) - total + 1):
        offset = start
        for element, length in zip(elements, lengths, strict=True):
            segment = normalized_protein[offset : offset + length]
            if isinstance(element, str):
                if segment != element:
                    break
            elif Counter(segment) != element:
                break
            offset += length
        else:
            return start, total
    return None


def _reference_spelling(
    queries: Iterable[str],
    layer: str,
    proteins: Iterable[str],
    reference: Mapping[str, str],
    normalized_cache: dict[str, str],
) -> tuple[str, str]:
    """Raw reference substring behind a non-canonical match, and the entry it came from.

    Proteins are tried in sorted order; the first one where any query locates wins.

    Raises
    ------
    ValueError
        If no query locates in any of the matched proteins.
    """
    sorted_queries = sorted(queries)
    sorted_proteins = sorted(proteins)
    for protein in sorted_proteins:
        raw = reference[protein]
        normalized = normalized_cache.get(protein)
        if normalized is None:
            normalized = normalized_cache[protein] = normalize_peptide_sequence(raw)
        for query in sorted_queries:
            hit = _locate_query(query, layer, normalized)
            if hit is not None:
                start, length = hit
                return raw[start : start + length], protein
    raise ValueError(f"Could not locate {layer} match {sorted_queries} in {sorted_proteins}")


def _kind_lookup(
    hits: Mapping[int, set[str]],
    size: int,
    is_canonical: Callable[[str], bool],
    contaminant_ids: frozenset[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Per-code match kind (unmatched, non-canonical only, canonical) and contaminant flag."""
    kind = np.zeros(size, dtype=np.int8)
    contaminant = np.zeros(size, dtype=bool)
    for code, proteins in hits.items():
        kind[code] = CANONICAL if any(is_canonical(protein) for protein in proteins) else NONCANONICAL
        contaminant[code] = any(protein in contaminant_ids for protein in proteins)
    return kind, contaminant


@dataclass
class FilterStats:
    """Statistics from the filtering pipeline.

    Row, peptide and candidate-form counts describe the matching layers; spectrum counts describe
    the per-spectrum rule, and partition the spectra seen. ``skipped_no_candidate``
    are spectra none of whose candidates passes the gate; they are dropped before
    classification, so the discard and explained counts refer to spectra with at
    least one passing candidate. A spectrum reaching a contaminant counts under
    ``discarded_contaminant`` even when it also reaches another canonical entry.
    ``penalised_siblings_ignored`` counts the candidate rows of those spectra whose
    stored score carries the precursor penalty and which therefore took no part in
    the explanation check. ``appended_noncanonical_bag_only`` counts the non-canonical
    entries every spectrum of which selected a bagged candidate, the entries coverage
    scope ``all`` would not have written.
    """

    total_rows: int
    candidate_rows: int
    unique_peptides: int
    exact_match: int
    bag_patterns_searched: int
    bag_match: int
    mass_equiv_searched: int
    mass_equiv_match: int
    spectra: int
    skipped_no_candidate: int
    penalised_siblings_ignored: int
    discarded_canonical: int
    discarded_contaminant: int
    explained_noncanonical: int
    unexplained: int
    selected: int
    appended: int
    appended_novel: int
    appended_noncanonical: int
    appended_noncanonical_bag_only: int


@dataclass
class FilterResult:
    """Result of the peptide filtering pipeline."""

    appended: list[AppendedPeptide]
    stats: FilterStats
    summary_entries: list[str]
    options: FilterOptions

    @property
    def novel_peptides(self) -> list[str]:
        """Appended sequences in output order."""
        return [entry.sequence for entry in self.appended]

    @property
    def peptide_to_samples(self) -> dict[str, set[str]]:
        """Sample IDs behind each appended sequence."""
        return {entry.sequence: entry.samples for entry in self.appended}


def _absorb(target: AppendedPeptide, source: AppendedPeptide) -> None:
    """Merge ``source`` into ``target``.

    The target keeps its own predicted spelling and matched protein; the earliest
    non-canonical layer wins and the reached entries are unioned.
    """
    target.samples |= source.samples
    target.best_score = max(target.best_score, source.best_score)
    target.best_beam_rank = min(target.best_beam_rank, source.best_beam_rank)
    target.n_spectra += source.n_spectra
    target.n_bagged_spectra += source.n_bagged_spectra
    if source.noncanonical_layer is not None:
        if target.noncanonical_layer is None or LAYERS.index(source.noncanonical_layer) < LAYERS.index(
            target.noncanonical_layer
        ):
            target.noncanonical_layer = source.noncanonical_layer
        target.noncanonical_proteins = sorted(set(target.noncanonical_proteins) | set(source.noncanonical_proteins))


def _fold(entries: Iterable[AppendedPeptide], key: Callable[[AppendedPeptide], str]) -> list[AppendedPeptide]:
    """Merge entries sharing ``key`` into one entry carrying that key as its sequence."""
    folded: dict[str, AppendedPeptide] = {}
    for entry in sorted(entries, key=lambda entry: key(entry) != entry.sequence):
        sequence = key(entry)
        target = folded.get(sequence)
        if target is None:
            folded[sequence] = replace(
                entry,
                sequence=sequence,
                samples=set(entry.samples),
                noncanonical_proteins=list(entry.noncanonical_proteins),
            )
        else:
            _absorb(target, entry)
    return list(folded.values())


def _within_length_bounds(length: int, options: FilterOptions) -> bool:
    """Whether an appended sequence of this length passes the inclusive length bounds."""
    lower_ok = options.min_length is None or length >= options.min_length
    upper_ok = options.max_length is None or length <= options.max_length
    return lower_ok and upper_ok


def _score_gate(table: _CandidateTable, min_score: float) -> np.ndarray:
    """Row mask: the candidate reaches the score gate."""
    return table.rows["score"].to_numpy() >= min_score


def _unbagged(table: _CandidateTable) -> np.ndarray:
    """Row mask: the candidate carries no unresolved anchor bag."""
    return table.rows["bag"].to_numpy() == 0


def _participation_gate(table: _CandidateTable, min_score: float, options: FilterOptions) -> np.ndarray:
    """Row mask: the candidate reaches the score gate and, under scope ``all``, carries no unresolved bag."""
    gate = _score_gate(table, min_score)
    if options.require_full_coverage == CoverageScope.ALL:
        gate &= _unbagged(table)
    return gate


def _predicted_in_bounds(table: _CandidateTable, options: FilterOptions) -> np.ndarray:
    """Row mask: the candidate's own sequence lies within the length bounds."""
    strings = table.peptides.strings
    by_code = np.fromiter(
        (_within_length_bounds(len(value), options) for value in strings), dtype=bool, count=len(strings)
    )
    return by_code[table.rows["peptide"].to_numpy()]


def _drop_spectra_without_candidates(
    table: _CandidateTable, min_score: float, options: FilterOptions, *, keep_skipped_top: bool = False
) -> tuple[int, pd.DataFrame | None]:
    """Remove spectra none of whose candidates could be appended.

    The length test uses the candidate's own sequence, because the reference spelling of
    a non-canonical match is not known before classification. A spectrum with one passing
    candidate keeps all its candidates, so sub-threshold siblings still take part in the
    explanation check. Under coverage scope ``novel`` a bagged candidate lets its spectrum
    take part, so a non-canonical match on it can be appended; a novel entry still needs an
    unbagged candidate.

    Returns the number of spectra dropped and, with ``keep_skipped_top``, the top-ranked
    candidate row of each dropped spectrum for the candidate table.
    """
    passing = _participation_gate(table, min_score, options) & _predicted_in_bounds(table, options)
    grouped = pd.Series(passing).groupby([table.rows["file"], table.rows["spec_idx"]])
    participates = grouped.transform("any").to_numpy()
    skipped_top = None
    if keep_skipped_top:
        skipped_rows = table.rows.loc[~participates].sort_values(["file", "spec_idx", "beam_rank"], kind="stable")
        skipped_top = skipped_rows.drop_duplicates(["file", "spec_idx"]).reset_index(drop=True)
    table.rows = table.rows.loc[participates].reset_index(drop=True)
    per_spectrum = grouped.any()
    skipped = int((~per_spectrum).sum())
    logger.info(f"Spectra without a passing candidate: {skipped:,} of {len(per_spectrum):,} skipped")
    return skipped, skipped_top


@dataclass
class _RowMatches:
    """Reference match of each candidate row.

    ``layer`` is the first layer that reached the reference (1 exact, 2 anchor bag, 3
    mass-equivalent, 0 none), ``kind`` the strongest kind reached by any layer, and
    ``codes`` the row's hit codes per layer (peptide, bag pattern, mass form).
    """

    layer: np.ndarray
    kind: np.ndarray
    contaminant: np.ndarray
    codes: tuple[np.ndarray, np.ndarray, np.ndarray]


def _match_rows(
    rows: pd.DataFrame,
    table: _CandidateTable,
    hits: _ReferenceHits,
    options: FilterOptions,
    contaminant_ids: frozenset[str],
) -> _RowMatches:
    """Resolve the per-code hits of the three layers into a per-row match."""
    peptide_values = table.peptides.strings

    def is_canonical(protein_id: str) -> bool:
        return protein_id.startswith(options.canonical_prefixes) or protein_id in contaminant_ids

    exact_kind, exact_contaminant = _kind_lookup(hits.exact, len(peptide_values), is_canonical, contaminant_ids)
    bag_kind, bag_contaminant = _kind_lookup(hits.anchor_bag, len(table.bags.strings), is_canonical, contaminant_ids)
    peptide = rows["peptide"].to_numpy()
    bag = rows["bag"].to_numpy()
    modified = rows["modified"].to_numpy()
    mass_form = np.where(modified == 0, peptide, len(peptide_values) + modified)
    mass_kind, mass_contaminant = _kind_lookup(
        hits.mass_equiv,
        len(peptide_values) + len(table.modified.strings),
        is_canonical,
        contaminant_ids,
    )
    layer = np.select(
        [exact_kind[peptide] > UNMATCHED, bag_kind[bag] > UNMATCHED, mass_kind[mass_form] > UNMATCHED],
        [1, 2, 3],
        0,
    )
    kind = np.maximum.reduce([exact_kind[peptide], bag_kind[bag], mass_kind[mass_form]])
    contaminant = exact_contaminant[peptide] | bag_contaminant[bag] | mass_contaminant[mass_form]
    return _RowMatches(layer, kind, contaminant, (peptide, bag, mass_form))


def _explaining(
    rows: pd.DataFrame, matches: _RowMatches, options: FilterOptions
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row kind and contaminant flag as they count towards the spectrum verdict, and the rows ignored.

    With ``sibling_requires_precursor_fit`` a penalised row counts as unmatched, so it
    neither discards nor explains its spectrum.
    """
    if options.sibling_requires_precursor_fit:
        ignored = rows["penalised"].to_numpy()
    else:
        ignored = np.zeros(len(rows), dtype=bool)
    return np.where(ignored, UNMATCHED, matches.kind), matches.contaminant & ~ignored, ignored


def _select_per_spectrum(  # noqa: PLR0913
    table: _CandidateTable,
    hits: _ReferenceHits,
    reference: Mapping[str, str],
    min_score: float,
    options: FilterOptions,
    contaminant_ids: frozenset[str],
) -> tuple[list[AppendedPeptide], dict[str, int], dict[int, str]]:
    """Apply the per-spectrum rule and return one candidate per surviving spectrum.

    A candidate explained by non-canonical entries is appended in the reference's own
    spelling, sliced from the first matched entry where its match locates; the length
    bounds are checked on that slice, so the next-best candidate of the spectrum is
    tried when the slice falls outside them. When ``sibling_requires_precursor_fit`` is
    set, penalised candidates contribute nothing to the spectrum verdict; their own
    match still keeps them out of the novel entries. The coverage scope decides whether a
    candidate with an unresolved bag may be appended as a novel entry (scope ``none``) or
    through a non-canonical match (scopes ``none`` and ``novel``). The third result maps
    the index of each selected row in ``table.rows`` to the sequence it was appended as.
    """
    rows = table.rows
    peptide_values = table.peptides.strings
    matches = _match_rows(rows, table, hits, options, contaminant_ids)
    layer, kind = matches.layer, matches.kind
    explaining_kind, explaining_contaminant, ignored = _explaining(rows, matches, options)

    spectrum_keys = [rows["file"], rows["spec_idx"]]
    spectrum_kind = pd.Series(explaining_kind).groupby(spectrum_keys).transform("max").to_numpy()

    score_gate = _score_gate(table, min_score)
    unbagged = _unbagged(table)
    novel_gate = score_gate & (unbagged | (options.require_full_coverage == CoverageScope.NONE))
    noncanonical_gate = score_gate & (unbagged | (options.require_full_coverage != CoverageScope.ALL))
    novel_rows = (spectrum_kind == UNMATCHED) & (kind == UNMATCHED) & novel_gate & _predicted_in_bounds(table, options)
    noncanonical_rows = (spectrum_kind == NONCANONICAL) & (kind == NONCANONICAL) & noncanonical_gate
    candidates = novel_rows | noncanonical_rows
    ordered = (
        rows.loc[candidates]
        .assign(layer=layer[candidates], kind=kind[candidates])
        .sort_values(["file", "spec_idx", "score", "beam_rank"], ascending=[True, True, False, True], kind="stable")
    )

    def make_entry(row, sequence: str, matched_protein: str | None, layer_name: str | None, proteins: list[str]):  # noqa: ANN001, ANN202
        return AppendedPeptide(
            sequence=sequence,
            predicted_sequence=peptide_values[row.peptide],
            matched_protein=matched_protein,
            samples={table.samples[row.file]},
            best_score=float(row.score),
            best_beam_rank=int(row.beam_rank),
            n_spectra=1,
            noncanonical_layer=layer_name,
            noncanonical_proteins=proteins,
            bag_pattern=table.bags.strings[row.bag] or None,
            n_bagged_spectra=int(row.bag != 0),
        )

    novel = ordered.loc[ordered["kind"] == UNMATCHED].drop_duplicates(["file", "spec_idx"])
    entries: list[AppendedPeptide] = [
        make_entry(row, peptide_values[row.peptide], None, None, []) for row in novel.itertuples(index=False)
    ]
    selected: dict[int, str] = {
        int(index): peptide_values[code] for index, code in zip(novel.index, novel["peptide"], strict=True)
    }

    layer_hits = {1: hits.exact, 2: hits.anchor_bag, 3: hits.mass_equiv}
    normalized_cache: dict[str, str] = {}
    taken: set[tuple[int, int]] = set()
    for row in ordered.loc[ordered["kind"] == NONCANONICAL].itertuples():
        spectrum = (row.file, row.spec_idx)
        if spectrum in taken:
            continue
        layer_name = LAYERS[row.layer - 1]
        if row.layer == 1:
            queries = {peptide_values[row.peptide]}
            hit_code = row.peptide
        elif row.layer == 2:
            queries = {table.bags.strings[row.bag]}
            hit_code = row.bag
        else:
            hit_code = row.peptide if row.modified == 0 else len(peptide_values) + row.modified
            queries = hits.mass_equiv_variants[hit_code]
        proteins = sorted(layer_hits[row.layer][hit_code])
        sequence, matched_protein = _reference_spelling(queries, layer_name, proteins, reference, normalized_cache)
        if not _within_length_bounds(len(sequence), options):
            continue
        taken.add(spectrum)
        entries.append(make_entry(row, sequence, matched_protein, layer_name, proteins))
        selected[int(row.Index)] = sequence

    verdict = (
        pd.DataFrame({"kind": explaining_kind, "contaminant": explaining_contaminant})
        .groupby(spectrum_keys)
        .agg(kind=("kind", "max"), contaminant=("contaminant", "any"))
    )
    counts = {
        "spectra": len(verdict),
        "penalised_siblings_ignored": int(ignored.sum()),
        "discarded_contaminant": int(verdict["contaminant"].sum()),
        "discarded_canonical": int(((verdict["kind"] == CANONICAL) & ~verdict["contaminant"]).sum()),
        "explained_noncanonical": int((verdict["kind"] == NONCANONICAL).sum()),
        "unexplained": int((verdict["kind"] == UNMATCHED).sum()),
        "selected": len(entries),
    }
    return entries, counts, selected


def _matched_proteins(
    matches: _RowMatches, hits: _ReferenceHits, options: FilterOptions, contaminant_ids: frozenset[str]
) -> np.ndarray:
    """Reference entries each matched row reached, canonical and contaminant entries first, capped like headers."""
    layer_hits = (hits.exact, hits.anchor_bag, hits.mass_equiv)

    def leading(protein_id: str) -> bool:
        return protein_id.startswith(options.canonical_prefixes) or protein_id in contaminant_ids

    cache: dict[tuple[int, ...], str] = {}
    text = np.full(len(matches.kind), "", dtype=object)
    for index in np.flatnonzero(matches.kind > UNMATCHED):
        key = tuple(int(codes[index]) for codes in matches.codes)
        formatted = cache.get(key)
        if formatted is None:
            reached = set().union(*(layer.get(code, set()) for layer, code in zip(layer_hits, key, strict=True)))
            ordered = sorted(reached, key=lambda name: (not leading(name), name))
            shown = ordered[:MAX_HEADER_PROTEINS]
            extra = len(ordered) - len(shown)
            formatted = cache[key] = ";".join(shown) + (f"+{extra}" if extra else "")
        text[index] = formatted
    return text


def _write_candidate_table(  # noqa: PLR0913
    path: Path,
    table: _CandidateTable,
    rows: pd.DataFrame,
    participates: np.ndarray,
    hits: _ReferenceHits,
    options: FilterOptions,
    contaminant_ids: frozenset[str],
    selected: Mapping[int, str],
) -> None:
    """Write one row per classified candidate with its match, its spectrum's verdict and its appended sequence.

    ``rows`` are the participating rows followed by the top candidate of every skipped
    spectrum; ``participates`` marks the former and ``selected`` maps positions of the
    former to the sequence they were appended as. Skipped spectra carry the verdict
    ``skipped_no_candidate`` whatever their top candidate matched.
    """
    matches = _match_rows(rows, table, hits, options, contaminant_ids)
    explaining_kind, explaining_contaminant, _ = _explaining(rows, matches, options)
    spectrum_keys = [rows["file"], rows["spec_idx"]]
    spectrum_kind = pd.Series(explaining_kind).groupby(spectrum_keys).transform("max")
    spectrum_contaminant = pd.Series(explaining_contaminant).groupby(spectrum_keys).transform("any").to_numpy()
    verdict = spectrum_kind.map(VERDICT_LABELS).to_numpy(dtype=object)
    verdict[spectrum_contaminant] = "discarded_contaminant"
    verdict[~participates] = "skipped_no_candidate"
    match_kind = pd.Series(matches.kind).map(KIND_LABELS).to_numpy(dtype=object)
    match_kind[matches.contaminant] = "contaminant"
    appended = pd.Series(dict(selected)).reindex(range(len(rows))).fillna("").to_numpy(dtype=object)
    frame = pd.DataFrame(
        {
            "sample": np.array(table.samples, dtype=object)[rows["file"].to_numpy()],
            "file": np.array(table.files, dtype=object)[rows["file"].to_numpy()],
            "spec_idx": rows["spec_idx"].to_numpy(),
            "beam_rank": rows["beam_rank"].to_numpy(),
            "score": rows["score"].to_numpy(),
            "penalised": rows["penalised"].to_numpy(),
            "prec_charge": rows["prec_charge"].to_numpy(),
            "prec_mz": rows["prec_mz"].to_numpy(),
            "prediction": np.array(table.predictions.strings, dtype=object)[rows["prediction"].to_numpy()],
            "peptide": np.array(table.peptides.strings, dtype=object)[rows["peptide"].to_numpy()],
            "bag_pattern": np.array(table.bags.strings, dtype=object)[rows["bag"].to_numpy()],
            "participates": participates,
            "match_layer": np.array(["", *LAYERS], dtype=object)[matches.layer],
            "match_kind": match_kind,
            "matched_proteins": _matched_proteins(matches, hits, options, contaminant_ids),
            "spectrum_verdict": verdict,
            "appended_sequence": appended,
        }
    )
    frame.to_parquet(path, index=False)
    logger.info(
        f"Candidate table: {len(frame):,} rows ({int(participates.sum()):,} of participating spectra) to {path}"
    )


def _empty_result(
    table: _CandidateTable, options: FilterOptions, *, candidate_rows: int, skipped_no_candidate: int
) -> FilterResult:
    stats = FilterStats(
        total_rows=table.total_rows,
        candidate_rows=candidate_rows,
        unique_peptides=0,
        exact_match=0,
        bag_patterns_searched=0,
        bag_match=0,
        mass_equiv_searched=0,
        mass_equiv_match=0,
        spectra=skipped_no_candidate,
        skipped_no_candidate=skipped_no_candidate,
        penalised_siblings_ignored=0,
        discarded_canonical=0,
        discarded_contaminant=0,
        explained_noncanonical=0,
        unexplained=0,
        selected=0,
        appended=0,
        appended_novel=0,
        appended_noncanonical=0,
        appended_noncanonical_bag_only=0,
    )
    return FilterResult(appended=[], stats=stats, summary_entries=table.summary_entries, options=options)


def filter_novel_peptides(  # noqa: PLR0913
    prediction_paths: list[Path],
    fasta: dict[str, str],
    min_score: float,
    options: FilterOptions,
    contaminant_ids: frozenset[str] = frozenset(),
    candidate_table: Path | None = None,
) -> FilterResult:
    """Run the full peptide filtering pipeline.

    Loads every candidate of every spectrum, drops the spectra none of whose
    candidates passes the gate, explains the remaining candidates against the
    reference through exact, anchor-bag and mass-equivalent matching, applies the
    per-spectrum rule, then merges identical sequences within the novel and the
    non-canonical-supported entries separately. Novel
    entries precede non-canonical ones in the result.

    Parameters
    ----------
    prediction_paths : list[Path]
        Resolved paths to prediction CSV files.
    fasta : dict[str, str]
        Parsed reference as ``{protein_id: sequence}``, contaminant records included.
    min_score : float
        Minimum score an appended candidate must reach.
    options : FilterOptions
        Matching, gating and canonical-prefix options.
    contaminant_ids : frozenset[str]
        Protein IDs in ``fasta`` that are contaminants. They count as canonical
        and are reported separately.
    candidate_table : Path | None
        When given, every candidate of the participating spectra and the top candidate
        of every skipped spectrum are written there as a parquet table with their match
        and verdict. The skipped spectra's candidates are classified for that table only.

    Returns
    -------
    FilterResult
        Appended entries, statistics, and per-file summary lines.
    """
    details = candidate_table is not None
    table = _aggregate_candidates(prediction_paths, options, details=details)
    if table.rows.empty:
        logger.warning("No candidate rows found in the prediction files.")
        return _empty_result(table, options, candidate_rows=0, skipped_no_candidate=0)
    candidate_rows = len(table.rows)
    skipped, skipped_top = _drop_spectra_without_candidates(table, min_score, options, keep_skipped_top=details)
    if table.rows.empty:
        logger.warning("No spectrum has a candidate passing the gate.")
        return _empty_result(table, options, candidate_rows=candidate_rows, skipped_no_candidate=skipped)

    classified = table.rows if skipped_top is None else pd.concat([table.rows, skipped_top], ignore_index=True)
    hits = _classify_candidates(table, classified, fasta, options)
    entries, counts, selected = _select_per_spectrum(table, hits, fasta, min_score, options, contaminant_ids)
    if candidate_table is not None:
        participates = np.arange(len(classified)) < len(table.rows)
        _write_candidate_table(
            candidate_table, table, classified, participates, hits, options, contaminant_ids, selected
        )

    novel = _fold([entry for entry in entries if entry.entry_class == "novel"], key=lambda entry: entry.sequence)
    noncanonical = _fold(
        [entry for entry in entries if entry.entry_class == "noncanonical"], key=lambda entry: entry.sequence
    )
    appended = [*novel, *noncanonical]

    stats = FilterStats(
        total_rows=table.total_rows,
        candidate_rows=candidate_rows,
        unique_peptides=int(table.rows["peptide"].nunique()),
        exact_match=len(hits.exact),
        bag_patterns_searched=hits.bag_patterns_searched,
        bag_match=len(hits.anchor_bag),
        mass_equiv_searched=hits.mass_equiv_searched,
        mass_equiv_match=len(hits.mass_equiv),
        appended=len(appended),
        appended_novel=len(novel),
        appended_noncanonical=len(noncanonical),
        appended_noncanonical_bag_only=sum(entry.n_bagged_spectra == entry.n_spectra for entry in noncanonical),
        spectra=counts.pop("spectra") + skipped,
        skipped_no_candidate=skipped,
        **counts,
    )
    return FilterResult(appended=appended, stats=stats, summary_entries=table.summary_entries, options=options)


def _format_samples(samples: set[str] | None) -> str:
    """Format samples set as sorted comma-separated string for FASTA header."""
    if not samples:
        return ""
    return ",".join(sorted(samples, key=lambda s: (s[0], int(s[1:]) if s[1:].isdigit() else 0)))


def _noncanonical_tag(entry: AppendedPeptide) -> str:
    """Header tag naming the layer and the first non-canonical entries reached."""
    if entry.noncanonical_layer is None:
        return ""
    shown = entry.noncanonical_proteins[:MAX_HEADER_PROTEINS]
    extra = len(entry.noncanonical_proteins) - len(shown)
    ids = ";".join(shown) + (f"+{extra}" if extra else "")
    return f" noncanonical={entry.noncanonical_layer}:{ids}"


def _read_fasta_text(path: Path) -> str:
    if str(path).lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return handle.read()
    return path.read_text(encoding="utf-8")


def read_fasta_records(path: Path) -> list[tuple[str, str]]:
    """Read a FASTA into ``(header, sequence)`` records with the full header preserved.

    Parameters
    ----------
    path : pathlib.Path
        FASTA file, optionally gzip-compressed.

    Returns
    -------
    list[tuple[str, str]]
        Header text without the leading ``>`` and the concatenated sequence, in file order.
    """
    records: list[tuple[str, str]] = []
    header: str | None = None
    parts: list[str] = []
    for line in _read_fasta_text(path).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(">"):
            if header is not None:
                records.append((header, "".join(parts)))
            header = stripped[1:]
            parts = []
        else:
            parts.append(stripped)
    if header is not None:
        records.append((header, "".join(parts)))
    return records


def load_contaminants(
    paths: Sequence[Path], reference_ids: Iterable[str]
) -> tuple[list[tuple[str, str]], frozenset[str]]:
    """Read contaminant FASTAs, dropping records whose ID the reference or an earlier file already carries.

    Parameters
    ----------
    paths : Sequence[pathlib.Path]
        Contaminant FASTA files.
    reference_ids : Iterable[str]
        Protein IDs already present in the reference FASTA.

    Returns
    -------
    tuple[list[tuple[str, str]], frozenset[str]]
        ``(header, sequence)`` records not already present, in file order with headers
        preserved, and every protein ID read from the contaminant FASTAs.

    Raises
    ------
    FileNotFoundError
        If a contaminant FASTA does not exist.
    ValueError
        If a contaminant FASTA fails format validation.
    """
    seen = set(reference_ids)
    records: list[tuple[str, str]] = []
    contaminant_ids: set[str] = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Contaminant FASTA not found: {path}")
        is_valid, message = validate_fasta_format(path)
        if not is_valid:
            raise ValueError(f"Contaminant FASTA validation failed for {path}: {message}")
        kept = 0
        for header, sequence in read_fasta_records(path):
            protein_id = header.split(maxsplit=1)[0]
            contaminant_ids.add(protein_id)
            if protein_id in seen:
                continue
            seen.add(protein_id)
            records.append((header, sequence))
            kept += 1
        logger.info(f"Contaminants from {path.name}: {kept:,} records added")
    return records, frozenset(contaminant_ids)


@dataclass(slots=True)
class FastaEntry:
    """One appended FASTA record, written as ``>a|{accession}|{accession}{annotation}``."""

    accession: str
    sequence: str
    annotation: str = ""


def _samples_annotation(samples: set[str] | None) -> str:
    formatted = _format_samples(samples)
    return f" samples={formatted}" if formatted else ""


def novel_fasta_entries(
    peptides: Sequence[str],
    peptide_to_samples: Mapping[str, set[str]] | None = None,
    prefix: str = "alphanovo",
) -> list[FastaEntry]:
    """Number plain peptide sequences as novel entries ``{prefix}_{n}``.

    Parameters
    ----------
    peptides : Sequence[str]
        Sequences to append, in output order.
    peptide_to_samples : Mapping[str, set[str]] | None
        Optional mapping of peptide -> sample IDs for the header annotation.
    prefix : str
        Accession prefix.

    Returns
    -------
    list[FastaEntry]
        Records ready for :func:`_append_to_fasta`.
    """
    return [
        FastaEntry(
            f"{prefix}_{idx}",
            peptide,
            _samples_annotation(peptide_to_samples.get(peptide) if peptide_to_samples else None),
        )
        for idx, peptide in enumerate(peptides, start=1)
    ]


def fasta_entries(appended: Sequence[AppendedPeptide], prefix: str = "alphanovo") -> list[FastaEntry]:
    """Assign accessions to appended entries, one counter per class.

    Novel entries become ``{prefix}_{n}``; non-canonical-supported entries become
    ``{prefix}_nc_{n}`` and carry the ``noncanonical=`` header tag.

    Parameters
    ----------
    appended : Sequence[AppendedPeptide]
        Entries in output order.
    prefix : str
        Accession prefix.

    Returns
    -------
    list[FastaEntry]
        Records aligned with ``appended``.
    """
    counters = {"novel": 0, "noncanonical": 0}
    entries: list[FastaEntry] = []
    for entry in appended:
        counters[entry.entry_class] += 1
        stem = prefix if entry.entry_class == "novel" else f"{prefix}_nc"
        entries.append(
            FastaEntry(
                f"{stem}_{counters[entry.entry_class]}",
                entry.sequence,
                _samples_annotation(entry.samples) + _noncanonical_tag(entry),
            )
        )
    return entries


def _append_to_fasta(
    input_fasta_path: Path,
    output_fasta_path: Path,
    entries: Sequence[FastaEntry],
    contaminants: Sequence[tuple[str, str]] = (),
) -> None:
    """Write an augmented FASTA: the original records, contaminants, then the new entries.

    Parameters
    ----------
    input_fasta_path : pathlib.Path
        Path to the source FASTA that will be copied as the prefix of the
        output file.
    output_fasta_path : pathlib.Path
        Destination FASTA file to (re)write.
    entries : Sequence[FastaEntry]
        Records appended as ``>a|{accession}|{accession}{annotation}``.
    contaminants : Sequence[tuple[str, str]]
        ``(header, sequence)`` records written between the reference and the entries.
    """
    input_text = _read_fasta_text(input_fasta_path)
    if (entries or contaminants) and not input_text.endswith("\n"):
        input_text += "\n"

    with output_fasta_path.open("w", encoding="utf-8") as handle:
        handle.write(input_text)
        for header, sequence in contaminants:
            handle.write(f">{header}\n{sequence}\n")
        for entry in entries:
            handle.write(f">a|{entry.accession}|{entry.accession}{entry.annotation}\n{entry.sequence}\n")


def manifest_path(output_fasta_path: Path) -> Path:
    """Location of the manifest written next to an output FASTA.

    Parameters
    ----------
    output_fasta_path : pathlib.Path
        Destination FASTA.

    Returns
    -------
    pathlib.Path
        ``<stem>.extend_manifest.json`` in the FASTA's directory.

    Example
    -------
    >>> from pathlib import Path
    >>> from alphanovo.cli.extend_fasta import manifest_path
    >>> manifest_path(Path("/out/extended.fasta"))
    PosixPath('/out/extended.extend_manifest.json')
    """
    return output_fasta_path.parent / f"{output_fasta_path.stem}.extend_manifest.json"


def _write_manifest(path: Path, appended: Sequence[AppendedPeptide], entries: Sequence[FastaEntry]) -> None:
    """Write the per-entry manifest keyed by accession."""
    manifest = {
        fasta_entry.accession: {
            "class": entry.entry_class,
            "sequence": entry.sequence,
            "predicted_sequence": entry.predicted_sequence,
            "matched_protein": entry.matched_protein,
            "best_score": entry.best_score,
            "best_beam_rank": entry.best_beam_rank,
            "n_spectra": entry.n_spectra,
            "samples": sorted(entry.samples),
            "noncanonical_layer": entry.noncanonical_layer,
            "noncanonical_proteins": entry.noncanonical_proteins,
            "bag_pattern": entry.bag_pattern,
            "n_bagged_spectra": entry.n_bagged_spectra,
        }
        for entry, fasta_entry in zip(appended, entries, strict=True)
    }
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


def _log_filter_summary(result: FilterResult, output_path: Path) -> None:
    """Log the filtering summary report."""
    logger.info("Summary:")
    for line in result.summary_entries:
        logger.info(line)

    stats = result.stats
    layers = [
        f"rows={stats.total_rows:,}",
        f"candidates={stats.candidate_rows:,}",
        f"unique_peptides={stats.unique_peptides:,}",
        f"exact_match={stats.exact_match:,}",
    ]
    if result.options.use_anchor_bags:
        layers.append(f"bag_match={stats.bag_match:,} (of {stats.bag_patterns_searched:,} searched)")
    if result.options.mass_equiv:
        layers.append(f"mass_equiv={stats.mass_equiv_match:,} (of {stats.mass_equiv_searched:,} searched)")
    logger.info("Matching: " + " | ".join(layers))
    logger.info(
        f"Spectra: seen={stats.spectra:,} | skipped_no_candidate={stats.skipped_no_candidate:,} | "
        f"penalised_siblings_ignored={stats.penalised_siblings_ignored:,} | "
        f"discarded_canonical={stats.discarded_canonical:,} | "
        f"discarded_contaminant={stats.discarded_contaminant:,} | "
        f"explained_noncanonical={stats.explained_noncanonical:,} | unexplained={stats.unexplained:,} | "
        f"selected={stats.selected:,} | appended={stats.appended:,} | "
        f"appended_novel={stats.appended_novel:,} | appended_noncanonical={stats.appended_noncanonical:,} | "
        f"appended_noncanonical_bag_only={stats.appended_noncanonical_bag_only:,}"
    )
    logger.info(f"Wrote augmented FASTA to {output_path}")


def extend_fasta(  # noqa: PLR0913
    prediction_patterns: Iterable[str],
    input_fasta_path: Path,
    output_fasta_path: Path,
    min_score: float,
    options: FilterOptions,
    prefix: str = "alphanovo",
    contaminant_paths: Sequence[Path] = (),
    candidate_table: Path | None = None,
) -> FilterResult:
    """Extend a reference FASTA with the predictions it does not explain.

    Parameters
    ----------
    prediction_patterns : Iterable[str]
        Prediction CSV paths or glob patterns.
    input_fasta_path : pathlib.Path
        Existing reference FASTA.
    output_fasta_path : pathlib.Path
        Destination for the augmented FASTA. The manifest is written next to it.
    min_score : float
        Minimum score an appended candidate must reach.
    options : FilterOptions
        Controls for matching, gating and canonical prefixes.
    prefix : str
        Prefix used in synthetic FASTA headers and manifest keys.
    contaminant_paths : Sequence[pathlib.Path]
        Contaminant FASTAs joining the canonical reference and written into the output.
    candidate_table : pathlib.Path | None
        Destination of the per-candidate parquet table; see :func:`filter_novel_peptides`.

    Returns
    -------
    FilterResult
        Filtering result for the peptides appended to ``output_fasta_path``.

    Raises
    ------
    FileNotFoundError
        If the reference FASTA or a contaminant FASTA does not exist.
    ValueError
        If no prediction files resolve or a FASTA is invalid.
    """
    prediction_paths = resolve_prediction_paths(prediction_patterns)
    if not prediction_paths:
        raise ValueError("No prediction files matched the supplied paths or glob patterns.")
    if not input_fasta_path.is_file():
        raise FileNotFoundError(f"Reference FASTA not found: {input_fasta_path}")

    is_valid, validation_message = validate_fasta_format(input_fasta_path)
    if not is_valid:
        raise ValueError(f"Reference FASTA validation failed: {validation_message}")

    reference = parse_fasta(input_fasta_path)
    logger.info(f"Reference records: {len(reference):,}")
    contaminants, contaminant_ids = load_contaminants(contaminant_paths, reference.keys())
    for header, sequence in contaminants:
        reference[header.split(maxsplit=1)[0]] = sequence

    result = filter_novel_peptides(prediction_paths, reference, min_score, options, contaminant_ids, candidate_table)
    entries = fasta_entries(result.appended, prefix)
    _append_to_fasta(input_fasta_path, output_fasta_path, entries, contaminants=contaminants)
    _write_manifest(manifest_path(output_fasta_path), result.appended, entries)
    return result


app = typer.Typer()


@app.command()
def main(  # noqa: PLR0913
    predictions: list[str] = typer.Option(
        ...,
        help="Paths or glob patterns to predictions.csv files. Repeat the flag for "
        "multiple files, or pass a single quoted glob pattern.",
    ),
    fasta: Path = typer.Option(..., help="Reference FASTA file to extend."),
    output_fasta: Path = typer.Option(..., help="Destination FASTA file with appended peptides."),
    min_score: float = typer.Option(..., help="Minimum score an appended candidate must reach."),
    contaminants: list[Path] = typer.Option(
        [],
        help="Contaminant FASTA files. Their records count as canonical reference and are written "
        "into the output after the reference. Repeat the flag for multiple files.",
    ),
    canonical_prefixes: list[str] = typer.Option(
        list(DEFAULT_CANONICAL_PREFIXES),
        help="Header-ID prefixes of canonical reference entries; every other entry is non-canonical. "
        "Repeat the flag for multiple prefixes.",
    ),
    min_length: int | None = typer.Option(None, help="Shortest sequence that may be appended, inclusive."),
    max_length: int | None = typer.Option(None, help="Longest sequence that may be appended, inclusive."),
    use_anchor_bags: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Use anchor-bag matching to find partial matches in FASTA. "
        "Requires sequence_with_bags column in predictions CSV.",
    ),
    require_full_coverage: CoverageScope = typer.Option(
        CoverageScope.NONE,
        help="Classes whose appended candidate must carry no unresolved anchor bag (brackets in "
        "sequence_with_bags): 'all' also skips spectra whose every gated candidate is bagged, 'novel' lets a "
        "bagged candidate be appended through a non-canonical match in the reference's spelling, 'none' never "
        "gates on bags.",
    ),
    prefix: str = typer.Option(
        "alphanovo",
        help="Prefix for FASTA header identifiers. Novel entries are written as >a|{prefix}_{n}|{prefix}_{n}, "
        "non-canonical-supported entries as >a|{prefix}_nc_{n}|{prefix}_nc_{n}.",
    ),
    mass_equiv: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Match candidates whose mass-equivalent variant is a subsequence of the reference FASTA.",
    ),
    mass_equiv_max_substitutions: int = typer.Option(
        2,
        help="Same-mass rewritings composed per mass-equivalent variant. 2 also catches reference peptides "
        "differing by two confusions, such as two N/GG rewritings, at a steeply higher variant count. "
        "Deamidation reversions (written D or E at a reference N or Q) are matched on top and do not count.",
    ),
    remove_precursor_penalty: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Add +1 to negative scores before gating (removes the precursor-mass mismatch penalty). "
        "Spectra penalised for precursor disagreement are treated by their underlying confidence instead.",
    ),
    sibling_requires_precursor_fit: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Ignore candidates penalised for precursor-mass disagreement (negative stored score) in the "
        "explanation check, so such a candidate neither discards nor explains its spectrum.",
    ),
    candidate_table: Path | None = typer.Option(
        None,
        help="Write a parquet table with every candidate of the participating spectra and the top candidate "
        "of every skipped spectrum: reference match (layer, kind, entries reached), spectrum verdict and "
        "appended sequence. Does not change the FASTA or the manifest.",
    ),
) -> None:
    """Explain every candidate against the reference and append the unexplained spectra's best peptides."""
    output_fasta_path = output_fasta.resolve()
    configure_logging(output_fasta_path.with_suffix(".extend_fasta.log"))

    options = FilterOptions(
        use_anchor_bags=use_anchor_bags,
        mass_equiv=mass_equiv,
        mass_equiv_max_substitutions=mass_equiv_max_substitutions,
        require_full_coverage=require_full_coverage,
        remove_precursor_penalty=remove_precursor_penalty,
        sibling_requires_precursor_fit=sibling_requires_precursor_fit,
        min_length=min_length,
        max_length=max_length,
        canonical_prefixes=tuple(canonical_prefixes),
    )

    try:
        result = extend_fasta(
            predictions,
            fasta.resolve(),
            output_fasta_path,
            min_score,
            options,
            prefix=prefix,
            contaminant_paths=[path.resolve() for path in contaminants],
            candidate_table=candidate_table.resolve() if candidate_table is not None else None,
        )
    except (FileNotFoundError, ValueError) as error:
        logger.error(str(error))
        raise typer.Exit(code=1) from error
    _log_filter_summary(result, output_fasta_path)


if __name__ == "__main__":
    app()
