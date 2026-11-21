"""Assign accepted AlphaNovo DIA peptides to each canonical search source.

Inputs are the accepted report of the expanded DIA search, the filtered predictions that built the
AlphaNovo database and its representative mapping. A peptide is canonical when the report assigns it
to a UniProt or contaminant protein; every other peptide continues through the provenance cascade.
For those, the module links each peptide to the original predictions behind its AlphaNovo entries and
projects their mass-equivalent and anchor-bag evidence onto the peptide (``peptide_projection``).
Observations assigned only to entrapment controls are excluded and listed.

Outputs, in the configured directory, are the per-peptide assignments and summary
(``01_canonical_assignments.tsv``, ``01_canonical_summary.tsv``), the residual peptides
(``01_noncanonical_peptides.tsv``), their projected evidence (``01_peptide_mapping_evidence.tsv``),
the excluded control observations and ``01_provenance_manifest.json``.
"""

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from itertools import batched, islice
from pathlib import Path
from time import perf_counter
from typing import Annotated

import pandas as pd
import typer
from Bio.SeqIO.FastaIO import SimpleFastaParser
from loguru import logger

from alphanovo.cli.extend_fasta import FilterOptions, load_filtered_prediction_rows, prediction_sequences
from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern
from alphanovo.utils.dia_report import (
    DIAReportPolicy,
    classify_biological_protein_ids,
    read_accepted_report,
    split_entrapment_observations,
)
from alphanovo.utils.fasta_mapping import fork_pool, peptide_search
from alphanovo.utils.io import write_json_atomic, write_tsv_atomic
from alphanovo.utils.mass_equivalent import (
    build_swap_table,
    generate_modified_mass_equivalent_variants,
    generate_variants,
)
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.provenance import peptide_projection
from experiments.plasma.provenance.airr_inputs import donor_from_run, donor_sort_key
from experiments.plasma.provenance.peptide_projection import project_peptide_evidence
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence, load_config
from experiments.plasma.provenance.sequence_relation import iter_anchor_bag_matches, prepare_relation_matchers

app = typer.Typer(add_completion=False)
_worker_inputs: dict

type ProjectionShard = tuple[str, ...]


@dataclass(frozen=True)
class PredictionEvidenceConfig:
    """Prediction evidence inputs; a null score cutoff retains already selected rows."""

    prediction_dir: Path
    prediction_pattern: str
    fasta_path: Path
    score_min: float | None
    mass_equiv_max_substitutions: int = 2


@dataclass(frozen=True)
class AssignmentConfig:
    """Inputs and thresholds for canonical provenance assignment."""

    report_path: Path
    output_dir: Path
    project: str
    acceptance_policy: dict
    prediction_evidence: PredictionEvidenceConfig
    workers: int = 1


@dataclass
class PeptideEvidence:
    """Search-engine evidence accumulated for one peptide and source."""

    alphanovo_ids: set[str] = field(default_factory=set)
    expanded_source_ids: set[str] = field(default_factory=set)
    expanded_contaminant_ids: set[str] = field(default_factory=set)
    origin_missing: bool = False
    recovered_source_ids: set[str] = field(default_factory=set)

    @property
    def has_canonical_assignment(self) -> bool:
        """Return whether a report occurrence named a reference or contaminant."""
        return bool(self.expanded_source_ids or self.expanded_contaminant_ids)


@dataclass
class ProjectionCounts:
    """Distinct method/query pairs and their supporting and rejected placements."""

    witnesses: Counter[tuple[str, str]] = field(default_factory=Counter)
    rejected: int = 0
    donors: set[str] = field(default_factory=set)


@dataclass
class PredictionContext:
    """Filtered prediction sequences and their ambiguity evidence."""

    peptides: set[str]
    peptide_to_bags: dict[str, set[str]]
    peptide_to_modified: dict[str, set[str]]
    donors: dict[str, set[str]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AnchorBagExpansionStats:
    """Coverage of symbolic anchor-bag evidence matching."""

    patterns_total: int
    patterns_searchable: int


def _initialize_worker(inputs: dict) -> None:
    # Fork shares the large immutable context; task messages carry only small keys.
    global _worker_inputs  # noqa: PLW0603
    _worker_inputs = inputs


def _parallel_results(function: Callable, tasks: Iterable, inputs: dict, workers: int) -> Iterator:
    """Bound queued work and results while sharing read-only inputs with fork."""
    _initialize_worker(inputs)
    try:
        with fork_pool(workers) as pool:
            tasks = iter(tasks)
            while batch := tuple(islice(tasks, 2 * workers)):
                yield from map(function, batch) if pool is None else pool.map(function, batch)
    finally:
        _initialize_worker({})


def _mass_variant_task(originals: tuple[str, ...]) -> dict[str, set[str]]:
    return _mass_by_peptide(set(originals), _worker_inputs["context"], _worker_inputs["substitutions"])


def _parallel_mass_variants(originals: set[str], context: PredictionContext, substitutions: int, workers: int) -> dict:
    variants = {}
    inputs = {"context": context, "substitutions": substitutions}
    for batch in _parallel_results(_mass_variant_task, batched(sorted(originals), 128, strict=False), inputs, workers):
        variants.update(batch)
    return variants


def _symbolic_bag_matches(
    pattern_to_peptides: Mapping[str, set[str]],
    records: dict[str, str],
) -> dict[str, set[str]]:
    """Match all bag orders of patterns with a fixed stretch that can seed the search."""
    if not pattern_to_peptides or not records:
        return {}
    evidence = {
        pattern: PeptideMappingEvidence((), (pattern,), (), anchor_bag_representation="projected_complete")
        for pattern in pattern_to_peptides
    }
    _unused_strings, prepared = prepare_relation_matchers(evidence)
    matches: dict[str, set[str]] = defaultdict(set)
    for batch in batched(records.items(), 1000, strict=False):
        sequences = [normalize_peptide_sequence(sequence) for _, sequence in batch]
        for index, pattern, *_span in iter_anchor_bag_matches(sequences, prepared):
            matches[pattern].add(batch[index][0])
    return dict(matches)


def _exact_sequence(sequence: str) -> str:
    """Normalize case and whitespace without changing amino-acid identity."""
    return sequence.strip().upper()


def _expanded_report_evidence(
    report: pd.DataFrame,
    path: Path,
) -> tuple[dict[str, PeptideEvidence], pd.DataFrame]:
    """Collect biological assignments and retain each excluded control observation."""
    biological, controls = split_entrapment_observations(report)
    evidence_by_peptide = {}
    for raw_peptide, protein_ids in zip(biological["Stripped.Sequence"], biological["Protein.Ids"], strict=True):
        peptide = _exact_sequence(str(raw_peptide))
        if not peptide:
            raise ValueError(f"accepted DIA-NN row has an empty stripped sequence: {path}")
        evidence = evidence_by_peptide.setdefault(peptide, PeptideEvidence())
        assignment = classify_biological_protein_ids(protein_ids)
        evidence.origin_missing |= assignment.origin_missing
        evidence.alphanovo_ids.update(assignment.alphanovo)
        evidence.expanded_source_ids.update(assignment.reference)
        evidence.expanded_contaminant_ids.update(assignment.contaminants)
    return evidence_by_peptide, controls


def _add_prediction_file(
    path: Path,
    options: FilterOptions,
    context: PredictionContext,
) -> None:
    """Add one filtered acquisition to prediction and donor evidence."""
    frame, _, _ = load_filtered_prediction_rows(path, options, ("raw_name",))
    peptides, bags, modified = prediction_sequences(frame)
    donor_by_run = {run: donor_from_run(run) for run in frame.raw_name.unique()}
    for peptide, donor in zip(peptides, frame.raw_name.map(donor_by_run), strict=True):
        context.donors[peptide].add(donor)
    if len(peptides) != len(bags):
        raise ValueError(f"prediction peptide and anchor-bag columns differ in length: {path}")
    for peptide, bag in zip(peptides, bags, strict=True):
        if not peptide:
            continue
        context.peptides.add(peptide)
        if bag and bag != "nan" and "[" in bag:
            context.peptide_to_bags[peptide].add(bag)
    if modified:
        for peptide, modified_peptide in zip(peptides, modified, strict=True):
            if "[Carbamidomethyl@C]" in modified_peptide:
                context.peptide_to_modified[peptide].add(modified_peptide)


def _prediction_context(config: PredictionEvidenceConfig) -> PredictionContext:
    """Load filtered prediction sequences and ambiguity evidence."""
    paths = sorted(config.prediction_dir.glob(config.prediction_pattern))
    if not paths:
        raise FileNotFoundError(f"no prediction files match {config.prediction_dir / config.prediction_pattern}")
    options = FilterOptions(
        score_min=config.score_min,
        use_anchor_bags=True,
        use_mass_equiv=True,
        mass_equiv_max_substitutions=config.mass_equiv_max_substitutions,
    )
    context = PredictionContext(set(), defaultdict(set), defaultdict(set), defaultdict(set))
    for path in paths:
        _add_prediction_file(path, options, context)
    if not context.peptides:
        raise ValueError(f"No predictions meet score_min={config.score_min}")
    return context


def _fasta_records(path: Path) -> Iterator[tuple[str, str]]:
    """Yield FASTA header tokens and uppercase sequences."""
    with path.open() as handle:
        for header, sequence in SimpleFastaParser(handle):
            yield header.split(maxsplit=1)[0], sequence.upper()


def _alpha_representatives(path: Path) -> dict[str, str]:
    """Read AlphaNovo identifier-to-representative mappings."""
    return {
        header.split("|", maxsplit=2)[1]: normalize_peptide_sequence(sequence)
        for header, sequence in _fasta_records(path)
        if header.startswith("a|alphanovo_")
    }


def _malformed_reference_sequences(path: Path) -> dict[str, str]:
    """Read legacy NCBI records whose empty middle field lost the protein ID."""
    return {header: sequence for header, sequence in _fasta_records(path) if header.startswith(("pir||", "prf||"))}


def _recover_ordered_origin_ids(
    sequence_to_peptides: Mapping[str, set[str]],
    malformed_records: dict[str, str],
    evidence_by_peptide: dict[str, PeptideEvidence],
) -> None:
    """Apply exact and mass-equivalent matches to malformed origins."""
    _not_found, sequence_to_ids, _reverse = peptide_search(
        sequence_to_peptides,
        malformed_records,
        normalizer=normalize_peptide_sequence,
    )
    for sequence, identifiers in sequence_to_ids.items():
        for peptide in sequence_to_peptides[sequence]:
            evidence_by_peptide[peptide].recovered_source_ids.update(identifiers)


def _recover_anchor_bag_origin_ids(
    pattern_to_peptides: Mapping[str, set[str]],
    malformed_records: dict[str, str],
    evidence_by_peptide: dict[str, PeptideEvidence],
) -> None:
    """Apply complete projected bags without another expansion."""
    pattern_to_ids = _symbolic_bag_matches(pattern_to_peptides, malformed_records)
    for pattern, identifiers in pattern_to_ids.items():
        for peptide in pattern_to_peptides[pattern]:
            evidence_by_peptide[peptide].recovered_source_ids.update(identifiers)


def _recover_empty_origin_ids(
    config: AssignmentConfig,
    evidence_by_peptide: dict[str, PeptideEvidence],
    mapping_evidence: dict[str, PeptideMappingEvidence],
) -> None:
    """Recover malformed NCBI identifiers with complete symbolic ambiguity evidence."""
    missing = {peptide for peptide, evidence in evidence_by_peptide.items() if evidence.origin_missing}
    if not missing:
        return
    path = config.prediction_evidence.fasta_path
    malformed_records = _malformed_reference_sequences(path)
    if not malformed_records:
        return

    sequence_to_peptides: dict[str, set[str]] = defaultdict(set)
    peptide_to_bags = {}
    for peptide in missing:
        sequence_to_peptides[peptide].add(peptide)
        peptide_evidence = mapping_evidence[peptide]
        for sequence in peptide_evidence.mass_equivalents:
            sequence_to_peptides[sequence].add(peptide)
        peptide_to_bags[peptide] = peptide_evidence.anchor_bags
    pattern_to_peptides: dict[str, set[str]] = defaultdict(set)
    for peptide, patterns in peptide_to_bags.items():
        for pattern in patterns:
            pattern_to_peptides[pattern].add(peptide)
    _recover_ordered_origin_ids(sequence_to_peptides, malformed_records, evidence_by_peptide)
    _recover_anchor_bag_origin_ids(pattern_to_peptides, malformed_records, evidence_by_peptide)


def _reported_representatives(
    candidates: tuple[str, ...],
    evidence_by_peptide: dict[str, PeptideEvidence],
    alpha_by_id: dict[str, str],
) -> dict[str, set[str]]:
    """Resolve representatives named by AlphaNovo report identifiers."""
    representatives: dict[str, set[str]] = defaultdict(set)
    for peptide in candidates:
        evidence = evidence_by_peptide[peptide]
        for identifier in evidence.alphanovo_ids:
            try:
                representative = alpha_by_id[identifier]
            except KeyError as error:
                raise ValueError(f"report references missing AlphaNovo ID {identifier}") from error
            representatives[peptide].add(representative)
    return representatives


def _add_sequence_representatives(
    unlinked: tuple[str, ...],
    alpha_by_id: dict[str, str],
    representatives: dict[str, set[str]],
) -> None:
    """Link missing report origins by peptide substring in AlphaNovo records."""
    normalized_to_peptides: dict[str, set[str]] = defaultdict(set)
    for peptide in unlinked:
        normalized_to_peptides[normalize_peptide_sequence(peptide)].add(peptide)
    _not_found, normalized_to_ids, _reverse = peptide_search(
        normalized_to_peptides,
        alpha_by_id,
        normalizer=normalize_peptide_sequence,
    )
    for normalized, identifiers in normalized_to_ids.items():
        for peptide in normalized_to_peptides[normalized]:
            representatives[peptide].update(alpha_by_id[identifier] for identifier in identifiers)


def _representatives_by_peptide(
    candidates: tuple[str, ...],
    evidence_by_peptide: dict[str, PeptideEvidence],
    alpha_by_id: dict[str, str],
) -> dict[str, set[str]]:
    """Resolve AlphaNovo representatives from report IDs or peptide sequence."""
    representatives = _reported_representatives(
        candidates,
        evidence_by_peptide,
        alpha_by_id,
    )
    unlinked = tuple(peptide for peptide in candidates if not representatives[peptide])
    if unlinked:
        _add_sequence_representatives(unlinked, alpha_by_id, representatives)
    return representatives


def _bounded_modified_evidence(
    peptides: set[str],
    prediction_context: PredictionContext,
) -> dict[str, set[str]]:
    """Reject carbamidomethyl expansions that exceed the query bound."""
    query_variant_limit = 1_000
    peptide_to_modified = {}
    for peptide in peptides:
        modified_sequences = prediction_context.peptide_to_modified.get(peptide, set())
        for modified in modified_sequences:
            cam_sites = modified.count("[Carbamidomethyl@C]")
            if 2**cam_sites > query_variant_limit:
                raise ValueError(
                    f"{peptide} has {cam_sites} carbamidomethyl sites and exceeds the {query_variant_limit}-query limit"
                )
        peptide_to_modified[peptide] = modified_sequences
    return peptide_to_modified


def _mass_by_peptide(
    original_peptides: set[str],
    prediction_context: PredictionContext,
    max_substitutions: int,
) -> dict[str, set[str]]:
    """Build mass-equivalent sequences without a global reverse index."""
    peptide_to_modified = _bounded_modified_evidence(original_peptides, prediction_context)
    table = build_swap_table()
    variants_by_peptide = {}
    for peptide in sorted(original_peptides):
        variants = generate_variants(
            normalize_peptide_sequence(peptide),
            table,
            max_substitutions,
        )
        variants.add(peptide)
        for modified in peptide_to_modified[peptide]:
            variants.update(
                normalize_peptide_sequence(sequence)
                for sequence in generate_modified_mass_equivalent_variants(modified)
            )
        variants_by_peptide[peptide] = variants
    return variants_by_peptide


def _mapping_evidence(
    config: AssignmentConfig,
    candidates: tuple[str, ...],
    evidence_by_peptide: dict[str, PeptideEvidence],
) -> tuple[pd.DataFrame, dict[str, PeptideMappingEvidence], AnchorBagExpansionStats]:
    """Project linked prediction evidence onto actual reported peptide spans."""
    columns = (
        "peptide",
        "mass_equivalents",
        "anchor_bags",
        "alpha_representatives",
        "prediction_donors",
        "anchor_bag_representation",
        "projection_witness_count",
        "projection_query_count",
        "rejected_projection_count",
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    if not candidates:
        empty_stats = AnchorBagExpansionStats(0, 0)
        return pd.DataFrame(columns=columns), {}, empty_stats
    started = perf_counter()
    logger.info("loading prediction context and reported parents")
    prediction_context = _prediction_context(config.prediction_evidence)
    alpha_by_id = _alpha_representatives(config.prediction_evidence.fasta_path)
    representatives_by_peptide = _representatives_by_peptide(
        candidates,
        evidence_by_peptide,
        alpha_by_id,
    )
    selected_parents = set().union(*representatives_by_peptide.values())
    if missing := selected_parents - prediction_context.peptides:
        raise ValueError(f"Reported FASTA parents lack source predictions: {sorted(missing)[:5]}")
    patterns = {
        pattern for parent in selected_parents for pattern in prediction_context.peptide_to_bags.get(parent, ())
    }
    anchor_bag_stats = AnchorBagExpansionStats(len(patterns), sum(map(is_searchable_pattern, patterns)))
    mass_by_peptide = _parallel_mass_variants(
        selected_parents | set(candidates),
        prediction_context,
        config.prediction_evidence.mass_equiv_max_substitutions,
        config.workers,
    )
    logger.info("prepared linked ordered mass variants in {:.2f}s", perf_counter() - started)
    frame, mappings = _projected_evidence_rows(
        config,
        candidates,
        prediction_context,
        representatives_by_peptide,
        mass_by_peptide,
        columns,
    )
    return frame, mappings, anchor_bag_stats


def _projection_task(task: tuple[str, ProjectionShard]) -> tuple[str, ProjectionCounts]:
    peptide, shard = task
    inputs = _worker_inputs
    try:
        return peptide, _project_candidate_evidence(
            peptide, shard, inputs["context"], inputs["mass"], inputs["substitutions"]
        )
    finally:
        # Shards preserve original-level locality without retaining every shard's graphs.
        peptide_projection.cached_coordinate_graph.cache_clear()
        peptide_projection._boundary_pairs.cache_clear()
        peptide_projection.ordered_mass_variants.cache_clear()
        peptide_projection._atomic_variants.cache_clear()


def _parallel_project_candidates(
    candidates: tuple[str, ...], inputs: dict, workers: int
) -> dict[str, ProjectionCounts]:
    tasks = [
        (peptide, shard)
        for peptide in candidates
        for shard in batched(sorted(inputs["representatives"][peptide]), 4, strict=False)
    ]
    counts = {peptide: ProjectionCounts() for peptide in candidates}
    started = perf_counter()
    logger.info(
        "projecting {} peptides across {} original-group tasks with {} workers", len(candidates), len(tasks), workers
    )
    for index, (peptide, result) in enumerate(_parallel_results(_projection_task, tasks, inputs, workers), 1):
        counts[peptide].witnesses.update(result.witnesses)
        counts[peptide].rejected += result.rejected
        counts[peptide].donors.update(result.donors)
        if index % max(1, len(tasks) // 50) == 0 or index == len(tasks):
            logger.info("projection tasks: {}/{} completed in {:.2f}s", index, len(tasks), perf_counter() - started)
    return counts


def _projected_evidence_rows(  # noqa: PLR0913
    config: AssignmentConfig,
    candidates: tuple[str, ...],
    prediction_context: PredictionContext,
    representatives_by_peptide: dict[str, set[str]],
    mass_by_peptide: dict[str, set[str]],
    columns: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, PeptideMappingEvidence]]:
    rows = []
    mapping_by_peptide = {}
    results = _parallel_project_candidates(
        candidates,
        {
            "context": prediction_context,
            "representatives": representatives_by_peptide,
            "mass": mass_by_peptide,
            "substitutions": config.prediction_evidence.mass_equiv_max_substitutions,
        },
        config.workers,
    )
    for peptide in candidates:
        representatives = representatives_by_peptide[peptide]
        counts = results.pop(peptide)
        bags = {query for method, query in counts.witnesses if method == "anchor_bag"}
        mass_equivalents = mass_by_peptide[peptide] | {
            query for method, query in counts.witnesses if method != "anchor_bag"
        }
        evidence = PeptideMappingEvidence(
            mass_equivalents=tuple(sorted(mass_equivalents)),
            anchor_bags=tuple(sorted(bags)),
            alpha_representatives=tuple(sorted(representatives)),
            anchor_bag_representation="projected_complete",
        )
        mapping_by_peptide[peptide] = evidence
        rows.append(_projection_mapping_row(peptide, evidence, counts))
    return pd.DataFrame(rows, columns=columns), mapping_by_peptide


def _projection_mapping_row(
    peptide: str,
    evidence: PeptideMappingEvidence,
    counts: ProjectionCounts,
) -> dict:
    return {
        "peptide": peptide,
        "mass_equivalents": json.dumps(evidence.mass_equivalents),
        "anchor_bags": json.dumps(evidence.anchor_bags),
        "alpha_representatives": json.dumps(evidence.alpha_representatives),
        "prediction_donors": json.dumps(sorted(counts.donors, key=donor_sort_key)),
        "anchor_bag_representation": evidence.anchor_bag_representation,
        "projection_witness_count": counts.witnesses.total(),
        "projection_query_count": len(counts.witnesses),
        "rejected_projection_count": counts.rejected,
    }


def _project_candidate_evidence(
    peptide: str,
    shard: ProjectionShard,
    context: PredictionContext,
    mass_by_peptide: dict[str, set[str]],
    max_substitutions: int,
) -> ProjectionCounts:
    """Count query placements for each original prediction and its linked FASTA parents."""
    counts = ProjectionCounts()
    for parent in shard:
        result = project_peptide_evidence(
            peptide,
            parent,
            parent,
            context.peptide_to_bags.get(parent, ()),
            mass_by_peptide[parent],
            max_substitutions,
            modified_predictions=context.peptide_to_modified.get(parent, ()),
        )
        counts.witnesses.update((item.method, item.sequence_or_pattern) for item in result.projections)
        counts.rejected += len(result.rejected)
        # Every row for this parent supplies its literal sequence, independently of its bag or modification profile.
        if any(hit.matched_evidence == parent and hit.source_evidence == parent for hit in result.projections):
            counts.donors.update(context.donors[parent])
    return counts


def _validate_config(config: AssignmentConfig) -> None:
    """Validate one AN search before reading large inputs."""
    if config.prediction_evidence.score_min is not None and not 0.0 <= config.prediction_evidence.score_min <= 1.0:
        raise ValueError("score_min must be between zero and one")
    if config.prediction_evidence.mass_equiv_max_substitutions < 1:
        raise ValueError("mass_equiv_max_substitutions must be positive")


def _assignment_tables(
    config: AssignmentConfig, evidence_by_peptide: dict[str, PeptideEvidence]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize each accepted peptide's report assignments and recovered identifiers."""
    assignments = []
    summaries = []
    for peptide in sorted(evidence_by_peptide):
        evidence = evidence_by_peptide[peptide]
        canonical_evidence = []
        canonical_sources = set()
        if evidence.expanded_source_ids:
            canonical_evidence.append("expanded_search_reference_assignment")
            canonical_sources.add("uniprot")
        if evidence.expanded_contaminant_ids:
            canonical_evidence.append("expanded_search_contaminant_assignment")
            canonical_sources.add("contaminants")
        match_method = "search_engine" if canonical_sources else ""
        assignments.append(
            {
                "peptide": peptide,
                "provenance": "canonical" if canonical_sources else "noncanonical",
                "search_identified": True,
                "alphanovo_identified": bool(evidence.alphanovo_ids),
                "origin_missing": evidence.origin_missing,
                "canonical_evidence": ";".join(canonical_evidence),
                "canonical_match_methods": match_method,
                "expanded_projects": config.project,
                "missing_origin_projects": config.project if evidence.origin_missing else "",
                "alphanovo_protein_ids": ";".join(sorted(evidence.alphanovo_ids)),
                "canonical_protein_ids": ";".join(sorted(evidence.expanded_source_ids)),
                "recovered_protein_ids": ";".join(sorted(evidence.recovered_source_ids)),
                "contaminant_protein_ids": ";".join(sorted(evidence.expanded_contaminant_ids)),
            }
        )
        summaries.append(
            {
                "peptide": peptide,
                "provenance": "canonical" if canonical_sources else "unassigned",
                "canonical_sources": ";".join(sorted(canonical_sources)),
                "canonical_match_methods": match_method,
            }
        )
    columns = (
        "peptide",
        "provenance",
        "search_identified",
        "alphanovo_identified",
        "origin_missing",
        "canonical_evidence",
        "canonical_match_methods",
        "expanded_projects",
        "missing_origin_projects",
        "alphanovo_protein_ids",
        "canonical_protein_ids",
        "recovered_protein_ids",
        "contaminant_protein_ids",
    )
    summary_columns = (
        "peptide",
        "provenance",
        "canonical_sources",
        "canonical_match_methods",
    )
    return pd.DataFrame(assignments, columns=columns), pd.DataFrame(summaries, columns=summary_columns)


def _input_paths(config: AssignmentConfig) -> list[str]:
    """Record the configured report, searched FASTA and prediction inputs."""
    return [
        str(path.resolve())
        for path in (
            config.report_path,
            config.prediction_evidence.fasta_path,
            *sorted(config.prediction_evidence.prediction_dir.glob(config.prediction_evidence.prediction_pattern)),
        )
    ]


def _assignment_config(config_path: Path, workers: int | None) -> AssignmentConfig:
    settings = load_config(config_path, "projection")
    prediction = settings.pop("prediction_evidence")
    prediction["prediction_dir"] = Path(prediction["prediction_dir"])
    prediction["fasta_path"] = Path(prediction["fasta_path"])
    settings["prediction_evidence"] = PredictionEvidenceConfig(**prediction)
    for key in ("output_dir", "report_path"):
        settings[key] = Path(settings[key])
    if workers is not None:
        settings["workers"] = workers
    return AssignmentConfig(**settings)


def _canonical_manifest(
    config: AssignmentConfig,
    outputs: dict[str, pd.DataFrame],
    anchor_bag_stats: AnchorBagExpansionStats,
    excluded_controls: pd.DataFrame,
) -> dict[str, object]:
    return {
        "schema": 1,
        "stage": "canonical",
        "project": config.project,
        "acceptance_policy": config.acceptance_policy,
        "inputs": _input_paths(config),
        "report_path": str(config.report_path.resolve()),
        "prediction_dir": str(config.prediction_evidence.prediction_dir.resolve()),
        "prediction_pattern": config.prediction_evidence.prediction_pattern,
        "fasta_path": str(config.prediction_evidence.fasta_path.resolve()),
        "entrapment_controls": {
            "policy": "exclude control-only observations; retain mixed biological assignments",
            "excluded_accepted_observations": len(excluded_controls),
            "excluded_unique_literal_peptides": excluded_controls["Stripped.Sequence"].nunique(),
        },
        "mapping_semantics": "reported_peptide_coordinate_projections",
        "anchor_bag_representation": "projected_complete",
        "bag_boundary_policy": "enumerate_all_compatible_projections",
        "score_min": config.prediction_evidence.score_min,
        "mass_equiv_max_substitutions": config.prediction_evidence.mass_equiv_max_substitutions,
        "anchor_bag_evidence": {
            "unseeded_patterns_searched": False,
            "concrete_expansion_limit": None,
            "patterns_total": anchor_bag_stats.patterns_total,
            "patterns_searchable": anchor_bag_stats.patterns_searchable,
        },
        "outputs": list(outputs),
    }


@app.command()
def main(
    config_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    workers: Annotated[int | None, typer.Option(min=1)] = None,
) -> None:
    """Assign canonical provenance using the configured paths and thresholds.

    Parameters
    ----------
    config_path : pathlib.Path
        Plasma configuration containing the projection section.
    workers : int, optional
        Execution worker override, for an explicit scheduler allocation.
    """
    config = _assignment_config(config_path, workers)
    _validate_config(config)
    config.output_dir.mkdir(parents=True)
    report = read_accepted_report(
        config.report_path,
        DIAReportPolicy(**config.acceptance_policy),
        ["Run", "Precursor.Id", "Stripped.Sequence", "Protein.Ids"],
    )
    evidence_by_peptide, excluded_controls = _expanded_report_evidence(report, config.report_path)
    del report
    logger.info(
        "excluded {} accepted control-only observations spanning {} literal peptides",
        len(excluded_controls),
        excluded_controls["Stripped.Sequence"].nunique(),
    )
    evidence_candidates = tuple(
        sorted(
            peptide
            for peptide, evidence in evidence_by_peptide.items()
            if not evidence.has_canonical_assignment or evidence.origin_missing
        )
    )
    logger.info("recovering prediction evidence for {} accepted peptide candidates", len(evidence_candidates))
    evidence_frame, mapping_by_peptide, anchor_bag_stats = _mapping_evidence(
        config,
        evidence_candidates,
        evidence_by_peptide,
    )
    _recover_empty_origin_ids(config, evidence_by_peptide, mapping_by_peptide)
    assignments, summary = _assignment_tables(config, evidence_by_peptide)
    residual = summary.loc[summary["provenance"] == "unassigned", ["peptide"]]
    residual_peptides = set(residual["peptide"])
    mapping_frame = evidence_frame.loc[evidence_frame["peptide"].isin(residual_peptides)].reset_index(drop=True)

    outputs = {
        "01_peptide_mapping_evidence.tsv": mapping_frame,
        "01_canonical_assignments.tsv": assignments,
        "01_canonical_summary.tsv": summary,
        "01_noncanonical_peptides.tsv": residual,
        "01_excluded_control_observations.tsv": excluded_controls,
    }
    for filename, table in outputs.items():
        write_tsv_atomic(table, config.output_dir / filename)
    write_json_atomic(
        _canonical_manifest(config, outputs, anchor_bag_stats, excluded_controls),
        config.output_dir / "01_provenance_manifest.json",
    )
    logger.info(
        "assigned {} of {} accepted peptides to the canonical FASTA", len(summary) - len(residual), len(summary)
    )


if __name__ == "__main__":
    app()
