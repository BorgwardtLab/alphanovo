"""Shared AIRR readers and the recorded peptide relation used by NCBI preparation."""

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import ahocorasick
import pandas as pd
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_peptide_provenance"))
from provenance_common import (
    PeptideMappingEvidence,
    read_json,
)
from sequence_relation import _prepare, iter_relation_matches

from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from alphanovo.utils.peptides import normalize_peptide_sequence

type AirrRecord = tuple[str, str, int, str]


@dataclass
class Matcher:
    """Fork-shared canonical string associations and symbolic bag patterns."""

    automaton: ahocorasick.Automaton | None
    patterns: tuple[tuple[str, tuple[str, ...], list[str | Counter]], ...]


class WorkerState:
    """Immutable matching state inherited by local fork workers."""

    matcher: Matcher | None = None


def _table(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    """Read a small prepared table without altering peptide identity."""
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    return frame


def _mapping_evidence(path: Path, requested: set[str]) -> dict[str, PeptideMappingEvidence]:
    """Stream only requested JSON evidence rows; do not retain unrelated keys.

    Parameters
    ----------
    path : pathlib.Path
        Current workflow's stage-one mapping evidence, possibly gigabytes large.
    requested : set[str]
        Exact (not I/L-normalized) count keys requiring evidence.

    Returns
    -------
    dict[str, PeptideMappingEvidence]
        Complete recorded relation for requested keys only.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Required current workflow mapping evidence is missing: {path}")
    columns = ("mass_equivalents", "anchor_bags", "alpha_representatives", "original_predictions")
    csv.field_size_limit(sys.maxsize)
    evidence = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if {"peptide", "anchor_bag_representation", *columns} - set(reader.fieldnames or []):
            raise ValueError(f"Required JSON mapping evidence columns missing: {path}")
        for number, row in enumerate(reader, 2):
            peptide = row["peptide"]
            if peptide not in requested:
                continue
            if peptide in evidence:
                raise ValueError(f"Duplicate requested evidence: {path}:{number}: {peptide}")
            values = {}
            for column in columns:
                value = json.loads(row[column])
                if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
                    raise ValueError(f"Invalid JSON string array: {path}:{number}: {column}: {peptide}")
                values[column] = tuple(value)
            evidence[peptide] = PeptideMappingEvidence(
                **values, anchor_bag_representation=row["anchor_bag_representation"]
            )
    missing = requested - evidence.keys()
    if missing:
        raise ValueError(f"Regenerate required mapping evidence {path}; missing exact peptide keys: {sorted(missing)}")
    return evidence


def _prepare_matcher(evidence: dict[str, PeptideMappingEvidence]) -> Matcher:
    """Reuse canonical preparation, keeping all recorded bags symbolic."""
    for peptide, item in evidence.items():
        for variant in item.mass_equivalents:
            if variant != normalize_peptide_sequence(variant):
                raise ValueError(f"Non-normalized recorded mass variant for {peptide}: {variant}")
    automaton, patterns = _prepare(evidence)
    logger.info("Prepared {} peptides and {} symbolic bag patterns", len(evidence), len(patterns))
    return Matcher(automaton, patterns)


def _records(path: Path, chunk_size: int) -> Iterator[list[AirrRecord]]:
    """Stream validated, ungapped AIRR records in bounded chunks."""
    chunk = []
    header = None
    parts = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            if text.startswith(">"):
                if header is not None:
                    chunk.append(_record(header, parts, path))
                    if len(chunk) >= chunk_size:
                        yield chunk
                        chunk = []
                header, parts = text[1:], []
            elif header is None:
                raise ValueError(f"Sequence before FASTA header: {path}")
            else:
                parts.append(text)
    if header is None:
        raise ValueError(f"Empty AIRR FASTA: {path}")
    chunk.append(_record(header, parts, path))
    if chunk:
        yield chunk


def _record(header: str, parts: list[str], path: Path) -> AirrRecord:
    """Decode donor-specific read support without using a raw-hit header count."""
    target = header.split(maxsplit=1)[0]
    copies = re.search(r"(?:^|\s)copies=(\d+)(?:\s|$)", header)
    locus = target.split("_", 1)[0]
    sequence = "".join(parts).upper()
    if copies is None or int(copies.group(1)) < 1 or locus not in {"IGH", "IGK", "IGL"}:
        raise ValueError(f"Invalid AIRR target/locus/read count: {path}: {header}")
    if not sequence or "-" in sequence or "." in sequence or not sequence.isascii():
        raise ValueError(f"Expected nonempty ungapped AIRR target sequence: {path}: {target}")
    return target, sequence, int(copies.group(1)), locus


def _chunk_matches(records: list[AirrRecord], matcher: Matcher) -> dict[str, dict[str, set[tuple[str, int, int]]]]:
    """Collect every canonical relation span without expanding bag permutations."""
    matched = defaultdict(lambda: defaultdict(set))
    if len({record[0] for record in records}) != len(records):
        raise ValueError("Duplicate AIRR target IDs within a FASTA chunk")
    sequences = [record[1] for record in records]
    for index, peptide, method, start, stop, _pattern in iter_relation_matches(
        sequences, matcher.automaton, matcher.patterns
    ):
        matched[records[index][0]][peptide].add((method, start, stop))
    return matched


def _prepare_workflow(workflow: str, peptides: set[str], plasma_root: Path, inputs: list[str]) -> tuple[Matcher, int]:
    """Prepare recorded residual relations and configured canonical mass variants."""
    stage_dir = plasma_root / "results/plasma_analysis/provenance" / workflow / "LabCohort_Neat"
    stage_manifest_path = stage_dir / "01_provenance_manifest.json"
    inputs.append(str(stage_manifest_path.resolve()))
    stage_manifest = read_json(stage_manifest_path)
    summary_path = stage_dir / "01_canonical_summary.tsv"
    inputs.append(str(summary_path.resolve()))
    summary = _table(summary_path, ["peptide", "provenance"])
    canonical = peptides & set(summary.loc[summary.provenance.eq("canonical"), "peptide"])
    requested = peptides - canonical
    path = stage_dir / "01_peptide_mapping_evidence.tsv"
    inputs.append(str(path.resolve()))
    logger.info(
        "Preparing {} recorded noncanonical and {} canonical queries for {}",
        len(requested),
        len(canonical),
        workflow,
    )
    evidence = _mapping_evidence(path, requested) if requested else {}
    swaps = build_swap_table()
    for peptide in canonical:
        normalized = normalize_peptide_sequence(peptide)
        variants = generate_variants(
            normalized, swaps, max_substitutions=stage_manifest["mass_equiv_max_substitutions"]
        )
        variants.add(normalized)
        evidence[peptide] = PeptideMappingEvidence(
            mass_equivalents=tuple(sorted(variants)),
            anchor_bags=(),
            alpha_representatives=(),
            original_predictions=(),
        )
    return _prepare_matcher(evidence), len(canonical)
