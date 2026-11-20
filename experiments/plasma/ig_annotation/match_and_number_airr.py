"""Rebuild full-population AIRR support from complete canonical peptide evidence."""

import csv
import gc
import gzip
import json
import multiprocessing
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.dia_report import DIAReportPolicy, accepted_biological_observations
from alphanovo.utils.io import write_json_atomic, write_tsv_atomic
from experiments.plasma.ig_annotation.match_ig_airr import _records
from experiments.plasma.ig_annotation.number_ig_regions import (
    _schematic_positions,
    number_sequences,
    place_representative,
    sequence_id,
)
from experiments.plasma.provenance import sequence_relation
from experiments.plasma.provenance.airr_inputs import _donor_from_path, donor_from_run
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence, load_config, read_mapping_evidence

app = typer.Typer(add_completion=False)
FIELDS = ("sequence_aa", "sequence_alignment_aa")
DONORS = tuple(f"Ind{index}" for index in range(1, 19))
TARGET_MATCH_COLUMNS = [
    "workflow",
    "peptide",
    "airr_donor",
    "evidence",
    "method",
    "sequence_field",
    "target",
    "locus",
    "sequence",
    "peptide_start",
    "peptide_end",
    "supporting_reads",
    "candidate_targets",
]
REPRESENTATIVE_COLUMNS = [*TARGET_MATCH_COLUMNS, "source_fasta"]
PLACEMENT_COLUMNS = [
    *TARGET_MATCH_COLUMNS,
    "query_start",
    "source_fasta",
    "placement_id",
    "sequence_id",
    "observed_plasma_donors",
    "status",
    "reason",
    "chain_type",
    "numbering_score",
    "numbered_end_exclusive",
    "numbering_error",
    "imgt_positions",
    "regions",
    "mapped_residues",
    "target_span_residues",
    "residue_mapping",
    "placement_basis",
    "peptide_letter_alignment",
    "unmapped_peptide_residues",
    "plasma_donor",
    "view",
    "display_positions",
]
SUPPORT_COLUMNS = [
    "workflow",
    "peptide",
    "airr_donor",
    "evidence",
    "sequence_field",
    "match_methods",
    "supporting_reads",
    "candidate_targets",
]
WITNESS_COLUMNS = [
    "workflow",
    "peptide",
    "airr_donor",
    "sequence_field",
    "source_fasta",
    "accession",
    "sequence_id",
    "locus",
    "supporting_reads",
    "start",
    "stop",
    "matched_sequence",
    "method",
    "pattern",
]
METHOD_RANK = {"exact": 0, "il_equivalent": 1, "mass_equivalent": 1, "anchor_bag": 2}


def _load_projection(stage: Path, inputs: list[str]) -> tuple[dict, pd.DataFrame]:
    receipt = stage / "01_provenance_manifest.json"
    manifest = json.loads(receipt.read_text())
    if manifest["anchor_bag_representation"] != "projected_complete" or manifest["source"] != "uniprot":
        raise ValueError("AIRR matching requires complete projected evidence for the UniProt search")
    summary = stage / "01_canonical_summary.tsv"
    queries = pd.read_csv(summary, sep="\t", usecols=["peptide", "provenance"], keep_default_na=False)
    if queries.peptide.duplicated().any():
        raise ValueError("Canonical projection contains duplicate peptide identities")
    inputs.extend(str(path.resolve()) for path in (receipt, summary, stage / "01_peptide_mapping_evidence.tsv"))
    inputs.extend(manifest["inputs"])
    return manifest, queries


def _observations(manifest: dict, universe: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    report = Path(manifest["report_path"])
    accepted = accepted_biological_observations(
        pd.read_parquet(report), DIAReportPolicy(**manifest["acceptance_policy"])
    )
    if not {"Run", "Precursor.Id", "Stripped.Sequence"} <= set(accepted.columns):
        raise ValueError("Complete report must retain run, precursor and literal peptide identities")
    if accepted[["Run", "Precursor.Id", "Stripped.Sequence"]].isna().any().any():
        raise ValueError("Accepted observations contain missing identities")
    if set(accepted["Stripped.Sequence"]) != universe:
        raise ValueError("Accepted complete report and canonical literal peptide universe differ")
    donor_by_run = {run: donor_from_run(run) for run in accepted.Run.unique()}
    accepted["workflow"] = "uniprot"
    accepted["plasma_donor"] = accepted.Run.map(donor_by_run)
    keys = ["workflow", "peptide", "plasma_donor"]
    observations = accepted.rename(columns={"Stripped.Sequence": "peptide"})[keys].drop_duplicates()
    if set(observations.plasma_donor) != set(DONORS):
        raise ValueError("Require accepted observations for all 18 donors")
    return observations.sort_values(keys).reset_index(drop=True), accepted


def _airr_jobs(config: dict, inputs: list[str], output_dir: Path, chunk_size: int) -> list[tuple]:
    jobs = []
    for field in FIELDS:
        generation = Path(config["airr_directories"][field]).resolve(strict=True)
        fastas = {_donor_from_path(path): path for path in generation.glob("*.ig.fasta")}
        if set(fastas) != set(DONORS):
            raise ValueError(f"Require an AIRR FASTA for each of the 18 donors in {generation}")
        for donor, path in fastas.items():
            inputs.append(str(path.resolve()))
            jobs.append((donor, field, path, output_dir / "witnesses" / f"{donor}.{field}.tsv.gz", chunk_size))
    return sorted(jobs)


def _search_source(job: tuple) -> tuple[list[dict], list[dict], str, int]:
    donor, field, path, witness_path, chunk_size = job
    source = str(path.resolve())
    methods, reads, targets = defaultdict(set), defaultdict(int), defaultdict(int)
    candidates, best = defaultdict(int), {}
    count = 0
    with gzip.open(witness_path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=WITNESS_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for records in _records(path, chunk_size):
            by_target = {target: (sequence, copies, locus) for target, sequence, copies, locus in records}
            if len(by_target) != len(records):
                raise ValueError(f"Duplicate target IDs in AIRR source chunk: {path}")
            triples = [(source, target, sequence) for target, sequence, _, _ in records]
            matched = defaultdict(lambda: defaultdict(list))
            for hit in sequence_relation._scan(triples):
                target, peptide = hit["accession"], hit["peptide"]
                sequence, copies, locus = by_target[target]
                writer.writerow(
                    {
                        **{
                            key: hit[key]
                            for key in (
                                "peptide",
                                "source_fasta",
                                "accession",
                                "sequence_id",
                                "start",
                                "stop",
                                "matched_sequence",
                                "method",
                                "pattern",
                            )
                        },
                        "workflow": "uniprot",
                        "airr_donor": donor,
                        "sequence_field": field,
                        "locus": locus,
                        "supporting_reads": copies,
                    }
                )
                matched[target][peptide].append(hit)
                count += 1
            for target, peptide_hits in matched.items():
                sequence, copies, locus = by_target[target]
                for peptide, spans in peptide_hits.items():
                    methods[peptide].update(hit["method"] for hit in spans)
                    reads[peptide] += copies
                    targets[peptide] += 1
                    key = peptide, locus
                    candidates[key] += 1
                    rank = (min(METHOD_RANK[hit["method"]] for hit in spans), -copies, -len(sequence), target)
                    if key not in best or rank < best[key][0]:
                        best[key] = rank, target, sequence, copies, spans
    support = [
        {
            "workflow": "uniprot",
            "peptide": peptide,
            "airr_donor": donor,
            "evidence": "direct",
            "sequence_field": field,
            "match_methods": ";".join(sorted(methods[peptide])),
            "supporting_reads": reads[peptide],
            "candidate_targets": targets[peptide],
        }
        for peptide in sorted(methods)
    ]
    representatives = []
    for (peptide, locus), (_, target, sequence, copies, spans) in sorted(best.items()):
        for method, start, end in sorted({(hit["method"], hit["start"], hit["stop"]) for hit in spans}):
            representatives.append(
                {
                    "workflow": "uniprot",
                    "peptide": peptide,
                    "airr_donor": donor,
                    "evidence": "direct",
                    "method": method,
                    "sequence_field": field,
                    "source_fasta": source,
                    "target": target,
                    "locus": locus,
                    "sequence": sequence,
                    "peptide_start": start,
                    "peptide_end": end,
                    "supporting_reads": copies,
                    "candidate_targets": candidates[peptide, locus],
                }
            )
    logger.info("Scanned {} {}: {} supported peptides, {} coordinate witnesses", donor, field, len(support), count)
    return support, representatives, str(witness_path), count


def _mapping_evidence(stage: Path, queries: pd.DataFrame) -> tuple[dict, set[str]]:
    path = stage / "01_peptide_mapping_evidence.tsv"
    available = set(pd.read_csv(path, sep="\t", usecols=["peptide"]).peptide)
    universe = set(queries.peptide)
    literal_reference = universe - available
    reference = set(queries.loc[queries.provenance.eq("canonical"), "peptide"])
    if literal_reference - reference:
        raise ValueError("Accepted de novo peptides lack complete projected mapping evidence")
    evidence = read_mapping_evidence(path, tuple(sorted(universe & available)))
    if any(item.anchor_bag_representation != "projected_complete" for item in evidence.values()):
        raise ValueError("Every prediction-backed query must carry complete projected evidence")
    evidence.update(
        {
            peptide: PeptideMappingEvidence((), (), (), (), anchor_bag_representation="raw")
            for peptide in literal_reference
        }
    )
    return evidence, literal_reference


@app.command()
def match(
    config_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    workers: int = typer.Option(8, min=1),
    chunk_size: int = typer.Option(1000, min=1),
) -> None:
    """Search all accepted peptides against both configured AIRR sequence fields.

    Parameters
    ----------
    config_path : pathlib.Path
        Plasma configuration selecting the canonical projection, AIRR FASTAs and matching output directory.
    workers : int
        Processes sharing prepared sequence indexes through fork.
    chunk_size : int
        Target records scanned per bounded source chunk.
    """
    config = load_config(config_path, "provenance")
    stage = Path(config["stage1_dir"])
    output_dir = Path(config["airr_matching_dir"])
    if output_dir.exists():
        raise FileExistsError(f"Use a new matching generation: {output_dir}")
    inputs = []
    manifest, queries = _load_projection(stage, inputs)
    observations, accepted = _observations(manifest, set(queries.peptide))
    evidence, literal_reference = _mapping_evidence(stage, queries)
    output_dir.mkdir(parents=True)
    logger.remove()
    logger.add(sys.stdout)
    (output_dir / "witnesses").mkdir()
    logger.add(output_dir / "matching.log")
    jobs = _airr_jobs(config, inputs, output_dir, chunk_size)
    write_tsv_atomic(observations, output_dir / "observations.tsv")
    accepted.to_parquet(output_dir / "accepted_report.parquet", index=False)
    write_tsv_atomic(
        pd.DataFrame(
            {
                "workflow": manifest["source"],
                "peptide": queries.peptide,
                "evidence_kind": queries.peptide.map(
                    lambda peptide: (
                        "accepted_reference_literal" if peptide in literal_reference else "projected_complete"
                    )
                ),
            }
        ),
        output_dir / "query_evidence_kinds.tsv",
    )
    del accepted
    sequence_relation._WorkerState.automaton, sequence_relation._WorkerState.patterns = sequence_relation._prepare(
        evidence
    )
    del evidence
    support, representatives, witness_counts = [], [], {}
    gc.collect()
    gc.freeze()
    try:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)), mp_context=multiprocessing.get_context("fork")
        ) as pool:
            for rows, reps, witness, count in pool.map(_search_source, jobs, chunksize=1):
                support.extend(rows)
                representatives.extend(reps)
                witness_counts[str(Path(witness).relative_to(output_dir))] = count
    finally:
        sequence_relation._WorkerState.automaton, sequence_relation._WorkerState.patterns = None, ()
        gc.unfreeze()
    write_tsv_atomic(pd.DataFrame(support, columns=SUPPORT_COLUMNS), output_dir / "airr_support.tsv")
    write_tsv_atomic(
        pd.DataFrame(representatives, columns=REPRESENTATIVE_COLUMNS),
        output_dir / "match_representatives.tsv",
    )
    names = [
        "observations.tsv",
        "accepted_report.parquet",
        "query_evidence_kinds.tsv",
        "airr_support.tsv",
        "match_representatives.tsv",
        *witness_counts,
    ]
    write_json_atomic(
        {
            "kind": "canonical_fig4_matching",
            "status": "complete",
            "projection_dir": str(stage.resolve()),
            "acceptance_policy": manifest["acceptance_policy"],
            "project": manifest["project"],
            "report_path": str(Path(manifest["report_path"]).resolve()),
            "scope": "all_accepted",
            "minimum_peptide_length": manifest["acceptance_policy"]["min_peptide_length"],
            "peptide_count": len(queries),
            "observation_count": len(observations),
            "donors": list(DONORS),
            "sequence_fields": list(FIELDS),
            "airr_sequence_aa_dir": str(next(job[2].parent for job in jobs if job[1] == "sequence_aa")),
            "airr_sequence_alignment_aa_dir": str(
                next(job[2].parent for job in jobs if job[1] == "sequence_alignment_aa")
            ),
            "inputs": sorted(set(inputs)),
            "outputs": names,
            "witness_counts": witness_counts,
            "reference_literal_only_peptides": len(literal_reference),
            "definitions": {
                "observations": "All accepted extended-report literal peptides, regardless of source category; deduplicated workflow/peptide/plasma_donor. Complete accepted precursor/run rows retained separately.",
                "matching": "Full canonical exact/I-L and recorded mass relation; projected_complete bags verified symbolically without expansion or caps. Explicit reference/shared peptides lacking prediction evidence use their accepted literal sequence only; missing de novo evidence is an error.",
                "support": "Fresh full-population search of both fields in all 18 donors; source-level supporting reads counted once per matched target, not once per method/span.",
                "witnesses": "Every returned source target/method/pattern span; zero-based half-open coordinates and literal matched spelling.",
                "representatives": "Per peptide/donor/field/locus select best method rank, then most copies, longest sequence, lexical target. Retain all distinct method/spans on that target; no relaxed publication dependency.",
            },
        },
        output_dir / "manifest.json",
    )


@app.command()
def number(  # noqa: PLR0913
    *,
    matching_dir: Path = typer.Option(..., exists=True, file_okay=False),
    output_dir: Path = typer.Option(..., file_okay=False),
    cache_source: Path | None = typer.Option(None),
    batch_size: int = typer.Option(32, min=1),
    workers: int = typer.Option(4, min=1),
    cpu: Annotated[bool, typer.Option("--cpu/--no-cpu")] = False,
) -> None:
    """Number fresh own-donor representatives in actual AIRR coordinates.

    Parameters
    ----------
    matching_dir : pathlib.Path
        Completed canonical all-peptide matching generation.
    output_dir : pathlib.Path
        New destination for numbering and peptide placements.
    cache_source : pathlib.Path, optional
        Read-only source cache copied before sequence-identity validation and reuse.
    batch_size : int
        Unique representative sequences per numbering batch.
    workers : int
        Numbering worker count.
    cpu : bool
        Use CPU instead of an available GPU for missing sequence numbering.
    """

    observations_path = matching_dir / "observations.tsv"
    observations = pd.read_csv(observations_path, sep="\t", keep_default_na=False)
    inputs = [str(observations_path.resolve())]
    if output_dir.exists():
        raise FileExistsError(f"Use a new numbering generation: {output_dir}")
    representative_path = matching_dir / "match_representatives.tsv"
    inputs.append(str(representative_path.resolve()))
    representatives = pd.read_csv(representative_path, sep="\t", usecols=REPRESENTATIVE_COLUMNS, keep_default_na=False)
    own = observations.rename(columns={"plasma_donor": "airr_donor"})
    representatives = representatives.merge(own, on=["workflow", "peptide", "airr_donor"], validate="many_to_one")
    output_dir.mkdir(parents=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "numbering.log")
    if cache_source is not None:
        inputs.append(str(cache_source.resolve()))
        with (
            sqlite3.connect(f"{cache_source.resolve().as_uri()}?mode=ro", uri=True) as source,
            sqlite3.connect(output_dir / "anarcii_imgt_cache.sqlite3") as destination,
        ):
            source.backup(destination)
    sequences = {sequence_id(sequence): sequence for sequence in representatives.sequence.unique()}
    numbered, metadata = number_sequences(sequences, output_dir, batch_size=batch_size, cpu=cpu, workers=workers)
    projections = {key: _schematic_positions(item["alignment"]) for key, item in numbered.items()}
    donors = observations.groupby(["workflow", "peptide"]).plasma_donor.agg(set).to_dict()
    rows = []
    for index, row in enumerate(representatives.to_dict("records")):
        key = sequence_id(row["sequence"])
        placement = place_representative(row, numbered[key], index, donors[row["workflow"], row["peptide"]])
        mapped = json.loads(placement["residue_mapping"])
        positions = sorted({position for item in mapped for position in projections[key].get(item["target_index"], ())})
        placement.update(plasma_donor=row["airr_donor"], view="direct", display_positions=";".join(map(str, positions)))
        rows.append(placement)
    placements = pd.DataFrame(rows, columns=PLACEMENT_COLUMNS)
    write_tsv_atomic(placements, output_dir / "imgt_schematic_peptide_placements.tsv")
    placed = {(row["workflow"], row["peptide"], row["plasma_donor"]) for row in rows if row["display_positions"]}
    with (output_dir / "imgt_numbered_sequences.jsonl").open("w") as handle:
        for key, result in numbered.items():
            handle.write(json.dumps({"sequence_id": key, "sequence": sequences[key], **result}) + "\n")
    names = [
        "imgt_schematic_peptide_placements.tsv",
        "imgt_numbered_sequences.jsonl",
        "anarcii_imgt_cache.sqlite3",
    ]
    write_json_atomic(
        {
            "kind": "canonical_fig4_numbering",
            "matching_dir": str(matching_dir.resolve()),
            "numbering": metadata,
            "inputs": inputs,
            "outputs": names,
            "unique_sequences": len(sequences),
            "representative_occurrences": len(rows),
            "placed_observations": len(placed),
            "interpretation": "Fresh full-relation own-donor representatives, actual ANARCII IMGT numbering with existing within-region schematic projection. Target spans for bag/mass witnesses are not guessed peptide-letter alignments. Selected representatives, not consensus over all candidate targets.",
        },
        output_dir / "manifest.json",
    )


if __name__ == "__main__":
    app()
