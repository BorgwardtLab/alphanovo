"""Rebuild full-population AIRR support from complete canonical peptide evidence."""

import csv
import gzip
import json
import re
from collections import defaultdict
from collections.abc import Iterator
from itertools import batched
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from Bio.SeqIO.FastaIO import SimpleFastaParser
from loguru import logger

from alphanovo.utils.dia_report import DIAReportPolicy, read_accepted_report
from alphanovo.utils.fasta_mapping import fork_pool
from alphanovo.utils.io import write_tsv_atomic
from alphanovo.utils.logging import configure_logging
from experiments.plasma.ig_annotation.number_ig_regions import (
    number_sequences,
    place_representative,
    schematic_positions,
    sequence_id,
)
from experiments.plasma.protein_origins import split_entrapment_observations
from experiments.plasma.provenance import sequence_relation
from experiments.plasma.provenance.airr_inputs import DONORS, donor_from_path, donor_from_run
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence, load_config, read_mapping_evidence

app = typer.Typer(add_completion=False)
FIELDS = ("sequence_aa", "sequence_alignment_aa")
TARGET_MATCH_COLUMNS = [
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
    "peptide",
    "airr_donor",
    "evidence",
    "sequence_field",
    "match_methods",
    "supporting_reads",
    "candidate_targets",
]
WITNESS_COLUMNS = [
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


def _observations(report: Path, policy: DIAReportPolicy) -> pd.DataFrame:
    accepted = read_accepted_report(report, policy, ["Run", "Stripped.Sequence", "Protein.Ids"])
    biological, _ = split_entrapment_observations(accepted)
    donors = {run: donor_from_run(run) for run in biological.Run.unique()}
    observations = biological.rename(columns={"Stripped.Sequence": "peptide"}).assign(
        plasma_donor=biological.Run.map(donors)
    )
    return observations[["peptide", "plasma_donor"]].drop_duplicates().sort_values(["peptide", "plasma_donor"])


def _records(path: Path, chunk_size: int) -> Iterator[list[tuple[str, str, int, str]]]:
    with path.open() as handle:
        for group in batched(SimpleFastaParser(handle), chunk_size, strict=False):
            records = []
            for header, sequence in group:
                target = header.split(maxsplit=1)[0]
                copies = re.search(r"(?:^|\s)copies=(\d+)(?:\s|$)", header)
                if not copies:
                    raise ValueError(f"Missing AIRR read count for {target}")
                records.append((target, sequence.upper(), int(copies[1]), target.split("_", 1)[0]))
            yield records


def _airr_jobs(config: dict, output_dir: Path, chunk_size: int) -> list[tuple]:
    jobs = []
    for field in FIELDS:
        generation = Path(config["airr_directories"][field]).resolve(strict=True)
        fastas = {donor_from_path(path): path for path in generation.glob("*.ig.fasta")}
        if set(fastas) != set(DONORS):
            raise ValueError(f"Require an AIRR FASTA for each of the 18 donors in {generation}")
        for donor, path in fastas.items():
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
        {peptide: PeptideMappingEvidence((), (), (), anchor_bag_representation="raw") for peptide in literal_reference}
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
    projection = load_config(config_path, "projection")
    queries = pd.read_csv(stage / "01_canonical_summary.tsv", sep="\t", usecols=["peptide", "provenance"])
    observations = _observations(Path(projection["report_path"]), DIAReportPolicy(**projection["acceptance_policy"]))
    evidence, _ = _mapping_evidence(stage, queries)
    output_dir.mkdir(parents=True)
    configure_logging(output_dir / "matching.log")
    (output_dir / "witnesses").mkdir()
    jobs = _airr_jobs(config, output_dir, chunk_size)
    write_tsv_atomic(observations, output_dir / "observations.tsv")
    sequence_relation._WorkerState.automaton, sequence_relation._WorkerState.patterns = (
        sequence_relation.prepare_relation_matchers(evidence)
    )
    del evidence
    support, representatives, witness_counts = [], [], {}
    try:
        with fork_pool(min(workers, len(jobs))) as pool:
            for rows, reps, witness, count in (
                map(_search_source, jobs) if pool is None else pool.map(_search_source, jobs)
            ):
                support.extend(rows)
                representatives.extend(reps)
                witness_counts[str(Path(witness).relative_to(output_dir))] = count
    finally:
        sequence_relation._WorkerState.automaton, sequence_relation._WorkerState.patterns = None, ()
    write_tsv_atomic(pd.DataFrame(support, columns=SUPPORT_COLUMNS), output_dir / "airr_support.tsv")
    write_tsv_atomic(
        pd.DataFrame(representatives, columns=REPRESENTATIVE_COLUMNS),
        output_dir / "match_representatives.tsv",
    )


@app.command()
def number(
    *,
    matching_dir: Path = typer.Option(..., exists=True, file_okay=False),
    output_dir: Path = typer.Option(..., file_okay=False),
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
    representatives = representatives.merge(own, on=["peptide", "airr_donor"], validate="many_to_one")
    output_dir.mkdir(parents=True)
    configure_logging(output_dir / "numbering.log")
    sequences = {sequence_id(sequence): sequence for sequence in representatives.sequence.unique()}
    numbered = number_sequences(sequences, batch_size=batch_size, cpu=cpu, workers=workers)
    projections = {key: schematic_positions(item["alignment"]) for key, item in numbered.items()}
    donors = observations.groupby("peptide").plasma_donor.agg(set).to_dict()
    rows = []
    for index, row in enumerate(representatives.to_dict("records")):
        key = sequence_id(row["sequence"])
        placement = place_representative(row, numbered[key], index, donors[row["peptide"]])
        mapped = json.loads(placement["residue_mapping"])
        positions = sorted({position for item in mapped for position in projections[key].get(item["target_index"], ())})
        placement.update(plasma_donor=row["airr_donor"], view="direct", display_positions=";".join(map(str, positions)))
        rows.append(placement)
    placements = pd.DataFrame(rows, columns=PLACEMENT_COLUMNS)
    write_tsv_atomic(placements, output_dir / "imgt_schematic_peptide_placements.tsv")
    with (output_dir / "imgt_numbered_sequences.jsonl").open("w") as handle:
        for key, result in numbered.items():
            handle.write(json.dumps({"sequence_id": key, "sequence": sequences[key], **result}) + "\n")


if __name__ == "__main__":
    app()
