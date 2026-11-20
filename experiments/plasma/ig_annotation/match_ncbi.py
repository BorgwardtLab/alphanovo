"""Match accepted plasma peptides to the complete human NCBI protein FASTA."""

import gc
import gzip
import hashlib
import json
import multiprocessing
import re
import sys
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from time import monotonic

import pandas as pd
import pyarrow.parquet as pq
import typer
from Bio.SeqIO.FastaIO import SimpleFastaParser
from loguru import logger

from experiments.plasma.ig_annotation.match_ig_airr import WorkerState, _chunk_matches, _prepare_workflow

app = typer.Typer(add_completion=False)


def _observations(report: Path) -> pd.DataFrame:
    frame = pq.read_table(
        report,
        columns=["Stripped.Sequence", "Run"],
        filters=[("Q.Value", "<=", 0.01), ("Global.Q.Value", "<=", 0.01)],
    ).to_pandas()
    frame = frame.rename(columns={"Stripped.Sequence": "peptide"})
    donors = frame.Run.str.extract(r"(?:^|_)Ind(\d+)(?:_|$)", expand=False)
    if donors.isna().any() or not donors.astype(int).between(1, 18).all():
        raise ValueError("Accepted DIA-NN rows contain missing or unknown donor identities")
    if not frame.peptide.str.fullmatch("[A-Z]+", na=False).all():
        raise ValueError("Expected literal, uppercase stripped peptide sequences")
    result = frame.assign(workflow="uniprot", plasma_donor="Ind" + donors)[
        ["workflow", "peptide", "plasma_donor"]
    ].drop_duplicates()
    if result.empty:
        raise ValueError("The accepted plasma peptide population is empty")
    assert not result.duplicated().any()
    return result.sort_values(list(result.columns)).reset_index(drop=True)


def _reference_chunks(reference: Path, aliases: Path, chunk_size: int, counters: dict) -> Iterator[list]:
    seen = set()
    chunk = []
    with reference.open() as handle, gzip.open(aliases, "wt") as output:
        output.write("sequence_id\taccession\tdescription\n")
        for header, raw_sequence in SimpleFastaParser(handle):
            sequence = raw_sequence.upper()
            if not sequence or not sequence.isascii() or not re.fullmatch("[A-Za-z*.-]+", sequence):
                raise ValueError(f"Invalid NCBI protein sequence: {header}")
            key = hashlib.sha256(sequence.encode("ascii")).hexdigest()
            accession, _, description = header.partition(" ")
            output.write(f"{key}\t{accession}\t{description.replace(chr(9), ' ')}\n")
            counters["reference_records"] += 1
            if key in seen:
                continue
            seen.add(key)
            counters["unique_reference_sequences"] += 1
            chunk.append((key, sequence, 1, ""))
            if len(chunk) == chunk_size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk
    assert counters["reference_records"] >= len(seen)
    assert counters["unique_reference_sequences"] == len(seen)


def _match_chunk(records: list) -> tuple[list[dict], int]:
    matcher = WorkerState.matcher
    if matcher is None:
        raise RuntimeError("NCBI worker has no prepared matching relation")
    matched = _chunk_matches(records, matcher)
    rows = [
        {
            "sequence_id": key,
            "sequence": sequence,
            "matches": {peptide: sorted(spans) for peptide, spans in sorted(matched[key].items())},
        }
        for key, sequence, _, _ in records
        if key in matched
    ]
    assert len(rows) <= len(records)
    return rows, len(records)


def _scan(reference: Path, directory: Path, workers: int, chunk_size: int) -> dict:
    counters = {"reference_records": 0, "unique_reference_sequences": 0, "matched_sequences": 0}
    matched_peptides = set()
    chunks = iter(_reference_chunks(reference, directory / "reference_accessions.tsv.gz", chunk_size, counters))
    start = monotonic()
    scanned = 0
    context = multiprocessing.get_context("fork")
    with (
        ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor,
        gzip.open(directory / "matches.jsonl.gz", "wt", compresslevel=3) as output,
    ):
        pending = {}
        for _ in range(workers):
            chunk = next(chunks, None)
            if chunk is not None:
                pending[executor.submit(_match_chunk, chunk)] = None
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                del pending[future]
                rows, count = future.result()
                scanned += count
                counters["matched_sequences"] += len(rows)
                for row in rows:
                    output.write(json.dumps(row, separators=(",", ":")) + "\n")
                    matched_peptides.update(row["matches"])
                logger.info(
                    "Scanned {} unique sequences; {} matched sequences; {} peptides; {:.1f} s",
                    scanned,
                    counters["matched_sequences"],
                    len(matched_peptides),
                    monotonic() - start,
                )
                chunk = next(chunks, None)
                if chunk is not None:
                    pending[executor.submit(_match_chunk, chunk)] = None
    assert scanned == counters["unique_reference_sequences"]
    counters["matched_peptides"] = len(matched_peptides)
    counters["scan_seconds"] = monotonic() - start
    return counters


@app.command()
def main(
    plasma_root: Path = Path(
        "/fs/pool/pool-mann-borgwardt/alphanovo/plasma/data/review_fixes_20261020/plasma_snapshot"
    ),
    output_dir: Path = Path("output/ncbi_coverage"),
    workers: int = typer.Option(1, min=1),
    chunk_size: int = typer.Option(10000, min=1),
) -> None:
    """Retain every matched reference span under the existing full peptide relation.

    Parameters
    ----------
    plasma_root : pathlib.Path
        Plasma input and completed UniProt search root.
    output_dir : pathlib.Path
        New output directory for reproducible matches and provenance.
    workers : int
        Concurrent fork workers sharing the prepared matching automata.
    chunk_size : int
        Maximum unique reference sequences submitted to one worker.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / name).exists() for name in ("match_manifest.json", "matches.jsonl.gz")):
        raise FileExistsError(f"Choose a new output directory instead of overwriting matches: {output_dir}")
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "matching.log")
    reference = plasma_root / "references/human_ncbi_protein.fasta"
    report = plasma_root / "results/dia_search/uniprot_contaminants_an/search_LabCohort_Neat_diann/report.parquet"
    inputs = [str(path.resolve()) for path in (reference, report)]
    observations = _observations(report)
    observations.to_csv(output_dir / "observations.tsv", sep="\t", index=False)
    peptides = set(observations.peptide)
    logger.info("Accepted {} peptides in {} donor-peptide pairs", len(peptides), len(observations))
    start = monotonic()
    matcher, canonical = _prepare_workflow("uniprot", peptides, plasma_root, inputs)
    logger.info("Prepared complete matching relation in {:.1f} s", monotonic() - start)
    WorkerState.matcher = matcher
    gc.collect()
    gc.freeze()
    try:
        counters = _scan(reference, output_dir, workers, chunk_size)
    finally:
        WorkerState.matcher = None
        gc.unfreeze()
    outputs = ("observations.tsv", "reference_accessions.tsv.gz", "matches.jsonl.gz")
    manifest = {
        "workflow": "uniprot",
        "project": "LabCohort_Neat",
        "reference_fasta": str(reference.resolve()),
        "observations_path": str((output_dir / "observations.tsv").resolve()),
        "matches_path": str((output_dir / "matches.jsonl.gz").resolve()),
        "reference_accessions_path": str((output_dir / "reference_accessions.tsv.gz").resolve()),
        "inputs": inputs,
        "outputs": list(outputs),
        "summary": {
            **counters,
            "peptides": len(peptides),
            "donor_peptide_pairs": len(observations),
            "canonical_queries": canonical,
        },
        "policy": {
            "population": "Every literal peptide in the UniProt + AlphaNovo extended DIA report after both Q.Value <= 0.01 and Global.Q.Value <= 0.01. No length, provenance or repertoire-support exclusion.",
            "matching": "Canonical sequence_relation preparation and symbolic bag matching: exact, I/L-equivalent, recorded composed mass equivalents, and all bag orders of recorded patterns with a fixed stretch that can seed the search. Complete projected patterns are not expanded again; raw patterns retain their configured mass expansion. Literal peptide keys and all half-open target spans are retained without a bag-permutation cap.",
            "reference": "Complete supplied NCBI FASTA, without header/taxonomy/length filtering. Identical whole sequences searched once, all accession memberships retained.",
            "coordinates": "Zero-based half-open spans on the actual matched NCBI sequence, never reconstructed from query spelling.",
        },
    }
    (output_dir / "match_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("Completed reference matching: {}", counters)


if __name__ == "__main__":
    app()
