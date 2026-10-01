"""Complete streaming exact mapping for the accepted appended-peptide population."""

import hashlib
import json
import os
import resource
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ahocorasick
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.isobaric_taxonomy import _read_fasta_partition

app = typer.Typer(no_args_is_help=True)
HIT_SCHEMA = pa.schema(
    [
        ("norm", pa.string()),
        ("protein_id", pa.string()),
        ("record_index", pa.int64()),
        ("start0", pa.int64()),
        ("end0", pa.int64()),
        ("matched_sequence", pa.string()),
        ("source", pa.string()),
    ]
)


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _identity(path: Path | str) -> dict:
    path = Path(path).resolve(strict=True)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Input changed while hashing: {path}")
    return {"path": str(path), "size": after.st_size, "mtime_ns": after.st_mtime_ns, "sha256": digest.hexdigest()}


def _automaton(norms: Iterable[str]) -> ahocorasick.Automaton:
    automaton = ahocorasick.Automaton()
    for norm in norms:
        if not norm or normalize_peptide_sequence(norm) != norm:
            raise ValueError("Queries must be nonempty package-normalized sequences")
        automaton.add_word(norm, norm)
    if norms:
        automaton.make_automaton()
    return automaton


def _occurrences(automaton: ahocorasick.Automaton, sequence: str) -> Iterator[tuple]:
    if not len(automaton):
        return
    for end, norm in automaton.iter(normalize_peptide_sequence(sequence)):
        yield norm, end + 1 - len(norm), end + 1


def _scan_part(arguments: tuple[dict, list[str], str, Path, int, int]) -> dict:
    reference, norms, source, directory, partition, partitions = arguments
    started = time.monotonic()
    directory = Path(directory)
    automaton = _automaton(norms)
    rows = []
    records = hits = residues = 0
    output = directory / f"{source}_{partition}.parquet"
    member_file = directory / f"members_{partition}.fasta" if source == "uhgp100" else None
    member_handle = member_file.open("x") if member_file else None
    try:
        with pq.ParquetWriter(output, HIT_SCHEMA, compression="zstd") as writer:
            for header, sequence in _read_fasta_partition(Path(reference), partition, partitions):
                protein_id = header.split()[0]
                matched = False
                for norm, start, end in _occurrences(automaton, sequence):
                    rows.append(
                        {
                            "norm": norm,
                            "protein_id": protein_id,
                            "record_index": records,
                            "start0": start,
                            "end0": end,
                            "matched_sequence": sequence[start:end],
                            "source": source,
                        }
                    )
                    hits += 1
                    matched = True
                    if len(rows) >= 32768:
                        writer.write_table(pa.Table.from_pylist(rows, schema=HIT_SCHEMA))
                        rows.clear()
                if matched and member_handle:
                    member_handle.write(f">{header}\n{sequence}\n")
                records += 1
                residues += len(sequence)
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=HIT_SCHEMA))
    finally:
        if member_handle:
            member_handle.close()
    return {
        "partition": partition,
        "records": records,
        "residues": residues,
        "hits": hits,
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "output": str(output),
        "members": str(member_file) if member_file else None,
    }


def _scan(identity: dict, norms: list[str], source: str, output: Path, workers: int) -> tuple[set[str], dict]:
    reference = Path(identity["path"])
    args = [(str(reference), norms, source, str(output / "parts"), index, workers) for index in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_scan_part, args))
    prefix = 0
    found = set()
    with pq.ParquetWriter(output / f"{source}_hits.parquet", HIT_SCHEMA, compression="zstd") as writer:
        for part in parts:
            for batch in pq.ParquetFile(part["output"]).iter_batches():
                table = pa.Table.from_batches([batch])
                indices = pa.array([value + prefix for value in table["record_index"].to_pylist()], type=pa.int64())
                table = table.set_column(2, "record_index", indices)
                found.update(table["norm"].to_pylist())
                writer.write_table(table)
            prefix += part["records"]
    if source == "uhgp100":
        with (output / "members.fasta").open("xb") as destination:
            for part in parts:
                with Path(part["members"]).open("rb") as source_handle:
                    for block in iter(lambda: source_handle.read(8 * 1024 * 1024), b""):
                        destination.write(block)
    current = Path(identity["path"]).stat()
    if (current.st_size, current.st_mtime_ns) != (identity["size"], identity["mtime_ns"]):
        raise ValueError("Reference changed during exact scan")
    return found, {
        "reference": identity,
        "queries": len(norms),
        "records": prefix,
        "hits": sum(part["hits"] for part in parts),
        "parts": parts,
        "complete": True,
    }


@app.command()
def validate(output: Path = typer.Option(...), reference: Path = typer.Option(...)) -> None:
    """Compare streaming witnesses with package matching and exhaustive coordinates.

    Parameters
    ----------
    output : Path
        Fresh validation artifact directory.
    reference : Path
        Real reference used for a bounded throughput and memory probe.
    """
    output.mkdir(parents=True, exist_ok=False)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "validation.log")
    proteins = {"first": "MILLILAAAAAAAK", "second": "AAAKAAAK", "third": "PEPTIDE", "fourth": "LIL"}
    norms = sorted(
        {normalize_peptide_sequence(value) for value in ["LIL", "AAA", "AAAK", "PEPTIDE", "NOHIT", "MILLILAAAAAAAK"]}
    )
    automaton = _automaton(norms)
    actual = {
        (norm, protein, start, end)
        for protein, sequence in proteins.items()
        for norm, start, end in _occurrences(automaton, sequence)
    }
    expected = {
        (norm, protein, start, start + len(norm))
        for protein, sequence in proteins.items()
        for norm in norms
        for start in range(len(sequence) - len(norm) + 1)
        if normalize_peptide_sequence(sequence[start : start + len(norm)]) == norm
    }
    absent, package, _ = peptide_search(norms, proteins, normalizer=normalize_peptide_sequence)
    assert actual == expected
    assert {(norm, protein) for norm, protein, _, _ in actual} == {
        (norm, protein) for norm, members in package.items() for protein in members
    }
    assert absent == set(norms) - {row[0] for row in actual}
    fixture = output / "boundary.fasta"
    fixture.write_text(
        "".join(
            f">{protein} descriptive header\n{sequence[:3]}\n{sequence[3:]}\n" for protein, sequence in proteins.items()
        )
    )
    sharding_cases = 0
    for partitions in (1, 2, 3, 7, 32):
        rows = [row for index in range(partitions) for row in _read_fasta_partition(fixture, index, partitions)]
        assert len(rows) == len(proteins)
        observed = {
            (norm, header.split()[0], start, end)
            for header, sequence in rows
            for norm, start, end in _occurrences(_automaton(list(reversed(norms))), sequence)
        }
        assert observed == expected
        sharding_cases += 1
    started = time.monotonic()
    sample = {}
    for header, sequence in _read_fasta_partition(reference, 0, 1):
        sample[header.split()[0]] = sequence
        if len(sample) == 10000:
            break
    real_norms = sorted({normalize_peptide_sequence(seq[:10]) for seq in sample.values() if len(seq) >= 10})
    real_automaton = _automaton(real_norms)
    _, package, _ = peptide_search(real_norms, sample, normalizer=normalize_peptide_sequence)
    observed = {
        (norm, protein) for protein, sequence in sample.items() for norm, _, _ in _occurrences(real_automaton, sequence)
    }
    assert observed == {(norm, protein) for norm, members in package.items() for protein in members}
    _json(
        output / "COMPLETE.json",
        {
            "complete": True,
            "package_comparison": "peptide_search + normalize_peptide_sequence",
            "synthetic_coordinate_witnesses": len(expected),
            "sharding_cases": sharding_cases,
            "real_records": len(sample),
            "real_witness_pairs": len(observed),
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "streaming_reason": "Package API materializes the full reference dictionary; streaming retains only query automata and bounded witness batches.",
            "coordinate_convention": "zero-based half-open; overlapping occurrences retained",
            "duplicate_policy": "all physical records retained; global record_index is FASTA order, invariant to partition count",
            "normalization": "current package normalize_peptide_sequence on queries and references",
        },
    )
    logger.info("Exact mapping package and exhaustive-coordinate comparisons passed")


@app.command()
def run(
    root: Path = typer.Option(...),
    baseline: Path = typer.Option(...),
    uhgp100: Path = typer.Option(...),
    workers: int = typer.Option(8, min=1),
) -> None:
    """Map all accepted appended AN+ peptides against both complete references.

    Parameters
    ----------
    root : Path
        Analysis run containing the completed accepted population and validation.
    baseline : Path
        Exact target baseline used in the paired searches, including all sources.
    uhgp100 : Path
        Release-bound UHGP-100 FASTA.
    workers : int
        Independent byte partitions; each complete protein belongs to one worker.
    """
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Full reference scans require a SLURM allocation")
    if workers > len(os.sched_getaffinity(0)):
        raise ValueError("Workers exceed the CPU allocation")
    proof = json.loads((root / "mapping_validation/COMPLETE.json").read_text())
    if proof["complete"] is not True:
        raise ValueError("Exact matcher validation is incomplete")
    population_complete = json.loads((root / "population/COMPLETE.json").read_text())
    if population_complete["complete"] is not True:
        raise ValueError("Accepted population has not completed")
    input_path = root / "population/INPUTS.json"
    input_identity = _identity(input_path)
    if input_identity["sha256"] != population_complete["inputs"]["sha256"]:
        raise ValueError("Population inputs differ from their completed record")
    inputs = json.loads(input_path.read_text())
    baseline_identity = _identity(baseline)
    if baseline_identity["sha256"] != inputs["references"]["baseline"]["sha256"]:
        raise ValueError("Exact baseline differs from the frozen searched target baseline")
    population_record = _identity(root / "population/peptides.parquet")
    if population_record["sha256"] != population_complete["outputs"]["peptides.parquet"]["sha256"]:
        raise ValueError("Accepted peptides differ from their completed population")
    population = pd.read_parquet(population_record["path"])
    candidates = population.loc[population.accepted_an_plus & population.appended_assignment].copy()
    norms = sorted(candidates.norm.unique())
    output = root / "mapping"
    output.mkdir(exist_ok=False)
    (output / "parts").mkdir()
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "mapping.log")
    logger.info("Scanning {} accepted appended peptides against entire baseline and UHGP100", len(norms))
    started = time.monotonic()
    baseline_found, baseline_record = _scan(baseline_identity, norms, "baseline", output, workers)
    logger.info("Baseline scan complete: {} peptides present", len(baseline_found))
    supported, uhgp_record = _scan(_identity(uhgp100), norms, "uhgp100", output, workers)
    candidates["exact_baseline_present"] = candidates.norm.isin(baseline_found)
    candidates["exact_uhgp100_supported"] = candidates.norm.isin(supported)
    candidates["exact_mapping_state"] = "complete"
    candidates["eligible"] = candidates.exact_uhgp100_supported & ~candidates.exact_baseline_present
    candidates.to_parquet(output / "peptides.parquet", index=False)
    candidates.loc[candidates.eligible].to_parquet(output / "eligible.parquet", index=False)
    _json(
        output / "COMPLETE.json",
        {
            "complete": True,
            "population": population_record,
            "population_inputs": input_identity,
            "searched_baseline_bound": True,
            "query_domain": "accepted_an_plus AND appended_assignment; no exact claims outside this population",
            "queries": len(norms),
            "baseline_present": len(baseline_found),
            "uhgp100_supported": len(supported),
            "eligible": int(candidates.eligible.sum()),
            "baseline": baseline_record,
            "uhgp100": uhgp_record,
            "elapsed_seconds": time.monotonic() - started,
            "workers": workers,
            "prior_mapping_reuse": "Legacy UHGP100 scan is observation-constrained and older-population; neither constrained negatives nor non-exhaustive header attribution certify complete exact occurrence coverage. Fresh uncapped exact pass required.",
            "outputs": [
                _identity(output / name)
                for name in (
                    "baseline_hits.parquet",
                    "uhgp100_hits.parquet",
                    "members.fasta",
                    "peptides.parquet",
                    "eligible.parquet",
                )
            ],
        },
    )
    logger.info("Complete exact mapping: {} eligible distinct peptides", int(candidates.eligible.sum()))


if __name__ == "__main__":
    app()
