"""Find every exact peptide occurrence in the baseline and UHGP100 protein FASTAs.

Reads the peptides credited only to appended AlphaNovo entries from
``population/peptides.parquet``. Forked worker processes scan fixed-size partitions
of both FASTAs with one shared peptide automaton (see ``fasta_partitions``), keeping
repeated protein records, overlapping matches and their positions. Isoleucine
and leucine match each other.

Writes one match table per FASTA, the matched UHGP100 proteins and the peptides
found in UHGP100 but absent from the searched baseline.
"""

from pathlib import Path

import ahocorasick
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from loguru import logger

from alphanovo.utils.fasta_mapping import scan_protein_slices
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.fasta_partitions import (
    PARTITION_BYTES,
    partition_count,
    read_fasta_partition,
)

SOURCES = ("baseline", "uhgp100")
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


def _scan_partition(
    task: tuple[str, Path, int], partition_bytes: int, parts: Path, norms: list[str], automaton: ahocorasick.Automaton
) -> dict:
    source, fasta, partition = task
    rows, members = [], []
    record = -1
    for record, (header, sequence) in enumerate(read_fasta_partition(fasta, partition, partition_bytes)):
        occurrences = list(automaton.iter(normalize_peptide_sequence(sequence))) if norms else []
        for last, position in occurrences:
            norm = norms[position]
            start, end = last + 1 - len(norm), last + 1
            rows.append((norm, header.split()[0], record, start, end, sequence[start:end], source))
        if occurrences and source == "uhgp100":
            members.append(f">{header}\n{sequence}\n")
    output = parts / f"{source}_{partition}.parquet"
    pq.write_table(
        pa.Table.from_pylist([dict(zip(HIT_SCHEMA.names, row, strict=True)) for row in rows], schema=HIT_SCHEMA), output
    )
    member_file = parts / f"{source}_{partition}.fasta"
    member_file.write_text("".join(members))
    return {"output": str(output), "members": str(member_file), "records": record + 1}


def _merge(source: str, output: Path, parts: list[dict]) -> set[str]:
    tables, offset = [], 0
    for part in parts:
        table = pq.read_table(part["output"], schema=HIT_SCHEMA)
        tables.append(table.set_column(2, "record_index", pc.add(table["record_index"], offset)))
        offset += part["records"]
    hits = pa.concat_tables(tables)
    pq.write_table(hits, output / f"{source}_hits.parquet", compression="zstd")
    if source == "uhgp100":
        with (output / "members.fasta").open("x") as destination:
            for part in parts:
                destination.write(Path(part["members"]).read_text())
    return set(pc.unique(hits["norm"]).to_pylist())


def run(*, root: Path, baseline: Path, uhgp100: Path, workers: int, partition_bytes: int = PARTITION_BYTES) -> None:
    """Find the accepted appended-entry peptides in both protein FASTAs.

    Parameters
    ----------
    root : Path
        Analysis directory containing ``population/peptides.parquet``.
    baseline : Path
        Protein FASTA of the reference-only database search.
    uhgp100 : Path
        UHGP-100 FASTA.
    workers : int
        Processes scanning FASTA partitions with one shared peptide automaton.
    partition_bytes : int
        FASTA bytes per partition.
    """
    population = pd.read_parquet(root / "population/peptides.parquet")
    candidates = population.loc[population.accepted_an_plus & population.appended_assignment].copy()
    norms = sorted(candidates.norm.unique())
    output = root / "mapping"
    (output / "parts").mkdir(parents=True)
    logger.info("Scanning {} accepted appended peptides against the baseline and UHGP100", len(norms))
    automaton = ahocorasick.Automaton(ahocorasick.STORE_INTS)
    for position, norm in enumerate(norms):
        automaton.add_word(norm, position)
    if norms:
        automaton.make_automaton()
    tasks = [
        (source, fasta, partition)
        for source, fasta in zip(SOURCES, (baseline, uhgp100), strict=True)
        for partition in range(partition_count(fasta, partition_bytes))
    ]

    def scan_tasks(selected: list[tuple[str, Path, int]]) -> list[dict]:
        return [_scan_partition(task, partition_bytes, output / "parts", norms, automaton) for task in selected]

    results = [result for part in scan_protein_slices(scan_tasks, tasks, workers) for result in part]
    found = {
        source: _merge(
            source, output, [result for (name, _, _), result in zip(tasks, results, strict=True) if name == source]
        )
        for source in SOURCES
    }
    candidates["exact_baseline_present"] = candidates.norm.isin(found["baseline"])
    candidates["exact_uhgp100_supported"] = candidates.norm.isin(found["uhgp100"])
    candidates["eligible"] = candidates.exact_uhgp100_supported & ~candidates.exact_baseline_present
    candidates.to_parquet(output / "peptides.parquet", index=False)
    candidates.loc[candidates.eligible].to_parquet(output / "eligible.parquet", index=False)
    logger.info("Exact mapping: {} eligible distinct peptides", int(candidates.eligible.sum()))
