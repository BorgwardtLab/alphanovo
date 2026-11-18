"""Find every exact peptide occurrence in the UHGP100 protein FASTA and its absence from the baseline.

Reads the peptides credited only to appended AlphaNovo entries from
``population/peptides.parquet``. Forked worker processes scan fixed-size partitions
of UHGP100 with one shared peptide automaton (see ``fasta_partitions``), keeping
repeated protein records, overlapping matches and their positions. Isoleucine
and leucine match each other.

Presence in the searched baseline (UHGP-90, human and contaminant proteins) is read
from the taxonomy stage, which scans the same three FASTAs for the exact sequence of
every accepted peptide.

Writes the UHGP100 match table, the matched UHGP100 proteins and the peptides
found in UHGP100 but absent from the searched baseline.
"""

from pathlib import Path

import ahocorasick
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.fasta_partitions import (
    PARTITION_BYTES,
    read_fasta_partition,
    scan_partitions,
)

BASELINE_REFERENCES = ("uhgp90", "human", "crap")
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
        if occurrences:
            members.append(f">{header}\n{sequence}\n")
    output = parts / f"{source}_{partition}.parquet"
    pq.write_table(
        pa.Table.from_pylist([dict(zip(HIT_SCHEMA.names, row, strict=True)) for row in rows], schema=HIT_SCHEMA), output
    )
    member_file = parts / f"{source}_{partition}.fasta"
    member_file.write_text("".join(members))
    return {"output": str(output), "members": str(member_file), "records": record + 1}


def _merge(output: Path, parts: list[dict]) -> set[str]:
    tables, offset = [], 0
    for part in parts:
        table = pq.read_table(part["output"], schema=HIT_SCHEMA)
        tables.append(table.set_column(2, "record_index", pc.add(table["record_index"], offset)))
        offset += part["records"]
    hits = pa.concat_tables(tables)
    pq.write_table(hits, output / "uhgp100_hits.parquet", compression="zstd")
    with (output / "members.fasta").open("x") as destination:
        for part in parts:
            destination.write(Path(part["members"]).read_text())
    return set(pc.unique(hits["norm"]).to_pylist())


def baseline_peptides(taxonomy: Path, norms: list[str]) -> set[str]:
    """Return the peptides whose exact sequence the taxonomy stage found in the searched baseline.

    Parameters
    ----------
    taxonomy : Path
        Taxonomy directory with ``queries.parquet`` and the ``scan/<reference>/`` match files.
    norms : list of str
        I/L-normalized peptides, each of which must have an exact sequence query.

    Returns
    -------
    set of str
        Peptides found in UHGP-90, human or contaminant proteins.
    """
    queries = pd.read_parquet(taxonomy / "queries.parquet")
    exact = queries.loc[queries["kind"].eq("sequence") & queries["value"].isin(norms)]
    missing = set(norms) - set(exact["value"])
    if missing:
        raise ValueError(f"{len(missing)} peptides have no exact taxonomy query, for example {sorted(missing)[0]}")
    paths = [
        path for reference in BASELINE_REFERENCES for path in sorted((taxonomy / "scan" / reference).glob("*.parquet"))
    ]
    found = pd.concat([pd.read_parquet(path, columns=["query_id"]) for path in paths], ignore_index=True)
    return set(exact.loc[exact["query_id"].isin(found["query_id"]), "value"])


def run(*, root: Path, taxonomy: Path, uhgp100: Path, workers: int, partition_bytes: int = PARTITION_BYTES) -> None:
    """Find the accepted appended-entry peptides in UHGP100 and flag those absent from the baseline.

    Parameters
    ----------
    root : Path
        Analysis directory containing ``population/peptides.parquet``.
    taxonomy : Path
        Taxonomy directory, see :func:`baseline_peptides`.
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
    logger.info("Scanning {} accepted appended peptides against UHGP100", len(norms))
    automaton = ahocorasick.Automaton(ahocorasick.STORE_INTS)
    for position, norm in enumerate(norms):
        automaton.add_word(norm, position)
    if norms:
        automaton.make_automaton()
    results = scan_partitions(
        {"uhgp100": uhgp100},
        lambda task: _scan_partition(task, partition_bytes, output / "parts", norms, automaton),
        workers,
        partition_bytes,
    )
    candidates["exact_baseline_present"] = candidates.norm.isin(baseline_peptides(taxonomy, norms))
    candidates["exact_uhgp100_supported"] = candidates.norm.isin(_merge(output, results["uhgp100"]))
    candidates["eligible"] = candidates.exact_uhgp100_supported & ~candidates.exact_baseline_present
    candidates.to_parquet(output / "peptides.parquet", index=False)
    candidates.loc[candidates.eligible].to_parquet(output / "eligible.parquet", index=False)
    logger.info("Exact mapping: {} eligible distinct peptides", int(candidates.eligible.sum()))
