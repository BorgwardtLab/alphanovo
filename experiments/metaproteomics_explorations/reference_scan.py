"""Find the reference proteins that contain each prepared peptide query.

A query is either an I/L-normalized sequence (a peptide, one of its
mass-equivalent alternatives or a carbamidomethylated-cysteine alternative) or
a residue-bag pattern whose bracketed residues may occur in any order. Each
reference FASTA is cut into byte partitions (see ``fasta_partitions``), and
forked worker processes that share one sequence automaton and the parsed bag
patterns write the queries found in each partition. UniRef100 matches also
keep the cluster TaxID and whether the cluster representative is a human
protein.
"""

from pathlib import Path

import ahocorasick
import pandas as pd

from alphanovo.utils.anchor_bag_matcher import (
    _collect_seed_anchors,
    build_flat_proteome,
    find_anchor_positions,
    match_pattern,
    parse_pattern,
)
from alphanovo.utils.fasta_mapping import scan_protein_slices
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.fasta_partitions import partition_count, read_fasta_partition
from experiments.metaproteomics_explorations.ncbi_taxonomy import uniref_taxonomy_id

REFERENCES = ("uniref100", "uhgp90", "human", "crap")
HUMAN_REPRESENTATIVE = r"(?:^| )RepID=[^ ]+_HUMAN(?: |$)"


def _scan_partition(
    task: tuple[str, Path, int],
    output: Path,
    automaton: ahocorasick.Automaton,
    bags: tuple[list[tuple[int, list]], list[str], int],
) -> str:
    reference, fasta, partition = task
    patterns, seeds, pattern_length_max = bags
    headers, proteins = [], {}
    for header, sequence in read_fasta_partition(fasta, partition):
        proteins[len(headers)] = normalize_peptide_sequence(sequence)
        headers.append(header)
    rows = [
        (query_id, record)
        for record, sequence in proteins.items()
        for query_id in {query_id for _, query_id in automaton.iter(sequence)}
    ]
    flat = build_flat_proteome(proteins, str, pad=pattern_length_max)
    positions = find_anchor_positions(seeds, flat)
    rows.extend(
        (query_id, record)
        for query_id, elements in patterns
        for record in {match.protein_id for match in match_pattern(elements, positions, flat)}
    )
    hits = pd.DataFrame(rows, columns=["query_id", "record"], dtype="int64")
    if reference == "uniref100":
        records = pd.DataFrame({"header": headers}).iloc[hits["record"].unique()]
        records["taxid"] = records["header"].map(uniref_taxonomy_id).astype("int64")
        records["human_representative"] = records["header"].str.contains(HUMAN_REPRESENTATIVE)
        hits = hits.join(records[["taxid", "human_representative"]], on="record")
    path = output / reference / f"{partition:06d}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    hits.drop(columns="record").drop_duplicates().to_parquet(path, index=False)
    return str(path)


def scan(queries: Path, references: dict[str, str], output: Path, workers: int) -> dict:
    """Search every searchable query against every partition of each reference.

    Parameters
    ----------
    queries : Path
        Prepared query Parquet file.
    references : dict of str to str
        Uncompressed FASTA path per name in ``REFERENCES``.
    output : Path
        Directory receiving ``<reference>/<partition>.parquet`` with ``query_id``,
        and for UniRef100 also ``taxid`` and ``human_representative``, one row
        per distinct combination.
    workers : int
        Worker processes.

    Returns
    -------
    dict
        Match-file paths per reference.
    """
    searchable = pd.read_parquet(queries)
    searchable = searchable.loc[searchable["searchable"]]
    sequences, bags = (searchable.loc[searchable["kind"].eq(kind)] for kind in ("sequence", "bag"))
    automaton = ahocorasick.Automaton(ahocorasick.STORE_INTS)
    for query_id, value in zip(sequences["query_id"].tolist(), sequences["value"].tolist(), strict=True):
        automaton.add_word(value, query_id)
    automaton.make_automaton()
    parsed = {value: parse_pattern(value, str) for value in bags["value"].tolist()}
    bag_patterns = (
        list(zip(bags["query_id"].tolist(), parsed.values(), strict=True)),
        sorted(_collect_seed_anchors(list(parsed.items()))),
        max(map(len, parsed), default=0),
    )
    tasks = [
        (name, Path(references[name]), partition)
        for name in REFERENCES
        for partition in range(partition_count(Path(references[name])))
    ]

    def scan_tasks(selected: list[tuple[str, Path, int]]) -> list[str]:
        return [_scan_partition(task, Path(output), automaton, bag_patterns) for task in selected]

    paths = [path for part in scan_protein_slices(scan_tasks, tasks, workers) for path in part]
    return {
        name: [path for (reference, _, _), path in zip(tasks, paths, strict=True) if reference == name]
        for name in REFERENCES
    }
