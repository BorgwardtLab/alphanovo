"""Retrieve complete predicted-order queries and filter their partial alignments.

Native retrieval uses the selected permissive search settings. Acceptance requires
ungapped 95% I/L-equivalent identity across alignment columns and 90% coverage of
the complete original prediction, without an additional E-value gate. These
sequence matches do not establish unique biological origin or mapping FDR.
"""

import csv
import gzip
import math
from dataclasses import dataclass
from pathlib import Path

FIELDS = [
    "query",
    "target",
    "nident",
    "alnlen",
    "qlen",
    "tlen",
    "qstart",
    "qend",
    "tstart",
    "tend",
    "evalue",
    "bits",
    "qaln",
    "taln",
    "theader",
]


@dataclass(frozen=True)
class PreparedTarget:
    """An explicitly configured full native target database."""

    database: Path
    mmseqs: Path


def acceptance_policy() -> dict:
    """Describe the selected alignment acceptance policy.

    Returns
    -------
    dict
        Thresholds, counting units and limits recorded with each completed search.
    """
    return {
        "name": "identity95_cov90",
        "identity_percent_min": 95,
        "query_coverage_percent_min": 90,
        "ungapped": True,
        "il_equivalent": True,
        "identity_denominator": "alignment_columns",
        "coverage_denominator": "complete_original_prediction_length",
        "additional_evalue_filter": None,
        "retrieval_evalue_max": 10000,
        "calibrated_mapping_fdr": False,
        "unique_origin_claim": False,
    }


def search_parameters(threads: int, memory: str) -> list[str]:
    """Build the MMseqs retrieval arguments for the plasma search.

    Parameters
    ----------
    threads : int
        Native search threads.
    memory : str
        Memory limit per split.

    Returns
    -------
    list[str]
        Arguments to MMseqs easy-search.
    """
    return [
        "--threads",
        str(threads),
        "--split-memory-limit",
        memory,
        "-s",
        "7",
        "-e",
        "10000",
        "--min-seq-id",
        "0",
        "-c",
        "0",
        "--cov-mode",
        "0",
        "--max-seqs",
        "300",
        "-a",
        "1",
        "--format-mode",
        "0",
        "--format-output",
        ",".join(FIELDS),
        "--db-load-mode",
        "2",
    ]


def write_accepted_hits(raw: Path, accepted_hits: Path, sequences: dict[str, str]) -> None:
    """Write accepted alignments with their query and target coordinates.

    Parameters
    ----------
    raw : Path
        Headerless alignment rows from MMseqs easy-search.
    accepted_hits : Path
        Destination for the compressed table of passing hits.
    sequences : dict[str, str]
        Complete predicted query sequences by identifier.
    """
    with raw.open() as source, gzip.open(accepted_hits, "wt", compresslevel=1) as accepted_file:
        writer = csv.DictWriter(
            accepted_file, fieldnames=[*FIELDS, "identity", "query_coverage"], delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for values in csv.reader(source, delimiter="\t"):
            row = dict(zip(FIELDS, values, strict=True))
            identity, coverage, keep = _accept(row, sequences)
            if keep:
                writer.writerow(row | {"identity": identity, "query_coverage": coverage})


def _accept(row: dict[str, str], sequences: dict[str, str]) -> tuple[float, float, bool]:
    alnlen, qlen, qstart, qend = (int(row[key]) for key in ("alnlen", "qlen", "qstart", "qend"))
    evalue = float(row["evalue"])
    if (
        row["query"] not in sequences
        or qlen != len(sequences[row["query"]])
        or alnlen <= 0
        or not 1 <= qstart <= qend <= qlen
        or not math.isfinite(evalue)
        or evalue < 0
    ):
        raise ValueError(f"Invalid alignment coordinates or scores: {row}")
    query, target = (row[key].replace("L", "I") for key in ("qaln", "taln"))
    original = sequences[row["query"]].replace("L", "I")
    if (
        len(query) != alnlen
        or len(target) != alnlen
        or query.replace("-", "") != original[qstart - 1 : qend]
        or len(target.replace("-", "")) != int(row["tend"]) - int(row["tstart"]) + 1
    ):
        raise ValueError(f"Alignment strings disagree with coordinates: {row}")
    identical = sum(left == right and left != "-" for left, right in zip(query, target, strict=True))
    covered = qend - qstart + 1
    ungapped = "-" not in query and "-" not in target
    keep = ungapped and identical * 100 >= 95 * alnlen and covered * 10 >= 9 * qlen
    return identical / alnlen, covered / qlen, keep
