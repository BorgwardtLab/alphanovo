"""Search complete predicted peptides against the combined NCBI and UniRef90 database.

Filter ungapped alignments by I/L-equivalent identity across alignment columns
and coverage of the full prediction. Retain each accepted alignment and map
its query back to all supported peptides. Matches can have several origins.
"""

import csv
import gzip
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from loguru import logger

from alphanovo.utils.io import write_tsv_atomic
from experiments.plasma.provenance.ncbi_antibody_annotations import classify_annotation
from experiments.plasma.provenance.predicted_query_plan import prepare_predicted_query_plan
from experiments.plasma.provenance.provenance_common import read_mapping_evidence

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


@contextmanager
def _stage_target(database: Path, scratch_root: Path | None) -> Iterator[Path]:
    """Use the configured database or copy its files to task-local scratch."""
    if scratch_root is None:
        yield database
        return
    if not database.is_file():
        raise FileNotFoundError(database)
    members = sorted(database.parent.glob(f"{database.name}*"))
    total_bytes = sum(path.stat().st_size for path in members)
    scratch_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(scratch_root).free
    if free_bytes < total_bytes:
        raise OSError(f"MMseqs target requires {total_bytes:,} scratch bytes; {free_bytes:,} are free")
    directory = Path(tempfile.mkdtemp(prefix="plasma-mmseqs-target-", dir=scratch_root))
    logger.info("Staging {} target files ({:,} bytes) from {} to {}", len(members), total_bytes, database, directory)
    try:
        for source in members:
            shutil.copyfile(source, directory / source.name)
        yield directory / database.name
    except BaseException:
        logger.exception("Failed MMseqs target stage or search; scratch retained at {}", directory)
        raise
    else:
        shutil.rmtree(directory)
        logger.info("Removed completed MMseqs target scratch {}", directory)


def _search_parameters(config: dict) -> list[str]:
    return [
        "--threads",
        str(config["threads"]),
        "--split-memory-limit",
        config["memory_limit"],
        "-s",
        "7",
        "-e",
        str(config["mmseqs_acceptance"]["retrieval_evalue_max"]),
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


def search(query_fasta: Path, accepted_hits: Path, config: dict) -> None:
    """Retrieve alignments from the configured database and write accepted hits atomically.

    Parameters
    ----------
    query_fasta : Path
        Complete predicted peptide sequences.
    accepted_hits : Path
        Destination gzip-compressed TSV.
    config : dict
        Resolved provenance settings for retrieval, filtering and local scratch.
    """
    database = Path(config["mmseqs_database"])
    scratch = config["mmseqs_target_scratch_dir"]
    with tempfile.TemporaryDirectory(prefix="mmseqs-", dir=config["scratch_dir"]) as temporary:
        work = Path(temporary)
        raw = work / "raw.tsv"
        with (
            _stage_target(database, Path(scratch) if scratch else None) as local,
            (accepted_hits.parent / "mmseqs.log").open("w") as log,
        ):
            command = [
                str(config["mmseqs"]),
                "easy-search",
                str(query_fasta),
                str(local),
                str(raw),
                str(work / "tmp"),
                *_search_parameters(config),
            ]
            logger.info("Searching {} against {}", query_fasta, database)
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)  # noqa: S603
        with tempfile.TemporaryDirectory(dir=accepted_hits.parent) as staging:
            staged = Path(staging) / accepted_hits.name
            _write_accepted_hits(raw, staged, config["mmseqs_acceptance"])
            staged.replace(accepted_hits)


def _write_accepted_hits(raw: Path, accepted_hits: Path, policy: dict) -> None:
    with raw.open() as source, gzip.open(accepted_hits, "wt", compresslevel=1) as accepted_file:
        writer = csv.DictWriter(
            accepted_file, fieldnames=[*FIELDS, "identity", "query_coverage"], delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for values in csv.reader(source, delimiter="\t"):
            row = dict(zip(FIELDS, values, strict=True))
            identity, coverage, keep = _accept(
                row, policy["identity_percent_min"], policy["query_coverage_percent_min"]
            )
            if keep:
                writer.writerow(row | {"identity": identity, "query_coverage": coverage})


def _accept(
    row: dict[str, str], identity_percent_min: float, query_coverage_percent_min: float
) -> tuple[float, float, bool]:
    query, target = (row[key].replace("L", "I") for key in ("qaln", "taln"))
    alnlen, qlen, qstart, qend = (int(row[key]) for key in ("alnlen", "qlen", "qstart", "qend"))
    identical = sum(left == right and left != "-" for left, right in zip(query, target, strict=True))
    covered = qend - qstart + 1
    ungapped = "-" not in query and "-" not in target
    keep = (
        ungapped
        and identical * 100 >= identity_percent_min * alnlen
        and covered * 100 >= query_coverage_percent_min * qlen
    )
    return identical / alnlen, covered / qlen, keep


def assign(directory: Path, peptides: set[str], evidence_path: Path, config: dict) -> dict[str, str]:
    """Assign residual peptides using native or archived partial alignments."""
    if not peptides:
        return {}
    evidence = read_mapping_evidence(evidence_path, tuple(sorted(peptides)))
    plan = prepare_predicted_query_plan(directory / "queries", evidence)
    logger.info(
        "Predicted-order MMseqs plan: {} residual peptides, {} eligible peptides, {} complete queries",
        len(peptides),
        plan["eligible_peptide_count"],
        plan["query_count"],
    )
    state = (defaultdict(set), defaultdict(set), set())
    if plan["query_count"]:
        accepted = directory / "accepted_hits.tsv.gz"
        if config["mmseqs_accepted_hits"] is None:
            search(directory / "queries/queries.fasta", accepted, config)
        else:
            accepted.symlink_to(Path(config["mmseqs_accepted_hits"]).resolve())
        mapping = {key: set(value["peptides"]) for key, value in plan["query_map"].items()}
        _accumulate_mmseqs_memberships(accepted, mapping, state)
    return _write_mmseqs_memberships(directory, state)


def _accumulate_mmseqs_memberships(accepted: Path, mapping: dict[str, set[str]], state: tuple) -> None:
    sources, taxids, ig_peptides = state
    with gzip.open(accepted, "rt") as handle:
        for hit in csv.DictReader(handle, delimiter="\t"):
            prefix = hit["theader"].split("|", 1)[0]
            if prefix not in {"ncbi", "uniref90"}:
                raise ValueError(f"Unexpected combined reference source: {hit['theader']}")
            for peptide in mapping[hit["query"]]:
                sources[peptide].add(prefix)
                if prefix == "ncbi" and classify_annotation(hit["theader"].partition(" ")[2])[0]:
                    ig_peptides.add(peptide)
                taxids[peptide].update(re.findall(r"\bTaxID=(\d+)(?:\s|$)", hit["theader"]))


def _write_mmseqs_memberships(directory: Path, state: tuple) -> dict[str, str]:
    sources, taxids, ig_peptides = state
    categories, rows = {}, []
    for peptide, matched_sources in sorted(sources.items()):
        category = "uniref90"
        if "ncbi" in matched_sources:
            category = "ncbi_partial_ig" if peptide in ig_peptides else "ncbi_partial_other"
        categories[peptide] = category
        rows.append(
            {
                "peptide": peptide,
                "provenance": category,
                "sources": ";".join(sorted(matched_sources)),
                "ncbi_any_ig": peptide in ig_peptides,
                "uniref_taxids": ";".join(sorted(taxids[peptide])),
            }
        )
    write_tsv_atomic(
        pd.DataFrame(rows, columns=["peptide", "provenance", "sources", "ncbi_any_ig", "uniref_taxids"]),
        directory / "memberships.tsv",
    )
    return categories
