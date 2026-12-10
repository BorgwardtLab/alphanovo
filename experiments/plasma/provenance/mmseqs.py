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
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from loguru import logger

from alphanovo.utils.io import atomic_output_path, write_tsv_atomic
from experiments.plasma.provenance.ncbi_antibody_annotations import is_antibody_annotation
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence, read_mapping_evidence, sequence_id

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
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="plasma-mmseqs-target-", dir=scratch_root) as directory:
        logger.info("Staging {} target files from {} to {}", len(members), database, directory)
        for source in members:
            shutil.copyfile(source, Path(directory) / source.name)
        yield Path(directory) / database.name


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
        with atomic_output_path(accepted_hits) as staged:
            _write_accepted_hits(raw, staged, config["mmseqs_acceptance"])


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


def _replay_accepted_hits(archive: Path, accepted_hits: Path, query_ids: Collection[str]) -> None:
    """Copy the archived accepted hits of the current queries.

    An archived search can hold queries whose peptides an earlier cascade stage now assigns.
    MMseqs2 aligns each query on its own, so the kept hits equal a new search of the current
    queries if the archive searched all of them.
    """
    queries_skipped = set()
    with (
        gzip.open(archive, "rt") as source,
        atomic_output_path(accepted_hits) as staged,
        gzip.open(staged, "wt", compresslevel=1) as target,
    ):
        reader = csv.DictReader(source, delimiter="\t")
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for hit in reader:
            if hit["query"] in query_ids:
                writer.writerow(hit)
            else:
                queries_skipped.add(hit["query"])
    logger.info("Replayed accepted hits from {}; skipped {} queries outside this stage", archive, len(queries_skipped))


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


def write_queries(directory: Path, evidence: Mapping[str, PeptideMappingEvidence]) -> dict[str, set[str]]:
    """Write each distinct original prediction once as a query and map its ID to its peptides.

    Queries keep the complete predicted residue order, including bag positions, with I/L
    normalization only; identical predictions share one query and no mass variants are
    generated. A peptide without an original prediction gets no query and stays available
    to framework inference.

    Parameters
    ----------
    directory : Path
        New query output directory for ``queries.fasta`` and ``query_map.tsv``.
    evidence : Mapping[str, PeptideMappingEvidence]
        Canonical evidence restricted to the current residual peptide population.

    Returns
    -------
    dict[str, set[str]]
        Peptides supported by each query ID.
    """
    associations: dict[str, set[str]] = defaultdict(set)
    for peptide, item in sorted(evidence.items()):
        if any(re.fullmatch(r"[A-Z]+", original) is None for original in item.alpha_representatives):
            raise ValueError(f"Original predictions must be literal ordered sequences for {peptide}")
        for original in item.alpha_representatives:
            associations[original].add(peptide)
    directory.mkdir(parents=True, exist_ok=False)
    query_peptides: dict[str, set[str]] = {}
    with (directory / "queries.fasta").open("x") as fasta, (directory / "query_map.tsv").open("x") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("query_id", "peptide", "original_prediction"))
        for sequence, supported in sorted(associations.items()):
            query_id = "q" + sequence_id(sequence)[:16]
            if query_id in query_peptides:
                raise ValueError(f"Predicted-query identifier collision: {query_id}")
            query_peptides[query_id] = supported
            fasta.write(f">{query_id}\n{sequence}\n")
            writer.writerows((query_id, peptide, sequence) for peptide in sorted(supported))
    return query_peptides


def assign(directory: Path, peptides: set[str], evidence_path: Path, config: dict) -> dict[str, str]:
    """Assign residual peptides using native or archived partial alignments."""
    if not peptides:
        return {}
    evidence = read_mapping_evidence(evidence_path, tuple(sorted(peptides)))
    query_peptides = write_queries(directory / "queries", evidence)
    logger.info(
        "Predicted-order MMseqs plan: {} residual peptides, {} eligible peptides, {} complete queries",
        len(peptides),
        sum(bool(item.alpha_representatives) for item in evidence.values()),
        len(query_peptides),
    )
    state = (defaultdict(set), defaultdict(set), set())
    if not query_peptides:
        return _write_mmseqs_memberships(directory, state)
    accepted = directory / "accepted_hits.tsv.gz"
    if config["mmseqs_accepted_hits"] is None:
        search(directory / "queries/queries.fasta", accepted, config)
    else:
        _replay_accepted_hits(Path(config["mmseqs_accepted_hits"]), accepted, query_peptides.keys())
    _accumulate_mmseqs_memberships(accepted, query_peptides, state)
    categories = _write_mmseqs_memberships(directory, state)
    write_partial_alignments(directory / "partial_alignments.tsv", accepted, query_peptides, categories)
    return categories


def write_partial_alignments(
    output: Path, accepted: Path, query_peptides: Mapping[str, set[str]], categories: Mapping[str, str]
) -> None:
    """Count each partial-alignment category's peptides whose longest NCBI alignment misses one terminal residue.

    MMseqs2 aligns complete original predictions, and several predictions may represent the same
    peptide, so each peptide keeps its longest alignment. If equally long alignments exist, the
    peptide qualifies when any of them covers all but one terminal residue.

    Parameters
    ----------
    output : pathlib.Path
        Destination TSV with ``peptides`` and ``one_terminal_residue_missing`` by ``provenance``.
    accepted : pathlib.Path
        Accepted ungapped hits of the stage.
    query_peptides : Mapping[str, set[str]]
        Peptides represented by each query, as :func:`write_queries` returns them.
    categories : Mapping[str, str]
        Partial-alignment category of each assigned peptide.
    """
    hits = pd.read_csv(accepted, sep="\t", usecols=["query", "target", "alnlen", "qlen", "qstart", "qend"])
    spans = hits.loc[hits.target.str.startswith("ncbi|")].drop(columns="target").drop_duplicates()
    spans = spans.assign(peptide=spans["query"].map(lambda query: sorted(query_peptides[query]))).explode("peptide")
    longest = spans.loc[spans.alnlen.eq(spans.groupby("peptide").alnlen.transform("max"))]
    terminal = (longest.qstart.eq(2) & longest.qend.eq(longest.qlen)) | (
        longest.qstart.eq(1) & longest.qend.eq(longest.qlen - 1)
    )
    assignments = pd.DataFrame({"peptide": list(categories), "provenance": list(categories.values())})
    assignments["one_terminal_residue_missing"] = assignments.peptide.isin(longest.loc[terminal, "peptide"])
    counts = assignments.groupby("provenance").agg(
        peptides=("peptide", "size"), one_terminal_residue_missing=("one_terminal_residue_missing", "sum")
    )
    write_tsv_atomic(counts.reset_index(), output)


def _accumulate_mmseqs_memberships(accepted: Path, mapping: dict[str, set[str]], state: tuple) -> None:
    sources, taxids, ig_peptides = state
    with gzip.open(accepted, "rt") as handle:
        for hit in csv.DictReader(handle, delimiter="\t"):
            prefix = hit["theader"].split("|", 1)[0]
            if prefix not in {"ncbi", "uniref90"}:
                raise ValueError(f"Unexpected combined reference source: {hit['theader']}")
            for peptide in mapping[hit["query"]]:
                sources[peptide].add(prefix)
                if prefix == "ncbi" and is_antibody_annotation(hit["theader"].partition(" ")[2]):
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
