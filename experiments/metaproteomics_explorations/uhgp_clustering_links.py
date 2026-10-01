"""Audit published UHGP membership archives and extract release-matched links.

Protein identifiers are literal FASTA first tokens; no sequence normalization,
sequence similarity, or genome-level substitution is used for cluster membership.
"""

import hashlib
import json
import resource
import tarfile
import time
from pathlib import Path

import duckdb
import typer

from experiments.metaproteomics_explorations.isobaric_taxonomy import _read_fasta_partition
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(add_completion=False)


@app.callback()
def main() -> None:
    """Run release provenance and authoritative membership operations."""


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _identity(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            result.update(block)
    return result.hexdigest()


def _extract_membership_archive(
    *, archive: Path, fasta_name: str, membership_name: str, output: Path, report: dict
) -> dict:
    selected = {}
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            description = {"name": member.name, "bytes": member.size}
            report["members"].append(description)
            print(json.dumps(description), flush=True)
            if not member.isfile() or Path(member.name).name not in {membership_name, fasta_name}:
                continue
            name = Path(member.name).name
            if name in selected:
                raise ValueError(f"Duplicate archive basename: {name}")
            stream = bundle.extractfile(member)
            digest = hashlib.sha256()
            size = 0
            sample = bytearray()
            destination = output / (name + ".partial") if name == membership_name else None
            writer = destination.open("wb") if destination else None
            try:
                while block := stream.read(8 * 1024 * 1024):
                    digest.update(block)
                    size += len(block)
                    if len(sample) < 8192:
                        sample.extend(block[: 8192 - len(sample)])
                    if writer:
                        writer.write(block)
            finally:
                if writer:
                    writer.close()
            description.update(
                sha256=digest.hexdigest(), observed_bytes=size, sample_lines=bytes(sample).decode().splitlines()[:12]
            )
            selected[name] = description
            if destination:
                destination.replace(output / name)
            _write_json(output / "PROGRESS.json", report)
    return selected


@app.command()
def audit_archive(
    archive: Path = typer.Option(..., exists=True, dir_okay=False),
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    catalogue: str = typer.Option(..., help="uhgp-90 or uhgp-100"),
    fasta: Path = typer.Option(..., exists=True, dir_okay=False),
    output: Path = typer.Option(...),
) -> None:
    """Extract published membership and bind archive FASTA to the supplied FASTA.

    Parameters
    ----------
    archive : Path
        Original release tar.gz archive, read without modifying it.
    manifest : Path
        Existing source manifest containing URL and archive digest.
    catalogue : str
        Catalogue name, either ``uhgp-90`` or ``uhgp-100``.
    fasta : Path
        FASTA actually used for mapping or searching.
    output : Path
        New output directory beneath the analysis run's linkage directory.
    """
    _require(catalogue in {"uhgp-90", "uhgp-100"}, "Catalogue must be uhgp-90 or uhgp-100")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Use a fresh output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    source = json.loads(manifest.read_text())
    metadata = source["uhgp90"] if catalogue == "uhgp-90" else source
    expected_archive = metadata["sha256"] if catalogue == "uhgp-90" else metadata["archive_sha256"]
    initial = {"archive": _identity(archive), "fasta": _identity(fasta), "manifest": _identity(manifest)}
    report = {
        "catalogue": catalogue,
        "source_url": metadata["url"],
        "inputs": initial,
        "members": [],
        "complete": False,
    }
    _write_json(output / "STARTED.json", report)
    membership_name = catalogue + ".tsv"
    fasta_name = catalogue + ".faa"
    selected = _extract_membership_archive(
        archive=archive, fasta_name=fasta_name, membership_name=membership_name, output=output, report=report
    )
    if set(selected) != {membership_name, fasta_name}:
        raise ValueError(f"Missing authoritative archive members: {selected.keys()}")
    archive_digest = _digest(archive)
    actual_fasta_digest = _digest(fasta)
    _require(
        initial == {"archive": _identity(archive), "fasta": _identity(fasta), "manifest": _identity(manifest)},
        "Input changed during provenance audit",
    )
    report.update(
        archive_sha256=archive_digest,
        archive_matches_manifest=archive_digest == expected_archive,
        mapping_fasta_sha256=actual_fasta_digest,
        mapping_fasta_matches_archive=actual_fasta_digest == selected[fasta_name]["sha256"],
        membership_path=str((output / membership_name).resolve()),
        seconds=time.monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    report["complete"] = report["archive_matches_manifest"] and report["mapping_fasta_matches_archive"]
    _write_json(output / "AUDIT.json", report)
    _require(bool(report["complete"]), "Release binding failed; see AUDIT.json")


def _sql_path(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def _membership_sql(path: Path) -> str:
    return (
        f"read_csv({_sql_path(path)}, delim='\\t', header=false, "
        "columns={'representative_id':'VARCHAR','original_member_id':'VARCHAR'}, "
        "quote='', escape='', strict_mode=true, ignore_errors=false)"
    )


def _extract_fasta(source: Path, wanted: set[str], destination: Path) -> dict:
    found = set()
    duplicates = set()
    records = 0
    selected = False
    with source.open() as handle, destination.open("w") as output:
        for line in handle:
            if line.startswith(">"):
                records += 1
                identifier = line[1:].split()[0]
                selected = identifier in wanted
                if selected:
                    if identifier in found:
                        duplicates.add(identifier)
                    found.add(identifier)
            if selected:
                output.write(line)
    return {
        "scanned_records": records,
        "requested": len(wanted),
        "found": len(found),
        "missing": sorted(wanted - found),
        "duplicate_requested_ids": sorted(duplicates),
    }


def _searched_representative_audit(representatives: Path, baseline: Path, destination: Path) -> dict:
    sequences = {}
    requested = set()
    for header, sequence in _read_fasta_partition(representatives, 0, 1):
        identifier = header.split()[0]
        requested.add(identifier)
        sequences.setdefault(sequence, []).append(identifier)
    found = set()
    records = 0
    witnesses = 0
    with destination.open("w") as handle:
        handle.write("representative_id\tsearched_protein_id\n")
        for header, sequence in _read_fasta_partition(baseline, 0, 1):
            records += 1
            for representative in sequences.get(sequence, ()):
                found.add(representative)
                witnesses += 1
                handle.write(f"{representative}\t{header.split()[0]}\n")
    return {
        "comparison": "Literal full-protein sequence equality, no I/L normalization",
        "baseline_records_scanned": records,
        "representatives_requested": len(requested),
        "representatives_found": len(found),
        "witnesses": witnesses,
        "missing": sorted(requested - found),
    }


def _join_membership_tables(
    *, audits: list[dict], db: duckdb.DuckDBPyConnection, eligible: Path, hits: Path, output: Path
) -> int:
    db.execute("SET preserve_insertion_order=false")
    db.execute(f"""CREATE TABLE queries AS SELECT DISTINCT h.protein_id AS member_id
        FROM read_parquet({_sql_path(hits)}) h
        SEMI JOIN read_parquet({_sql_path(eligible)}) e USING(norm)""")  # noqa: S608 -- fixed SQL identifiers or escaped file paths; query values are bound
    query_count = db.execute("SELECT count(*) FROM queries").fetchone()[0]
    _require(
        not db.execute("SELECT count(*) FROM queries WHERE member_id IS NULL OR member_id=''").fetchone()[0],
        "Null or empty queried protein IDs",
    )
    db.execute(f"""CREATE TABLE originals AS
        SELECT DISTINCT m.representative_id AS member_id, m.original_member_id
        FROM {_membership_sql(Path(audits[1]["membership_path"]))} m
        SEMI JOIN queries q ON m.representative_id=q.member_id""")  # noqa: S608 -- fixed SQL identifiers or escaped file paths; query values are bound
    db.execute(f"""CREATE TABLE links AS
        SELECT DISTINCT o.member_id, m.representative_id, o.original_member_id
        FROM {_membership_sql(Path(audits[0]["membership_path"]))} m
        JOIN originals o USING(original_member_id)""")  # noqa: S608 -- fixed SQL identifiers or escaped file paths; query values are bound
    db.execute("""CREATE TABLE coverage AS
        WITH original_counts AS (
            SELECT member_id, count(*) original_members,
                count(*) FILTER(WHERE member_id=original_member_id) self_rows
            FROM originals GROUP BY member_id
        ), link_counts AS (
            SELECT member_id, count(DISTINCT original_member_id) linked_original_members,
                count(DISTINCT representative_id) representative_links
            FROM links GROUP BY member_id
        )
        SELECT q.member_id, coalesce(o.original_members,0) original_members,
            coalesce(o.self_rows,0) self_rows,
            coalesce(l.linked_original_members,0) linked_original_members,
            coalesce(l.representative_links,0) representative_links,
            CASE WHEN o.member_id IS NULL THEN 'missing_uhgp100_membership'
                 WHEN o.self_rows != 1 THEN 'missing_uhgp100_self_membership'
                 WHEN coalesce(l.linked_original_members,0) != o.original_members
                 THEN 'incomplete_original_member_join'
                 ELSE 'complete' END AS status
        FROM queries q LEFT JOIN original_counts o USING(member_id)
        LEFT JOIN link_counts l USING(member_id)""")
    db.execute("""CREATE TABLE conflicts AS
        SELECT original_member_id, count(DISTINCT representative_id) representative_count
        FROM links GROUP BY original_member_id
        HAVING count(DISTINCT representative_id)>1""")
    for table in ("links", "coverage", "conflicts", "originals"):
        db.execute(f"COPY {table} TO {_sql_path(output / (table + '.parquet'))} (FORMAT PARQUET, COMPRESSION ZSTD)")
    return query_count


def _validate_membership_inputs(*, audits: list[dict], tracked: dict[str, dict]) -> None:
    for audit, catalogue in zip(audits, ("uhgp-90", "uhgp-100"), strict=True):
        if audit["complete"] is not True or audit["catalogue"] != catalogue:
            raise ValueError(f"Invalid release binding for {catalogue}")
        membership = Path(audit["membership_path"])
        tracked[str(membership)] = _identity(membership)
        member_record = next(item for item in audit["members"] if Path(item["name"]).name == catalogue + ".tsv")
        if _digest(membership) != member_record["sha256"]:
            raise ValueError(f"Membership bytes changed after extraction: {catalogue}")
        if _identity(Path(audit["inputs"]["fasta"]["path"])) != audit["inputs"]["fasta"]:
            raise ValueError(f"FASTA input changed after audit: {catalogue}")
    _require(
        audits[0]["source_url"].rsplit("/", 1)[0] == audits[1]["source_url"].rsplit("/", 1)[0],
        "Membership archives originate from different release directories",
    )


@app.command()
def extract_links(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    hits: Path = typer.Option(..., exists=True, help="Mapping hits parquet with norm and protein_id"),
    eligible: Path = typer.Option(..., exists=True, help="Eligible peptide parquet with norm"),
    mapping_completion: Path = typer.Option(..., exists=True),
    audit90: Path = typer.Option(..., exists=True),
    audit100: Path = typer.Option(..., exists=True),
    output: Path = typer.Option(...),
    threads: int = typer.Option(2, min=1),
    memory_gb: int = typer.Option(4, min=1),
) -> None:
    """Join every original member of each queried UHGP100 cluster to UHGP90.

    Parameters
    ----------
    hits : Path
        Exact normalized UHGP100 mapping witnesses. Protein IDs remain literal.
    eligible : Path
        Eligible normalized peptide IDs; joins do not change observation ownership.
    mapping_completion : Path
        Completed mapping record with completed baseline and UHGP100 scans.
    audit90, audit100 : Path
        Successful archive audit records produced by ``audit-archive``.
    output : Path
        Fresh output directory. Links retain each distinct original-member witness,
        including multiple representatives per UHGP100 protein.
    threads : int
        DuckDB worker count.
    memory_gb : int
        DuckDB memory bound; temporary data stays within ``output``.

    Notes
    -----
    Published membership TSVs have no header. Column one is the catalogue
    representative and column two is an original protein. Thus a direct lookup of
    a UHGP100 representative in UHGP90 is insufficient to retain all links: every
    original member must be joined. Identical original members may be assigned to
    different UHGP90 representatives. Such distinct links are retained, not
    resolved using sequence similarity.
    """
    start = time.monotonic()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Use a fresh output directory: {output}")
    audits = [json.loads(path.read_text()) for path in (audit90, audit100)]
    mapping = json.loads(mapping_completion.read_text())
    _require(
        mapping["complete"] and mapping["baseline"]["complete"] and mapping["uhgp100"]["complete"],
        "Both exact mapping scans must be complete",
    )
    _require(
        mapping["uhgp100"]["reference"]["sha256"] == audits[1]["mapping_fasta_sha256"],
        "Exact mapping used a different UHGP100 catalogue",
    )
    tracked = {str(path): _identity(path) for path in (hits, eligible, mapping_completion, audit90, audit100)}
    _validate_membership_inputs(audits=audits, tracked=tracked)
    output.mkdir(parents=True)
    db = duckdb.connect(str(output / "join.duckdb"))
    db.execute(f"SET threads={threads}")
    db.execute(f"SET memory_limit='{memory_gb}GB'")
    db.execute(f"SET temp_directory={_sql_path(output / 'tmp')}")
    query_count = _join_membership_tables(audits=audits, db=db, eligible=eligible, hits=hits, output=output)
    representatives = {row[0] for row in db.execute("SELECT DISTINCT representative_id FROM links").fetchall()}
    members = {row[0] for row in db.execute("SELECT member_id FROM queries").fetchall()}
    fasta90 = _extract_fasta(
        Path(audits[0]["inputs"]["fasta"]["path"]), representatives, output / "representatives.fasta"
    )
    member_record = next(record for record in mapping["outputs"] if Path(record["path"]).name == "members.fasta")
    mapped_members = Path(member_record["path"])
    tracked[str(mapped_members)] = _identity(mapped_members)
    _require(_digest(mapped_members) == member_record["sha256"], "Mapped member sequences changed after exact mapping")
    fasta100 = _extract_fasta(mapped_members, members, output / "members.fasta")
    fasta100["sequence_source"] = "Hash-verified exact-mapping extraction from the same byte-bound UHGP100 FASTA"
    fasta100["source_identity"] = member_record
    baseline_record = mapping["baseline"]["reference"]
    baseline = Path(baseline_record["path"])
    tracked[str(baseline)] = _identity(baseline)
    _require(_digest(baseline) == baseline_record["sha256"], "Searched baseline changed since exact mapping")
    searched_representatives = _searched_representative_audit(
        output / "representatives.fasta", baseline, output / "searched_representatives.tsv"
    )
    status_counts = dict(db.execute("SELECT status,count(*) FROM coverage GROUP BY status").fetchall())
    counts = {
        "queried_uhgp100_proteins": query_count,
        "original_member_witnesses": db.execute("SELECT count(*) FROM originals").fetchone()[0],
        "link_witnesses": db.execute("SELECT count(*) FROM links").fetchone()[0],
        "distinct_protein_representative_links": db.execute(
            "SELECT count(*) FROM (SELECT DISTINCT member_id, representative_id FROM links)"
        ).fetchone()[0],
        "original_members_with_conflicting_uhgp90_assignments": db.execute("SELECT count(*) FROM conflicts").fetchone()[
            0
        ],
        "uhgp100_proteins_with_multiple_uhgp90_representatives": db.execute(
            "SELECT count(*) FROM coverage WHERE representative_links>1"
        ).fetchone()[0],
    }
    db.close()
    for path, identity in tracked.items():
        if _identity(Path(path)) != identity:
            raise ValueError(f"Input changed during linkage extraction: {path}")
    for audit in audits:
        _require(
            _identity(Path(audit["inputs"]["fasta"]["path"])) == audit["inputs"]["fasta"],
            "FASTA changed during linkage extraction",
        )
    report = {
        "complete": True,
        "all_queries_fully_linked": status_counts.get("complete", 0) == query_count,
        "release_source_urls": [audit["source_url"] for audit in audits],
        "inputs": tracked,
        "membership_schema": ["catalogue_representative_id", "original_protein_member_id"],
        "membership_header": False,
        "join": "UHGP100 column1=query; UHGP100 column2=UHGP90 column2; UHGP90 column1=representative",
        "link_schema": ["member_id", "representative_id", "original_member_id"],
        "duplicate_handling": "Identical witness triples deduplicated; distinct representatives and original members retained.",
        "query_status_counts": status_counts,
        "counts": counts,
        "fasta90_identifier_audit": fasta90,
        "fasta100_identifier_audit": fasta100,
        "searched_representative_audit": searched_representatives,
        "all_representatives_searched": not searched_representatives["missing"],
        "seconds": time.monotonic() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if (
        fasta90["missing"]
        or fasta90["duplicate_requested_ids"]
        or fasta100["missing"]
        or fasta100["duplicate_requested_ids"]
    ):
        report["complete"] = False
        _write_json(output / "FAILED.json", report)
        raise ValueError("Membership direction/FASTA identifier audit failed")
    _write_json(output / "COMPLETE.json", report)


if __name__ == "__main__":
    app()
