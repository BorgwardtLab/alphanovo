"""Semantic coverage and resume regressions for the public package scan."""

import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from threading import Event, Thread

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import package_mapping_incremental as incremental
from experiments.metaproteomics_explorations import package_mapping_scan as scanner
from experiments.metaproteomics_explorations import package_mapping_shared as shared
from experiments.metaproteomics_explorations.package_mapping_queries import MODEL, POLICY
from outputs import anchor_mapping_runner as runner


@pytest.fixture
def prepared(tmp_path: Path) -> Path:
    directory = tmp_path / "prepared"
    directory.mkdir()
    query_path = directory / "queries.parquet"
    query_rows = [
        (1, "sequence", "ACDE", 1),
        (2, "sequence", "WGGW", 1),
        (3, "bag", "ACDE[FG]", 1),
        (4, "sequence", "PEPTIDE", 1),
        (5, "sequence", "YYAC", 1),
        (6, "bag", "WWWW[GG]", 1),
        (7, "bag", "[AG]", 0),
        (8, "bag", "YYYY[AC]", 1),
    ]
    schema = pa.schema(
        [("query_id", pa.int64()), ("kind", pa.string()), ("value", pa.string()), ("searchable", pa.bool_())]
    )
    pq.write_table(
        pa.Table.from_pylist(
            [dict(zip(schema.names, (*row[:3], bool(row[3])), strict=True)) for row in query_rows], schema=schema
        ),
        query_path,
    )
    fasta = {
        "uniref100": (
            ">duplicate TaxID=11\nACDEFGACDEFG\n"
            ">duplicate TaxID=12\nACDEGF\n"
            ">duplicate TaxID=12\nACDEGF\n"
            ">short_left TaxID=11\nYYYY\n"
            ">short_right TaxID=12\nAC\n"
            ">swap TaxID=13\nWGGW\n"
            ">not_bag_mass TaxID=13\nWWWWN\n"
            ">il TaxID=14\nPEPTLDE\n"
            ">unmatched_without_taxonomy\nZZZZ\n"
        ),
        "uhgp90": ">gut\nACDEFG\n",
        "human": ">host\nACDEGF\n",
        "crap": ">contaminant\nPEPTIDE\n",
        "nodes": "",
        "names": "",
    }
    references = {}
    for name, content in fasta.items():
        path = directory / f"{name}.faa"
        path.write_text(content)
        references[name] = runner.identity(path)
    runner.write_json(
        directory / "PREPARATION.json",
        {
            "schema": "package_mapping_preparation/v1",
            "complete": True,
            "scientific_model": MODEL,
            "policy": POLICY,
            "files": {"queries.parquet": runner.identity(query_path)},
            "references": references,
            "query_counts": {"total": 8, "searchable": 7, "unsearchable": 1, "sequence": 4, "bag": 4},
        },
    )
    return directory


@pytest.fixture
def active_parent_thread():
    stopped = Event()
    thread = Thread(target=stopped.wait)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()


def _hits(manifest: dict, reference: str) -> list[dict]:
    rows = []
    for shard in manifest["shards"]:
        if shard["reference"] == reference:
            rows.extend(pq.read_table(shard["output"]["path"]).to_pylist())
    return rows


def test_rejects_unsearchable_sequence_query(prepared: Path) -> None:
    path = prepared / "queries.parquet"
    table = pq.read_table(path)
    searchable = table["searchable"].to_pylist()
    searchable[0] = False
    pq.write_table(table.set_column(3, "searchable", pa.array(searchable)), path)
    with pytest.raises(ValueError, match="Invalid prepared query 1"):
        scanner.query_coverage(path)


@pytest.mark.parametrize("batch_size", [2, scanner._ROW_BATCH])
def test_query_coverage_preserves_canonical_rows_and_kind_filter(prepared: Path, monkeypatch, batch_size: int) -> None:
    monkeypatch.setattr(scanner, "_ROW_BATCH", batch_size)
    path = prepared / "queries.parquet"
    canonical = (
        '[1,"sequence","ACDE",1]\n'
        '[2,"sequence","WGGW",1]\n'
        '[3,"bag","ACDE[FG]",1]\n'
        '[4,"sequence","PEPTIDE",1]\n'
        '[5,"sequence","YYAC",1]\n'
        '[6,"bag","WWWW[GG]",1]\n'
        '[7,"bag","[AG]",0]\n'
        '[8,"bag","YYYY[AC]",1]\n'
    )
    assert scanner.query_coverage(path)["sha256"] == hashlib.sha256(canonical.encode()).hexdigest()
    assert list(scanner.query_rows(path, kind="bag", searchable_only=True)) == [
        (3, "bag", "ACDE[FG]", True),
        (6, "bag", "WWWW[GG]", True),
        (8, "bag", "YYYY[AC]", True),
    ]


def test_query_coverage_preserves_json_escaping(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(scanner, "_ROW_BATCH", 2)
    rows = [
        (1, "sequence", "ACDE", True),
        (2, "bag", 'A[é]"\\\n\t\x01', False),
        (3, "bag", "[AG]", False),
    ]
    path = tmp_path / "queries.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [dict(zip(scanner.QUERY_SCHEMA.names, row, strict=True)) for row in rows], schema=scanner.QUERY_SCHEMA
        ),
        path,
    )
    canonical = "".join(
        json.dumps([*row[:3], int(row[3])], ensure_ascii=True, separators=(",", ":")) + "\n" for row in rows
    )
    assert scanner.query_coverage(path) == {
        "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "counts": {"total": 3, "sequence": 1, "bag": 2, "searchable": 1, "unsearchable": 2},
    }


def test_all_records_survive_partitions_chunks_and_query_batches(prepared: Path, tmp_path: Path) -> None:
    whole = scanner.scan(prepared, tmp_path / "whole", workers=1, partitions=1, chunk_residues=10)
    partitioned = scanner.scan(
        prepared,
        tmp_path / "partitioned",
        workers=1,
        partitions=11,
        chunk_residues=8,
        query_batch_size=1,
    )
    for reference in scanner.REFERENCES:
        first, second = _hits(whole, reference), _hits(partitioned, reference)
        assert Counter((row["query_id"], row["header"], row["taxid"]) for row in first) == Counter(
            (row["query_id"], row["header"], row["taxid"]) for row in second
        )
        assert len({(row["query_id"], row["record_id"]) for row in second}) == len(second)
    rows = _hits(partitioned, "uniref100")
    exact = [row for row in rows if row["query_id"] == 1]
    bags = [row for row in rows if row["query_id"] == 3]
    assert Counter(row["taxid"] for row in exact) == Counter({11: 1, 12: 2})
    assert Counter(row["taxid"] for row in bags) == Counter({11: 1, 12: 2})
    assert {row["protein_id"] for row in exact} == {"duplicate"}
    assert len({row["record_id"] for row in exact}) == 3
    assert {(row["query_id"], row["protein_id"]) for row in rows if row["query_id"] not in {1, 3}} == {
        (2, "swap"),
        (4, "il"),
    }
    assert partitioned["complete"]
    assert sum(shard["records"] for shard in partitioned["shards"] if shard["reference"] == "uniref100") == 9
    # Tiny host/contaminant inputs do not create thousands of empty index-building calls.
    assert partitioned["partition_counts"]["human"] == 2
    assert sum(shard["bytes"] for shard in partitioned["shards"]) == sum(
        partitioned["references"][name]["size"] for name in scanner.REFERENCES
    )


def test_scanning_with_active_parent_threads_preserves_hits(prepared, tmp_path, active_parent_thread):
    result = scanner.scan(prepared, tmp_path / "threaded_parent", workers=1, partitions=1)
    exact = [row for row in _hits(result, "uniref100") if row["query_id"] == 1]
    assert Counter(row["taxid"] for row in exact) == Counter({11: 1, 12: 2})
    assert result["complete"]


def test_probe_and_orphan_shards_never_claim_complete_coverage(prepared: Path, tmp_path: Path) -> None:
    output = tmp_path / "scan"
    options = {"workers": 1, "partitions": 4, "chunk_residues": 32}
    probe = scanner.scan(prepared, output, selected_partitions=[0], **options)
    assert probe["execution_complete"]
    assert not probe["complete"]
    assert probe["probe"]
    assert {(row["reference"], row["partition"]) for row in probe["shards"]} == {
        (name, 0) for name in scanner.REFERENCES
    }
    uniref = next(shard for shard in probe["shards"] if shard["reference"] == "uniref100")
    other = next(shard for shard in probe["shards"] if shard["reference"] == "human")
    expected_rows = _hits(probe, "uniref100")
    parquet, marker = scanner._paths(output, "uniref100", 0)
    marker.unlink()
    pq.write_table(pa.Table.from_pylist([], schema=scanner.HIT_SCHEMA), parquet)
    resumed_probe = scanner.scan(prepared, output, selected_partitions=[0], **options)
    assert resumed_probe["resumed_partitions"] == 3
    assert not resumed_probe["complete"]
    assert Counter(tuple(sorted(row.items())) for row in _hits(resumed_probe, "uniref100")) == Counter(
        tuple(sorted(row.items())) for row in expected_rows
    )
    assert runner.identity(other["output"]["path"]) == other["output"]
    assert runner.identity(parquet) != uniref["output"]
    completed = scanner.scan(prepared, output, **options)
    assert completed["complete"]
    assert completed["queries_consumed"]
    assert not completed["probe"]
    assert {(row["reference"], row["partition"]) for row in completed["shards"]} == {
        (name, partition) for name, count in completed["partition_counts"].items() for partition in range(count)
    }
    # A later subset invocation must not relabel itself complete based on prior work.
    assert not scanner.scan(prepared, output, selected_partitions=[0], **options)["complete"]


def test_resume_rejects_unconsumed_queries_and_changed_population(prepared: Path, tmp_path: Path) -> None:
    output = tmp_path / "scan"
    scanner.scan(prepared, output, workers=1, partitions=1)
    _, marker = scanner._paths(output, "human", 0)
    record = runner.read_json(marker)
    record["queries_consumed"] = False
    runner.write_json(marker, record)
    with pytest.raises(ValueError, match="completion"):
        scanner.scan(prepared, output, workers=1, partitions=1)
    record["queries_consumed"] = True
    runner.write_json(marker, record)
    query_path = prepared / "queries.parquet"
    table = pq.read_table(query_path)
    rows = table.to_pylist()
    rows[0]["value"] = "QQQQ"
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), query_path)
    preparation_path = prepared / "PREPARATION.json"
    preparation = runner.read_json(preparation_path)
    preparation["files"]["queries.parquet"] = runner.identity(query_path)
    runner.write_json(preparation_path, preparation)
    with pytest.raises(ValueError, match="incompatible"):
        scanner.scan(prepared, output, workers=1, partitions=1)


def test_matching_uniref_requires_full_header_taxonomy(prepared: Path, tmp_path: Path) -> None:
    preparation_path = prepared / "PREPARATION.json"
    preparation = json.loads(preparation_path.read_text())
    fasta = Path(preparation["references"]["uniref100"]["path"])
    fasta.write_text(">duplicate TaxID=11\nACDE\n>duplicate representative TaxID=0\nACDE\n")
    preparation["references"]["uniref100"] = runner.identity(fasta)
    runner.write_json(preparation_path, preparation)
    output = tmp_path / "scan"
    with pytest.raises(ValueError, match="positive integer TaxID"):
        scanner.scan(prepared, output, workers=1, partitions=1)
    assert not runner.read_json(output / "SCAN.json")["complete"]
    assert not scanner._paths(output, "uniref100", 0)[1].exists()


@pytest.mark.parametrize("include_uncovered", [False, True])
@pytest.mark.parametrize("relocated", [False, True])
def test_incremental_query_rebasing_matches_fresh_all_hit_scan(prepared, tmp_path, include_uncovered, relocated):
    historical = tmp_path / "historical"
    scanner.scan(prepared, historical, workers=1, partitions=2, chunk_residues=64)
    originals = {
        path: runner.identity(path)
        for path in (prepared / "PREPARATION.json", historical / "WORK.json", historical / "SCAN.json")
    }
    previous_prepared = prepared
    if relocated:
        previous_prepared = tmp_path / "relocated_preparation"
        previous_prepared.mkdir()
        shutil.copy2(prepared / "PREPARATION.json", previous_prepared / "PREPARATION.json")
    current = tmp_path / "current"
    current.mkdir()
    query_path = current / "queries.parquet"
    rows = [
        (40, "sequence", "ACDE", 1),
        (50, "bag", "ACDE[FG]", 1),
        (60, "bag", "WWWW[GG]", 1),
        (90, "bag", "[AG]", 0),
    ]
    if include_uncovered:
        rows.extend(
            [
                (70, "sequence", "FGACDE", 1),
                (80, "bag", "ACDE[GG]", 1),
            ]
        )
    schema = pq.read_schema(prepared / "queries.parquet")
    pq.write_table(
        pa.Table.from_pylist(
            [dict(zip(schema.names, (*row[:3], bool(row[3])), strict=True)) for row in sorted(rows)], schema=schema
        ),
        query_path,
    )
    preparation = runner.read_json(prepared / "PREPARATION.json")
    preparation.update(
        files={"queries.parquet": runner.identity(query_path)},
        query_counts=scanner.query_coverage(query_path)["counts"],
    )
    runner.write_json(current / "PREPARATION.json", preparation)
    composite = tmp_path / "composite"
    incremental.run(
        prepared=current,
        previous_prepared=previous_prepared,
        previous_scan=historical,
        output=composite,
        workers=1,
        progress_seconds=1.0,
    )
    actual = runner.read_json(composite / "SCAN.json")
    coverage = runner.read_json(composite / "COVERAGE.json")
    assert coverage["history"]["preparation"] == runner.identity(previous_prepared / "PREPARATION.json")
    assert {path: runner.identity(path) for path in originals} == originals
    fresh = shared.scan(current, tmp_path / "fresh", workers=1, partitions=2, chunk_residues=64)
    for reference in scanner.REFERENCES:
        assert Counter(tuple(sorted(row.items())) for row in _hits(actual, reference)) == Counter(
            tuple(sorted(row.items())) for row in _hits(fresh, reference)
        )
    uniref = _hits(actual, "uniref100")
    assert Counter(row["taxid"] for row in uniref if row["query_id"] == 40) == Counter({11: 1, 12: 2})
    assert not {60, 80, 90} & {row["query_id"] for row in uniref}
    if include_uncovered:
        assert any(row["query_id"] == 70 and row["taxid"] == 11 for row in uniref)


@pytest.mark.parametrize("damage", ["same_size_bytes", "size", "mtime", "work_binding"])
def test_relocated_preparation_rejects_changed_identity(prepared, tmp_path, damage):
    historical = tmp_path / "historical"
    scanner.scan(prepared, historical, workers=1, partitions=1)
    relocated = tmp_path / "relocated_preparation"
    relocated.mkdir()
    destination = relocated / "PREPARATION.json"
    shutil.copy2(prepared / "PREPARATION.json", destination)
    state = destination.stat()
    if damage == "same_size_bytes":
        destination.write_bytes(
            destination.read_bytes().replace(b"package_mapping_preparation/v1", b"package_mapping_preparation/v2")
        )
        os.utime(destination, ns=(state.st_atime_ns, state.st_mtime_ns))
        assert destination.stat().st_size == state.st_size
    elif damage == "size":
        destination.write_bytes(destination.read_bytes() + b"\n")
        os.utime(destination, ns=(state.st_atime_ns, state.st_mtime_ns))
    elif damage == "mtime":
        os.utime(destination, ns=(state.st_atime_ns, state.st_mtime_ns + 1_000_000_000))
    else:
        path = historical / "WORK.json"
        work = runner.read_json(path)
        work["preparation"]["path"] = str(destination)
        runner.write_json(path, work)
    current = runner.read_json(prepared / "PREPARATION.json")
    with pytest.raises(ValueError, match="Historical preparation identity differs"):
        incremental._history(relocated, historical, current)
