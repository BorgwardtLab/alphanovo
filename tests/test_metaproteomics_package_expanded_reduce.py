"""Consumer-visible expanded evidence, ownership and completeness regressions."""

import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import package_mapping_expanded_reduce as expanded
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_reduce_concurrent as concurrent
from experiments.metaproteomics_explorations.package_mapping_expanded_rules import encode_query_id
from experiments.metaproteomics_explorations.package_mapping_scan import HIT_SCHEMA, query_coverage
from outputs.anchor_mapping_runner import identity, read_json
from tests.test_metaproteomics_package_reduce import _fixture, _hit


def _counts(rows):
    result = dict.fromkeys(expanded._COUNT_KEYS, 0)
    result["by_depth"] = {str(depth): dict.fromkeys(expanded._COUNT_KEYS, 0) for depth in (1, 2, 3)}
    for query_id, kind, _, searchable in rows:
        for target in (result, result["by_depth"][str((query_id >> 30) & 3)]):
            target["total"] += 1
            target[kind] += 1
            target["searchable" if searchable else "unsearchable"] += 1
    return result


def _expanded_fixture(root):
    prepared, scanned = _fixture(root)
    base = read_json(prepared / "PREPARATION.json")
    base_scan = read_json(scanned / "SCAN.json")
    database = Path(base["database"]["path"])
    with sqlite3.connect(database) as source:
        # VVV's old exact query is already a variant belonging to FFF. New VVV
        # evidence must not travel backwards through that old query ownership.
        source.execute("INSERT INTO norm_queries VALUES('FFF',8,'mass_swap')")
        rows = [
            ("sequence", norm, None) for (norm,) in source.execute("SELECT DISTINCT norm FROM owners ORDER BY norm")
        ]
        rows += [
            ("bag", value, query_id)
            for query_id, value in source.execute(
                "SELECT query_id,value FROM queries WHERE kind='bag' ORDER BY query_id"
            )
        ]
    sources = [
        {"source_id": index, "kind": kind, "value": value, "original_bag_query_id": bag}
        for index, (kind, value, bag) in enumerate(rows, 1)
    ]
    ids = {row["value"]: row["source_id"] for row in sources}
    by_bag = {row["original_bag_query_id"]: row["source_id"] for row in sources if row["kind"] == "bag"}
    source_path = root / "sources.parquet"
    complete_path = root / "bag_completeness.parquet"
    pq.write_table(pa.Table.from_pylist(sources, schema=expanded._SOURCE_SCHEMA), source_path)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"source_id": source, "first_unsearchable_depth": 3 if bag == 102 else 0}
                for bag, source in by_bag.items()
            ],
            schema=expanded._COMPLETENESS_SCHEMA,
        ),
        complete_path,
    )
    sequence = encode_query_id(ids["VVV"], 2, 0)
    cached_sequence = encode_query_id(ids["KKK"], 2, 0)
    bag1 = encode_query_id(by_bag[101], 1, 0)
    bag3 = encode_query_id(by_bag[102], 3, 0)
    unsearchable = encode_query_id(by_bag[102], 3, 1)
    delta = [
        (sequence, "sequence", "VVN", 1),
        (bag1, "bag", "A[AG]", 1),
        (bag3, "bag", "AA[G]", 1),
        (unsearchable, "bag", "[GG]", 0),
    ]
    group_db = root / "queries.sqlite"
    with sqlite3.connect(group_db) as destination:
        destination.execute(
            "CREATE TABLE queries(query_id INTEGER PRIMARY KEY,kind TEXT,value TEXT,searchable INTEGER)"
        )
        destination.executemany("INSERT INTO queries VALUES(?,?,?,?)", delta)
    cached_path = root / "cached.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [{"expanded_query_id": cached_sequence, "old_query_id": 50}], schema=expanded._CACHED_SCHEMA
        ),
        cached_path,
    )
    group = {
        "group": 0,
        "_query_groups": 1,
        "database": identity(group_db),
        "query_coverage": query_coverage(group_db),
        "cached": identity(cached_path),
        "cached_rows": 1,
        "generated_counts": _counts([*delta, (cached_sequence, "sequence", "ACAC", 1)]),
    }
    hits = root / "expanded_hits.parquet"
    pq.write_table(
        pa.Table.from_pylist([_hit(sequence, 21, "v"), _hit(bag1, 21, "b1"), _hit(bag3, 11, "b3")], schema=HIT_SCHEMA),
        hits,
    )
    scan = {"shards": [{"reference": "uniref100", "output": identity(hits), "hit_count": 3}]}
    inputs = {
        "database": database,
        "base_scan": base_scan,
        "sources": source_path,
        "completeness": complete_path,
        "base": base,
    }
    return inputs, group, scan


def test_expanded_evidence_is_source_local_and_unions_all_observations(tmp_path):
    inputs, group, scan = _expanded_fixture(tmp_path)
    progress = queries._Progress(60)
    checks = serial._Identities()
    work = tmp_path / "work"
    work.mkdir()
    with concurrent._connect(work, 1, 1) as db:
        db.execute("CREATE TABLE reduction_stages(stage VARCHAR PRIMARY KEY,report VARCHAR)")
        expanded._stage(db, "baseline", lambda: expanded._baseline(db, inputs, checks, progress), progress)
        expanded._stage(db, "group0", lambda: expanded._group(db, group, scan, checks, progress), progress)
        attribution = serial.taxonomy_resolver(inputs["base"])
        results = {
            depth: expanded._write_depth(db, inputs["base"], depth, tmp_path / f"depth{depth}", attribution, progress)
            for depth in (0, 2, 3)
        }
        comparison = expanded._compare(db, results[0], results[3])
        by_depth = {
            depth: {
                "owners": {
                    row["owner_id"]: row
                    for row in pq.read_table(results[depth]["files"]["owner_outcomes.parquet"]["path"]).to_pylist()
                },
                "peptides": {
                    row["norm"]: row
                    for row in pq.read_table(results[depth]["files"]["peptide_maps.parquet"]["path"]).to_pylist()
                },
            }
            for depth in (0, 2, 3)
        }
    base, second, third = (by_depth[depth] for depth in (0, 2, 3))
    assert base["peptides"]["VVV"]["known_hit_lca"] == 10
    assert second["peptides"]["VVV"]["all_hit_lca"] == 2
    assert second["peptides"]["FFF"]["all_hit_lca"] == 11
    assert third["peptides"]["FFF"]["all_hit_lca"] == 11
    # Cached evidence is projected only onto its new source, not source owners
    # of the old query, and retains positive UHGP evidence from the baseline.
    assert not base["peptides"]["KKK"]["uniref_hit"]
    assert second["peptides"]["KKK"]["all_hit_lca"] == 21
    assert second["peptides"]["KKK"]["uhgp90_hit"]
    # Distinct bags remain observation-local; the norm sees their full union.
    assert second["owners"][1]["all_hit_lca"] == 2
    assert second["owners"][2]["all_hit_lca"] == 12
    assert second["peptides"]["AAA"]["all_hit_lca"] == 2
    assert third["owners"][1]["search_complete"]
    assert third["owners"][2]["bag_status"] == "searchable"
    assert third["owners"][2]["known_hit_lca"] == 10
    assert third["owners"][2]["uniref_hit"]
    assert not third["owners"][2]["search_complete"]
    assert third["owners"][2]["all_hit_lca"] is None
    assert third["peptides"]["AAA"]["known_hit_lca"] == 2
    assert third["peptides"]["AAA"]["all_hit_lca"] is None
    assert not third["owners"][5]["search_complete"]  # Original unsearchable bag remains incomplete.
    assert third["owners"][5]["uniref_hit"]
    assert third["owners"][10]["search_complete"]  # A different DDD observation has no bag.
    assert comparison["owners"]["rows"] == 13
    assert comparison["peptides"]["rows"] == 9
    assert comparison["peptides"]["fully_resolved_uniref_rescues"] == 1
    assert comparison["peptides"]["incomplete_uniref_rescues"] == 0
    assert comparison["peptides"]["search_became_incomplete"] == 1


def test_interrupted_group_rolls_back_and_can_resume_without_lost_evidence(tmp_path):
    inputs, group, scan = _expanded_fixture(tmp_path)
    progress = queries._Progress(60)
    checks = serial._Identities()
    work = tmp_path / "work"
    work.mkdir()
    with concurrent._connect(work, 1, 1) as db:
        db.execute("CREATE TABLE reduction_stages(stage VARCHAR PRIMARY KEY,report VARCHAR)")
        expanded._stage(db, "baseline", lambda: expanded._baseline(db, inputs, checks, progress), progress)

        def interrupt_after_projection():
            expanded._group(db, group, scan, checks, progress)
            raise RuntimeError("Interrupted before commit")

        with pytest.raises(RuntimeError):
            expanded._stage(db, "group0", interrupt_after_projection, progress)
        expanded._stage(db, "group0", lambda: expanded._group(db, group, scan, checks, progress), progress)
        result = expanded._write_depth(
            db,
            inputs["base"],
            2,
            tmp_path / "depth2",
            serial.taxonomy_resolver(inputs["base"]),
            progress,
        )
    peptides = {row["norm"]: row for row in pq.read_table(result["files"]["peptide_maps.parquet"]["path"]).to_pylist()}
    assert peptides["KKK"]["all_hit_lca"] == 21
    assert peptides["VVV"]["all_hit_lca"] == 2
    assert peptides["FFF"]["all_hit_lca"] == 11
