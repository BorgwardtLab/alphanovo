"""File stages preserve complete relations across small memory limits."""

import hashlib
import json
import os
import stat
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import file_relations as relations


def test_completed_directory_rebinds_manifest_dependencies_preserving_external_inputs(tmp_path):
    working = tmp_path / "private" / "family"
    working.mkdir(parents=True, mode=0o700)
    artifact = working / "panel.svg"
    artifact.write_text("editable artwork")

    def identity(path):
        return {
            "path": str(path),
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "mtime_ns": path.stat().st_mtime_ns,
        }

    external = {"path": "/read-only/evidence.parquet", "size": 42, "sha256": "historical"}
    native = working / "MAIN_ARTWORK.json"
    native.write_text(json.dumps({"status": "complete", "inputs": external, "outputs": [identity(artifact)]}))
    native.chmod(0o444)
    unchanged = working / "historical.json"
    unchanged.write_text('{"scientific_input": "external"}\n')
    unchanged.chmod(0o444)
    complete = working / "COMPLETE.json"
    complete.write_text(json.dumps({"status": "complete", "manifest": identity(native)}))
    before = {p.name: p.read_bytes() for p in working.iterdir()}
    destination = tmp_path / "published" / "family"
    result = relations.publish_completed_directory(working, destination)
    published = json.loads((destination / "MAIN_ARTWORK.json").read_text())
    marker = json.loads((destination / "COMPLETE.json").read_text())
    assert published["inputs"] == external
    assert published["outputs"] == [identity(destination / "panel.svg")]
    assert marker["manifest"] == identity(destination / "MAIN_ARTWORK.json")
    assert result["completion"] == identity(destination / "COMPLETE.json")
    assert result["files"] == 4
    assert result["rebound_manifests"] == 3
    assert (destination / "historical.json").read_bytes() == unchanged.read_bytes()
    assert stat.S_IMODE((destination / "MAIN_ARTWORK.json").stat().st_mode) == 0o444
    assert {p.name: p.read_bytes() for p in working.iterdir()} == before
    with pytest.raises(FileExistsError):
        relations.publish_completed_directory(working, destination)


@pytest.mark.parametrize("problem", ["changed", "cycle", "incomplete"])
def test_completed_directory_rejects_invalid_family_without_publishing(tmp_path, problem):
    working = tmp_path / "private"
    working.mkdir(mode=0o700)
    marker = working / "COMPLETE.json"
    value = {"status": "complete"}
    if problem == "changed":
        data = working / "data.txt"
        data.write_text("changed")
        value["output"] = {"path": str(data), "size": data.stat().st_size, "sha256": "wrong"}
    elif problem == "cycle":
        value["self"] = str(marker)
    else:
        value["status"] = "running"
    marker.write_text(json.dumps(value))
    destination = tmp_path / "published"
    with pytest.raises(ValueError):
        relations.publish_completed_directory(working, destination)
    assert not destination.exists()


@pytest.fixture
def relation_factory(tmp_path):
    def make(name, rows, schema, keys):
        return relations.sort_relation(
            [pa.RecordBatch.from_pylist(rows, schema=schema)],
            schema,
            keys,
            tmp_path / name,
            memory_bytes=8192,
            fan_in=3,
        )

    return make


def test_multirun_sort_retains_duplicates_nulls_and_projects_columns(tmp_path, relation_factory):
    schema = pa.schema([("query", pa.int64()), ("source", pa.string()), ("unused", pa.bool_())])
    rows = [
        {"query": i % 13 if i % 17 else None, "source": str(i % 43), "unused": bool(i % 2)}
        for i in reversed(range(1000))
    ]
    ordered = relation_factory("all.parquet", rows, schema, ("query", "source"))
    observed = list(relations.scan_rows(ordered))
    assert Counter(tuple(row.values()) for row in observed) == Counter(tuple(row.values()) for row in rows)
    assert observed == sorted(observed, key=lambda row: (row["query"] is None, row["query"], row["source"]))
    projected = pa.schema([schema.field("query"), schema.field("source")])
    unique = relations.external_sort(
        ordered,
        tmp_path / "unique.parquet",
        projected.names,
        schema=projected,
        memory_bytes=8192,
        unique=True,
        fan_in=3,
    )
    assert {tuple(row.values()) for row in relations.scan_rows(unique)} == {
        (row["query"], row["source"]) for row in rows
    }
    assert unique.rows == len({(row["query"], row["source"]) for row in rows})


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("unsigned", [False, True])
def test_numeric_pair_sort_preserves_full_integer_domain_and_nulls(tmp_path, threads, unsigned):
    dtype = pa.uint64() if unsigned else pa.int64()
    boundary = [0, 1, 2**31, 2**32 - 1, 2**32, 2**63 - 1]
    boundary += [2**63, 2**64 - 1] if unsigned else [-(2**63), -1]
    schema = pa.schema([("query", dtype), ("taxon", dtype)])
    rows = [{"query": q, "taxon": t} for q in boundary for t in reversed(boundary)]
    rows += [{"query": None, "taxon": 0}, {"query": 0, "taxon": None}, {"query": None, "taxon": None}]
    rows = list(reversed(rows * 12))
    relation = relations.sort_relation(
        (pa.RecordBatch.from_pylist(rows[start : start + 17], schema=schema) for start in range(0, len(rows), 17)),
        schema,
        ("query", "taxon"),
        tmp_path / "pairs.parquet",
        memory_bytes=8192,
        fan_in=3,
        unique=True,
        threads=threads,
    )
    actual = [tuple(row.values()) for row in relations.scan_rows(relation)]
    expected = sorted(
        {tuple(row.values()) for row in rows},
        key=lambda pair: ((pair[0] is None, pair[0]), (pair[1] is None, pair[1])),
    )
    assert actual == expected
    assert relation.rows == len(expected)


@pytest.mark.parametrize("threads", [1, 3])
def test_packed_pair_sort_keeps_unsigned_order_and_all_occurrences(tmp_path, threads):
    schema = pa.schema([("query", pa.int64()), ("taxon", pa.int64()), ("owner", pa.string())])
    boundary = [0, 1, 2**31, 2**32 - 1]
    rows = [{"query": boundary[i % 4], "taxon": boundary[(i // 4) % 4], "owner": str(i)} for i in reversed(range(1000))]
    result = relations.sort_relation(
        [pa.RecordBatch.from_pylist(rows, schema=schema)],
        schema,
        ("query", "taxon"),
        tmp_path / "owners.parquet",
        memory_bytes=8192,
        fan_in=3,
        threads=threads,
    )
    actual = list(relations.scan_rows(result))
    assert Counter(tuple(row.values()) for row in actual) == Counter(tuple(row.values()) for row in rows)
    assert [(row["query"], row["taxon"]) for row in actual] == sorted((row["query"], row["taxon"]) for row in rows)


def test_parallel_sort_failure_finishes_workers_and_keeps_previous_output(tmp_path, monkeypatch):
    schema = pa.schema([("query", pa.int64()), ("taxon", pa.int64())])
    output = tmp_path / "result.parquet"
    output.write_bytes(b"previous generation")
    shutdown = []
    actual_shutdown = relations.ThreadPoolExecutor.shutdown

    def finish(pool, *args, **kwargs):
        actual_shutdown(pool, *args, **kwargs)
        shutdown.append(all(not thread.is_alive() for thread in pool._threads))

    def batches():
        for _ in range(10):
            yield pa.record_batch([pa.array(range(100)), pa.array(range(100))], schema=schema)
        raise RuntimeError("input reader failed")

    monkeypatch.setattr(relations.ThreadPoolExecutor, "shutdown", finish)
    with pytest.raises(RuntimeError, match="input reader failed"):
        relations.sort_relation(
            batches(), schema, ("query", "taxon"), output, memory_bytes=8192, threads=3, scratch_root=tmp_path
        )
    assert shutdown == [True]
    assert output.read_bytes() == b"previous generation"
    assert not list(tmp_path.glob("metaproteomics-sort-*"))


def test_boolean_runs_reserve_memory_for_int64_sort_indices(tmp_path, monkeypatch):
    schema = pa.schema([("complete", pa.bool_())])
    table = pa.table({"complete": [False, True] * 5000}, schema=schema)
    budget, observed = 8192, []
    original = relations._sort_indices

    def check_payload(table, keys):
        assert len(table) * 8 <= budget
        observed.append(len(table))
        return original(table, keys)

    monkeypatch.setattr(relations, "_sort_indices", check_payload)
    result = relations.sort_relation(
        [table], schema, ("complete",), tmp_path / "boolean.parquet", memory_bytes=budget, threads=2
    )
    assert observed
    assert result.rows == 10000
    assert [row["complete"] for row in relations.scan_rows(result)] == [False] * 5000 + [True] * 5000


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "left_semi", "left_anti"])
@pytest.mark.parametrize("nulls_equal", [False, True])
def test_join_preserves_occurrences_and_unmatched_owners(relation_factory, how, nulls_equal):
    left_schema = pa.schema([("query", pa.int64()), ("owner", pa.string())])
    right_schema = pa.schema([("query", pa.int64()), ("taxon", pa.string())])
    left_rows = [{"query": i % 23, "owner": f"owner{i}"} for i in range(80)] + [
        {"query": None, "owner": "null-owner"},
        {"query": -1, "owner": "absent"},
    ]
    right_rows = [{"query": i % 27, "taxon": f"taxon{i}"} for i in range(95)] + [{"query": None, "taxon": "null-taxon"}]
    left = relation_factory("owners.parquet", left_rows, left_schema, ("query",))
    right = relation_factory("hits.parquet", right_rows, right_schema, ("query",))
    schema = (
        left_schema if how in {"left_semi", "left_anti"} else pa.schema([*left_schema, right_schema.field("taxon")])
    )
    actual = [
        tuple(row.values())
        for batch in relations.merge_join(
            left, right, ("query",), ("query",), schema, how=how, memory_bytes=8192, nulls_equal=nulls_equal
        )
        for row in batch.to_pylist()
    ]
    expected, matched_right = [], set()
    for lrow in left_rows:
        matches = [
            i
            for i, rrow in enumerate(right_rows)
            if lrow["query"] == rrow["query"] and (nulls_equal or lrow["query"] is not None)
        ]
        matched_right.update(matches)
        if (how == "left_semi" and matches) or (how == "left_anti" and not matches):
            expected.append((lrow["query"], lrow["owner"]))
        elif how not in {"left_semi", "left_anti"}:
            expected.extend((lrow["query"], lrow["owner"], right_rows[i]["taxon"]) for i in matches)
            if not matches and how in {"left", "outer"}:
                expected.append((lrow["query"], lrow["owner"], None))
    if how in {"right", "outer"}:
        expected.extend(
            (row["query"], None, row["taxon"]) for i, row in enumerate(right_rows) if i not in matched_right
        )
    assert Counter(actual) == Counter(expected)


def test_oversized_equal_key_group_is_exhaustive(relation_factory):
    left_schema = pa.schema([("query", pa.int64()), ("owner", pa.int64())])
    right_schema = pa.schema([("query", pa.int64()), ("occurrence", pa.int64())])
    left = relation_factory("left.parquet", [{"query": 1, "owner": i} for i in range(100)], left_schema, ("query",))
    right = relation_factory(
        "right.parquet", [{"query": 1, "occurrence": i} for i in range(120)], right_schema, ("query",)
    )
    schema = pa.schema([*left_schema, right_schema.field("occurrence")])
    actual = [
        (row["owner"], row["occurrence"])
        for batch in relations.merge_join(left, right, ("query",), ("query",), schema, memory_bytes=8192)
        for row in batch.to_pylist()
    ]
    assert Counter(actual) == Counter((owner, occurrence) for owner in range(100) for occurrence in range(120))


def test_null_safe_boolean_owner_signatures_keep_false_and_null_distinct(relation_factory):
    left_schema = pa.schema([("terminal", pa.bool_()), ("owner", pa.string())])
    right_schema = pa.schema([("terminal", pa.bool_()), ("occurrence", pa.string())])
    left = relation_factory(
        "owners.parquet",
        [{"terminal": value, "owner": str(value)} for value in (None, False, True)],
        left_schema,
        ("terminal",),
    )
    right = relation_factory(
        "occurrences.parquet",
        [{"terminal": value, "occurrence": str(value)} for value in (None, False, True)],
        right_schema,
        ("terminal",),
    )
    output_schema = pa.schema([*left_schema, right_schema.field("occurrence")])
    rows = [
        row
        for batch in relations.merge_join(
            left, right, ("terminal",), ("terminal",), output_schema, memory_bytes=8192, nulls_equal=True
        )
        for row in batch.to_pylist()
    ]
    assert len(rows) == 3
    assert all(row["owner"] == row["occurrence"] == str(row["terminal"]) for row in rows)


def test_numeric_lookup_retrieves_duplicate_keys_across_row_groups(tmp_path):
    schema = pa.schema([("query", pa.int64()), ("occurrence", pa.int64())])
    path = tmp_path / "hits.parquet"
    relations.write_rows(path, schema, ({"query": i // 3, "occurrence": i} for i in range(65541)), batch_size=2048)
    assert pq.ParquetFile(path).num_row_groups == 2
    descriptor = relations.build_lookup(path, "query", tmp_path / "lookup")
    rows = [
        row
        for batch in relations.lookup_rows(path, "query", [1, 1, 21845, 99999], index=descriptor)
        for row in batch.to_pylist()
    ]
    assert [row["occurrence"] for row in rows] == [3, 4, 5, 65535, 65536, 65537]


def test_empty_relations_and_failed_sort_do_not_create_false_rows(tmp_path):
    schema = pa.schema([("query", pa.float64())])
    empty = relations.sort_relation((), schema, ("query",), tmp_path / "empty.parquet", memory_bytes=8192)
    assert empty.rows == 0
    assert list(relations.scan_rows(empty)) == []
    assert list(relations.scan_batches(empty)) == []
    with pytest.raises(ValueError, match="NaN"):
        relations.sort_relation(
            [pa.record_batch([pa.array([float("nan")])], schema=schema)],
            schema,
            ("query",),
            tmp_path / "failed.parquet",
            memory_bytes=8192,
        )
    assert not (tmp_path / "failed.parquet").exists()


@pytest.mark.parametrize("fail_copy", [False, True])
def test_cross_filesystem_publication_is_private_and_keeps_existing_bytes_on_copy_failure(
    tmp_path, monkeypatch, fail_copy
):
    source, output = tmp_path / "completed-source", tmp_path / "published"
    source.write_bytes(b"new complete generation")
    output.write_bytes(b"previous complete generation")
    actual_stat = Path.stat
    actual_copy = relations.shutil.copyfileobj

    def different_source_device(path, *args, **kwargs):
        result = actual_stat(path, *args, **kwargs)
        if path == source:
            fields = list(result)
            fields[2] += 1
            return os.stat_result(fields)
        return result

    def check_private_copy(reader, writer, *args, **kwargs):
        directory = Path(writer.name).parent
        assert directory.parent == output.parent
        assert stat.S_IMODE(actual_stat(directory).st_mode) == 0o700
        assert output.read_bytes() == b"previous complete generation"
        if fail_copy:
            writer.write(b"partial")
            raise OSError("interrupted completed-file publication")
        return actual_copy(reader, writer, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", different_source_device)
    monkeypatch.setattr(relations.shutil, "copyfileobj", check_private_copy)
    if fail_copy:
        with pytest.raises(OSError, match="interrupted"):
            relations._publish(source, output)
        assert output.read_bytes() == b"previous complete generation"
    else:
        relations._publish(source, output)
        assert output.read_bytes() == b"new complete generation"
    assert not list(tmp_path.glob(".metaproteomics-publish-*"))
