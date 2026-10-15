"""Consumer-visible expanded evidence, ownership and completeness regressions."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import package_mapping_expanded as expanded_workflow
from experiments.metaproteomics_explorations import package_mapping_expanded_prepare as prepare_io
from experiments.metaproteomics_explorations import package_mapping_expanded_reduce as expanded
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations.package_mapping_expanded_rules import encode_query_id
from experiments.metaproteomics_explorations.package_mapping_scan import HIT_SCHEMA, query_coverage
from outputs.anchor_mapping_runner import identity, read_json
from tests.test_metaproteomics_package_bounded_prepare import build_immutable_fixture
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
    link_path = Path(base["files"]["norm_queries.parquet"]["path"])
    links = pq.read_table(link_path).to_pylist()
    links.append({"norm": "FFF", "query_id": 8, "mode": "mass_swap"})
    pq.write_table(pa.Table.from_pylist(links, schema=queries.NORM_QUERY_SCHEMA), link_path)
    base["files"]["norm_queries.parquet"] = identity(link_path)
    rows = [
        ("sequence", norm, None)
        for norm in sorted({row["norm"] for row in pq.read_table(base["files"]["owners.parquet"]["path"]).to_pylist()})
    ]
    rows += [
        ("bag", row["value"], row["query_id"])
        for row in pq.read_table(base["files"]["queries.parquet"]["path"]).to_pylist()
        if row["kind"] == "bag"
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
    group_queries = root / "queries.parquet"
    delta = [(query_id, kind, value, bool(searchable)) for query_id, kind, value, searchable in sorted(delta)]
    pq.write_table(prepare_io._table(delta, prepare_io.QUERY_SCHEMA), group_queries)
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
        "queries": identity(group_queries),
        "query_coverage": query_coverage(group_queries),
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
        "files": base["files"],
        "base_scan": base_scan,
        "sources": source_path,
        "completeness": complete_path,
        "base": base,
        "preparation": {"source_counts": {"sequence": len(ids) - len(by_bag), "bag": len(by_bag), "total": len(ids)}},
    }
    return inputs, group, scan


def test_expanded_evidence_is_source_local_and_unions_all_observations(tmp_path):
    inputs, group, scan = _expanded_fixture(tmp_path)
    progress = queries._Progress(60)
    checks = serial._Identities()
    work = tmp_path / "work"
    work.mkdir()
    baseline = expanded._stage(
        work, "baseline", lambda: expanded._baseline(inputs, checks, work / "baseline", progress, 1), progress
    )
    projected = expanded._stage(
        work,
        "group0",
        lambda: expanded._group(group, scan, inputs, baseline, checks, work / "group", progress, 1),
        progress,
    )
    results = {
        depth: expanded._write_depth(
            inputs, baseline, [projected], depth, tmp_path / f"depth{depth}", work / f"depth{depth}", 1, progress
        )
        for depth in (0, 2, 3)
    }
    comparison = expanded._compare(results[0], results[3])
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
    for transition in comparison["peptides"]["status_transitions"]:
        assert type(transition["before_search_complete"]) is bool
        assert type(transition["after_taxonomy_complete"]) is bool


def test_public_expanded_scan_reduction_keeps_depth_specific_taxa_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "expanded-reduction-fixture")
    source = build_immutable_fixture(tmp_path / "inputs")
    prepared, scanned, output = (tmp_path / name for name in ("preparation", "scan", "reduction"))
    preparation = prepare_io.prepare(source, prepared, workers=1, query_groups=1, memory_gb=1)
    scan = expanded_workflow.scan(prepared, scanned, workers=1, concurrent_groups=1)
    reduced = expanded.reduce(prepared, scanned, output, tmp_path / "scratch", threads=1, memory_gb=1)
    assert scan["complete"]
    assert reduced["complete"]
    assert reduced["population"] == preparation["population"]
    assert reduced["cached_aliases"] > 0
    for depth, expected_lca in ((2, 21), (3, 2)):
        files = reduced["depths"][f"depth{depth}"]["files"]
        owners = pq.read_table(files["owner_outcomes.parquet"]["path"]).to_pylist()
        assert len(owners) == preparation["population"]["owners"]
        assert all(row["population_coverage_complete"] for row in owners)
        peptides = {row["norm"]: row for row in pq.read_table(files["peptide_maps.parquet"]["path"]).to_pylist()}
        assert peptides["NNN"]["uniref_hit"]
        assert peptides["NNN"]["all_hit_lca"] == expected_lca
        assert peptides["NNN"]["search_complete"]
    comparison = read_json(reduced["comparison"]["path"])
    assert comparison["depth2_to_depth3"]["owners"]["rows"] == preparation["population"]["owners"]
    assert comparison["depth2_to_depth3"]["peptides"]["rows"] == preparation["population"]["norms"]
    assert expanded.reduce(prepared, scanned, output, tmp_path / "scratch", threads=1, memory_gb=1) == reduced


def test_interrupted_group_can_resume_without_lost_evidence(tmp_path):
    inputs, group, scan = _expanded_fixture(tmp_path)
    progress, checks = queries._Progress(60), serial._Identities()
    work = tmp_path / "work"
    baseline = expanded._stage(
        work, "baseline", lambda: expanded._baseline(inputs, checks, work / "baseline", progress, 1), progress
    )

    def interrupt_after_projection():
        expanded._group(group, scan, inputs, baseline, checks, work / "group", progress, 1)
        raise RuntimeError("Interrupted before publication")

    with pytest.raises(RuntimeError):
        expanded._stage(work, "group0", interrupt_after_projection, progress)
    assert not (work / "group0.json").exists()
    projected = expanded._stage(
        work,
        "group0",
        lambda: expanded._group(group, scan, inputs, baseline, checks, work / "group", progress, 1),
        progress,
    )
    result = expanded._write_depth(inputs, baseline, [projected], 2, tmp_path / "depth2", work / "depth2", 1, progress)
    peptides = {row["norm"]: row for row in pq.read_table(result["files"]["peptide_maps.parquet"]["path"]).to_pylist()}
    assert peptides["KKK"]["all_hit_lca"] == 21
    assert peptides["VVV"]["all_hit_lca"] == 2
    assert peptides["FFF"]["all_hit_lca"] == 11


def test_reopened_checkpoint_resumes_immutable_file_evidence(tmp_path):
    inputs, group, scan = _expanded_fixture(tmp_path)
    progress, checks = queries._Progress(60), serial._Identities()
    work = tmp_path / "work"
    before = {name: identity(record["path"]) for name, record in inputs["files"].items()}
    expanded._stage(
        work, "baseline", lambda: expanded._baseline(inputs, checks, work / "baseline", progress, 1), progress
    )
    baseline = expanded._stage(work, "baseline", lambda: pytest.fail("Committed baseline was repeated"), progress)
    projected = expanded._stage(
        work,
        "group0",
        lambda: expanded._group(group, scan, inputs, baseline, checks, work / "group", progress, 1),
        progress,
    )
    result = expanded._write_depth(inputs, baseline, [projected], 2, tmp_path / "depth2", work / "depth2", 1, progress)
    peptides = {row["norm"]: row for row in pq.read_table(result["files"]["peptide_maps.parquet"]["path"]).to_pylist()}
    assert peptides["VVV"]["all_hit_lca"] == 2
    assert peptides["KKK"]["uhgp90_hit"]
    assert {name: identity(record["path"]) for name, record in inputs["files"].items()} == before


def test_comparison_rejects_changed_membership_multiplicity(tmp_path, comparison_exports):
    before = comparison_exports
    after = {**before, "files": dict(before["files"])}
    members = pq.read_table(before["files"]["memberships.parquet"]["path"])
    changed = tmp_path / "changed_memberships.parquet"
    pq.write_table(pa.concat_tables([members, members.slice(0, 1)]), changed)
    after["files"]["memberships.parquet"] = identity(changed)
    with pytest.raises(ValueError, match="membership population changed"):
        expanded._compare(before, after)


@pytest.fixture
def comparison_exports(tmp_path):
    inputs, _, _ = _expanded_fixture(tmp_path)
    progress, checks = queries._Progress(60), serial._Identities()
    work = tmp_path / "work"
    work.mkdir()
    baseline = expanded._baseline(inputs, checks, work / "baseline", progress, 1)
    return expanded._write_depth(inputs, baseline, [], 0, tmp_path / "baseline", work / "depth0", 1, progress)


def test_comparison_preserves_duplicate_membership_states_across_batches(tmp_path, monkeypatch, comparison_exports):
    monkeypatch.setattr(serial, "BATCH_SIZE", 2)
    before, after = [], []
    for values, destination in (
        ([True, True, True, False, False, False], before),
        ([False, False, False, True, True, True], after),
    ):
        destination.extend({"sample": "s1", "norm": "AAA", "catalogue": value, "appended": False} for value in values)
        destination.append({"sample": "s2", "norm": "AAA", "catalogue": True, "appended": True})
    reports = []
    for name, rows, group_size in (("before", before, 2), ("after", after, 3)):
        path = tmp_path / f"{name}_memberships.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=serial.MEMBERSHIP_SCHEMA), path, row_group_size=group_size)
        report = {**comparison_exports, "files": dict(comparison_exports["files"])}
        report["files"]["memberships.parquet"] = identity(path)
        reports.append(report)
    result = expanded._compare(*reports)
    assert result["owners"]["rows"] == 13
    assert result["owners"]["known_hit_lca_changed"] == 0
    assert result["peptides"]["uniref_rescues"] == 0


def test_comparison_rejects_changed_membership_states_at_same_row_count(tmp_path, monkeypatch, comparison_exports):
    monkeypatch.setattr(serial, "BATCH_SIZE", 2)
    reports = []
    for name, values in (("before", [True, True, False, False]), ("after", [True, True, True, False])):
        rows = [{"sample": "s1", "norm": "AAA", "catalogue": value, "appended": False} for value in values]
        path = tmp_path / f"{name}_memberships.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=serial.MEMBERSHIP_SCHEMA), path, row_group_size=3)
        report = {**comparison_exports, "files": dict(comparison_exports["files"])}
        report["files"]["memberships.parquet"] = identity(path)
        reports.append(report)
    with pytest.raises(ValueError, match="membership population changed"):
        expanded._compare(*reports)


def test_comparison_aligns_independent_batches_and_row_groups(tmp_path, monkeypatch, comparison_exports):
    expected = expanded._compare(comparison_exports, comparison_exports)
    reports = []
    for name, group_size in (("split_before", 2), ("split_after", 5)):
        directory = tmp_path / name
        directory.mkdir()
        report = {**comparison_exports, "files": {}}
        for filename, record in comparison_exports["files"].items():
            path = directory / filename
            pq.write_table(pq.read_table(record["path"]), path, row_group_size=group_size)
            report["files"][filename] = identity(path)
        reports.append(report)
    original = pq.ParquetFile

    def independently_batched(path):
        parquet = original(path)
        reader = parquet.iter_batches

        def batches(**options):
            options["batch_size"] = 2 if Path(path).parent.name == "split_before" else 3
            return reader(**options)

        parquet.iter_batches = batches
        return parquet

    monkeypatch.setattr(pq, "ParquetFile", independently_batched)
    assert expanded._compare(*reports) == expected


@pytest.mark.parametrize(
    ("filename", "schema"),
    [("owner_outcomes.parquet", serial.OWNER_SCHEMA), ("peptide_maps.parquet", serial.PEPTIDE_SCHEMA)],
)
def test_comparison_rejects_duplicate_population_keys(tmp_path, comparison_exports, filename, schema):
    original = pq.read_table(comparison_exports["files"][filename]["path"])
    path = tmp_path / filename
    pq.write_table(pa.concat_tables([original, original.slice(original.num_rows - 1, 1)]).cast(schema), path)
    repeated = {**comparison_exports, "files": dict(comparison_exports["files"])}
    repeated["files"][filename] = identity(path)
    with pytest.raises(ValueError, match="Duplicate output population key"):
        expanded._compare(repeated, repeated)


@pytest.mark.parametrize(("field", "value"), [("sample", "changed-sample"), ("bag_query_id", None)])
def test_comparison_rejects_changed_nullable_owner_metadata(tmp_path, comparison_exports, field, value):
    original = pq.read_table(comparison_exports["files"]["owner_outcomes.parquet"]["path"]).to_pylist()
    original[0][field] = value
    path = tmp_path / "changed_owners.parquet"
    pq.write_table(pa.Table.from_pylist(original, schema=serial.OWNER_SCHEMA), path)
    changed = {**comparison_exports, "files": dict(comparison_exports["files"])}
    changed["files"]["owner_outcomes.parquet"] = identity(path)
    with pytest.raises(ValueError, match="ownership or cohort denominators"):
        expanded._compare(comparison_exports, changed)


def test_comparison_rejects_unordered_population_exports(tmp_path, comparison_exports):
    rows = pq.read_table(comparison_exports["files"]["owner_outcomes.parquet"]["path"]).to_pylist()
    path = tmp_path / "unordered_owners.parquet"
    pq.write_table(pa.Table.from_pylist(list(reversed(rows)), schema=serial.OWNER_SCHEMA), path)
    unordered = {**comparison_exports, "files": dict(comparison_exports["files"])}
    unordered["files"]["owner_outcomes.parquet"] = identity(path)
    with pytest.raises(ValueError, match="population keys are not ordered"):
        expanded._compare(unordered, unordered)
