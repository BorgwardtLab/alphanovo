"""Owner-local native filtering and raw-taxon union regressions for bounded mapping."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import package_mapping_bounded_precursor as precursor
from experiments.metaproteomics_explorations import package_mapping_bounded_reduce as bounded
from experiments.metaproteomics_explorations import package_mapping_expanded_reduce as expanded
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations.package_mapping_expanded_rules import encode_query_id
from experiments.metaproteomics_explorations.package_mapping_scan import HIT_SCHEMA
from outputs import anchor_mapping_runner as runner
from tests.test_metaproteomics_package_reduce import _fixture, _hit


def _table(path, rows, schema):
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    return runner.identity(path)


def _inputs(root):
    prepared, scan = _fixture(root)
    base = runner.read_json(prepared / "PREPARATION.json")
    base_scan = runner.read_json(scan / "SCAN.json")
    owner_rows = pq.read_table(base["files"]["owners.parquet"]["path"]).to_pylist()
    norms = sorted({row["norm"] for row in owner_rows})
    catalog = pq.read_table(base["files"]["queries.parquet"]["path"]).to_pylist()
    owners = [(row["owner_id"], row["norm"]) for row in owner_rows]
    sources = [
        {"source_id": index, "kind": "sequence", "value": norm, "original_bag_query_id": None}
        for index, norm in enumerate(norms, 1)
    ]
    sources += [
        {
            "source_id": len(norms) + index,
            "kind": "bag",
            "value": query["value"],
            "original_bag_query_id": query["query_id"],
        }
        for index, query in enumerate((row for row in catalog if row["kind"] == "bag"), 1)
    ]
    by_value = {row["value"]: row["source_id"] for row in sources}
    by_bag = {row["original_bag_query_id"]: row["source_id"] for row in sources if row["kind"] == "bag"}
    preparation = {
        "sources": _table(root / "sources.parquet", sources, expanded._SOURCE_SCHEMA),
        "baseline_queries": _table(root / "baseline_queries.parquet", catalog, bounded._QUERY_SCHEMA),
        "bag_completeness": _table(
            root / "completeness.parquet",
            [
                {"source_id": source_id, "first_unsearchable_depth": 1 if bag == 102 else 0}
                for bag, source_id in by_bag.items()
            ],
            expanded._COMPLETENESS_SCHEMA,
        ),
        "sequence_groups": 1,
        "bag_groups": 8,
        "source_counts": {"sequence": len(norms), "bag": len(by_bag), "total": len(sources)},
    }
    # Same norm/form owners 1,2,11 have different observed neutral masses.
    # Owner 2 can accept a grown bag, but not its unfiltered baseline AAA hit.
    observed_sequences = {2: "ACAC", 3: "ACAC", 4: "ACAC", 12: "VVVV", 13: "ACAC"}
    window_rows = []
    for owner_id, norm in owners:
        mass = precursor.query_mass_options("sequence", observed_sequences.get(owner_id, norm), runner.mass_profile())[
            0
        ][0]
        windows = runner.precursor_windows(mass / runner.mass_profile()["SCALE"])
        row = {"owner_id": owner_id}
        for index, (lower, upper) in enumerate(windows):
            row[f"lower{index}"], row[f"upper{index}"] = lower, upper
        window_rows.append(row)
    windows = root / "windows.parquet"
    _table(windows, window_rows, precursor.OWNER_WINDOW_SCHEMA)
    return (
        {"files": base["files"], "base": base, "base_scan": base_scan, "preparation": preparation},
        windows,
        by_value,
        by_bag,
    )


def _group(root, group_id, kind, query_id, value, *, cached=False, taxids=(21,)):
    root.mkdir()
    query_path = root / "queries.parquet"
    _table(
        query_path,
        [] if cached else [{"query_id": query_id, "kind": kind, "value": value, "searchable": True}],
        queries.QUERY_SCHEMA,
    )
    group = {
        "group": group_id,
        "kind": kind,
        "queries": runner.identity(query_path),
        "cached": _table(
            root / "cached.parquet",
            [{"expanded_query_id": query_id, "old_query_id": 50}] if cached else [],
            expanded._CACHED_SCHEMA,
        ),
        "cached_rows": int(cached),
    }
    hits = [] if cached else [_hit(query_id, taxid, f"0/{index}") for index, taxid in enumerate(taxids)]
    raw = _table(root / "hits.parquet", hits, HIT_SCHEMA)
    scan = {
        "shards": [{"reference": "uniref100", "partition": 0, "output": raw, "hit_count": len(hits)}],
        "partition_counts": {"uniref100": 1},
    }
    return group, scan


def _run(root, *, cached):
    inputs, windows, by_value, by_bag = _inputs(root)
    sequence_id = encode_query_id(by_value["KKK"], 2, 0)
    sequence, sequence_scan = _group(root / "sequence", 0, "sequence", sequence_id, "ACAC", cached=cached)
    source = by_bag[102]
    bag_id = encode_query_id(source, 1, 0)
    bag_group = 1 + ((source - inputs["preparation"]["source_counts"]["sequence"] - 1) % 8)
    bag, bag_scan = _group(root / "bag", bag_group, "bag", bag_id, "AC[AC]", taxids=(21, 99))
    work = root / "work"
    work.mkdir()
    progress, checks = queries._Progress(60), serial._Identities()
    population = bounded._initialize(inputs, windows, work / "population", 1)
    baseline = bounded._candidate_stage(
        inputs,
        population,
        None,
        inputs["base_scan"],
        None,
        checks,
        progress,
        work / "baseline",
        work / "candidates" / "baseline",
        1,
    )
    stages = [baseline]
    for name, group, scan in (("sequence", sequence, sequence_scan), ("bag", bag, bag_scan)):
        stages.append(
            bounded._candidate_stage(
                inputs, population, group, scan, baseline, checks, progress, work / name, work / "candidates" / name, 1
            )
        )
    terminal = work / "terminal_accepted.parquet"
    _table(terminal, [], bounded._GROUP_EVIDENCE_SCHEMA)
    factored = bounded._factor_outputs(inputs, population, stages, terminal, work, 1, progress)
    output = root / "result"
    output.mkdir()
    report = bounded._write_outputs(inputs, factored, output, progress)
    owners = {
        row["owner_id"]: row for row in pq.read_table(report["files"]["owner_outcomes.parquet"]["path"]).to_pylist()
    }
    peptides = {row["norm"]: row for row in pq.read_table(report["files"]["peptide_maps.parquet"]["path"]).to_pylist()}
    memberships = pq.read_table(report["files"]["memberships.parquet"]["path"]).to_pylist()
    return owners, peptides, memberships


@pytest.mark.parametrize("cached", [False, True])
def test_all_modes_are_owner_filtered_before_taxa_union(tmp_path, cached):
    owners, peptides, memberships = _run(tmp_path, cached=cached)
    assert set(owners) == set(range(1, 14))
    assert set(peptides) == {"AAA", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "VVV", "KKK"}
    # Original bags remain observation local; no union of owners' windows.
    assert owners[1]["all_hit_lca"] == 11
    assert owners[11]["all_hit_lca"] == 11
    assert owners[2]["known_hit_lca"] == 21
    assert owners[2]["bag_status"] == "searchable"
    assert not owners[2]["search_complete"]
    assert owners[2]["invalid_taxid_count"] == 1
    assert owners[2]["all_hit_lca"] is None
    # Peptide evidence must union raw accepted taxa (11,21,99), not owner LCAs.
    assert peptides["AAA"]["known_hit_lca"] == 2
    assert peptides["AAA"]["invalid_taxid_count"] == 1
    assert not peptides["AAA"]["taxonomy_complete"]
    assert not peptides["AAA"]["search_complete"]
    # CAM/form candidates are attached only to the corresponding form, even
    # when another form's owner has the same precursor mass and norm.
    assert not owners[3]["uniref_hit"]
    assert owners[4]["all_hit_lca"] == 21
    assert owners[12]["all_hit_lca"] == 12  # Depth-one VVVV, not baseline exact VVV.
    assert owners[13]["all_hit_lca"] == 21  # Encoded sequence alias, cached or fresh.
    assert not owners[9]["uniref_hit"]  # HHH's unfiltered mass-swap hit is impossible.
    assert owners[5]["known_hit_lca"] == 11
    assert not owners[5]["search_complete"]
    assert owners[10]["all_hit_lca"] == 11
    assert owners[6]["status"] == "incomplete_search_no_known_hits"
    assert owners[8]["known_hit_lca"] == 11
    assert owners[8]["invalid_taxid_count"] == 3
    assert not owners[8]["taxonomy_complete"]
    assert owners[8]["all_hit_lca"] is None
    assert owners[7]["search_complete"]
    assert not owners[7]["uniref_hit"]
    assert {row["sample"] for row in memberships if row["norm"] == "AAA"} == {"s1", "s2"}


def test_cached_and_fresh_aliases_have_identical_canonical_outputs(tmp_path):
    fresh, cached = tmp_path / "fresh", tmp_path / "cached"
    fresh.mkdir()
    cached.mkdir()
    assert _run(fresh, cached=False) == _run(cached, cached=True)


def test_legacy_filter_excludes_other_depths_bags_and_source_groups(tmp_path):
    selected = encode_query_id(1, 2, 0)
    excluded = [encode_query_id(1, 3, 0), encode_query_id(2, 2, 0), encode_query_id(3, 2, 0)]
    path = tmp_path / "raw.parquet"
    raw = _table(
        path, [_hit(query_id, 11, f"0/{index}") for index, query_id in enumerate([selected, *excluded])], HIT_SCHEMA
    )
    scan = {
        "shards": [
            {
                "reference": "uniref100",
                "partition": 0,
                "output": raw,
                "hit_count": 4,
                "query_filter": {"depth": 2, "max_source_id": 2},
            }
        ]
    }
    report = bounded._candidate_evidence(
        scan,
        {"group": 0, "kind": "sequence"},
        {"sequence_groups": 2, "source_counts": {"sequence": 2}},
        serial._Identities(),
        queries._Progress(60),
        tmp_path / "work",
        1,
    )
    assert pq.read_table(report["evidence"]).to_pylist() == [
        {"query_id": selected, "reference": "uniref100", "taxid": 11}
    ]


def test_terminal_projection_never_admits_another_owners_unrestricted_taxa(tmp_path):
    routes = _table(
        tmp_path / "routes.parquet",
        [{"query_id": 8, "group_id": 2}, {"query_id": 9, "group_id": 3}],
        pa.schema([("query_id", pa.int64()), ("group_id", pa.int64())]),
    )
    evidence = tmp_path / "terminal.parquet"
    _table(evidence, [{"query_id": 8, "reference": "uniref100", "taxid": 21}], precursor.TERMINAL_EVIDENCE_SCHEMA)
    result = bounded._project_terminal([{"terminal_routes": Path(routes["path"])}], evidence, tmp_path, 1)
    assert pq.read_table(result).to_pylist() == [{"group_id": 2, "reference": "uniref100", "taxid": 21}]


def test_last_query_survives_file_batch_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(serial, "BATCH_SIZE", 2)
    last = serial.BATCH_SIZE + 1
    path = tmp_path / "queries.parquet"
    _table(
        path,
        [
            {"query_id": query_id, "kind": "sequence", "value": "GA" if query_id == last else "AA", "searchable": True}
            for query_id in range(1, last + 1)
        ],
        queries.QUERY_SCHEMA,
    )
    norm_path = tmp_path / "norm_queries.parquet"
    _table(
        norm_path,
        [{"query_id": query_id, "norm": "GA", "mode": "mass_swap"} for query_id in range(1, last + 1)],
        queries.NORM_QUERY_SCHEMA,
    )
    form_path = tmp_path / "form_queries.parquet"
    _table(form_path, [], queries.FORM_QUERY_SCHEMA)
    profile = runner.mass_profile()
    windows = runner.precursor_windows(precursor.query_mass_options("sequence", "GA", profile)[0][0] / profile["SCALE"])
    groups = tmp_path / "groups.parquet"
    row = {
        "group_id": 1,
        "norm": "GA",
        "form_id": 1,
        "bag_query_id": None,
        **{
            f"{name}{index}": value
            for index, window in enumerate(windows)
            for name, value in zip(("lower", "upper"), window, strict=True)
        },
    }
    _table(groups, [row], bounded._GROUP_WINDOW_SCHEMA)
    evidence = tmp_path / "evidence.parquet"
    _table(
        evidence,
        [{"query_id": query_id, "reference": "uniref100", "taxid": 12} for query_id in range(1, last + 1)],
        precursor.TERMINAL_EVIDENCE_SCHEMA,
    )
    inputs = {
        "files": {
            "queries.parquet": runner.identity(path),
            "norm_queries.parquet": runner.identity(norm_path),
            "form_queries.parquet": runner.identity(form_path),
        }
    }
    work = tmp_path / "work"
    work.mkdir()
    catalog = bounded._matched_catalog(inputs, None, evidence, None, work, 1)
    result = bounded._mass_routes(inputs, {"groups": groups}, catalog, None, work, 1, queries._Progress(60))
    assert pq.read_table(work / "routes.parquet").to_pylist() == [{"query_id": last, "group_id": 1, "route": 1}]
    assert pq.read_table(result["accepted"]).to_pylist() == [{"group_id": 1, "reference": "uniref100", "taxid": 12}]


def test_acetyl_required_owner_excludes_internal_hits_without_restricting_other_owners(tmp_path):
    inputs, windows, _, _ = _inputs(tmp_path)
    profile = runner.mass_profile()
    mass = precursor.query_mass_options("sequence", "AAA", profile)[0][0] + profile["ACETYLATION"]
    window_rows = pq.read_table(windows).to_pylist()
    for index, (lower, upper) in enumerate(runner.precursor_windows(mass / profile["SCALE"])):
        window_rows[0][f"lower{index}"], window_rows[0][f"upper{index}"] = lower, upper
    _table(windows, window_rows, precursor.OWNER_WINDOW_SCHEMA)
    reference = Path(inputs["base"]["references"]["uniref100"]["path"])
    reference.write_text(">repeated-protein-header TaxID=11\nMAAA\n>repeated-protein-header TaxID=12\nGAAA\n")
    inputs["base"]["references"]["uniref100"] = runner.identity(reference)
    hits = _table(
        tmp_path / "real_records.parquet",
        [_hit(1, 11, "0/0"), _hit(1, 12, "0/1")],
        HIT_SCHEMA,
    )
    scan = {
        "shards": [{"reference": "uniref100", "partition": 0, "output": hits, "hit_count": 2}],
        "partition_counts": {"uniref100": 1},
    }
    work, output, candidates = tmp_path / "work", tmp_path / "result", tmp_path / "candidates"
    work.mkdir()
    output.mkdir()
    progress = queries._Progress(60)
    population = bounded._initialize(inputs, windows, work / "population", 1)
    stage = bounded._candidate_stage(
        inputs, population, None, scan, None, serial._Identities(), progress, work / "baseline", candidates, 1
    )
    terminal = precursor.terminal_evidence(candidates, inputs["base"], work / "terminal", 1, 1)
    accepted = bounded._project_terminal([stage], terminal, work, 1)
    factored = bounded._factor_outputs(inputs, population, [stage], accepted, work, 1, progress)
    report = bounded._write_outputs(inputs, factored, output, progress)
    owners = {
        row["owner_id"]: row for row in pq.read_table(report["files"]["owner_outcomes.parquet"]["path"]).to_pylist()
    }
    peptides = {row["norm"]: row for row in pq.read_table(report["files"]["peptide_maps.parquet"]["path"]).to_pylist()}
    assert owners[1]["all_hit_lca"] == 11
    assert owners[11]["all_hit_lca"] == 10
    assert not owners[2]["uniref_hit"]
    assert peptides["AAA"]["known_hit_lca"] == 10


def test_candidate_factorization_deduplicates_cross_batch_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(serial, "BATCH_SIZE", 2)
    raw = _table(
        tmp_path / "raw.parquet",
        [_hit(1, 11, "0/0"), _hit(1, 11, "0/1"), _hit(1, 11, "0/2"), _hit(2, 12, "0/3")],
        HIT_SCHEMA,
    )
    scan = {"shards": [{"reference": "uniref100", "output": raw, "hit_count": 4}]}
    report = bounded._candidate_evidence(
        scan, None, {}, serial._Identities(), queries._Progress(60), tmp_path / "work", 1
    )
    assert report["raw_hit_count"] == 4
    assert report["distinct_candidate_evidence"] == 2
    assert pq.read_table(report["evidence"]).to_pylist() == [
        {"query_id": 1, "reference": "uniref100", "taxid": 11},
        {"query_id": 2, "reference": "uniref100", "taxid": 12},
    ]


def test_legacy_filter_validates_excluded_candidate_provenance(tmp_path):
    selected, excluded = encode_query_id(1, 2, 0), encode_query_id(1, 3, 0)
    broken = _hit(excluded, 11, "0/1")
    broken["header"] = ""
    raw = _table(tmp_path / "raw.parquet", [_hit(selected, 11, "0/0"), broken], HIT_SCHEMA)
    scan = {
        "shards": [
            {
                "reference": "uniref100",
                "output": raw,
                "hit_count": 2,
                "query_filter": {"depth": 2, "max_source_id": 1},
            }
        ]
    }
    with pytest.raises(ValueError, match="Missing candidate query/protein provenance"):
        bounded._candidate_evidence(
            scan,
            {"group": 0, "kind": "sequence"},
            {"sequence_groups": 1, "source_counts": {"sequence": 1}},
            serial._Identities(),
            queries._Progress(60),
            tmp_path / "work",
            1,
        )


@pytest.mark.parametrize("cached", [False, True])
def test_terminal_spool_preserves_witnesses_in_one_file_across_shards(tmp_path, monkeypatch, cached):
    monkeypatch.setattr(serial, "BATCH_SIZE", 2)
    first, second, other = _hit(1, 11, "0/0"), _hit(1, 11, "0/1"), _hit(2, 11, "0/2")
    last = _hit(1, 12, "1/0")
    raw = [
        _table(tmp_path / "first.parquet", [first, other, first, second, second], HIT_SCHEMA),
        _table(tmp_path / "second.parquet", [last, last], HIT_SCHEMA),
    ]
    scan = {
        "shards": [
            {"reference": "uniref100", "partition": partition, "output": path} for partition, path in enumerate(raw)
        ],
        "partition_counts": {"uniref100": 2},
    }
    selected = [101, 102] if cached else [1]
    destination = tmp_path / "spool"
    spool = tmp_path / "spool_queries.parquet"
    schema = pa.schema(
        [("raw_query_id", pa.int64()), ("query_id", pa.int64()), ("kind", pa.string()), ("value", pa.string())]
    )
    _table(
        spool,
        [{"raw_query_id": 1, "query_id": query_id, "kind": "sequence", "value": "GA"} for query_id in selected],
        schema,
    )
    report = bounded._spool_terminal(spool, scan, destination)
    assert report["rows"] == 3 * len(selected)
    assert len(report["files"]) == 1
    path = Path(report["files"][0]["path"])
    assert list(destination.iterdir()) == [path]
    expected = [
        {
            "reference": "uniref100",
            "partition": partition,
            "partitions": 2,
            "query_id": query_id,
            "record_id": hit["record_id"],
            "kind": "sequence",
            "value": "GA",
            "taxid": hit["taxid"],
            "protein_id": hit["protein_id"],
            "header": hit["header"],
        }
        for partition, hits in ((0, [first, second]), (1, [last]))
        for query_id in selected
        for hit in hits
    ]
    assert pq.read_table(path).to_pylist() == expected
