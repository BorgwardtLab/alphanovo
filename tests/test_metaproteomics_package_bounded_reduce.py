"""Owner-local native filtering and raw-taxon union regressions for bounded mapping."""

import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import package_mapping_bounded_precursor as precursor
from experiments.metaproteomics_explorations import package_mapping_bounded_reduce as bounded
from experiments.metaproteomics_explorations import package_mapping_expanded_reduce as expanded
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_reduce_concurrent as concurrent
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
    database = Path(base["database"]["path"])
    with sqlite3.connect(database) as source:
        norms = [row[0] for row in source.execute("SELECT DISTINCT norm FROM owners ORDER BY norm")]
        catalog = [
            dict(zip(bounded._QUERY_SCHEMA.names, row, strict=True))
            for row in source.execute("SELECT query_id,kind,value,searchable FROM queries ORDER BY query_id")
        ]
        owners = list(source.execute("SELECT owner_id,norm FROM owners ORDER BY owner_id"))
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
        "source_counts": {"sequence": len(norms)},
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
        {"database": database, "base": base, "base_scan": base_scan, "preparation": preparation},
        windows,
        by_value,
        by_bag,
    )


def _group(root, group_id, kind, query_id, value, *, cached=False, taxids=(21,)):
    root.mkdir()
    database = root / "queries.sqlite"
    with sqlite3.connect(database) as source:
        source.execute("CREATE TABLE queries(query_id INTEGER PRIMARY KEY,kind TEXT,value TEXT,searchable INTEGER)")
        if not cached:
            source.execute("INSERT INTO queries VALUES(?,?,?,1)", (query_id, kind, value))
    group = {
        "group": group_id,
        "kind": kind,
        "database": runner.identity(database),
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
    with concurrent._connect(work, 1, 1) as db:
        db.execute("CREATE TABLE reduction_stages(stage VARCHAR PRIMARY KEY,report VARCHAR)")
        expanded._stage(db, "population", lambda: bounded._initialize(db, inputs, windows), progress)
        for name, group, scan in (
            ("baseline", None, inputs["base_scan"]),
            ("sequence", sequence, sequence_scan),
            ("bag", bag, bag_scan),
        ):
            expanded._stage(
                db,
                name,
                lambda group=group, scan=scan, name=name: bounded._candidate_stage(
                    db, inputs, group, scan, checks, progress, work / name
                ),
                progress,
            )
        bounded._factor_outputs(db)
        output = root / "result"
        output.mkdir()
        report = bounded._write_outputs(db, inputs["base"], output, progress)
        owners = {
            row["owner_id"]: row for row in pq.read_table(report["files"]["owner_outcomes.parquet"]["path"]).to_pylist()
        }
        peptides = {
            row["norm"]: row for row in pq.read_table(report["files"]["peptide_maps.parquet"]["path"]).to_pylist()
        }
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
    with concurrent._connect(tmp_path, 1, 1) as db:
        bounded._candidate_evidence(
            db,
            scan,
            {"group": 0, "kind": "sequence"},
            {"sequence_groups": 2, "source_counts": {"sequence": 2}},
            serial._Identities(),
            queries._Progress(60),
        )
        assert db.execute("SELECT query_id,reference,taxid FROM stage_evidence").fetchall() == [
            (selected, "uniref100", 11)
        ]


def test_terminal_projection_never_admits_another_owners_unrestricted_taxa(tmp_path):
    with concurrent._connect(tmp_path, 1, 1) as db:
        db.execute("CREATE TABLE accepted_evidence(owner_id BIGINT,reference VARCHAR,taxid BIGINT)")
        db.execute("INSERT INTO accepted_evidence VALUES(1,'uniref100',11),(1,'uniref100',21)")
        db.execute("CREATE TABLE terminal_routes(query_id BIGINT,owner_id BIGINT)")
        db.execute("INSERT INTO terminal_routes VALUES(8,2),(9,3)")
        evidence = tmp_path / "terminal.parquet"
        _table(evidence, [{"query_id": 8, "reference": "uniref100", "taxid": 21}], precursor.TERMINAL_EVIDENCE_SCHEMA)
        bounded._project_terminal(db, evidence)
        assert db.execute("SELECT owner_id,taxid FROM accepted_evidence ORDER BY 1,2").fetchall() == [
            (1, 11),
            (1, 21),
            (2, 21),
        ]


def test_last_query_survives_transactional_batch_boundaries(tmp_path):
    last = serial.BATCH_SIZE + 1
    database = tmp_path / "queries.sqlite"
    with sqlite3.connect(database) as source:
        source.execute("CREATE TABLE queries(query_id INTEGER PRIMARY KEY,kind TEXT,value TEXT,searchable INTEGER)")
        source.executemany(
            "INSERT INTO queries VALUES(?,'sequence',?,1)",
            ((query_id, "GA" if query_id == last else "AA") for query_id in range(1, last + 1)),
        )
    profile = runner.mass_profile()
    mass = precursor.query_mass_options("sequence", "GA", profile)[0][0]
    windows = runner.precursor_windows(mass / profile["SCALE"])
    with concurrent._connect(tmp_path, 1, 1) as db:
        db.execute("BEGIN TRANSACTION")
        db.execute("""CREATE SCHEMA prepared;
            CREATE TABLE prepared.owners(owner_id BIGINT,norm VARCHAR,form_id BIGINT,bag_query_id BIGINT);
            INSERT INTO prepared.owners VALUES(1,'GA',1,NULL);
            CREATE TABLE prepared.form_queries(form_id BIGINT,query_id BIGINT);
            CREATE TABLE accepted_evidence(owner_id BIGINT,reference VARCHAR,taxid BIGINT);
            CREATE TABLE terminal_routes(query_id BIGINT,owner_id BIGINT)""")
        db.execute(
            "CREATE TABLE stage_evidence AS SELECT range query_id,'uniref100' reference,12::BIGINT taxid FROM range(1,?)",
            [last + 1],
        )
        db.execute("CREATE TABLE prepared.norm_queries AS SELECT 'GA' norm,query_id FROM stage_evidence")
        bounded._fetch_queries(db, database, "SELECT query_id FROM stage_evidence ORDER BY query_id", "matched_queries")
        db.register(
            "window_rows",
            pa.Table.from_pylist(
                [
                    {
                        "owner_id": 1,
                        **{
                            f"{name}{index}": value
                            for index, window in enumerate(windows)
                            for name, value in zip(("lower", "upper"), window, strict=True)
                        },
                    }
                ],
                schema=precursor.OWNER_WINDOW_SCHEMA,
            ),
        )
        db.execute("CREATE TABLE owner_windows AS SELECT * FROM window_rows")
        bounded._mass_routes(db, None, queries._Progress(60))
        assert db.execute("SELECT query_id,owner_id,route FROM compatible_routes").fetchall() == [(last, 1, 1)]
        assert db.execute("SELECT owner_id,taxid FROM accepted_evidence").fetchall() == [(1, 12)]
        db.execute("COMMIT")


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
    with concurrent._connect(work, 1, 1) as db:
        bounded._initialize(db, inputs, windows)
        bounded._candidate_stage(db, inputs, None, scan, serial._Identities(), queries._Progress(60), candidates)
        terminal = precursor.terminal_evidence(candidates, inputs["base"], work / "terminal", 1, 1)
        bounded._project_terminal(db, terminal)
        bounded._factor_outputs(db)
        report = bounded._write_outputs(db, inputs["base"], output, queries._Progress(60))
    owners = {
        row["owner_id"]: row for row in pq.read_table(report["files"]["owner_outcomes.parquet"]["path"]).to_pylist()
    }
    peptides = {row["norm"]: row for row in pq.read_table(report["files"]["peptide_maps.parquet"]["path"]).to_pylist()}
    assert owners[1]["all_hit_lca"] == 11
    assert owners[11]["all_hit_lca"] == 10
    assert not owners[2]["uniref_hit"]
    assert peptides["AAA"]["known_hit_lca"] == 10
