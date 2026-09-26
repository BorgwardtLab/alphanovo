import copy
import os
import sqlite3
from functools import partial
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import package_mapping_reduce as reducer
from experiments.metaproteomics_explorations import package_mapping_reduce_concurrent as concurrent_reducer
from experiments.metaproteomics_explorations.package_mapping_queries import MODEL, POLICY
from experiments.metaproteomics_explorations.package_mapping_scan import HIT_SCHEMA, query_coverage
from outputs.anchor_mapping_runner import identity, read_json, write_json


@pytest.fixture(params=["serial", "concurrent"])
def run_reduction(request, tmp_path):
    if request.param == "serial":
        return reducer.reduce
    if len(os.sched_getaffinity(0)) < 2 or int(os.environ.get("SLURM_CPUS_PER_TASK", "2")) < 2:
        pytest.skip("Concurrent reduction requires two allocated logical CPUs")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return partial(concurrent_reducer.reduce, scratch_root=scratch, threads=2, memory_gb=1)


def _hit(query_id, taxid, record, reference="uniref100"):
    return {
        "query_id": query_id,
        "protein_id": "repeated-protein-header",
        "record_id": f"{reference}/{record}",
        "header": f"repeated-protein-header TaxID={taxid}" if taxid else "repeated-protein-header",
        "taxid": taxid,
    }


def _references(root):
    nodes = root / "nodes.dmp"
    names = root / "names.dmp"
    nodes.write_text(
        "1 | 1 | no rank |\n2 | 1 | superkingdom |\n10 | 2 | genus |\n"
        "11 | 10 | species |\n12 | 10 | species |\n20 | 2 | genus |\n"
        "21 | 20 | species |\n40 | 4000 | species |\n"
    )
    names.write_text(
        "".join(f"{taxid} | name-{taxid} | | scientific name |\n" for taxid in (2, 10, 11, 12, 20, 21, 40))
    )
    merged = root / "merged.dmp"
    merged.write_text("111 | 11 |\n90 | 91 |\n91 | 90 |\n")
    deleted = root / "delnodes.dmp"
    deleted.write_text("99 |\n")
    references = {"nodes": identity(nodes), "names": identity(names)}
    for reference in reducer.REFERENCES:
        fasta = root / f"{reference}.fasta"
        fasta.write_text(">protein TaxID=11\n" + ("A" * (80 if reference in ("uniref100", "uhgp90") else 3)) + "\n")
        references[reference] = identity(fasta)
    return references, {"merged.dmp": identity(merged), "delnodes.dmp": identity(deleted)}


def _fixture(root: Path, *, reverse=False):
    prepared = root / "prepared"
    scan = root / "scan"
    prepared.mkdir(parents=True)
    scan.mkdir()
    references, auxiliary = _references(root)
    original = root / "native-preparation.json"
    write_json(original, {"complete": True})
    census = root / "INPUTS.json"
    write_json(census, {"complete": True})
    evidence = root / "evidence.parquet"
    pq.write_table(pa.table({"spectrum": [f"scan-{i}" for i in range(13)]}), evidence)
    database = prepared / "mapping.sqlite"
    db = sqlite3.connect(database)
    db.executescript("""
        CREATE TABLE evidence_files(file_id INTEGER PRIMARY KEY,path TEXT,sha256 TEXT,size INTEGER,mtime_ns INTEGER);
        CREATE TABLE owners(owner_id INTEGER PRIMARY KEY,sample TEXT,source TEXT,spectrum TEXT,norm TEXT,
          form_id INTEGER,bag_query_id INTEGER,bag_status TEXT,evidence_file_id INTEGER,evidence_row INTEGER,
          UNIQUE(sample,spectrum));
        CREATE TABLE forms(form_id INTEGER PRIMARY KEY,norm TEXT,sequence TEXT,mods TEXT,mod_sites TEXT,modified TEXT,
          UNIQUE(sequence,mods,mod_sites));
        CREATE TABLE queries(query_id INTEGER PRIMARY KEY,kind TEXT,value TEXT,searchable INTEGER,UNIQUE(kind,value));
        CREATE TABLE norm_queries(norm TEXT,query_id INTEGER,mode TEXT,PRIMARY KEY(norm,query_id,mode));
        CREATE TABLE form_queries(form_id INTEGER,query_id INTEGER,PRIMARY KEY(form_id,query_id));
    """)
    record = identity(evidence)
    db.execute(
        "INSERT INTO evidence_files VALUES(1,?,?,?,?)",
        (record["path"], record["sha256"], record["size"], record["mtime_ns"]),
    )
    forms = [
        (1, "AAA", "", ""),
        (2, "CCC", "", ""),
        (3, "CCC", "Carbamidomethyl@C", "1"),
        (4, "DDD", "", ""),
        (5, "EEE", "", ""),
        (6, "FFF", "", ""),
        (7, "GGG", "", ""),
        (8, "HHH", "", ""),
        (9, "VVV", "", ""),
        (10, "KKK", "", ""),
    ]
    db.executemany(
        "INSERT INTO forms VALUES(?,?,?,?,?,?)",
        ((form_id, norm, norm, mods, sites, norm) for form_id, norm, mods, sites in forms),
    )
    norms = ["AAA", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "VVV", "KKK"]
    queries = [(index, "sequence", norm, 1) for index, norm in enumerate(norms, start=1)]
    queries += [
        (50, "sequence", "ACAC", 1),
        (51, "sequence", "VVVV", 1),
        (101, "bag", "A[AA]", 1),
        (102, "bag", "AA[A]", 1),
        (103, "bag", "[DDD]", 0),
        (104, "bag", "[EEE]", 0),
    ]
    db.executemany("INSERT INTO queries VALUES(?,?,?,?)", reversed(queries) if reverse else queries)
    db.executemany(
        "INSERT INTO norm_queries VALUES(?,?,?)", ((norm, index, "exact") for index, norm in enumerate(norms, start=1))
    )
    db.executemany("INSERT INTO norm_queries VALUES(?,?,?)", [("HHH", 50, "mass_swap"), ("VVV", 51, "mass_swap")])
    db.execute("INSERT INTO form_queries VALUES(3,50)")
    observations = [
        (1, "s1", "catalogue", "AAA", 1, 101, "searchable"),
        (2, "s1", "appended", "AAA", 1, 102, "searchable"),
        (3, "s1", "catalogue", "CCC", 2, None, "not_applicable"),
        (4, "s1", "appended", "CCC", 3, None, "not_applicable"),
        (5, "s1", "appended", "DDD", 4, 103, "unsearchable"),
        (6, "s1", "appended", "EEE", 5, 104, "unsearchable"),
        (7, "s1", "catalogue", "FFF", 6, None, "not_applicable"),
        (8, "s1", "catalogue", "GGG", 7, None, "not_applicable"),
        (9, "s1", "catalogue", "HHH", 8, None, "not_applicable"),
        (10, "s2", "catalogue", "DDD", 4, None, "not_applicable"),
        (11, "s2", "catalogue", "AAA", 1, 101, "searchable"),
        (12, "s1", "catalogue", "VVV", 9, None, "not_applicable"),
        (13, "s1", "catalogue", "KKK", 10, None, "not_applicable"),
    ]
    db.executemany(
        "INSERT INTO owners VALUES(?,?,?,?,?,?,?,?,?,?)",
        (
            (owner_id, sample, source, f"scan-{owner_id}", norm, form_id, bag, status, 1, owner_id - 1)
            for owner_id, sample, source, norm, form_id, bag, status in (
                reversed(observations) if reverse else observations
            )
        ),
    )
    db.commit()
    owners, n_norms = db.execute("SELECT count(*),count(DISTINCT norm) FROM owners").fetchone()
    sources = {
        source: {"owners": count, "norms": distinct}
        for source, count, distinct in db.execute(
            "SELECT source,count(*),count(DISTINCT norm) FROM owners GROUP BY source"
        )
    }
    db.close()
    coverage = query_coverage(database)
    preparation = {
        "schema": "package_mapping_preparation/v1",
        "scientific_model": MODEL,
        "policy": POLICY,
        "complete": True,
        "database": identity(database),
        "input_preparation": identity(original),
        "cohort_input_manifest": identity(census),
        "references": references,
        "auxiliary_taxonomy": auxiliary,
        "population": {"owners": owners, "norms": n_norms, "sources": sources, "population_coverage_complete": True},
        "query_counts": coverage["counts"],
        "producers": {"fixture": identity(__file__)},
    }
    write_json(prepared / "PREPARATION.json", preparation)
    rows = {
        ("uniref100", 0): [
            _hit(101, 111, "a"),
            _hit(101, 111, "b"),
            _hit(50, 21, "c"),
            _hit(3, 11, "d"),
            _hit(6, 111, "e"),
            _hit(6, 99, "f"),
            _hit(8, 11, "g"),
        ],
        ("uniref100", 1): [_hit(102, 12, "h"), _hit(6, 40, "i"), _hit(6, 90, "j"), _hit(6, 99, "k"), _hit(51, 12, "l")],
        ("uhgp90", 0): [_hit(3, None, "m", "uhgp90"), _hit(9, None, "n", "uhgp90")],
        ("human", 0): [_hit(3, None, "o", "human")],
    }
    partition_counts = {
        reference: min(2, max(1, (references[reference]["size"] + 31) // 32)) for reference in reducer.REFERENCES
    }
    shards = []
    for reference in reducer.REFERENCES:
        for partition in range(partition_counts[reference]):
            hits = rows.get((reference, partition), [])
            if reverse:
                hits = list(reversed(hits))
            path = scan / f"{reference}.{partition}.parquet"
            pq.write_table(pa.Table.from_pylist(hits, schema=HIT_SCHEMA), path)
            size = references[reference]["size"]
            count = partition_counts[reference]
            shards.append(
                {
                    "reference": reference,
                    "partition": partition,
                    "output": identity(path),
                    "records": len(hits),
                    "hit_count": len(hits),
                    "queries_consumed": True,
                    "chunks": int(bool(hits)),
                    "query_visits": int(bool(hits)) * coverage["counts"]["searchable"],
                    "bytes": size * (partition + 1) // count - size * partition // count,
                }
            )
    if reverse:
        shards.reverse()
    manifest = {
        "schema": "package_mapping_scan/v1",
        "scientific_model": MODEL,
        "policy": POLICY,
        "complete": True,
        "execution_complete": True,
        "queries_consumed": True,
        "preparation": identity(prepared / "PREPARATION.json"),
        "references": references,
        "scanned_references": list(reducer.REFERENCES),
        "producers": {"fixture": identity(__file__)},
        "partitions": 2,
        "partition_counts": partition_counts,
        "chunk_residues": 32,
        "selected_partitions": [0, 1],
        "queries": coverage["counts"],
        "query_coverage": coverage,
        "shards": shards,
    }
    write_json(scan / "SCAN.json", manifest)
    return prepared, scan


def _reduce_fixture(root, run_reduction, *, reverse=False):
    prepared, scan = _fixture(root, reverse=reverse)
    output = root / "result"
    report = run_reduction(prepared, scan, output)
    owners = {row["owner_id"]: row for row in pq.read_table(output / "owner_outcomes.parquet").to_pylist()}
    peptides = {row["norm"]: row for row in pq.read_table(output / "peptide_maps.parquet").to_pylist()}
    memberships = pq.read_table(output / "memberships.parquet").to_pylist()
    return report, owners, peptides, memberships


def test_bag_union_form_isolation_shared_variants_and_order_independence(tmp_path, run_reduction):
    first = _reduce_fixture(tmp_path / "forward", run_reduction)
    second = _reduce_fixture(tmp_path / "reverse", run_reduction, reverse=True)
    report, owners, peptides, memberships = first
    assert first[1:] == second[1:]
    assert set(owners) == set(range(1, 14))
    assert set(peptides) == {"AAA", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "VVV", "KKK"}
    assert [owners[index]["all_hit_lca"] for index in (1, 2, 11)] == [11, 12, 11]
    assert peptides["AAA"]["all_hit_lca"] == 10
    assert peptides["AAA"]["owner_count"] == 3
    assert peptides["AAA"]["catalogue"]
    assert peptides["AAA"]["appended"]
    assert owners[3]["status"] == "complete_no_hit"
    assert owners[3]["all_hit_lca"] is None
    assert owners[4]["all_hit_lca"] == 21
    assert peptides["CCC"]["all_hit_lca"] == 21
    assert owners[9]["all_hit_lca"] == 21  # Same query also belongs to another norm's swap.
    assert peptides["VVV"]["all_hit_lca"] == 10  # Exact hit cannot suppress swap evidence.
    assert {
        tuple(row[key] for key in ("sample", "norm", "catalogue", "appended"))
        for row in memberships
        if row["norm"] == "AAA"
    } == {
        ("s1", "AAA", True, True),
        ("s2", "AAA", True, False),
    }
    assert report["owners"] == 13
    assert report["peptides"] == 9
    assert report["complete"]
    assert report["execution_complete"]
    # Distinct raw protein records remain available, even though duplicate TaxID
    # evidence is reduced to a sufficient query summary.
    raw = pq.read_table(tmp_path / "forward/scan/uniref100.0.parquet").to_pylist()
    assert {row["record_id"] for row in raw if row["query_id"] == 101} == {"uniref100/a", "uniref100/b"}


def test_taxonomy_and_search_completeness_are_independent_of_positive_hits(tmp_path, run_reduction):
    report, owners, peptides, _ = _reduce_fixture(tmp_path, run_reduction)
    invalid = peptides["GGG"]
    assert invalid["known_hit_lca"] == 11  # Merged ID resolves normally.
    assert invalid["invalid_taxid_count"] == 3  # Deleted, broken lineage, merge cycle; duplicate deletion counts once.
    assert invalid["status"] == "incomplete_taxonomy"
    assert invalid["search_complete"]
    assert not invalid["taxonomy_complete"]
    assert invalid["all_hit_lca"] is None
    assert invalid["all_hit_rank"] is None
    incomplete = peptides["DDD"]
    assert incomplete["known_hit_lca"] == 11
    assert incomplete["all_hit_lca"] is None
    assert incomplete["status"] == "incomplete_search_known_hits"
    assert incomplete["taxonomy_complete"]
    assert not incomplete["search_complete"]
    assert incomplete["uniref_hit"]
    assert incomplete["uhgp90_hit"]
    assert incomplete["host_crap_present"]
    assert not incomplete["uniref_search_complete"]
    assert not incomplete["uhgp_search_complete"]
    assert not incomplete["host_crap_search_complete"]
    assert owners[10]["all_hit_lca"] == 11  # A complete observation is not contaminated by another owner's bag.
    assert peptides["EEE"]["status"] == "incomplete_search_no_known_hits"
    assert peptides["FFF"]["status"] == "complete_no_hit"
    assert peptides["FFF"]["search_complete"]
    assert peptides["KKK"]["uhgp90_hit"]
    assert peptides["KKK"]["status"] == "complete_no_hit"
    assert report["population"]["owners"] == 13
    assert not report["search_complete"]
    assert all(row["population_coverage_complete"] for row in peptides.values())


@pytest.mark.parametrize(
    "failure", ["probe", "missing", "duplicate", "queries", "partial-queries", "foreign-preparation"]
)
def test_rejects_incomplete_or_mismatched_scan(tmp_path, failure, run_reduction):
    prepared, scan = _fixture(tmp_path)
    manifest = read_json(scan / "SCAN.json")
    if failure == "probe":
        manifest["complete"] = False
    elif failure == "missing":
        manifest["shards"].pop()
    elif failure == "duplicate":
        manifest["shards"].append(copy.deepcopy(manifest["shards"][0]))
    elif failure == "queries":
        manifest["query_coverage"]["sha256"] = "0" * 64
    elif failure == "partial-queries":
        manifest["shards"][0]["query_visits"] -= 1
    else:
        manifest["preparation"]["sha256"] = "0" * 64
    write_json(scan / "SCAN.json", manifest)
    with pytest.raises(ValueError):
        run_reduction(prepared, scan, tmp_path / "result")
    assert not (tmp_path / "result/REDUCTION.json").exists()


@pytest.mark.parametrize("query_id", [9999, 103])
def test_rejects_unknown_or_unsearchable_hit_queries(tmp_path, query_id, run_reduction):
    prepared, scan = _fixture(tmp_path)
    manifest = read_json(scan / "SCAN.json")
    shard = next(item for item in manifest["shards"] if item["reference"] == "uniref100")
    path = Path(shard["output"]["path"])
    pq.write_table(pa.Table.from_pylist([_hit(query_id, 11, "invalid")], schema=HIT_SCHEMA), path)
    shard["output"] = identity(path)
    shard["hit_count"] = 1
    write_json(scan / "SCAN.json", manifest)
    with pytest.raises(ValueError, match="Unknown or unsearchable"):
        run_reduction(prepared, scan, tmp_path / "result")
    assert not (tmp_path / "result/REDUCTION.json").exists()


@pytest.mark.parametrize(("field", "value"), [("header", ""), ("taxid", None), ("taxid", 0)])
def test_rejects_invalid_protein_evidence_before_deduplication(tmp_path, run_reduction, field, value):
    prepared, scan = _fixture(tmp_path)
    manifest = read_json(scan / "SCAN.json")
    shard = next(item for item in manifest["shards"] if item["reference"] == "uniref100")
    path = Path(shard["output"]["path"])
    valid = _hit(101, 11, "valid")
    invalid = {**valid, field: value}
    pq.write_table(pa.Table.from_pylist([valid, invalid], schema=HIT_SCHEMA), path)
    shard["output"] = identity(path)
    shard["hit_count"] = 2
    write_json(scan / "SCAN.json", manifest)
    with pytest.raises(ValueError, match=r"provenance|TaxID"):
        run_reduction(prepared, scan, tmp_path / "result")
    assert not (tmp_path / "result/REDUCTION.json").exists()
