"""Immutable sequence reuse, complete bag ownership, and preparation restarts."""

import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import package_mapping_bounded_prepare as bounded
from experiments.metaproteomics_explorations import package_mapping_expanded_prepare as legacy
from experiments.metaproteomics_explorations import package_mapping_queries as original
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from experiments.metaproteomics_explorations import package_mapping_shared as shared
from outputs import anchor_mapping_runner as runner
from tests.test_metaproteomics_package_reduce import _fixture


def build_immutable_fixture(root: Path, workers: int = 1) -> tuple[Path, Path]:
    """Build genuinely scanned/reduced tiny inputs for the compute-node smoke.

    Parameters
    ----------
    root : pathlib.Path
        New scratch directory. No production inputs are read or modified.
    workers : int, default=1
        Allocated physical CPU count for the real baseline scan and old preparer.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Baseline and legacy-expanded run roots, accepted by bounded ``prepare``.

    Notes
    -----
    Owners 1, 2 and 11 share AAA. Their observed precursor masses respectively
    permit unrestricted AAA, reject AAA, and require terminal acetylation. The
    UniRef records contain internal AAA at taxid 12 and M-excision AAA at taxid
    11. Real baseline hits therefore distinguish the unrestricted genus-10 union
    from acetyl-only species 11. The fixture also includes no-hit and unsearchable
    bag owners, a depth-two sequence cached alias and two cached bounded bag
    aliases. The function requires a compute allocation and performs real scans;
    it does not mock matching, generation, validation or reduction.
    """
    seed_prepared, _ = _fixture(root / "seed")
    preparation = runner.read_json(seed_prepared / "PREPARATION.json")
    source, expanded = root / "baseline", root / "legacy"
    prepared = source / "preparation"
    prepared.mkdir(parents=True)
    database = Path(preparation["database"]["path"])
    profile = runner.mass_profile()
    with sqlite3.connect(database) as db:
        # Ensure an actual depth-two source with a baseline-cached string.
        db.execute("UPDATE forms SET norm='NNN',sequence='NNN',modified='NNN' WHERE norm='GGG'")
        db.execute("UPDATE owners SET norm='NNN' WHERE norm='GGG'")
        db.execute("UPDATE norm_queries SET norm='NNN' WHERE norm='GGG'")
        db.execute("UPDATE queries SET value='NNN' WHERE kind='sequence' AND value='GGG'")
        db.executemany(
            "UPDATE queries SET value=? WHERE query_id=?",
            [
                ("PEPT[NN]", 101),
                ("PEPT[GGN]", 102),
                ("[NN]", 103),
            ],
        )
        db.executemany(
            "INSERT INTO queries VALUES(?,?,?,?)",
            [
                (200, "sequence", "GGGGN", 1),
                (201, "bag", "PEPT[GGGG]", 1),
            ],
        )
        fields = ("sample", "source", "spectrum", "norm", "sequence", "mods", "mod_sites")
        rows = db.execute(
            "SELECT o.owner_id,o.sample,o.source,o.spectrum,o.norm,f.sequence,f.mods,f.mod_sites "
            "FROM owners o JOIN forms f USING(form_id) ORDER BY evidence_row"
        ).fetchall()
        evidence_rows = []
        for owner_id, *values in rows:
            norm = values[3]
            mass = profile["WATER"] + sum(profile[f"AA_{aa}"] for aa in norm)
            if owner_id == 2:
                mass += 1000 * profile["SCALE"]
            if owner_id == 11:
                mass += profile["ACETYLATION"]
            evidence_rows.append(
                {**dict(zip(fields, values, strict=True)), "observed_neutral_mass": mass / profile["SCALE"]}
            )
        evidence_path = Path(db.execute("SELECT path FROM evidence_files").fetchone()[0])
        pq.write_table(pa.Table.from_pylist(evidence_rows), evidence_path)
        evidence = runner.identity(evidence_path)
        db.execute(
            "UPDATE evidence_files SET sha256=?,size=?,mtime_ns=?",
            (
                evidence["sha256"],
                evidence["size"],
                evidence["mtime_ns"],
            ),
        )
    for reference in scan_io.REFERENCES:
        path = Path(preparation["references"][reference]["path"])
        path.write_text(
            ">internal TaxID=12\nGAAA\n>terminal TaxID=11\nMAAA\n>cached TaxID=21\nGGGGN\n"
            ">depthtwo TaxID=21\nGGNGG\n>depththree TaxID=12\nGGGGGG\n"
            if reference == "uniref100"
            else ">absent\nWWWW\n"
        )
        preparation["references"][reference] = runner.identity(path)
    preparation["database"] = runner.identity(database)
    preparation["query_counts"] = scan_io.query_coverage(database)["counts"]
    preparation["producers"] = {
        name: record
        for name, record in legacy._producers().items()
        if name in ("mass_equivalent", "anchor_bag_matcher", "peptides")
    }
    runner.write_json(prepared / "PREPARATION.json", preparation)
    shared.scan(prepared, source / "scan", workers, partitions=1, chunk_residues=1024)
    serial.reduce(prepared, source / "scan", source / "reduction")
    legacy.prepare(source, expanded / "preparation", workers, query_groups=2, memory_gb=1)
    return source, expanded


def _bag_job(output: Path) -> dict:
    return {
        "output": str(output),
        "request_sha256": "immutable-bag-test",
        "progress_seconds": 60,
        "group": 2,
        "kind": "bag",
        "part": 0,
        "rows": [(10, "PEPT[NN]"), (11, "[NN]"), (12, "PEPT[N]"), (13, "PEPT[NNNN]")],
    }


def test_bag_parts_keep_growth_unsearchable_and_zero_expansion_sources(tmp_path):
    result = bounded._generate_part(_bag_job(tmp_path))
    aliases = pq.read_table(result["queries"]["path"]).to_pylist()
    by_source = {}
    for row in aliases:
        by_source.setdefault(row["query_id"] >> 32, {})[row["value"]] = ((row["query_id"] >> 30) & 3, row["searchable"])
    assert by_source[10]["PEPT[GGGG]"] == (2, 1)
    assert by_source[11]["[GGGG]"] == (2, 0)
    assert 12 not in by_source  # Original singleton bags remain fixed.
    assert 13 not in by_source  # Original larger bags remain fixed.
    assert pq.read_table(result["bag_completeness"]["path"]).to_pylist() == [
        {"source_id": 10, "first_unsearchable_depth": 0},
        {"source_id": 11, "first_unsearchable_depth": 1},
        {"source_id": 12, "first_unsearchable_depth": 0},
        {"source_id": 13, "first_unsearchable_depth": 0},
    ]
    assert result["source_count"] == 4
    assert result["generated_counts"]["unsearchable"] == len(by_source[11])
    before = runner.identity(result["queries"]["path"])
    assert bounded._generate_part(_bag_job(tmp_path)) == result
    assert runner.identity(result["queries"]["path"]) == before


def test_committed_part_rejects_changed_source_and_corrupt_output(tmp_path):
    job = _bag_job(tmp_path)
    result = bounded._generate_part(job)
    altered = {**job, "rows": [(10, "PEPT[QQ]")]}
    with pytest.raises(ValueError, match="incompatible"):
        bounded._generate_part(altered)
    path = Path(result["queries"]["path"])
    path.write_bytes(b"corrupt partial replacement")
    with pytest.raises(ValueError, match="Frozen"):
        bounded._generate_part(job)


def test_prepare_retains_exact_legacy_domain_and_resumes_all_groups(tmp_path, monkeypatch):
    # Only tiny generated files are accessed under this test allocation marker.
    monkeypatch.setenv("SLURM_JOB_ID", "bounded-preparation-fixture")
    source, expanded = build_immutable_fixture(tmp_path / "inputs")
    old = runner.read_json(expanded / "preparation" / "PREPARATION.json")
    frozen_before = runner.identity(old["source_database"]["path"])
    output = tmp_path / "bounded"
    result = bounded.prepare(source, expanded, output, workers=1, memory_gb=1)
    assert result["population"] == old["population"]
    assert result["source_counts"] == old["source_counts"]
    assert pq.read_table(result["sources"]["path"]).equals(pq.read_table(old["sources"]["path"]))
    assert [group["group"] for group in result["groups"]] == list(range(10))
    assert [group["kind"] for group in result["groups"]] == ["sequence"] * 2 + ["bag"] * 8
    for group, previous in zip(result["groups"][:2], old["groups"], strict=True):
        with sqlite3.connect(previous["database"]["path"]) as db:
            expected = db.execute(
                "SELECT * FROM queries WHERE kind='sequence' AND ((query_id >> 30)&3)=2 ORDER BY query_id"
            ).fetchall()
        with sqlite3.connect(group["database"]["path"]) as db:
            assert db.execute("SELECT * FROM queries ORDER BY query_id").fetchall() == expected
        cached = [
            row
            for row in pq.read_table(previous["cached"]["path"]).to_pylist()
            if ((row["expanded_query_id"] >> 30) & 3) == 2
            and (row["expanded_query_id"] >> 32) <= old["source_counts"]["sequence"]
        ]
        assert pq.read_table(group["cached"]["path"]).to_pylist() == cached
    cached_sequences = [
        row for group in result["groups"][:2] for row in pq.read_table(group["cached"]["path"]).to_pylist()
    ]
    assert any(row["old_query_id"] == 200 for row in cached_sequences)
    cached_bags = [row for group in result["groups"][2:] for row in pq.read_table(group["cached"]["path"]).to_pylist()]
    projected_sources = {row["expanded_query_id"] >> 32 for row in cached_bags if row["old_query_id"] == 201}
    sources = pq.read_table(old["sources"]["path"]).to_pylist()
    assert projected_sources == {row["source_id"] for row in sources if row["original_bag_query_id"] in (101, 102)}
    completeness = pq.read_table(result["bag_completeness"]["path"]).to_pylist()
    assert {row["source_id"] for row in completeness} == {row["source_id"] for row in sources if row["kind"] == "bag"}
    assert result["generated_counts"]["total"] == result["cached_rows"] + result["delta_counts"]["total"]
    assert result["generated_counts"]["by_depth"]["3"]["total"] == 0
    committed = [group["database"] for group in result["groups"]]
    # Interruption before final publication must reuse committed generation,
    # routing and SQLite databases, including empty native scanner groups.
    (output / "PREPARATION.json").unlink()
    resumed = bounded.prepare(source, expanded, output, workers=1, memory_gb=1)
    assert [group["database"] for group in resumed["groups"]] == committed
    assert resumed["generated_counts"] == result["generated_counts"]
    assert bounded.prepare(source, expanded, output, workers=1, memory_gb=1) == resumed
    assert runner.identity(old["source_database"]["path"]) == frozen_before
    with pytest.raises(ValueError, match="drift"):
        bounded.prepare(source, expanded, output, workers=1, memory_gb=2)


def test_source_validation_rejects_baseline_alias_id_collision(tmp_path):
    prepared, _ = _fixture(tmp_path / "source")
    preparation = runner.read_json(prepared / "PREPARATION.json")
    with sqlite3.connect(preparation["database"]["path"]) as db:
        db.execute("UPDATE queries SET query_id=? WHERE query_id=104", (1 << 32,))
        db.execute("UPDATE owners SET bag_query_id=? WHERE bag_query_id=104", (1 << 32,))
    with pytest.raises(ValueError, match="encoded alias domain"):
        bounded._validate_exports(
            tmp_path, {"preparation": preparation, "legacy": {}}, serial._Identities(), "collision"
        )


def test_source_validation_rejects_renumbered_generating_owners(tmp_path):
    prepared, scanned = _fixture(tmp_path / "source")
    preparation = runner.read_json(prepared / "PREPARATION.json")
    scan = runner.read_json(scanned / "SCAN.json")
    exported = tmp_path / "exports"
    exported.mkdir()
    baseline = legacy._baseline_export(
        exported, preparation, scan, serial._Identities(), "source", original._Progress(60)
    )
    path = Path(baseline["sources"]["path"])
    rows = pq.read_table(path).to_pylist()
    rows[0]["source_id"], rows[1]["source_id"] = rows[1]["source_id"], rows[0]["source_id"]
    pq.write_table(pa.Table.from_pylist(rows, schema=legacy.SOURCE_SCHEMA), path)
    with pytest.raises(ValueError, match="renumber"):
        bounded._validate_exports(
            tmp_path,
            {"preparation": preparation, "legacy": baseline, "scan": scan},
            serial._Identities(),
            "renumber",
        )
