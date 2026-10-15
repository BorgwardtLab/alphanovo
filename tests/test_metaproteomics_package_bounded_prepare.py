"""Direct bounded sequence generation, complete bag ownership, and preparation restarts."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import package_mapping_bounded as bounded_workflow
from experiments.metaproteomics_explorations import package_mapping_bounded_prepare as bounded
from experiments.metaproteomics_explorations import package_mapping_expanded_prepare as legacy
from experiments.metaproteomics_explorations import package_mapping_queries as original
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from experiments.metaproteomics_explorations import package_mapping_shared as shared
from outputs import anchor_mapping_runner as runner
from tests.test_metaproteomics_package_reduce import _fixture


def build_immutable_fixture(root: Path, workers: int = 1) -> Path:  # noqa: C901 -- bound scientific fixture with distinct native routes
    """Build genuinely scanned/reduced tiny inputs for the compute-node smoke.

    Parameters
    ----------
    root : pathlib.Path
        New scratch directory. No production inputs are read or modified.
    workers : int, default=1
        Allocated physical CPU count for the real baseline scan.

    Returns
    -------
    pathlib.Path
        Baseline run root, accepted directly by bounded ``prepare``.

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
    source = root / "baseline"
    prepared = source / "preparation"
    prepared.mkdir(parents=True)
    graph = {name: pq.read_table(record["path"]).to_pylist() for name, record in preparation["files"].items()}
    for name in ("forms.parquet", "owners.parquet", "norm_queries.parquet"):
        for row in graph[name]:
            if row["norm"] == "GGG":
                row["norm"] = "NNN"
                if name == "forms.parquet":
                    row["sequence"] = row["modified"] = "NNN"
    for row in graph["queries.parquet"]:
        if row["kind"] == "sequence" and row["value"] == "GGG":
            row["value"] = "NNN"
        if row["query_id"] in (101, 102, 103):
            row["value"] = {101: "PEPT[NN]", 102: "PEPT[GGN]", 103: "[NN]"}[row["query_id"]]
    graph["queries.parquet"] += [
        {"query_id": 200, "kind": "sequence", "value": "GGGGN", "searchable": True},
        {"query_id": 201, "kind": "bag", "value": "PEPT[GGGG]", "searchable": True},
    ]
    profile = runner.mass_profile()
    fields = ("sample", "source", "spectrum", "norm", "sequence", "mods", "mod_sites")
    forms = {row["form_id"]: row for row in graph["forms.parquet"]}
    evidence_rows = []
    for owner in sorted(graph["owners.parquet"], key=lambda row: row["evidence_row"]):
        values = {**owner, **{key: forms[owner["form_id"]][key] for key in ("sequence", "mods", "mod_sites")}}
        mass = profile["WATER"] + sum(profile[f"AA_{aa}"] for aa in owner["norm"])
        if owner["owner_id"] == 2:
            mass += 1000 * profile["SCALE"]
        if owner["owner_id"] == 11:
            mass += profile["ACETYLATION"]
        evidence_rows.append({**{key: values[key] for key in fields}, "observed_neutral_mass": mass / profile["SCALE"]})
    evidence_path = Path(graph["evidence_files.parquet"][0]["path"])
    pq.write_table(pa.Table.from_pylist(evidence_rows), evidence_path)
    graph["evidence_files.parquet"][0].update(runner.identity(evidence_path))
    for name, rows in graph.items():
        path = Path(preparation["files"][name]["path"])
        pq.write_table(pa.Table.from_pylist(rows, schema=original.GRAPH_SCHEMAS[name.removesuffix(".parquet")]), path)
        preparation["files"][name] = runner.identity(path)
    query_path = Path(preparation["files"]["queries.parquet"]["path"])
    for reference in scan_io.REFERENCES:
        path = Path(preparation["references"][reference]["path"])
        path.write_text(
            ">internal TaxID=12\nGAAA\n>terminal TaxID=11\nMAAA\n>cached TaxID=21\nGGGGN\n"
            ">depthtwo TaxID=21\nGGNGG\n>depththree TaxID=12\nGGGGGG\n"
            if reference == "uniref100"
            else ">absent\nWWWW\n"
        )
        preparation["references"][reference] = runner.identity(path)
    preparation["query_counts"] = scan_io.query_coverage(query_path)["counts"]
    preparation["producers"] = {
        name: record
        for name, record in legacy._producers().items()
        if name in ("mass_equivalent", "anchor_bag_matcher", "peptides")
    }
    runner.write_json(prepared / "PREPARATION.json", preparation)
    shared.scan(prepared, source / "scan", workers, partitions=1, chunk_residues=1024)
    serial.reduce(prepared, source / "scan", source / "reduction")
    return source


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


def _assert_native_reduction(prepared: Path, root: Path, expected_owners: int) -> None:
    scanned = bounded_workflow.scan(prepared, root / "scan", workers=1, concurrent_groups=1)
    reduced = bounded_workflow.reduce(prepared, root / "scan", root / "reduction", 1, 1)
    assert scanned["complete"]
    assert reduced["complete"]
    owners = pq.read_table(reduced["files"]["owner_outcomes.parquet"]["path"]).to_pylist()
    assert len(owners) == expected_owners
    by_owner = {row["owner_id"]: row for row in owners}
    assert by_owner[1]["uniref_hit"]
    assert by_owner[1]["all_hit_lca"] == 10
    assert not by_owner[2]["uniref_hit"]
    assert by_owner[2]["all_hit_lca"] is None
    assert by_owner[11]["uniref_hit"]
    assert by_owner[11]["all_hit_lca"] == 11
    assert all(row["population_coverage_complete"] for row in owners)
    assert by_owner[1]["search_complete"]
    assert by_owner[11]["search_complete"]
    assert bounded_workflow.reduce(prepared, root / "scan", root / "reduction", 1, 1) == reduced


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


@pytest.mark.parametrize("module", [legacy, bounded], ids=["expanded", "bounded"])
def test_generation_publishes_private_completed_files_before_marker_and_retries(tmp_path, monkeypatch, module):
    job = _bag_job(tmp_path / "output")
    publish = module.relations._publish
    private_paths = []
    completed = []

    def interrupted(source, destination):
        assert not source.is_relative_to(Path(job["output"]))
        private_paths.append(source)
        if len(private_paths) == 2:
            raise OSError("interrupted before completeness publication")
        publish(source, destination)
        completed.append(pq.read_table(destination))

    with monkeypatch.context() as patch:
        patch.setattr(module.relations, "_publish", interrupted)
        with pytest.raises(OSError, match="interrupted before completeness"):
            module._generate_part(job)
    assert not list(Path(job["output"]).rglob("*.json"))
    assert not any(path.exists() for path in private_paths)
    assert not list(Path(job["output"]).rglob("*.partial"))
    retried = module._generate_part(job)
    assert pq.read_table(retried["queries"]["path"]).equals(completed[0])
    assert retried["generated_counts"]["total"] == completed[0].num_rows
    assert module._generate_part(job) == retried


def test_prepare_retains_exact_depth_two_domain_without_depth_three_input_and_resumes(tmp_path, monkeypatch):
    # Only tiny generated files are accessed under this test allocation marker.
    monkeypatch.setenv("SLURM_JOB_ID", "bounded-preparation-fixture")
    source = build_immutable_fixture(tmp_path / "inputs")
    baseline = runner.read_json(source / "preparation" / "PREPARATION.json")
    frozen_before = runner.identity(baseline["files"]["queries.parquet"]["path"])
    output = tmp_path / "bounded"
    result = bounded.prepare(source, output, workers=1, memory_gb=1, sequence_groups=2)
    assert result["population"] == baseline["population"]
    assert result["source_counts"]["sequence"] == baseline["population"]["norms"]
    sources = pq.read_table(result["sources"]["path"]).to_pylist()
    assert [group["group"] for group in result["groups"]] == list(range(10))
    assert [group["kind"] for group in result["groups"]] == ["sequence"] * 2 + ["bag"] * 8
    catalogue = {
        (row["kind"], row["value"]): row["query_id"]
        for row in pq.read_table(baseline["files"]["queries.parquet"]["path"]).to_pylist()
        if row["searchable"]
    }
    for group in result["groups"][:2]:
        expected, cached = [], []
        for source_row in sources:
            if source_row["kind"] != "sequence" or (source_row["source_id"] - 1) % 2 != group["group"]:
                continue
            for ordinal, (depth, value) in enumerate(legacy.rules.sequence_variants(source_row["value"], max_depth=2)):
                query_id = legacy.rules.encode_query_id(source_row["source_id"], depth, ordinal)
                old = catalogue.get(("sequence", value))
                if old is None:
                    expected.append({"query_id": query_id, "kind": "sequence", "value": value, "searchable": True})
                else:
                    cached.append({"expanded_query_id": query_id, "old_query_id": old})
        assert pq.read_table(group["queries"]["path"]).to_pylist() == expected
        assert pq.read_table(group["cached"]["path"]).to_pylist() == cached
    cached_sequences = [
        row for group in result["groups"][:2] for row in pq.read_table(group["cached"]["path"]).to_pylist()
    ]
    assert any(row["old_query_id"] == 200 for row in cached_sequences)
    cached_bags = [row for group in result["groups"][2:] for row in pq.read_table(group["cached"]["path"]).to_pylist()]
    projected_sources = {row["expanded_query_id"] >> 32 for row in cached_bags if row["old_query_id"] == 201}
    assert projected_sources == {row["source_id"] for row in sources if row["original_bag_query_id"] in (101, 102)}
    completeness = pq.read_table(result["bag_completeness"]["path"]).to_pylist()
    assert {row["source_id"] for row in completeness} == {row["source_id"] for row in sources if row["kind"] == "bag"}
    assert result["generated_counts"]["total"] == result["cached_rows"] + result["delta_counts"]["total"]
    assert result["generated_counts"]["by_depth"]["3"]["total"] == 0
    committed = [group["queries"] for group in result["groups"]]
    # Interruption before final publication must reuse committed generation,
    # routing and typed query files, including empty native scanner groups.
    (output / "PREPARATION.json").unlink()
    resumed = bounded.prepare(source, output, workers=1, memory_gb=1, sequence_groups=2)
    assert [group["queries"] for group in resumed["groups"]] == committed
    assert resumed["generated_counts"] == result["generated_counts"]
    assert bounded.prepare(source, output, workers=1, memory_gb=1, sequence_groups=2) == resumed
    assert runner.identity(baseline["files"]["queries.parquet"]["path"]) == frozen_before
    with pytest.raises(ValueError, match="drift"):
        bounded.prepare(source, output, workers=1, memory_gb=2, sequence_groups=2)

    _assert_native_reduction(output, tmp_path / "bounded-workflow", baseline["population"]["owners"])


def test_source_validation_rejects_baseline_alias_id_collision(tmp_path):
    prepared, _ = _fixture(tmp_path / "source")
    preparation = runner.read_json(prepared / "PREPARATION.json")
    for name, column in (("queries", "query_id"), ("owners", "bag_query_id")):
        path = Path(preparation["files"][f"{name}.parquet"]["path"])
        rows = pq.read_table(path).to_pylist()
        for row in rows:
            if row[column] == 104:
                row[column] = 1 << 32
        if name == "queries":
            rows.sort(key=lambda row: row["query_id"])
        pq.write_table(pa.Table.from_pylist(rows, schema=original.GRAPH_SCHEMAS[name]), path)
        preparation["files"][f"{name}.parquet"] = runner.identity(path)
    with pytest.raises(ValueError, match="encoded alias domain"):
        bounded._validate_exports(
            tmp_path, {"preparation": preparation, "baseline": {}}, serial._Identities(), "collision"
        )


def test_source_validation_rejects_renumbered_generating_owners(tmp_path):
    prepared, scanned = _fixture(tmp_path / "source")
    preparation = runner.read_json(prepared / "PREPARATION.json")
    scan = runner.read_json(scanned / "SCAN.json")
    exported = tmp_path / "exports"
    exported.mkdir()
    baseline = legacy._baseline_export(
        exported, preparation, scan, serial._Identities(), "source", original._Progress(60), 1
    )
    path = Path(baseline["sources"]["path"])
    rows = pq.read_table(path).to_pylist()
    rows[0]["source_id"], rows[1]["source_id"] = rows[1]["source_id"], rows[0]["source_id"]
    pq.write_table(pa.Table.from_pylist(rows, schema=legacy.SOURCE_SCHEMA), path)
    with pytest.raises(ValueError, match="renumber"):
        bounded._validate_exports(
            tmp_path,
            {"preparation": preparation, "baseline": baseline, "scan": scan},
            serial._Identities(),
            "renumber",
        )
