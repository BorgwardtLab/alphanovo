"""Exact subset reuse must retain scientific uncertainty and union semantics."""

import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import figure5_search_results as reports
from experiments.metaproteomics_explorations import figure5_taxonomy_refresh as refresh
from experiments.metaproteomics_explorations import package_mapping_reduce as reduction
from outputs import anchor_mapping_runner as runner


@pytest.fixture
def taxonomy_preparation(tmp_path):
    nodes = [
        (1, 1, "no rank"),
        (2, 1, "superkingdom"),
        (10, 2, "genus"),
        (11, 10, "species"),
        (12, 10, "species"),
        (20, 2, "genus"),
        (21, 20, "species"),
    ]
    paths = {name: tmp_path / name for name in ("nodes.dmp", "names.dmp", "merged.dmp", "delnodes.dmp")}
    paths["nodes.dmp"].write_text("".join(f"{taxid} | {parent} | {rank} |\n" for taxid, parent, rank in nodes))
    paths["names.dmp"].write_text("".join(f"{taxid} | name {taxid} | | scientific name |\n" for taxid, _, _ in nodes))
    paths["merged.dmp"].write_text("")
    paths["delnodes.dmp"].write_text("99 |\n")
    return {
        "references": {name: runner.identity(paths[f"{name}.dmp"]) for name in ("nodes", "names")},
        "auxiliary_taxonomy": {name: runner.identity(paths[name]) for name in ("merged.dmp", "delnodes.dmp")},
    }


def _outcome(oracle, taxa, *, complete=True, references=frozenset()):
    value = oracle(set(taxa))
    value["invalid_taxid_count"] = len(value["invalid_taxids"])
    value["uniref_hit"] = bool(taxa)
    return reduction._outcome(value, references, search_complete=complete)


def _owners(path, rows):
    values = []
    for index, row in enumerate(rows, start=1):
        values.append(
            {
                "owner_id": index,
                "sample": "run",
                "spectrum": f"run.{index}.{index}.2",
                "source": "appended",
                "norm": "PEPTLDE",
                "form_id": 1,
                "bag_query_id": 1,
                "bag_status": "searchable",
                **{name: None for name, _ in reduction.OUTCOME_FIELDS},
                **row,
            }
        )
    pq.write_table(pa.Table.from_pylist(values, schema=reduction.OWNER_SCHEMA), path)
    return path


def _observations(path, rows):
    values = []
    for identity, extra in rows:
        values.append(
            {
                **dict.fromkeys(reports.OBS_SCHEMA.names),
                "observation_id": identity,
                "search_name": "pooled_augmented",
                "run": "run",
                "spectrum": identity,
                "accepted": True,
                "target": True,
                "psm_raw": json.dumps({"Probability": "0.99"}),
                **extra,
            }
        )
    pq.write_table(pa.Table.from_pylist(values, schema=reports.OBS_SCHEMA), path, row_group_size=1)
    return path


def test_exact_subset_checks_entire_row_across_batches(tmp_path):
    old = _observations(tmp_path / "old.parquet", [("a", {}), ("b", {}), ("c", {})])
    new = _observations(tmp_path / "new.parquet", [("a", {}), ("c", {})])
    assert refresh._exact_subset(new, old) == 2
    _observations(new, [("a", {}), ("c", {"calculated_mass": 123.45})])
    with pytest.raises(ValueError, match="exact immutable historical row"):
        refresh._exact_subset(new, old)


@pytest.mark.parametrize("probability", ["0.989999", "nan", ""])
def test_taxonomy_subset_does_not_accept_ungated_psms(tmp_path, probability):
    old = _observations(tmp_path / "old.parquet", [("a", {"psm_raw": json.dumps({"Probability": probability})})])
    with pytest.raises(ValueError):
        refresh._selected_observations(old, tmp_path / "selected.parquet", qualifying=True)


def test_exact_owner_subset_checks_source_and_complete_coverage(tmp_path):
    old = _owners(tmp_path / "old.parquet", [{"invalid_taxid_count": 0}])
    current = tmp_path / "keys.parquet"
    schema = pa.schema(
        [("sample", pa.string()), ("spectrum", pa.string()), ("new_norm", pa.string()), ("new_source", pa.string())]
    )
    row = {"sample": "run", "spectrum": "run.1.1.2", "new_norm": "PEPTLDE", "new_source": "appended"}
    pq.write_table(pa.Table.from_pylist([row], schema=schema), current)
    assert refresh._retain_owners(current, old, tmp_path / "retained.parquet", tmp_path, 1024**2) == 1
    pq.write_table(pa.Table.from_pylist([{**row, "new_source": "catalogue"}], schema=schema), current)
    with pytest.raises(ValueError, match="changed its exact sequence or primary source"):
        refresh._retain_owners(current, old, tmp_path / "retained.parquet", tmp_path, 1024**2)
    pq.write_table(pa.Table.from_pylist([{**row, "spectrum": "missing"}], schema=schema), current)
    with pytest.raises(ValueError, match="does not cover every qualifying owner"):
        refresh._retain_owners(current, old, tmp_path / "retained.parquet", tmp_path, 1024**2)


@pytest.mark.parametrize(
    ("old_counts", "retained_counts", "old_bags", "retained_bags", "expected", "ambiguous"),
    [
        ([0, 0], [0], [1, 2], [1], 0, False),
        ([1, 2], [2], [1, 2], [2], 2, False),
        ([0, 2], [0], [1, 2], [1], 0, False),
        ([1, 1], [1], [1, 2], [1], 2, True),
        ([1, 1, 1], [1, 1], [1, 2, 1], [1, 2], 2, False),
    ],
)
def test_invalid_taxonomy_union_bounds_require_exact_proof(
    tmp_path, old_counts, retained_counts, old_bags, retained_bags, expected, ambiguous
):
    old = _owners(
        tmp_path / "old.parquet",
        [{"invalid_taxid_count": count, "bag_query_id": bag} for count, bag in zip(old_counts, old_bags, strict=True)],
    )
    new = _owners(
        tmp_path / "new.parquet",
        [
            {"invalid_taxid_count": count, "bag_query_id": bag}
            for count, bag in zip(retained_counts, retained_bags, strict=True)
        ],
    )
    old_union = 0 if max(old_counts) == 0 else 2
    peptides = tmp_path / "peptides.parquet"
    pq.write_table(
        pa.table({"norm": ["PEPTLDE"], "invalid_taxid_count": pa.array([old_union], type=pa.int64())}), peptides
    )
    changed = tmp_path / "changed.parquet"
    refresh._signature_changes(old, new, changed, tmp_path, 1024**2)
    output = tmp_path / "bounds.parquet"
    totals = refresh._invalid_bounds(new, peptides, changed, output, tmp_path, 1024**2)
    assert totals["invalid_exception_norms"] == int(ambiguous)
    assert pq.read_table(output).to_pylist() == [
        {"norm": "PEPTLDE", "invalid_taxid_count": expected, "requires_raw_taxids": ambiguous}
    ]


def test_null_bag_signature_does_not_invent_a_query_union_change(tmp_path):
    old = _owners(
        tmp_path / "old.parquet",
        [
            {"bag_query_id": None, "bag_status": "not_applicable"},
            {"bag_query_id": None, "bag_status": "not_applicable"},
        ],
    )
    new = _owners(tmp_path / "new.parquet", [{"bag_query_id": None, "bag_status": "not_applicable"}])
    output = tmp_path / "changes.parquet"
    refresh._signature_changes(old, new, output, tmp_path, 1024**2)
    assert pq.read_metadata(output).num_rows == 0


@pytest.mark.parametrize(
    ("taxa", "complete"),
    [
        ([[11, 12], [12, 21]], [True, True]),
        ([[11, 99], [11, 99]], [True, True]),
        ([[11], []], [False, True]),
        ([[], []], [True, True]),
    ],
)
def test_reaggregation_matches_complete_scalar_raw_union(taxonomy_preparation, tmp_path, taxa, complete):
    oracle = runner.taxonomy_resolver(taxonomy_preparation)
    owners = _owners(
        tmp_path / "owners.parquet",
        [
            {**_outcome(oracle, values, complete=search_complete), "source": "catalogue" if index == 0 else "appended"}
            for index, (values, search_complete) in enumerate(zip(taxa, complete, strict=True))
        ],
    )
    invalid = len(oracle(set().union(*taxa))["invalid_taxids"])
    bounds = tmp_path / "bounds.parquet"
    pq.write_table(
        pa.table(
            {
                "norm": ["PEPTLDE"],
                "invalid_taxid_count": pa.array([invalid], type=pa.int64()),
                "requires_raw_taxids": [False],
            }
        ),
        bounds,
    )
    output = tmp_path / "peptides.parquet"
    assert refresh._aggregate_owners(owners, bounds, taxonomy_preparation, output, tmp_path, 1024**2) == 1
    actual = pq.read_table(output).to_pylist()[0]
    assert actual == {
        "norm": "PEPTLDE",
        "catalogue": True,
        "appended": True,
        "owner_count": 2,
        **_outcome(oracle, set().union(*taxa), complete=all(complete)),
    }


def test_retaining_owner_can_change_lca_and_restore_search_completeness(taxonomy_preparation, tmp_path):
    oracle = runner.taxonomy_resolver(taxonomy_preparation)
    owners = _owners(
        tmp_path / "owners.parquet", [{**_outcome(oracle, [11, 12], complete=True), "source": "catalogue"}]
    )
    bounds = tmp_path / "bounds.parquet"
    pq.write_table(
        pa.table(
            {"norm": ["PEPTLDE"], "invalid_taxid_count": pa.array([0], type=pa.int64()), "requires_raw_taxids": [False]}
        ),
        bounds,
    )
    output = tmp_path / "peptides.parquet"
    refresh._aggregate_owners(owners, bounds, taxonomy_preparation, output, tmp_path, 1024**2)
    actual = pq.read_table(output).to_pylist()[0]
    assert actual["all_hit_lca"] == 10
    assert actual["search_complete"] is True
    assert actual["status"] == "complete_hit"
    assert _outcome(oracle, [11, 12, 21], complete=False)["all_hit_lca"] is None


def test_ambiguous_invalid_union_does_not_complete_science(taxonomy_preparation, tmp_path):
    oracle = runner.taxonomy_resolver(taxonomy_preparation)
    owners = _owners(tmp_path / "owners.parquet", [{**_outcome(oracle, [11, 99])}])
    bounds = tmp_path / "bounds.parquet"
    pq.write_table(
        pa.table(
            {"norm": ["PEPTLDE"], "invalid_taxid_count": pa.array([2], type=pa.int64()), "requires_raw_taxids": [True]}
        ),
        bounds,
    )
    with pytest.raises(ValueError, match="requires complete raw evidence"):
        refresh._aggregate_owners(
            owners, bounds, taxonomy_preparation, tmp_path / "incomplete.parquet", tmp_path, 1024**2
        )


def test_reference_presence_is_retained_owner_union(taxonomy_preparation, tmp_path):
    oracle = runner.taxonomy_resolver(taxonomy_preparation)
    owners = _owners(
        tmp_path / "owners.parquet",
        [
            {**_outcome(oracle, [11], references={"uhgp90"})},
            {**_outcome(oracle, [12], references={"human"})},
        ],
    )
    bounds = tmp_path / "bounds.parquet"
    pq.write_table(
        pa.table(
            {"norm": ["PEPTLDE"], "invalid_taxid_count": pa.array([0], type=pa.int64()), "requires_raw_taxids": [False]}
        ),
        bounds,
    )
    output = tmp_path / "peptides.parquet"
    refresh._aggregate_owners(owners, bounds, taxonomy_preparation, output, tmp_path, 1024**2)
    value = pq.read_table(output).to_pylist()[0]
    assert value["uhgp90_hit"] is True
    assert value["host_crap_present"] is True
    assert value["uhgp_search_complete"] is True


@pytest.fixture
def refresh_generation(tmp_path, taxonomy_preparation, monkeypatch):
    monkeypatch.setattr(reports, "validate_refresh_preparation", lambda _root: None)
    monkeypatch.setattr(reports, "validate_refreshed_report", lambda _root, _name: None)
    historical = tmp_path / "historical"
    current = tmp_path / "current"
    historical.mkdir()
    (current / "reporting/pooled").mkdir(parents=True)
    runner.write_json(current / "PREPARED.json", {"schema": "toy_report_refresh", "status": "complete"})
    observations = []
    for index, probability in enumerate(["0.99", "0.999", "0.98"], start=1):
        observations.append(
            (
                f"id{index}",
                {
                    "run": "run",
                    "spectrum": f"run.{index}.{index}.2",
                    "normalized_sequence": "PEPTLDE",
                    "primary_reference_assignment": index == 1,
                    "primary_appended_assignment": index != 1,
                    "primary_unresolved_assignment": False,
                    "psm_raw": json.dumps({"Probability": probability}),
                },
            )
        )
    old_observations = _observations(historical / "observations.parquet", observations)
    new_observations = _observations(current / "observations.parquet", observations[:2])
    old_reporting = historical / "REPORTING.json"
    runner.write_json(
        old_reporting,
        {
            "schema": reports.RESULTS_SCHEMA,
            "status": "complete",
            "outputs": {"pooled_observations": runner.identity(old_observations)},
        },
    )
    runner.write_json(
        current / "reporting/pooled/COMPLETE.json",
        {
            "schema": reports.RESULTS_SCHEMA,
            "status": "complete",
            "inputs": {"prepared": runner.identity(current / "PREPARED.json")},
            "outputs": {"pooled_observations": runner.identity(new_observations)},
        },
    )
    old_inputs = historical / "INPUTS.json"
    runner.write_json(old_inputs, {"native_results": runner.identity(old_reporting)})
    preparation = historical / "PREPARATION.json"
    runner.write_json(
        preparation,
        {
            "schema": "package_mapping_preparation/v1",
            "complete": True,
            "scientific_model": refresh.queries.MODEL,
            "policy": refresh.queries.POLICY,
            "population": {"owners": 3, "norms": 1},
            "cohort_input_manifest": runner.identity(old_inputs),
            **taxonomy_preparation,
        },
    )
    scan = historical / "SCAN.json"
    runner.write_json(
        scan,
        {
            "scientific_model": refresh.queries.MODEL,
            "policy": refresh.queries.POLICY,
            "complete": True,
            "execution_complete": True,
            "queries_consumed": True,
        },
    )
    oracle = runner.taxonomy_resolver(taxonomy_preparation)
    owners = _owners(
        historical / "owners.parquet",
        [
            {**_outcome(oracle, [11]), "source": "catalogue", "bag_query_id": 1},
            {**_outcome(oracle, [12]), "source": "appended", "bag_query_id": 2},
            {**_outcome(oracle, [21], complete=False), "source": "appended", "bag_query_id": 3},
        ],
    )
    peptides = historical / "peptides.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "norm": "PEPTLDE",
                    "catalogue": True,
                    "appended": True,
                    "owner_count": 3,
                    **_outcome(oracle, [11, 12, 21], complete=False),
                }
            ],
            schema=reduction.PEPTIDE_SCHEMA,
        ),
        peptides,
    )
    reduced = historical / "REDUCTION.json"
    runner.write_json(
        reduced,
        {
            "scientific_model": refresh.queries.MODEL,
            "policy": refresh.queries.POLICY,
            "complete": True,
            "execution_complete": True,
            "preparation": runner.identity(preparation),
            "scan": runner.identity(scan),
            "files": {
                "owner_outcomes.parquet": runner.identity(owners),
                "peptide_maps.parquet": runner.identity(peptides),
            },
        },
    )
    runner.write_json(
        historical / "COMPLETE.json",
        {
            "schema": "figure5_intact_taxonomy/v1",
            "status": "complete",
            "inputs": {
                "preparation": runner.identity(preparation),
                "reduction": runner.identity(reduced),
                "native_results": runner.identity(old_reporting),
                "scan": runner.identity(scan),
            },
        },
    )
    catalogue = tmp_path / "food_catalogue.csv"
    catalogue.write_text(
        "species_taxid,food_name,food_group,evidence_term,species\n11,Named plant,plant,FOODON:1,name 11\n"
    )
    ontology = tmp_path / "food.owl"
    ontology.write_text("tiny reviewed ontology")
    food = tmp_path / "FOOD_CATALOGUE.json"

    def food_identity(path):
        return {"path": str(path), "sha256": runner.identity(path)["sha256"], "bytes": path.stat().st_size}

    runner.write_json(
        food,
        {
            "schema": "figure5_food_catalogue/v1",
            "inputs": {"reviewed_selection": food_identity(catalogue)},
            "sources": [{"identity": food_identity(ontology)}],
            "outputs": {"food_catalogue.csv": food_identity(catalogue)},
        },
    )
    return current, historical, food


def test_public_refresh_reaggregates_changed_lca_and_memberships(refresh_generation, tmp_path):
    current, historical, food = refresh_generation
    output = tmp_path / "refreshed"
    result = refresh.refresh(current, historical, output, memory_gb=1, food_catalogue=food)
    assert result["acceptance"] == refresh.entrapment.REPORTED_PSM_ACCEPTANCE
    assert result["population"]["accepted_psms"] == 2
    assert result["population"]["peptide_count"] == 1
    lca = pq.read_table(result["outputs"]["peptide_lca"]["path"]).to_pylist()[0]
    assert lca["all_hit_lca"] == 10
    assert lca["search_complete"] is True
    assert lca["status"] == "complete_hit"
    assert lca["owner_count"] == 2
    assert lca["catalogue"] is True
    assert lca["appended"] is True
    assert lca["an_only_species"] is None
    assert pq.read_table(result["outputs"]["identifications_by_run"]["path"]).to_pylist() == [
        {"sample": "run", "norm": "PEPTLDE", "catalogue": True, "appended": True}
    ]
    preparation = runner.read_json(output / "preparation/PREPARATION.json")
    assert preparation["schema"] == refresh.SUBSET_SCHEMA
    assert "database" not in preparation


def test_empty_qualifying_population_emits_typed_empty_science(refresh_generation, tmp_path):
    current, historical, food = refresh_generation
    observations = _observations(current / "observations.parquet", [])
    receipt = current / "reporting/pooled/COMPLETE.json"
    report = runner.read_json(receipt)
    report["outputs"]["pooled_observations"] = runner.identity(observations)
    runner.write_json(receipt, report)
    output = tmp_path / "empty_refresh"
    result = refresh.refresh(current, historical, output, memory_gb=1, food_catalogue=food)
    assert result["population"]["accepted_psms"] == 0
    assert pq.read_metadata(result["outputs"]["peptide_lca"]["path"]).num_rows == 0
    assert pq.read_metadata(result["outputs"]["identifications_by_run"]["path"]).num_rows == 0
    assert (output / "data/mapping_by_assignment.csv").read_text() == "assignment,status,distinct_peptides\n"


def test_late_restored_mtime_source_mutation_prevents_completion(refresh_generation, tmp_path, monkeypatch):
    current, historical, food = refresh_generation
    food_counts = refresh.taxonomy._food_counts
    source = historical / "owners.parquet"
    original = source.stat()

    def mutate_after_data(data, catalogue):
        result = food_counts(data, catalogue)
        payload = source.read_bytes()
        changed = bytes([payload[0] ^ 1]) + payload[1:]
        assert changed != payload
        assert len(changed) == len(payload)
        source.write_bytes(changed)
        os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
        return result

    monkeypatch.setattr(refresh.taxonomy, "_food_counts", mutate_after_data)
    output = tmp_path / "incomplete_refresh"
    with pytest.raises(ValueError):
        refresh.refresh(current, historical, output, memory_gb=1, food_catalogue=food)
    assert not (output / "COMPLETE.json").exists()


def test_subset_adapter_rejects_rebound_unfiltered_acceptance(refresh_generation, tmp_path):
    current, historical, food = refresh_generation
    output = tmp_path / "refreshed"
    refresh.refresh(current, historical, output, memory_gb=1, food_catalogue=food)
    preparation_path = output / "preparation/PREPARATION.json"
    preparation = runner.read_json(preparation_path)
    preparation["acceptance"] = {"reported_psm_probability_minimum": 0.5}
    runner.write_json(preparation_path, preparation)
    reduction_path = output / "reduction/REDUCTION.json"
    reduced = runner.read_json(reduction_path)
    reduced["preparation"] = runner.identity(preparation_path)
    runner.write_json(reduction_path, reduced)
    with pytest.raises(ValueError, match="exact complete retained-owner derivation"):
        refresh.figure_data._read_completed(output / "preparation", output / "reduction")


def test_producer_closure_guards_rank_annotation_helper_bytes(tmp_path, monkeypatch):
    original = Path(refresh.figure_tables.__file__)
    helper = tmp_path / original.name
    helper.write_bytes(original.read_bytes())
    monkeypatch.setattr(refresh.figure_tables, "__file__", str(helper))
    checks = reduction._Identities()
    producers = refresh._checked_producers(checks)
    assert producers["figure_tables"] == runner.identity(helper)
    assert {
        "queries",
        "native_runner",
        "isobaric_taxonomy",
        "species_contribution",
        "figure_sources",
    } <= producers.keys()
    before = helper.stat()
    data = helper.read_bytes()
    helper.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    os.utime(helper, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError):
        refresh._recheck(checks)
