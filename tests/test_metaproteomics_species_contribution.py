import json
import os
from pathlib import Path

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import isobaric_workers
from experiments.metaproteomics_explorations import species_contribution as contribution
from experiments.metaproteomics_explorations.isobaric_taxonomy import ReferenceFiles
from outputs import anchor_mapping_inputs as native_inputs
from outputs.anchor_mapping_evidence import membership_hash


@pytest.fixture
def species_evidence():
    table = pd.DataFrame(
        {
            "norm": ["CANONICAL", "SHARED", "ADDITION", "NEW", "HOMONYM", "AMBIGUOUS"],
            "catalogue": [True, True, False, False, True, False],
            "appended": [False, True, True, True, False, True],
            "species_taxid": pd.array([11, 11, 11, 12, 13, None], dtype="Int64"),
            "species": ["Species A", "Species A", "Species A", "Same name", "Same name", None],
            "uniref_hit": [True] * 6,
            "uhgp90_hit": [True, True, True, False, True, False],
        }
    )
    for rank in contribution.RANKS[:-1]:
        table[rank] = f"common {rank}"
    table["catalogue_only"] = table["catalogue"] & ~table["appended"]
    table["shared_assignments"] = table["catalogue"] & table["appended"]
    return table


def test_cohort_appended_support_takes_precedence_across_runs():
    evidence = pd.DataFrame(
        [
            {"sample": "a", "norm": "PEPTIDE", "catalogue": False, "appended": True},
            {"sample": "b", "norm": "PEPTIDE", "catalogue": True, "appended": False},
            {"sample": "a", "norm": "NOVEL", "catalogue": False, "appended": True},
            {"sample": "b", "norm": "NOVEL", "catalogue": False, "appended": True},
        ]
    )
    population = contribution.peptide_populations(evidence).set_index("norm")
    assert population.index.tolist() == ["NOVEL", "PEPTIDE"]
    assert population.loc["PEPTIDE", "catalogue"]
    assert not population.loc["PEPTIDE", "catalogue_only"]
    assert population.loc["NOVEL", "appended"]
    assert population.loc["PEPTIDE", "shared_assignments"]


def test_species_counts_partition_peptides_and_do_not_claim_ambiguous_species(species_evidence):
    annotated = contribution.annotate_species(species_evidence, {11, 13})
    counts = contribution.species_counts(annotated).set_index("species_taxid")
    assert counts.loc[
        11, ["catalogue_peptides", "appended_peptides", "shared_assignments_peptides", "total_peptides"]
    ].tolist() == [1, 2, 1, 3]
    assert counts.loc[12, "an_only_detected"]
    assert counts.loc[12, "beyond_uhgp90_peptides"] == 1
    assert not counts.loc[13, "an_only_detected"], "equal names must not collapse distinct taxonomy IDs"
    assert counts["total_peptides"].sum() == 5, "genus-only evidence cannot establish a new species"
    assert (counts["catalogue_peptides"] + counts["appended_peptides"]).equals(counts["total_peptides"])
    labels = annotated.set_index("norm")
    assert labels.loc["NEW", "an_only_species"]
    assert not labels.loc["AMBIGUOUS", "an_only_species"]
    assert not labels.loc["ADDITION", "beyond_uhgp90"], "AN contribution and catalogue absence are distinct"


def test_unassessed_baseline_does_not_become_species_absence(species_evidence):
    annotated = contribution.annotate_species(species_evidence, {11, 13})
    annotated["an_only_species"] = pd.Series(pd.NA, index=annotated.index, dtype="boolean")
    counts = contribution.species_counts(annotated).set_index("species_taxid")
    assert counts.index.tolist() == [11, 12, 13]
    assert counts["an_only_detected"].isna().all()
    assert counts["total_peptides"].to_dict() == {11: 3, 12: 1, 13: 1}


def test_duplicate_peptide_taxonomy_is_rejected(species_evidence):
    duplicated = pd.concat([species_evidence, species_evidence.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="exactly one row"):
        contribution.annotate_species(duplicated, {11, 13})


def test_baseline_markers_survive_assignment_and_food_subsets(species_evidence):
    annotated = contribution.annotate_species(species_evidence, {11})
    subset = annotated.loc[annotated["norm"].isin(["ADDITION", "HOMONYM"])]
    counts = contribution.species_counts(subset).set_index("species_taxid")
    assert not counts.loc[11, "an_only_detected"], "appended-only subset still has independent AN- support"
    assert counts.loc[13, "an_only_detected"], "catalogue-assigned AN+ does not imply AN- support"
    assert counts.loc[13, "catalogue_peptides"] == 1


@pytest.fixture
def frozen_inputs(tmp_path):
    directory = tmp_path / contribution.DIRECTORY
    directory.mkdir(parents=True)
    uniref = directory / "uniref.faa"
    uhgp = directory / "uhgp.faa"
    nodes = directory / "nodes.dmp"
    names = directory / "names.dmp"
    uniref.write_text(
        ">UniRef100_exact TaxID=11\nWNNW\n"
        ">UniRef100_known TaxID=11\nWDDW\n"
        ">UniRef100_species TaxID=11\nPIIW\n"
        ">UniRef100_other TaxID=12\nWGG\nGGW\n"
        ">UniRef100_unknown TaxID=999\nWDDW\n"
    )
    uhgp.write_text(">UHGP\nWNGGW\n")
    taxa = [
        (1, 1, "no rank", "root"),
        (2, 1, "superkingdom", "Bacteria"),
        (10, 2, "genus", "Test genus"),
        (11, 10, "species", "Species A"),
        (12, 10, "species", "Species B"),
    ]
    nodes.write_text("".join(f"{taxid}\t|\t{parent}\t|\t{rank}\t|\n" for taxid, parent, rank, _ in taxa))
    names.write_text("".join(f"{taxid}\t|\t{name}\t|\t\t|\tscientific name\t|\n" for taxid, _, _, name in taxa))
    evidence = pd.DataFrame(
        [
            {"sample": "a", "norm": "WNNW", "catalogue": True, "appended": True},
            {"sample": "a", "norm": "CCCCCC", "catalogue": True, "appended": False},
            {"sample": "b", "norm": "PIIW", "catalogue": False, "appended": True},
            {"sample": "b", "norm": "WDDW", "catalogue": False, "appended": True},
        ]
    )
    evidence.to_parquet(directory / "evidence_by_run.parquet", index=False)
    contribution.peptide_populations(evidence)[["norm", "catalogue", "appended"]].to_parquet(
        directory / "queries.parquet", index=False
    )
    inputs = {
        "schema": contribution.INPUT_SCHEMA,
        "acceptance": contribution.REPORTED_PSM_ACCEPTANCE,
        "psm_probability": contribution._file_identity(Path(contribution.entrapment.__file__)),
        "run_memberships": {
            sample: {source: int(group[source].sum()) for source in ("catalogue", "appended")}
            for sample, group in evidence.groupby("sample")
        },
        "producer": {"historical_creator": "not the current execution producer"},
        "shards": 99,
        "mapping": contribution.MAPPING_RULES,
        "population": {"kind": "anplus_identifications", "search_arm": "uhgp90", "peptide_count": 4},
        "searches": {
            arm: {sample: {"validated_counts": {"background": 2, "prediction": 2}} for sample in ("a", "b")}
            for arm in ("uhgp90_standard", "uhgp90")
        },
        "references": {
            key: contribution._file_identity(path)
            for key, path in (("uniref100", uniref), ("uhgp90", uhgp), ("nodes", nodes), ("names", names))
        },
        "queries": contribution._file_identity(directory / "queries.parquet"),
        "evidence": contribution._file_identity(directory / "evidence_by_run.parquet"),
    }
    contribution._write_json_atomic(directory / "INPUTS.json", inputs)
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    original = {
        **inputs,
        "schema": "metaproteomics_isobaric_taxonomy/v1",
        "analysis_identity": {"cohort": {"samples": ["a", "b"]}},
    }
    contribution._write_json_atomic(baseline / "ORIGINAL.json", original)
    frozen_baseline = {
        "schema": native_inputs.SCHEMA,
        "scientific_model": native_inputs.MODEL,
        "acceptance": contribution.REPORTED_PSM_ACCEPTANCE,
        "population": {
            "kind": "identifications",
            "search_arm": "uhgp90_standard",
            "peptide_count": 1,
            "accepted_psms": 2,
            "catalogue_psms": 2,
            "appended_psms": 0,
            "acceptance": contribution.REPORTED_PSM_ACCEPTANCE,
        },
        "analysis_identity": original["analysis_identity"],
        "searches": original["searches"],
        "references": original["references"],
        "accepted_counts": {
            "uhgp90_standard": {sample: {"catalogue": 1, "appended": 0} for sample in ("a", "b")},
            "uhgp90": inputs["run_memberships"],
        },
        "run_memberships": {
            sample: {
                source: {
                    "accepted": int(source == "catalogue"),
                    "unique_normalized_peptides": int(source == "catalogue"),
                    "normalized_membership_sha256": membership_hash({"BASELINE"} if source == "catalogue" else set()),
                }
                for source in ("catalogue", "appended")
            }
            for sample in ("a", "b")
        },
        "original_inputs": contribution._file_identity(baseline / "ORIGINAL.json"),
        "probability_filter": contribution._file_identity(Path(contribution.entrapment.__file__)),
        "input_contract": contribution._file_identity(Path(native_inputs.__file__)),
    }
    contribution._write_json_atomic(baseline / "INPUTS.json", frozen_baseline)
    pd.DataFrame({"norm": ["BASELINE"], "species_taxid": pd.array([12], dtype="Int64")}).to_parquet(
        baseline / "baseline_peptide_lca.parquet", index=False
    )
    pd.DataFrame({"sample": ["a", "b"], "norm": ["BASELINE", "BASELINE"]}).to_parquet(
        baseline / "baseline_memberships.parquet", index=False
    )
    contribution._write_json_atomic(
        baseline / "BASELINE.json",
        {
            "schema": "anchor_anminus_comparison/v1",
            "scientific_model": "spectrum_constrained_mass_intervals/v1",
            "execution_complete": True,
            "search_arm": "uhgp90_standard",
            "acceptance": contribution.REPORTED_PSM_ACCEPTANCE,
            "probability_filter": frozen_baseline["probability_filter"],
            "inputs": {"original_input_manifest": contribution._file_identity(baseline / "INPUTS.json")},
            "references": inputs["references"],
            "outputs": {
                name: contribution._file_identity(baseline / name)
                for name in ("baseline_peptide_lca.parquet", "baseline_memberships.parquet")
            },
        },
    )
    return tmp_path, directory, inputs


def _grid_directory(directory: Path) -> Path:
    record = json.loads((directory / "PLAN.json").read_text())
    return directory / "partitions" / contribution._json_digest(record)


def _map_grid(root, query_shards=2, reference_partitions=2):
    contribution.plan(
        query_shards=query_shards,
        reference_partitions=reference_partitions,
        validation_workers=2,
        output_root=root,
    )
    for shard in range(query_shards * reference_partitions):
        contribution.map_shard(shard=shard, output_root=root)


def test_grid_execution_preserves_all_hit_taxonomy_and_species_contributions(frozen_inputs):
    root, directory, inputs = frozen_inputs
    _map_grid(root)
    queries = pd.read_parquet(inputs["queries"]["path"])
    references = inputs["references"]
    whole = contribution.scan_peptides(
        queries["norm"].tolist(),
        ReferenceFiles(*(Path(references[key]["path"]) for key in ("uniref100", "uhgp90", "nodes", "names"))),
    )
    partials = []
    for q in range(2):
        for r in range(2):
            partial = pd.read_parquet(_grid_directory(directory) / f"{q}_{r}.parquet")
            assert partial["norm"].tolist() == queries.iloc[q::2]["norm"].tolist()
            partials.append(partial)
    # Both workers own hits; the merge must widen across partition boundaries.
    wn_hits = [part.set_index("norm").loc["WNNW", "taxid"] for part in partials if "WNNW" in set(part["norm"])]
    assert wn_hits == [11, 12]
    contribution.merge(output_root=root, baseline_comparison=root / "baseline")
    table = contribution.load_taxonomy(root)
    pd.testing.assert_frame_equal(table[whole.columns], whole, check_dtype=False)
    rows = table.set_index("norm")
    assert rows.loc["WNNW", "taxid"] == 10
    assert rows.loc["WNNW", "uniref_depth"] == 0
    assert rows.loc["WNNW", "uhgp90_depth"] == 1
    assert rows.loc["WDDW", "taxonomy_incomplete"]
    assert pd.isna(rows.loc["WDDW", "species_taxid"])
    assert rows.loc["PIIW", "an_only_species"]
    assert rows.loc["PIIW", "beyond_uhgp90"]
    counts = pd.read_csv(directory / contribution.SPECIES_TABLE)
    assert counts[["species_taxid", "appended_peptides", "total_peptides"]].to_numpy().tolist() == [[11, 1, 1]]
    by_run = pd.read_csv(directory / contribution.SPECIES_RUN_TABLE)
    assert by_run[["sample", "species_taxid", "total_peptides"]].to_numpy().tolist() == [["b", 11, 1]]


@pytest.mark.parametrize("damage", ["missing", "mixed", "duplicated", "population", "output", "extra"])
def test_merge_rejects_incomplete_or_mixed_grid(frozen_inputs, damage):
    root, directory, _ = frozen_inputs
    _map_grid(root)
    cell = _grid_directory(directory) / "0_0.json"
    manifest = json.loads(cell.read_text())
    if damage == "missing":
        cell.unlink()
    elif damage == "mixed":
        manifest["plan_digest"] = "old execution plan"
        contribution._write_json_atomic(cell, manifest)
    elif damage == "duplicated":
        manifest["reference_partition"] = 1
        contribution._write_json_atomic(cell, manifest)
    elif damage == "population":
        output = Path(manifest["output"]["path"])
        partial = pd.read_parquet(output).iloc[1:]
        partial.to_parquet(output, index=False)
        manifest["output"] = contribution._file_identity(output)
        contribution._write_json_atomic(cell, manifest)
    elif damage == "output":
        Path(manifest["output"]["path"]).write_bytes(b"changed")
    else:
        contribution._write_json_atomic(_grid_directory(directory) / "2_0.json", manifest)
    with pytest.raises(ValueError, match=r"grid|identity changed"):
        contribution.merge(output_root=root, baseline_comparison=root / "baseline")
    assert not (directory / "MAPPING.json").exists()


def test_replanning_reuses_unchanged_frozen_populations_and_rejects_old_execution(frozen_inputs):
    root, directory, _ = frozen_inputs
    frozen = {
        name: (directory / name).read_bytes() for name in ("INPUTS.json", "queries.parquet", "evidence_by_run.parquet")
    }
    _map_grid(root)
    contribution.merge(output_root=root, baseline_comparison=root / "baseline")
    original = contribution.load_taxonomy(root)
    contribution.plan(query_shards=1, reference_partitions=2, validation_workers=2, output_root=root)
    assert all((directory / name).read_bytes() == content for name, content in frozen.items())
    with pytest.raises(ValueError, match="plan identity changed"):
        contribution.load_taxonomy(root)
    with pytest.raises(ValueError, match="grid"):
        contribution.merge(output_root=root, baseline_comparison=root / "baseline")
    for shard in range(2):
        contribution.map_shard(shard=shard, output_root=root)
    contribution.merge(output_root=root, baseline_comparison=root / "baseline")
    pd.testing.assert_frame_equal(contribution.load_taxonomy(root), original)


@pytest.mark.parametrize("damage", ["nested_identity", "rules", "cohort", "population", "bounds"])
def test_plan_does_not_publish_until_frozen_provenance_is_valid(frozen_inputs, damage):
    root, directory, inputs = frozen_inputs
    if damage == "nested_identity":
        source = directory / "accepted_psms.tsv"
        source.write_text("frozen source")
        inputs["searches"]["uhgp90"]["a"]["source"] = contribution._file_identity(source)
        source.write_text("changed source")
    elif damage == "rules":
        inputs["mapping"] = {**inputs["mapping"], "depth": 1}
    elif damage == "cohort":
        del inputs["searches"]["uhgp90"]["b"]
    elif damage == "population":
        path = directory / "queries.parquet"
        pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
        inputs["queries"] = contribution._file_identity(path)
    contribution._write_json_atomic(directory / "INPUTS.json", inputs)
    with pytest.raises(ValueError):
        contribution.plan(
            query_shards=5 if damage == "bounds" else 2,
            reference_partitions=2,
            validation_workers=2,
            output_root=root,
        )
    assert not (directory / "PLAN.json").exists()


@pytest.mark.parametrize("binding", ["inputs", "producer", "shards", "output"])
def test_load_taxonomy_requires_complete_execution_relationship(frozen_inputs, binding):
    root, directory, _ = frozen_inputs
    _map_grid(root)
    contribution.merge(output_root=root, baseline_comparison=root / "baseline")
    path = directory / "MAPPING.json"
    manifest = json.loads(path.read_text())
    if binding == "inputs":
        manifest["inputs"] = manifest["plan"]
    elif binding == "producer":
        manifest["producer"] = {"stale": "code"}
    elif binding == "shards":
        manifest["shards"] = manifest["shards"][:-1]
    else:
        output = directory / "peptide_lca.parquet"
        pd.read_parquet(output).iloc[1:].to_parquet(output, index=False)
    contribution._write_json_atomic(path, manifest)
    with pytest.raises(ValueError, match=r"stale or mixed|identity changed"):
        contribution.load_taxonomy(root)


@pytest.fixture
def planned_grid(frozen_inputs):
    root, directory, inputs = frozen_inputs
    contribution.plan(query_shards=2, reference_partitions=2, validation_workers=1, output_root=root)
    record = json.loads((directory / "PLAN.json").read_text())
    destination = directory / "partitions" / contribution._json_digest(record)
    return root, destination, inputs


def test_resume_retains_committed_outputs_and_replaces_uncommitted_cells(planned_grid):
    root, destination, inputs = planned_grid
    contribution.map_shard(shard=0, output_root=root)
    committed = {
        path: contribution._file_identity(path) for path in (destination / "0_0.json", destination / "0_0.parquet")
    }
    (destination / "0_1.parquet").write_bytes(b"interrupted before the completion marker")

    isobaric_workers.run(output_root=root, workers=min(2, len(os.sched_getaffinity(0))))

    assert {path: contribution._file_identity(path) for path in committed} == committed
    assert {path.name for path in destination.glob("*.json")} == {
        "0_0.json",
        "0_1.json",
        "1_0.json",
        "1_1.json",
    }
    contribution.merge(output_root=root, baseline_comparison=root / "baseline")
    taxonomy = contribution.load_taxonomy(root)
    queries = pd.read_parquet(inputs["queries"]["path"])
    assert set(taxonomy["norm"]) == set(queries["norm"])
    complete = {
        path: contribution._file_identity(path)
        for path in destination.iterdir()
        if path.suffix in {".json", ".parquet"}
    }

    isobaric_workers.run(output_root=root, workers=1)

    assert {path: contribution._file_identity(path) for path in complete} == complete


@pytest.mark.parametrize("damage", ["plan", "output", "population"])
def test_corrupt_commit_is_rejected_before_scheduling_missing_cells(planned_grid, damage):
    root, destination, _ = planned_grid
    contribution.map_shard(shard=0, output_root=root)
    marker = destination / "0_0.json"
    manifest = json.loads(marker.read_text())
    output = Path(manifest["output"]["path"])
    if damage == "plan":
        manifest["plan_digest"] = "another plan"
        contribution._write_json_atomic(marker, manifest)
    elif damage == "output":
        output.write_bytes(b"corrupt committed parquet")
    else:
        pd.read_parquet(output).iloc[1:].to_parquet(output, index=False)
        manifest["output"] = contribution._file_identity(output)
        contribution._write_json_atomic(marker, manifest)
    damaged = {path: path.read_bytes() for path in (marker, output)}

    with pytest.raises(ValueError):
        isobaric_workers.run(output_root=root, workers=1)

    assert {path: path.read_bytes() for path in damaged} == damaged
    assert not (destination / "0_1.json").exists()
    assert not (destination / "0_1.parquet").exists()


def test_report_probability_filter_requires_qualifying_psm_before_peptide_deduplication(tmp_path):
    rows = [
        {"Peptide": "PEPTIDE", "Protein": "catalogue", "Probability": "0.989999"},
        {"Peptide": "PEPTIDE", "Protein": "catalogue", "Probability": "0.99"},
        {"Peptide": "APPENDED", "Protein": "a|alphanovo_1", "Probability": "0.99"},
        {"Peptide": "LOWTARGET", "Protein": "catalogue", "Probability": "0.98"},
        {"Peptide": "LOWADDITION", "Protein": "a|alphanovo_2", "Probability": "0.98"},
        {"Peptide": "DECOYPEPTIDE", "Protein": "rev_catalogue", "Probability": "1"},
    ]
    report = tmp_path / "psm.tsv"
    pd.DataFrame(rows).assign(**{"Spectrum File": "run_a"}).to_csv(report, sep="\t", index=False)
    assert contribution._accepted_peptides(report) == {
        "catalogue": {contribution.normalize_peptide_sequence("PEPTIDE")},
        "appended": {contribution.normalize_peptide_sequence("APPENDED")},
    }


def test_zero_qualifying_run_remains_in_bound_cohort_without_mapping_false_support(frozen_inputs):
    root, directory, inputs = frozen_inputs
    evidence = pd.read_parquet(inputs["evidence"]["path"])
    evidence = evidence.loc[evidence["sample"] == "a"].reset_index(drop=True)
    evidence.to_parquet(directory / "evidence_by_run.parquet", index=False)
    contribution.peptide_populations(evidence)[["norm", "catalogue", "appended"]].to_parquet(
        directory / "queries.parquet", index=False
    )
    inputs["run_memberships"]["b"] = {"catalogue": 0, "appended": 0}
    inputs["population"]["peptide_count"] = 2
    for key, name in (("queries", "queries.parquet"), ("evidence", "evidence_by_run.parquet")):
        inputs[key] = contribution._file_identity(directory / name)
    contribution._write_json_atomic(directory / "INPUTS.json", inputs)
    _map_grid(root)
    contribution.merge(output_root=root, baseline_comparison=root / "baseline")
    table = contribution.load_taxonomy(root)
    assert set(table["norm"]) == set(evidence["norm"])
    assert json.loads((directory / "INPUTS.json").read_text())["run_memberships"]["b"] == {
        "catalogue": 0,
        "appended": 0,
    }
    assert (directory / "MAPPING.json").exists()


def test_zero_qualifying_population_publishes_empty_typed_mapping(frozen_inputs):
    root, directory, inputs = frozen_inputs
    evidence = pd.read_parquet(inputs["evidence"]["path"]).iloc[:0]
    evidence.to_parquet(directory / "evidence_by_run.parquet", index=False)
    contribution.peptide_populations(evidence)[["norm", "catalogue", "appended"]].to_parquet(
        directory / "queries.parquet", index=False
    )
    inputs["run_memberships"] = {sample: {"catalogue": 0, "appended": 0} for sample in ("a", "b")}
    inputs["population"]["peptide_count"] = 0
    for key, name in (("queries", "queries.parquet"), ("evidence", "evidence_by_run.parquet")):
        inputs[key] = contribution._file_identity(directory / name)
    contribution._write_json_atomic(directory / "INPUTS.json", inputs)
    _map_grid(root, query_shards=1)
    contribution.merge(output_root=root, baseline_comparison=root / "baseline")
    table = contribution.load_taxonomy(root)
    assert table.empty
    assert table["catalogue"].dtype == bool
    assert table["appended"].dtype == bool
    assert pd.read_csv(directory / contribution.SPECIES_RUN_TABLE).empty
    assert (directory / "MAPPING.json").exists()
