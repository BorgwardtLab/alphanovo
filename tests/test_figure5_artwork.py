import copy
import json
import math
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from lxml import etree
from matplotlib.patches import Rectangle
from typer.main import get_command
from typer.testing import CliRunner

from experiments.metaproteomics_explorations import figure5_artwork as artwork
from experiments.metaproteomics_explorations import (
    figure5_assessments,
    figure5_pipeline,
    uhgp_clustering_align,
    uhgp_clustering_report,
)


def test_staged_render_rejects_input_mutation_during_publication(tmp_path, monkeypatch):
    source = tmp_path / "science.txt"
    source.write_text("original")
    identity = artwork.peptide_inputs.file_identity(source)
    publish = artwork.file_relations.publish_completed_directory

    def mutate_during_copy(private, destination):
        receipt = publish(private, destination)
        source.write_text("changed!")
        return receipt

    def render(private, root):
        private.mkdir()
        record = {"status": "complete", "inputs": {"science": identity}}
        artwork._write(private / "COMPLETE.json", record)
        return record

    monkeypatch.setattr(artwork.file_relations, "publish_completed_directory", mutate_during_copy)
    destination = tmp_path / "published"
    with pytest.raises(ValueError, match="changed"):
        artwork._staged_render(render, destination, tmp_path)
    assert not destination.exists()
    assert source.read_text() == "changed!"


def test_guarded_publication_preserves_a_replaced_destination(tmp_path):
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    artwork._write(private / "COMPLETE.json", {"status": "complete"})
    destination = tmp_path / "published"
    original = tmp_path / "our-published-family"
    checks = 0

    def validate():
        nonlocal checks
        checks += 1
        if checks == 2:
            destination.rename(original)
            destination.mkdir()
            (destination / "unrelated.txt").write_text("preserved")
            raise ValueError("Source changed")

    with pytest.raises(RuntimeError, match="refusing unrelated cleanup"):
        artwork._publish_guarded(private, destination, validate)
    assert (destination / "unrelated.txt").read_text() == "preserved"
    assert (original / "COMPLETE.json").is_file()
    shutil.rmtree(original)


def test_staged_render_validates_portable_panel_outputs_and_external_inputs(tmp_path):
    science = tmp_path / "science.txt"
    science.write_text("external science")
    binding = artwork.peptide_inputs.file_identity(science)

    def render(private, root):
        panel = private / "artwork/panels/crossfit_design.pdf"
        panel.parent.mkdir(parents=True)
        panel.write_bytes(b"completed panel")
        identity = artwork.peptide_inputs.file_identity(panel)
        portable = {"path": "panels/crossfit_design.pdf", "sha256": identity["sha256"], "size": identity["size"]}
        record = {"status": "complete", "inputs": {"science": binding}, "panels": {"outputs": {"pdf": portable}}}
        artwork._write(private / "COMPLETE.json", record)
        return record

    output = tmp_path / "published"
    artwork._staged_render(render, output, tmp_path)
    assert (output / "artwork/panels/crossfit_design.pdf").read_bytes() == b"completed panel"
    assert artwork._json(output / "COMPLETE.json")["inputs"]["science"] == binding


@pytest.mark.parametrize("location", ["inputs", "outputs"])
def test_relative_identity_cannot_escape_private_output_guard(tmp_path, location):
    science = tmp_path / "science.txt"
    science.write_text("external science")
    binding = artwork.peptide_inputs.file_identity(science)
    binding["path"] = "../../science.txt"
    private = tmp_path / "private"
    private.mkdir()
    with pytest.raises(ValueError, match="declared internal outputs"):
        list(artwork._external_identities({location: {"science": binding}}, private))


def test_relative_panel_identity_must_match_completed_bytes(tmp_path):
    panel = tmp_path / "artwork/panels/crossfit_design.pdf"
    panel.parent.mkdir(parents=True)
    panel.write_bytes(b"completed panel")
    binding = artwork.peptide_inputs.file_identity(panel)
    binding["path"] = "panels/crossfit_design.pdf"
    panel.write_bytes(b"changed artwork")
    with pytest.raises(ValueError, match="Relative artwork output changed"):
        list(artwork._external_identities({"outputs": {"pdf": binding}}, tmp_path))


@pytest.fixture
def endpoints():
    return {
        "psm": {
            label: {"reference": 7, "appended": 2, "unresolved": 1, "total": 10} for label in (artwork.MINUS, "AN+")
        },
        "ambiguity_groups": {
            label: {
                "reference_only": 3,
                "appended_only": 2,
                "shared_source": 1,
                "any_appended": 3,
                "unresolved": 2,
                "total": 7,
            }
            for label in (artwork.MINUS, "AN+")
        },
    }


@pytest.fixture
def yields():
    return {
        "per_fold": [
            {"fold": fold, "heldout_an_only_groups": 2, "all12_an_only_groups": 4, "yield_percent": 50}
            for fold in "ABC"
        ]
    }


@pytest.mark.parametrize("height", [32, 39])
def test_search_yield_rows_fill_canvas_without_changing_endpoints(tmp_path, endpoints, height):
    original = copy.deepcopy(endpoints)
    with artwork.manuscript_style():
        fig = artwork._figure(artwork.plot_settings.preset_sizes["0.2"], height)
        artwork._assignment(fig, (0, 0, *fig.get_size_inches() * 25.4), endpoints)
        record = artwork._save(fig, tmp_path / "assignment")
    artwork.plt.close(fig)
    assert record["ink"]["width"] >= 0.92
    assert record["ink"]["height"] >= 0.92
    assert endpoints == original


def test_search_yield_rows_reject_a_canvas_too_short_for_labels(endpoints):
    with artwork.manuscript_style():
        fig = artwork._figure(artwork.plot_settings.preset_sizes["0.2"], 18)
        try:
            with pytest.raises(ValueError, match="cannot fit"):
                artwork._assignment(fig, (0, 0, *fig.get_size_inches() * 25.4), endpoints)
        finally:
            artwork.plt.close(fig)


def test_endpoint_audit_overlap_is_preserved(endpoints, yields):
    artwork.validate_endpoints(endpoints, yields)
    assert endpoints["ambiguity_groups"]["AN+"]["unresolved"] == 2
    assert (
        sum(endpoints["ambiguity_groups"]["AN+"][key] for key in ("reference_only", "appended_only", "shared_source"))
        == 6
    )


@pytest.mark.parametrize("failure", ["psm_partition", "group_partition", "any_appended", "negative", "boolean"])
def test_invalid_endpoint_partition_fails(endpoints, yields, failure):
    if failure == "psm_partition":
        endpoints["psm"]["AN+"]["total"] += 1
    elif failure == "group_partition":
        endpoints["ambiguity_groups"]["AN+"]["total"] += 2
    elif failure == "any_appended":
        endpoints["ambiguity_groups"]["AN+"]["any_appended"] += 1
    else:
        endpoints["psm"]["AN+"]["appended"] = -1 if failure == "negative" else True
    with pytest.raises(ValueError):
        artwork.validate_endpoints(endpoints, yields)


def test_zero_yield_denominator_is_undefined(endpoints, yields):
    yields["per_fold"][0].update(all12_an_only_groups=0, yield_percent=None)
    artwork.validate_endpoints(endpoints, yields)
    yields["per_fold"][0]["yield_percent"] = 0
    with pytest.raises(ValueError, match="undefined"):
        artwork.validate_endpoints(endpoints, yields)


def test_main_caption_uses_filtered_counts_and_explicit_coverage(endpoints, yields):
    lca = pd.DataFrame(
        {
            "status": ["complete_hit", "complete_hit", "incomplete_search_known_hits"],
            "phylum_taxid": [2, None, 2],
            "phylum": ["Named phylum", None, "Named phylum"],
        }
    )
    caption = artwork._main_caption(endpoints, yields, lca)
    assert "Probability >= 0.99 inclusively" in caption
    assert "A: 2/4 (50.0%)" in caption
    assert "among 2 distinct" in caption
    assert "1 phylum-identified peptides" in caption
    assert "1 distinct peptide summaries retain incomplete" in caption
    assert "Incomplete evidence never establishes reference absence" in caption


def test_food_counts_keep_named_zero_and_recompute_whole_tail():
    rows = pd.DataFrame({"species_taxid": [1, 2, 3, 4], "food_group": ["Plant"] * 4, "appended_peptides": [0, 3, 7, 0]})
    canonical = {
        "checks": {
            "food_panels": {
                "main_bars": {
                    "groups": {
                        "Plant": {
                            "display_rows": [
                                {"food_name": "Named", "member_taxids": [1], "represented_species": 1},
                            ]
                        }
                    }
                }
            }
        }
    }
    display = artwork.food_display(rows, canonical)
    assert display[0]["member_taxids"] == [1]
    assert display[0]["appended_peptides"] == 0
    assert display[1]["member_taxids"] == [2, 3]
    assert display[1]["appended_peptides"] == 10
    assert display[1]["represented_species"] == 2


@pytest.fixture
def pooled_row():
    return {
        "observation_id": "o1",
        "run": "sample",
        "scan": 12,
        "charge": 2,
        "spectrum": "sample.12.12.2",
        "sequence": "PEPTIDEK",
        "normalized_sequence": "PEPTIDEK",
        "modified_form": "PEPTIDEK",
        "target": True,
        "peptide_report_member": True,
        "accepted": True,
        "primary_protein": "AN_false",
        "psm_report_row": 1,
        "psm_raw": "{}",
        "arm": "augmented",
        "protein_ids": '["AN_false", "ref"]',
        "appended_protein_ids": "[]",
        "appended_assignment": False,
        "primary_appended_assignment": False,
    }


@pytest.fixture
def example_criteria(tmp_path, monkeypatch):
    monkeypatch.setattr(artwork, "SHARED", tmp_path / "shared")
    source = artwork.SHARED / "outputs/uhgp_clustering_mechanism_20260927T095422Z/EXAMPLE_CRITERIA.json"
    artwork._write(source, {"declared_before_population_results": True, "maximum_examples": 3})
    return source, tmp_path / "validation"


def test_pooled_example_criteria_preserves_bytes_and_source_identity(example_criteria):
    source, output = example_criteria
    before = artwork.peptide_inputs.file_identity(source)
    modified = source.stat().st_mtime_ns
    record = artwork._copy_example_criteria(output)
    target = output / "EXAMPLE_CRITERIA.json"
    assert target.read_bytes() == source.read_bytes()
    assert record["source"] == before
    assert record["copy"] == artwork.peptide_inputs.file_identity(target)
    assert artwork._json(output / "EXAMPLE_CRITERIA_PROVENANCE.json") == record
    assert artwork.peptide_inputs.file_identity(source) == before
    assert source.stat().st_mtime_ns == modified


def test_pooled_example_criteria_requires_original_predeclaration(example_criteria):
    source, output = example_criteria
    source.write_text(json.dumps({"declared_before_population_results": False}))
    with pytest.raises(ValueError, match="original predeclared policy"):
        artwork._copy_example_criteria(output)
    assert not output.exists()


def test_pooled_example_criteria_requires_source(example_criteria):
    source, output = example_criteria
    source.unlink()
    with pytest.raises(FileNotFoundError):
        artwork._copy_example_criteria(output)
    assert not output.exists()


def test_pooled_example_criteria_never_overwrites_existing_policy(example_criteria):
    _, output = example_criteria
    target = output / "EXAMPLE_CRITERIA.json"
    artwork._write(target, {"retained": True})
    before = target.read_bytes()
    with pytest.raises(FileExistsError):
        artwork._copy_example_criteria(output)
    assert target.read_bytes() == before
    assert not (output / "EXAMPLE_CRITERIA_PROVENANCE.json").exists()


def test_pooled_bridge_retains_raw_false_an_mapping_without_support(pooled_row):
    observation, assignment = artwork._pooled_row(pooled_row, {})
    assert observation["protein_ids"] == ["AN_false", "ref"]
    assert observation["accepted"]
    assert not observation["appended_assignment"]
    assert not observation["appended_subsequence"]
    assert assignment["appended_proteins"] == []


def test_pooled_bridge_preserves_literal_and_il_parent_support(pooled_row):
    pooled_row.update(protein_ids='["AN_ok", "ref"]', appended_protein_ids='["AN_ok"]', appended_assignment=True)
    observation, assignment = artwork._pooled_row(pooled_row, {"AN_ok": "PEPTLDEK"})
    assert observation["full_length_appended_normalized"]
    assert not observation["full_length_appended_literal"]
    assert assignment["appended_recovery"] == ["full_length_normalized_only"]


def test_new_pooled_population_has_fresh_unscreened_states(tmp_path, pooled_row):
    source = tmp_path / "input.parquet"
    second = dict(pooled_row, observation_id="o2", arm="standard", primary_protein="ref", protein_ids='["ref"]')
    pd.DataFrame([pooled_row, second]).to_parquet(source, index=False)
    counts, census = artwork._pooled_population(
        source, pd.DataFrame(columns=["protein_id", "parent_sequence"]), tmp_path
    )
    peptides = pd.read_parquet(tmp_path / "peptides.parquet")
    assert counts == {"AN+": 1, "AN-": 1}
    assert census["union_norms"] == 1
    assert peptides.accepted_an_minus.all()
    assert peptides.accepted_an_plus.all()
    assert peptides.baseline_exact_status.tolist() == ["not_screened"]
    assert peptides.baseline_spectrum_status.tolist() == ["not_screened"]
    assert peptides.incomplete_screening.all()


@pytest.fixture
def raw_root(tmp_path):
    (tmp_path / "population").mkdir()
    (tmp_path / "mapping").mkdir()
    (tmp_path / "spectra/raw").mkdir(parents=True)
    artwork._write(tmp_path / "population/INPUTS.json", {"runs": ["a", "b"]})
    pd.DataFrame({"norm": ["PEPTIDEK"]}).to_parquet(tmp_path / "mapping/eligible.parquet", index=False)
    pd.DataFrame(
        {"observation_id": ["a", "b"], "norm": ["PEPTIDEK"] * 2, "arm": ["AN+"] * 2, "accepted": [True] * 2}
    ).to_parquet(tmp_path / "population/observations.parquet", index=False)
    for index, (owner, state) in enumerate((("a", "complete"), ("b", "invalid"))):
        pd.DataFrame({"observation_id": [owner], "status": [state]}).to_parquet(
            tmp_path / f"spectra/raw/{index:03d}.parquet", index=False
        )
    return tmp_path


def test_all_raw_owners_retained_and_invalid_never_becomes_negative(raw_root):
    artwork.reconcile_owners(raw_root)
    completed = artwork._json(raw_root / "spectra/RAW_RECONCILIATION.json")
    assert completed["observations"] == 2
    assert completed["states"]["invalid"] == 1
    assert completed["status"] == "complete"
    assert not completed["coverage_complete"]


@pytest.mark.parametrize("bad_owner", ["a", "missing"])
def test_reconciliation_rejects_duplicate_or_missing_owner(raw_root, bad_owner):
    pd.DataFrame({"observation_id": [bad_owner], "status": ["complete"]}).to_parquet(
        raw_root / "spectra/raw/001.parquet", index=False
    )
    with pytest.raises(ValueError, match=r"repeat|cover"):
        artwork.reconcile_owners(raw_root)
    assert not (raw_root / "spectra/RAW_RECONCILIATION.json").exists()


def test_original_member_join_audits_all_valid_links(tmp_path):
    destination = tmp_path / "linkage/extracted"
    destination.mkdir(parents=True)
    pd.DataFrame(
        {
            "member_id": ["u1", "u1", "u2", "u2"],
            "representative_id": ["r1", "r2", "r3", "r3"],
            "original_member_id": ["u1", "other", "other", "other"],
        }
    ).to_parquet(destination / "links.parquet", index=False)
    artwork.audit_links(tmp_path)
    audit = artwork._json(tmp_path / "linkage/direct_lookup_audit.json")
    assert audit["direct_lookup_distinct_links"] == 1
    assert audit["links_found_only_via_other_original_members"] == 2
    assert audit["query_proteins_with_additional_links"] == 2
    assert audit["query_proteins_without_direct_self_link"] == 1


@pytest.fixture
def pooled_plan(tmp_path, monkeypatch):
    shared, root = tmp_path / "shared", tmp_path / "validation"
    historical = shared / "outputs/uhgp_clustering_mechanism_20260927T095422Z"
    baseline, uhgp100 = tmp_path / "baseline.faa", tmp_path / "uhgp100.faa"
    baseline.write_text(">reference\nPEPTIDEK\n")
    uhgp100.write_text(">member\nPEPTIDEK\n")
    artwork._write(historical / "mapping/COMPLETE.json", {"uhgp100": {"reference": {"path": str(uhgp100)}}})
    for size in (90, 100):
        artwork._write(historical / f"linkage/uhgp-{size}/AUDIT.json", {"complete": True})
    artwork._write(root / "population/INPUTS.json", {"references": {"baseline": {"path": str(baseline)}}})
    monkeypatch.setattr(artwork, "SHARED", shared)
    return root, artwork._pooled_plan(root)


def test_pooled_alignment_plan_parses_with_actual_single_command_cli(pooled_plan):
    root, plan = pooled_plan
    action = plan["actions"]["clustering-alignments"]
    assert action["argv"][:2] == ["-m", artwork.PREFIX + "uhgp_clustering_align"]
    command = get_command(uhgp_clustering_align.app)
    with command.make_context("uhgp_clustering_align", action["argv"][2:]) as context:
        assert context.params == {
            "output_root": str(root),
            "workers": 32,
            "batch_size": 8,
            "max_alignment_cells": 25_000_000,
        }
    stage = next(row for row in plan["stages"] if row["name"] == "clustering-alignments")
    assert stage["needs"] == ["clustering-links"]
    assert stage["resources"] == {"cpus": 32, "memory_gb": 128, "hours": 24}
    assert action["native_certificates"] == [str(root / "alignments/COMPLETE.json")]


@pytest.fixture
def execution_profile():
    return {
        "elapsed_seconds": 1200,
        "peak_rss_kib": 10 * 1024**2,
        "cpu_user_seconds": 2400,
        "cpu_system_seconds": 600,
        "allocated_cpus": 8,
        "cpu_topology": {"logical_cpus": 8, "physical_cpus": 4, "threads_per_core": 2},
    }


@pytest.fixture
def parallel_profile():
    return {
        "elapsed_seconds": 3600,
        "cpu_user_seconds": 24_000,
        "cpu_system_seconds": 4_800,
        "sampled_peak_pss_bytes": 64 * 1024**3,
        "cpu_topology": {"logical_cpus": 8, "physical_cpus": 4, "threads_per_core": 2},
        "workers": 8,
        "blocks": 16,
        "fresh_blocks": 16,
    }


@pytest.fixture
def resource_gate_validation(monkeypatch):
    original = figure5_assessments.validate_unit, figure5_assessments.validate_batch

    def unit(plan, identity, name):
        value = artwork._json(Path(plan["actions"][name]["certificate"]))
        assert value["plan"] == identity
        assert value["stage"] == name
        return value

    def batch(plan, identity, name):
        value = artwork._json(Path(plan["batches"][name]["certificate"]))
        assert value["plan"] == identity
        assert value["batch"] == name
        return value

    monkeypatch.setattr(figure5_assessments, "validate_unit", unit)
    monkeypatch.setattr(figure5_assessments, "validate_batch", batch)
    return original


def _expanded_owners(root: Path, scope: str, count: int, *, workers: int = 8, blocks_per_job: int = 16) -> dict:
    path = root / (
        "results/assessment_inputs/COMPLETE.json" if scope == "reinjection" else "spectra/MASS_OWNER_INPUTS.json"
    )
    artwork._write(path, {"blocks" if scope == "reinjection" else "shards": count})
    artwork.expand_validation(scope, root, workers, blocks_per_job)
    return artwork._json(root / "EXPANDED_PLAN.json")


def test_pooled_report_plan_parses_with_actual_single_command_cli(tmp_path):
    plan = _expanded_owners(tmp_path, "pooled", 1)
    action = plan["actions"]["clustering-report"]
    command = get_command(uhgp_clustering_report.app)
    with command.make_context("uhgp_clustering_report", action["argv"][2:]) as context:
        assert context.params == {"root": str(tmp_path)}
    assert action["native_certificates"] == [str(tmp_path / "summary/COMPLETE.json")]


def _qualified_middle(root: Path, scope: str, initial: dict, profile: dict, *, reused: bool = False) -> dict:
    gate = initial["full_block_profile_gate"]
    artwork._write(
        Path(initial["actions"][gate]["certificate"]),
        {
            "status": "complete",
            "plan": artwork.peptide_inputs.file_identity(root / "EXPANDED_PLAN.json"),
            "stage": gate,
            "execution_profile": profile,
            "native_reused": reused,
        },
    )
    artwork.finish_profile(scope, root)
    return artwork._json(root / ("BATCH_PROFILE_PLAN.json" if initial["remaining_blocks"] else "FANOUT_PLAN.json"))


def _qualified_parallel(root: Path, scope: str, measured: dict, profile: dict) -> dict:
    gate = measured["parallel_profile_gate"]
    artwork._write(
        Path(measured["batches"][gate]["certificate"]),
        {
            "status": "complete",
            "plan": artwork.peptide_inputs.file_identity(root / "BATCH_PROFILE_PLAN.json"),
            "batch": gate,
            "execution_profile": profile,
        },
    )
    artwork.finish_batch_profile(scope, root)
    return artwork._json(root / "FANOUT_PLAN.json")


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
def test_two_complete_profile_gates_preserve_every_owner_once(
    tmp_path, scope, execution_profile, parallel_profile, resource_gate_validation
):
    initial = _expanded_owners(tmp_path, scope, 66)
    gate = initial["full_block_profile_gate"]
    assert gate.endswith("0032")
    assert [row["name"] for row in initial["stages"] if "-assess-" in row["name"]] == [gate]
    assert initial["batch_policy"] == {"workers": 8, "blocks_per_job": 16}
    assert initial["stages"][-1]["name"] == scope + "-release-batch-profile"
    assert initial["stages"][-1]["needs"] == [scope + "-profile-complete"]
    previous = "expand-reinjection" if scope == "reinjection" else "expand-clustering"
    figure5_pipeline._ordered_stages(initial["stages"], {previous: "1"})
    measured = _qualified_middle(tmp_path, scope, initial, execution_profile)
    assert not (tmp_path / "FANOUT_PLAN.json").exists()
    pilot = measured["parallel_profile_gate"]
    selected = measured["batches"][pilot]["blocks"]
    assert len(selected) == 16
    assert selected[0] == initial["remaining_blocks"][0]
    assert selected[-1] == initial["remaining_blocks"][-1]
    assert gate not in selected
    assert measured["stages"][0]["needs"] == [gate]
    assert measured["stages"][-1]["needs"] == [scope + "-release-fanout"]
    assert measured["stages"][-1]["argv"][2] == "register-validation"
    figure5_pipeline._ordered_stages(measured["stages"], {gate: "1"})
    fanout = _qualified_parallel(tmp_path, scope, measured, parallel_profile)
    emitted = [gate, *selected, *(name for batch in fanout["batches"].values() for name in batch["blocks"])]
    expected = [name for name in initial["actions"] if "-assess-" in name]
    assert Counter(emitted) == dict.fromkeys(expected, 1)
    assert [len(batch["blocks"]) for batch in fanout["batches"].values()] == [16, 16, 16, 1]
    assert len(expected) == 66
    merge = next(row for row in fanout["stages"] if row["name"].endswith("-merge"))
    assert merge["needs"] == [gate, pilot, *fanout["batches"]]
    assert fanout["stages"][-1]["needs"] == [merge["name"]]
    assert fanout["actions"] == initial["actions"]
    assert all(str(tmp_path / "FANOUT_PLAN.json") in row["argv"] for row in fanout["stages"])
    assert all(row["needs"] == [pilot] for row in fanout["stages"] if row["name"] in fanout["batches"])
    figure5_pipeline._ordered_stages(fanout["stages"], {gate: "1", pilot: "2"})


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
@pytest.mark.parametrize("threads_per_core", [1, 2])
def test_complete_batch_topology_and_tail_control_actual_stage_resources(
    tmp_path, scope, threads_per_core, execution_profile, parallel_profile, resource_gate_validation
):
    for profile in (execution_profile, parallel_profile):
        profile["cpu_topology"].update(physical_cpus=8 // threads_per_core, threads_per_core=threads_per_core)
    initial = _expanded_owners(tmp_path, scope, 66)
    measured = _qualified_middle(tmp_path, scope, initial, execution_profile)
    pilot = measured["stages"][0]
    assert pilot["resources"]["cpus"] == 8 // threads_per_core
    assert pilot["resources"]["memory_gb"] >= 8 * 12
    assert pilot["resources"]["hours"] >= 6
    fanout = _qualified_parallel(tmp_path, scope, measured, parallel_profile)
    batch_stages = [row for row in fanout["stages"] if row["name"] in fanout["batches"]]
    assert batch_stages[0]["resources"] == {"cpus": 8 // threads_per_core, "memory_gb": 104, "hours": 2}
    assert batch_stages[-1]["resources"] == {"cpus": 1, "memory_gb": 24, "hours": 1}
    tail = fanout["batches"][batch_stages[-1]["name"]]
    assert tail["workers"] == len(tail["blocks"]) == 1


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
def test_single_owner_requires_only_the_complete_middle_gate(
    tmp_path, scope, execution_profile, resource_gate_validation
):
    initial = _expanded_owners(tmp_path, scope, 1)
    gate = initial["full_block_profile_gate"]
    assert gate.endswith("0000")
    assert initial["remaining_blocks"] == []
    assert initial["stages"][-1]["name"] == scope + "-register-validation"
    assert initial["stages"][-1]["needs"] == [scope + "-release-fanout"]
    fanout = _qualified_middle(tmp_path, scope, initial, execution_profile)
    assert not (tmp_path / "BATCH_PROFILE_PLAN.json").exists()
    assert fanout["batches"] == {}
    assert fanout["parallel_profile_gate"] is None
    assert len(fanout["stages"]) == 2
    assert fanout["stages"][0]["needs"] == [gate]
    assert fanout["stages"][1]["needs"] == [fanout["stages"][0]["name"]]
    figure5_pipeline._ordered_stages(fanout["stages"], {gate: "1"})


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
def test_large_owner_population_uses_fewer_scheduler_stages_without_losing_blocks(
    tmp_path, scope, execution_profile, parallel_profile, resource_gate_validation
):
    initial = _expanded_owners(tmp_path, scope, 512)
    measured = _qualified_middle(tmp_path, scope, initial, execution_profile)
    fanout = _qualified_parallel(tmp_path, scope, measured, parallel_profile)
    blocks = [initial["full_block_profile_gate"]]
    blocks.extend(measured["batches"][measured["parallel_profile_gate"]]["blocks"])
    blocks.extend(name for batch in fanout["batches"].values() for name in batch["blocks"])
    assert len(blocks) == len(set(blocks)) == 512
    assert set(blocks) == {name for name in initial["actions"] if "-assess-" in name}
    assert 1 + len(measured["batches"]) + len(fanout["batches"]) == 33
    assert len(initial["stages"]) + len(measured["stages"]) + len(fanout["stages"]) == 40


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
@pytest.mark.parametrize("count", [17, 66])
@pytest.mark.parametrize("failure", ["cached", "time", "memory", "topology"])
def test_unqualified_parallel_profile_never_releases_even_an_empty_fanout(
    tmp_path, scope, count, failure, execution_profile, parallel_profile, resource_gate_validation
):
    initial = _expanded_owners(tmp_path, scope, count)
    measured = _qualified_middle(tmp_path, scope, initial, execution_profile)
    assert bool(measured["remaining_blocks"]) == (count == 66)
    if failure == "cached":
        parallel_profile["fresh_blocks"] -= 1
    elif failure == "time":
        parallel_profile["elapsed_seconds"] = 0
    elif failure == "memory":
        parallel_profile["sampled_peak_pss_bytes"] = 0
    else:
        parallel_profile["cpu_topology"]["threads_per_core"] = 0
    with pytest.raises(ValueError):
        _qualified_parallel(tmp_path, scope, measured, parallel_profile)
    assert not (tmp_path / "FANOUT_PLAN.json").exists()


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
def test_reused_middle_block_cannot_supply_fresh_resource_measurements(
    tmp_path, scope, execution_profile, resource_gate_validation
):
    initial = _expanded_owners(tmp_path, scope, 1)
    with pytest.raises(ValueError, match="fresh full-block"):
        _qualified_middle(tmp_path, scope, initial, execution_profile, reused=True)
    assert not (tmp_path / "BATCH_PROFILE_PLAN.json").exists()
    assert not (tmp_path / "FANOUT_PLAN.json").exists()


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
def test_incomplete_middle_certificate_stops_before_any_child_plan(tmp_path, scope):
    initial = _expanded_owners(tmp_path, scope, 3)
    gate = initial["full_block_profile_gate"]
    artwork._write(Path(initial["actions"][gate]["certificate"]), {"status": "incomplete"})
    with pytest.raises(ValueError, match="another plan or block"):
        artwork.finish_profile(scope, tmp_path)
    assert not (tmp_path / "BATCH_PROFILE_PLAN.json").exists()
    assert not (tmp_path / "FANOUT_PLAN.json").exists()


@pytest.mark.parametrize(
    ("option", "value"),
    [("--workers", "0"), ("--workers", "65"), ("--blocks-per-job", "0"), ("--blocks-per-job", "257")],
)
def test_validation_cli_rejects_unbounded_batch_configuration_before_owner_access(tmp_path, option, value):
    result = CliRunner().invoke(
        artwork.app, ["expand-validation", "--scope", "pooled", "--root", str(tmp_path), option, value]
    )
    assert result.exit_code == 2
    assert "Invalid value" in result.output
    assert not (tmp_path / "EXPANDED_PLAN.json").exists()


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
def test_custom_batch_configuration_preserves_small_populations_and_worker_limit(
    tmp_path, scope, execution_profile, resource_gate_validation
):
    initial = _expanded_owners(tmp_path, scope, 3, workers=8, blocks_per_job=2)
    assert initial["batch_policy"] == {"workers": 2, "blocks_per_job": 2}
    measured = _qualified_middle(tmp_path, scope, initial, execution_profile)
    specification = measured["batches"][measured["parallel_profile_gate"]]
    assert len(specification["blocks"]) == specification["workers"] == 2
    assert measured["remaining_blocks"] == []


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
def test_incomplete_parallel_certificate_stops_before_fanout(
    tmp_path, scope, execution_profile, resource_gate_validation, monkeypatch
):
    initial = _expanded_owners(tmp_path, scope, 17)
    measured = _qualified_middle(tmp_path, scope, initial, execution_profile)
    gate = measured["parallel_profile_gate"]
    artwork._write(Path(measured["batches"][gate]["certificate"]), {"status": "incomplete"})
    monkeypatch.setattr(figure5_assessments, "validate_batch", resource_gate_validation[1])
    with pytest.raises(ValueError, match="another plan"):
        artwork.finish_batch_profile(scope, tmp_path)
    assert not (tmp_path / "FANOUT_PLAN.json").exists()


def _pipeline_parent(path: Path, definition: dict, source: Path, external: dict[str, str]) -> None:
    artwork._write(
        path,
        {
            "run_root": str(path.parent / "run"),
            "source_manifest": figure5_pipeline._identity(source),
            "placement": {"partition": figure5_pipeline.PARTITION, "nodes": []},
            "external_dependencies": external,
            "external_certificates": {name: str(path.parent / f"{name}.json") for name in external},
            "stages": definition["stages"],
            "logs": str(path.parent / "logs"),
        },
    )
    artwork._write(
        path.parent / "SUBMITTED.json",
        {
            "plan": figure5_pipeline._identity(path),
            "jobs": {row["name"]: {"job_id": str(700000 + index)} for index, row in enumerate(definition["stages"])},
        },
    )


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
def test_normal_child_release_preserves_both_profile_producers_and_coordinator(
    tmp_path, scope, execution_profile, parallel_profile, resource_gate_validation, monkeypatch
):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    initial = _expanded_owners(tmp_path, scope, 66)
    measured = _qualified_middle(tmp_path, scope, initial, execution_profile)
    fanout = _qualified_parallel(tmp_path, scope, measured, parallel_profile)
    source = tmp_path / "SOURCE.json"
    artwork._write(source, {"status": "complete", "source": str(tmp_path / "source"), "files": []})
    previous = "expand-reinjection" if scope == "reinjection" else "expand-clustering"
    parent = tmp_path / "pipeline/PLAN.json"
    _pipeline_parent(parent, initial, source, {previous: "600000"})
    whole = initial["full_block_profile_gate"]
    artwork._write(parent.parent / "stages" / whole / "COMPLETE.json", {"status": "complete", "outputs": []})

    def submit(plan_path):
        configuration = artwork._json(plan_path)
        figure5_pipeline._ordered_stages(configuration["stages"], configuration["external_dependencies"])
        receipt = {
            "status": "submitted",
            "plan": figure5_pipeline._identity(plan_path),
            "jobs": {row["name"]: {"job_id": str(800000 + index)} for index, row in enumerate(configuration["stages"])},
        }
        artwork._write(plan_path.parent / "SUBMITTED.json", receipt)
        return receipt

    monkeypatch.setattr(figure5_pipeline, "submit_plan", submit)
    parallel = figure5_pipeline.release_plan(parent, tmp_path / "BATCH_PROFILE_PLAN.json", "profile")
    parallel_plan = artwork._json(parallel)
    assert parallel_plan["external_dependencies"] == {whole: None}
    assert parallel_plan["external_certificates"][whole] == str(parent.parent / "stages" / whole / "COMPLETE.json")
    pilot = measured["parallel_profile_gate"]
    artwork._write(parallel.parent / "stages" / pilot / "COMPLETE.json", {"status": "complete", "outputs": []})
    coordinator = scope + "-batch-profile-complete"
    monkeypatch.setenv("SLURM_JOB_ID", "800001")
    monkeypatch.setenv("FIGURE5_STAGE", coordinator)
    remaining = figure5_pipeline.release_plan(parallel, tmp_path / "FANOUT_PLAN.json", "fanout")
    configuration = artwork._json(remaining)
    assert configuration["external_dependencies"] == {whole: None, pilot: None, "coordinator": "800001"}
    assert configuration["external_certificates"][whole] == parallel_plan["external_certificates"][whole]
    assert configuration["external_certificates"][pilot] == str(parallel.parent / "stages" / pilot / "COMPLETE.json")
    assert configuration["external_certificates"]["coordinator"] == str(
        parallel.parent / "stages" / coordinator / "COMPLETE.json"
    )
    assert configuration["parent_plan"] == figure5_pipeline._identity(parallel)
    assert configuration["source_manifest"] == parallel_plan["source_manifest"] == figure5_pipeline._identity(source)
    assert len(configuration["stages"]) == len(fanout["stages"])
    assert all(row["needs"][-1] == "coordinator" for row in configuration["stages"])


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
def test_completed_native_assessment_with_wrong_ownership_never_gets_a_wrapper_marker(tmp_path, scope, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    initial = _expanded_owners(tmp_path, scope, 1)
    gate = initial["full_block_profile_gate"]
    action = initial["actions"][gate]
    native = Path(action["native_certificates"][0])
    if scope == "reinjection":
        artwork._write(native, {"status": "complete", "shard": 99, "outputs": {}})
    else:
        artwork._write(native, {"complete": True, "reference": {"path": str(tmp_path / "other-reference.json")}})
        for path in (
            native.with_suffix(".parquet"),
            native.with_name(native.stem + "_local.parquet"),
            native.with_name(native.stem + "_examples.json"),
        ):
            path.write_text("unvalidated scientific output")

    def forbidden(*_args, **_kwargs):
        pytest.fail("Completed native results must be validated without rerunning a producer")

    monkeypatch.setattr(artwork.subprocess, "run", forbidden)
    with pytest.raises(ValueError, match=r"owner block|bound reference"):
        artwork.execute(tmp_path / "EXPANDED_PLAN.json", gate)
    destination = Path(action["certificate"])
    assert not destination.exists()
    assert (destination.parent / "STARTED.json").exists()


def test_interrupted_execution_requires_explicit_compatible_resume_and_keeps_evidence(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    plan, native = tmp_path / "PLAN.json", tmp_path / "native.json"
    destination = tmp_path / "execution/ordinary-stage/COMPLETE.json"
    action = {"argv": ["-m", "example.helper"], "certificate": str(destination), "native_certificates": [str(native)]}
    artwork._write(plan, {"actions": {"ordinary-stage": action}})
    invocations = []

    def run(argv, **kwargs):
        invocations.append(argv)
        kwargs["stdout"].write("attempt evidence\n")
        if len(invocations) == 1:
            raise subprocess.CalledProcessError(17, argv)
        artwork._write(native, {"status": "complete"})
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(artwork.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        artwork.execute(plan, "ordinary-stage")
    assert not destination.exists()
    before = (destination.parent / "STARTED.json").read_bytes()
    with pytest.raises(FileExistsError, match="--resume"):
        artwork.execute(plan, "ordinary-stage")
    artwork.execute(plan, "ordinary-stage", resume=True)
    completed = artwork._json(destination)
    assert completed["plan"] == artwork.peptide_inputs.file_identity(plan)
    assert completed["native_reused"] is False
    assert completed["native"][str(native)]["identity"] == artwork.peptide_inputs.file_identity(native)
    archives = list((tmp_path / "interrupted/execution/ordinary-stage").iterdir())
    assert len(archives) == 1
    assert (archives[0] / "STARTED.json").read_bytes() == before
    assert (archives[0] / "stage.log").read_text() == "attempt evidence\n"
    assert len(invocations) == 2
    with pytest.raises(ValueError, match="completed scientific stage"):
        artwork.execute(plan, "ordinary-stage", resume=True)


@pytest.fixture
def example():
    return {
        "norm": "PEPTIDEK",
        "observation_id": "fresh-owner",
        "locus_id": "l1",
        "pair_id": "p1",
        "scan": 12,
        "precursor_mz": 550.1234,
        "charge": 2,
        "distinguishes_reference": True,
        "global_status": "incomplete",
        "peak_mz": [100.0, 250.0, 500.0, 700.0, 900.0],
        "peak_intensity": [10.0, 100.0, 15.0, 12.0, 8.0],
        "local_distinguishing_ions": [
            {"ions": [{"observed_mz": 250.0, "reference_nearest_mz": 252.0, "ion_type": "b_z1", "ion_number": 2}]}
        ],
    }


def test_example_requires_measured_positive_evidence_and_preserves_global_state(example):
    peptides = pd.DataFrame(
        {"norm": [example["norm"]], "any_verified_omission": [True], "strongest_claim": [False]}
    ).set_index("norm")
    selected = artwork.select_validation_example([example], peptides)
    assert selected["observation_id"] == "fresh-owner"
    assert selected["global_status"] == "incomplete"
    bad = copy.deepcopy(example)
    bad["local_distinguishing_ions"][0]["ions"][0]["observed_mz"] = 251.0
    with pytest.raises(ValueError, match="qualifying"):
        artwork.select_validation_example([bad], peptides)


def test_fresh_spectrum_uses_actual_ion_and_all_raw_peaks(tmp_path, example):
    spectrum = artwork._fresh_spectrum(
        example, tmp_path, {"ink": "#252525", "primary": "#4477aa", "neutral": "#d3d3d3"}
    )
    assert spectrum["raw_peak_count"] == 5
    assert spectrum["global_status"] == "incomplete"
    assert spectrum["displayed_excluding_ions"][0]["ion_number"] == 2
    svg = etree.parse(str(tmp_path / "example_spectrum.svg"))
    assert "b_z1:2" in " ".join(svg.getroot().itertext())
    assert "assembly-lettering" not in (tmp_path / "example_spectrum.svg").read_text()
    assert min(spectrum["ink"]["width"], spectrum["ink"]["height"]) >= 0.92


@pytest.mark.parametrize("failure", ["font", "stroke", "clipping", "dimensions"])
def test_export_refuses_publication_band_violations(failure):
    with artwork.manuscript_style():
        fig = artwork._figure(50, 20)
        fig.text(0.5, 0.5, "Readable", ha="center", fontsize=8 if failure == "font" else artwork.PT)
        ax = fig.add_axes((0.1, 0.1, 0.8, 0.8))
        ax.axis("off")
        ax.plot([0, 1], [0, 1], linewidth=2 if failure == "stroke" else 0.25)
        if failure == "clipping":
            fig.text(1, 0.5, "Outside", fontsize=artwork.PT)
        if failure == "dimensions":
            fig.set_size_inches(184 / 25.4, 20 / 25.4)
        with pytest.raises(ValueError):
            artwork._check_figure(fig)
        plt.close(fig)


def test_letters_have_exact_editable_baselines_and_separate_layer(tmp_path):
    with artwork.manuscript_style():
        fig = artwork._figure(50, 20)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.axis("off")
        ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="#d3d3d3", linewidth=0))
        artwork._letter_layer(fig, {"a": (1, 4)}, tmp_path / "letters")
        artwork._save(fig, tmp_path / "assembled")
        plt.close(fig)
    artwork._group_letters(tmp_path / "assembled.svg")
    tree = etree.parse(str(tmp_path / "assembled.svg"))
    layer = tree.find(".//" + artwork.SVG + "g[@id='assembly-lettering']")
    text = layer.find(".//" + artwork.SVG + "text")
    assert text.text == "a"
    assert math.isclose(float(text.get("x")), 1 / 25.4 * 72, abs_tol=1e-6)
    assert math.isclose(float(text.get("y")), 4 / 25.4 * 72, abs_tol=1e-6)


def test_workflow_exhausts_four_group_pairs_and_emits_unlettered_panels(tmp_path):
    taxonomy = tmp_path / "taxonomy"
    taxonomy.mkdir()
    rows = []
    for prefix, size in (
        ("TechnicalReplicates", 12),
        ("WorkflowReplicates", 15),
        ("Intra", 11),
        ("Interindividual", 10),
    ):
        for index in range(size):
            rows.extend(
                {"sample": f"{prefix}_{index}", "norm": norm}
                for norm in ("shared", f"pair_{index % 3}", f"unique_{index}")
            )
    source = taxonomy / "identifications.parquet"
    pd.DataFrame(rows).to_parquet(source, index=False)
    artwork._write(
        taxonomy / "COMPLETE.json",
        {
            "status": "complete",
            "acceptance": artwork.entrapment.REPORTED_PSM_ACCEPTANCE,
            "outputs": {"identifications_by_run": artwork.peptide_inputs.file_identity(source)},
        },
    )
    record = artwork.render_workflow(tmp_path, taxonomy, tmp_path / "workflow")
    assert record["pair_counts"] == {
        "Technical replicates": 66,
        "Workflow replicates": 105,
        "Intra-individual": 55,
        "Inter-individual": 45,
    }
    assert sum(record["run_counts"].values()) == 48
    for name in ("workflow_design", "descriptive_jaccard"):
        panel = Path(record["panels"][name]["outputs"]["svg"]["path"])
        assert "assembly-letter:" not in panel.read_text()
        assert min(record["panels"][name]["ink"]["width"], record["panels"][name]["ink"]["height"]) >= 0.92
    assert "assembly-lettering" in (tmp_path / "workflow/fig5_workflow_jaccard.svg").read_text()
    assert Path(record["legend"]["outputs"]["svg"]["path"]).is_file()


@pytest.fixture
def actual_crossfit_parent():
    candidate = "21a0622cf18b4f57ff7d0ba67d78a9a2aa5175b62372b95ab7cb010b24752565"
    protein = "a|alphanovo_A_10000|alphanovo_A_10000"
    sequence = "IDVPESWANPAPDAPEPEITGRPGSIK"
    literal = "IDVPESWANPAPDAPEPELTGRPGSLK"
    retained = pd.DataFrame(
        [
            {
                "candidate_id": candidate,
                "protein_id": protein,
                "sequence": sequence,
                "retained": True,
                "literal_sequences": json.dumps([literal]),
                "fold": "A",
                "recovery_coverage_state": "complete_no_hit",
            }
        ]
    )
    offered = pd.DataFrame(
        [
            {
                "candidate_id": protein,
                "protein_id": protein,
                "parent_sequence": sequence,
                "sequence": sequence,
                "parent_start0": 0,
                "parent_end0": 27,
                "search_start0": 2,
                "search_end0": 29,
                "protein_nterm": False,
                "full_length": True,
                "searchable": True,
                "native_oxidation_sites": "[[]]",
                "native_form_masses": "[2842.41357421875]",
            }
        ]
    )
    return retained, offered, literal


def test_actual_native_accession_maps_to_frozen_candidate_recovery(actual_crossfit_parent):
    retained, offered, literal = actual_crossfit_parent
    native = offered.copy(deep=True)
    products = artwork._frozen_product_ids(offered, retained)
    pd.testing.assert_frame_equal(offered, native)
    assert products.iloc[0].native_report_candidate_id == offered.iloc[0].protein_id
    assert products.iloc[0].candidate_id == retained.iloc[0].candidate_id
    assert products.iloc[0].native_report_candidate_id != products.iloc[0].candidate_id
    forms = list(artwork.results.searchable_candidate_forms(products, artwork.screen.ScreenSettings()))
    assert forms[0].reference_id == retained.iloc[0].candidate_id
    observations = pd.DataFrame(
        [
            {
                "observation_id": "original-spelling",
                "fold": "A",
                "arm": "augmented",
                "accepted": True,
                "run": "heldout-original",
                "sequence": literal,
                "reference_state": "incomplete",
            },
            {
                "observation_id": "normalized-spelling",
                "fold": "A",
                "arm": "augmented",
                "accepted": True,
                "run": "heldout-normalized",
                "sequence": forms[0].sequence,
                "reference_state": "complete_no_hit",
            },
        ]
    )
    support = pd.DataFrame(
        [
            {
                "candidate_id": forms[0].reference_id,
                "fold": "A",
                "observation_id": owner,
                "state": "complete_hit",
                "full_length": True,
            }
            for owner in observations.observation_id
        ]
    )
    recovery = artwork.results.candidate_recovery(retained, observations, support)
    assert recovery.candidate_id.tolist() == retained.candidate_id.tolist()
    assert recovery.exact_full_length_recovered.all()
    assert recovery.ambiguous_full_length_support.all()
    assert json.loads(recovery.iloc[0].exact_runs) == ["heldout-original"]
    assert json.loads(recovery.iloc[0].ambiguous_runs) == ["heldout-normalized"]


@pytest.mark.parametrize("failure", ["parent", "unknown_accession", "ambiguous_owner", "unexpected_native_id"])
def test_product_id_bridge_rejects_changed_or_ambiguous_parent(actual_crossfit_parent, failure):
    retained, offered, _ = actual_crossfit_parent
    if failure == "parent":
        offered.loc[0, "parent_sequence"] = "IDVPESWANPAPDAPEPEITGRPGSIR"
    elif failure == "unknown_accession":
        offered.loc[0, ["protein_id", "candidate_id"]] = "unknown"
    elif failure == "ambiguous_owner":
        retained = pd.concat([retained, retained], ignore_index=True)
    else:
        offered.loc[0, "candidate_id"] = "unbound-native-id"
    with pytest.raises(ValueError):
        artwork._frozen_product_ids(offered, retained)


def test_discovery_literals_preserve_actual_parent_spelling_and_cohort(tmp_path, actual_crossfit_parent):
    retained, _, literal = actual_crossfit_parent
    actual_run = "20181231_QX7_PhGe_LC95_SA_TechnicalReplicates_5_190104234917"
    runs = [actual_run, *(f"discovery-{number}" for number in range(7))]
    preflight = tmp_path / "preflight.json"
    artwork._write(
        preflight, {"folds": {"A": {"discovery": runs, "heldout": [f"heldout-{number}" for number in range(4)]}}}
    )
    observations = tmp_path / "observations.parquet"
    pd.DataFrame([{"candidate_id": retained.iloc[0].candidate_id, "sequence": literal, "run": actual_run}]).to_parquet(
        observations, index=False
    )
    owners = artwork.peptide_inputs.file_identity(observations)
    discovery = tmp_path / "discovery.json"
    artwork._write(discovery, {"fold": "A", "discovery_runs": runs, "outputs": {"observations": owners}})
    construction = tmp_path / "construction.json"
    artwork._write(
        construction,
        {
            "database_binding": {
                "fold": "A",
                "discovery": artwork.peptide_inputs.file_identity(discovery),
                "preflight": artwork.peptide_inputs.file_identity(preflight),
            }
        },
    )
    row = {"expected_source_identities": {"construction_proof": artwork.peptide_inputs.file_identity(construction)}}
    literals, binding = artwork._discovery_literals(row, retained, "A")
    assert json.loads(literals.loc[retained.iloc[0].candidate_id]) == [literal]
    assert binding["owners"] == owners
    with pytest.raises(ValueError, match="another fold"):
        artwork._discovery_literals(row, retained, "B")
