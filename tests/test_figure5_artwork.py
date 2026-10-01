import copy
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from lxml import etree
from matplotlib.patches import Rectangle
from typer.main import get_command

from experiments.metaproteomics_explorations import figure5_artwork as artwork
from experiments.metaproteomics_explorations import figure5_pipeline, uhgp_clustering_align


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
    }


@pytest.mark.parametrize("scope", ["reinjection", "pooled"])
def test_full_block_gate_preserves_all_assessments_and_registers_render(tmp_path, scope, execution_profile):
    path = tmp_path / (
        "results/assessment_inputs/COMPLETE.json" if scope == "reinjection" else "spectra/MASS_OWNER_INPUTS.json"
    )
    artwork._write(path, {"blocks" if scope == "reinjection" else "shards": 3})
    artwork.expand_validation(scope, tmp_path)
    initial = artwork._json(tmp_path / "EXPANDED_PLAN.json")
    gate = initial["full_block_profile_gate"]
    assert gate.endswith("0001")
    assert len([row for row in initial["stages"] if "-assess-" in row["name"]]) == 1
    registration = initial["stages"][-1]
    assert registration["argv"][2] == "register-validation"
    assert registration["needs"] == [scope + "-release-fanout"]
    figure5_pipeline._ordered_stages(
        initial["stages"], {"expand-reinjection" if scope == "reinjection" else "expand-clustering": "1"}
    )
    artwork._write(
        Path(initial["actions"][gate]["certificate"]), {"status": "complete", "execution_profile": execution_profile}
    )
    artwork.finish_profile(scope, tmp_path)
    fanout = artwork._json(tmp_path / "FANOUT_PLAN.json")
    assessments = [row for row in fanout["stages"] if "-assess-" in row["name"]]
    assert len(assessments) == 2
    assert all(row["resources"]["memory_gb"] == 32 for row in assessments)
    merge = next(row for row in fanout["stages"] if row["name"].endswith("-merge"))
    assert set(merge["needs"]) == {gate, *(row["name"] for row in assessments)}
    assert all(str(tmp_path / "FANOUT_PLAN.json") in row["argv"] for row in fanout["stages"])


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
        {"status": "complete", "outputs": {"identifications_by_run": artwork.peptide_inputs.file_identity(source)}},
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
