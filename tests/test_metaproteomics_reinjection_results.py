"""Consumer-visible acceptance, ownership and recovery edge cases."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.reinjection_results import (
    FormIndex,
    _cache_binding,
    _validated_search_database,
    accepted_mass_diagnostics,
    accepted_observations,
    assign_mass_blocks,
    candidate_recovery,
    combine_states,
    comparison_counts,
    conventional_summary,
    merge_assessment_rows,
    recovery_coverage_state,
    source_summary,
    validate_candidate_products,
    validate_psm_precursor,
)
from experiments.metaproteomics_explorations.reinjection_search_space import BOUNDARY, PRODUCT_SCHEMA
from scripts.dda_search import peptide_inputs


@pytest.fixture
def reports(tmp_path):
    def build(psms, ions, peptides):
        paths = []
        for name, rows, fields in (
            (
                "psm",
                psms,
                [
                    "Spectrum",
                    "Peptide",
                    "Modified Peptide",
                    "Assigned Modifications",
                    "Charge",
                    "Protein",
                    "Probability",
                    "Mapped Proteins",
                ],
            ),
            ("ion", ions, ["Peptide Sequence", "Modified Sequence", "Charge", "Protein", "Probability"]),
            ("peptide", peptides, ["Peptide", "Protein", "Probability"]),
        ):
            path = tmp_path / f"{name}.tsv"
            with path.open("w") as handle:
                writer = csv.DictWriter(handle, fields, delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
            paths.append(path)
        return paths

    return build


def psm(sequence, scan=1, modified="", charge=2, protein="reference", assigned=""):
    return {
        "Spectrum": f"run.{scan:05}.{scan:05}.{charge}",
        "Peptide": sequence,
        "Modified Peptide": modified,
        "Assigned Modifications": assigned,
        "Charge": str(charge),
        "Protein": protein,
        "Probability": "0.99",
        "Mapped Proteins": "",
    }


@pytest.fixture
def source_inputs():
    return {
        "reference_accessions": {"reference"},
        "appended_accessions": set(),
        "searchable_products": pd.DataFrame(columns=PRODUCT_SCHEMA.names),
        "settings": screen.ScreenSettings(),
    }


@pytest.fixture
def intact_product():
    def build(sequence, protein="an", oxidation_sites=((),)):
        sequence = normalize_peptide_sequence(sequence)
        masses = [
            screen.form_neutral_mass(
                screen.ReferenceForm(
                    protein, sequence, ";".join(screen.OXIDATION for _ in sites), ";".join(str(site) for site in sites)
                )
            )
            for sites in oxidation_sites
        ]
        return {
            "candidate_id": protein,
            "protein_id": protein,
            "parent_sequence": sequence,
            "sequence": sequence,
            "parent_start0": 0,
            "parent_end0": len(sequence),
            "search_start0": len(BOUNDARY),
            "search_end0": len(BOUNDARY) + len(sequence),
            "protein_nterm": False,
            "full_length": True,
            "searchable": True,
            "native_oxidation_sites": json.dumps(oxidation_sites),
            "native_form_masses": json.dumps(masses),
        }

    return build


@pytest.fixture
def completed_intact_search(tmp_path, monkeypatch):
    stage = tmp_path / "search"
    stage.mkdir()
    reference = tmp_path / "target_decoy.faa"
    reference.write_text(">reference\nPEPTIDEK\n")
    reference_identity = dda._file_identity(reference)
    private_identity = peptide_inputs.link_search_database(reference_identity, stage / "database/target_decoy.faa")
    adapter = stage / "adapter.jar"
    adapter.write_bytes(b"adapter fixture")
    collected = [{"path": str(stage / "verified-index.json"), "sha256": "verified-native-proof"}]
    proof = {"adapter": dda._file_identity(adapter), "proofs": collected}
    proof_path = stage / "intact_index_proofs.json"
    proof_path.write_text(json.dumps(proof))
    monkeypatch.setattr(peptide_inputs, "collect_index_proofs", lambda _, **kwargs: collected)
    tools = stage / "tools"
    tools.mkdir()
    (tools / "MSFragger-4.1.jar").symlink_to(adapter)
    completed = {
        "arm": "augmented",
        "command": ["fragpipe", "--config-tools-folder", str(tools)],
        "settings": {"workflow": {"msfragger.misc.slice-db": "1"}},
        "outputs": {"search_database": private_identity, "intact_index_proofs": dda._file_identity(proof_path)},
    }
    return completed, {"outputs": {"decoys": reference_identity}}, stage


def ion(sequence, modified="", charge=2):
    return {
        "Peptide Sequence": sequence,
        "Modified Sequence": modified,
        "Charge": str(charge),
        "Protein": "reference",
        "Probability": "0.99",
    }


def peptide(sequence):
    return {"Peptide": sequence, "Protein": "reference", "Probability": "0.97"}


def test_acceptance_requires_literal_peptide_and_modified_charge_ion(reports, source_inputs):
    psms = [psm("PEPTIDE", 1), psm("PEPTLDE", 2), psm("PEPTIDE", 3, "PEPT[+1]IDE"), psm("PEPTIDE", 4, charge=3)]
    result = accepted_observations(
        *reports(psms, [ion("PEPTIDE"), ion("PEPTLDE")], [peptide("PEPTIDE")]),
        {"run"},
        "A",
        "standard",
        **source_inputs,
    )
    assert result.accepted.tolist() == [True, False, False, False]
    assert set(result.normalized_sequence) == {"PEPTIDE"}
    assert json.loads(result.iloc[0].psm_raw)["Probability"] == "0.99"
    assert result.iloc[0].scan == 1


@pytest.mark.parametrize("arm", ["standard", "augmented"])
def test_reported_probability_is_inclusive_for_each_search_condition(reports, source_inputs, arm):
    rows = [
        psm("PEPTIDE", 1) | {"Probability": "0.989999"},
        psm("PEPTIDE", 2) | {"Probability": "0.99"},
        psm("PEPTIDE", 3) | {"Probability": "1"},
    ]
    result = accepted_observations(
        *reports(rows, [ion("PEPTIDE")], [peptide("PEPTIDE")]), {"run"}, "A", arm, **source_inputs
    )
    assert result.accepted.tolist() == [False, True, True]
    assert len(source_summary(result, "sequence")) == 1


def test_peptide_report_without_psm_support_does_not_create_observation(reports, source_inputs):
    result = accepted_observations(
        *reports([psm("PEPTIDE")], [ion("PEPTIDE")], [peptide("PEPTIDE"), peptide("UNSUPPORTED")]),
        {"run"},
        "A",
        "standard",
        **source_inputs,
    )
    assert set(result.sequence) == {"PEPTIDE"}


def test_wrong_acquisition_is_not_silently_dropped(reports, source_inputs):
    with pytest.raises(ValueError, match="run/scan/charge"):
        accepted_observations(
            *reports([psm("PEPTIDE")], [ion("PEPTIDE")], [peptide("PEPTIDE")]),
            {"different"},
            "A",
            "standard",
            **source_inputs,
        )


def test_fold_counts_union_and_spectrum_unit_excludes_charge():
    rows = []
    for arm, run, scan, charge, sequence in (
        ("standard", "r1", 1, 2, "A"),
        ("standard", "r2", 1, 2, "A"),
        ("augmented", "r1", 1, 2, "B"),
        ("augmented", "r1", 1, 3, "B"),
        ("augmented", "r2", 2, 2, "B"),
    ):
        rows.append(
            {
                "accepted": True,
                "fold": "A",
                "arm": arm,
                "run": run,
                "scan": scan,
                "charge": charge,
                "sequence": sequence,
                "normalized_sequence": sequence,
                "appended_assignment": arm == "augmented",
            }
        )
    summary = conventional_summary(pd.DataFrame(rows), "A")
    assert (summary["gains"], summary["losses"], summary["net_change"]) == (1, 1, 0)
    assert summary["an_plus_distinct_spectra"] == 2
    assert summary["an_plus_accepted_psms"] == 3
    assert summary["an_minus_sequences"] == 1
    assert summary["an_plus_appended_psms"] == 3
    assert summary["an_plus_appended_distinct_spectra"] == 2


def test_literal_and_normalized_gains_remain_distinct():
    frame = pd.DataFrame(
        [
            {
                "accepted": True,
                "fold": "A",
                "arm": arm,
                "run": "r1",
                "scan": 1,
                "sequence": sequence,
                "normalized_sequence": "PEPTLDE",
                "appended_assignment": False,
            }
            for arm, sequence in (("standard", "PEPTIDE"), ("augmented", "PEPTLDE"))
        ]
    )
    summary = conventional_summary(frame, "A")
    assert (summary["shared_sequences"], summary["gains"], summary["losses"]) == (1, 0, 0)
    assert (summary["literal_shared_sequences"], summary["literal_gains"], summary["literal_losses"]) == (0, 1, 1)


def test_mass_diagnostics_respect_accepted_membership_and_inclusive_bounds():
    frame = pd.DataFrame(
        [
            {
                "observation_id": str(index),
                "accepted": accepted,
                "psm_raw": json.dumps({"Calculated Peptide Mass": mass}),
            }
            for index, (accepted, mass) in enumerate(
                [
                    (True, "500"),
                    (True, "5000"),
                    (True, "499.9"),
                    (True, "5000.1"),
                    (True, "NaN"),
                    (False, "6000"),
                ]
            )
        ]
    )
    result = accepted_mass_diagnostics(frame, 500, 5000)
    assert result["accepted_psms"] == 5
    assert result["finite_masses"] == 4
    assert (result["minimum"], result["maximum"]) == (499.9, 5000.1)
    assert (result["below_minimum"], result["above_maximum"]) == (1, 1)
    assert result["reported_modified_mass_outside_numeric_bounds"] == 2
    assert result["outside_observation_ids"] == ["2", "3"]
    assert result["invalid_mass_observation_ids"] == ["4"]


def test_incomplete_cannot_become_negative_or_disappear_behind_hit():
    assert combine_states(["complete_no_hit", "incomplete"]) == "incomplete"
    assert combine_states(["complete_hit", "incomplete"]) == "incomplete"
    assert combine_states(["complete_no_hit", "invalid"]) == "invalid"
    assert combine_states([]) == "incomplete"


def test_candidate_recovery_any_one_run_exact_and_ambiguous_separate():
    candidates = pd.DataFrame(
        [
            {
                "candidate_id": "one",
                "fold": "A",
                "sequence": "PEPTLDE",
                "literal_sequences": '["PEPTIDE"]',
                "recovery_coverage_state": "complete_hit",
            },
            {
                "candidate_id": "two",
                "fold": "A",
                "sequence": "ANOTHER",
                "literal_sequences": '["ANOTHER"]',
                "recovery_coverage_state": "complete_hit",
            },
            {
                "candidate_id": "one",
                "fold": "B",
                "sequence": "PEPTLDE",
                "literal_sequences": '["PEPTIDE"]',
                "recovery_coverage_state": "complete_no_hit",
            },
        ]
    )
    observations = pd.DataFrame(
        [
            {
                "observation_id": name,
                "accepted": True,
                "arm": "augmented",
                "fold": "A",
                "run": "r1",
                "sequence": sequence,
                "reference_state": "complete_no_hit",
            }
            for name, sequence in [("exact", "PEPTIDE"), ("ambiguous", "PEPTLDE")]
        ]
    )
    support = pd.DataFrame(
        [
            {"fold": "A", "candidate_id": "one", "observation_id": name, "state": "complete_hit", "full_length": True}
            for name in ["exact", "ambiguous"]
        ]
    )
    result = candidate_recovery(candidates, observations, support).set_index(["fold", "candidate_id"])
    recovered = result.loc[("A", "one")]
    assert recovered.support_state == "complete_hit"
    assert recovered.exact_full_length_recovered
    assert recovered.ambiguous_full_length_support
    assert recovered.fully_screened_reference_absent_recovery
    assert json.loads(recovered.exact_runs) == ["r1"]
    assert result.loc[("A", "two"), "support_state"] == "complete_no_hit"
    assert not result.loc[("B", "one"), "full_length_recovered_at_least_once"]
    assert recovery_coverage_state(["complete_hit", "complete_no_hit"]) == "complete_no_hit"
    assert recovery_coverage_state(["complete_hit", "incomplete"]) == "incomplete"


def test_candidate_recovery_rejects_shorter_product_support():
    candidates = pd.DataFrame([{"candidate_id": "one", "fold": "A"}])
    observations = pd.DataFrame([{"observation_id": "A:one", "accepted": True, "arm": "augmented", "fold": "A"}])
    support = pd.DataFrame([{"fold": "A", "candidate_id": "one", "observation_id": "A:one", "full_length": False}])
    with pytest.raises(ValueError, match="intact offered"):
        candidate_recovery(candidates, observations, support)


def test_candidate_recovery_rejects_support_for_candidate_in_wrong_fold():
    candidates = pd.DataFrame([{"candidate_id": "one", "fold": "A"}])
    observations = pd.DataFrame([{"observation_id": "B:one", "accepted": True, "arm": "augmented", "fold": "B"}])
    support = pd.DataFrame([{"fold": "B", "candidate_id": "one", "observation_id": "B:one"}])
    with pytest.raises(ValueError, match="candidate/fold"):
        candidate_recovery(candidates, observations, support)


def test_gain_same_spectrum_and_elsewhere_are_distinct_nontransitive_flags():
    frame = pd.DataFrame(
        [
            {
                "accepted": True,
                "fold": "A",
                "run": "r1",
                "arm": "standard",
                "normalized_sequence": "A",
                "comparison_state": "complete_no_hit",
                "reference_state": "complete_hit",
                "same_spectrum_alternative": False,
                "elsewhere_alternative": False,
            },
            {
                "accepted": True,
                "fold": "A",
                "run": "r1",
                "arm": "augmented",
                "normalized_sequence": "B",
                "comparison_state": "complete_hit",
                "reference_state": "complete_hit",
                "same_spectrum_alternative": True,
                "elsewhere_alternative": False,
            },
            {
                "accepted": True,
                "fold": "A",
                "run": "r2",
                "arm": "augmented",
                "normalized_sequence": "C",
                "comparison_state": "complete_hit",
                "reference_state": "complete_no_hit",
                "same_spectrum_alternative": False,
                "elsewhere_alternative": True,
            },
            {
                "accepted": True,
                "fold": "A",
                "run": "r2",
                "arm": "augmented",
                "normalized_sequence": "D",
                "comparison_state": "incomplete",
                "reference_state": "incomplete",
                "same_spectrum_alternative": False,
                "elsewhere_alternative": False,
            },
        ]
    )
    frame["recovery_state"] = "complete_no_hit"
    frame.loc[frame.normalized_sequence.eq("C"), "recovery_state"] = "invalid"
    result = comparison_counts(frame, "A")
    assert result["gains_with_compatible_an_minus"] == 2
    assert result["gains_with_same_spectrum_alternative"] == 1
    assert result["gains_with_elsewhere_alternative"] == 1
    assert result["gains_unexplained_after_full_comparison"] == 0
    assert result["gains_incomplete_or_invalid"] == 1
    assert result["accepted_reference_absent_sequences"] == 1
    assert result["an_plus_reference_incomplete_psms"] == 1
    assert result["an_plus_comparison_incomplete_sequences"] == 1
    assert result["an_plus_recovery_invalid_sequences"] == 1


@pytest.mark.parametrize("ppm", [-20, 0, 20])
def test_form_index_preserves_direct_witnesses_at_precursor_boundaries(ppm):
    form = screen.ReferenceForm("exact", "PEPTIDEK")
    peaks = np.concatenate(list(screen._fragments(form.sequence, "", "").values()))
    exact_mz = screen.form_neutral_mass(form) / 2 + screen.MASS_PROTON
    observation = screen.ScreenObservation(
        "owned",
        "A",
        "run",
        1,
        form.sequence,
        "",
        "",
        exact_mz / (1 + ppm * 1e-6),
        2,
        peaks,
        np.ones(len(peaks)),
    )
    alternatives = [form, screen.ReferenceForm("different_mass", "AAAAAAAK")]
    direct = screen.screen_complete_pairwise(observation, alternatives)
    indexed = FormIndex(alternatives, screen.ScreenSettings()).compare(observation)
    assert indexed["status"] == direct["status"]
    assert indexed["witnesses"] == direct["witnesses"]
    if ppm == 0:
        assert indexed["status"] == "complete_hit"
        assert {witness["reference_id"] for witness in indexed["witnesses"]} == {"exact"}


def test_form_index_preserves_modification_bridge_outside_rewrite_graph():
    source = screen.ReferenceForm("source", "SAAAAAAK", screen.ACETYL, "0", protein_nterm=True)
    peaks = np.unique(np.concatenate(list(screen._fragments(source.sequence, source.mods, source.mod_sites).values())))
    observation = screen.ScreenObservation(
        "owned",
        "A",
        "run",
        1,
        source.sequence,
        source.mods,
        source.mod_sites,
        screen.form_neutral_mass(source) / 2 + screen.MASS_PROTON,
        2,
        peaks,
        np.ones(len(peaks)),
        protein_nterm=True,
    )
    alternatives = list(screen.enumerate_reference_forms("target", "EAAAAAAK", protein_nterm=True))
    result = FormIndex(alternatives, screen.ScreenSettings()).compare(observation)
    assert result["status"] == "complete_hit"
    assert result["package_status"] == "complete_no_hit"
    assert {witness["reference_id"] for witness in result["witnesses"]} == {"target"}


def test_precursor_join_uses_native_ownership_and_frozen_windows():
    settings = screen.ScreenSettings()
    mz = screen.form_neutral_mass(screen.ReferenceForm("source", "PEPTIDEK")) / 2 + screen.MASS_PROTON
    raw = {"scan": 1, "charge": 2, "precursor_mz": mz}
    observation = screen.ScreenObservation("owned", "A", "run", 1, "PEPTIDEK", "", "", mz, 2, [], [])
    fields = {"Charge": "2", "Observed M/Z": str(mz + 0.00012), "Calibrated Observed M/Z": str(mz + 0.01)}
    validate_psm_precursor(fields, raw, observation, settings)
    with pytest.raises(ValueError, match="Reported precursor"):
        validate_psm_precursor(fields | {"Observed M/Z": str(mz + 2)}, raw, observation, settings)
    with pytest.raises(ValueError, match="charge"):
        validate_psm_precursor(fields, raw | {"charge": 3}, observation, settings)
    with pytest.raises(ValueError, match="scan"):
        validate_psm_precursor(fields, raw | {"scan": 2}, observation, settings)
    other_source = screen.ScreenObservation("owned", "A", "run", 1, "AAAAAAAK", "", "", mz, 2, [], [])
    with pytest.raises(ValueError, match="source form"):
        validate_psm_precursor(fields, raw, other_source, settings)


def assessed_partition_fixture(block_size):
    """Compute actual ordered/ambiguous reference decisions before partition reduction."""
    rows = []
    for fold in ("A", "B"):
        for ordinal, (sequence, all_fragments) in enumerate(
            (("PEPTIDEK", True), ("PETPIDEK", True), ("PETPIDEK", False), ("NNNAAAAK", True))
        ):
            settings = screen.ScreenSettings()
            names, sites, mass = screen._chemistry(sequence, "", "", settings, protein_nterm=True)
            fragments = screen._fragments(sequence, names, sites)
            peaks = np.unique(np.concatenate(tuple(fragments.values()))) if all_fragments else fragments["y_z1"][:1]
            owner = f"{fold}:run:{ordinal}"
            observation = screen.ScreenObservation(
                owner,
                fold,
                "run",
                ordinal + 1,
                sequence,
                names,
                sites,
                mass / 2 + screen.MASS_PROTON,
                2,
                peaks,
                np.ones(len(peaks)),
                protein_nterm=True,
            )
            decision = screen.screen_pairwise(
                observation, [screen.ReferenceForm("first", "PEPTIDEK"), screen.ReferenceForm("second", "GGGGGGAAAAK")]
            )
            rows.append(
                {
                    "observation_id": owner,
                    "fold": fold,
                    "arm": "augmented",
                    "accepted": True,
                    "sequence": sequence,
                    "normalized_sequence": sequence,
                    "run": "run",
                    "scan": ordinal + 1,
                    "neutral_mass": mass,
                    "appended_assignment": True,
                    "reference_state": decision["status"],
                    "comparison_state": decision["status"],
                    "recovery_state": decision["status"],
                    "same_spectrum_alternative": ordinal == 0,
                    "elsewhere_alternative": ordinal in (2, 3),
                }
            )
    assessed = pd.DataFrame(rows)
    original = assessed.drop(
        columns=[
            "reference_state",
            "comparison_state",
            "recovery_state",
            "same_spectrum_alternative",
            "elsewhere_alternative",
        ]
    )
    extra = original.iloc[:1].copy()
    extra["observation_id"] = "A:standard:0"
    extra["arm"] = "standard"
    extra["appended_assignment"] = False
    original = pd.concat([original, extra], ignore_index=True)
    queries = pa.table(
        {
            "observation_id": assessed.observation_id.tolist(),
            "neutral_mass": assessed.neutral_mass.tolist(),
            "owner_block": pa.array([None] * len(assessed), type=pa.int64()),
        }
    )
    assigned = assign_mass_blocks(queries, block_size)
    ownership = dict(zip(assigned["observation_id"].to_pylist(), assigned["owner_block"].to_pylist(), strict=True))
    blocks = (len(assigned) + block_size - 1) // block_size
    parts = [(block, assessed.loc[assessed.observation_id.map(ownership).eq(block)].copy()) for block in range(blocks)]
    return original, parts, ownership, blocks


@pytest.mark.parametrize("block_size", [1, 4, 16])
def test_assessment_blocks_preserve_observation_specific_explanations_and_gain_counts(block_size):
    original, parts, ownership, blocks = assessed_partition_fixture(block_size)
    result = merge_assessment_rows(
        original.iloc[::-1], [(number, table.iloc[::-1]) for number, table in reversed(parts)], ownership, blocks
    )
    by_owner = result.set_index("observation_id")
    for fold in ("A", "B"):
        assert [by_owner.loc[f"{fold}:run:{i}", "reference_state"] for i in range(4)] == [
            "complete_hit",
            "complete_no_hit",
            "complete_hit",
            "complete_hit",
        ]
        assert not by_owner.loc[f"{fold}:run:1", "elsewhere_alternative"]
        assert by_owner.loc[f"{fold}:run:2", "elsewhere_alternative"]
    assert conventional_summary(result, "A")["gains"] == 2
    assert conventional_summary(result, "A")["losses"] == 0
    assert by_owner.loc["A:standard:0", "reference_state"] == "incomplete"


@pytest.mark.parametrize(
    "corruption", ["missing_partition", "duplicate_partition", "missing_owner", "duplicate_owner", "changed_fold"]
)
def test_assessment_merge_cannot_complete_with_partial_or_cross_fold_evidence(corruption):
    original, parts, ownership, blocks = assessed_partition_fixture(4)
    nonempty = next(i for i, (_, table) in enumerate(parts) if not table.empty)
    number, table = parts[nonempty]
    if corruption == "missing_partition":
        parts.pop()
    elif corruption == "duplicate_partition":
        parts.append(parts[nonempty])
    elif corruption == "missing_owner":
        parts[nonempty] = (number, table.iloc[1:])
    elif corruption == "duplicate_owner":
        parts[nonempty] = (number, pd.concat([table, table.iloc[:1]], ignore_index=True))
    else:
        table.loc[table.index[0], "fold"] = "wrong-fold"
    with pytest.raises(ValueError):
        merge_assessment_rows(original, parts, ownership, blocks)


def test_assessment_cache_uses_accepted_psms_not_discovery_eligibility():
    observations = pd.DataFrame(
        [
            {"run": "r", "scan": 1, "charge": 2, "accepted": True, "arm": "augmented", "sequence": "SHORT"},
            {"run": "r", "scan": 1, "charge": 3, "accepted": True, "arm": "augmented", "sequence": "SHORT"},
            {"run": "r", "scan": 4, "accepted": True, "arm": "augmented", "sequence": "LONGPEPTIDE"},
            {"run": "r", "scan": 2, "accepted": False, "arm": "augmented", "sequence": "REJECTED"},
            {"run": "r", "scan": 3, "accepted": True, "arm": "standard", "sequence": "BASELINE"},
            {"run": "other", "scan": 5, "accepted": True, "arm": "augmented", "sequence": "OTHER"},
        ]
    )
    binding = _cache_binding({"runs": [{"run": "r", "mzml": {"path": "source.mzML"}}]}, {}, observations, "r")
    assert binding["observations"] == 2
    assert binding["scan_digest"] == hashlib.sha256(b"[1,4]").hexdigest()


def test_mass_blocks_are_global_contiguous_and_ties_have_stable_owners():
    rows = [("B:r2:3", 103.0), ("A:r1:1", 100.0), ("C:r3:2", 101.0), ("B:r2:1", 100.0), ("A:r1:4", 104.0)]
    queries = pa.table(
        {
            "observation_id": [row[0] for row in rows],
            "neutral_mass": [row[1] for row in rows],
            "owner_block": pa.array([None] * len(rows), type=pa.int64()),
        }
    )
    assigned = assign_mass_blocks(queries, 2)
    assert list(zip(assigned["observation_id"].to_pylist(), assigned["owner_block"].to_pylist(), strict=True)) == [
        ("A:r1:1", 0),
        ("B:r2:1", 0),
        ("C:r3:2", 1),
        ("B:r2:3", 1),
        ("A:r1:4", 2),
    ]


def test_source_categories_aggregate_accepted_primary_and_alternative_assignments(
    reports, source_inputs, intact_product
):
    rows = [
        psm("PEPTIDE", 1),
        psm("PEPTIDE", 2, protein="a|alphanovo_1"),
        psm("PEPTLDE", 3, protein="a|alphanovo_1"),
        psm("ALTERNATE", 4, protein="a|alphanovo_ALTERNATE") | {"Mapped Proteins": "reference"},
        psm("UNKNOWN", 5, protein="a|alphanovo_UNKNOWN") | {"Mapped Proteins": "not-in-fasta"},
        psm("ANONLY", 6, protein="a|alphanovo_ANONLY"),
        psm("ANONLY", 7, modified="rejected-form"),
        psm("MISSING", 8, protein=""),
        psm("REFUNKNOWN", 9) | {"Mapped Proteins": "not-in-fasta"},
    ]
    sequences = sorted({row["Peptide"] for row in rows})
    products = [intact_product("PEPTIDE", "a|alphanovo_1")]
    products.extend(intact_product(value, f"a|alphanovo_{value}") for value in ("ALTERNATE", "UNKNOWN", "ANONLY"))
    inputs = source_inputs | {
        "appended_accessions": {row["protein_id"] for row in products},
        "searchable_products": pd.DataFrame(products),
    }
    result = accepted_observations(
        *reports(rows, [ion(value) for value in sequences], [peptide(value) for value in sequences]),
        {"run"},
        "A",
        "augmented",
        **inputs,
    )
    literal = source_summary(result, "sequence").set_index("sequence")
    normalized = source_summary(result, "normalized_sequence").set_index("normalized_sequence")
    assert literal.loc["PEPTIDE", "source_category"] == "reference_shared"
    assert literal.loc["PEPTIDE", "shared_source"]
    assert literal.loc["PEPTLDE", "source_category"] == "an_only"
    assert normalized.loc[normalize_peptide_sequence("PEPTIDE"), "source_category"] == "reference_shared"
    assert normalized.loc[normalize_peptide_sequence("PEPTIDE"), "shared_source"]
    assert literal.loc["ALTERNATE", "shared_source"]
    assert literal.loc["UNKNOWN", "source_category"] == "unresolved"
    assert literal.loc["MISSING", "source_category"] == "unresolved"
    assert literal.loc["ANONLY", "source_category"] == "an_only"
    assert not literal.loc["ANONLY", "reference_assignment"]
    assert literal.loc["REFUNKNOWN", "source_category"] == "reference_shared"
    assert literal.loc["REFUNKNOWN", "unresolved_assignment"]
    assert literal.source_category.value_counts().to_dict() == {"reference_shared": 3, "an_only": 2, "unresolved": 2}
    assert not result.loc[result.sequence.eq("ANONLY") & result.accepted, "unresolved_assignment"].any()


@pytest.mark.parametrize("missing", ["Mapped Proteins", "Assigned Modifications"])
def test_missing_source_header_cannot_claim_complete_attribution(reports, source_inputs, missing):
    paths = reports([psm("PEPTIDE")], [ion("PEPTIDE")], [peptide("PEPTIDE")])
    with paths[0].open("w") as handle:
        fields = [field for field in psm("PEPTIDE") if field != missing]
        writer = csv.DictWriter(handle, fields, delimiter="\t")
        writer.writeheader()
        writer.writerow({key: value for key, value in psm("PEPTIDE").items() if key != missing})
    with pytest.raises(ValueError, match=missing):
        accepted_observations(*paths, {"run"}, "A", "augmented", **source_inputs)


def test_unknown_primary_never_becomes_reference_by_not_having_an_prefix(reports, source_inputs):
    result = accepted_observations(
        *reports([psm("PEPTIDE", protein="unknown")], [ion("PEPTIDE")], [peptide("PEPTIDE")]),
        {"run"},
        "A",
        "augmented",
        **source_inputs,
    )
    source = source_summary(result, "sequence").iloc[0]
    assert source.source_category == "unresolved"
    assert not source.reference_assignment
    assert json.loads(result.iloc[0].unresolved_protein_ids) == ["unknown"]


@pytest.mark.parametrize(
    "corruption",
    [
        "artificial_nterm",
        "shorter_product",
        "false_full_length",
        "foreign_candidate",
        "wrong_interval",
        "wrong_search_offset",
        "changed_sequence",
    ],
)
def test_intact_recovery_requires_complete_parent_and_encoded_interval(corruption, intact_product):
    product = intact_product("MPEPTIDEKPEPTIDEK")
    candidates = pd.DataFrame([{"candidate_id": "an", "protein_id": "an", "sequence": product["sequence"]}])
    validate_candidate_products(pd.DataFrame([product]), candidates)
    changes = {
        "artificial_nterm": {"protein_nterm": True},
        "shorter_product": {
            "sequence": "MPEPTLDEK",
            "parent_end0": 9,
            "search_end0": len(BOUNDARY) + 9,
            "full_length": False,
        },
        "false_full_length": {"full_length": False},
        "foreign_candidate": {"candidate_id": "another"},
        "wrong_interval": {"parent_end0": len(product["sequence"]) - 1},
        "wrong_search_offset": {
            "search_start0": len(BOUNDARY) + 1,
            "search_end0": len(BOUNDARY) + len(product["sequence"]) + 1,
        },
        "changed_sequence": {"sequence": "A" + product["sequence"][1:]},
    }
    with pytest.raises(ValueError):
        validate_candidate_products(pd.DataFrame([product | changes[corruption]]), candidates)


def test_native_substring_accessions_do_not_create_an_support(reports, source_inputs, intact_product):
    product = intact_product("MPEPTIDEKPEPTIDEK")
    inputs = source_inputs | {"appended_accessions": {"an"}, "searchable_products": pd.DataFrame([product])}
    rows = [
        psm("PEPTIDEK", 1) | {"Mapped Proteins": "an"},
        psm("PEPTIDEK", 2, protein="an") | {"Mapped Proteins": "reference"},
        psm("PEPTIDEK", 3, protein="an"),
        psm("PEPTIDEKPEPTIDEK", 4, protein="an") | {"Mapped Proteins": "reference"},
        psm("MPEPTIDEKPEPTIDEK", 5, protein="an"),
    ]
    sequences = sorted({row["Peptide"] for row in rows})
    result = accepted_observations(
        *reports(rows, [ion(value) for value in sequences], [peptide(value) for value in sequences]),
        {"run"},
        "A",
        "augmented",
        **inputs,
    ).set_index("scan")
    assert result.accepted.all()
    assert result.appended_assignment.tolist() == [False, False, False, False, True]
    assert result.reference_assignment.tolist() == [True, True, False, True, False]
    assert result.unresolved_assignment.tolist() == [False, False, True, False, False]
    assert json.loads(result.loc[2, "protein_ids"]) == ["an", "reference"]
    assert json.loads(result.loc[2, "appended_protein_ids"]) == []
    assert json.loads(result.loc[2, "rejected_appended_protein_ids"]) == ["an"]
    assert json.loads(result.loc[5, "appended_protein_ids"]) == ["an"]
    sources = source_summary(result, "sequence").set_index("sequence")
    assert sources.loc["PEPTIDEK", "source_category"] == "reference_shared"
    assert not sources.loc["PEPTIDEK", "shared_source"]
    assert sources.loc["MPEPTIDEKPEPTIDEK", "source_category"] == "an_only"


def test_an_assignment_requires_actually_offered_localized_chemistry(reports, source_inputs, intact_product):
    sequence = "MCMPEPTIDEK"
    product = intact_product(sequence, oxidation_sites=((1,),))
    inputs = source_inputs | {"appended_accessions": {"an"}, "searchable_products": pd.DataFrame([product])}
    rows = [
        psm(sequence, 1, protein="an"),
        psm(sequence, 2, modified="M[147]C[160]MPEPTIDEK", protein="an", assigned="1M(15.9949)"),
        psm(sequence, 3, modified="MC[160]M[147]PEPTIDEK", protein="an", assigned="3M(15.9949)")
        | {"Mapped Proteins": "reference"},
        psm(sequence, 4, modified="n[43]MC[160]MPEPTIDEK", protein="an", assigned="N-term(42.0106)")
        | {"Mapped Proteins": "reference"},
        psm(sequence, 5, modified="M[147]C[160]MPEPTIDEK", protein="an", assigned="1M(15.9949), 2C(57.02146)"),
    ]
    ions = [ion(sequence, modified=row["Modified Peptide"]) for row in rows]
    result = accepted_observations(*reports(rows, ions, [peptide(sequence)]), {"run"}, "A", "augmented", **inputs)
    assert result.accepted.all()
    assert result.appended_assignment.tolist() == [False, True, False, False, True]
    assert result.reference_assignment.tolist() == [False, False, True, True, False]
    assert result.unresolved_assignment.tolist() == [True, False, False, False, False]
    assert result.rejected_appended_protein_ids.map(json.loads).tolist() == [["an"], [], ["an"], ["an"], []]


def test_intact_search_validation_accepts_bound_private_database_and_native_proofs(completed_intact_search):
    completed, database, stage = completed_intact_search
    assert _validated_search_database(completed, database, stage) == completed["outputs"]["search_database"]
    completed["arm"] = "standard"
    assert _validated_search_database(completed, database, stage) == completed["outputs"]["search_database"]
    completed["outputs"] = {}
    assert _validated_search_database(completed, database, stage) == database["outputs"]["decoys"]
    completed["arm"] = "augmented"
    with pytest.raises(KeyError, match="search_database"):
        _validated_search_database(completed, database, stage)


@pytest.mark.parametrize(
    "corruption", ["foreign_database", "changed_database", "foreign_proofs", "stale_proofs", "changed_adapter"]
)
def test_intact_search_validation_rejects_unbound_database_or_index_proofs(completed_intact_search, corruption):
    completed, database, stage = completed_intact_search
    proof_path = Path(completed["outputs"]["intact_index_proofs"]["path"])
    proof = json.loads(proof_path.read_text())
    if corruption == "foreign_database":
        completed["outputs"]["search_database"] = database["outputs"]["decoys"]
    elif corruption == "changed_database":
        Path(completed["outputs"]["search_database"]["path"]).write_text(">foreign\nANOTHERK\n")
    elif corruption == "foreign_proofs":
        foreign = stage.parent / "intact_index_proofs.json"
        foreign.write_text(proof_path.read_text())
        completed["outputs"]["intact_index_proofs"] = dda._file_identity(foreign)
    elif corruption == "stale_proofs":
        proof["proofs"] = []
        proof_path.write_text(json.dumps(proof))
        completed["outputs"]["intact_index_proofs"] = dda._file_identity(proof_path)
    else:
        Path(proof["adapter"]["path"]).write_bytes(b"changed adapter")
    with pytest.raises(ValueError):
        _validated_search_database(completed, database, stage)
