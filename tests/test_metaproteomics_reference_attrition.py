"""Accounting keeps original parents, competing exclusions and incomplete evidence distinct."""

import hashlib
import json
from collections import Counter

import pandas as pd
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import reference_attrition as audit


@pytest.fixture
def selection():
    return {"min_score": 0.9, "min_length": 9, "min_resolved": 9}


@pytest.fixture
def predictions():
    return pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": [
                "PEPTLDEAA",
                "PEPTIDEAA",
                "SHORT",
                "PEPTIDEAA",
                "PEPTIDEAA",
                None,
            ],
            "peptide_prediction_detokenized": ["PEPTLDEAA", "PEPTIDEAA", "SHORT", "PEPTIDEAA", "PEPTIDEAA", None],
            "sequence_with_bags": ["PEPTLDEAA", "PEPTIDEAA", "SHORT", "PEP[TIDE]AA", "PEPTIDEAA", None],
            "score": [0.9, 0.99, 0.99, 0.99, 0.899, 0.99],
            "spec_idx": [1, 1, 2, 3, 4, 5],
            "beam_rank": [0, 1, 0, 0, 0, 0],
        }
    )


def test_predictions_keep_beams_and_count_original_parent_once(predictions, selection, tmp_path):
    source = tmp_path / "discovery_predictions.csv"
    predictions.to_csv(source, index=False)
    inputs = {"predictions": [audit.file_identity(source)]}
    per_run, summary = audit.prediction_audit(
        inputs, {"pooled": {"discovery"}}, selection, audit.Artifacts(), tmp_path / "parents.parquet", 2
    )
    final = next(row for row in summary if row["stage"] == "minimum_score")
    assert final["prediction_rows"] == 2
    assert final["prediction_spectra"] == 1
    assert final["original_normalized_parents"] == 1
    length = next(row for row in summary if row["stage"] == "minimum_length")
    assert length["prediction_rows"] == 4
    assert next(row for row in per_run if row["stage"] == "minimum_resolved")["prediction_rows"] == 3


def test_missing_fields_and_short_bags_remain_separate(predictions, selection):
    frame = predictions.copy()
    frame.loc[0, "score"] = float("nan")
    parents, masks = audit.prediction_masks(frame, selection)
    assert parents.loc[0] == "PEPTIDEAA"
    assert masks["valid_parent"].loc[0]
    assert not masks["required_fields"].loc[0]
    assert masks["minimum_length"].loc[3]
    assert not masks["minimum_resolved"].loc[3]
    with pytest.raises(ValueError, match="Missing saved prediction"):
        audit.prediction_masks(frame.drop(columns="spec_idx"), selection)


@pytest.fixture
def witness():
    return {
        "normalized_sequence": "PEPTIDEAA",
        "source_seed": "PEPTIDEAA",
        "mode": "exact",
        "rewrite_rules": [],
        "package_reachable": True,
        "reference_id": "0:MGYG000001_00001",
    }


def test_witnesses_preserve_overlaps_and_do_not_create_new_parents(witness):
    second = witness | {
        "normalized_sequence": "PEPTIDEAGG",
        "source_seed": "PEPTIDEAA",
        "mode": "package_composed_spectrum_compatible",
        "rewrite_rules": [["A", "GG"]],
        "reference_id": "0:human_accession",
    }
    third = witness | {"reference_id": "0:contaminant_accession", "package_reachable": False, "mode": "chemical"}
    flags = audit.witness_flags(
        "PEPTIDEAA",
        {"status": "complete_hit", "witnesses": [witness, second, third]},
        {"human": {"human_accession"}, "contaminant": {"contaminant_accession"}},
        has_bag=True,
    )
    frame = audit.parent_frame({"PEPTIDEAA": flags}, Counter({"PEPTIDEAA": 3}))
    summary = audit.summarize_screen(frame)
    assert len(frame) == summary["excluded_original_parents"] == 1
    assert summary["inclusive_flags"]["package_mass_rewrite"] == 1
    assert summary["pairwise_overlaps"]["microbial&human"] == 1
    assert summary["pairwise_overlaps"]["human&contaminant"] == 1
    assert summary["inclusive_flags"]["bag_observation_with_hit"] == 1
    assert "PEPTIDEAGG" not in set(frame["normalized_sequence"])


def test_any_invalid_or_incomplete_owner_excludes_parent():
    flags = {
        "PEPTIDEAA": audit.BITS["complete_no_hit"] | audit.BITS["invalid"],
        "PEPTIDEGG": audit.BITS["complete_no_hit"] | audit.BITS["incomplete"],
        "PEPTIDEQQ": audit.BITS["complete_no_hit"],
    }
    frame = audit.parent_frame(flags, Counter(dict.fromkeys(flags, 2)))
    summary = audit.summarize_screen(frame)
    assert summary["eligible_original_parents"] == 3
    assert summary["retained_original_parents"] == 1
    assert summary["excluded_original_parents"] == 2
    assert sum(summary["complete_flag_combinations"].values()) == 3


def test_reordered_composition_is_not_called_an_anchor_bag_match(witness):
    row = {"status": "complete_hit", "witnesses": [witness | {"normalized_sequence": "AAPEPTIDE", "mode": "composed"}]}
    flags = audit.witness_flags("PEPTIDEAA", row, {"human": set(), "contaminant": set()}, has_bag=False)
    assert flags & audit.BITS["reordered_equal_composition"]
    assert not flags & audit.BITS["bag_observation_with_hit"]


def test_inconsistent_completed_witness_or_unknown_reference_fails(witness):
    with pytest.raises(ValueError, match="no recorded witness"):
        audit.witness_flags("PEPTIDEAA", {"status": "complete_hit", "witnesses": []}, {}, has_bag=False)
    with pytest.raises(ValueError, match="Unattributed"):
        audit.witness_flags(
            "PEPTIDEAA",
            {"status": "complete_hit", "witnesses": [witness | {"reference_id": "0:unknown"}]},
            {},
            has_bag=False,
        )


def test_content_verification_rejects_changed_historical_input(tmp_path):
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"value": 1}))
    binding = audit.file_identity(path)
    path.write_text(json.dumps({"value": 2}))
    with pytest.raises(ValueError, match="differs from producer binding"):
        audit.Artifacts().read_json(binding)


def test_target_fasta_retains_whole_original_sequences_and_excludes_decoys(tmp_path):
    path = tmp_path / "additions.faa"
    path.write_text(
        ">a|alphanovo_A_1|alphanovo_A_1\nPEPTL\nDEAA\n>rev_a|alphanovo_A_1|alphanovo_A_1\nAAEDLTP EP\n>sp|reference|\nOTHERSEQ\n"
    )
    assert audit.fasta_targets(path) == {"PEPTIDEAA": "a|alphanovo_A_1|alphanovo_A_1"}


def test_native_screen_export_reconciles_physical_owners_and_fasta(tmp_path):  # noqa: PLR0915
    root, output = tmp_path / "native", tmp_path / "audit"
    output.mkdir()
    sequences = {"r1": "PEPTIDEAA", "r2": "PEPTIDEGG", "r3": "PEPTIDEQQ"}
    folds = {"A": ["r2", "r3"], "B": ["r1", "r3"], "C": ["r1", "r2"]}
    references = {}
    for name in ("human", "contaminant"):
        path = tmp_path / f"{name}.faa"
        path.write_text(f">{name}_accession\nPEPTIDEAA\n")
        references[name] = audit.file_identity(path)
    preflight = {
        "references": references,
        "basis": {"sha256": "frozen_combined_reference"},
        "folds": {fold: {"discovery": runs} for fold, runs in folds.items()},
    }
    prepared = {"prepared_databases": {}}
    for scope, runs in {**{f"crossfit_{fold}": runs for fold, runs in folds.items()}, "all12": list(sequences)}.items():
        folder = tmp_path / scope
        folder.mkdir()
        parents = [sequences[run] for run in runs]
        table = pd.DataFrame({"normalized_sequence": parents, "retained": [True] * len(parents)})
        table.to_parquet(folder / "retention.parquet", index=False)
        fasta = folder / "additions.faa"
        fasta.write_text("".join(f">a|alphanovo_{i}|alphanovo_{i}\n{parent}\n" for i, parent in enumerate(parents)))
        prepared["prepared_databases"][scope] = {
            "retention": audit.file_identity(folder / "retention.parquet"),
            "plain_additions": audit.file_identity(fasta),
            "population": {"retained_targets": len(parents)},
        }
    for fold, runs in folds.items():
        discovery, screen = root / "discovery" / fold, root / "screen" / fold
        discovery.mkdir(parents=True)
        screen.mkdir(parents=True)
        rows = [
            {
                "observation_id": f"{fold}:{run}:0",
                "run": run,
                "prediction_row": 0,
                "candidate_id": hashlib.sha256(sequences[run].encode()).hexdigest(),
                "normalized_sequence": sequences[run],
                "sequence_with_bags": sequences[run],
            }
            for run in runs
        ]
        pd.DataFrame(rows).to_parquet(discovery / "observations.parquet", index=False)
        marker = discovery / "COMPLETE.json"
        marker.write_text(
            json.dumps(
                {
                    "outputs": {"observations": audit.file_identity(discovery / "observations.parquet")},
                    "discovery_runs": runs,
                }
            )
        )
        statuses = pd.DataFrame(rows).drop(columns=["normalized_sequence", "sequence_with_bags"])
        statuses["status"] = "complete_no_hit"
        statuses["witnesses"] = [[] for _ in rows]
        statuses.to_parquet(screen / "observations.parquet", index=False)
        (screen / "COMPLETE.json").write_text(
            json.dumps(
                {
                    "discovery": audit.file_identity(marker),
                    "reference": preflight["basis"],
                    "outputs": {"observations": audit.file_identity(screen / "observations.parquet")},
                }
            )
        )
    artifacts = audit.Artifacts()
    summaries, retained = audit.screen_audit(root, preflight, prepared, artifacts, output, 1)
    assert summaries["all12"]["physical_observations"] == 3
    assert summaries["all12"]["fold_owner_observations"] == 6
    assert summaries["all12"]["retained_original_parents"] == 3
    assert retained["crossfit_A"] == {"PEPTIDEGG", "PEPTIDEQQ"}
    assert retained["all12"] == set(sequences.values())
    producer = output / "producer.py"
    producer.write_text("frozen_accounting_producer\n")
    inputs = {"artwork": "same_content_binding"}
    previous = {
        "schema": "alphanovo.reference_attrition.v1",
        "inputs": inputs,
        "selection": {},
        "screen_flags": audit.BITS,
        "producer": audit.file_identity(producer),
        "verified_consumed_artifacts": list(artifacts.consumed.values()),
        "screens": summaries,
        "exports": {
            f"{scope}_parents.parquet": audit.file_identity(output / f"{scope}_parents.parquet") for scope in summaries
        },
    }
    summary_path = output / "audit.json"
    summary_path.write_text(json.dumps(previous))
    (output / "COMPLETE.json").write_text(
        json.dumps({"status": "complete", "audit": audit.file_identity(summary_path)})
    )
    reused_output = tmp_path / "reused"
    reused_output.mkdir()
    reused, reused_retained, _ = audit.reuse_screens(output, inputs, {}, prepared, audit.Artifacts(), reused_output)
    assert reused == summaries
    assert reused_retained == retained
    with pytest.raises(ValueError, match="different frozen inputs"):
        audit.reuse_screens(output, {"artwork": "changed_binding"}, {}, prepared, audit.Artifacts(), reused_output)
    (output / "crossfit_A_parents.parquet").write_bytes(b"tampered_parent_export")
    with pytest.raises(ValueError, match="differs from producer binding"):
        audit.reuse_screens(output, inputs, {}, prepared, audit.Artifacts(), reused_output)


def test_nested_projection_preserves_counted_witness_fields(witness, tmp_path):
    path = tmp_path / "screen.parquet"
    row = {
        "observation_id": "A:r1:1",
        "run": "r1",
        "prediction_row": 1,
        "candidate_id": "candidate",
        "status": "complete_hit",
        "witnesses": [witness | {"fragment_differences": [{"delta_mz": 0.001}], "unused": "not_counted"}],
    }
    pd.DataFrame([row]).to_parquet(path, index=False)
    table = pq.ParquetFile(path)
    projected = next(table.iter_batches(batch_size=1, columns=audit.projected_screen_columns(table))).to_pylist()[0]
    assert set(projected["witnesses"][0]) == set(audit.WITNESS_FIELDS)
    assert audit.witness_flags("PEPTIDEAA", row, {}, has_bag=False) == audit.witness_flags(
        "PEPTIDEAA", projected, {}, has_bag=False
    )


def test_prediction_receipt_reuse_rejects_changed_selection(predictions, selection, tmp_path):
    source, output = tmp_path / "first", tmp_path / "second"
    source.mkdir()
    output.mkdir()
    path = tmp_path / "r1_predictions.csv"
    predictions.to_csv(path, index=False)
    inputs, scopes = {"predictions": [audit.file_identity(path)]}, {"pooled": {"r1"}}
    producer = source / "producer.py"
    producer.write_text("original_producer\n")
    runs, stages = audit.prediction_audit(
        inputs, scopes, selection, audit.Artifacts(), source / "prediction_parent_stages.parquet", 2
    )
    pd.DataFrame(runs).to_csv(source / "prediction_runs.tsv", sep="\t", index=False)
    pd.DataFrame(stages).to_csv(source / "prediction_stages.tsv", sep="\t", index=False)
    receipt = audit.prediction_receipt(inputs, scopes, selection, source, audit.file_identity(producer))
    (source / "PREDICTION_COMPLETE.json").write_text(json.dumps(receipt))
    _, reused, _ = audit.reuse_predictions(source, inputs, scopes, selection, audit.Artifacts(), output)
    assert next(row for row in reused if row["stage"] == "minimum_score")["original_normalized_parents"] == 1
    assert next(row for row in reused if row["stage"] == "saved")["original_normalized_parents"] is None
    with pytest.raises(ValueError, match="different eligibility"):
        audit.reuse_predictions(source, inputs, scopes, selection | {"min_score": 0.8}, audit.Artifacts(), output)


def test_pooled_psm_membership_is_separate_from_independent_peptide_membership(tmp_path):
    tables = {
        "pooled_cohort": pd.DataFrame({"normalized_sequence": ["PEPTIDEAA"], "appended": [True], "accepted_psms": [2]}),
        "pooled_membership": pd.DataFrame({"normalized_sequence": ["PEPTIDEAA"], "arm": ["augmented"]}),
        "pooled_peptide_reports": pd.DataFrame(
            {
                "normalized_sequence": ["PEPTIDEAA", "PEPTIDEAA", "OTHERSEQAA", "OTHERSEQAA"],
                "arm": ["augmented", "augmented", "augmented", "standard"],
                "primary_appended_assignment": [True, True, False, False],
            }
        ),
        "reinjection_membership": pd.DataFrame(columns=["fold", "condition"]),
        "reinjection_source_groups": pd.DataFrame(columns=["fold", "condition"]),
    }
    outputs = {}
    for name, frame in tables.items():
        path = tmp_path / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        outputs[name] = audit.file_identity(path)
    for name in ("reinjection_yields", "pooled_endpoints"):
        path = tmp_path / f"{name}.json"
        path.write_text("{}")
        outputs[name] = audit.file_identity(path)
    reports = {"policy": {}, "outputs": outputs}
    summary = audit.acceptance_audit(reports, audit.Artifacts(), {"pooled": {"PEPTIDEAA"}})["scopes"]["pooled"]
    assert summary["accepted_psm_derived_normalized_sequences_by_condition"] == {"augmented": 1}
    assert summary["independent_peptide_report_normalized_sequences_by_condition"] == {
        "augmented": 2,
        "standard": 1,
    }
    assert summary["independent_peptide_report_appended_normalized_sequences_by_condition"] == {
        "augmented": 1,
        "standard": 0,
    }
    with pytest.raises(ValueError, match="Pooled PSM-derived appended sequence"):
        audit.acceptance_audit(reports, audit.Artifacts(), {"pooled": set()})
