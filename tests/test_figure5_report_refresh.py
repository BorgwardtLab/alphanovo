"""Probability refresh preserves historical search ownership and rebuilds peptide evidence."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import figure5_search_results as results
from scripts.dda_search import native_hits, peptide_inputs
from tests.test_figure5_search_results import _ion, _peptide, _psm, _reports
from tests.test_figure5_search_results import generation as generation  # noqa: PLC0414 -- pytest fixture re-export


def _identity(path):
    return peptide_inputs.file_identity(path)


def _write(path, value):
    path.write_text(json.dumps(value, sort_keys=True))
    return _identity(path)


def _historical_policy():
    policy = copy.deepcopy(results.POLICY)
    for key in tuple(policy):
        if key.startswith("probability_") or key == "reported_psm_probability_minimum":
            del policy[key]
    policy["pooled_acceptance"] = (
        "target membership in independently accepted PSM or peptide report; no additional ion/peptide gate for pooled PSMs"
    )
    policy["reinjection_acceptance"] = {
        key: value
        for key, value in policy["reinjection_acceptance"].items()
        if not key.startswith("probability_") and key != "reported_psm_probability_minimum"
    }
    return policy


@pytest.fixture
def historical(generation, monkeypatch):
    root = generation.root
    prepared = generation.prepared
    qualification = prepared["qualification"]
    acquisition = root / "run.mzML"
    acquisition.write_bytes(b"bound acquisition")
    for name in ("catalog", "common_reference", "original_preparation"):
        prepared[name] = _write(root / (name + ".json"), {"kind": name})
    prepared["historical_acquisitions"] = ["run"]
    for row in prepared["searches"]:
        row["qualification"] = qualification
        row["rescoring_population"] = row["run_stems"]
        row["frozen_inputs"]["acquisition_0"] = _identity(acquisition)
        stage = generation.stage(row["name"])
        for filename in ("COMPLETE.json", "LAUNCH.json"):
            value = results._load(stage / filename)
            value["inputs"] = row["frozen_inputs"]
            _write(stage / filename, value)
    prepared_identity = _write(root / "PREPARED.json", prepared)
    policy = _historical_policy()
    reports = {}
    with monkeypatch.context() as context:
        context.setattr(results, "passes_percolator_probability", lambda value: True)
        for row in prepared["searches"]:
            name = row["name"]
            stage = generation.stage(name)
            matched = results._load(stage / "MATCHED_COMPLETE.json")
            matched["preparation"] = prepared_identity
            matched["search"] = _identity(stage / "COMPLETE.json")
            _write(stage / "MATCHED_COMPLETE.json", matched)
            psms = [_psm("PEPTIDEK", 1), _psm("ANOTHERK", 2)]
            psms[1]["Probability"] = "0.98"
            _reports(stage, psms, peptides=[_peptide("PEPTIDEK"), _peptide("ANOTHERK")], ions=[_ion(p) for p in psms])
            marker = results.prepare_search(root, name)
            report = results._load(marker)
            inventory = _write(stage / "inventory.jsonl", {"offered": "bound historical forms"})
            audit = _write(
                stage / "NATIVE_ASSIGNMENTS.json",
                {
                    "schema": "dda_native_assignments/v1",
                    "status": "complete",
                    "rows_dropped": 0,
                    "inventory": {"offered_forms": inventory},
                },
            )
            complete = results._load(stage / "COMPLETE.json")
            complete.update(
                schema=native_hits.SCHEMA, execution=native_hits.EXECUTION, scoring_recomputed=False, rows_dropped=0
            )
            complete["outputs"].update(assignment_inventory=inventory, assignment_proof=audit)
            complete["reports"] = {str(Path(i["path"]).relative_to(stage)): i for i in report["reports"].values()}
            search_identity = _write(stage / "COMPLETE.json", complete)
            matched["search"] = search_identity
            matched_identity = _write(stage / "MATCHED_COMPLETE.json", matched)
            report["inputs"].update(
                search_complete=search_identity,
                matched_complete=matched_identity,
                assignment_inventory=inventory,
                assignment_proof=audit,
            )
            report["policy"] = policy
            reports[name] = _write(marker, report)
    summary = _write(
        root / "published.json",
        {
            "schema": results.RESULTS_SCHEMA,
            "status": "complete",
            "scope": "all",
            "policy": policy,
            "qualification": qualification,
            "inputs": {
                "prepared": prepared_identity,
                "preparations": {"pooled": prepared_identity, "reinjection": prepared_identity},
                "search_reports": reports,
            },
        },
    )
    return SimpleNamespace(
        root=root, summary=Path(summary["path"]), reports=reports, stage=generation.stage, new=root.parent / "fresh"
    )


def test_refresh_filters_exact_psms_rebuilds_peptides_and_keeps_source_generations(historical):
    prepared = results.prepare_refresh(historical.summary, historical.new)
    before = historical.summary.read_bytes()
    name = "pooled_standard"
    marker = results.refresh_search(historical.new, name)
    report = results.validate_refreshed_report(historical.new, name)
    old = results._load(Path(historical.reports[name]["path"]))
    observations = pd.read_parquet(report["outputs"]["accepted"]["path"])
    expected = pd.read_parquet(old["outputs"]["accepted"]["path"]).iloc[[0]].reset_index(drop=True)
    pd.testing.assert_frame_equal(observations, expected)
    assert report["counts"]["accepted_psms"] == 1
    assert pd.read_parquet(report["outputs"]["peptide_report"]["path"]).sequence.tolist() == ["PEPTIDEK"]
    assert report["peptide_support_source"] == "complete historical PSM report ordinal coverage"
    assert report["inputs"]["historical_report"] == historical.reports[name]
    assert report["historical_producers"] == old["producers"]
    assert report["inputs"]["prepared"] == _identity(prepared)
    assert historical.summary.read_bytes() == before
    assert marker == historical.new / "reporting/searches" / name / "COMPLETE.json"


def test_refresh_reinjection_reads_all_target_report_rows_for_peptide_support(historical):
    name = "crossfit_A_standard"
    old = results._load(Path(historical.reports[name]["path"]))
    # Keep the original literal/ion intersection deliberately smaller than the raw report.
    accepted = pd.read_parquet(old["outputs"]["accepted"]["path"]).iloc[[0]]
    accepted.to_parquet(old["outputs"]["accepted"]["path"], index=False)
    old["outputs"]["accepted"] = _identity(Path(old["outputs"]["accepted"]["path"]))
    old["counts"]["accepted_psms"] = 1
    for flag in (*results.SOURCE_FLAGS, *results.PRIMARY_FLAGS):
        old["counts"][flag] = int(accepted[flag].sum())
    stage = historical.stage(name)
    psms = [_psm("PEPTIDEK", 1), _psm("ANOTHERK", 2)]
    _reports(stage, psms)
    old["reports"] = {label: _identity(stage / f"{label}.tsv") for label in ("psm", "ion", "peptide")}
    completed = results._load(stage / "COMPLETE.json")
    completed["reports"] = {str(Path(i["path"]).relative_to(stage)): i for i in old["reports"].values()}
    old["inputs"]["search_complete"] = _write(stage / "COMPLETE.json", completed)
    matched = results._load(stage / "MATCHED_COMPLETE.json")
    matched["search"] = old["inputs"]["search_complete"]
    old["inputs"]["matched_complete"] = _write(stage / "MATCHED_COMPLETE.json", matched)
    historical.reports[name] = _write(Path(historical.reports[name]["path"]), old)
    summary = results._load(historical.summary)
    summary["inputs"]["search_reports"] = historical.reports
    _write(historical.summary, summary)
    results.prepare_refresh(historical.summary, historical.new)
    report = results._load(results.refresh_search(historical.new, name))
    assert report["counts"]["accepted_psms"] == 1
    assert report["peptide_support_source"] == "all qualifying target rows in original psm.tsv"
    assert set(pd.read_parquet(report["outputs"]["peptide_report"]["path"]).sequence) == {"PEPTIDEK", "ANOTHERK"}


def test_refresh_zero_qualifying_psms_keeps_typed_empty_outputs(historical):
    name = "pooled_standard"
    marker = Path(historical.reports[name]["path"])
    old = results._load(marker)
    rows = pq.read_table(old["outputs"]["accepted"]["path"]).to_pylist()
    for row in rows:
        raw = json.loads(row["psm_raw"])
        raw["Probability"] = "0.989999"
        row["psm_raw"] = json.dumps(raw, sort_keys=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=results.OBS_SCHEMA), old["outputs"]["accepted"]["path"])
    old["outputs"]["accepted"] = _identity(Path(old["outputs"]["accepted"]["path"]))
    historical.reports[name] = _write(marker, old)
    summary = results._load(historical.summary)
    summary["inputs"]["search_reports"] = historical.reports
    _write(historical.summary, summary)
    results.prepare_refresh(historical.summary, historical.new)
    results.refresh_search(historical.new, name)
    report = results.validate_refreshed_report(historical.new, name)
    assert report["counts"]["accepted_psms"] == 0
    for label, schema in (
        ("accepted", results.OBS_SCHEMA),
        ("assignments", results.ASSIGN_SCHEMA),
        ("peptide_report", results.PEPTIDE_SCHEMA),
    ):
        table = pq.read_table(report["outputs"][label]["path"])
        assert table.schema == schema
        assert table.num_rows == 0


def test_refresh_revalidates_sources_after_publication_and_rolls_back(historical, monkeypatch):
    results.prepare_refresh(historical.summary, historical.new)
    original = results.relations._publish
    source = historical.stage("pooled_standard") / "ion.tsv"

    def publish(*args, **kwargs):
        original(*args, **kwargs)
        source.write_bytes(source.read_bytes() + b"\n")

    monkeypatch.setattr(results.relations, "_publish", publish)
    with pytest.raises(ValueError, match="refresh input"):
        results.refresh_search(historical.new, "pooled_standard")
    destination = historical.new / "reporting/searches/pooled_standard"
    assert not list(destination.iterdir())


def test_refresh_rejects_gaps_in_complete_psm_report_ordinal_coverage(historical):
    old = results._load(Path(historical.reports["pooled_standard"]["path"]))
    rows = pq.read_table(old["outputs"]["accepted"]["path"]).to_pylist()
    rows[1]["psm_report_row"] += 1
    path = historical.root / "bad_ordinals.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=results.OBS_SCHEMA), path)
    work = historical.root / "ordinal_work"
    work.mkdir()
    with pytest.raises(ValueError, match="every original report ordinal"):
        results._refresh_psms(path, work, old)


def test_refresh_all_searches_join_across_historical_execution_producers(historical, monkeypatch):
    summary = results._load(historical.summary)
    selected = results._load(Path(summary["inputs"]["prepared"]["path"]))
    producer = historical.root / "selected_adapter.py"
    producer.write_text("selected generation execution producer\n")
    for row in selected["searches"]:
        if not row["name"].startswith("pooled_"):
            row["frozen_inputs"]["peptide_input_source"] = _identity(producer)
    selected_identity = _write(historical.root / "SELECTED_PREPARATION.json", selected)
    summary["inputs"]["prepared"] = selected_identity
    summary["inputs"]["preparations"]["pooled"] = selected_identity
    _write(historical.summary, summary)
    results.prepare_refresh(historical.summary, historical.new)
    for name in results.EXPECTED_SEARCHES:
        results.refresh_search(historical.new, name)
    visited = []
    original = results._pooled_outputs

    def pooled(stages, output, workers):
        assert not output.is_relative_to(historical.new)
        visited.append(output)
        return original(stages, output, workers)

    monkeypatch.setattr(results, "_pooled_outputs", pooled)
    pooled_marker = results.aggregate_results(historical.new, scope="pooled")
    reinjection_marker = results.aggregate_results(historical.new, scope="reinjection")
    marker = results.join_results(historical.new, reinjection_marker.parent, pooled_marker.parent)
    joined = results._load(marker)
    assert set(joined["inputs"]["search_reports"]) == set(results.EXPECTED_SEARCHES)
    assert len(pd.read_parquet(joined["outputs"]["pooled_observations"]["path"])) == 2
    assert len(pd.read_parquet(joined["outputs"]["reinjection_observations"]["path"])) == 9
    old = results._load(Path(historical.reports["crossfit_A_standard"]["path"]))
    fresh = results._load(historical.new / "reporting/searches/crossfit_A_standard/COMPLETE.json")
    assert fresh["search_inputs"] == old["search_inputs"]
    assert fresh["search_inputs"] != selected["searches"][2]["frozen_inputs"]
    assert visited
    assert not visited[0].exists()
    assert all(Path(i["path"]).is_relative_to(historical.new) for i in joined["outputs"].values())


def test_pooled_endpoints_accept_no_qualifying_peptide_population(tmp_path):
    path = tmp_path / "empty_peptides.parquet"
    pq.write_table(pa.Table.from_pylist([], schema=results.PEPTIDE_SCHEMA), path)
    stages = {
        name: {"outputs": {"peptide_report": _identity(path)}, "counts": {"accepted_psms": 0}}
        for name in ("pooled_standard", "pooled_augmented")
    }
    outputs = results._pooled_endpoints(stages, tmp_path, 1)
    endpoints = results._load(Path(outputs["pooled_endpoints"]["path"]))
    for counts in endpoints["ambiguity_groups"].values():
        assert set(counts.values()) == {0}
    groups = pq.read_table(outputs["pooled_sequence_groups"]["path"])
    assert groups.schema.names == ["normalized_sequence", "group_id"]
    assert all(pa.types.is_string(field.type) for field in groups.schema)
    assert groups.num_rows == 0


@pytest.mark.parametrize("mutation", ["policy", "native_receipt", "historical_producer"])
def test_refresh_rejects_changed_preparation_or_historical_producer(historical, mutation):
    prepared_path = results.prepare_refresh(historical.summary, historical.new)
    prepared = results._load(prepared_path)
    if mutation == "policy":
        prepared["policy"]["reported_psm_probability_minimum"] = 0.98
        _write(prepared_path, prepared)
    elif mutation == "native_receipt":
        del prepared["searches"][0]["historical_reporting"]["assignment_proof"]
        _write(prepared_path, prepared)
    else:
        old = results._load(Path(historical.reports["pooled_standard"]["path"]))
        identity = old["producers"]["results"]
        # Producer mutation is tested with a private copy, never the checkout producer.
        path = historical.root / "producer.py"
        path.write_bytes(Path(identity["path"]).read_bytes())
        old["producers"]["results"] = _identity(path)
        historical.reports["pooled_standard"] = _write(Path(historical.reports["pooled_standard"]["path"]), old)
        path.write_text("changed")
    with pytest.raises(ValueError):
        results.validate_refresh_preparation(historical.new)
