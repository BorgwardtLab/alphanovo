"""Scientific cache reuse and interrupted executions must remain input-bound."""

import json
from pathlib import Path

import pytest

from alphanovo.tokenizers import tokenizers
from experiments.metaproteomics_explorations import reinjection_all_discovery_candidates as all_discovery
from experiments.metaproteomics_explorations import reinjection_provenance as provenance
from experiments.metaproteomics_explorations import reinjection_raw_cache as raw_cache
from experiments.metaproteomics_explorations import reinjection_screen, reinjection_spectra


@pytest.fixture
def scientific_proof(tmp_path, native_digest):
    directory = tmp_path / "provenance"
    directory.mkdir()
    definitions = directory / "definitions.json"
    definitions.write_text(json.dumps(reinjection_screen.current_scientific_definitions()))
    paths = (
        set(reinjection_screen.scientific_producer_paths())
        | set(raw_cache.scientific_producer_paths())
        | {
            reinjection_spectra.__file__,
            tokenizers.__file__,
            str(Path(provenance.__file__).with_name("reinjection_screen_workflow.py")),
            str(Path(provenance.__file__).with_name("reinjection_index.py")),
            str(Path(provenance.__file__).with_name("reinjection_catalog.py")),
            str(Path(provenance.__file__).with_name("reinjection_cohort.py")),
            str(Path(provenance.__file__).with_name("NativeSearchSpace.java")),
            str(Path(provenance.__file__).with_name("reinjection_search_space.py")),
            provenance.__file__,
        }
    )
    native_path = native_digest()
    native = json.loads(native_path.read_text())
    engine = directory / "fixture_engine"
    engine.write_text("synthetic engine identity for isolated provenance tests")
    parameters = directory / "fixture.params"
    parameters.write_text("digest_mass_range = 500.0 5000.0\n")
    native["origin"] = {
        "engine": provenance.dda._file_identity(engine),
        "parameters": provenance.dda._file_identity(parameters),
        "producer": provenance.dda._file_identity(Path(provenance.__file__).with_name("NativeSearchSpace.java")),
    }
    native_path.write_text(json.dumps(native))
    export_path = directory / "native_export.json"
    export_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "output": provenance.dda._file_identity(native_path),
                "inputs_before": native["origin"],
                "inputs_after": native["origin"],
                "actual_search_parameters": native["origin"]["parameters"],
                "only_computational_parameter_changes": {},
            }
        )
    )
    payload = {
        "status": "complete",
        "package_boundary": {"tests": "deterministic fixture"},
        "producers": [provenance.dda._file_identity(Path(path)) for path in sorted(paths)],
        "scientific_definitions": provenance.dda._file_identity(definitions),
        "native_digest": provenance.dda._file_identity(native_path),
        "native_digest_export": provenance.dda._file_identity(export_path),
        "direct_comparison": {"passed": True, "cases": 1},
        "exhaustive_small_cases": {"passed": True, "cases": 1, "domain_exhausted": True},
        "resource_probe": {"passed": True, "elapsed_seconds": 1, "peak_rss_kib": 1},
        "evidence": {"definitions": provenance.dda._file_identity(definitions)},
    }
    marker = directory / "SCREEN_VALIDATION.json"
    marker.write_text(json.dumps(payload))
    return tmp_path, marker, payload


def test_current_numerical_chemistry_drift_invalidates_completed_proof(scientific_proof, monkeypatch):
    root, marker, _ = scientific_proof
    assert provenance.validate_screen_proof(root) == provenance.dda._file_identity(marker)
    changed = dict(reinjection_screen.current_scientific_definitions())
    changed["local_mass_tolerance_da"] *= 2
    monkeypatch.setattr(reinjection_screen, "current_scientific_definitions", lambda: changed)
    with pytest.raises(ValueError, match="numerical chemistry"):
        provenance.validate_screen_proof(root)


def test_incomplete_scientific_partition_cannot_publish_proof(scientific_proof):
    root, marker, payload = scientific_proof
    payload["exhaustive_small_cases"]["domain_exhausted"] = False
    marker.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="not exhausted"):
        provenance.validate_screen_proof(root)


def test_missing_actual_scientific_producer_is_rejected(scientific_proof):
    root, marker, payload = scientific_proof
    payload["producers"] = payload["producers"][:1]
    marker.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="omits required"):
        provenance.validate_screen_proof(root)


@pytest.mark.parametrize("change", ["different_table", "changed_export_input", "scientific_override"])
def test_native_numeric_domain_requires_current_bound_export(scientific_proof, change):
    root, marker, payload = scientific_proof
    export_path = Path(payload["native_digest_export"]["path"])
    exported = json.loads(export_path.read_text())
    if change == "different_table":
        native_path = Path(payload["native_digest"]["path"])
        native = json.loads(native_path.read_text())
        native["residue_masses"]["A"] = native["residue_masses"]["G"]
        native_path.write_text(json.dumps(native))
        payload["native_digest"] = provenance.dda._file_identity(native_path)
    elif change == "changed_export_input":
        exported["inputs_after"]["engine"]["sha256"] = "0" * 64
    else:
        exported["only_computational_parameter_changes"]["digest_mass_range"] = {
            "actual": "500 5000",
            "export": "0 5000",
        }
    export_path.write_text(json.dumps(exported))
    payload["native_digest_export"] = provenance.dda._file_identity(export_path)
    marker.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Native digestion export"):
        provenance.validate_screen_proof(root)


def test_matching_interrupted_stage_restarts_without_losing_evidence(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    stage = tmp_path / "screen" / "A" / "shards" / "0_of_4"
    binding = {"discovery": "frozen-observation-digest", "shard": 0, "shards": 4}
    provenance.start_workspace(stage, tmp_path, binding)
    (stage / "partial.tsv").write_text("incomplete observation evidence\n")
    provenance.start_workspace(stage, tmp_path, binding, resume=True)
    archived = list((tmp_path / "interrupted").rglob("partial.tsv"))
    assert len(archived) == 1
    assert archived[0].read_text() == "incomplete observation evidence\n"
    assert not (stage / "partial.tsv").exists()
    assert json.loads((stage / "STARTED.json").read_text())["binding"] == binding
    assert not (stage / "COMPLETE.json").exists()


def test_restart_rejects_foreign_fold_and_completed_results(tmp_path):
    stage = tmp_path / "screen" / "A"
    provenance.start_workspace(stage, tmp_path, {"fold": "A"})
    with pytest.raises(ValueError, match="incompatible resume"):
        provenance.start_workspace(stage, tmp_path, {"fold": "B"}, resume=True)
    (stage / "COMPLETE.json").write_text("{}")
    with pytest.raises(ValueError, match="completed scientific stage"):
        provenance.start_workspace(stage, tmp_path, {"fold": "A"}, resume=True)


def test_modified_execution_evidence_cannot_support_scientific_completion(scientific_proof):
    root, marker, payload = scientific_proof
    evidence = root / "provenance" / "execution.json"
    evidence.write_text('{"passed": true}')
    payload["evidence"]["execution"] = provenance.dda._file_identity(evidence)
    marker.write_text(json.dumps(payload))
    evidence.write_text('{"passed": false}')
    with pytest.raises(ValueError):
        provenance.validate_screen_proof(root)


def test_unrelated_shared_source_change_requires_explicit_equivalence_not_new_inputs(tmp_path):
    producer = tmp_path / "shared.py"
    producer.write_text("selection = 9\nunrelated = 1\n")
    frozen = {
        "producers": [provenance.dda._file_identity(producer)],
        "settings": {"selection": 9},
        "runs": ["discovery"],
        "folds": {"A": ["discovery"]},
        "references": {"reference": "unchanged"},
        "basis": "unchanged",
        "analysis_runs": "unchanged",
    }
    preflight = tmp_path / "preflight"
    preflight.mkdir()
    marker = preflight / "COMPLETE.json"
    marker.write_text(json.dumps(frozen))
    provenance.validate_frozen_producers(tmp_path, frozen)
    producer.write_text("selection = 9\nunrelated = 2\n")
    with pytest.raises(ValueError, match="explicit current equivalence"):
        provenance.validate_frozen_producers(tmp_path, frozen)
    directory = tmp_path / "provenance"
    directory.mkdir()
    execution = directory / "comparison.json"
    execution.write_text('{"selection_before": 9, "selection_after": 9}')
    proof = {
        "status": "complete",
        "preflight": provenance.dda._file_identity(marker),
        "historical_producers": frozen["producers"],
        "current_producers": [provenance.dda._file_identity(producer)],
        "settings": frozen["settings"],
        "inputs": {key: frozen[key] for key in ("runs", "folds", "references", "basis", "analysis_runs")},
        "comparison": {
            "passed": True,
            "cases": 1,
            "selection_equal": True,
            "acceptance_equal": True,
            "workflow_equal": True,
        },
        "execution_producers": [provenance.dda._file_identity(producer)],
        "evidence": {"comparison": provenance.dda._file_identity(execution)},
    }
    (directory / "PREFLIGHT_EQUIVALENCE.json").write_text(json.dumps(proof))
    provenance.validate_frozen_producers(tmp_path, frozen)
    assert json.loads(marker.read_text()) == frozen
    producer.write_text("selection = 8\nunrelated = 2\n")
    with pytest.raises(ValueError, match="different inputs"):
        provenance.validate_frozen_producers(tmp_path, frozen)


def test_screen_reuse_preserves_historical_proof_and_audits_changed_nonrequired_report(scientific_proof):
    source, marker, payload = scientific_proof
    report = source / "report.py"
    report.write_text("label = 'old'\n")
    historical_report = provenance.dda._file_identity(report)
    payload["producers"].append(historical_report)
    marker.write_text(json.dumps(payload))
    original_bytes = marker.read_bytes()
    report.write_text("label = 'new'\n")
    original_id, reuse_id = all_discovery._screen_reuse(source / "comparison", source, publish=True)
    audit = json.loads(Path(reuse_id["path"]).read_text())
    assert marker.read_bytes() == original_bytes
    assert original_id == provenance.dda._file_identity(marker)
    assert audit["omitted_nonrequired_historical_producers"] == [
        {"historical": historical_report, "current": provenance.dda._file_identity(report)}
    ]
    assert audit["status"] == "complete"


def test_screen_reuse_cannot_omit_a_changed_required_scientific_producer(scientific_proof):
    source, marker, payload = scientific_proof
    payload["producers"][0]["sha256"] = "0" * 64
    marker.write_text(json.dumps(payload))
    destination = source / "comparison"
    with pytest.raises(ValueError, match="omits required"):
        all_discovery._screen_reuse(destination, source, publish=True)
    assert not (destination / "provenance/SCREEN_REUSE.json").exists()
