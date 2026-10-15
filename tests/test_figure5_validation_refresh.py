import hashlib
import json
import os

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import figure5_validation_refresh as refresh


@pytest.fixture
def observations():
    rows = []
    for owner, arm, run, scan, state in [
        ("minus", "standard", "run", 10, "incomplete"),
        ("elsewhere", "standard", "other", 20, "incomplete"),
        ("plus", "augmented", "run", 10, "complete_hit"),
        ("removed_alternative", "augmented", "run", 11, "complete_hit"),
        ("invalid", "augmented", "run", 12, "invalid"),
        ("no_hit", "augmented", "run", 13, "complete_no_hit"),
    ]:
        rows.append(
            {
                "observation_id": owner,
                "arm": arm,
                "run": run,
                "scan": scan,
                "fold": "A",
                "accepted": True,
                "reference_state": state,
                "comparison_state": state,
                "recovery_state": state,
                "same_spectrum_alternative": state == "complete_hit",
                "elsewhere_alternative": state == "complete_hit",
            }
        )
    return pd.DataFrame(rows)


def test_owner_projection_requires_every_immutable_observation_field(observations):
    selected = observations.loc[[3, 0], ["observation_id", "run", "scan"]]
    projected = refresh.exact_owner_subset(observations, selected)
    assert projected.observation_id.tolist() == selected.observation_id.tolist()
    assert projected.comparison_state.tolist() == ["complete_hit", "incomplete"]
    selected.loc[3, "scan"] = 99
    with pytest.raises(ValueError, match="fields changed"):
        refresh.exact_owner_subset(observations, selected)


@pytest.mark.parametrize("change", ["missing", "duplicate_old", "duplicate_new"])
def test_owner_projection_rejects_missing_or_duplicate_owners(observations, change):
    original = observations
    selected = observations[["observation_id", "run", "scan"]].copy()
    if change == "missing":
        selected.loc[0, "observation_id"] = "new"
    elif change == "duplicate_old":
        original = pd.concat([original, original.iloc[:1]])
    else:
        selected = pd.concat([selected, selected.iloc[:1]])
    with pytest.raises(ValueError, match=r"escape|repeat"):
        refresh.exact_owner_subset(original, selected)


def test_comparison_pool_is_restricted_before_new_flags_are_aggregated(observations):
    records = [
        {"observation_id": "plus", "accepted_an_minus_owners": [["run", 10, "minus"], ["other", 20, "elsewhere"]]},
        {"observation_id": "removed_alternative", "accepted_an_minus_owners": [["run", 10, "removed_minus"]]},
    ]
    projected = refresh.comparison_projection(observations, iter(records)).set_index("observation_id")
    assert projected.loc["plus", "comparison_state"] == "complete_hit"
    assert bool(projected.loc["plus", "same_spectrum_alternative"])
    assert bool(projected.loc["plus", "elsewhere_alternative"])
    assert projected.loc["removed_alternative", "comparison_state"] == "complete_no_hit"
    assert not bool(projected.loc["removed_alternative", "same_spectrum_alternative"])
    assert not bool(projected.loc["removed_alternative", "elsewhere_alternative"])
    assert projected.loc["invalid", "comparison_state"] == "invalid"
    assert projected.loc["no_hit", "comparison_state"] == "complete_no_hit"
    assert projected.reference_state.tolist() == observations.reference_state.tolist()
    assert projected.recovery_state.tolist() == observations.recovery_state.tolist()


def test_missing_positive_comparison_witness_cannot_become_absence(observations):
    with pytest.raises(ValueError, match="no ownership witnesses"):
        refresh.comparison_projection(observations, [])


def test_incomplete_domain_retains_positive_flags_without_becoming_complete(observations):
    source = observations.loc[observations.observation_id.isin(["minus", "plus"])].copy()
    source.loc[source.observation_id.eq("plus"), "comparison_state"] = "incomplete"
    records = [{"observation_id": "plus", "accepted_an_minus_owners": [["run", 10, "minus"]]}]
    result = refresh.comparison_projection(source, records).set_index("observation_id")
    assert result.loc["plus", "comparison_state"] == "incomplete"
    assert bool(result.loc["plus", "same_spectrum_alternative"])
    assert not bool(result.loc["plus", "elsewhere_alternative"])


def test_retained_comparison_owner_cannot_cross_a_fold(observations):
    records = [{"observation_id": "plus", "accepted_an_minus_owners": [["wrong", 10, "minus"]]}]
    with pytest.raises(ValueError, match="physical ownership"):
        refresh.comparison_projection(observations, records)


def test_witness_stream_hashes_every_record_and_keeps_only_selected_owners(tmp_path):
    source = tmp_path / "source.jsonl"
    records = [
        {"purpose": "reference", "observation_id": "kept", "witnesses": ["unchanged"]},
        {"purpose": "comparison_ownership", "observation_id": "kept", "accepted_an_minus_owners": [["r", 1, "m"]]},
        {"purpose": "comparison_ownership", "observation_id": "removed", "accepted_an_minus_owners": [["r", 2, "n"]]},
    ]
    source.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records))
    identity = refresh._identity(source)
    output = tmp_path / "projected.jsonl"
    counts = refresh._comparison_records(identity, {"kept"}, output)
    assert counts == {"source_lines": 3, "retained_records": 1}
    assert json.loads(output.read_text()) == records[1]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == identity["sha256"]
    source.write_text(source.read_text().replace("unchanged", "different"))
    with pytest.raises(ValueError, match="witnesses changed"):
        refresh._comparison_records(identity, {"kept"}, tmp_path / "bad.jsonl")


def test_parser_budget_exhaustion_is_an_error_without_a_negative_result(tmp_path):
    source = tmp_path / "large.jsonl"
    source.write_text(json.dumps({"purpose": "reference", "witnesses": ["x" * 100]}) + "\n")
    with pytest.raises(MemoryError, match="parser byte budget"):
        refresh._comparison_records(refresh._identity(source), set(), tmp_path / "not-complete.jsonl", memory_bytes=20)


def test_historical_source_closure_detects_same_size_restored_mtime_mutation(tmp_path):
    names = (
        "results/assessment/COMPLETE.json",
        "results/assessment/observations.parquet",
        "results/assessment/recovery_support.parquet",
        "results/accepted/COMPLETE.json",
        "results/accepted/candidates.parquet",
        "preflight/COMPLETE.json",
    )
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"original")
    changed = tmp_path / names[1]
    original = changed.stat()

    def mutate():
        with refresh._historical_sources(tmp_path, "reinjection"):
            changed.write_bytes(b"changed!")
            os.utime(changed, ns=(original.st_atime_ns, original.st_mtime_ns))

    with pytest.raises(ValueError, match="changed"):
        mutate()


@pytest.fixture
def pooled_history(tmp_path):
    names = (
        "COMPLETE.json",
        "population/INPUTS.json",
        "population/COMPLETE.json",
        "population/peptides.parquet",
        "population/observations.parquet",
        "mapping/COMPLETE.json",
        "mapping/peptides.parquet",
        "mapping/eligible.parquet",
        "spectra/COMPLETE.json",
        "spectra/observations.parquet",
        "spectra/local.parquet",
        "spectra/examples.json",
        "alignments/COMPLETE.json",
        "alignments/pairs.parquet",
        "alignments/loci.parquet",
        "EXAMPLE_CRITERIA.json",
        "summary/COMPLETE.json",
    )
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"status":"complete"}' if name.endswith("COMPLETE.json") else "original")
    proof = tmp_path / "HISTORICAL_PROOF.json"
    proof.write_text(json.dumps({"inputs": [refresh._identity(tmp_path / name) for name in names]}))
    return tmp_path, proof


def test_pooled_projection_requires_preexisting_identity_for_every_source(pooled_history):
    root, proof = pooled_history
    with refresh._historical_sources(root, "pooled", proof) as bindings:
        assert bindings["spectra/local.parquet"]["sha256"] == hashlib.sha256(b"original").hexdigest()
    replacement = root / "spectra/local.parquet"
    replacement.write_text("changed!")
    with (
        pytest.raises(ValueError, match="Historical lineage proof"),
        refresh._historical_sources(root, "pooled", proof),
    ):
        pytest.fail("Replaced historical data must not enter projection")


def test_pooled_projection_rejects_missing_historical_proof(pooled_history):
    root, _ = pooled_history
    with (
        pytest.raises(ValueError, match="preexisting historical SHA proof"),
        refresh._historical_sources(root, "pooled"),
    ):
        pytest.fail("Unbound history must not enter projection")


def test_refresh_removes_candidate_when_fresh_population_changes_during_copy(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / "PREPARED.json").write_text("{}")
    scoped = run / "reporting/reinjection"
    scoped.mkdir(parents=True)
    source = scoped / "observations.parquet"
    source.write_bytes(b"original")
    complete = {"outputs": {"reinjection_observations": refresh._identity(source)}, "inputs": {"search_reports": {}}}
    (scoped / "COMPLETE.json").write_text(json.dumps(complete))
    history = tmp_path / "history"
    for name in (
        "results/assessment/COMPLETE.json",
        "results/assessment/observations.parquet",
        "results/assessment/recovery_support.parquet",
        "results/accepted/COMPLETE.json",
        "results/accepted/candidates.parquet",
        "preflight/COMPLETE.json",
    ):
        path = history / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("historical")

    def project(run_root, historical, private, observations):
        (private / "results/report").mkdir(parents=True)
        return {"status": "complete"}

    publish = refresh.files.publish_completed_directory

    def mutate_during_copy(private, destination):
        receipt = publish(private, destination)
        source.write_bytes(b"changed!")
        return receipt

    monkeypatch.setattr(refresh, "_source_report", lambda *_: (complete, source))
    monkeypatch.setattr(refresh, "_refresh_reinjection", project)
    monkeypatch.setattr(refresh.files, "publish_completed_directory", mutate_during_copy)
    output = run / "validation/reinjection"
    with pytest.raises(ValueError, match="changed"):
        refresh.refresh(run, history, output, "reinjection", tmp_path, None)
    assert not output.exists()
    assert source.read_bytes() == b"changed!"
