"""Completed search reuse must validate the native cache beneath its manifests."""

import os
from functools import partial
from pathlib import Path

import pytest

from experiments.metaproteomics_explorations import reinjection_all_discovery as all_discovery
from experiments.metaproteomics_explorations import reinjection_crossfit as crossfit
from scripts.dda_search import peptide_inputs


@pytest.fixture
def frozen_inputs(tmp_path, monkeypatch):
    root = tmp_path / "crossfit"
    basis = root / "reference.faa"
    basis.parent.mkdir()
    basis.write_bytes(b">reference\nPEPTIDER\n>rev_reference\nREDITPEPR\n")
    inputs = {
        "basis": crossfit.identity(basis),
        "settings": {"workflow": {"msfragger.misc.slice-db": "1"}},
        "folds": {"A": {"heldout": ["toy"]}},
        "runs": [{"run": "toy"}],
    }
    preflight = root / "preflight/COMPLETE.json"
    crossfit.record(preflight, inputs)
    runtime = root / "provenance/runtime.json"
    crossfit.record(runtime, {"java_home": str(root / "java")})
    runtime_identity = crossfit.identity(runtime)
    scientific_proof = root / "provenance/screen.json"
    crossfit.record(scientific_proof, {"status": "complete"})
    scientific_identity = crossfit.identity(scientific_proof)
    monkeypatch.setattr(crossfit, "frozen", lambda _: inputs)
    monkeypatch.setattr(crossfit, "validate_search_runtime", lambda _: runtime_identity)
    monkeypatch.setattr(all_discovery, "validate_search_runtime", lambda _: runtime_identity)
    monkeypatch.setattr(crossfit, "validate_screen_proof", lambda _: scientific_identity)
    monkeypatch.setattr(crossfit.search_space, "validate_search_construction", lambda *_: {})
    monkeypatch.setattr(all_discovery, "_logging", lambda _: None)
    return root, inputs, runtime_identity, scientific_identity


def _native_index(stage: Path, fasta: Path, monkeypatch) -> tuple[dict, list[str], Path]:
    stage.mkdir(parents=True)
    engine = stage / "engine.jar"
    engine.write_bytes(b"frozen native engine")
    engine_identity = peptide_inputs.file_identity(engine)
    monkeypatch.setattr(peptide_inputs, "ENGINE_SHA256", engine_identity["sha256"])
    adapter = stage / "adapter.jar"
    adapter.write_bytes(b"intact peptide adapter")
    adapter_identity = peptide_inputs.file_identity(adapter)
    database = stage / "database/matched_target_decoy.faa"
    database.parent.mkdir()
    database.write_bytes(fasta.read_bytes())
    database_identity = peptide_inputs.file_identity(database)
    parameters = stage / "fragger.params"
    parameters.write_text(f"database_name = {database}\ncalibrate_mass = 0\nnum_threads = 1\n")
    cache = database.with_suffix(".1.pepindex")
    cache.write_bytes(b"prepared intact peptide index")
    cache_identity = peptide_inputs.file_identity(cache)
    sidecar = Path(str(cache) + ".json")
    crossfit.record(
        sidecar,
        {
            "status": "complete",
            "policy": peptide_inputs.INDEX_POLICY,
            "native_readback_identical": True,
            "engine_index_reused": True,
            "engine": engine_identity,
            "producer": adapter_identity,
            "parameters": peptide_inputs.file_identity(parameters),
            "database": database_identity,
            "cache": cache_identity,
            "cache_after_search": cache_identity,
        },
    )
    aggregate = stage / "intact_index_proofs.json"
    crossfit.record(aggregate, {"adapter": adapter_identity, "proofs": [peptide_inputs.file_identity(sidecar)]})
    outputs = {
        "search_database": database_identity,
        "fragger_parameters": peptide_inputs.file_identity(parameters),
        "intact_index_proofs": peptide_inputs.file_identity(aggregate),
    }
    tools = stage / "tools"
    tools.mkdir()
    (tools / "MSFragger-4.1.jar").symlink_to(adapter)
    return outputs, ["fragpipe", "--config-tools-folder", str(tools)], cache


@pytest.fixture(params=["standard", "augmented", all_discovery.CONDITION])
def completed_search(request, tmp_path, monkeypatch, frozen_inputs):
    source_root, inputs, runtime, scientific_proof = frozen_inputs
    condition = request.param
    combined = condition == all_discovery.CONDITION
    root = tmp_path / "all_discovery" if combined else source_root
    stage = root / "searches/A" if combined else root / f"searches/A/{condition}"
    database_path = root / "database/COMPLETE.json" if combined else root / f"databases/A/{condition}/COMPLETE.json"
    preflight_identity = crossfit.identity(source_root / "preflight/COMPLETE.json")
    fasta = database_path.parent / "matched_target_decoy.faa"
    fasta.parent.mkdir(parents=True)
    fasta.write_bytes(Path(inputs["basis"]["path"]).read_bytes())
    database = {
        "binding": {"preflight": preflight_identity, "fold": "A", "arm": condition, "validation": scientific_proof},
        "outputs": {"fasta": inputs["basis"], "decoys": crossfit.identity(fasta)},
    }
    crossfit.record(database_path, database)
    outputs, command, cache = _native_index(stage, fasta, monkeypatch)
    binding = {
        "database": crossfit.identity(database_path),
        "fold": "A",
        "runtime": runtime,
        "intact_adapter_source": crossfit.identity(peptide_inputs.ADAPTER_SOURCE),
    }
    if combined:
        monkeypatch.setattr(all_discovery.candidates, "validate_database", lambda *_: database)
        crossfit.record(root / "provenance/PLAN.json", all_discovery._plan(root, source_root))
        binding.update(
            source_preflight=preflight_identity,
            condition=condition,
            heldout_runs=inputs["folds"]["A"]["heldout"],
            settings=inputs["settings"],
            producer=crossfit.identity(Path(all_discovery.__file__)),
        )
        invoke = partial(all_discovery.search, root=root, source_root=source_root, fold="A")
    else:
        binding.update(
            preflight=preflight_identity,
            arm=condition,
            producer=crossfit.identity(Path(crossfit.__file__)),
        )
        invoke = partial(crossfit.search, root=root, fold="A", arm=condition)
    crossfit.record(
        stage / "COMPLETE.json",
        {
            "status": "complete",
            "binding": binding,
            "settings": inputs["settings"],
            "heldout_runs": inputs["folds"]["A"]["heldout"],
            "outputs": outputs,
            "command": command,
        },
    )
    return invoke, stage, cache


def test_completed_search_validates_nested_cache_before_reuse(completed_search):
    invoke, stage, cache = completed_search
    originals = {path: peptide_inputs.file_identity(path) for path in stage.rglob("*") if path.is_file()}
    assert invoke() is None
    assert {path: peptide_inputs.file_identity(path) for path in originals} == originals

    original_stat = cache.stat()
    changed = bytearray(cache.read_bytes())
    changed[0] ^= 1
    cache.write_bytes(changed)
    os.utime(cache, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    assert cache.stat().st_size == original_stat.st_size
    assert cache.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert peptide_inputs.file_identity(cache)["sha256"] != originals[cache]["sha256"]

    with pytest.raises(ValueError, match="intact index cache identity changed"):
        invoke()
    unchanged = {path: identity for path, identity in originals.items() if path != cache}
    assert {path: peptide_inputs.file_identity(path) for path in unchanged} == unchanged
