"""Intact peptide inventories and search caches must preserve their ownership."""

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_search_space as inputs
from scripts.dda_search import peptide_inputs as adapter


@pytest.fixture
def native_inventory(tmp_path):
    sequence = "MPEPTIDEK"
    protein = "a|alphanovo_A_1|alphanovo_A_1"
    candidates = pd.DataFrame([{"candidate_id": "candidate", "protein_id": protein, "sequence": sequence}])
    form = {
        "sequence": sequence,
        "acetyl": False,
        "oxidation_sites": [],
        "neutral_mass": 1000.0,
        "occurrences": [
            {"protein_id": owner, "start0": 2, "end0": 2 + len(sequence), "protein_nterm": False}
            for owner in (protein, "rev_" + protein)
        ],
    }
    path = tmp_path / "native.jsonl"
    path.write_text(json.dumps(form) + "\n")
    return path, candidates, form


def test_native_products_are_whole_parents_with_bound_modifications(native_inventory):
    path, candidates, _ = native_inventory
    rows, counts = inputs._native_products(path, candidates)
    assert len(rows) == 1
    row = rows[0]
    assert row["sequence"] == row["parent_sequence"] == candidates.iloc[0].sequence
    assert (row["parent_start0"], row["parent_end0"]) == (0, len(row["sequence"]))
    assert row["full_length"]
    assert not row["protein_nterm"]
    assert json.loads(row["native_oxidation_sites"]) == [[]]
    assert counts["target_form_occurrences"] == counts["decoy_form_occurrences"] == 1


@pytest.mark.parametrize("decoy", [False, True])
@pytest.mark.parametrize("corruption", ["shorter", "clipped_m", "protein_nterm"])
def test_native_products_cannot_admit_shorter_targets_or_decoys(native_inventory, decoy, corruption):
    path, candidates, form = native_inventory
    owner = form["occurrences"][int(decoy)]
    form["occurrences"] = [owner]
    if corruption == "shorter":
        form["sequence"] = form["sequence"][:-1]
        for occurrence in form["occurrences"]:
            occurrence["end0"] -= 1
    elif corruption == "clipped_m":
        form["sequence"] = form["sequence"][1:]
        for occurrence in form["occurrences"]:
            occurrence["start0"] += 1
    else:
        owner["protein_nterm"] = True
    path.write_text(json.dumps(form) + "\n")
    with pytest.raises(ValueError, match="intact"):
        inputs._native_products(path, candidates)


def test_search_database_is_one_immutable_copy_with_private_index_path(tmp_path):
    source = tmp_path / "targets.faa"
    source.write_text(">reference\nPEPTIDER\n")
    identity = dda._file_identity(source)
    destination = tmp_path / "search/database/targets.faa"
    linked = adapter.link_search_database(identity, destination)
    assert destination.stat().st_ino == source.stat().st_ino
    assert dda._file_identity(source) == identity
    assert linked == dda._file_identity(destination)
    cache = destination.with_suffix(".pepindex")
    cache.write_bytes(b"search-local index")
    assert not source.with_suffix(".pepindex").exists()


@pytest.fixture
def index_proof(tmp_path, monkeypatch):
    stage = tmp_path / "search"
    stage.mkdir()
    paths = {}
    for name in ("engine", "producer", "parameters", "database", "cache"):
        path = stage / ("target.faa.1.pepindex" if name == "cache" else name)
        path.write_bytes(name.encode())
        paths[name] = dda._file_identity(path)
    parameters = Path(paths["parameters"]["path"])
    parameters.write_text(f"database_name = {paths['database']['path']}\nnum_threads = 1\ncalibrate_mass = 0\n")
    paths["parameters"] = dda._file_identity(parameters)
    monkeypatch.setattr(adapter, "ENGINE_SHA256", paths["engine"]["sha256"])
    proof = paths | {
        "status": "complete",
        "engine_index_reused": True,
        "policy": adapter.INDEX_POLICY,
        "native_readback_identical": True,
        "cache_after_search": paths["cache"],
    }
    marker = Path(paths["cache"]["path"] + ".json")
    marker.write_text(json.dumps(proof))
    expected = {"adapter": paths["producer"], "parameters": parameters, "database": paths["database"], "parts": 1}
    return stage, marker, proof, expected


def test_index_proofs_require_successful_unchanged_cache_readback(index_proof):
    stage, marker, _, expected = index_proof
    assert adapter.collect_index_proofs(stage, **expected) == [dda._file_identity(marker)]
    Path(stage / "target.faa.1.pepindex").write_bytes(b"regenerated tryptic cache")
    with pytest.raises(ValueError, match="identity changed"):
        adapter.collect_index_proofs(stage, **expected)


def test_unverified_extra_index_cannot_complete_search(index_proof):
    stage, _, _, expected = index_proof
    (stage / "target.faa.2.pepindex").write_bytes(b"fallback cache")
    with pytest.raises(ValueError, match="unverified"):
        adapter.collect_index_proofs(stage, **expected)


def test_prepared_but_unused_index_cannot_complete_search(index_proof):
    stage, marker, proof, expected = index_proof
    proof["status"] = "prepared"
    proof["engine_index_reused"] = False
    marker.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="did not reuse"):
        adapter.collect_index_proofs(stage, **expected)


@pytest.mark.parametrize("corruption", ["policy", "readback", "after_search", "adapter"])
def test_index_proof_is_bound_to_the_launched_adapter_and_native_readback(index_proof, corruption):
    stage, marker, proof, expected = index_proof
    if corruption == "policy":
        proof["policy"] = "digest_all_inputs"
    elif corruption == "readback":
        proof["native_readback_identical"] = False
    elif corruption == "after_search":
        proof["cache_after_search"] = proof["cache"] | {"sha256": "other-index"}
    else:
        other = stage / "different-adapter.jar"
        other.write_bytes(b"another executable")
        proof["producer"] = dda._file_identity(other)
    marker.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match=r"readback|different engine or adapter"):
        adapter.collect_index_proofs(stage, **expected)


def test_index_proof_cannot_substitute_foreign_search_parameters(index_proof):
    stage, marker, proof, expected = index_proof
    other = stage / "other.params"
    other.write_text(f"database_name = {proof['database']['path']}\nnum_threads = 1\ncalibrate_mass = 1\n")
    proof["parameters"] = dda._file_identity(other)
    marker.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="changed the executed native search parameters"):
        adapter.collect_index_proofs(stage, **expected)


def test_missing_database_shards_cannot_be_reported_as_a_complete_search(index_proof):
    stage, _, _, expected = index_proof
    with pytest.raises(ValueError, match="unexpected whole-database index"):
        adapter.collect_index_proofs(stage, **(expected | {"parts": 2}))


@pytest.fixture
def split_index_proofs(index_proof):
    stage, marker, base, expected = index_proof
    marker.unlink()
    Path(base["cache"]["path"]).unlink()
    chunks = [b">reference\nMPEPTIDER\n", b">rev_reference\nMREDITPEPR\n"]
    database = Path(expected["database"]["path"])
    database.write_bytes(b"".join(chunks))
    expected = expected | {"database": adapter.file_identity(database), "parts": len(chunks)}
    markers = []
    for part, chunk in enumerate(chunks):
        archive = stage / "intact_indices" / f"part-{part}"
        archive.mkdir(parents=True)
        original = stage / "split_peptide_index_tempdir" / str(part)
        shard = archive / database.name
        shard.write_bytes(chunk)
        parameters = archive / expected["parameters"].name
        parameters.write_text(f"database_name = {database.name}\nnum_threads = 1\ncalibrate_mass = 0\n")
        cache = archive / "database.1.pepindex"
        cache.write_bytes(f"native shard {part}".encode())
        proof = base | {"archive_method": "verified_hard_links"}
        for name, path in (("database", shard), ("parameters", parameters), ("cache", cache)):
            proof[name] = adapter.file_identity(path)
            proof[f"source_{name}"] = proof[name] | {"path": str(original / path.name)}
        proof["cache_after_search"] = proof["cache"]
        marker = Path(str(cache) + ".json")
        marker.write_text(json.dumps(proof))
        markers.append(marker)
    return stage, markers, expected


def test_archived_shards_cover_the_exact_complete_search_input(split_index_proofs):
    stage, markers, expected = split_index_proofs
    assert adapter.collect_index_proofs(stage, **expected) == [adapter.file_identity(path) for path in markers]
    assert not (stage / "split_peptide_index_tempdir").exists()


def test_missing_archived_shard_prevents_search_completion(split_index_proofs):
    stage, markers, expected = split_index_proofs
    proof = json.loads(markers[-1].read_text())
    Path(proof["cache"]["path"]).unlink()
    markers[-1].unlink()
    with pytest.raises(ValueError, match="every expected database shard"):
        adapter.collect_index_proofs(stage, **expected)


def test_complete_but_foreign_shard_bytes_cannot_substitute_for_the_batch(split_index_proofs):
    stage, markers, expected = split_index_proofs
    marker = markers[-1]
    proof = json.loads(marker.read_text())
    database = Path(proof["database"]["path"])
    database.write_bytes(database.read_bytes().replace(b"M", b"A"))
    proof["database"] = adapter.file_identity(database)
    proof["source_database"] = proof["database"] | {"path": proof["source_database"]["path"]}
    marker.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="shards differ from the executed target/decoy database"):
        adapter.collect_index_proofs(stage, **expected)


def test_reuse_requires_the_actual_launched_adapter(index_proof):
    stage, marker, proof, expected = index_proof
    manifest = {"adapter": expected["adapter"], "proofs": [adapter.file_identity(marker)]}
    (stage / "intact_index_proofs.json").write_text(json.dumps(manifest))
    tools = stage / "tools"
    tools.mkdir()
    selected = tools / "MSFragger-4.1.jar"
    selected.symlink_to(expected["adapter"]["path"])
    command = ["fragpipe", "--config-tools-folder", str(tools)]
    adapter.validate_index_proof_manifest(
        stage, command, expected["parameters"], expected["database"], expected["parts"]
    )
    selected.unlink()
    selected.symlink_to(stage / "another-adapter.jar")
    with pytest.raises(ValueError, match="different launched adapter"):
        adapter.validate_index_proof_manifest(
            stage, command, expected["parameters"], expected["database"], expected["parts"]
        )
    Path(proof["cache"]["path"]).write_bytes(b"regenerated index")
    selected.unlink()
    selected.symlink_to(expected["adapter"]["path"])
    with pytest.raises(ValueError, match="identity changed"):
        adapter.validate_index_proof_manifest(
            stage, command, expected["parameters"], expected["database"], expected["parts"]
        )
