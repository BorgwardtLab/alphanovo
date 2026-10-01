"""Safety regressions for explicit generated-artifact relocation."""

import hashlib
import json
import os
import shutil
import sqlite3
from pathlib import Path

import pytest

from experiments.metaproteomics_explorations import artifact_relocation as relocation


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def _identity(path: Path) -> dict:
    result = relocation.file_identity(path)
    return {"path": str(path), **{key: result[key] for key in relocation.IDENTITY_KEYS}}


def _environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    repo = tmp_path / "repo"
    shared = tmp_path / "shared"
    provenance = shared / "provenance/storage_migration_20260927"
    (repo / "outputs/run").mkdir(parents=True)
    provenance.mkdir(parents=True)
    monkeypatch.setattr(relocation, "SHARED_ROOT", shared)
    monkeypatch.setattr(relocation, "OUTPUT_ROOT", shared / "outputs")
    monkeypatch.setattr(relocation, "LOG_ROOT", shared / "logs")
    monkeypatch.setattr(relocation, "CACHE_ROOT", shared / "cache")
    monkeypatch.setattr(relocation, "TMP_ROOT", shared / "tmp")
    monkeypatch.setattr(relocation, "FIGURE_SUMMARY", shared / "summary")
    monkeypatch.setattr(relocation, "PROVENANCE", provenance)
    source = repo / "producer.py"
    source.write_text("producer = 1\n")
    saved = provenance / "source_before/producer.py"
    saved.parent.mkdir(parents=True)
    shutil.copy2(source, saved)
    snapshot = {str(source): {**_identity(saved), "path": str(saved)}}
    _write_json(provenance / "SOURCE_SNAPSHOT.json", snapshot)
    return repo, shared, provenance / "artifacts"


def _prepare(repo: Path, shared: Path, state: Path) -> None:
    plan = {
        "version": 1,
        "repo_root": str(repo),
        "repo_aliases": [],
        "writers_stopped": True,
        "mappings": [{"source": "outputs", "destination": str(shared / "outputs")}],
        "historical": [],
    }
    relocation.inventory_artifacts(plan, state)
    shutil.copytree(repo / "outputs", shared / "outputs", symlinks=True, dirs_exist_ok=True)
    relocation.verify_copies(state)


def test_nested_identity_changes_propagate_in_dependency_order(tmp_path, monkeypatch):
    repo, shared, state = _environment(tmp_path, monkeypatch)
    payload = repo / "outputs/run/payload.bin"
    payload.write_bytes(b"payload")
    child = repo / "outputs/run/CHILD.json"
    command = ["runner", str(payload)]
    _write_json(child, {"schema": "child/v1", "payload": _identity(payload), "command": command})
    parent = repo / "outputs/run/PARENT.json"
    _write_json(parent, {"schema": "parent/v1", "child": _identity(child)})
    _prepare(repo, shared, state)

    report = relocation.rebind_artifacts(state, apply=True)
    relocated_child = shared / "outputs/run/CHILD.json"
    relocated_parent = json.loads((shared / "outputs/run/PARENT.json").read_text())

    assert report["rebound_files"] == 2
    assert relocated_parent["child"] == _identity(relocated_child)
    relocated_child_document = json.loads(relocated_child.read_text())
    assert relocated_child_document["payload"]["path"] == str(shared / "outputs/run/payload.bin")
    assert relocated_child_document["command"] == command
    assert relocated_child_document["storage_relocation"]["execution_paths"][str(payload)] == _identity(
        shared / "outputs/run/payload.bin"
    )
    original_manifest = relocated_child_document["storage_relocation"]["original_manifest"]
    assert relocation.file_identity(Path(original_manifest["path"]))["sha256"] == original_manifest["sha256"]


def test_stale_identity_is_reported_without_blessing(tmp_path, monkeypatch):
    repo, shared, state = _environment(tmp_path, monkeypatch)
    payload = repo / "outputs/run/payload.bin"
    payload.write_bytes(b"current")
    manifest = repo / "outputs/run/MANIFEST.json"
    stale = _identity(payload)
    stale["sha256"] = hashlib.sha256(b"old").hexdigest()
    _write_json(manifest, {"schema": "manifest/v1", "payload": stale})
    _prepare(repo, shared, state)

    report = relocation.rebind_artifacts(state)
    rewritten = json.loads((state / "staged/outputs/run/MANIFEST.json").read_text())

    assert any(issue["code"] == "stale-identity" and not issue["blocking"] for issue in report["issues"])
    assert rewritten["payload"]["sha256"] == stale["sha256"]
    assert rewritten["payload"]["sha256"] != relocation.file_identity(shared / "outputs/run/payload.bin")["sha256"]


def test_sqlite_evidence_path_and_parent_identity_are_rebound(tmp_path, monkeypatch):
    repo, shared, state = _environment(tmp_path, monkeypatch)
    evidence = repo / "outputs/run/evidence.parquet"
    evidence.write_bytes(b"evidence")
    database = repo / "outputs/run/mapping.sqlite"
    db = sqlite3.connect(database)
    db.execute("CREATE TABLE evidence_files(path TEXT, sha256 TEXT, size INTEGER, mtime_ns INTEGER)")
    identity = _identity(evidence)
    db.execute(
        "INSERT INTO evidence_files VALUES(?,?,?,?)",
        tuple(identity[key] for key in ("path", "sha256", "size", "mtime_ns")),
    )
    db.commit()
    db.close()
    manifest = repo / "outputs/run/PREPARATION.json"
    _write_json(manifest, {"schema": "preparation/v1", "database": _identity(database)})
    _prepare(repo, shared, state)

    relocation.rebind_artifacts(state, apply=True)
    relocated_db = shared / "outputs/run/mapping.sqlite"
    db = sqlite3.connect(relocated_db)
    try:
        row = db.execute("SELECT path,sha256,size,mtime_ns FROM evidence_files").fetchone()
    finally:
        db.close()
    preparation = json.loads((shared / "outputs/run/PREPARATION.json").read_text())

    relocated_evidence = _identity(shared / "outputs/run/evidence.parquet")
    assert row == tuple(relocated_evidence[key] for key in ("path", "sha256", "size", "mtime_ns"))
    assert preparation["database"] == _identity(relocated_db)


def test_external_reference_and_symlink_target_remain_untouched(tmp_path, monkeypatch):
    repo, shared, state = _environment(tmp_path, monkeypatch)
    external = tmp_path / "reference.fasta"
    external.write_bytes(b">external\nPEPTIDE\n")
    link = repo / "outputs/run/reference.fasta"
    os.symlink(external, link)
    manifest = repo / "outputs/run/INPUTS.json"
    _write_json(manifest, {"schema": "inputs/v1", "external": _identity(external), "link": str(link)})
    original = external.read_bytes()
    _prepare(repo, shared, state)

    relocation.rebind_artifacts(state, apply=True)
    rewritten = json.loads((shared / "outputs/run/INPUTS.json").read_text())
    relocated_link = shared / "outputs/run/reference.fasta"

    assert rewritten["external"]["path"] == str(external)
    assert rewritten["link"] == str(relocated_link)
    assert relocated_link.is_symlink()
    assert relocated_link.resolve() == external
    assert external.read_bytes() == original


def test_changed_source_refuses_final_deletion(tmp_path, monkeypatch):
    repo, shared, state = _environment(tmp_path, monkeypatch)
    payload = repo / "outputs/run/payload.bin"
    payload.write_bytes(b"original")
    _prepare(repo, shared, state)
    relocation.rebind_artifacts(state, apply=True)
    payload.write_bytes(b"changed")

    with pytest.raises(relocation.RelocationError, match="Changed source"):
        relocation.finalize_artifacts(state, delete_originals=True)

    assert payload.read_bytes() == b"changed"
    assert (shared / "outputs/run/payload.bin").read_bytes() == b"original"
