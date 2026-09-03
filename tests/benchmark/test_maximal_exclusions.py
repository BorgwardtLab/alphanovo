import hashlib
import json

import pytest

from experiments.benchmark import deleak_v2
from experiments.benchmark.build_maximal_exclusions import (
    MODANOVO_CSV,
    _bare,
    _collect_mgf_corpus,
    _merge_manifest,
    _record,
    peptides_from_mgf,
)


def _pin(monkeypatch, path):
    monkeypatch.setattr(deleak_v2, "CAPPED20_EXCLUSION_FILE", path[0])
    monkeypatch.setattr(deleak_v2, "MASSIVEKB_EXCLUSION_FILE", path[1])
    monkeypatch.setattr(deleak_v2, "CAPPED20_SHA256", hashlib.sha256(path[0].read_bytes()).hexdigest())
    monkeypatch.setattr(deleak_v2, "MASSIVEKB_SHA256", hashlib.sha256(path[1].read_bytes()).hexdigest(), raising=False)


def test_bare_strips_proforma_terminal_linker_and_mods():
    # ProForma N-terminal mod uses a "-" linker that survives modification removal.
    assert _bare("[+42.011]-M[+15.995]AR[+0.984]IIIER") == "MARIIIER"
    assert _bare("VVVIPYVS[+79.966]SR") == "VVVIPYVSSR"
    # I/L stay distinct; bare peptides pass through unchanged.
    assert _bare("PEPTLDE") != _bare("PEPTIDE")
    assert _bare("PEPTIDE") == "PEPTIDE"


def test_peptides_from_mgf_extracts_seq_labels(tmp_path):
    mgf = tmp_path / "s.mgf"
    mgf.write_text("BEGIN IONS\nSEQ=+42.011PEPTIDE\nEND IONS\nBEGIN IONS\nSEQ=AC[+57.02]DEK\nEND IONS\n")
    peptides, read, rejected = peptides_from_mgf(mgf)
    assert peptides == {"PEPTIDE", "ACDEK"}
    assert read == 2
    assert rejected == 0


def test_peptides_from_mgf_accumulates_streamed_lines_into_a_shared_target():
    target = {"ALREADYK"}
    peptides, read, rejected = peptides_from_mgf(["SEQ=PEPTIDE\n", "TITLE=x\n", "SEQ=PEP/TIDE\n"], target)
    assert peptides is target
    assert peptides == {"ALREADYK", "PEPTIDE"}
    assert read == 2
    assert rejected == 1


def test_collect_mgf_corpus_requires_and_combines_every_named_file(tmp_path):
    (tmp_path / "a.mgf").write_text("BEGIN IONS\nSEQ=PEPTIDE\nEND IONS\n")
    (tmp_path / "b.mgf").write_text("BEGIN IONS\nSEQ=AC[+57.02]DEK\nEND IONS\n")
    spec = {
        "directory": tmp_path,
        "files": ("a.mgf", "b.mgf"),
    }

    peptides, provenance = _collect_mgf_corpus(spec)

    assert peptides == {"PEPTIDE", "ACDEK"}
    assert provenance["files"] == ["a.mgf", "b.mgf"]
    assert provenance["seq_lines_read"] == 2
    assert provenance["seq_lines_rejected"] == 0

    spec["files"] = ("a.mgf", "missing.mgf")
    with pytest.raises(FileNotFoundError, match="required annotated training MGF is missing"):
        _collect_mgf_corpus(spec)


def test_record_rejects_an_empty_peptide_set(tmp_path):
    out_path = tmp_path / "modanovo.txt"

    with pytest.raises(ValueError, match="'modanovo' yielded no peptides"):
        _record("modanovo", MODANOVO_CSV, set(), {"repo": MODANOVO_CSV["repo"]}, out_path)

    assert not out_path.exists()


def test_merge_manifest_replaces_same_named_source(tmp_path):
    manifest = tmp_path / "manifest.json"
    _merge_manifest(manifest, [{"name": "a", "unique_peptides": 1}, {"name": "b", "unique_peptides": 2}])
    _merge_manifest(manifest, [{"name": "a", "unique_peptides": 9}, {"name": "c", "unique_peptides": 3}])
    entries = {e["name"]: e["unique_peptides"] for e in json.loads(manifest.read_text())}
    assert entries == {"a": 9, "b": 2, "c": 3}


def test_load_exclusion_union_generalizes_beyond_two_sources(tmp_path, monkeypatch):
    a = tmp_path / "capped20.txt"
    b = tmp_path / "massive.txt"
    a.write_text("PEPTIDE\n")
    b.write_text("MASSIVE\n")
    _pin(monkeypatch, [a, b])
    extra = tmp_path / "proteometools.txt"
    extra.write_text("EXTRAK\nAC[+57]DEK\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([{"name": "pt", "output": str(extra), "sha256": hashlib.sha256(extra.read_bytes()).hexdigest()}])
    )
    monkeypatch.setattr(deleak_v2, "MAXIMAL_MANIFEST_FILE", manifest)

    sources = deleak_v2.maximal_exclusion_sources()
    assert set(sources) == {
        deleak_v2._canonical_path(a),
        deleak_v2._canonical_path(b),
        deleak_v2._canonical_path(extra),
    }
    union = deleak_v2.load_maximal_exclusion_union(list(sources))
    assert union == {"PEPTIDE", "MASSIVE", "EXTRAK", "ACDEK"}


def test_maximal_exclusion_sources_filter_per_model_field(tmp_path, monkeypatch):
    capped = tmp_path / "capped20.txt"
    massive = tmp_path / "massive.txt"
    source_a = tmp_path / "model_a.txt"
    source_b = tmp_path / "model_b.txt"
    capped.write_text("CAPPED\n")
    massive.write_text("MASSIVE\n")
    source_a.write_text("MODELA\n")
    source_b.write_text("MODELB\n")
    _pin(monkeypatch, [capped, massive])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "name": "a",
                    "models": ["ModelA"],
                    "output": str(source_a),
                    "sha256": hashlib.sha256(source_a.read_bytes()).hexdigest(),
                },
                {
                    "name": "b",
                    "models": ["ModelB"],
                    "output": str(source_b),
                    "sha256": hashlib.sha256(source_b.read_bytes()).hexdigest(),
                },
            ]
        )
    )
    monkeypatch.setattr(deleak_v2, "MAXIMAL_MANIFEST_FILE", manifest)

    sources = deleak_v2.maximal_exclusion_sources(["ModelA"])

    assert deleak_v2._canonical_path(source_a) in sources
    assert deleak_v2._canonical_path(source_b) not in sources
    assert deleak_v2.load_maximal_exclusion_union(list(sources), model_names=["ModelA"]) == {
        "CAPPED",
        "MASSIVE",
        "MODELA",
    }


def test_load_maximal_rejects_tampered_source(tmp_path, monkeypatch):
    a = tmp_path / "capped20.txt"
    b = tmp_path / "massive.txt"
    a.write_text("PEPTIDE\n")
    b.write_text("MASSIVE\n")
    _pin(monkeypatch, [a, b])
    extra = tmp_path / "proteometools.txt"
    extra.write_text("EXTRAK\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"name": "pt", "output": str(extra), "sha256": "deadbeef"}]))
    monkeypatch.setattr(deleak_v2, "MAXIMAL_MANIFEST_FILE", manifest)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        deleak_v2.load_maximal_exclusion_union(list(deleak_v2.maximal_exclusion_sources()))


def test_maximal_exclusion_sources_requires_built_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(deleak_v2, "MAXIMAL_MANIFEST_FILE", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError, match="maximal exclusion manifest"):
        deleak_v2.maximal_exclusion_sources()
