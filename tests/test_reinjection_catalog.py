"""Catalog publication and readers preserve actual terminal occurrence context."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from shutil import copy2

import pytest

from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_catalog as catalog
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations import uhgp_clustering_spectra as uhgp


@pytest.fixture
def source_binding(tmp_path, native_digest):
    fasta = tmp_path / "reference.fasta"
    # ACMMPEPTIDEK has both clipped initiator-M and nonterminal occurrences.
    fasta.write_text(
        ">terminal\nMACMMPEPTIDEK\n>internal\nPEPTIDERACMMPEPTIDEK\n"
        ">duplicate\nMACMMPEPTIDEK\n>nonterminal\nPEPTIDERACPEPTIDEK\n"
        ">high_fixed_mass\n" + "C" * 45 + "\n"
    )
    source = tmp_path / "source.sqlite"
    settings = replace(screen.ScreenSettings(), min_length=3, min_mass=200.0)
    metadata = screen.build_reference_index([fasta], source, settings, native_digest=native_digest(settings))
    part = {
        "index": dda._file_identity(source),
        "metadata": metadata,
        "physical_state": catalog._portable(screen._index_file_state(source)),
    }
    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(part))
    return source, binding, part


def _built(tmp_path, source_binding):
    source, binding, part = source_binding
    destination, report = tmp_path / "catalog.sqlite", tmp_path / "catalog.json"
    payload = catalog.build_catalog(binding, destination, report)
    part = part | catalog.validate_catalog(source, report)
    return source, destination, report, part, payload


@pytest.fixture
def uhgp_catalog_root(tmp_path, source_binding, monkeypatch):
    source, destination, report, part, _ = _built(tmp_path, source_binding)
    stage = tmp_path / "spectra"
    (stage / "native_index").mkdir(parents=True)
    (stage / "catalog").mkdir()
    (stage / "native_index/000.sqlite").symlink_to(source)
    (stage / "catalog/000.json").symlink_to(report)
    metadata = part["metadata"]
    settings = screen.ScreenSettings(**metadata["settings"])
    reference = dda._file_identity(Path(metadata["inputs"][0]["path"]))
    (stage / "PARTITION.json").write_text(
        json.dumps(
            {
                "complete": True,
                "settings": metadata["settings"],
                "reference": reference,
                "shards": 1,
                "proteins": metadata["proteins"],
                "parts": [{"path": reference["path"], "proteins": metadata["proteins"]}],
            }
        )
    )
    (stage / "native_index/000.json").write_text(
        json.dumps(
            {
                "complete": True,
                "coverage": metadata,
                "reference_definition": uhgp.reference_definition(settings),
            }
        )
    )
    monkeypatch.setattr(uhgp, "inputs_and_settings", lambda root: ({"references": {"baseline": reference}}, settings))
    original_state = screen._index_file_state

    def another_client(path):
        state = original_state(path)
        return (state[0] + 1, *state[1:])

    monkeypatch.setattr(screen, "_index_file_state", another_client)
    return tmp_path, source, destination


@pytest.mark.parametrize("replacement", [None, "source", "catalog"])
def test_complete_uhgp_reference_survives_client_change_not_file_replacement(uhgp_catalog_root, replacement):
    root, source, destination = uhgp_catalog_root
    descriptor = root / "spectra/catalog_reference.json"
    if replacement is not None:
        path = source if replacement == "source" else destination
        other = path.with_suffix(".replacement")
        copy2(path, other)
        other.replace(path)
        with pytest.raises(ValueError):
            uhgp.catalog_reference(root)
        assert not descriptor.exists()
        return
    uhgp.catalog_reference(root)
    part = json.loads(descriptor.read_text())["partitions"][0]
    with catalog.open_catalog(part) as db:
        rows = list(catalog.catalog_rows(db, [(0.0, 10000.0)]))
    contexts = {(row[2], bool(row[3])) for row in rows}
    assert {("ACMMPEPTIDEK", True), ("ACPEPTIDEK", False), ("C" * 45, True)} <= contexts


def test_exact_source_masses_and_any_occurrence_terminal_context(tmp_path, source_binding):
    source, destination, _report, part, payload = _built(tmp_path, source_binding)
    with closing(sqlite3.connect(source)) as db:
        expected = list(
            db.execute(
                "SELECT p.base_mass,p.id,p.sequence,max(o.protein_nterm) "
                "FROM peptides p JOIN occurrences o ON p.id=o.peptide_id "
                "GROUP BY p.id ORDER BY p.base_mass,p.id"
            )
        )
        mixed = db.execute(
            "SELECT p.id FROM peptides p JOIN occurrences o ON p.id=o.peptide_id "
            "WHERE p.sequence='ACMMPEPTIDEK' GROUP BY p.id "
            "HAVING min(o.protein_nterm)=0 AND max(o.protein_nterm)=1"
        ).fetchone()[0]
    identities = {}
    with catalog.open_catalog(part, identities=identities) as db:
        actual = list(catalog.catalog_rows(db, [(-float("inf"), float("inf"))], batch_size=2))
        for row in expected:
            assert row in list(catalog.catalog_rows(db, [(row[0], row[0])]))
        with pytest.raises(sqlite3.OperationalError):
            db.execute("DELETE FROM peptides")
    assert actual == expected
    assert next(row[3] for row in actual if row[1] == mixed) == 1
    assert any(row[3] == 0 for row in actual)
    assert next(row[0] for row in actual if row[2] == "C" * 45) > part["metadata"]["settings"]["max_mass"]
    assert identities[destination.resolve()] == screen._index_file_state(destination)
    assert dda._file_identity(source) == source_binding[2]["index"]
    assert payload["coverage"]["peptides"] == len(expected)


@pytest.mark.parametrize("change", ["report_coverage", "database_completion", "layout", "definitions", "incomplete"])
def test_rebound_report_cannot_hide_incompatible_actual_database(tmp_path, source_binding, change):
    source, destination, report, _, payload = _built(tmp_path, source_binding)
    if change == "report_coverage":
        payload["coverage"]["peptides"] += 1
    elif change == "definitions":
        payload["coverage"]["scientific_definitions"]["water_mass"] += 1
    elif change == "incomplete":
        payload["status"] = "building"
    else:
        with closing(sqlite3.connect(destination)) as db:
            if change == "database_completion":
                db.execute("DELETE FROM metadata")
            else:
                db.execute("ALTER TABLE peptides RENAME TO old_peptides")
                db.execute("CREATE TABLE peptides AS SELECT * FROM old_peptides")
            db.commit()
        payload["output"] = dda._file_identity(destination)
        payload["output_physical_state"] = list(screen._index_file_state(destination))
    report.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        catalog.validate_catalog(source, report)


def test_changed_source_during_publication_removes_completed_outputs(tmp_path, source_binding, monkeypatch):
    source, binding, _ = source_binding
    destination, report = tmp_path / "failed.sqlite", tmp_path / "failed.json"
    publish = catalog._publish_report

    def mutate_source(path, payload):
        publish(path, payload)
        with source.open("ab") as handle:
            handle.write(b"changed")

    monkeypatch.setattr(catalog, "_publish_report", mutate_source)
    with pytest.raises(ValueError, match="changed while open"):
        catalog.build_catalog(binding, destination, report)
    assert not destination.exists()
    assert not report.exists()


def test_portable_device_guard_and_context_exit_mutation(tmp_path, source_binding):
    source, destination, report, part, payload = _built(tmp_path, source_binding)
    # Device IDs are mount-local; the other four identity fields remain binding.
    payload["output_physical_state"][0] += 1
    report.write_text(json.dumps(payload))
    part.update(catalog.validate_catalog(source, report))
    with (
        pytest.raises(ValueError, match="changed while open"),
        catalog.open_catalog(part),
        destination.open("ab") as handle,
    ):
        handle.write(b"changed")
    with pytest.raises(ValueError, match="physical identity changed"):
        catalog.validate_catalog(source, report)


def test_legacy_source_without_native_domain_cannot_publish(tmp_path, source_binding):
    source, binding, part = source_binding
    part["metadata"].pop("native_digest")
    with closing(sqlite3.connect(source)) as db:
        db.execute("UPDATE metadata SET value=? WHERE key='completion'", (json.dumps(part["metadata"]),))
        db.commit()
    part["index"] = dda._file_identity(source)
    part["physical_state"] = catalog._portable(screen._index_file_state(source))
    binding.write_text(json.dumps(part))
    destination, report = tmp_path / "legacy.sqlite", tmp_path / "legacy.json"
    with pytest.raises(ValueError, match="complete actual native digestion"):
        catalog.build_catalog(binding, destination, report)
    assert not destination.exists()
    assert not report.exists()
