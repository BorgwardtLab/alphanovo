"""Regressions for accepted-PSM ingestion before spectrum annotation."""

import csv
import hashlib
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from outputs import anchor_mapping_evidence as evidence


@pytest.fixture
def bounded_csv_reader() -> Iterator[None]:
    previous = csv.field_size_limit(131072)
    try:
        yield
    finally:
        csv.field_size_limit(previous)


def test_accepted_psm_survives_large_unused_protein_metadata(tmp_path: Path, bounded_csv_reader: None) -> None:
    row = dict.fromkeys(evidence.PSM_COLUMNS, "1")
    row.update(
        {
            "Spectrum": "run_a.1.1.2",
            "Spectrum File": "interact-run_a.pep.xml",
            "Peptide": "PEPTLDEK",
            "Peptide Length": "8",
            "Charge": "2",
            "Protein": "sp|P1|",
            "Assigned Modifications": "",
            "Mapped Proteins": "sp|P1|;" * 20000,
        }
    )
    path = tmp_path / "psm.tsv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row), delimiter="\t")
        writer.writeheader()
        writer.writerow(row)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    counts = {source: {"accepted": 0} for source in evidence.SOURCES}
    members = {source: set() for source in evidence.SOURCES}

    records = list(evidence.accepted_rows(path, "run_a", counts, members, digest))

    assert [(record["spectrum"], record["source"], record["norm"]) for record in records] == [
        ("run_a.1.1.2", "catalogue", "PEPTIDEK")
    ]
    assert members == {"catalogue": {"PEPTIDEK"}, "appended": set()}


def test_probability_threshold_is_inclusive_and_precedes_owner_deduplication(tmp_path: Path) -> None:
    base = dict.fromkeys(evidence.PSM_COLUMNS, "1")
    base.update(
        {
            "Spectrum": "run_a.1.1.2",
            "Spectrum File": "interact-run_a.pep.xml",
            "Peptide": "PEPTLDEK",
            "Peptide Length": "8",
            "Charge": "2",
            "Protein": "sp|P1|",
            "Assigned Modifications": "",
        }
    )
    rows = [
        {**base, "Probability": "0.989999"},
        {**base, "Probability": "0.99"},
        {**base, "Spectrum": "run_a.2.2.2", "Protein": "a|alphanovo_1", "Probability": "0.99"},
    ]
    path = tmp_path / "psm.tsv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(base), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    counts = {source: {"accepted": 0} for source in evidence.SOURCES}
    members = {source: set() for source in evidence.SOURCES}
    records = list(
        evidence.accepted_rows(
            path, "run_a", counts, members, hashlib.sha256(path.read_bytes()).hexdigest(), search_arm="uhgp90_standard"
        )
    )
    assert [(row["source"], row["spectrum"], row["search_arm"]) for row in records] == [
        ("catalogue", "run_a.1.1.2", "uhgp90_standard"),
        ("appended", "run_a.2.2.2", "uhgp90_standard"),
    ]
    assert counts == {"catalogue": {"accepted": 1}, "appended": {"accepted": 1}}
    assert members == {"catalogue": {"PEPTIDEK"}, "appended": {"PEPTIDEK"}}


@pytest.mark.parametrize("changed", ["producer", "scientific", "fragments", "probability"])
def test_annotation_publication_revalidates_sources_and_removes_uncommitted_data(tmp_path, monkeypatch, changed):
    sources = {}
    for name in ("producer", "scientific", "fragments", "probability"):
        path = tmp_path / f"{name}.txt"
        path.write_text(name)
        sources[name] = evidence.file_identity(path)
    directory = tmp_path / "output" / "evidence"
    directory.mkdir(parents=True)
    partial = tmp_path / "staged.parquet"
    partial.write_bytes(b"completed evidence bytes")
    job = {
        "sample": "run_a",
        "output": str(directory.parent),
        "max_psms": 0,
        "population": {},
        "acceptance": {},
        "batch_size": 1,
        "profile": {},
        "source_identities": {},
        "manifest": {},
        "selected_runs": ["run_a"],
        "cohort_runs": ["run_a"],
        "producer": sources["producer"],
        "dependencies": {
            "scientific_source_identities": {"scientific": sources["scientific"]},
            "fragment_configuration": sources["fragments"],
            "psm_probability_filter": sources["probability"],
        },
    }
    publish = evidence.relations._publish

    def mutate_after_copy(source, output, **kwargs):
        publish(source, output, **kwargs)
        Path(sources[changed]["path"]).write_text("source changed during publication")

    monkeypatch.setattr(evidence.relations, "_publish", mutate_after_copy)
    progress = SimpleNamespace(counts={}, coverage={}, timings={"elapsed_seconds": 0})
    with pytest.raises(ValueError, match="Source identity changed"):
        evidence._publish_run_evidence(job, partial, progress, 0)
    assert not (directory / "run_a.parquet").exists()
    assert not (directory / "run_a.json").exists()
