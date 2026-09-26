"""Regressions for accepted-PSM ingestion before spectrum annotation."""

import csv
import hashlib
from collections.abc import Iterator
from pathlib import Path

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
