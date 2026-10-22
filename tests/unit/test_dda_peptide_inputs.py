"""Prepare whole AlphaNovo targets and decoys while preserving references."""

from pathlib import Path

import pytest

from scripts.dda_search import peptide_inputs


@pytest.fixture
def unencoded_database(tmp_path: Path) -> tuple[Path, bytes]:
    reference = b">reference description\r\nMPEPTIDERK\r\nACDEFGHIK\r\n>rev_reference\nMKIHGFEDCAREDITPEP\n"
    source = tmp_path / "target_decoy.fasta"
    source.write_bytes(
        reference
        + b">a|alphanovo_1|alphanovo_1 samples=run\nMMPEPKR\nPEPTIDER\n"
        + b">rev_a|alphanovo_1|alphanovo_1\nMRDITPEPRKPEPMR\n"
        + b">a|entrap_1|entrap_1\nPEPKSAMR\n"
        + b">rev_a|entrap_1|entrap_1\nMASKPEPR\n"
    )
    return source, reference


def test_private_encoding_preserves_reference_bytes_and_whole_an_inputs(tmp_path: Path, unencoded_database):
    source, reference = unencoded_database
    before = source.read_bytes()
    destination = tmp_path / "search/database/target_decoy.fasta"

    result = peptide_inputs.prepare_database(source, destination)

    assert destination.read_bytes() == (
        reference
        + b">a|alphanovo_1|alphanovo_1 samples=run\nXKMMPEPKRPEPTIDER\n"
        + b">rev_a|alphanovo_1|alphanovo_1\nXKMRDITPEPRKPEPMR\n"
        + b">a|entrap_1|entrap_1\nXKPEPKSAMR\n"
        + b">rev_a|entrap_1|entrap_1\nXKMASKPEPR\n"
    )
    assert result == str((destination).resolve())
    assert source.read_bytes() == before
    assert not source.with_suffix(".pepindex").exists()


def test_reference_only_search_keeps_exact_target_and_decoy_components(tmp_path: Path, unencoded_database):
    source, reference = unencoded_database
    source.write_bytes(reference)
    destination = tmp_path / "reference-search/database/target_decoy.fasta"

    peptide_inputs.prepare_database(source, destination)

    assert destination.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("sequence", [b"XKMPEPTIDER", b"MPEPTIDER*", b"MPEPTIDEr", b""])
def test_peptide_input_rejects_encoded_or_invalid_sequences(tmp_path: Path, sequence: bytes):
    source = tmp_path / "invalid.fasta"
    source.write_bytes(b">a|alphanovo_1|alphanovo_1\n" + sequence + b"\n>rev_a|alphanovo_1|alphanovo_1\nMREDITPEPR\n")
    with pytest.raises(ValueError, match="unencoded, intact"):
        peptide_inputs.prepare_database(source, tmp_path / "search/database/target_decoy.fasta")


@pytest.mark.parametrize(
    "entries",
    [
        b">reference\nMPEPTIDER\n",
        b">reference\nMPEPTIDER\n>rev_reference\nMREDITPEPR\n>a|alphanovo_1|alphanovo_1\nMPEPTIDER\n",
        b"MPEPTIDER\n>rev_reference\nMREDITPEPR\n",
    ],
)
def test_search_input_requires_a_prepared_target_decoy_database(tmp_path: Path, entries: bytes):
    source = tmp_path / "incomplete.fasta"
    source.write_bytes(entries)
    with pytest.raises(ValueError, match=r"FASTA|upstream rev_ decoys"):
        peptide_inputs.prepare_database(source, tmp_path / "search/database/target_decoy.fasta")


def test_existing_search_database_is_never_overwritten(tmp_path: Path, unencoded_database):
    source, _ = unencoded_database
    destination = tmp_path / "search/database/target_decoy.fasta"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"previous search")
    with pytest.raises(FileExistsError):
        peptide_inputs.prepare_database(source, destination)
    assert destination.read_bytes() == b"previous search"
