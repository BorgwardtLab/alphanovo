import os
import signal
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest
from pyprojroot import here

from alphanovo.utils.fasta_mapping import (
    matched_peptides,
    parse_fasta,
    peptide_search,
    scan_protein_slices,
    validate_fasta_format,
)
from alphanovo.utils.peptides import normalize_peptide_sequence


def write_fasta(path: Path, entries: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for ident, sequence in entries.items():
            handle.write(f">{ident}\n{sequence}\n")


@pytest.fixture(scope="session")
def toy_fasta_path() -> Path:
    return here() / "tests" / "test_data" / "toy_proteome.fasta"


@pytest.fixture(scope="session")
def toy_fasta_sequences() -> dict[str, str]:
    return {
        "TOY_PROT_ALPHA": "ACDEFGHIKLM",
        "TOY_PROT_BETA": "MNPACDILTTT",
        "TOY_PROT_GAMMA": "QQQPEPTIDEK",
    }


def test_parse_fasta_reads_sequences(tmp_path: Path, test_peptide_acde) -> None:
    fasta_path = tmp_path / "proteome.fasta"
    write_fasta(fasta_path, {"P1": test_peptide_acde, "P2": "ILIL"})

    parsed = parse_fasta(fasta_path)
    assert parsed == {"P1": test_peptide_acde, "P2": "ILIL"}


def test_peptide_search_basic_matching(tmp_path: Path, test_peptide_acd) -> None:
    fasta_path = tmp_path / "proteome.fasta"
    write_fasta(fasta_path, {"P1": "ACDEFGHIK"})
    fasta = parse_fasta(fasta_path)

    peptides = [test_peptide_acd, "FGH", "XYZ"]
    not_found, pep_to_prot, prot_to_pep = peptide_search(peptides, fasta)

    assert not_found == {"XYZ"}
    assert pep_to_prot == {test_peptide_acd: {"P1"}, "FGH": {"P1"}}
    assert prot_to_pep == {"P1": {test_peptide_acd, "FGH"}}


def test_peptide_search_with_normalizer_collapse(tmp_path: Path, test_peptide_acdil) -> None:
    fasta_path = tmp_path / "proteome.fasta"
    write_fasta(fasta_path, {"P1": test_peptide_acdil})
    fasta = parse_fasta(fasta_path)

    peptides = [test_peptide_acdil, "ACDII"]

    def collapse_il(seq: str) -> str:
        return seq.replace("L", "I")

    not_found, pep_to_prot, prot_to_pep = peptide_search(peptides, fasta, normalizer=collapse_il)

    assert not_found == set()
    assert pep_to_prot[test_peptide_acdil] == {"P1"}
    assert pep_to_prot["ACDII"] == {"P1"}
    assert prot_to_pep == {"P1": {test_peptide_acdil, "ACDII"}}


def test_peptide_search_rejects_non_string_input(tmp_path: Path, test_peptide_acde) -> None:
    fasta_path = tmp_path / "proteome.fasta"
    write_fasta(fasta_path, {"P1": test_peptide_acde})
    fasta = parse_fasta(fasta_path)

    with pytest.raises(TypeError):
        peptide_search([test_peptide_acde, None], fasta)


def test_parse_fasta_reads_packaged_fixture(toy_fasta_path: Path, toy_fasta_sequences: dict[str, str]) -> None:
    parsed = parse_fasta(toy_fasta_path)
    assert parsed == toy_fasta_sequences


def test_peptide_search_with_packaged_fixture(toy_fasta_path: Path) -> None:
    fasta = parse_fasta(toy_fasta_path)
    peptides = ["ACDIL", "PEPTIDE", "GHIK", "XYZ"]
    not_found, pep_to_prot, prot_to_pep = peptide_search(peptides, fasta)

    assert not_found == {"XYZ"}
    assert pep_to_prot["ACDIL"] == {"TOY_PROT_BETA"}
    assert pep_to_prot["PEPTIDE"] == {"TOY_PROT_GAMMA"}
    assert pep_to_prot["GHIK"] == {"TOY_PROT_ALPHA"}
    assert prot_to_pep["TOY_PROT_BETA"] == {"ACDIL"}
    assert prot_to_pep["TOY_PROT_GAMMA"] == {"PEPTIDE"}
    assert prot_to_pep["TOY_PROT_ALPHA"] == {"GHIK"}


class TestValidateFastaFormat:
    """Tests for validate_fasta_format function."""

    def test_valid_single_sequence(self, tmp_path: Path) -> None:
        fasta_path = tmp_path / "valid.fasta"
        fasta_path.write_text(">P1\nACDEF\n", encoding="utf-8")

        is_valid, msg = validate_fasta_format(fasta_path)
        assert is_valid is True
        assert "1 sequence" in msg

    def test_valid_multiple_sequences(self, tmp_path: Path) -> None:
        fasta_path = tmp_path / "valid.fasta"
        fasta_path.write_text(">P1\nACDEF\n>P2\nGHIKL\n>P3\nMNPQR\n", encoding="utf-8")

        is_valid, msg = validate_fasta_format(fasta_path)
        assert is_valid is True
        assert "3 sequence" in msg

    def test_valid_with_blank_lines(self, tmp_path: Path) -> None:
        fasta_path = tmp_path / "valid.fasta"
        fasta_path.write_text("\n\n>P1\n\nACDEF\n\n", encoding="utf-8")

        is_valid, _msg = validate_fasta_format(fasta_path)
        assert is_valid is True

    def test_invalid_empty_file(self, tmp_path: Path) -> None:
        fasta_path = tmp_path / "empty.fasta"
        fasta_path.write_text("", encoding="utf-8")

        is_valid, msg = validate_fasta_format(fasta_path)
        assert is_valid is False
        assert "empty" in msg.lower()

    def test_invalid_whitespace_only(self, tmp_path: Path) -> None:
        fasta_path = tmp_path / "whitespace.fasta"
        fasta_path.write_text("   \n\n   \n", encoding="utf-8")

        is_valid, msg = validate_fasta_format(fasta_path)
        assert is_valid is False
        assert "empty" in msg.lower()

    def test_invalid_no_header(self, tmp_path: Path) -> None:
        fasta_path = tmp_path / "no_header.fasta"
        fasta_path.write_text("ACDEFGHIK\n", encoding="utf-8")

        is_valid, msg = validate_fasta_format(fasta_path)
        assert is_valid is False
        assert "must start with '>'" in msg

    def test_invalid_header_only(self, tmp_path: Path) -> None:
        fasta_path = tmp_path / "header_only.fasta"
        fasta_path.write_text(">P1\n", encoding="utf-8")

        is_valid, _msg = validate_fasta_format(fasta_path)
        assert is_valid is False

    def test_invalid_consecutive_headers(self, tmp_path: Path) -> None:
        fasta_path = tmp_path / "consecutive.fasta"
        fasta_path.write_text(">P1\n>P2\nACDEF\n", encoding="utf-8")

        is_valid, msg = validate_fasta_format(fasta_path)
        assert is_valid is False
        assert "no sequence" in msg.lower()


@pytest.mark.parametrize("workers", [1, 3])
def test_matched_peptides_agrees_with_peptide_search(toy_fasta_sequences, workers) -> None:
    peptides = ["ACD", "PEPTLDE", "TTT", "MNP", "XYZ", "QQQQ", "ILT", "LIT"]
    not_found, _, _ = peptide_search(peptides, toy_fasta_sequences, normalizer=normalize_peptide_sequence)
    matched = matched_peptides(peptides, toy_fasta_sequences, normalize_peptide_sequence, workers)
    assert matched == set(peptides) - not_found


def _kill_worker(proteins: list) -> int:
    if "KILLED" in proteins:
        os.kill(os.getpid(), signal.SIGKILL)
    return len(proteins)


def test_scan_fails_when_a_worker_is_killed() -> None:
    with pytest.raises(BrokenProcessPool):
        scan_protein_slices(_kill_worker, ["ACDE"] * 8 + ["KILLED"] + ["ACDE"] * 8, workers=2)
