from __future__ import annotations

import sys
from pathlib import Path

# ruff: noqa: E402
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import alphanovo

LOCAL_ALPHANOVO_PATH = PROJECT_ROOT / "alphanovo"
if str(LOCAL_ALPHANOVO_PATH) not in alphanovo.__path__:
    alphanovo.__path__.insert(0, str(LOCAL_ALPHANOVO_PATH))

sys.modules.pop("alphanovo.utils.collapse_substring_peptides", None)
sys.modules.pop("alphanovo.utils.fasta_mapping", None)

from alphanovo.utils.collapse_substring_peptides import collapse_peptides
from alphanovo.utils.fasta_mapping import parse_fasta, peptide_search


def write_fasta(path: Path, entries: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for ident, sequence in entries.items():
            handle.write(f">{ident}\n{sequence}\n")


@pytest.fixture(scope="session")
def toy_fasta_path() -> Path:
    return PROJECT_ROOT / "tests" / "test_data" / "toy_proteome.fasta"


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

    peptides = [test_peptide_acd, "FGH", "XYZ"]
    not_found, pep_to_prot, prot_to_pep = peptide_search(peptides, fasta_path)

    assert not_found == {"XYZ"}
    assert pep_to_prot == {test_peptide_acd: {"P1"}, "FGH": {"P1"}}
    assert prot_to_pep == {"P1": {test_peptide_acd, "FGH"}}


def test_peptide_search_with_normalizer_collapse(tmp_path: Path, test_peptide_acdil) -> None:
    fasta_path = tmp_path / "proteome.fasta"
    write_fasta(fasta_path, {"P1": test_peptide_acdil})

    peptides = [test_peptide_acdil, "ACDII"]

    def collapse_il(seq: str) -> str:
        return seq.replace("L", "I")

    not_found, pep_to_prot, prot_to_pep = peptide_search(peptides, fasta_path, normalizer=collapse_il)

    assert not_found == set()
    assert pep_to_prot[test_peptide_acdil] == {"P1"}
    assert pep_to_prot["ACDII"] == {"P1"}
    assert prot_to_pep == {"P1": {test_peptide_acdil, "ACDII"}}


def test_collapse_peptides_and_search_interplay(tmp_path: Path, test_peptide_with_k) -> None:
    fasta_path = tmp_path / "proteome.fasta"
    write_fasta(fasta_path, {"P1": test_peptide_with_k})

    raw_peptides = [test_peptide_with_k, "EPTID", "TIDEK"]
    collapsed = collapse_peptides(raw_peptides)

    assert collapsed == [test_peptide_with_k]

    not_found, pep_to_prot, prot_to_pep = peptide_search(collapsed, fasta_path)
    assert not_found == set()
    assert pep_to_prot == {test_peptide_with_k: {"P1"}}
    assert prot_to_pep == {"P1": {test_peptide_with_k}}


def test_peptide_search_rejects_non_string_input(tmp_path: Path, test_peptide_acde) -> None:
    fasta_path = tmp_path / "proteome.fasta"
    write_fasta(fasta_path, {"P1": test_peptide_acde})

    with pytest.raises(TypeError):
        peptide_search([test_peptide_acde, None], fasta_path)


def test_parse_fasta_reads_packaged_fixture(toy_fasta_path: Path, toy_fasta_sequences: dict[str, str]) -> None:
    parsed = parse_fasta(toy_fasta_path)
    assert parsed == toy_fasta_sequences


def test_peptide_search_with_packaged_fixture(toy_fasta_path: Path) -> None:
    peptides = ["ACDIL", "PEPTIDE", "GHIK", "XYZ"]
    not_found, pep_to_prot, prot_to_pep = peptide_search(peptides, toy_fasta_path)

    assert not_found == {"XYZ"}
    assert pep_to_prot["ACDIL"] == {"TOY_PROT_BETA"}
    assert pep_to_prot["PEPTIDE"] == {"TOY_PROT_GAMMA"}
    assert pep_to_prot["GHIK"] == {"TOY_PROT_ALPHA"}
    assert prot_to_pep["TOY_PROT_BETA"] == {"ACDIL"}
    assert prot_to_pep["TOY_PROT_GAMMA"] == {"PEPTIDE"}
    assert prot_to_pep["TOY_PROT_ALPHA"] == {"GHIK"}
