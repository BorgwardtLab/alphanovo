import gzip
from pathlib import Path

import pytest

from alphanovo.fasta import FastaIndex, PeptideQuery, parse_fasta, validate_fasta_format


def write_fasta(path: Path, entries: dict[str, str]) -> None:
    path.write_text("".join(f">{identifier}\n{sequence}\n" for identifier, sequence in entries.items()))


def test_exact_match_retains_repeated_occurrences() -> None:
    result = FastaIndex({"p2": "PEPTIDEXXPEPTIDE", "p1": "XXPEPTIDE"}).match([PeptideQuery("PEPTIDE")])[0]
    candidate = result.unique_candidate
    assert result.status == "matched"
    assert candidate is not None
    assert candidate.match_type == "exact"
    assert [(item.protein_id, item.start, item.end) for item in candidate.occurrences] == [
        ("p1", 2, 9),
        ("p2", 0, 7),
        ("p2", 9, 16),
    ]


def test_exact_precedes_il_and_il_preserves_distinct_references() -> None:
    index = FastaIndex({"p1": "PEPTIDE", "p2": "PEPTLDE"})
    exact = index.match([PeptideQuery("PEPTLDE")])[0]
    assert [candidate.reference for candidate in exact.candidates] == ["PEPTLDE"]

    ambiguous = FastaIndex({"p1": "PEPTIDE", "p2": "PEPTLDE"}).match(
        [PeptideQuery("PEPTLDE")],
    )[0]
    assert ambiguous.status == "matched"

    il_only = FastaIndex({"p1": "PEPTIDE", "p2": "PEPTLDE"}).match([PeptideQuery("PEPTLLDE")], mass_equiv=False)[0]
    assert il_only.status == "not_found"


def test_il_distinct_reference_ambiguity() -> None:
    result = FastaIndex({"p1": "PEPTIDE", "p2": "PEPTLDE"}).match(
        [PeptideQuery("PEPTLDE")], use_anchor_bags=False, mass_equiv=False
    )[0]
    assert result.status == "matched"  # exact precedence removes the competing I/L explanation
    result = FastaIndex({"p1": "PEPTIDE", "p2": "PEPTLDE"}).match(
        [PeptideQuery("PEPTJDE")], use_anchor_bags=False, mass_equiv=False
    )[0]
    assert result.status == "not_found"


def test_il_ambiguity_without_exact_reference() -> None:
    result = FastaIndex({"p1": "PEPTIDE", "p2": "PEPTLDE"}).match(
        [PeptideQuery("PEPTLDE".replace("L", "I"))], use_anchor_bags=False, mass_equiv=False
    )[0]
    assert result.status == "matched"  # PEPTIDE is exact
    result = FastaIndex({"p1": "ALLA", "p2": "ALIA"}).match(
        [PeptideQuery("AILA")], use_anchor_bags=False, mass_equiv=False
    )[0]
    assert result.status == "ambiguous"
    assert [candidate.reference for candidate in result.candidates] == ["ALIA", "ALLA"]


def test_length_changing_mass_equivalent_position_map() -> None:
    result = FastaIndex({"protein": "XXAGGCDYY"}).match([PeptideQuery("ANCD")])[0]
    candidate = result.unique_candidate
    assert candidate is not None
    assert candidate.reference == "AGGCD"
    assert candidate.position_map == (0, None, 3, 4)
    assert candidate.transformations[0].predicted_residues == "N"
    assert candidate.transformations[0].reference_residues == "GG"


def test_double_cam_variant_has_multiple_transformations() -> None:
    result = FastaIndex({"protein": "ACGDCGE"}).match(
        [PeptideQuery("ACDCE", modified_sequence="A[Carbamidomethyl@C]D[Carbamidomethyl@C]E")]
    )[0]
    candidate = result.unique_candidate
    assert candidate is not None
    assert candidate.reference == "ACGDCGE"
    assert candidate.position_map == (0, None, 3, None, 6)
    assert len(candidate.transformations) == 2


def test_anchor_bag_returns_raw_span_and_conservative_map() -> None:
    result = FastaIndex({"protein": "XXABCDFEGHYY"}).match(
        [PeptideQuery("ABCDEFGH", anchor_pattern="ABCD[EF]GH")], mass_equiv=False
    )[0]
    candidate = result.unique_candidate
    assert candidate is not None
    assert candidate.match_type == "anchor_bag"
    assert candidate.reference == "ABCDFEGH"
    assert candidate.position_map == (0, 1, 2, 3, None, None, 6, 7)
    assert (candidate.occurrences[0].start, candidate.occurrences[0].end) == (2, 10)


def test_unsearchable_anchor_bag_is_not_mass_transformed() -> None:
    result = FastaIndex({"protein": "AGGCD"}).match([PeptideQuery("ANCD", anchor_pattern="[ANCD]")])[0]
    assert result.status == "unsearchable"
    assert result.candidates == ()


def test_batch_order_is_deterministic() -> None:
    queries = [PeptideQuery("SECOND"), PeptideQuery("FIRST"), PeptideQuery("MISSING")]
    results = FastaIndex({"z": "FIRSTSECOND", "a": "SECONDFIRST"}).match(queries, mass_equiv=False)
    assert [result.query for result in results] == queries
    assert [occurrence.protein_id for occurrence in results[0].candidates[0].occurrences] == ["a", "z"]


def test_gzip_loading_and_validation(tmp_path: Path) -> None:
    path = tmp_path / "proteome.fasta.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(">p1 description\nPEPTIDE\n")
    assert validate_fasta_format(path)[0]
    assert parse_fasta(path) == {"p1": "PEPTIDE"}
    assert FastaIndex.from_path(path).proteins == {"p1": "PEPTIDE"}


def test_invalid_fasta_fails_at_index_construction(tmp_path: Path) -> None:
    path = tmp_path / "invalid.fasta"
    path.write_text("PEPTIDE\n")
    with pytest.raises(ValueError, match="validation failed"):
        FastaIndex.from_path(path)
