from dataclasses import FrozenInstanceError
from inspect import Parameter, signature
from pathlib import Path
from typing import cast

import pytest

from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.peptide_mapping import (
    PeptideQuery,
    ReferenceAccessMode,
    match_peptides,
)


@pytest.fixture
def evidence_fasta() -> dict[str, str]:
    return {
        "exact": "XXPEPTIDEXX",
        "bag": "XXABCDGFENHIJXX",
        "mass": "XXABCDGGEFGHIJXX",
        "cam": "XXPEPCGIDEXX",
    }


@pytest.fixture(scope="session")
def toy_fasta_path() -> Path:
    return Path(__file__).parents[1] / "test_data" / "toy_proteome.fasta"


@pytest.fixture(scope="session")
def toy_fasta_sequences(toy_fasta_path: Path) -> dict[str, str]:
    return parse_fasta(toy_fasta_path)


def test_query_is_frozen_and_validates_identity_fields() -> None:
    query = PeptideQuery("query", "PEPTIDE", modified_spellings=("PEPTIDE", "PEPTIDE"))
    assert query.modified_spellings == ("PEPTIDE",)
    with pytest.raises(FrozenInstanceError):
        query.sequence = "OTHER"
    with pytest.raises(ValueError, match="query_id"):
        PeptideQuery(" ", "PEPTIDE")
    with pytest.raises(ValueError, match="sequence"):
        PeptideQuery("query", " ")


def test_exact_only_evidence(evidence_fasta: dict[str, str]) -> None:
    result = match_peptides(
        [PeptideQuery("exact-query", "PEPTIDE")],
        mode=ReferenceAccessMode.IN_MEMORY,
        fasta=evidence_fasta,
    )["exact-query"]

    assert result.exact_protein_ids == frozenset({"exact"})
    assert result.bag_protein_ids == frozenset()
    assert result.mass_equivalent_protein_ids == frozenset()
    assert result.matched_mass_equivalent_variants == frozenset()
    assert result.mapped


def test_bag_only_evidence(evidence_fasta: dict[str, str]) -> None:
    result = match_peptides(
        [PeptideQuery("bag-query", "NOTINREFERENCE", "ABCD[NEFG]HIJ")],
        mode=ReferenceAccessMode.IN_MEMORY,
        fasta=evidence_fasta,
    )["bag-query"]

    assert result.exact_protein_ids == frozenset()
    assert result.bag_protein_ids == frozenset({"bag"})
    assert result.mass_equivalent_protein_ids == frozenset()
    assert result.bag_searchable
    assert result.mapped


def test_mass_only_evidence(evidence_fasta: dict[str, str]) -> None:
    result = match_peptides(
        [PeptideQuery("mass-query", "ABCDNEFGHIJ")],
        mode=ReferenceAccessMode.IN_MEMORY,
        fasta=evidence_fasta,
    )["mass-query"]

    assert result.exact_protein_ids == frozenset()
    assert result.bag_protein_ids == frozenset()
    assert result.mass_equivalent_protein_ids == frozenset({"mass"})
    assert result.matched_mass_equivalent_variants == frozenset({"ABCDGGEFGHIJ"})
    assert result.mapped


def test_bag_and_mass_evidence_overlap_without_route_precedence(evidence_fasta: dict[str, str]) -> None:
    result = match_peptides(
        [PeptideQuery("overlap", "ABCDNEFGHIJ", "ABCD[NEFG]HIJ")],
        mode=ReferenceAccessMode.IN_MEMORY,
        fasta=evidence_fasta,
    )["overlap"]

    assert result.bag_protein_ids == frozenset({"bag"})
    assert result.mass_equivalent_protein_ids == frozenset({"mass"})
    assert result.matched_mass_equivalent_variants == frozenset({"ABCDGGEFGHIJ"})
    assert result.mapped


def test_shared_peptide_and_pattern_fan_out_to_every_query(evidence_fasta: dict[str, str]) -> None:
    results = match_peptides(
        [
            PeptideQuery("first", "PEPTIDE", "ABCD[NEFG]HIJ"),
            PeptideQuery("second", "PEPTIDE", "ABCD[NEFG]HIJ"),
        ],
        mode=ReferenceAccessMode.IN_MEMORY,
        fasta=evidence_fasta,
    )

    assert results["first"].exact_protein_ids == frozenset({"exact"})
    assert results["second"].exact_protein_ids == frozenset({"exact"})
    assert results["first"].bag_protein_ids == frozenset({"bag"})
    assert results["second"].bag_protein_ids == frozenset({"bag"})


def test_unsearchable_bag_is_reported_without_evidence(evidence_fasta: dict[str, str]) -> None:
    result = match_peptides(
        [PeptideQuery("unsearchable", "ABSENT", "PE[IPT]DE")],
        mode=ReferenceAccessMode.IN_MEMORY,
        fasta=evidence_fasta,
    )["unsearchable"]

    assert not result.bag_searchable
    assert result.bag_protein_ids == frozenset()
    assert not result.mapped


def test_modified_carbamidomethyl_variant_records_spelling(evidence_fasta: dict[str, str]) -> None:
    result = match_peptides(
        [PeptideQuery("cam-query", "PEPCIDE", modified_spellings=("PEP[Carbamidomethyl@C]IDE",))],
        mode=ReferenceAccessMode.IN_MEMORY,
        fasta=evidence_fasta,
    )["cam-query"]

    assert result.mass_equivalent_protein_ids == frozenset({"cam"})
    assert result.matched_mass_equivalent_variants == frozenset({"PEPCGIDE"})


def test_duplicate_query_ids_and_invalid_bags_are_rejected(evidence_fasta: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="duplicate query_id"):
        match_peptides(
            [PeptideQuery("same", "PEPTIDE"), PeptideQuery("same", "OTHER")],
            mode=ReferenceAccessMode.IN_MEMORY,
            fasta=evidence_fasta,
        )
    with pytest.raises(ValueError, match="invalid ambiguity bag"):
        match_peptides(
            [PeptideQuery("bad-bag", "PEPTIDE", "PEP[TIDE")],
            mode=ReferenceAccessMode.IN_MEMORY,
            fasta=evidence_fasta,
        )


def test_mode_and_reference_shapes_are_explicit(evidence_fasta: dict[str, str], tmp_path: Path) -> None:
    query = PeptideQuery("query", "PEPTIDE")
    assert signature(match_peptides).parameters["mode"].default is Parameter.empty
    with pytest.raises(ValueError, match="requires a nonempty"):
        match_peptides([query], mode=ReferenceAccessMode.IN_MEMORY)
    with pytest.raises(ValueError, match="not fasta_shards"):
        match_peptides(
            [query],
            mode=ReferenceAccessMode.IN_MEMORY,
            fasta=evidence_fasta,
            fasta_shards=[(tmp_path / "missing.fasta", "shard")],
        )
    with pytest.raises(ValueError, match="not fasta"):
        match_peptides(
            [query],
            mode=ReferenceAccessMode.STREAMING,
            fasta=evidence_fasta,
        )
    with pytest.raises(ValueError, match="mode must be"):
        match_peptides([query], mode=cast("ReferenceAccessMode", "automatic"), fasta=evidence_fasta)


def test_output_cap_raises_instead_of_truncating() -> None:
    fasta = {"first": "PEPTIDE", "second": "XXPEPTIDEXX"}
    with pytest.raises(ValueError, match="would truncate exact evidence"):
        match_peptides(
            [PeptideQuery("query", "PEPTIDE")],
            mode=ReferenceAccessMode.IN_MEMORY,
            fasta=fasta,
            max_proteins_per_query=1,
        )


def test_in_memory_and_streaming_return_identical_toy_evidence(
    toy_fasta_path: Path,
    toy_fasta_sequences: dict[str, str],
) -> None:
    queries = [
        PeptideQuery("exact", "PEPTLDE"),
        PeptideQuery("bag", "ABSENT", "QQQPEP[TIDE]K"),
        PeptideQuery("unmapped", "NOTFOUND"),
    ]

    in_memory = match_peptides(
        queries,
        mode=ReferenceAccessMode.IN_MEMORY,
        fasta=toy_fasta_sequences,
    )
    streaming = match_peptides(
        queries,
        mode=ReferenceAccessMode.STREAMING,
        fasta_shards=[(toy_fasta_path, "toy")],
    )

    assert streaming == in_memory
    assert in_memory["exact"].exact_protein_ids == frozenset({"TOY_PROT_GAMMA"})
    assert in_memory["bag"].bag_protein_ids == frozenset({"TOY_PROT_GAMMA"})
