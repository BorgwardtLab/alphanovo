"""Tests for the streaming anchor-bag matcher.

The streaming matcher must return results identical to the in-memory
:func:`anchor_bag_search` when uncapped, since production runs it over protein
catalogs too large to hold in RAM.
"""

import gzip

import pytest
from pyprojroot import here

from alphanovo.utils.anchor_bag_matcher import (
    anchor_bag_search,
    anchor_bag_search_streaming,
)
from alphanovo.utils.fasta_mapping import iter_fasta

TOY_FASTA = here() / "tests/test_data/toy_proteome.fasta"

PATTERNS = [
    "PEPTIDE",  # plain anchor -> GAMMA
    "ACDEF",  # plain anchor -> ALPHA
    "AC[DE]FG",  # anchor + bag + anchor -> ALPHA (ACDEFG)
    "PEPT[ID]EK",  # anchor + bag + anchor -> GAMMA
    "NOTFOUND",  # absent
    "R[AG]ELK",  # absent
]


@pytest.fixture
def toy_fasta_dict() -> dict[str, str]:
    return dict(iter_fasta(TOY_FASTA))


def test_iter_fasta_matches_records(toy_fasta_dict: dict[str, str]) -> None:
    assert toy_fasta_dict == {
        "TOY_PROT_ALPHA": "ACDEFGHIKLM",
        "TOY_PROT_BETA": "MNPACDILTTT",
        "TOY_PROT_GAMMA": "QQQPEPTIDEK",
    }


def test_iter_fasta_reads_gzip(tmp_path, toy_fasta_dict: dict[str, str]) -> None:
    gz_path = tmp_path / "toy.fasta.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
        for prot_id, seq in toy_fasta_dict.items():
            handle.write(f">{prot_id}\n{seq}\n")
    assert dict(iter_fasta(gz_path)) == toy_fasta_dict


@pytest.mark.parametrize("expand", [False, True])
def test_streaming_matches_in_memory(toy_fasta_dict: dict[str, str], *, expand: bool) -> None:
    not_found_mem, p2prot_mem, _ = anchor_bag_search(PATTERNS, toy_fasta_dict, expand_mass_equivalents=expand)
    result = anchor_bag_search_streaming(PATTERNS, [(TOY_FASTA, "toy")], expand_mass_equivalents=expand)
    assert result.not_found == not_found_mem
    assert result.pattern_to_proteins == p2prot_mem
    for pattern, count in result.pattern_to_count.items():
        assert count == len(result.pattern_to_proteins[pattern])


def test_streaming_tracks_sources() -> None:
    result = anchor_bag_search_streaming(
        ["ACDEF", "PEPTIDE"],
        [(TOY_FASTA, "microbial"), (TOY_FASTA, "human")],
    )
    assert result.pattern_to_sources["ACDEF"] == {"microbial", "human"}
    assert result.pattern_to_count["ACDEF"] == 2  # same protein seen in both sources


def test_streaming_caps_retained_proteins() -> None:
    result = anchor_bag_search_streaming(
        ["ACDEF"],
        [(TOY_FASTA, "a"), (TOY_FASTA, "b"), (TOY_FASTA, "c")],
        max_proteins_per_pattern=1,
    )
    assert len(result.pattern_to_proteins["ACDEF"]) == 1  # capped sample
    assert result.pattern_to_count["ACDEF"] == 3  # count stays exact
