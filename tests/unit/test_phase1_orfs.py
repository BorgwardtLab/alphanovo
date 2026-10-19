"""Peptide-to-ORF matching against the GENCODE phase-1 catalogue."""

import pytest

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dark_immunopeptidome import phase1_orfs


@pytest.fixture
def catalogue(tmp_path):
    fasta = tmp_path / "orfs.faa"
    fasta.write_text(
        ">c1riboseqorf1:GENE1:ENST1 orf_biotype=uORF peptide_support=hla_tier1b annotation_decision=peptidein\n"
        "MKKAPEPTIDEGGKLLR*\n"
        ">c2riboseqorf2:GENE2:ENST2 orf_biotype=dORF peptide_support=none\n"
        "MSNAGGQFSTVR\n"
        ">c3riboseqorf3:GENE3:ENST3 orf_biotype=dORF peptide_support=none\n"
        "MSNAGGQFSTVRXXX\n"
    )
    return phase1_orfs.orf_table(fasta)


@pytest.fixture
def canonical():
    return phase1_orfs.SubstringIndex([normalize_peptide_sequence("MSNAGGQFSTVR")])


def test_orf_table_normalises_and_reads_tiers(catalogue):
    assert catalogue.sequence.tolist()[0] == "MKKAPEPTIDEGGKIIR"
    assert catalogue.peptide_support.tolist() == ["hla_tier1b", "none", "none"]
    assert catalogue.annotation_decision.tolist() == ["peptidein", "", ""]


def test_match_peptides_exact_and_mass_equivalent(catalogue, canonical):
    # GG and N share a residue mass, so the second peptide reaches ORF 1 in one substitution.
    hits = phase1_orfs.match_peptides({"APEPTIDEGGKII", "APEPTIDENKII"}, catalogue, canonical)
    by_peptide = hits.set_index("peptide")
    assert by_peptide.loc["APEPTIDEGGKII", "substitutions"] == 0
    assert by_peptide.loc["APEPTIDEGGKII", "orf"] == "c1riboseqorf1"
    assert by_peptide.loc["APEPTIDENKII", "orf_spelling"] == "APEPTIDEGGKII"
    assert by_peptide.loc["APEPTIDENKII", "substitutions"] == 1


def test_match_peptides_skips_canonical_peptides(catalogue, canonical):
    hits = phase1_orfs.match_peptides({"NAGGQFSTVR", "SNAGGQFST"}, catalogue, canonical)
    assert hits.empty


def test_recovery_by_tier_counts_orfs_and_peptides(catalogue, canonical):
    hits = phase1_orfs.match_peptides({"APEPTIDEGGKII", "KAPEPTIDEGGK"}, catalogue, canonical)
    recovery = phase1_orfs.recovery_by_tier(hits, catalogue)
    assert recovery.index.tolist() == list(phase1_orfs.TIER_ORDER)
    assert recovery.loc["hla_tier1b", ["catalogue", "orfs", "peptides"]].tolist() == [1, 1, 2]
    assert recovery.loc["hla_tier1b", "fraction"] == pytest.approx(1.0)
    assert recovery.loc["none", ["catalogue", "orfs", "peptides"]].tolist() == [2, 0, 0]


def test_orf_table_rejects_unknown_tier(tmp_path):
    fasta = tmp_path / "orfs.faa"
    fasta.write_text(">c1:G:T orf_biotype=uORF peptide_support=mystery\nMKK\n")
    with pytest.raises(ValueError, match="mystery"):
        phase1_orfs.orf_table(fasta)


def test_substring_index_finds_all_containing_sequences():
    index = phase1_orfs.SubstringIndex(["AAAPEPTIDEAAA", "PEPTIDE", "NOTHING"], k=4)
    assert "PEPTIDE" in index
    assert "PEP" in index
    assert "PEPTIDES" not in index
    assert index.containing("PEPTIDE") == [0, 1]
