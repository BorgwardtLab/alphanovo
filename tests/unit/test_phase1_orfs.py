"""Peptide-to-ORF matching against the GENCODE phase-1 catalogue."""

from functools import partial

import pytest

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dark_immunopeptidome import phase1_orfs

# The MPNST HLA ligands are measured without alkylation.
match_peptides = partial(phase1_orfs.match_peptides, carbamidomethyl_amines=False)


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
    return {"canonical": normalize_peptide_sequence("MSNAGGQFSTVR")}


def test_orf_table_normalises_and_reads_tiers(catalogue):
    assert catalogue.sequence.tolist()[0] == "MKKAPEPTIDEGGKIIR"
    assert catalogue.peptide_support.tolist() == ["hla_tier1b", "none", "none"]
    assert catalogue.annotation_decision.tolist() == ["peptidein", "", ""]


def test_match_peptides_exact_and_mass_equivalent(catalogue, canonical):
    # GG and N share a residue mass, so the second peptide reaches ORF 1 in one substitution.
    hits = match_peptides({"APEPTIDEGGKII", "APEPTIDENKII"}, catalogue, canonical, 2)
    by_peptide = hits.set_index("peptide")
    assert by_peptide.loc["APEPTIDEGGKII", "substitutions"] == 0
    assert by_peptide.loc["APEPTIDEGGKII", "orf"] == "c1riboseqorf1"
    assert by_peptide.loc["APEPTIDENKII", "orf_spelling"] == "APEPTIDEGGKII"
    assert by_peptide.loc["APEPTIDENKII", "substitutions"] == 1


@pytest.mark.parametrize("canonical_sequence", ["MSNAGGQFSTVR", "MSNAGGQFSTVRAPEPTIDENKII"])
def test_zero_substitutions_uses_only_exact_orf_and_canonical_matches(catalogue, canonical_sequence):
    hits = match_peptides(
        {"APEPTIDEGGKII", "APEPTIDENKII", "SNAGGQFSTVR"},
        catalogue,
        {"canonical": canonical_sequence},
        max_substitutions=0,
    )
    assert hits[["peptide", "orf_spelling", "substitutions", "orf"]].values.tolist() == [
        ["APEPTIDEGGKII", "APEPTIDEGGKII", 0, "c1riboseqorf1"]
    ]


def test_match_peptides_skips_canonical_peptides(catalogue, canonical):
    hits = match_peptides({"NAGGQFSTVR", "SNAGGQFST"}, catalogue, canonical, 2)
    assert hits.empty


def test_recovery_by_tier_counts_orfs_and_peptides(catalogue, canonical):
    hits = match_peptides({"APEPTIDEGGKII", "KAPEPTIDEGGK"}, catalogue, canonical, 2)
    recovery = phase1_orfs.recovery_by_tier(hits, catalogue)
    assert recovery.index.tolist() == list(phase1_orfs.TIER_ORDER)
    assert recovery.loc["hla_tier1b", ["catalogue", "orfs", "peptides"]].tolist() == [1, 1, 2]
    assert recovery.loc["hla_tier1b", "fraction"] == pytest.approx(1.0)
    assert recovery.loc["none", ["catalogue", "orfs", "peptides"]].tolist() == [2, 0, 0]


def test_two_substitutions_and_same_depth_canonical_precedence(catalogue):
    orfs = catalogue.iloc[[0]].assign(sequence="AGGGGKII")
    hits = match_peptides({"ANNKII"}, orfs, {}, 2)
    assert hits[["orf_spelling", "substitutions"]].values.tolist() == [["AGGGGKII", 2]]
    assert match_peptides({"ANNKII"}, orfs, {"canonical": "AGGGGKII"}, 2).empty
    assert match_peptides({"ANNKII"}, orfs, {}, max_substitutions=1).empty


@pytest.mark.parametrize(
    ("orf", "canonical"), [("DDPEPTIDE", "NNPEPTIDE"), ("NDPEPTIDE", "NNPEPTIDE"), ("NNPEPTIDE", "NDPEPTIDE")]
)
def test_canonical_precedence_across_all_depths(catalogue, orf, canonical):
    orfs = catalogue.iloc[[0]].assign(sequence="X" + orf + "X")
    assert match_peptides({"DDPEPTIDE"}, orfs, {"canonical": "X" + canonical + "X"}, 2).empty


def test_orf_selection_keeps_earliest_depth_then_sorted_spelling(catalogue):
    orfs = catalogue.iloc[:2].assign(sequence=["XNDPEPTIDEX", "XDNPEPTIDEX"])
    hits = match_peptides({"DDPEPTIDE"}, orfs, {}, 2)
    assert hits.orf_spelling.tolist() == ["DNPEPTIDE"]
    assert hits.substitutions.tolist() == [1]


@pytest.mark.parametrize("max_substitutions", [0, 2])
def test_orf_selection_retains_every_source_for_the_selected_spelling(catalogue, max_substitutions):
    hits = match_peptides({"SNAGGQFSTVR"}, catalogue, {}, max_substitutions=max_substitutions)
    assert hits.orf.tolist() == ["c2riboseqorf2", "c3riboseqorf3"]
    assert hits.substitutions.tolist() == [0, 0]
