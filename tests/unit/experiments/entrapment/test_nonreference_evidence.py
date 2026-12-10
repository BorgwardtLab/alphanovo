import pandas as pd
import pytest

from experiments.entrapment.nonreference_evidence import (
    ACETYL,
    FOUND_ELSEWHERE,
    OTHER_SOURCE_NEIGHBOUR,
    OXIDATION,
    REFERENCE_NEIGHBOUR,
    UNEXPLAINED,
    SameMassIndex,
    coarse_class,
    fragment_share,
    reference_forms,
    same_mass_counts,
    swissprot_matches,
    tryptic_peptides,
)


def test_tryptic_peptides_allow_one_missed_cleavage_and_met_excision():
    peptides = tryptic_peptides("MAAAAAAKCCCCCCCRDDDDDDDKEEEEEEE")
    assert ("MAAAAAAK", True) in peptides
    assert ("AAAAAAK", True) in peptides
    assert ("AAAAAAKCCCCCCCR", True) in peptides
    assert ("CCCCCCCRDDDDDDDK", False) in peptides
    assert ("EEEEEEE", False) in peptides
    assert not any(peptide.startswith("AAAAAAKCCCCCCCRD") for peptide, _ in peptides)


def test_reference_forms_add_oxidation_and_protein_n_terminal_acetyl():
    forms = reference_forms(["MAAAAAAKCCMCCCCR"])
    assert ("AAAAAAK", ((0, ACETYL),)) in forms
    assert ("MAAAAAAK", ((0, OXIDATION),)) in forms
    assert ("CCMCCCCR", ((2, OXIDATION),)) in forms
    assert ("CCMCCCCR", ((0, ACETYL),)) not in forms


@pytest.mark.parametrize(
    ("peptide", "other", "expected"),
    [
        # Swapping two adjacent residues changes one b and one y ion of nine each.
        ("AGIEVIYCASR", "AGIEVIYCSAR", 18 / 20),
        # N and GG have the same mass; only the ion between the two G differs, and only in the longer peptide.
        ("PEPTIDENK", "PEPTIDEGGK", 1.0),
        ("PEPTIDEGGK", "PEPTIDENK", 16 / 18),
        # Only the y1 ion (K) is shared.
        ("AAAAAAAAK", "WWWWWWWWK", 1 / 16),
    ],
)
def test_fragment_share(peptide, other, expected):
    assert fragment_share((peptide, ()), (other, ())) == pytest.approx(expected)


def test_same_mass_index_ignores_the_peptide_itself_and_other_masses():
    index = SameMassIndex(reference_forms(["AGIEVIYCSARAGIEVIYCASRWWWWWWWK"]))
    share, form, considered = index.best("AGIEVIYCASR")
    assert (share, form, considered) == (pytest.approx(0.9), "AGIEVIYCSAR", 1)
    assert index.best("WWWWWWWK") == (0.0, "", 0)


def test_swissprot_matches_normalize_isoleucine_and_leucine(tmp_path):
    fasta = tmp_path / "sprot.fasta"
    fasta.write_text(
        ">sp|P1|A_ECOLI Protein OS=Escherichia coli OX=562 GN=a\nMKLLPEPTLDEK\nAAA\n>sp|P2|B_YEAST Protein OS=Yeast OX=4932\nGGGG\n"
    )
    matches = swissprot_matches(["IIPEPTIDEKAAA", "WWWWWWWWW"], fasta)
    assert matches.to_dict("records") == [
        {"peptide": "IIPEPTIDEKAAA", "n_organisms": 1, "organisms": "Escherichia coli", "accessions": "sp|P1|A_ECOLI"}
    ]


def test_coarse_class_uses_swissprot_only_without_a_neighbour():
    assert coarse_class("other_species_exact", swissprot_exact=False) == FOUND_ELSEWHERE
    assert coarse_class("no_neighbour", swissprot_exact=True) == FOUND_ELSEWHERE
    assert coarse_class("no_neighbour", swissprot_exact=False) == UNEXPLAINED
    assert coarse_class("target_one_edit_amino_acid", swissprot_exact=True) == REFERENCE_NEIGHBOUR
    assert coarse_class("other_source_one_edit", swissprot_exact=True) == OTHER_SOURCE_NEIGHBOUR


def test_same_mass_counts_fall_back_to_the_target_reference_without_an_extra_proteome():
    table = pd.DataFrame(
        {
            "species": ["A", "A", "B"],
            "fragment_share": [0.9, 0.2, 0.6],
            "control_fragment_share": [0.0, 0.7, 0.0],
            "fragment_share_with_extra": [None, None, 0.95],
            "control_fragment_share_with_extra": [None, None, 0.0],
        }
    )
    counts = same_mass_counts(table, "B").set_index(["reference", "cutoff", "species"])
    assert counts.loc[("target", 0.7, "all")].tolist() == [3, 1, 1]
    assert counts.loc[("target_and_extra_where_given", 0.7, "all")].tolist() == [3, 2, 1]
    assert counts.loc[("target_and_extra_where_given", 0.7, "all_but_B")].tolist() == [2, 1, 1]
