import pytest

from experiments.benchmark.audit_leakage import strip_mods


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("+42.011AAAAPAVTTYPPLEER", "AAAAPAVTTYPPLEER"),
        ("AAAAPAVTTYPPLEER", "AAAAPAVTTYPPLEER"),
        ("YVC+57.021GNYHVAK", "YVCGNYHVAK"),
        ("C[UniMod:4]GHTNNLRPK", "CGHTNNLRPK"),
        ("-17.027QGVLTPGR", "QGVLTPGR"),
        ("M(ox)SILGSR", "MSILGSR"),
    ],
)
def test_strip_mods_normalises_every_encoding_to_bare_residues(raw, expected):
    """The two MGF trees encode mods differently, so only bare residues compare.

    filtered_validation_mgf writes plain sequences while validation_mgf_unfiltered
    writes N-terminal and residue mass shifts inline; other tools emit UniMod or
    parenthesised names. All must reduce to the same peptide or a cross-tree
    peptide comparison silently reports near-zero overlap.
    """
    assert strip_mods(raw) == expected


def test_differently_encoded_forms_of_one_peptide_compare_equal():
    """The same peptide from either MGF tree must land in the same set bucket."""
    unfiltered_tree = "+42.011AAC+57.021DKM"
    filtered_tree = "AACDKM"

    assert strip_mods(unfiltered_tree) == strip_mods(filtered_tree)


def test_distinct_peptides_do_not_collapse_together():
    """Stripping mods must not erase real sequence differences."""
    assert strip_mods("+42.011AACDK") != strip_mods("+42.011AACDR")
