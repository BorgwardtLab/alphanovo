from alphanovo.proteogenomics.decoy import reverse_sequence


def test_reverse_sequence():
    assert reverse_sequence("ATGGCC") == "CCGGTA"


def test_reverse_preserves_composition():
    s = "ATGGCCTTTAAA"
    r = reverse_sequence(s)
    assert sorted(r) == sorted(s)
    assert r != s
