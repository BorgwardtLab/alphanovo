from kaleidoscope.translate import iter_orfs, translate_frame


def test_translate_frame0():
    assert translate_frame("ATGGCCTGA", 0) == "MA*"


def test_translate_frame_offset():
    assert translate_frame("AATGGCC", 1) == "MA"


def test_unknown_codon_is_X():
    assert translate_frame("ATGNNNGCC", 0) == "MXA"


def test_vertebrate_mitochondrial_codon_overrides():
    assert translate_frame("ATATGAAGAAGG", 0, mitochondrial=True) == "MW**"


def test_iter_orfs_splits_on_stop():
    orfs = list(iter_orfs("MAA*MK*GG", min_len=2))
    assert orfs == [(0, "MAA"), (4, "MK"), (7, "GG")]


def test_iter_orfs_splits_on_unknown_codons():
    assert list(iter_orfs("MAAXMK", min_len=2)) == [(0, "MAA"), (4, "MK")]


def test_iter_orfs_respects_min_len():
    assert list(iter_orfs("M*KK*A", min_len=2)) == [(2, "KK")]
