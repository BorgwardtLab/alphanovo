import pytest

from experiments.benchmark.rnova_fdr_stage1 import _select_fdr_cutoff


def test_select_fdr_cutoff_uses_largest_eligible_prefix():
    tagged = [(float(200 - index), 0) for index in range(100)]
    tagged.extend([(99.5, 1), (0.0, 1)])

    cutoff, retained, fdr = _select_fdr_cutoff(tagged)

    assert cutoff == 99.5
    assert retained == 101
    assert fdr == pytest.approx(1 / 101)


def test_select_fdr_cutoff_never_splits_equal_score_ties():
    tagged = [(float(200 - index), 0) for index in range(99)]
    tagged.extend([(50.0, 1), (50.0, 1)])

    cutoff, retained, fdr = _select_fdr_cutoff(tagged)

    assert cutoff == 102.0
    assert retained == 99
    assert fdr == 0.0


def test_select_fdr_cutoff_returns_none_when_no_prefix_is_eligible():
    assert _select_fdr_cutoff([(1.0, 1)]) == (None, 0, None)


def test_select_fdr_cutoff_rejects_invalid_decoy_tags():
    with pytest.raises(ValueError, match="zero or one"):
        _select_fdr_cutoff([(1.0, 2)])
