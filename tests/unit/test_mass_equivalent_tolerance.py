import pytest

from alphanovo.utils.mass_equivalent import (
    SWAP_MAX_DELTA_DA,
    build_swap_table,
    swap_mass_delta,
    swap_table_for_precursor,
)

# The four single-residue confusions that dominate real bags, and whether the mass
# spectrometer can actually separate them.
ISOBARIC = (("Q", "AG"), ("N", "GG"))
SEPARABLE = (("R", "GV"), ("W", "GE"))


@pytest.mark.parametrize(("original", "replacement"), ISOBARIC)
def test_truly_isobaric_pairs_have_no_mass_gap(original: str, replacement: str) -> None:
    assert swap_mass_delta(original, replacement) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(("original", "replacement"), SEPARABLE)
def test_separable_pairs_have_a_real_mass_gap(original: str, replacement: str) -> None:
    """R and W are not isobaric; a flat 0.02 Da bound is the only reason they appear."""
    delta = swap_mass_delta(original, replacement)
    assert 0.005 < delta < SWAP_MAX_DELTA_DA


def test_a_tighter_bound_yields_a_smaller_table() -> None:
    assert len(build_swap_table(max_delta_da=0.001)) < len(build_swap_table())


def test_only_exactly_isobaric_pairs_survive_the_tightest_bound() -> None:
    tight = build_swap_table(max_delta_da=1e-9)
    assert all(swap_mass_delta(a, b) == pytest.approx(0.0, abs=1e-9) for a, b in tight)


def test_isobaric_pairs_survive_every_tolerance() -> None:
    """A zero mass gap cannot be resolved by any instrument, on any peptide."""
    for ppm in (0.1, 5.0, 50.0):
        table = swap_table_for_precursor(1342.0, tolerance_ppm=ppm)
        for pair in ISOBARIC:
            assert pair in table


def test_separable_pairs_drop_out_as_the_tolerance_tightens() -> None:
    loose = swap_table_for_precursor(1342.0, tolerance_ppm=50.0)
    tight = swap_table_for_precursor(1342.0, tolerance_ppm=5.0)

    for pair in SEPARABLE:
        assert pair in loose
        assert pair not in tight


def test_the_same_pair_is_ambiguous_on_a_heavy_peptide_and_not_a_light_one() -> None:
    """The whole point of a relative tolerance: 0.0112 Da hides in 2500 Da, not in 800."""
    heavy = swap_table_for_precursor(2500.0, tolerance_ppm=10.0)
    light = swap_table_for_precursor(800.0, tolerance_ppm=10.0)

    assert ("R", "GV") in heavy
    assert ("R", "GV") not in light


def test_a_narrowed_table_is_a_subset_of_the_full_one() -> None:
    full = set(build_swap_table())
    assert set(swap_table_for_precursor(1342.0, tolerance_ppm=10.0)) <= full


def test_zero_tolerance_keeps_only_the_isobaric_pairs() -> None:
    table = swap_table_for_precursor(1342.0, tolerance_ppm=0.0)
    assert all(swap_mass_delta(a, b) == pytest.approx(0.0, abs=1e-9) for a, b in table)
    assert ("N", "GG") in table


def test_a_massless_peptide_is_rejected() -> None:
    with pytest.raises(AssertionError, match="positive mass"):
        swap_table_for_precursor(0.0)
