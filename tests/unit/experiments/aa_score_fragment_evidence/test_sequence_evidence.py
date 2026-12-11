import numpy as np
import pandas as pd
import pytest

from experiments.aa_score_fragment_evidence.baseline_residues import align_scores, peptide_masses
from experiments.aa_score_fragment_evidence.error_blocks import anchored_blocks, block_type, terminal_masses
from experiments.aa_score_fragment_evidence.gap_ambiguity import fitting_sequences, gap_table, sequence_counts
from experiments.aa_score_fragment_evidence.sequence_tags import tag_runs

GLYCINE, ASPARAGINE = 57.02146, 114.04293


def test_sequence_counts_count_ordered_sequences_of_any_length() -> None:
    # Ordered sums of 1 and 2 are the Fibonacci numbers.
    np.testing.assert_array_equal(sequence_counts(np.array([1.0, 2.0]), 5.0, 1.0), [1, 1, 2, 3, 5, 8])


def test_asparagine_gap_is_also_fitted_by_two_glycines() -> None:
    counts = fitting_sequences(np.array([ASPARAGINE, GLYCINE]), np.array([GLYCINE, ASPARAGINE]), 0.02, 0.001)
    np.testing.assert_array_equal(counts, [2, 1])


@pytest.fixture
def candidate() -> pd.DataFrame:
    """Five residues GNGM[Oxidation@M]G, only site 2 covered by b or y ions."""
    return pd.DataFrame(
        {
            "spectra": "species",
            "source_file": "file",
            "spec_idx": 0,
            "beam_rank": 0,
            "residue_index": [1, 2, 3, 4, 5],
            "n_residues": 5,
            "residue": ["G", "N", "G", "[Oxidation@M]", "G"],
            "site_left_intensity_by": [np.nan, 0.0, 0.2, 0.0, 0.0],
            "site_right_intensity_by": [0.0, 0.2, 0.0, 0.0, np.nan],
        }
    )


def test_gap_table_bounds_each_residue_by_the_nearest_covered_sites(candidate: pd.DataFrame) -> None:
    masses = {"G": GLYCINE, "N": ASPARAGINE, "M": 131.04049, "[Oxidation@M]": 147.03540}
    table = gap_table(candidate, masses, "by", tolerance=0.02, resolution=0.001)
    assert table["gap_left"].tolist() == [0, 0, 2, 2, 2]
    assert table["gap_right"].tolist() == [2, 2, 5, 5, 5]
    assert table["gap_terminal"].all()
    np.testing.assert_allclose(table["gap_mass"], [GLYCINE + ASPARAGINE] * 2 + [2 * GLYCINE + 147.03540] * 3)
    assert table["gap_modified"].tolist() == [False, False, True, True, True]
    # GN, NG, GGG fit the first gap; the second holds a modified residue.
    np.testing.assert_allclose(10 ** table["fitting_sequences"].iloc[:2], 3)
    assert table["fitting_sequences"].iloc[2:].isna().all()


def test_tag_runs_split_at_masked_residues_and_candidates() -> None:
    runs = tag_runs(
        candidate=np.array([0, 0, 0, 0, 1, 1]),
        kept=np.array([True, True, False, True, True, True]),
        right=np.array([True, False, True, True, True, True]),
    )
    assert runs.to_dict("list") == {"candidate": [0, 0, 1], "length": [2, 1, 2], "right": [False, True, True]}


@pytest.mark.parametrize(
    ("candidate", "reference", "expected_blocks", "expected_types"),
    [
        ("AGGS", "ANS", [(0, 1, 0, 1), (1, 3, 1, 2), (3, 4, 2, 3)], ["match", "substitution", "match"]),
        ("ASTK", "ATSK", [(0, 1, 0, 1), (1, 3, 1, 3), (3, 4, 3, 4)], ["match", "swap", "match"]),
        ("ALK", "AIK", [(0, 1, 0, 1), (1, 2, 1, 2), (2, 3, 2, 3)], ["match", "match", "match"]),
    ],
)
def test_anchored_blocks_split_candidates_at_shared_prefix_masses(
    candidate: str, reference: str, expected_blocks: list, expected_types: list
) -> None:
    masses = {"A": 71.03711, "G": GLYCINE, "S": 87.03203, "T": 101.04768, "N": ASPARAGINE, "K": 128.09496}
    masses |= {"L": 113.08406, "I": 113.08406}
    candidate_mass = np.array([masses[residue] for residue in candidate])
    reference_mass = np.array([masses[residue] for residue in reference])
    blocks, unanchored = anchored_blocks(candidate_mass, reference_mass, tolerance=0.05)
    assert unanchored is None
    assert blocks == expected_blocks
    types = [block_type(candidate_mass[i0:i1], reference_mass[j0:j1], 0.001) for i0, i1, j0, j1 in blocks]
    assert types == expected_types


@pytest.mark.parametrize(
    ("candidate", "reference", "expected_blocks"),
    [
        ([71.0, 87.0], [71.0, 101.0], [(0, 1, 0, 1), (1, 2, 1, 2)]),
        (
            [71.0, 87.0, 57.0, 128.0],
            [71.0, 101.0, 57.0, 128.0],
            [(0, 1, 0, 1), (1, 2, 1, 2), (2, 3, 2, 3), (3, 4, 3, 4)],
        ),
    ],
)
def test_unanchored_block_lies_between_the_prefix_and_suffix_anchors(
    candidate: list[float], reference: list[float], expected_blocks: list
) -> None:
    blocks, unanchored = anchored_blocks(np.array(candidate), np.array(reference), tolerance=0.05)
    assert blocks == expected_blocks
    assert unanchored == 1


def test_terminal_masses_split_n_and_c_terminal_modifications() -> None:
    n_terminal, c_terminal = terminal_masses("Acetyl@Any_N-term;Oxidation@M;Amidated@Any_C-term", "0;2;-1")
    assert n_terminal == pytest.approx(42.010565, abs=1e-5)
    assert c_terminal == pytest.approx(-0.984016, abs=1e-5)


@pytest.mark.parametrize(
    ("scores", "n_terminal", "expected"),
    [
        ([0.9, 0.8], False, [0.9, 0.8]),
        ([0.5, 0.9, 0.8], True, [0.45, 0.8]),
        ([0.5, 0.9, 0.8], False, None),
        ([0.5, 0.4, 0.9, 0.8], True, None),
    ],
)
def test_align_scores_folds_only_an_n_terminal_modification(
    scores: list[float],
    n_terminal: bool,  # noqa: FBT001 # parametrized case
    expected: list[float] | None,
) -> None:
    aligned = align_scores(np.array(scores), 2, n_terminal=n_terminal)
    assert aligned is None if expected is None else np.allclose(aligned, expected)


def test_peptide_masses_put_terminal_modifications_on_terminal_residues() -> None:
    plain = peptide_masses("AGK", "", "")
    modified = peptide_masses("AGK", "Acetyl@Any_N-term;Oxidation@M", "0;2")
    assert np.allclose(modified - plain, [42.010565, 15.994915, 0.0], atol=1e-5)
