"""Verify acquisition-aware ladder counts and their denominators."""

import numpy as np
import pandas as pd
import pytest

from experiments.plasma.dda_search import measure_fragment_ladders as fragment_ladders


def test_ladder_counts_use_each_search_and_the_same_residue_ladder_scans(tmp_path):
    ladder_table = tmp_path / "scans.parquet"
    pd.DataFrame(
        [("run.a", 1, 6, 4), ("run.b", 1, 5, 3), ("run.b", 2, 4, 2), ("run.b", 3, 3, 6)],
        columns=["run", "scan", "ladder", "control_ladder"],
    ).to_parquet(ladder_table, index=False)
    reference, expanded = tmp_path / "reference", tmp_path / "expanded"
    # The expanded search writes one report per part, and both count. A PSM below the acceptance
    # probability and a PSM of decoy proteins only leave their scans unexplained.
    for report, rows in (
        (reference / "pooled", [("run.b.1.1.2", "1.0", "sp|P1|A"), ("run.a.1.1.2", "0.5", "sp|P2|B")]),
        (expanded / "part1", [("run.a.1.1.2", "0.995", "a|alphanovo_1"), ("run.b.2.2.2", "1.0", "rev_sp|P3|C")]),
        (expanded / "part2", [("run.a.1.1.3", "0.99", "sp|P4|D")]),
    ):
        report.mkdir(parents=True)
        frame = pd.DataFrame(rows, columns=["Spectrum", "Probability", "Protein"]).assign(**{"Mapped Proteins": ""})
        frame.to_csv(report / "psm.tsv", sep="\t", index=False)

    output = tmp_path / "summary" / "counts.tsv"
    fragment_ladders.count_ladder_spectra(ladder_table, reference, expanded, output)

    expected = pd.DataFrame(
        {
            "peaks_min": [5, 6, 7],
            "mass_steps_min": [4, 5, 6],
            "total_scans": [4, 4, 4],
            "residue_ladder_scans": [3, 2, 1],
            "shifted_control_scans": [2, 1, 1],
            "shifted_control_pct_of_all_scans": [50.0, 25.0, 25.0],
            "reference_unexplained": [2, 1, 1],
            "reference_unexplained_pct": [200 / 3, 50.0, 100.0],
            "expanded_unexplained": [2, 1, 0],
            "expanded_unexplained_pct": [200 / 3, 50.0, 0.0],
        }
    )
    pd.testing.assert_frame_equal(pd.read_csv(output, sep="\t"), expected)


@pytest.mark.parametrize(
    ("masses", "expected"),
    [(fragment_ladders.MASSES_DA, 2), (fragment_ladders.MASSES_DA_CONTROL, 1)],
    ids=["residues", "shifted-controls"],
)
def test_fragment_ladder_counts_only_connected_mass_steps(masses, expected):
    # The first chain has a G then an A. A separate pair matches shifted G.
    mz = np.array([100.0, 157.03, 228.06, 700.0, 759.02])
    assert fragment_ladders._longest_ladder(mz, masses) == expected
