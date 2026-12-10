"""Pairing of the EpiScan screen with the Figure 6 noncanonical detections."""

import pandas as pd
import pytest

from experiments.dark_immunopeptidome.episcan import crosswalk

WELLS = {"C7": "NF90-8", "C9": "S462"}


def detections(*rows: tuple[str, str, bool, bool]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "peptide": peptide,
                "population": population,
                "origin": "alphanovo",
                "category": "Novel",
                "C7": c7,
                "C9": c9,
            }
            for peptide, population, c7, c9 in rows
        ]
    )


def screen(*peptides: str) -> pd.DataFrame:
    return pd.DataFrame({"peptide": list(peptides), "rank": range(1, len(peptides) + 1), "is_binder": True})


def test_a_detected_n_does_not_reach_a_screened_d():
    with pytest.raises(ValueError, match="reach no noncanonical detection"):
        crosswalk(screen("SLDDLLK"), detections(("SLNDLLK", "Noncanonical", True, False)), WELLS, 2)


def test_detections_equal_after_i_l_normalization_form_one_pair_with_the_cell_lines_of_both():
    found = detections(
        ("SLNDLLK", "Noncanonical", True, False),
        ("SINDILK", "Noncanonical", False, True),
        ("SLNDLLK", "Canonical", False, False),
    )

    pairs = crosswalk(screen("SLNDLLK"), found, WELLS, 2)

    assert pairs[["DIA_assignment", "substitution_depth", "source_cell_lines"]].to_numpy().tolist() == [
        ["SINDIIK", 0, "NF90-8;S462"]
    ]


def test_a_screened_sequence_pairs_with_its_identical_and_its_substituted_detection():
    found = detections(("SLNDLLK", "Noncanonical", True, False), ("SLDDLLK", "Noncanonical", False, True))

    pairs = crosswalk(screen("SLNDLLK"), found, WELLS, 2)

    assert sorted(pairs["substitution_depth"]) == [0, 1]
