"""Pairing of the EpiScan screen with the Figure 6 noncanonical detections."""

import pandas as pd
import pytest

from experiments.dark_immunopeptidome.episcan import crosswalk, peptide_table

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


def test_a_detected_d_reaches_a_screened_n_but_not_the_reverse():
    found = detections(("SLDDLLK", "Noncanonical", True, False))

    pairs = crosswalk(screen("SLNDLLK"), found, WELLS, 2)

    assert pairs[["DIA_assignment", "substitution_depth"]].to_numpy().tolist() == [["SIDDIIK", 1]]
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


def test_a_sequence_with_an_identical_detection_is_i_l_identical_even_when_another_needs_substitutions():
    found = detections(("SLNDLLK", "Noncanonical", True, False), ("SLDDLLK", "Noncanonical", False, True))
    assays = screen("SLNDLLK").assign(length=7, replicate_1=0.5, replicate_2=0.7, weighted_log2fc=0.6)
    predictions = pd.DataFrame(
        {"peptide": ["SLNDLLK"], "allele": ["HLA-A02:01"], "score_el": [0.9], "rank_el_percent": [0.1]}
    )

    pairs = crosswalk(assays, found, WELLS, 2)
    table = peptide_table(assays, predictions, pairs, "HLA-A02:01")

    assert sorted(pairs["substitution_depth"]) == [0, 1]
    assert table.loc[
        0, ["sequence_correspondence", "minimum_substitution_depth", "compatible_assignments"]
    ].tolist() == [
        "I/L-identical",
        0,
        2,
    ]
