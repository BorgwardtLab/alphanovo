"""The two rates the promiscuity null reports, and the decoy draw behind them."""

from pathlib import Path

import numpy as np
import pytest

from experiments.plasma.ig_promiscuity_null import arm_rates, donors_per_string, draw_decoys, scramble


def test_a_scramble_keeps_the_residues_and_changes_the_order() -> None:
    drawn = scramble("PEPTIDEKR", np.random.default_rng(0))

    assert sorted(drawn) == sorted("PEPTIDEKR")
    assert drawn != "PEPTIDEKR"


def test_a_single_residue_run_has_no_other_order_and_is_returned_unchanged() -> None:
    """A peptide with one distinct residue cannot be redrawn; reporting it as a decoy is honest."""
    assert scramble("AAAA", np.random.default_rng(0)) == "AAAA"


def test_a_decoy_that_spells_a_queried_peptide_is_dropped() -> None:
    """Such a draw is an observation, and scoring it as a decoy would flatter the null."""
    peptides = {"AB": 2, "BA": 2}

    decoys = draw_decoys(peptides, replicates=4, rng=np.random.default_rng(0))

    assert decoys == {}


def test_donors_are_counted_once_per_repertoire_that_contains_the_string(tmp_path: Path) -> None:
    repertoire_sequences = {
        "Ind1": ("XXPEPTIDEKRXX", "YYPEPTIDEKRYY"),
        "Ind2": ("ZZPEPTIDEKRZZ",),
        "Ind3": ("QQNOTHINGQQ",),
    }
    repertoires = {}
    for donor, sequences in repertoire_sequences.items():
        path = tmp_path / f"{donor}.fasta"
        path.write_text("".join(f">{index}\n{sequence}\n" for index, sequence in enumerate(sequences)))
        repertoires[donor] = path

    counts = donors_per_string(["PEPTIDEKR", "MISSINGPEP"], repertoires)

    assert counts["PEPTIDEKR"] == 2
    assert "MISSINGPEP" not in counts


def test_rates_are_reported_per_length_bucket_over_matched_strings() -> None:
    lengths = {"AAAAAAAAA": 9, "BBBBBBBBB": 9, "CCCCCCCCC": 9, "DDDDDDDDDD": 10}
    counts = {"AAAAAAAAA": 3, "BBBBBBBBB": 1, "DDDDDDDDDD": 2}

    rates = arm_rates(lengths, counts, "observed").set_index("anchored_positions")

    assert rates.loc[9, "strings"] == 3
    assert rates.loc[9, "matched"] == 2
    assert rates.loc[9, "match_rate"] == pytest.approx(2 / 3)
    # Promiscuity is conditioned on having matched at all: one of the two matched strings is in
    # more than one donor.
    assert rates.loc[9, "promiscuity_rate"] == pytest.approx(0.5)
    assert rates.loc[9, "mean_donors_when_matched"] == pytest.approx(2.0)
    assert rates.loc[10, "promiscuity_rate"] == pytest.approx(1.0)


def test_a_length_with_no_match_reports_no_promiscuity_rather_than_zero() -> None:
    """Zero would read as "never promiscuous"; the rate is undefined when nothing matched."""
    rates = arm_rates({"AAAAAAAAA": 9}, {}, "null")

    assert rates.loc[0, "matched"] == 0
    assert np.isnan(rates.loc[0, "promiscuity_rate"])
