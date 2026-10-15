"""Exact EpiScan sequence preservation and complete NetMHCpan parsing."""

import pytest

from experiments.dark_immunopeptidome.episcan_binding import parse_predictions, read_screen


@pytest.fixture
def raw_el_output():
    return """# NetMHCpan version 4.2b
# Prediction Mode: EL
 Pos MHC Peptide Core Of Gp Gl Ip Il Icore Identity Score %Rank Exp BindLevel
 1 HLA-A*02:01 ILWPVEITL ILWPVEITL 0 0 0 0 0 ILWPVEITL PEPLIST 0.200000 1.234 0.0 <= WB
 2 HLA-A*02:01 LLWPVEITL LLWPVEITL 0 0 0 0 0 LLWPVEITL PEPLIST 0.000001 86.700 0.0
"""


def test_high_rank_negative_and_il_spellings_are_preserved(raw_el_output):
    peptides = ("LLWPVEITL", "ILWPVEITL")
    rows = parse_predictions(raw_el_output, peptides)
    assert [row["peptide"] for row in rows] == list(peptides)
    assert rows[0]["rank_el_percent"] == 86.7
    assert rows[1]["score_el"] == 0.2
    assert rows[0]["allele"] == "HLA-A02:01"


def test_missing_prediction_fails(raw_el_output):
    with pytest.raises(ValueError, match=r"missing=.*AAGLQDCTM"):
        parse_predictions(raw_el_output, ("ILWPVEITL", "LLWPVEITL", "AAGLQDCTM"))


def test_duplicate_prediction_fails(raw_el_output):
    duplicated = raw_el_output + raw_el_output.splitlines()[-1] + "\n"
    with pytest.raises(ValueError, match="Duplicate prediction"):
        parse_predictions(duplicated, ("ILWPVEITL", "LLWPVEITL"))


def test_nonfinite_rank_fails(raw_el_output):
    with pytest.raises(ValueError, match="Invalid EL percentile"):
        parse_predictions(raw_el_output.replace("86.700", "nan"), ("ILWPVEITL", "LLWPVEITL"))


def test_duplicate_screen_spelling_fails(tmp_path):
    screen = tmp_path / "screen.csv"
    screen.write_text("peptide,length\nILWPVEITL,9\nILWPVEITL,9\n")
    with pytest.raises(ValueError, match="Duplicate screened"):
        read_screen(screen)
