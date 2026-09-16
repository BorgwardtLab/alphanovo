import json

import pytest
from typer.testing import CliRunner

from experiments.benchmark.rnova_candidates import app, build_candidates


@pytest.fixture
def supported():
    return {"C|UniMod:4", "M|UniMod:35", "A||UniMod:1", "M|UniMod:35|UniMod:1"}


@pytest.mark.parametrize("sequence", ["AM|UniMod:35K", "M|UniMod:35AK", "AKM|UniMod:35"])
def test_observed_known_modification_survives_without_changing_numeric_candidates(supported, sequence):
    existing = ["A", "C|UniMod:4", "D[97.053]", "M[73.016]", "E[97.054]"]
    result = build_candidates(existing, [sequence, sequence, "AC|UniMod:4K"], supported)
    assert result == [*existing, "M|UniMod:35"]
    assert existing == ["A", "C|UniMod:4", "D[97.053]", "M[73.016]", "E[97.054]"]


def test_named_terminal_and_combined_tokens_are_retained_whole(supported):
    assert build_candidates(["A"], ["A||UniMod:1K", "M|UniMod:35|UniMod:1K"], supported) == [
        "A",
        "A||UniMod:1",
        "M|UniMod:35|UniMod:1",
    ]


def test_unmodified_sequences_and_new_numeric_deltas_add_no_candidates(supported):
    assert build_candidates(["A", "M[73.016]"], ["PEPTIDE", "AM(+15.995)K", "AM[15.995]K"], supported) == [
        "A",
        "M[73.016]",
    ]


def test_unknown_named_residue_fails_before_inference(supported):
    with pytest.raises(ValueError, match="unsupported.*M\\|UniMod:999"):
        build_candidates(["A"], ["AM|UniMod:999K"], supported)


def test_candidate_capacity_is_checked_after_adding_known_residues(supported):
    with pytest.raises(ValueError, match="64"):
        build_candidates([f"A[{index}]" for index in range(64)], ["M|UniMod:35"], supported)


def test_cli_writes_exact_candidates_and_traceable_evidence(tmp_path):
    filled = tmp_path / "filled.csv"
    filled.write_text("filled_sequence\nAM|UniMod:35K\nAM|UniMod:35K\n")
    formula = tmp_path / "formula.csv"
    formula.write_text("PTM_AA,Composition\nM|UniMod:35,C5H11NO3S\n")
    output, evidence = tmp_path / "candidate.txt", tmp_path / "evidence.json"
    result = CliRunner().invoke(app, ["A;M[73.016]", str(filled), str(formula), str(output), str(evidence)])
    assert result.exit_code == 0, result.output
    assert output.read_text() == "A;M[73.016];M|UniMod:35\n"
    recorded = json.loads(evidence.read_text())
    assert recorded["existing_candidates"] == ["A", "M[73.016]"]
    assert recorded["added_candidates"] == ["M|UniMod:35"]
    assert recorded["observed_named_residue_counts"] == {"M|UniMod:35": 2}
    assert recorded["discovery_rows"] == 2
