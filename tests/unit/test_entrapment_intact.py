"""Predicted-form tables for the intact entrapment rerun."""

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.entrapment.intact import (
    panel_forms,
    parse_modified_sequence,
    predicted_forms,
    prune_panel,
    transfer_forms,
)
from experiments.entrapment.workflow import validate_panel_sets


@pytest.fixture
def prediction_csv(tmp_path: Path):
    def write(name: str, rows: list[tuple[str, str, float]]) -> Path:
        path = tmp_path / name
        pd.DataFrame(
            rows,
            columns=["peptide_prediction_detokenized", "peptide_prediction_detokenized_unmodified", "score"],
        ).to_csv(path, index=False)
        return path

    return write


def test_parse_maps_residue_and_terminal_tokens_to_alphabase_sites() -> None:
    assert parse_modified_sequence("[Acetyl@Protein_N-term]S[Phospho@S]K[GlyGly@K]") == (
        "SSKK",
        ((0, "Acetyl@Protein_N-term"), (2, "Phospho@S"), (4, "GG@K")),
    )


@pytest.mark.parametrize("modified", ["PEPK<mask>", "PEP[Oxidation@M"])
def test_parse_rejects_unknown_text(modified: str) -> None:
    with pytest.raises(ValueError, match="Unparsable"):
        parse_modified_sequence(modified)


def test_predicted_forms_take_the_union_above_the_score_floor(prediction_csv) -> None:
    path = prediction_csv(
        "predictions.csv",
        [
            ("L[Oxidation@M]K", "LMK", 0.95),
            ("IMK", "IMK", 0.91),
            ("[Acetyl@Any_N-term]LMK", "LMK", 0.5),
            ("PEPK<mask>", "PEPK<mask>", 0.99),
        ],
    )

    forms = predicted_forms(path, {"IMK"})

    assert forms == {"IMK": {((2, "Oxidation@M"),), ()}}


def test_predicted_forms_require_every_sequence(prediction_csv) -> None:
    path = prediction_csv("predictions.csv", [("IMK", "IMK", 0.95)])
    with pytest.raises(ValueError, match="lack a prediction"):
        predicted_forms(path, {"IMK", "AAAK"})


def test_transfer_keeps_termini_and_follows_repeated_residues() -> None:
    forms = {((0, "Acetyl@Any_N-term"), (3, "Oxidation@M"), (6, "GG@K"))}
    assert transfer_forms("AMMSAK", "MSMAAK", forms) == {((0, "Acetyl@Any_N-term"), (3, "Oxidation@M"), (6, "GG@K"))}


def test_transfer_rejects_position_dependent_modifications() -> None:
    with pytest.raises(ValueError, match="N-terminal position"):
        transfer_forms("QAK", "AQK", {((1, "Gln->pyro-Glu@Q^Any_N-term"),)})


def test_transfer_rejects_a_moved_c_terminus() -> None:
    with pytest.raises(ValueError, match="C-terminus-preserving"):
        transfer_forms("AKR", "ARK", {()})


def test_panel_forms_use_donor_predictions_for_foreign_entrapments(prediction_csv) -> None:
    target = prediction_csv("target.csv", [("A[Oxidation@M]PK", "AMPK", 0.95)])
    donor = prediction_csv("donor.csv", [("[Phospho@S]GGR", "SGGR", 0.97), ("SGGR", "SGGR", 0.92)])
    receipt = {
        "entrap": "G_max",
        "T_A": ["AMPK"],
        "E_A": ["SGGR"],
        "inputs": {"target_predictions": str(target), "entrap_predictions": str(donor)},
    }

    forms = panel_forms(json.loads(json.dumps(receipt)))

    assert forms.to_dict("records") == [
        {"sequence": "AMPK", "mods": "Oxidation@M", "mod_sites": "2", "side": "target"},
        {"sequence": "SGGR", "mods": "", "mod_sites": "", "side": "entrapment"},
        {"sequence": "SGGR", "mods": "Phospho@S", "mod_sites": "1", "side": "entrapment"},
    ]


def test_panel_forms_move_target_forms_into_shuffles(prediction_csv) -> None:
    target = prediction_csv("target.csv", [("A[Oxidation@M]PK", "AMPK", 0.95)])
    receipt = {
        "entrap": "shuffled",
        "T_A": ["AMPK"],
        "E_A": ["PMAK"],
        "pairs": [["AMPK", "PMAK"]],
        "inputs": {"target_predictions": str(target)},
    }

    forms = panel_forms(receipt)

    assert forms.loc[forms["side"] == "entrapment", ["sequence", "mods", "mod_sites"]].to_numpy().tolist() == [
        ["PMAK", "Oxidation@M", "2"]
    ]


@pytest.fixture
def shuffled_panel(tmp_path: Path) -> Path:
    panel = tmp_path / "intact_screened_shuffled"
    panel.mkdir()
    receipt = {
        "target": "E_coli",
        "entrap": "shuffled",
        "r": 1.0,
        "n_target": 2,
        "n_entrap": 2,
        "T_A": ["AMPK", "LIMK"],
        "E_A": ["PMAK", "MILK"],
        "pairs": [["AMPK", "PMAK"], ["LIMK", "MILK"]],
    }
    (panel / "entrapment_sets.json").write_text(json.dumps(receipt))
    reference = ">sp|P1|REF\nMAAAK\nGGGR\n"
    targets = ">a|alphanovo_1|alphanovo_1\nAMPK\n>a|alphanovo_2|alphanovo_2\nLIMK\n"
    (panel / "target_extended.fasta").write_text(reference + targets)
    (panel / "extended.fasta").write_text(
        reference + targets + ">a|entrap_1|entrap_1\nPMAK\n>a|entrap_2|entrap_2\nMILK\n"
    )
    return panel


def test_prune_panel_removes_pairs_from_receipt_and_fastas(shuffled_panel: Path) -> None:
    unsearchable = pd.DataFrame({"sequence": ["LIMK", "MILK"], "side": ["target", "entrapment"]})

    receipt = prune_panel(shuffled_panel, unsearchable)

    assert (receipt["T_A"], receipt["E_A"], receipt["pairs"], receipt["r"]) == (
        ["AMPK"],
        ["PMAK"],
        [["AMPK", "PMAK"]],
        1.0,
    )
    assert (shuffled_panel / "extended.fasta").read_text() == (
        ">sp|P1|REF\nMAAAK\nGGGR\n>a|alphanovo_1|alphanovo_1\nAMPK\n>a|entrap_1|entrap_1\nPMAK\n"
    )
    validate_panel_sets("E_coli", "shuffled", shuffled_panel)


def test_prune_panel_rejects_a_split_pair(shuffled_panel: Path) -> None:
    with pytest.raises(ValueError, match="split shuffle pairs"):
        prune_panel(shuffled_panel, pd.DataFrame({"sequence": ["LIMK"], "side": ["target"]}))
