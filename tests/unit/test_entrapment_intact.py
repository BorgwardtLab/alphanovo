"""Predicted-form tables for the intact entrapment rerun."""

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from experiments.entrapment.intact import (
    panel_forms,
    predicted_forms,
    prune_panel,
    searchable_forms,
    transfer_forms,
    write_dia_fasta,
)


@pytest.fixture
def prediction_csv(tmp_path: Path, alphabet) -> Callable[[str, list[tuple[str, str, str]]], Path]:
    def write(name: str, rows: list[tuple[str, str, str]]) -> Path:
        path = tmp_path / name
        tokens = [alphabet.encode(sequence, mods, sites) for sequence, mods, sites in rows]
        pd.DataFrame(
            {
                "peptide_prediction": [json.dumps(encoded) for encoded in tokens],
                "peptide_prediction_detokenized": [alphabet.decode(encoded) for encoded in tokens],
                "peptide_prediction_detokenized_unmodified": [sequence for sequence, _, _ in rows],
            }
        ).to_csv(path, index=False)
        return path

    return write


@pytest.mark.parametrize("use_exported_names", [False, True])
def test_predicted_forms_take_the_union_of_the_selected_predictions(prediction_csv, use_exported_names) -> None:
    path = prediction_csv(
        "predictions.csv",
        [
            ("LMK", "Oxidation@M", "2"),
            ("IMK", "", ""),
            ("LMK", "Acetyl@Any_N-term", "0"),
            ("PEPK", "", ""),
        ],
    )

    forms = predicted_forms([path], {"IMK"}, use_exported_names=use_exported_names)

    assert forms == {"IMK": {((2, "Oxidation@M"),), (), ((0, "Acetyl@Any_N-term"),)}}


def test_predicted_forms_require_every_sequence(prediction_csv) -> None:
    path = prediction_csv("predictions.csv", [("IMK", "", "")])
    with pytest.raises(ValueError, match="lack a prediction"):
        predicted_forms([path], {"IMK", "AAAK"})


def test_transfer_keeps_termini_and_follows_repeated_residues() -> None:
    forms = {((0, "Acetyl@Any_N-term"), (2, "Oxidation@M"), (4, "Phospho@S"), (6, "GG@K"))}
    assert transfer_forms("AMMSAK", "MSMAAK", forms) == {
        ((0, "Acetyl@Any_N-term"), (1, "Oxidation@M"), (2, "Phospho@S"), (6, "GG@K"))
    }


def test_transfer_rejects_position_dependent_modifications() -> None:
    with pytest.raises(ValueError, match="N-terminal position"):
        transfer_forms("QAK", "AQK", {((1, "Gln->pyro-Glu@Q^Any_N-term"),)})


def test_transfer_rejects_a_moved_c_terminus() -> None:
    with pytest.raises(ValueError, match="C-terminus-preserving"):
        transfer_forms("AKR", "ARK", {()})


def test_panel_forms_use_donor_predictions_for_foreign_entrapments(prediction_csv) -> None:
    target = prediction_csv("target.csv", [("AMPK", "Oxidation@M", "2")])
    donor = prediction_csv("donor.csv", [("SGGR", "Phospho@S", "1"), ("SGGR", "", "")])
    receipt = {
        "entrap": "G_max",
        "T_A": ["AMPK"],
        "E_A": ["SGGR"],
        "inputs": {
            "target_predictions": str(target),
            "entrap_predictions": str(donor),
        },
    }

    forms = panel_forms(receipt)

    assert forms.to_dict("records") == [
        {"sequence": "AMPK", "mods": "Oxidation@M", "mod_sites": "2", "side": "target"},
        {"sequence": "SGGR", "mods": "", "mod_sites": "", "side": "entrapment"},
        {"sequence": "SGGR", "mods": "Phospho@S", "mod_sites": "1", "side": "entrapment"},
    ]


def test_panel_forms_move_target_forms_into_shuffles(prediction_csv) -> None:
    target = prediction_csv("target.csv", [("AMPK", "Oxidation@M", "2")])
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


def test_searchable_forms_keep_readable_forms_and_report_sequences_left_without_one() -> None:
    forms = pd.DataFrame(
        {
            "sequence": ["AMK", "AMK", "QKR", "VKR"],
            "mods": ["Oxidation@M", "Oxidation@M;Lactyl@K", "Gln->pyro-Glu@Q^Any_N-term", "PSMtag@K"],
            "mod_sites": ["2", "2;3", "1", "2"],
            "side": ["target", "target", "entrapment", "entrapment"],
        }
    )

    kept, unsearchable = searchable_forms(forms)

    assert kept.to_dict("records") == [
        {"sequence": "AMK", "mods": "Oxidation@M", "mod_sites": "2", "side": "target"},
        {"sequence": "QKR", "mods": "Gln->pyro-Glu@Q^Any_N-term", "mod_sites": "1", "side": "entrapment"},
    ]
    assert unsearchable.to_dict("records") == [{"sequence": "VKR", "side": "entrapment"}]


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
        ">sp|P1|REF\nMAAAKGGGR\n>a|alphanovo_1|alphanovo_1\nAMPK\n>a|entrap_1|entrap_1\nPMAK\n"
    )
    assert (shuffled_panel / "target_extended.fasta").read_text() == (
        ">sp|P1|REF\nMAAAKGGGR\n>a|alphanovo_1|alphanovo_1\nAMPK\n"
    )


def test_prune_panel_rejects_a_split_pair(shuffled_panel: Path) -> None:
    with pytest.raises(ValueError, match="split shuffle pairs"):
        prune_panel(shuffled_panel, pd.DataFrame({"sequence": ["LIMK"], "side": ["target"]}))


def test_dia_fasta_appends_the_reference_form_controls_to_the_panel_fasta(shuffled_panel: Path) -> None:
    panel_fasta = (shuffled_panel / "extended.fasta").read_text()

    write_dia_fasta(shuffled_panel, ["EPNTPIDEK"])

    assert (shuffled_panel / "extended.fasta").read_text() == panel_fasta
    assert (shuffled_panel / "extended_dia.fasta").read_text() == (
        ">sp|P1|REF\nMAAAKGGGR\n>a|alphanovo_1|alphanovo_1\nAMPK\n>a|alphanovo_2|alphanovo_2\nLIMK\n"
        ">a|entrap_1|entrap_1\nPMAK\n>a|entrap_2|entrap_2\nMILK\n"
        ">a|entrap_reference_form_1|entrap_reference_form_1\nEPNTPIDEK\n"
    )
