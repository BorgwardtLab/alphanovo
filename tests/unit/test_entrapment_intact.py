"""Predicted-form tables for the intact entrapment rerun."""

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from experiments.entrapment.build import _sha256
from experiments.entrapment.intact import (
    panel_forms,
    predicted_forms,
    prepare,
    protein_decoys,
    prune_panel,
    searchable_forms,
    transfer_forms,
)


@pytest.fixture
def prediction_csv(tmp_path: Path, alphabet) -> Callable[[str, list[tuple[str, str, str, float]]], Path]:
    def write(name: str, rows: list[tuple[str, str, str, float]]) -> Path:
        path = tmp_path / name
        pd.DataFrame(
            [
                (json.dumps(alphabet.encode(sequence, mods, sites)), sequence, score)
                for sequence, mods, sites, score in rows
            ],
            columns=["peptide_prediction", "peptide_prediction_detokenized_unmodified", "score"],
        ).to_csv(path, index=False)
        return path

    return write


def test_predicted_forms_take_the_union_above_the_score_floor(prediction_csv) -> None:
    path = prediction_csv(
        "predictions.csv",
        [
            ("LMK", "Oxidation@M", "2", 0.95),
            ("IMK", "", "", 0.91),
            ("LMK", "Acetyl@Any_N-term", "0", 0.5),
            ("PEPK", "", "", 0.99),
        ],
    )

    forms = predicted_forms(path, {"IMK"})

    assert forms == {"IMK": {((2, "Oxidation@M"),), ()}}


def test_predicted_forms_require_every_sequence(prediction_csv) -> None:
    path = prediction_csv("predictions.csv", [("IMK", "", "", 0.95)])
    with pytest.raises(ValueError, match="lack a prediction"):
        predicted_forms(path, {"IMK", "AAAK"})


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
    target = prediction_csv("target.csv", [("AMPK", "Oxidation@M", "2", 0.95)])
    donor = prediction_csv("donor.csv", [("SGGR", "Phospho@S", "1", 0.97), ("SGGR", "", "", 0.92)])
    receipt = {
        "entrap": "G_max",
        "T_A": ["AMPK"],
        "E_A": ["SGGR"],
        "inputs": {
            "target_predictions": str(target),
            "target_predictions_sha256": _sha256(target),
            "entrap_predictions": str(donor),
            "entrap_predictions_sha256": _sha256(donor),
        },
    }

    forms = panel_forms(receipt)

    assert forms.to_dict("records") == [
        {"sequence": "AMPK", "mods": "Oxidation@M", "mod_sites": "2", "side": "target"},
        {"sequence": "SGGR", "mods": "", "mod_sites": "", "side": "entrapment"},
        {"sequence": "SGGR", "mods": "Phospho@S", "mod_sites": "1", "side": "entrapment"},
    ]


def test_panel_forms_move_target_forms_into_shuffles(prediction_csv) -> None:
    target = prediction_csv("target.csv", [("AMPK", "Oxidation@M", "2", 0.95)])
    receipt = {
        "entrap": "shuffled",
        "T_A": ["AMPK"],
        "E_A": ["PMAK"],
        "pairs": [["AMPK", "PMAK"]],
        "inputs": {"target_predictions": str(target), "target_predictions_sha256": _sha256(target)},
    }

    forms = panel_forms(receipt)

    assert forms.loc[forms["side"] == "entrapment", ["sequence", "mods", "mod_sites"]].to_numpy().tolist() == [
        ["PMAK", "Oxidation@M", "2"]
    ]


def test_prepare_rejects_changed_predictions_before_creating_the_panel(tmp_path: Path, prediction_csv) -> None:
    target = prediction_csv("target.csv", [("AMPK", "Oxidation@M", "2", 0.95)])
    donor = prediction_csv("donor.csv", [("SGGR", "", "", 0.97)])
    source = tmp_path / "E_coli" / "screened_G_max"
    source.mkdir(parents=True)
    receipt = {
        "entrap": "G_max",
        "T_A": ["AMPK"],
        "E_A": ["SGGR"],
        "inputs": {
            "target_predictions": str(target),
            "target_predictions_sha256": _sha256(target),
            "entrap_predictions": str(donor),
            "entrap_predictions_sha256": _sha256(donor),
        },
    }
    (source / "entrapment_sets.json").write_text(json.dumps(receipt))
    prediction_csv("donor.csv", [("SGGR", "Phospho@S", "1", 0.97)])

    with pytest.raises(ValueError, match="entrap_predictions_sha256"):
        prepare(species=["E_coli"], panel_root=tmp_path)
    assert not (tmp_path / "E_coli" / "intact_screened_G_max").exists()


def test_searchable_forms_keep_readable_forms_and_report_sequences_left_without_one() -> None:
    forms = pd.DataFrame(
        {
            "sequence": ["AMK", "AMK", "VKR"],
            "mods": ["Oxidation@M", "Crotonyl@K", "Nitro@Y"],
            "mod_sites": ["2", "3", "2"],
            "side": ["target", "target", "entrapment"],
        }
    )

    kept, unsearchable = searchable_forms(forms)

    assert kept.to_dict("records") == [{"sequence": "AMK", "mods": "Oxidation@M", "mod_sites": "2", "side": "target"}]
    assert unsearchable.to_dict("records") == [{"sequence": "VKR", "side": "entrapment"}]


def test_protein_decoys_drop_only_appended_decoys_equal_to_an_appended_target() -> None:
    records = [
        ("sp|P1|REF", "MAAKGGR"),
        ("sp|P2|REF", "AAGK"),
        ("a|alphanovo_1|alphanovo_1", "PEPTIDEK"),
        ("a|alphanovo_2|alphanovo_2", "GAAK"),
        ("a|entrap_1|entrap_1", "EDITPEPK"),
    ]

    assert protein_decoys(records) == [
        ("rev_sp|P1|REF", "RGGKAAM"),
        ("rev_sp|P2|REF", "KGAA"),
        ("rev_a|alphanovo_2|alphanovo_2", "AAGK"),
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
        ">sp|P1|REF\nMAAAKGGGR\n>a|alphanovo_1|alphanovo_1\nAMPK\n>a|entrap_1|entrap_1\nPMAK\n"
    )
    assert (shuffled_panel / "target_extended.fasta").read_text() == (
        ">sp|P1|REF\nMAAAKGGGR\n>a|alphanovo_1|alphanovo_1\nAMPK\n"
    )


def test_prune_panel_rejects_a_split_pair(shuffled_panel: Path) -> None:
    with pytest.raises(ValueError, match="split shuffle pairs"):
        prune_panel(shuffled_panel, pd.DataFrame({"sequence": ["LIMK"], "side": ["target"]}))
