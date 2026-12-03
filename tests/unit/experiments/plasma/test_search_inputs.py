"""Scientific inputs to the plasma library search and the BCR yield comparison."""

import pandas as pd
import pytest

from alphanovo.entrapment.controls import prediction_universe
from alphanovo.entrapment.panels import build_shuffled_pairs
from alphanovo.utils.dia_report import DIAReportPolicy
from experiments.entrapment.intact import transfer_forms
from experiments.plasma.dia_search import pooled_bcr_comparison as bcr
from experiments.plasma.dia_search import shuffled_entrapment as controls


def test_selected_forms_read_exported_residue_names_and_keep_scan_rank(tmp_path):
    original = tmp_path / "Ind1_predictions.csv"
    selected = tmp_path / "selection.csv"
    rows = pd.DataFrame(
        {
            "spec_idx": [11, 11, 22],
            "beam_rank": [0, 1, 0],
            "peptide_prediction": ["[5,6]", "[5,7]", "[5,8]"],
            "peptide_prediction_detokenized": ["I[Oxidation@M]K", "C[Oxidation@M]K", "LMK"],
            "peptide_prediction_detokenized_unmodified": ["IMK", "CMK", "LMK"],
            "uncalibrated_score": [0.82, 0.8, 0.95],
        }
    )
    rows.to_csv(original, index=False)
    rows.iloc[[2, 0]][["spec_idx", "beam_rank"]].assign(raw_name="Ind1", group="Ind1").to_csv(selected, index=False)
    paths = controls.write_selected_predictions(selected, [original], tmp_path / "selected")
    retained = pd.read_csv(paths[0])
    assert list(zip(retained.spec_idx, retained.beam_rank, strict=True)) == [(22, 0), (11, 0)]
    placed = {"QAILNGK": {((1, "Gln->pyro-Glu@Q^Any_N-term"),), ()}}
    forms, excluded = controls.supported_target_forms(["IMK", "QAILNGK"], paths, placed)
    assert forms == {"IMK": {((2, "Oxidation@M"),), ()}, **placed}
    assert excluded.empty


def test_pyro_glu_targets_keep_their_modified_n_terminus_in_the_control():
    forms = {"QAMSTVWEK": {((1, "Gln->pyro-Glu@Q^Any_N-term"), (3, "Oxidation@M"))}, "AQMSTVWEK": {()}}
    fixed = controls.n_terminal_residue_targets(forms)
    pairs, _, dropped = build_shuffled_pairs(
        sorted(forms), set(), lambda drawn: {control for _, control in drawn}, fixed_n_terminal_targets=fixed
    )
    controls_by_target = dict(pairs)
    assert fixed == {"QAMSTVWEK"}
    assert not dropped
    control = controls_by_target["QAMSTVWEK"]
    assert (control[0], control[-1]) == ("Q", "K")
    assert transfer_forms("QAMSTVWEK", control, forms["QAMSTVWEK"]) == {
        ((1, "Gln->pyro-Glu@Q^Any_N-term"), (control.index("M") + 1, "Oxidation@M"))
    }


def test_bcr_omissions_use_empirical_target_sequences_and_final_observations(tmp_path):
    first = pd.DataFrame(
        {
            "Stripped.Sequence": ["ACDEFGHIK", "PEPTIDERK", "PEPTIDERK", "LOWPEPTIK", "TOOSHORT"],
            "Decoy": [0] * 5,
            "Q.Value": [0.01] * 5,
            "PEP": [0.01, 0.005, 0.003, 0.1, 0.01],
        }
    )
    first.to_parquet(tmp_path / "report-first-pass.parquet")
    first.iloc[[1, 2, 3]].to_parquet(tmp_path / "report.parquet")
    pd.DataFrame({"Stripped.Sequence": ["ACDEFGHIK", "PEPTIDERK", "PEPTIDERK"], "Decoy": [1, 0, 0]}).to_parquet(
        tmp_path / "report_lib.parquet"
    )
    (tmp_path / "report.log.txt").write_text("Spectral library loaded: 4 proteins and 70 precursors\n")
    policy = DIAReportPolicy(global_q_value_max=None, pep_value_max=0.01, min_peptide_length=9)
    assert bcr.search_counts(tmp_path, policy) == {
        "predicted_precursors_loaded": 70,
        "first_pass_accepted_peptides": 2,
        "first_pass_accepted_peptides_omitted": 1,
        "final_accepted_peptides": 1,
        "final_accepted_observations": 2,
    }


def test_control_screen_requires_bag_evidence_at_candidate_lengths(tmp_path):
    path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["IMK", "PEPTIDES", "ACD", "ALK"],
            "sequence_with_bags": ["L[MK]", "", "AKD", "AIK"],
        }
    ).to_csv(path, index=False)
    sequences, patterns = prediction_universe([path], required_bag_lengths={3})
    assert sequences == {"IMK", "PEPTIDES", "ACD", "AIK"}
    assert patterns == {"I[MK]", "AKD"}
    with pytest.raises(ValueError, match="Missing prediction bags"):
        prediction_universe([path], required_bag_lengths={8})
