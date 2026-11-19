"""Scientific inputs to the plasma library search and the BCR yield comparison."""

from importlib import import_module

import pandas as pd

controls = import_module("experiments.plasma.scripts.02_dia_search.shuffled_entrapment")
bcr = import_module("experiments.plasma.scripts.02_dia_search.pooled_bcr_comparison")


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
            "score": [0.82, 0.8, 0.95],
        }
    )
    rows.to_csv(original, index=False)
    rows.iloc[[2, 0]][["spec_idx", "beam_rank"]].assign(raw_name="Ind1", group="Ind1").to_csv(selected, index=False)
    paths = controls.write_selected_predictions(selected, [original], tmp_path / "selected")
    retained = pd.read_csv(paths[0])
    assert list(zip(retained.spec_idx, retained.beam_rank, strict=True)) == [(22, 0), (11, 0)]
    forms, excluded = controls.supported_target_forms(["IMK"], paths)
    assert forms == {"IMK": {((2, "Oxidation@M"),), ()}}
    assert excluded.empty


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
    assert bcr.search_counts(tmp_path) == {
        "predicted_precursors_loaded": 70,
        "first_pass_accepted_peptides": 2,
        "first_pass_accepted_peptides_omitted": 1,
        "final_accepted_peptides": 1,
        "final_accepted_observations": 2,
    }
