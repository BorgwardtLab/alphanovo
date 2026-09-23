"""Native confidence ranking and fail-loud score parsing for InstaNovo exports."""

import math

import pytest

from external_model_evals.eval_instanovo_predictions import (
    _calculate_peptide_confidence,
    _load_instanovo_predictions_helper,
)


def _write_csv(path, header, rows):
    path.write_text("\n".join([header, *rows]) + "\n")


def test_native_log_ranking_survives_probability_underflow(tmp_path):
    csv = tmp_path / "InstaNovo.csv"
    _write_csv(csv, "predictions,log_probs", ["PEPTIDE,-110", "PEPTIDER,-111"])
    confidence = _calculate_peptide_confidence(str(csv), 2)
    assert confidence.tolist() == [-110.0, -111.0]
    assert confidence[0] > confidence[1]


def test_blank_token_log_probs_fall_back_per_row_to_scalar_logs(tmp_path):
    csv = tmp_path / "InstaNovoPlus.csv"
    _write_csv(
        csv,
        "predictions,log_probs,token_log_probs",
        ['PEPTIDE,-10,"[-0.5, -1.5]"', "PEPTIDER,-3,", 'PEPTIDEK,-4,"[]"'],
    )
    assert _calculate_peptide_confidence(str(csv), 3).tolist() == [-2.0, -3.0, -4.0]


def test_blank_preferred_token_column_uses_secondary_token_column(tmp_path):
    csv = tmp_path / "InstaNovo.csv"
    _write_csv(
        csv,
        "predictions,transformer_token_log_probabilities,token_log_probs",
        ['PEPTIDE,,"[-110]"', 'PEPTIDER,"[-111]",'],
    )
    assert _calculate_peptide_confidence(str(csv), 2).tolist() == [-110.0, -111.0]


def test_positive_native_scalar_is_not_guessed_to_be_a_log_probability(tmp_path):
    csv = tmp_path / "PiHelixNovo.csv"
    _write_csv(csv, "prediction,log_probs", ["PEPTIDE,0.95", "PEPTIDER,0.63"])
    assert _calculate_peptide_confidence(str(csv), 2).tolist() == [0.95, 0.63]


def test_native_scores_are_not_clipped_to_a_probability_range(tmp_path):
    csv = tmp_path / "native.csv"
    _write_csv(csv, "prediction,score", ["PEPTIDE,2.5", "PEPTIDER,-110"])
    assert _calculate_peptide_confidence(str(csv), 2).tolist() == [2.5, -110.0]


@pytest.mark.parametrize("raw", ['"[-1, null]"', "\"[-1, 'broken']\"", "broken", '"[0.1]"'])
def test_malformed_tokens_do_not_fall_back_to_valid_scalar_scores(tmp_path, raw):
    csv = tmp_path / "bad.csv"
    _write_csv(csv, "predictions,log_probs,token_log_probs", [f"PEPTIDE,-2,{raw}"])
    with pytest.raises(ValueError):
        _calculate_peptide_confidence(str(csv), 1)


def test_malformed_scalar_does_not_disable_confidence_for_other_rows(tmp_path):
    csv = tmp_path / "bad.csv"
    _write_csv(csv, "prediction,score", ["PEPTIDE,0.9", "PEPTIDER,5.17;5.20;4.56"])
    with pytest.raises(ValueError):
        _calculate_peptide_confidence(str(csv), 2)


def test_native_and_log_units_cannot_be_mixed_across_rows(tmp_path):
    csv = tmp_path / "mixed.csv"
    _write_csv(csv, "prediction,log_probs,score", ["PEPTIDE,-2,0.9", "PEPTIDER,,0.8"])
    with pytest.raises(ValueError):
        _calculate_peptide_confidence(str(csv), 2)


def test_explicit_abstention_stays_blank_with_missing_confidence(tmp_path):
    csv = tmp_path / "empty.csv"
    _write_csv(csv, "prediction,log_probs,score", ["PEPTIDE,-2,0.9", ",,0.8"])
    loaded = _load_instanovo_predictions_helper(str(csv), "prediction")
    assert loaded.sequences == ["PEPTIDE", ""]
    assert loaded.confidence[0] == -2
    assert math.isnan(loaded.confidence[1])


def test_negative_infinity_is_bottom_rank_not_missing_confidence(tmp_path):
    csv = tmp_path / "bottom.csv"
    _write_csv(csv, "prediction,log_probs", ["PEPTIDE,-inf", "PEPTIDER,-111"])
    confidence = _calculate_peptide_confidence(str(csv), 2)
    assert confidence[0] == -math.inf
    assert confidence[0] < confidence[1]


def test_no_score_column_returns_none(tmp_path):
    csv = tmp_path / "bare.csv"
    _write_csv(csv, "sequence", ["PEPTIDE", "PEPTIDER"])
    assert _calculate_peptide_confidence(str(csv), 2) is None
