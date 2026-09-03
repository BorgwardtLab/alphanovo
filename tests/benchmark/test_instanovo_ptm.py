"""Regression tests for PTM-drop counting in convert_instanovo_to_casanovo_format."""

from external_model_evals.eval_instanovo_predictions import convert_instanovo_to_casanovo_format


def test_known_ptms_converted_correctly():
    sequences = ["PEPC[UNIMOD:4]TIDE", "M[UNIMOD:35]PEPTIDE"]
    converted, stats = convert_instanovo_to_casanovo_format(sequences)
    assert converted[0] == "PEPC+57.021TIDE"
    assert converted[1] == "M+15.995PEPTIDE"
    assert stats["n_predictions_altered"] == 0
    assert stats["n_unknown_mod_occurrences"] == 0


def test_unknown_ptm_counted():
    sequences = ["PEPK[UNIMOD:121]TIDE"]
    converted, stats = convert_instanovo_to_casanovo_format(sequences)
    assert len(converted) == 1
    assert converted[0] == "PEPK[UNIMOD:121]TIDE"
    assert stats["n_predictions_altered"] == 1
    assert stats["n_unknown_mod_occurrences"] == 1


def test_mixed_known_and_unknown_ptms():
    sequences = [
        "PEPC[UNIMOD:4]TIDE",
        "S[UNIMOD:999]EQ",
        "M[UNIMOD:35]PEPTIDE",
        "PEP[UNIMOD:42]K[UNIMOD:99]",
    ]
    converted, stats = convert_instanovo_to_casanovo_format(sequences)
    assert converted[0] == "PEPC+57.021TIDE"
    assert converted[2] == "M+15.995PEPTIDE"
    assert stats["n_predictions_altered"] == 2
    assert stats["n_unknown_mod_occurrences"] == 3


def test_empty_sequences_no_error():
    converted, stats = convert_instanovo_to_casanovo_format([])
    assert converted == []
    assert stats["n_predictions_altered"] == 0
    assert stats["n_unknown_mod_occurrences"] == 0


def test_no_modifications_unchanged():
    sequences = ["PEPTIDE", "ACDEFGH"]
    converted, stats = convert_instanovo_to_casanovo_format(sequences)
    assert converted == ["PEPTIDE", "ACDEFGH"]
    assert stats["n_predictions_altered"] == 0
    assert stats["n_unknown_mod_occurrences"] == 0
