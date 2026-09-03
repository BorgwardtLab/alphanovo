"""Peptide-confidence extraction for the InstaNovo-family scorer.

The instanovo scoring subcommand is shared by InstaNovo, InstaNovo+, ContraNovo,
RefineNovo and RNoVA. Each writes its per-spectrum score under a different
column, so the loader must pull a usable peptide-level confidence from whichever
column is present (or fall back to ``None``) so the unbatched
``mass_precision_recall`` metric is reported for every model.
"""

import math

from external_model_evals.eval_instanovo_predictions import _calculate_peptide_confidence


def _write_csv(path, header, rows):
    lines = [header]
    lines.extend(rows)
    path.write_text("\n".join(lines) + "\n")


def test_confidence_from_peptide_log_probs(tmp_path):
    """InstaNovo / InstaNovo+ ``log_probs`` (summed log-prob) map to exp() probabilities."""
    csv = tmp_path / "InstaNovo.csv"
    _write_csv(csv, "predictions,log_probs", ["PEPTIDE,-0.5", "PEPTIDER,-2.0"])

    conf = _calculate_peptide_confidence(str(csv), num_sequences=2)

    assert conf is not None
    assert math.isclose(conf[0].item(), math.exp(-0.5), rel_tol=1e-5)
    assert math.isclose(conf[1].item(), math.exp(-2.0), rel_tol=1e-5)
    # Probabilities in (0, 1] never fall below the threshold-0 gate.
    assert bool((conf > 0).all())


def test_blank_token_log_probs_fall_back_to_peptide_log_probs(tmp_path):
    """InstaNovo+ blank token scores must not mask its scalar peptide score."""
    csv = tmp_path / "InstaNovoPlus.csv"
    _write_csv(
        csv,
        "predictions,log_probs,token_log_probs",
        ["PEPTIDE,-0.5,", "PEPTIDER,-2.0,"],
    )

    conf = _calculate_peptide_confidence(str(csv), num_sequences=2)

    assert conf is not None
    assert math.isclose(conf[0].item(), math.exp(-0.5), rel_tol=1e-5)
    assert math.isclose(conf[1].item(), math.exp(-2.0), rel_tol=1e-5)


def test_positive_log_probs_are_native_peptide_probabilities(tmp_path):
    """pi-HelixNovo's native p score is preserved instead of exponentiated."""
    csv = tmp_path / "PiHelixNovo.csv"
    _write_csv(csv, "prediction,log_probs", ["PEPTIDE,0.95", "PEPTIDER,0.63"])

    conf = _calculate_peptide_confidence(str(csv), num_sequences=2)

    assert conf is not None
    assert math.isclose(conf[0].item(), 0.95, rel_tol=1e-5)
    assert math.isclose(conf[1].item(), 0.63, rel_tol=1e-5)


def test_confidence_from_peptide_probability(tmp_path):
    """ContraNovo / RefineNovo scalar ``score`` is a probability used directly."""
    csv = tmp_path / "ContraNovo.csv"
    _write_csv(csv, "prediction,score", ["PEPTIDE,0.999", "PEPTIDER,0.25"])

    conf = _calculate_peptide_confidence(str(csv), num_sequences=2)

    assert conf is not None
    assert math.isclose(conf[0].item(), 0.999, rel_tol=1e-5)
    assert math.isclose(conf[1].item(), 0.25, rel_tol=1e-5)


def test_negative_native_peptide_score_is_preserved(tmp_path):
    """ContraNovo's precursor penalty may make a valid peptide score negative."""
    csv = tmp_path / "ContraNovo.csv"
    _write_csv(csv, "prediction,score", ["PEPTIDE,0.9", "PEPTIDER,-0.2"])

    conf = _calculate_peptide_confidence(str(csv), num_sequences=2)

    assert conf is not None
    assert math.isclose(conf[0].item(), 0.9, rel_tol=1e-5)
    assert math.isclose(conf[1].item(), -0.2, rel_tol=1e-5)


def test_per_token_score_string_is_rejected(tmp_path):
    """RNoVA's semicolon-delimited per-token ``score`` is not a peptide confidence.

    It must be rejected (``None``) rather than mis-parsed; the unbatched metric
    still computes because it counts every prediction when confidence is absent.
    """
    csv = tmp_path / "RNoVA.csv"
    _write_csv(csv, "sequence,score", ["PEPTIDE,5.17;5.20;4.56", "PEPTIDER,2.89;-0.46;-1.64"])

    conf = _calculate_peptide_confidence(str(csv), num_sequences=2)

    assert conf is None


def test_no_score_column_returns_none(tmp_path):
    """A prediction file without any usable score column yields ``None``."""
    csv = tmp_path / "bare.csv"
    _write_csv(csv, "sequence", ["PEPTIDE", "PEPTIDER"])

    assert _calculate_peptide_confidence(str(csv), num_sequences=2) is None
