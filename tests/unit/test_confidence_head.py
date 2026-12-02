import math

import pandas as pd
import pytest
import torch
from typer.testing import CliRunner

from alphanovo.cli.confidence_head import app
from alphanovo.model.confidence_head import FEATURE_NAMES, ConfidenceHead, candidate_features, cut_list_features, fit
from alphanovo.tokenizers import Alphabet


@pytest.fixture
def alphabet() -> Alphabet:
    return Alphabet()


@pytest.fixture
def decode(alphabet: Alphabet) -> dict:
    """One spectrum, three candidates: a peptide, its leucine spelling, and one with another residue mass."""

    def tokens(peptide: str) -> list[int]:
        return [alphabet.cls_idx, *[alphabet.tok_to_idx[residue] for residue in peptide], alphabet.eos_idx, 0]

    prediction = torch.tensor([[tokens("PEPTIDEK"), tokens("PEPTLDEK"), tokens("PEPSIDEK")]])
    probabilities = [0.0, 0.995, 0.995, 0.4, 0.995, 0.995, 0.995, 0.995, 0.995, 0.99, 0.0]
    charge = torch.tensor([2.0])
    return {
        "prediction": prediction,
        "conf": torch.tensor([[0.9, 0.8, 0.7 - 1.0]]),
        "token_scores": torch.tensor([probabilities] * 3).unsqueeze(0),
        "charge": charge,
        "precursor_mz": alphabet.calc_mass_batch_from_tokens(prediction[0, :1], charge),
    }


def feature(features: torch.Tensor, name: str) -> list[float]:
    return features[0, :, FEATURE_NAMES.index(name)].tolist()


def test_candidate_features_read_the_decode_output(alphabet: Alphabet, decode: dict) -> None:
    features = candidate_features(**decode, alphabet=alphabet, isotope_error_range=(0, 1))

    scored = [0.995] * 7 + [0.4, 0.99]
    assert feature(features, "matches_precursor") == [1.0, 1.0, 0.0]
    assert feature(features, "score_without_precursor_penalty") == pytest.approx([0.9, 0.8, 0.7])
    assert feature(features, "mean_log_probability")[0] == pytest.approx(sum(math.log(p) for p in scored) / len(scored))
    assert feature(features, "tokens_below_0.5")[0] == pytest.approx(1 / 9)
    assert feature(features, "is_best_candidate") == [1.0, 0.0, 0.0]
    assert feature(features, "candidate_rank") == pytest.approx([0.0, 1 / 3, 2 / 3])
    assert feature(features, "n_residues")[0] == pytest.approx(8 / 20)
    # The leucine spelling is the same answer, so the alternative to the first candidate is the third.
    assert feature(features, "has_lower_ranked_alternative") == [1.0, 1.0, 0.0]
    assert feature(features, "score_gap_to_alternative")[0] == pytest.approx(0.9 - (0.7 - 1.0))
    assert feature(features, "precursor_error")[0] == pytest.approx(0.0, abs=1e-3)
    assert feature(features, "precursor_isotope")[0] == 0.0


@pytest.mark.parametrize(("n_candidates", "described"), [(2, 2), (4, 3)])
def test_confidence_reads_the_best_candidates_of_any_decode(
    alphabet: Alphabet, decode: dict, tmp_path, n_candidates: int, described: int
) -> None:
    head = ConfidenceHead(torch.zeros(len(FEATURE_NAMES)), torch.ones(len(FEATURE_NAMES)), n_candidates)
    torch.save(head.state_dict(), tmp_path / "head.pt")

    confidence = ConfidenceHead.load(tmp_path / "head.pt").confidence(
        **decode, alphabet=alphabet, isotope_error_range=(0, 1)
    )

    assert confidence.shape == (1, 3)
    assert ((confidence[0, :described] > 0) & (confidence[0, :described] < 1)).all()
    assert confidence[0, described:].isnan().all()


def test_cut_list_features_describe_every_shorter_list(alphabet: Alphabet, decode: dict) -> None:
    features, rank = cut_list_features(**decode, alphabet=alphabet, isotope_error_range=(0, 1))

    assert rank.tolist() == [0, 0, 1, 0, 1, 2]
    assert features.shape == (1, 6, len(FEATURE_NAMES))
    # Alone in its list, the first candidate has no alternative; the third candidate supplies one in the full list.
    assert feature(features, "has_lower_ranked_alternative") == [0.0, 0.0, 0.0, 1.0, 1.0, 0.0]


def test_fit_learns_what_the_score_misses() -> None:
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(4000, 2, len(FEATURE_NAMES), generator=generator)
    correct = features[..., FEATURE_NAMES.index("tokens_below_0.99")] < 0
    validation = torch.arange(4000) % 5 == 0

    head, _ = fit(features, correct, validation, n_candidates=2)

    with torch.no_grad():
        logits = head(features[validation])
    assert ((logits > 0) == correct[validation]).float().mean() > 0.95


@pytest.mark.parametrize(("asked", "described"), [("2", 2), ("5", 3)])
def test_fit_command_writes_a_head_for_the_decode(alphabet: Alphabet, tmp_path, asked: str, described: int) -> None:
    residues = "ACDEFGHKLMNPQRSTVWY"
    rows = []
    for spectrum in range(40):
        peptide = [alphabet.tok_to_idx[residues[(spectrum + offset) % len(residues)]] for offset in range(8)]
        truth = [alphabet.cls_idx, *peptide, alphabet.eos_idx]
        charge = torch.tensor([2.0])
        precursor_mz = float(alphabet.calc_mass_batch_from_tokens(torch.tensor([truth]), charge)[0])
        for rank in range(3):
            candidate = [truth[0], *peptide[rank:], *peptide[:rank], truth[-1]]
            rows.append(
                {
                    "truth": truth,
                    "prec_charge": 2.0,
                    "prec_mz": precursor_mz,
                    "peptide_prediction": candidate,
                    "score": 0.9 - 0.2 * rank,
                    "spec_idx": spectrum,
                    "aa_scores": [0.0] + [0.95 - 0.1 * rank] * 9,
                    "beam_rank": rank,
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / "predictions.csv", index=False)

    result = CliRunner().invoke(
        app, [str(tmp_path / "predictions.csv"), "--output", str(tmp_path / "head.pt"), "--n-candidates", asked]
    )

    assert result.exit_code == 0, result.output
    assert int(ConfidenceHead.load(tmp_path / "head.pt").n_candidates) == described
