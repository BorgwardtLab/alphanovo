import torch

from alphanovo.tokenizers import Alphabet
from external_model_evals.external_model_helpers import calculate_metrics


def test_calculate_metrics_defaults_to_ppm_without_isolation_windows() -> None:
    alphabet = Alphabet()
    tokens = torch.tensor([[alphabet.cls_idx, 6, alphabet.eos_idx]])

    results = calculate_metrics(
        tokens,
        tokens,
        alphabet,
        prec_mz=torch.tensor([500.0]),
        prec_charge=torch.tensor([2]),
    )

    assert "test/f1" in results
    assert "test/match_rate_window" not in results
