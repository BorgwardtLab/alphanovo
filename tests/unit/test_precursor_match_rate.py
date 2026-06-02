"""Tests for the dual-mode PrecursorMatchRate metric (``match_rate_ppm`` / ``match_rate_window``)."""

import pytest
import torch

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import PrecursorMatchRate

alphabet = Alphabet()


def _match_rate_metric(match_mode: str, *, isolation_window_width: float = 1.4) -> PrecursorMatchRate:
    return PrecursorMatchRate(
        alphabet,
        match_mode=match_mode,
        precursor_mass_tol=50.0,
        isolation_window_width=isolation_window_width,
        isotope_error_range=(0, 1),
    )


def _peptide_tokens_and_mz(encode_peptides, peptide: str, charge: int) -> tuple[torch.Tensor, float]:
    tokens = encode_peptides([peptide])
    mz = float(alphabet.calc_mass_batch_from_tokens(tokens, torch.tensor([float(charge)])).item())
    return tokens, mz


def test_isolation_windows_required_flag() -> None:
    assert _match_rate_metric("ppm").isolation_windows_required is False
    assert _match_rate_metric("window").isolation_windows_required is True


def test_no_penalty_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="supports 'ppm' or 'window'"):
        _match_rate_metric("no_penalty")


def test_count_zero_returns_nan() -> None:
    assert torch.isnan(_match_rate_metric("ppm").compute())


def test_ppm_match_within_tolerance(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("ppm")
    metric.update(tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=torch.tensor([2]))
    assert metric.compute().item() == 1.0


def test_ppm_no_match_outside_tolerance(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("ppm")
    metric.update(tokens, tokens, prec_mz=torch.tensor([mz + 5.0]), prec_charge=torch.tensor([2]))
    assert metric.compute().item() == 0.0


def test_window_match_with_per_spectrum_window(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    metric.update(
        tokens,
        tokens,
        prec_mz=torch.tensor([mz]),
        prec_charge=torch.tensor([2]),
        isolation_windows=torch.tensor([[mz, 0.5, 0.5]]),
    )
    assert metric.compute().item() == 1.0


def test_window_no_match_outside_per_spectrum_window(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    metric.update(
        tokens,
        tokens,
        prec_mz=torch.tensor([mz]),
        prec_charge=torch.tensor([2]),
        isolation_windows=torch.tensor([[mz + 10.0, 0.1, 0.1]]),
    )
    assert metric.compute().item() == 0.0


def test_window_none_falls_back_to_fixed_width(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    inside = _match_rate_metric("window", isolation_window_width=2.0)
    inside.update(tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=torch.tensor([2]))
    assert inside.compute().item() == 1.0

    outside = _match_rate_metric("window", isolation_window_width=2.0)
    outside.update(tokens, tokens, prec_mz=torch.tensor([mz + 5.0]), prec_charge=torch.tensor([2]))
    assert outside.compute().item() == 0.0
