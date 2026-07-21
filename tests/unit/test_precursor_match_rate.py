"""Tests for the PrecursorMatchRate metric."""

import pytest
import torch

from alphanovo.errors import IsolationWindowInvalid, IsolationWindowMissing
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import PrecursorMatchRate

alphabet = Alphabet()


def _match_rate_metric(match_mode: str) -> PrecursorMatchRate:
    return PrecursorMatchRate(
        alphabet,
        match_mode=match_mode,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
    )


def _peptide_tokens_and_mz(encode_peptides, peptide: str, charge: int) -> tuple[torch.Tensor, float]:
    tokens = encode_peptides([peptide])
    mz = float(alphabet.calc_mass_batch_from_tokens(tokens, torch.tensor([float(charge)])).item())
    return tokens, mz


def test_isolation_windows_required_flag() -> None:
    assert _match_rate_metric("ppm").isolation_windows_required is False
    assert _match_rate_metric("window").isolation_windows_required is True


def test_unsupported_match_mode_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="supports 'ppm' or 'window'"):
        _match_rate_metric("bogus")


def test_count_zero_returns_nan() -> None:
    assert torch.isnan(_match_rate_metric("ppm").compute())


@pytest.mark.parametrize("prec_charge", [torch.tensor([0.0]), torch.tensor([-2.0]), torch.tensor([float("nan")])])
def test_update_rejects_bad_charge(encode_peptides, prec_charge) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("ppm")
    with pytest.raises(ValueError, match="Precursor charge must be finite and positive"):
        metric.update(tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=prec_charge)


@pytest.mark.parametrize("prec_mz", [torch.tensor([0.0]), torch.tensor([float("nan")]), torch.tensor([float("inf")])])
def test_update_rejects_bad_mz(encode_peptides, prec_mz) -> None:
    tokens, _ = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("ppm")
    with pytest.raises(ValueError, match="Precursor mz must be finite and positive"):
        metric.update(tokens, tokens, prec_mz=prec_mz, prec_charge=torch.tensor([2.0]))


def test_update_rejects_nan_isolation_window(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    windows = torch.tensor([[mz, float("nan"), 0.6]])
    with pytest.raises(IsolationWindowMissing, match="isolation_windows must not contain NaN values"):
        metric.update(
            tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=torch.tensor([2.0]), isolation_windows=windows
        )


def test_update_rejects_infinite_isolation_window(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    windows = torch.tensor([[mz, float("inf"), 0.6]])
    with pytest.raises(IsolationWindowInvalid, match="isolation_windows must not contain infinite values"):
        metric.update(
            tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=torch.tensor([2.0]), isolation_windows=windows
        )


def test_update_rejects_negative_isolation_window_offset(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    windows = torch.tensor([[mz, -0.4, 0.6]])
    with pytest.raises(IsolationWindowInvalid, match="isolation-window offsets must be non-negative"):
        metric.update(
            tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=torch.tensor([2.0]), isolation_windows=windows
        )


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


def test_window_mode_without_windows_raises(encode_peptides) -> None:
    """Window mode with no per-spectrum windows fails loudly (no fabrication)."""
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    with pytest.raises(IsolationWindowMissing):
        metric.update(tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=torch.tensor([2]))
