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


def _peptide_tokens_and_mz(batch_converter, peptide: str, charge: int) -> tuple[torch.Tensor, float]:
    _, tokens = batch_converter({"sequence": [peptide], "mods": [""], "mod_sites": [""]})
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
def test_update_rejects_bad_charge(batch_converter, prec_charge) -> None:
    tokens, mz = _peptide_tokens_and_mz(batch_converter, "PEPTIDE", 2)
    metric = _match_rate_metric("ppm")
    with pytest.raises(ValueError, match="Precursor charge must be finite and positive"):
        metric.update(tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=prec_charge)


@pytest.mark.parametrize("prec_mz", [torch.tensor([0.0]), torch.tensor([float("nan")]), torch.tensor([float("inf")])])
def test_update_rejects_bad_mz(batch_converter, prec_mz) -> None:
    tokens, _ = _peptide_tokens_and_mz(batch_converter, "PEPTIDE", 2)
    metric = _match_rate_metric("ppm")
    with pytest.raises(ValueError, match="Precursor mz must be finite and positive"):
        metric.update(tokens, tokens, prec_mz=prec_mz, prec_charge=torch.tensor([2.0]))


@pytest.mark.parametrize(
    ("column", "value", "error", "match"),
    [
        (0, float("nan"), IsolationWindowMissing, "must not contain NaN"),
        (1, float("inf"), IsolationWindowInvalid, "must not contain infinite"),
        (1, -0.4, IsolationWindowInvalid, "offsets must be non-negative"),
    ],
    ids=["nan", "infinite", "negative_offset"],
)
def test_update_rejects_invalid_isolation_window(batch_converter, column, value, error, match) -> None:
    tokens, mz = _peptide_tokens_and_mz(batch_converter, "PEPTIDE", 2)
    window = [mz, 0.4, 0.6]
    window[column] = value
    values = torch.tensor([window])
    with pytest.raises(error, match=match):
        _match_rate_metric("window").update(
            tokens,
            tokens,
            prec_mz=torch.tensor([mz]),
            prec_charge=torch.tensor([2.0]),
            isolation_windows=values,
        )


@pytest.mark.parametrize(
    ("match_mode", "precursor_offset", "window_offset", "window_width", "expected"),
    [
        ("ppm", 0.0, None, None, 1.0),
        ("ppm", 5.0, None, None, 0.0),
        ("window", 0.0, 0.0, 0.5, 1.0),
        ("window", 0.0, 10.0, 0.1, 0.0),
    ],
    ids=["ppm_match", "ppm_no_match", "window_match", "window_no_match"],
)
def test_precursor_match_rate(
    batch_converter,
    match_mode,
    precursor_offset,
    window_offset,
    window_width,
    expected,
) -> None:
    tokens, mz = _peptide_tokens_and_mz(batch_converter, "PEPTIDE", 2)
    isolation_windows = (
        None if window_offset is None else torch.tensor([[mz + window_offset, window_width, window_width]])
    )
    metric = _match_rate_metric(match_mode)
    metric.update(
        tokens,
        tokens,
        prec_mz=torch.tensor([mz + precursor_offset]),
        prec_charge=torch.tensor([2]),
        isolation_windows=isolation_windows,
    )
    assert metric.compute().item() == expected


def test_window_mode_without_windows_raises(batch_converter) -> None:
    """Window mode with no per-spectrum windows fails loudly (no fabrication)."""
    tokens, mz = _peptide_tokens_and_mz(batch_converter, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    with pytest.raises(IsolationWindowMissing):
        metric.update(tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=torch.tensor([2]))
