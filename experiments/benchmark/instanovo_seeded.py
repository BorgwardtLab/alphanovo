"""Deterministically seed and invoke the upstream InstaNovo CLI."""

from __future__ import annotations

import os
import random
from typing import Protocol

import numpy as np
import torch


class _KnapsackDecoder(Protocol):
    chart: torch.Tensor
    mass_scale: float


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - upstream inference may consume NumPy's global RNG
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _filter_knapsack_allow_empty(
    self: _KnapsackDecoder,
    remaining_mass: torch.Tensor,
    mass_target_delta: torch.Tensor,
    mass_target_expanded: torch.Tensor,
) -> torch.Tensor:
    """Run InstaNovo 1.2.2's filter while allowing an empty mass interval."""
    del mass_target_expanded
    self.chart = self.chart.to(remaining_mass.device)
    vocab_size = self.chart.shape[1]

    lower_bound = ((remaining_mass - mass_target_delta).unsqueeze(1) * self.mass_scale).round().long()
    upper_bound = ((remaining_mass + mass_target_delta).unsqueeze(1) * self.mass_scale).round().long()
    lower_bound = lower_bound.clamp(min=0)
    upper_bound = upper_bound.clamp(min=0, max=self.chart.shape[0] - 1)

    max_span = max(0, int((upper_bound - lower_bound + 1).max().item()))
    span_indices = torch.arange(max_span, device=remaining_mass.device).view(1, 1, -1)
    mass_indices = (lower_bound.unsqueeze(-1) + span_indices).clamp(0, self.chart.shape[0] - 1)
    span_lengths = (upper_bound - lower_bound + 1).unsqueeze(-1)
    # Preserve the 1.2.2 mask exactly; this benchmark patch changes only the
    # previously crashing all-empty interval.
    span_mask = span_indices - lower_bound.unsqueeze(-1) < span_lengths
    chart_values = self.chart[mass_indices, torch.arange(vocab_size).view(1, -1, 1)]
    return (chart_values & span_mask).any(dim=-1)


def main() -> None:
    """Seed every inference RNG and invoke InstaNovo's Typer application."""
    seed_text = os.environ.get("INSTANOVO_SEED")
    if seed_text is None:
        raise RuntimeError("INSTANOVO_SEED is required")
    try:
        seed = int(seed_text)
    except ValueError as error:
        raise ValueError(f"INSTANOVO_SEED must be an integer, got {seed_text!r}") from error
    if seed < 0:
        raise ValueError(f"INSTANOVO_SEED must be non-negative, got {seed}")

    _seed_everything(seed)
    print(f"InstaNovo inference seed: {seed}", flush=True)

    from instanovo.inference.knapsack_beam_search import KnapsackBeamSearchDecoder

    KnapsackBeamSearchDecoder._filter_knapsack = _filter_knapsack_allow_empty

    from instanovo.cli import combined_cli

    combined_cli()


if __name__ == "__main__":
    main()
