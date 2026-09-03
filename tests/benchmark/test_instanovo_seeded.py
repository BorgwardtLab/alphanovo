import random

import numpy as np
import pytest
import torch

from experiments.benchmark import instanovo_seeded


def test_seed_everything_repeats_all_rng_states():
    instanovo_seeded._seed_everything(101)
    first_python = random.getstate()
    first_numpy = np.random.get_state()  # noqa: NPY002 - verifies the upstream global RNG
    first_torch = torch.get_rng_state()

    instanovo_seeded._seed_everything(101)
    second_numpy = np.random.get_state()  # noqa: NPY002 - verifies the upstream global RNG

    assert random.getstate() == first_python
    assert first_numpy[0] == second_numpy[0]
    assert np.array_equal(first_numpy[1], second_numpy[1])
    assert first_numpy[2:] == second_numpy[2:]
    assert torch.equal(torch.get_rng_state(), first_torch)


def test_main_requires_explicit_seed(monkeypatch):
    monkeypatch.delenv("INSTANOVO_SEED", raising=False)

    with pytest.raises(RuntimeError, match="INSTANOVO_SEED is required"):
        instanovo_seeded.main()


def test_main_rejects_non_integer_seed(monkeypatch):
    monkeypatch.setenv("INSTANOVO_SEED", "random")

    with pytest.raises(ValueError, match="must be an integer"):
        instanovo_seeded.main()


def test_knapsack_filter_returns_no_tokens_for_an_empty_chart_interval():
    decoder = type("Decoder", (), {"chart": torch.zeros((5, 2), dtype=torch.bool), "mass_scale": 1.0})()

    result = instanovo_seeded._filter_knapsack_allow_empty(
        decoder,
        remaining_mass=torch.tensor([10.0]),
        mass_target_delta=torch.tensor([0.0]),
        mass_target_expanded=torch.tensor([0.0]),
    )

    assert torch.equal(result, torch.zeros((1, 2), dtype=torch.bool))


def test_knapsack_filter_preserves_instanovo_1_2_2_nonempty_behavior():
    chart = torch.tensor(
        [
            [False, False],
            [False, False],
            [True, False],
            [False, False],
            [False, True],
        ]
    )
    decoder = type("Decoder", (), {"chart": chart, "mass_scale": 1.0})()

    result = instanovo_seeded._filter_knapsack_allow_empty(
        decoder,
        remaining_mass=torch.tensor([2.0, 10.0]),
        mass_target_delta=torch.tensor([0.0, 0.0]),
        mass_target_expanded=torch.tensor([0.0, 0.0]),
    )

    assert torch.equal(result, torch.tensor([[True, False], [False, True]]))
