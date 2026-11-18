import pytest
import torch

from alphanovo.model.mixins import DistributedEvalMixin
from alphanovo.model.outputs import InferenceOutput
from alphanovo.tokenizers import Alphabet


class _DummyTrainer:
    def __init__(self, *, world_size: int = 1, global_rank: int = 0) -> None:
        self.world_size = world_size
        self.global_rank = global_rank


class _DummyMetric(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.update_calls = 0
        self.compute_calls = 0
        self.reset_calls = 0

    @property
    def conf_required(self) -> bool:  # matches DeNovoModel._log_metrics interface
        return False

    @property
    def prec_mz_required(self) -> bool:
        return False

    @property
    def prec_charge_required(self) -> bool:
        return False

    @property
    def isolation_windows_required(self) -> bool:
        return False

    def update(self, *_args, **_kwargs) -> None:
        self.update_calls += 1

    def compute(self) -> torch.Tensor:
        self.compute_calls += 1
        return torch.tensor(1.0)

    def reset(self) -> None:
        self.reset_calls += 1


class _DummyEvalModule(torch.nn.Module, DistributedEvalMixin):
    def __init__(self, *, owned_any: bool) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.trainer = _DummyTrainer(world_size=4, global_rank=0)
        self.alphabet = Alphabet()
        self._owned_any = owned_any
        self.logged: dict[str, list[torch.Tensor]] = {}

    def _compute_ownership_mask(self, local_spec_idx: torch.Tensor) -> torch.Tensor:
        return (
            torch.ones(len(local_spec_idx), dtype=torch.bool)
            if self._owned_any
            else torch.zeros(len(local_spec_idx), dtype=torch.bool)
        )

    def log(self, name: str, value: torch.Tensor, **_kwargs) -> None:  # type: ignore[override]
        self.logged.setdefault(name, []).append(value.detach().clone())

    def log_dict(self, values: dict[str, torch.Tensor], **_kwargs) -> None:  # type: ignore[override]
        for k, v in values.items():
            self.log(k, v)


def _make_outputs() -> list[dict[str, torch.Tensor]]:
    # Two local samples, fixed lengths (avoids padding complexity in this unit test)
    return [
        {
            "spec_idx": torch.tensor([0, 1], dtype=torch.long),
            "prediction": torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long),
            "gt_tokens": torch.tensor([[1, 2, 3], [4, 0, 0]], dtype=torch.long),
            "prec_mz": torch.tensor([500.0, 600.0], dtype=torch.float),
            "prec_charge": torch.tensor([2, 3], dtype=torch.long),
            "conf": torch.tensor([0.9, 0.1], dtype=torch.float),
            "isolation_windows": torch.tensor([[500.0, 0.5, 0.5], [600.0, 0.5, 0.5]], dtype=torch.float),
        }
    ]


def test_process_epoch_end_calls_compute_even_when_no_owned_samples() -> None:
    module = _DummyEvalModule(owned_any=False)
    metric = _DummyMetric()
    metrics = torch.nn.ModuleDict({"val/dummy": metric})
    outputs_list = _make_outputs()

    module._process_epoch_end(outputs_list, metrics, "val")

    assert metric.update_calls == 0
    assert metric.compute_calls == 1
    assert metric.reset_calls == 1
    assert outputs_list == []
    assert "val/dummy" in module.logged


def test_process_epoch_end_updates_when_owned_samples_exist() -> None:
    module = _DummyEvalModule(owned_any=True)
    metric = _DummyMetric()
    metrics = torch.nn.ModuleDict({"val/dummy": metric})
    outputs_list = _make_outputs()

    module._process_epoch_end(outputs_list, metrics, "val")

    assert metric.update_calls == 1
    assert metric.compute_calls == 1
    assert metric.reset_calls == 1
    assert outputs_list == []
    assert "val/dummy" in module.logged


@pytest.mark.parametrize("num_beams", [1, 2])
def test_store_eval_outputs_selects_top_constrained_beam(num_beams: int) -> None:
    module = _DummyEvalModule(owned_any=True)
    prediction = torch.tensor(module.alphabet.encode("ACDEFGHIKLMN", "", "")[: 2 * num_beams * 3]).reshape(
        2, num_beams, 3
    )
    confidence = torch.arange(2 * num_beams, dtype=torch.float32).reshape(2, num_beams)
    output = InferenceOutput(
        prediction=prediction,
        conf=confidence,
        gt_tokens=torch.tensor([[1, 2, 3], [4, 5, 0]]),
        precursors=torch.tensor([[1000.0, 2.0, 501.0], [1200.0, 3.0, 401.0]]),
        spec_idx=torch.tensor([0, 1]),
    )
    stored: list[dict[str, torch.Tensor]] = []

    module._store_eval_outputs(stored, output, module._eval_batch_metadata(output))

    torch.testing.assert_close(stored[0]["prediction"], prediction[:, 0])
    torch.testing.assert_close(stored[0]["conf"], confidence[:, 0])


def test_stored_eval_records_share_batch_metadata_tensors() -> None:
    module = _DummyEvalModule(owned_any=True)
    output = InferenceOutput(
        prediction=torch.arange(6).reshape(2, 3),
        conf=torch.ones(2),
        gt_tokens=torch.tensor([[1, 2, 3], [4, 5, 0]]),
        precursors=torch.tensor([[1000.0, 2.0, 501.0], [1200.0, 3.0, 401.0]]),
        spec_idx=torch.tensor([0, 1]),
    )
    metadata = module._eval_batch_metadata(output)
    stored: list[dict[str, torch.Tensor]] = []
    module._store_eval_outputs(stored, output, metadata)
    module._store_eval_outputs(stored, output, metadata)

    for key in ("spec_idx", "gt_tokens", "prec_mz", "prec_charge", "isolation_windows"):
        assert stored[0][key] is stored[1][key]
    torch.testing.assert_close(stored[0]["gt_tokens"], output.gt_tokens)
    torch.testing.assert_close(stored[0]["prec_mz"], output.precursors[:, 2])
    torch.testing.assert_close(stored[0]["prec_charge"], output.precursors[:, 1])


class _DummyWindowMetric(_DummyMetric):
    def __init__(self) -> None:
        super().__init__()
        self.received_isolation_windows: torch.Tensor | None = None

    @property
    def isolation_windows_required(self) -> bool:
        return True

    def update(self, *_args, isolation_windows=None, **_kwargs) -> None:
        super().update()
        self.received_isolation_windows = isolation_windows


def test_process_epoch_end_passes_isolation_windows_to_window_metric() -> None:
    module = _DummyEvalModule(owned_any=True)
    metric = _DummyWindowMetric()
    metrics = torch.nn.ModuleDict({"val/match_rate_window": metric})
    outputs_list = _make_outputs()
    expected = outputs_list[0]["isolation_windows"].clone()

    module._process_epoch_end(outputs_list, metrics, "val")

    assert metric.update_calls == 1
    assert metric.received_isolation_windows is not None
    torch.testing.assert_close(metric.received_isolation_windows, expected)
