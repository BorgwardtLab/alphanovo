"""Regressions for measuring successful updates separately from native shutdown."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from instanovo.common.utils import TrainingState
from omegaconf import OmegaConf

SPEC = importlib.util.spec_from_file_location(
    "trial_timing_runner", Path(__file__).parents[1] / "train_trial.py"
)
assert SPEC is not None
assert SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


def simulate_native_train(trainer) -> None:
    """Perform real CPU Adam updates, then simulate a fixed shutdown delay."""
    trainer.model.train()
    optimizer = trainer.setup_optimizer()
    for _ in range(3):
        trainer.clock.now += 1.0
        loss = trainer.model.head(torch.ones(2, 1)).sum()
        trainer.observations.append(
            {
                "loss": float(loss.detach()),
                "examples": 2,
                "successful_updates_before": trainer.successful_updates,
                "optimizer_update_applied": False,
            }
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        trainer.training_state.step()
    trainer.clock.now += 5.0
    trainer.checkpoint_seconds = 1.0


def test_shutdown_does_not_change_update_throughput(monkeypatch, tmp_path) -> None:
    """Include measured loading/updates while excluding terminal serialization and teardown."""
    trainer = object.__new__(RUNNER.TrialTrainer)
    trainer.config = OmegaConf.create(
        {
            "learning_rate": 5e-5,
            "weight_decay": 0.0,
            "trial": {
                "warmup_steps": 1,
                "measure_steps": 2,
                "progress_interval": 10,
                "output_dir": str(tmp_path),
            },
        }
    )
    trainer.model = torch.nn.Module()
    trainer.model.head = torch.nn.Linear(1, 1)
    trainer.accelerator = SimpleNamespace(
        device=torch.device("cuda"), unwrap_model=lambda model: model
    )
    trainer._training_state = TrainingState()
    trainer.observations = []
    trainer.successful_updates = 0
    trainer.measured_start = None
    trainer.measured_end = None
    trainer.clock = SimpleNamespace(now=0.0)
    trainer.checkpoint_seconds = 0.0
    trainer.warmup_peak_allocated = 0
    trainer.warmup_peak_reserved = 0
    monkeypatch.setattr(RUNNER, "time", SimpleNamespace(perf_counter=lambda: trainer.clock.now))
    monkeypatch.setattr(RUNNER, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    for name in (
        "max_memory_allocated",
        "max_memory_reserved",
        "memory_allocated",
        "memory_reserved",
    ):
        monkeypatch.setattr(torch.cuda, name, lambda *args: 1024)
    monkeypatch.setattr(RUNNER.TransformerTrainer, "train", simulate_native_train)
    result = trainer.run_training()
    assert result["successful_optimizer_updates"] == 3
    assert result["measured_optimizer_updates"] == 2
    assert result["measured_training_seconds"] == pytest.approx(2.0)
    assert result["training_epilogue_seconds"] == pytest.approx(5.0)
    assert result["training_wall_seconds"] == pytest.approx(8.0)
    assert result["examples_per_second"] == pytest.approx(2.0)
    assert result["throughput_windows"]["windows"][0]["seconds"] == pytest.approx(2.0)
