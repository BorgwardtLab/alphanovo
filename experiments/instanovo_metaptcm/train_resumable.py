"""Recover native InstaNovo training with atomic Accelerate checkpoints."""

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import signal
import time
from copy import deepcopy
from itertools import islice
from pathlib import Path
from typing import Annotated, Any

import instanovo
import numpy as np
import torch
import typer
from accelerate.utils import set_seed
from experiments.instanovo_metaptcm.checkpoint_store import CheckpointStore
from experiments.instanovo_metaptcm.native_schema import native_boolean_schema
from experiments.instanovo_metaptcm.recovery_io import (
    atomic_write_json,
    exclusive_lock,
    file_sha256,
)
from experiments.instanovo_metaptcm.run_paths import validate_output_directory
from experiments.instanovo_metaptcm.train_trial import load_preflight, preflight
from instanovo.transformer.train import TransformerTrainer
from loguru import logger
from omegaconf import DictConfig, OmegaConf

CONFIG_PATH = Path(__file__).parent / "config" / "production.yaml"
EMPTY_DIGEST = hashlib.sha256(b"").hexdigest()
app = typer.Typer(pretty_exceptions_enable=False)


def validate_training_budget(config: DictConfig) -> None:
    if config.grad_accumulation != 1:
        raise ValueError("Recovery requires accumulation one")
    if type(config.training_steps) is not int or config.training_steps <= 0:
        raise ValueError("Recovery requires a positive integer update target")
    if type(config.train_batch_size) is not int or config.train_batch_size <= 0:
        raise ValueError("Recovery requires a positive integer training batch size")
    target = config.recovery.target_presentations
    if target is None:
        return
    if type(target) is not int or target <= 0:
        raise ValueError("Presentation target must be a positive integer")
    if target % config.train_batch_size:
        raise ValueError("Presentation target must be divisible by the training batch size")


def training_budget(config: DictConfig) -> dict[str, Any]:
    target = config.recovery.target_presentations
    return {
        "budget_criterion": "successful_optimizer_updates"
        if target is None
        else "spectrum_presentations",
        "target_updates": config.training_steps,
        "target_presentations": target,
    }


def capture_rng() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
        "cuda": [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
    }


def restore_rng(states: dict[str, Any]) -> None:
    """Restore replay RNGs strictly; checkpoint RNGs use native Accelerate."""
    if set(states) != {"python", "numpy", "torch", "cuda"}:
        raise ValueError("Recovery RNG schema is incomplete")
    devices = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if len(states["cuda"]) != devices:
        raise ValueError("Recovery CUDA RNG device count changed")
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"].cpu())
    if devices:
        torch.cuda.set_rng_state_all([state.cpu() for state in states["cuda"]])


def rng_receipt() -> dict[str, Any]:
    states = capture_rng()
    numpy_state = states["numpy"]
    numpy_bytes = repr((numpy_state[0], *numpy_state[2:])).encode() + numpy_state[1].tobytes()
    return {
        "python": hashlib.sha256(repr(states["python"]).encode()).hexdigest(),
        "numpy": hashlib.sha256(numpy_bytes).hexdigest(),
        "torch": hashlib.sha256(states["torch"].numpy().tobytes()).hexdigest(),
        "cuda": [hashlib.sha256(state.numpy().tobytes()).hexdigest() for state in states["cuda"]],
    }


def batch_identity(batch: dict[str, Any]) -> list[Any]:
    if "source_shard" in batch and "source_row" in batch:
        identities = list(zip(batch["source_shard"], batch["source_row"], strict=True))
    elif "spectrum_id" in batch:
        identities = list(batch["spectrum_id"])
    else:
        raise ValueError("Training batches require stable spectrum identities")
    if not identities or any(identity is None for identity in identities):
        raise ValueError("Training spectrum identities are missing")
    return identities


def extend_digest(previous: str, batch: dict[str, Any]) -> str:
    encoded = json.dumps(batch_identity(batch), separators=(",", ":"), default=int)
    return hashlib.sha256((previous + encoded).encode()).hexdigest()


class StopRequest:
    def __init__(self) -> None:
        self.reason = None
        self.previous_handlers = {}

    def receive(self, signum: int, frame: Any) -> None:
        self.reason = signal.Signals(signum).name

    def __enter__(self):
        for signum in (signal.SIGUSR1, signal.SIGTERM):
            self.previous_handlers[signum] = signal.signal(signum, self.receive)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        for signum, handler in self.previous_handlers.items():
            signal.signal(signum, handler)


class RecoveryState:
    """Native registered state supplements weights, optimizer, scaler and RNG."""

    def __init__(self, trainer: Any) -> None:
        self.trainer = trainer
        self.values = {
            "completed_updates": 0,
            "attempted_batches": 0,
            "epoch": 0,
            "batches_consumed": 0,
            "examples_consumed": 0,
            "epoch_examples_consumed": 0,
            "sample_digest": EMPTY_DIGEST,
            "epoch_start_rng": None,
            "best_metric": None,
            "last_validation_metric": None,
            "last_validated_step": None,
            "running_loss": None,
            "last_loss": None,
        }
        self.resume_rng = None

    def state_dict(self) -> dict[str, Any]:
        values = dict(self.values)
        values.update(
            {
                "schema": 1,
                "native_global_step": self.trainer.global_step,
                "rng_receipt": rng_receipt(),
                "best_metric": self.trainer.best_checkpoint_metric,
                "last_validation_metric": self.trainer.last_validation_metric,
                "running_loss": self.trainer.running_loss,
            }
        )
        return values

    def load_state_dict(self, values: dict[str, Any]) -> None:
        expected = set(self.values) | {"schema", "native_global_step", "rng_receipt"}
        if set(values) != expected or values["schema"] != 1:
            raise ValueError("Registered recovery-state schema changed")
        counters = (
            "completed_updates",
            "attempted_batches",
            "epoch",
            "batches_consumed",
            "examples_consumed",
            "epoch_examples_consumed",
        )
        if any(type(values[key]) is not int or values[key] < 0 for key in counters):
            raise ValueError("Invalid recovery counters")
        if values["native_global_step"] != values["attempted_batches"]:
            raise ValueError("Native checkpoint counter does not match completed batches")
        if values["completed_updates"] > values["attempted_batches"]:
            raise ValueError("More optimizer updates than completed batches")
        if values["rng_receipt"] != rng_receipt():
            raise ValueError("Native Accelerate failed to restore all checkpoint RNG states")
        self.values = {key: values[key] for key in self.values}
        self.resume_rng = capture_rng() if values["epoch_start_rng"] is not None else None
        self.trainer.best_checkpoint_metric = values["best_metric"]
        self.trainer.last_validation_metric = values["last_validation_metric"]
        self.trainer.running_loss = values["running_loss"]

    def consume(self, batch: dict[str, Any]) -> None:
        count = len(batch_identity(batch))
        target = self.trainer.target_presentations
        if target is not None:
            if count != self.trainer.config.train_batch_size:
                raise ValueError("Presentation-budget training requires complete native batches")
            if self.values["examples_consumed"] + count > target:
                raise ValueError("Training batch would exceed the presentation target")
        self.values["attempted_batches"] += 1
        self.values["batches_consumed"] += 1
        self.values["examples_consumed"] += count
        self.values["epoch_examples_consumed"] += count
        self.values["sample_digest"] = extend_digest(self.values["sample_digest"], batch)

    def next_epoch(self) -> None:
        self.values["epoch"] += 1
        self.values["batches_consumed"] = 0
        self.values["epoch_examples_consumed"] = 0
        self.values["sample_digest"] = EMPTY_DIGEST
        self.values["epoch_start_rng"] = None


class ReplayLoader:
    """Replay the identical native loader instead of losing its shuffle buffer."""

    def __init__(self, loader: Any, recovery: RecoveryState) -> None:
        self.loader = loader
        self.recovery = recovery

    def start(self, replay: bool) -> Any:
        state = self.recovery.values
        if not replay:
            state["epoch_start_rng"] = capture_rng()
        if state["epoch_start_rng"] is None:
            raise ValueError("Checkpoint lacks epoch-start RNG state")
        restore_rng(state["epoch_start_rng"])
        self.loader.set_epoch(state["epoch"])
        return iter(self.loader)

    def replay(self) -> tuple[Any, Any]:
        state = self.recovery.values
        iterator = self.start(replay=True)
        digest, examples = EMPTY_DIGEST, 0
        for _ in range(state["batches_consumed"]):
            try:
                batch = next(iterator)
            except StopIteration as error:
                raise ValueError("Saved cursor exceeds the native epoch") from error
            digest = extend_digest(digest, batch)
            examples += len(batch_identity(batch))
        if digest != state["sample_digest"] or examples != state["epoch_examples_consumed"]:
            raise ValueError("Replay sample identities do not match the checkpoint")
        first = next(iterator, None)
        restore_rng(self.recovery.resume_rng)
        self.recovery.resume_rng = None
        if first is None:
            self.recovery.next_epoch()
            self.recovery.trainer.restore_running_loss = False
            iterator = self.start(replay=False)
            first = next(iterator, None)
            self.recovery.trainer._training_state._epoch = self.recovery.values["epoch"]
        return iterator, first

    def __iter__(self):
        if self.recovery.resume_rng is not None:
            iterator, first = self.replay()
        else:
            iterator = self.start(replay=False)
            first = next(iterator, None)
        if first is None:
            raise ValueError("Native loader produced an empty epoch")
        try:
            batch = first
            while batch is not None:
                if self.recovery.trainer.budget_reached():
                    return
                self.recovery.consume(batch)
                yield batch
                if self.recovery.trainer.after_native_boundary():
                    return
                batch = next(iterator, None)
            self.recovery.next_epoch()
        finally:
            iterator.close()


class ProductionTrainer(TransformerTrainer):
    """Extend native loops and Accelerate serialization at safe boundaries."""

    def __init__(self, config: DictConfig, store: CheckpointStore, stop: StopRequest) -> None:
        validate_training_budget(config)
        self.recovery = RecoveryState(self)
        self.checkpoint_store = store
        self.stop_request = stop
        self.target_updates = config.training_steps
        self.target_presentations = config.recovery.target_presentations
        self.session_start = time.monotonic()
        self.last_checkpoint_time = self.session_start
        self.last_checkpoint = None
        self.start_updates = 0
        self.stop_after_steps = None
        self.max_seconds = None
        self.pause_reason = None
        self.pending_progress = False
        self.resumed = False
        self.restore_running_loss = False
        super().__init__(config)
        if self.accelerator.num_processes != 1:
            raise ValueError("Recovery supports exactly one GPU process")
        self.accelerator.register_for_checkpointing(self.recovery)
        self.train_dataloader = ReplayLoader(self.train_dataloader, self.recovery)
        self.steps_per_checkpoint = self.config.checkpoint_interval

    def remaining_batches(self) -> int:
        values = self.recovery.values
        if self.target_presentations is None:
            remaining = self.target_updates - values["completed_updates"]
        else:
            if (
                values["examples_consumed"]
                != values["attempted_batches"] * self.config.train_batch_size
            ):
                raise ValueError("Presentation count disagrees with completed native batches")
            remaining = self.target_presentations - values["examples_consumed"]
            if remaining % self.config.train_batch_size:
                raise ValueError("Saved presentation count is not at a complete batch boundary")
            remaining //= self.config.train_batch_size
        if remaining < 0:
            raise ValueError("Recovered training state exceeds its scientific budget")
        return remaining

    def budget_reached(self) -> bool:
        return self.remaining_batches() == 0

    def budget_record(self) -> dict[str, Any]:
        values = self.recovery.values
        return {
            **training_budget(self.config),
            "completed_updates": values["completed_updates"],
            "examples_consumed": values["examples_consumed"],
            "amp_skipped_batches": values["attempted_batches"] - values["completed_updates"],
        }

    def load_datasets(self) -> tuple[Any, Any, int, int]:
        grouped_paths = self.config.dataset.valid_path
        self.config.dataset.valid_path = list(grouped_paths.values())
        try:
            with native_boolean_schema():
                result = super().load_datasets()
        finally:
            self.config.dataset.valid_path = grouped_paths
        self.using_validation_groups = True
        return result

    def setup_data_processors(self) -> tuple[Any, Any]:
        train_processor, valid_processor = super().setup_data_processors()
        train_processor.add_metadata_columns(["spectrum_id", "source_shard", "source_row"])
        return train_processor, valid_processor

    def setup_optimizer(self) -> torch.optim.Optimizer:
        optimizer = super().setup_optimizer()
        optimizer.register_step_post_hook(self.optimizer_completed)
        return optimizer

    def optimizer_completed(self, optimizer: Any, args: tuple, kwargs: dict) -> None:
        values = self.recovery.values
        values["completed_updates"] += 1
        remaining = self.remaining_batches()
        self.total_steps = self.global_step + 1 + remaining
        if remaining == 0:
            self.steps_per_checkpoint = self.global_step + 1
        if (
            self.stop_after_steps is not None
            and values["completed_updates"] - self.start_updates >= self.stop_after_steps
        ):
            self.pause_reason = "bounded_verification"
        if self.stop_request.reason is not None:
            self.pause_reason = self.stop_request.reason
        if self.pause_reason is not None:
            self.total_steps = self.global_step + 1
            self.steps_per_checkpoint = self.global_step + 1
        self.pending_progress = (
            values["completed_updates"] % self.config.recovery.progress_interval == 0
        )

    def before_forward(self) -> None:
        reason = self.stop_request.reason
        completed = self.recovery.values["completed_updates"]
        remaining = self.remaining_batches()
        self.total_steps = self.global_step + 1 + remaining
        if remaining == 0:
            self.steps_per_checkpoint = self.global_step + 1
        if (
            self.stop_after_steps is not None
            and completed - self.start_updates >= self.stop_after_steps
        ):
            reason = "bounded_verification"
        if (
            self.max_seconds is not None
            and time.monotonic() - self.session_start >= self.max_seconds
        ):
            reason = "walltime_budget"
        if reason is not None:
            self.pause_reason = reason
            self.total_steps = self.global_step + 1
        if (
            reason is not None
            or time.monotonic() - self.last_checkpoint_time
            >= self.config.recovery.checkpoint_seconds
        ):
            self.steps_per_checkpoint = self.global_step + 1
        if self.restore_running_loss:
            self.running_loss = self.recovery.values["running_loss"]
            self.restore_running_loss = False

    def after_native_boundary(self) -> bool:
        """Handle requests after native counter/LR updates and before the next batch."""
        if self.pending_progress:
            self.write_progress()
            self.pending_progress = False
        if self.stop_request.reason is None:
            return False
        self.pause_reason = self.stop_request.reason
        self.total_steps = self.global_step
        self.save_accelerator_state()
        return True

    def forward(self, batch: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.model.training:
            self.before_forward()
        loss, components = super().forward(batch)
        if self.model.training:
            self.recovery.values["last_loss"] = float(loss.detach())
        return loss, components

    def save_model(self, is_best_checkpoint: bool = False) -> None:
        """Native full-state generations replace the unsafe latest-weight write."""

    def validate_epoch(
        self, num_sanity_steps: int | None = None, calculate_metrics: bool = True
    ) -> None:
        super().validate_epoch(num_sanity_steps, calculate_metrics)
        if calculate_metrics:
            self.recovery.values["last_validated_step"] = self.recovery.values["completed_updates"]

    def check_if_best_checkpoint(self) -> bool:
        if self.recovery.values["last_validated_step"] != self.recovery.values["completed_updates"]:
            return False
        return super().check_if_best_checkpoint()

    def save_accelerator_state(self, is_best_checkpoint: bool = False) -> None:
        old_step = self._training_state._global_step
        old_epoch = self._training_state._epoch
        self._training_state._global_step = self.recovery.values["attempted_batches"]
        self._training_state._epoch = self.recovery.values["epoch"]
        try:
            self.last_checkpoint = self.checkpoint_store.save(
                self.accelerator.save_state,
                self.recovery.values["completed_updates"],
                is_best_checkpoint=is_best_checkpoint,
            )
        finally:
            self._training_state._global_step = old_step
            self._training_state._epoch = old_epoch
        self.last_checkpoint_time = time.monotonic()
        self.steps_per_checkpoint = self.config.checkpoint_interval
        self.write_status("running")

    def resume(self, mode: str) -> None:
        if mode == "none" and (self.checkpoint_store.root / "latest.json").exists():
            raise ValueError("Fresh training requires an output without a committed checkpoint")
        folder = self.checkpoint_store.load(mode)
        if folder is None:
            return
        with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtypes.Float64DType]):
            self.accelerator.load_state(str(folder))
        values = self.recovery.values
        if values["completed_updates"] != self.checkpoint_store.completed_updates:
            raise ValueError("Checkpoint manifest and native optimizer counters disagree")
        if self.global_step != values["attempted_batches"]:
            raise ValueError("Restored native global step disagrees with data cursor")
        self._training_state._epoch = values["epoch"]
        self.start_updates = values["completed_updates"]
        self.total_steps = self.global_step + self.remaining_batches()
        self.last_checkpoint = folder
        self.resumed = True
        self.restore_running_loss = True

    def train(self) -> None:
        if self.budget_reached():
            return
        sanity, before = self.config.num_sanity_val_steps, self.config.validate_before_training
        if self.resumed:
            self.config.num_sanity_val_steps = 0
            self.config.validate_before_training = False
        try:
            super().train()
        finally:
            self.config.num_sanity_val_steps = sanity
            self.config.validate_before_training = before

    def train_epoch(self) -> None:
        """Correct native zero-based epoch-count aggregation without replacing its loop."""
        original_gather = self.accelerator.gather_for_metrics

        def gather(value, *args, **kwargs):
            # Native train_epoch gathers its final zero-based batch index as a
            # count; a resumed epoch with one batch would otherwise divide by zero.
            if (
                self.model.training
                and isinstance(value, torch.Tensor)
                and value.ndim == 0
                and value.dtype == torch.int64
            ):
                value = value + 1
            return original_gather(value, *args, **kwargs)

        self.accelerator.gather_for_metrics = gather
        try:
            super().train_epoch()
        finally:
            self.accelerator.gather_for_metrics = original_gather

    def write_progress(self, status: str = "running") -> None:
        values = self.recovery.values
        record = {
            **self.budget_record(),
            "global_step": values["completed_updates"],
            "train_loss": values["last_loss"],
            "learning_rate": float(self.lr_scheduler.get_last_lr()[0]),
            "attempted_batches": values["attempted_batches"],
            "epoch": values["epoch"],
            "batches_consumed": values["batches_consumed"],
            "status": status,
        }
        if self.accelerator.device.type == "cuda":
            record["gpu_allocated_bytes"] = torch.cuda.memory_allocated()
            record["gpu_reserved_bytes"] = torch.cuda.memory_reserved()
        with (Path(self.config.recovery.output_dir) / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def write_status(self, status: str, reason: str | None = None) -> dict[str, Any]:
        values = self.recovery.values
        content = {
            **self.budget_record(),
            "status": status,
            "reason": reason,
            "global_step": values["completed_updates"],
            "attempted_batches": values["attempted_batches"],
            "epoch": values["epoch"],
            "batches_consumed": values["batches_consumed"],
            "checkpoint": str(self.last_checkpoint) if self.last_checkpoint else None,
            "session_wall_seconds": time.monotonic() - self.session_start,
        }
        atomic_write_json(Path(self.config.recovery.output_dir) / "status.json", content)
        return content

    def peek_next_batch(self) -> dict[str, Any]:
        """Verification-only replay leaves model, counters and all RNGs unchanged."""
        values = deepcopy(self.recovery.values)
        checkpoint_rng = capture_rng()
        receipt = rng_receipt()
        old_epoch = self._training_state._epoch
        old_restore_loss = self.restore_running_loss
        old_resume_rng = self.recovery.resume_rng
        iterator = None
        try:
            self.recovery.resume_rng = checkpoint_rng
            iterator, first = self.train_dataloader.replay()
            if first is None:
                raise ValueError("No next native training batch")
            result = {
                "next_batch_sha256": extend_digest(EMPTY_DIGEST, first),
                "next_batch_rows": len(batch_identity(first)),
            }
        finally:
            if iterator is not None:
                iterator.close()
            self.recovery.values = values
            self.recovery.resume_rng = old_resume_rng
            self._training_state._epoch = old_epoch
            self.restore_running_loss = old_restore_loss
            self.train_dataloader.loader.set_epoch(values["epoch"])
            restore_rng(checkpoint_rng)
        if rng_receipt() != receipt:
            raise ValueError("Verification replay changed checkpoint RNGs")
        return result

    def run(
        self,
        stop_after_steps: int | None,
        max_seconds: float | None,
        verify_next_batch: bool = False,
    ) -> dict[str, Any]:
        self.stop_after_steps, self.max_seconds = stop_after_steps, max_seconds
        if not self.budget_reached():
            self.train()
        status = "complete" if self.budget_reached() else "paused"
        self.save_accelerator_state()
        self.write_progress(status)
        result = self.write_status(status, self.pause_reason or "target_reached")
        result["exit_code"] = 0 if status == "complete" else 75
        if verify_next_batch:
            result["verification"] = self.peek_next_batch()
        atomic_write_json(Path(self.config.recovery.output_dir) / "training_summary.json", result)
        return result


def repair_progress(path: Path) -> None:
    """Keep complete append-only metrics after a torn trailing write."""
    if not path.exists():
        return
    with path.open("r+b") as stream:
        size = path.stat().st_size
        start = max(0, size - 4096)
        stream.seek(start)
        tail = stream.read(4096)
        newline = tail.rfind(b"\n")
        if newline < 0 and start:
            raise ValueError("Progress has a trailing record exceeding the 4096-byte bound")
        complete = start + newline + 1
        stream.truncate(complete)
        stream.flush()
        os.fsync(stream.fileno())


def configure(config_path: Path, overrides: dict[str, Any]) -> DictConfig:
    config = OmegaConf.load(config_path)
    for key, value in overrides.items():
        if value is not None:
            OmegaConf.update(config, key, value, merge=False)
    config.residues = OmegaConf.load(config.trial.residues_path)
    output = Path(config.recovery.output_dir)
    config.tb_summarywriter = str(output / "tensorboard") + "/"
    config.model_save_folder_path = str(output / "checkpoints")
    validate_training_budget(config)
    if config.use_neptune or config.resume_checkpoint_path or config.resume_accelerator_state:
        raise ValueError("Use native local full-state recovery without remote logging")
    if config.recovery.checkpoint_seconds <= 0 or config.recovery.progress_interval <= 0:
        raise ValueError("Recovery intervals must be positive")
    if not config.save_accelerator_state:
        raise ValueError("Recovery requires native full-state checkpoints")
    if {"S3_ENDPOINT", "AICHOR_LOGS_PATH", "AICHOR_OUTPUT_PATH"} & set(os.environ):
        raise ValueError("Remote storage configuration is not allowed")
    return config


def validate_input_counts(config: DictConfig, receipt: dict[str, Any]) -> None:
    """Require the agreed corpus and validation sizes before constructing a trainer."""
    expected = config.trial.expected_input_rows
    if expected is None:
        return
    if OmegaConf.is_config(expected):
        expected = OmegaConf.to_container(expected, resolve=True)
    if (
        not isinstance(expected, dict)
        or set(expected) != {"training", "validation"}
        or any(type(value) is not int or value <= 0 for value in expected.values())
    ):
        raise ValueError(
            "Expected input rows require exactly positive integer training and validation counts"
        )
    assert len(expected) == 2
    for split in ("training", "validation"):
        actual = receipt[split]["rows"]
        if type(actual) is not int or actual != expected[split]:
            raise ValueError(
                f"Comparison {split} row count mismatch: "
                f"expected {expected[split]}, audited {actual}"
            )
        assert actual > 0


def native_source_identity() -> dict[str, str]:
    directory = Path(instanovo.__file__).parent
    paths = list(islice(directory.rglob("*"), 4097))
    if len(paths) > 4096:
        raise ValueError("Installed InstaNovo source exceeds its inventory bound")
    return {
        str(path.relative_to(directory)): file_sha256(path)
        for path in sorted(paths)
        if path.is_file() and path.suffix in {".py", ".yaml", ".yml"}
    }


def provenance(config: DictConfig, receipt: dict[str, Any]) -> dict[str, Any]:
    resolved = OmegaConf.to_container(config, resolve=True)
    for key in ("recovery", "tb_summarywriter", "model_save_folder_path"):
        resolved.pop(key, None)
    science = {key: receipt[key] for key in ("residues", "config_fingerprint", "validation_groups")}
    science.update({split: receipt[split]["files"] for split in ("training", "validation")})
    directory = Path(__file__).parent
    sources = {
        name: file_sha256(directory / name)
        for name in (
            "train_resumable.py",
            "checkpoint_store.py",
            "recovery_io.py",
            "train_trial.py",
            "native_schema.py",
            "run_paths.py",
            "pyproject.toml",
            "uv.lock",
        )
    }
    dependencies = {
        name: importlib.metadata.version(name)
        for name in ("instanovo", "torch", "accelerate", "datasets", "numpy", "polars", "pyarrow")
    }
    return {
        "schema": 1,
        "training_budget": training_budget(config),
        "configuration": resolved,
        "inputs": science,
        "source": sources,
        "native_source": native_source_identity(),
        "dependencies": dependencies,
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "world_size": 1,
        "drop_last": True,
        "data_continuation": "native_loader_deterministic_epoch_replay_v1",
    }


def execute(
    config: DictConfig,
    mode: str,
    receipt_path: Path | None,
    stop_after_steps: int | None,
    max_seconds: float | None,
    verify_next_batch: bool = False,
) -> int:
    dataset = OmegaConf.to_container(config.dataset, resolve=True)
    output = validate_output_directory(
        Path(config.recovery.output_dir),
        dataset["train_path"],
        dataset["valid_path"],
        Path(config.trial.residues_path),
    )
    config.recovery.output_dir = str(output)
    output.mkdir(parents=True, exist_ok=True)
    logger.add(output / "training.log")
    with exclusive_lock(output / ".training.lock"), StopRequest() as stop:
        receipt = load_preflight(receipt_path, config) if receipt_path else preflight(config)
        validate_input_counts(config, receipt)
        binding = provenance(config, receipt)
        if not torch.cuda.is_available():
            raise RuntimeError("Production InstaNovo training requires a CUDA allocation")
        set_seed(config.seed, device_specific=False)
        store = CheckpointStore(output / "checkpoints", binding, keep=2)
        trainer = ProductionTrainer(config, store, stop)
        try:
            trainer.resume(mode)
            repair_progress(output / "progress.jsonl")
            atomic_write_json(output / "provenance.json", binding)
            OmegaConf.save(config, output / "resolved_production_config.yaml")
            trainer.write_status("running")
            return trainer.run(stop_after_steps, max_seconds, verify_next_batch)["exit_code"]
        except Exception as error:
            trainer.write_status("failed", f"{type(error).__name__}: {error}")
            raise
        finally:
            if trainer.sw is not None:
                trainer.sw.flush()
                trainer.sw.close()
            trainer.accelerator.end_training()


@app.command()
def main(
    config_path: Annotated[Path, typer.Option("--config", exists=True)] = CONFIG_PATH,
    train_path: Annotated[str | None, typer.Option()] = None,
    valid_path: Annotated[str | None, typer.Option()] = None,
    residues_path: Annotated[Path | None, typer.Option(exists=True)] = None,
    preflight_receipt: Annotated[Path | None, typer.Option(exists=True)] = None,
    output_dir: Annotated[Path | None, typer.Option()] = None,
    batch_size: Annotated[int | None, typer.Option(min=1)] = None,
    total_steps: Annotated[int | None, typer.Option(min=1)] = None,
    resume: Annotated[str, typer.Option()] = "auto",
    checkpoint_seconds: Annotated[float | None, typer.Option(min=0.1)] = None,
    stop_after_steps: Annotated[int | None, typer.Option(min=1)] = None,
    max_seconds: Annotated[float | None, typer.Option(min=1)] = None,
    verify_next_batch: Annotated[bool, typer.Option()] = False,
) -> None:
    config = configure(
        config_path,
        {
            "dataset.train_path": train_path,
            "dataset.valid_path": valid_path,
            "trial.residues_path": str(residues_path) if residues_path else None,
            "recovery.output_dir": str(output_dir) if output_dir else None,
            "train_batch_size": batch_size,
            "training_steps": total_steps,
            "recovery.checkpoint_seconds": checkpoint_seconds,
        },
    )
    raise typer.Exit(
        execute(config, resume, preflight_receipt, stop_after_steps, max_seconds, verify_next_batch)
    )


if __name__ == "__main__":
    app()
