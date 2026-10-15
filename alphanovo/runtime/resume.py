"""Bound training sessions and prove restoration of training and input state."""

import copy
import hashlib
import json
import math
import random
import signal
import time
from pathlib import Path
from types import FrameType
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
import torch.distributed as dist
from lightning.fabric.utilities.apply_func import move_data_to_device
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.utils.io import get_worker_rng

_SESSION_KEY = "alphanovo_training_session"


def _state_digest(state: Any) -> str:
    """Hash nested state by value, including tensor dtype, shape, and bytes."""
    digest = hashlib.sha256()
    pending = [state]
    while pending:
        value = pending.pop()
        digest.update(type(value).__name__.encode())
        if isinstance(value, dict):
            keys = sorted(value, key=lambda key: (type(key).__name__, str(key)))
            digest.update(str(len(keys)).encode())
            for key in reversed(keys):
                pending.extend((value[key], key))
        elif isinstance(value, (list, tuple)):
            digest.update(str(len(value)).encode())
            pending.extend(reversed(value))
        elif isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, np.ndarray):
            digest.update(str(value.dtype).encode())
            digest.update(str(value.shape).encode())
            digest.update(value.tobytes())
        elif isinstance(value, bytes):
            digest.update(str(len(value)).encode())
            digest.update(value)
        else:
            digest.update(json.dumps(value, allow_nan=False).encode())
    return digest.hexdigest()


def _scientific_config_digest(config: DictConfig) -> str:
    """Hash experiment inputs, excluding checkpoint destinations and save controls."""
    resolved = OmegaConf.to_container(config, resolve=True)
    assert isinstance(resolved, dict)
    sections = (
        "model",
        "data",
        "augmentation",
        "preprocessing",
        "inference",
        "optimizer",
        "loaders",
        "compute",
        "training",
        "debug",
    )
    scientific = {name: resolved[name] for name in sections}
    scientific["training"].pop("resume_from_checkpoint")
    scientific["training"].pop("session")
    scientific["training"].pop("checkpoint")
    payload = json.dumps(scientific, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _capture_rng() -> dict[str, Any]:
    """Capture process RNG state without advancing any generator."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),  # noqa: NPY002 # Lightning seeds the global NumPy generator.
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "worker_numpy": get_worker_rng().bit_generator.state,
    }


def _restore_rng(state: dict[str, Any], *, restore_worker: bool = True) -> None:
    """Restore process and optional worker RNG state."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])  # noqa: NPY002
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda"]])
    if restore_worker:
        get_worker_rng().bit_generator.state = state["worker_numpy"]


def _checkpoint_digests(checkpoint: dict[str, Any]) -> dict[str, str]:
    """Hash the three training-state families used to verify restoration."""
    return {
        "model": _state_digest(checkpoint["state_dict"]),
        "optimizer": _state_digest(checkpoint["optimizer_states"]),
        "scheduler": _state_digest(checkpoint["lr_schedulers"]),
    }


class TrainingSession(pl.Callback):
    """Save resumable training sessions and verify restoration on every rank.

    Parameters
    ----------
    config : DictConfig
        Resolved configuration with ``training.session`` limits and restoration
        controls. Disabled sessions still preserve each rank's input and RNG
        state. Enabled limits are measured from each train start;
        stopping occurs only after a completed optimizer step. Stateful input
        and global RNG snapshots are gathered independently from every DDP rank.
        Bounded sessions require ``data.dataset_type="streaming"``.
    """

    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        runtime = config.training.session
        self.enabled = runtime.enabled
        if self.enabled and config.data.dataset_type != "streaming":
            raise ValueError("Bounded training sessions require data.dataset_type='streaming'.")
        self.session_seconds = runtime.session_seconds
        self.session_steps = runtime.session_steps
        if self.session_seconds is not None and (
            type(self.session_seconds) not in (int, float)
            or not math.isfinite(self.session_seconds)
            or self.session_seconds <= 0
        ):
            raise ValueError("session_seconds must be a finite positive number or null.")
        if self.session_steps is not None and (type(self.session_steps) is not int or self.session_steps <= 0):
            raise ValueError("session_steps must be a positive integer or null.")
        self.require_resume = runtime.require_resume
        self.verify_restoration = runtime.verify_restoration
        self.config_digest = _scientific_config_digest(config)
        self.checkpoint_path = Path(config.training.checkpoint.model_save_folder_path) / "last.ckpt"
        self.proof_path = Path(config.logs.path) / "resume.jsonl"
        self._restored_rank_state: dict[str, Any] | None = None
        self._expected_digests: dict[str, str] | None = None
        self._started_at = 0.0
        self._start_step = 0
        self._last_step = 0
        self._requested_signal: int | None = None
        self._original_signal_handlers: dict[int, Any] = {}
        self._stop_reason = "training_complete"
        self._completed_batches = 0
        self._batch_count = 0
        self._saved_stop_checkpoint = False
        self._restored_epoch_start = False
        self._pending_epoch_state: dict[str, Any] | None = None
        self._pending_validation_finished = False

    def on_load_checkpoint(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        """Select this rank's input snapshot before Lightning restores loop state.

        Parameters
        ----------
        trainer : pl.Trainer
            Trainer with distributed rank and world size initialized.
        pl_module : pl.LightningModule
            Model being restored.
        checkpoint : dict[str, Any]
            Full Lightning checkpoint, updated in place for this rank.
        """
        metadata = checkpoint[_SESSION_KEY]
        if not metadata["optimizer_boundary"]:
            raise ValueError("Checkpoint was saved inside gradient accumulation and cannot resume training.")
        if metadata["config_digest"] != self.config_digest:
            raise ValueError("Checkpoint scientific config does not match the requested training.")
        rank_states = metadata["rank_states"]
        if len(rank_states) != trainer.world_size:
            raise ValueError("Checkpoint rank state count does not match the training world size.")
        rank_state = move_data_to_device(rank_states[trainer.global_rank], torch.device("cpu"))
        if rank_state["rank"] != trainer.global_rank:
            raise ValueError("Checkpoint input state belongs to a different distributed rank.")
        self._restored_rank_state = rank_state
        self._expected_digests = metadata["digests"]
        checkpoint["loops"]["fit_loop"]["state_dict"]["combined_loader"] = rank_state["loader_states"]
        if metadata["epoch_finished"]:
            self._reset_completed_epoch(checkpoint)
            datamodule = trainer.datamodule
            if datamodule is None:
                raise ValueError("Completed-epoch streaming resumption requires a data module.")
            datamodule.train_dataset.set_epoch(checkpoint["epoch"])
            loader = datamodule.train_dataloader()
            generator = rank_state["loader_generators"][0]
            if generator is not None:
                assert loader.generator is not None
                loader.generator.set_state(generator.cpu())
            checkpoint["loops"]["fit_loop"]["state_dict"]["combined_loader"] = []
            _restore_rng(rank_state["rng"])
            self._restored_epoch_start = True
        # A final-batch snapshot precedes validation and epoch-end hooks.
        elif checkpoint["loops"]["fit_loop"]["epoch_loop.batch_progress"]["is_last_batch"]:
            loop = checkpoint["loops"]["fit_loop"]
            self._pending_epoch_state = {
                key: copy.deepcopy(loop[key])
                for key in (
                    "epoch_progress",
                    "epoch_loop.batch_progress",
                    "epoch_loop.scheduler_progress",
                    "epoch_loop.state_dict",
                )
            }
            self._pending_validation_finished = metadata["validation_finished"]
            self._reset_completed_epoch(checkpoint)

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Verify restored training state, restore RNG, and publish start proof.

        Parameters
        ----------
        trainer : pl.Trainer
            Trainer after optimizer, scheduler, and input restoration.
        pl_module : pl.LightningModule
            Restored model.
        """
        resumed = self._restored_rank_state is not None
        if self.require_resume and not resumed:
            raise RuntimeError("require_resume is true but no training checkpoint was loaded.")
        actual, verified = self._restoration_digests(trainer, pl_module)
        loader = trainer.train_dataloader
        self._batch_count = len(loader)
        if self._batch_count < 1:
            raise ValueError("Exact streaming resumption requires a positive, truthful training loader length.")
        if self._restored_epoch_start:
            trainer.fit_loop.epoch_loop.restarting = False
            trainer.fit_loop.epoch_loop.val_loop.restarting = False
            trainer.fit_loop.epoch_loop.reset_restart_stage()
        if self._pending_epoch_state is not None:
            self._finish_pending_epoch(trainer)
            self._start_next_epoch_loader(trainer)
            self._restored_epoch_start = True
        if resumed and not self._restored_epoch_start:
            state = self._restored_rank_state
            assert state is not None
            generator = state["loader_generators"][0]
            if generator is not None:
                assert loader.generator is not None
                loader.generator.set_state(generator.cpu())
            _restore_rng(state["rng"])
        self._started_at = time.monotonic()
        self._start_step = trainer.global_step
        self._last_step = trainer.global_step
        if self.enabled:
            self._install_signal_handlers()
        self._write_proof(
            trainer,
            {
                "event": "train_start",
                "global_step": trainer.global_step,
                "resumed": resumed,
                "restoration_verified": verified,
                "digests": actual,
                "checkpoint_digests": self._expected_digests,
                "rank_state_count": trainer.world_size,
                "loader_state_digest": _state_digest([loader.state_dict()]),
            },
        )

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Refresh the natural epoch length after native shard reshuffling.

        Parameters
        ----------
        trainer : pl.Trainer
            Trainer with the current epoch's loader prepared.
        pl_module : pl.LightningModule
            Training model.
        """
        self._batch_count = len(trainer.train_dataloader)
        self._completed_batches = 0

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Coordinate session stopping only at completed optimizer steps.

        Parameters
        ----------
        trainer : pl.Trainer
            Trainer whose optimizer step may have advanced.
        pl_module : pl.LightningModule
            Training model.
        outputs : Any
            Training step output.
        batch : Any
            Consumed batch.
        batch_idx : int
            Batch index within the epoch.
        """
        self._completed_batches = batch_idx + 1
        if not self.enabled or trainer.global_step == self._last_step:
            return
        self._last_step = trainer.global_step
        stop_steps = self.session_steps is not None and trainer.global_step - self._start_step >= self.session_steps
        stop_time = self.session_seconds is not None and time.monotonic() - self._started_at >= self.session_seconds
        decisions = torch.tensor(
            [self._requested_signal or 0, int(stop_steps), int(stop_time)], device=trainer.strategy.root_device
        )
        requested_signal, stop_steps, stop_time = trainer.strategy.reduce(decisions, reduce_op="max").tolist()
        if requested_signal or stop_steps or stop_time:
            self._requested_signal = requested_signal or None
            self._stop_reason = "signal" if requested_signal else "session_steps" if stop_steps else "session_seconds"
            if self._completed_batches < self._batch_count:
                self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                trainer.save_checkpoint(self.checkpoint_path, weights_only=False)
                self._saved_stop_checkpoint = True
            trainer.should_stop = True

    def on_save_checkpoint(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        """Gather this rank's input and RNG state into a full training checkpoint.

        Parameters
        ----------
        trainer : pl.Trainer
            Saving trainer; every distributed rank must enter this hook.
        pl_module : pl.LightningModule
            Model being saved.
        checkpoint : dict[str, Any]
            Checkpoint being assembled, updated with gathered rank snapshots.
        """
        loop_state = checkpoint["loops"]["fit_loop"]
        loader_states = loop_state["state_dict"]["combined_loader"]
        if not loader_states:
            raise RuntimeError("Training resumption requires stateful training data loaders.")
        loader = trainer.train_dataloader
        last_batch = self._completed_batches == self._batch_count
        if not last_batch:
            # Lightning completes a partial epoch when an external callback stops it.
            progress = loop_state["epoch_progress"]
            for scope in ("current", "total"):
                counters = progress[scope]
                if counters["processed"] == counters["started"] == counters["completed"]:
                    counters["processed"] -= 1
                    counters["completed"] -= 1
            checkpoint["epoch"] = progress["current"]["completed"]
        local_state = {
            "rank": trainer.global_rank,
            "loader_states": loader_states,
            "loader_generators": [loader.generator.get_state() if loader.generator is not None else None],
            "rng": _capture_rng(),
        }
        rank_states = [local_state]
        if dist.is_available() and dist.is_initialized():
            rank_states = [None] * trainer.world_size
            dist.all_gather_object(rank_states, local_state)
        checkpoint[_SESSION_KEY] = {
            "config_digest": self.config_digest,
            "optimizer_boundary": last_batch or self._completed_batches % trainer.accumulate_grad_batches == 0,
            "digests": _checkpoint_digests(checkpoint),
            "rank_states": rank_states,
            "epoch_finished": (
                last_batch
                and loop_state["epoch_progress"]["current"]["processed"]
                == loop_state["epoch_progress"]["current"]["started"]
            ),
            "validation_finished": trainer.validating,
        }

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Save the final optimizer boundary and publish session completion proof.

        Parameters
        ----------
        trainer : pl.Trainer
            Stopped trainer; every distributed rank enters checkpoint saving.
        pl_module : pl.LightningModule
            Trained model.
        """
        elapsed = time.monotonic() - self._started_at
        if not self._saved_stop_checkpoint:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(self.checkpoint_path, weights_only=False)
        self._write_proof(
            trainer,
            {
                "event": "train_end",
                "global_step": trainer.global_step,
                "elapsed_seconds": elapsed,
                "stop_reason": self._stop_reason,
                "requested_signal": signal.Signals(self._requested_signal).name if self._requested_signal else None,
            },
        )
        self._restore_signal_handlers()

    def on_exception(self, trainer: pl.Trainer, pl_module: pl.LightningModule, exception: BaseException) -> None:
        """Restore process signal handlers when training aborts.

        Parameters
        ----------
        trainer : pl.Trainer
            Aborting trainer.
        pl_module : pl.LightningModule
            Training model.
        exception : BaseException
            Failure that interrupted training.
        """
        self._restore_signal_handlers()

    def teardown(self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str) -> None:
        """Restore any remaining signal handlers during trainer cleanup.

        Parameters
        ----------
        trainer : pl.Trainer
            Trainer being cleaned up.
        pl_module : pl.LightningModule
            Training model.
        stage : str
            Trainer stage being cleaned up.
        """
        self._restore_signal_handlers()

    def _install_signal_handlers(self) -> None:
        """Defer scheduler requests instead of checkpointing inside signal handlers."""
        for signum in (signal.SIGUSR1, signal.SIGUSR2):
            self._original_signal_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, self._request_stop)

    def _request_stop(self, signum: int, frame: FrameType | None) -> None:
        """Record a preemption request; collective work waits for an optimizer boundary."""
        self._requested_signal = signum

    def _restore_signal_handlers(self) -> None:
        """Release handlers installed by this callback without invoking native saves."""
        for signum, handler in self._original_signal_handlers.items():
            signal.signal(signum, handler)
        self._original_signal_handlers.clear()

    def _restoration_digests(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> tuple[dict[str, str], bool]:
        """Verify native restoration against the saved state digests."""
        actual = {
            "model": _state_digest(pl_module.state_dict()),
            "optimizer": _state_digest([optimizer.state_dict() for optimizer in trainer.optimizers]),
            "scheduler": _state_digest([config.scheduler.state_dict() for config in trainer.lr_scheduler_configs]),
        }
        verified = self._restored_rank_state is not None and self.verify_restoration
        if verified:
            assert self._expected_digests is not None
            for name, digest in actual.items():
                if digest != self._expected_digests[name]:
                    raise RuntimeError(f"{name} restoration digest does not match the saved checkpoint.")
        return actual, verified

    def _write_proof(self, trainer: pl.Trainer, record: dict[str, Any]) -> None:
        """Append one rank-zero JSONL event after successful verification or save."""
        if not trainer.is_global_zero:
            return
        self.proof_path.parent.mkdir(parents=True, exist_ok=True)
        with self.proof_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        logger.info("Training {} at optimizer step {}", record["event"], record["global_step"])

    @staticmethod
    def _reset_completed_epoch(checkpoint: dict[str, Any]) -> None:
        """Start the next epoch without replaying completed batch-loop counters."""
        loop = checkpoint["loops"]["fit_loop"]
        for progress in loop["epoch_progress"].values():
            progress["processed"] = progress["started"]
            progress["completed"] = progress["started"]
        checkpoint["epoch"] = loop["epoch_progress"]["current"]["completed"]
        batches = loop["epoch_loop.batch_progress"]["total"]
        batches["completed"] = batches["processed"]
        loop["epoch_loop.state_dict"]["_batches_that_stepped"] = checkpoint["global_step"]
        loop["epoch_loop.batch_progress"]["is_last_batch"] = False
        for key in ("epoch_loop.batch_progress", "epoch_loop.scheduler_progress"):
            for name in loop[key]["current"]:
                loop[key]["current"][name] = 0
        progress = loop["epoch_loop.automatic_optimization.optim_progress"]["optimizer"]
        for operation in progress.values():
            for name in operation["current"]:
                operation["current"][name] = 0

    def _start_next_epoch_loader(self, trainer: pl.Trainer) -> None:
        """Create the next worker iterator after pending epoch hooks complete."""
        state = self._restored_rank_state
        assert state is not None
        combined = trainer.fit_loop._combined_loader
        assert combined is not None
        fetcher = trainer.fit_loop._data_fetcher
        assert fetcher is not None
        assert fetcher.length is not None
        combined.reset()
        for loader, generator in zip(combined.flattened, state["loader_generators"], strict=True):
            loader.load_state_dict({})
            # An empty torchdata state does not clear a snapshot queued by state_dict().
            loader.next_iter_state = None
            if generator is not None:
                assert loader.generator is not None
                loader.generator.set_state(generator.cpu())
            if hasattr(loader.dataset, "set_epoch"):
                loader.dataset.set_epoch(trainer.current_epoch)
        _restore_rng(state["rng"])
        iter(fetcher)

    def _finish_pending_epoch(self, trainer: pl.Trainer) -> None:
        """Complete lifecycle work absent from a final-batch checkpoint."""
        state = self._restored_rank_state
        pending = self._pending_epoch_state
        assert state is not None
        assert pending is not None
        fit = trainer.fit_loop
        epoch = fit.epoch_loop
        combined = fit._combined_loader
        fetcher = fit._data_fetcher
        assert combined is not None
        assert fetcher is not None
        assert fetcher.length is not None
        fetcher.teardown()
        for loader, saved, generator in zip(
            combined.flattened, state["loader_states"], state["loader_generators"], strict=True
        ):
            loader.load_state_dict(saved)
            loader.state_dict()
            if generator is not None:
                assert loader.generator is not None
                loader.generator.set_state(generator.cpu())
        _restore_rng(state["rng"])
        fit.epoch_progress.load_state_dict(pending["epoch_progress"])
        epoch.batch_progress.load_state_dict(pending["epoch_loop.batch_progress"])
        epoch.scheduler_progress.load_state_dict(pending["epoch_loop.scheduler_progress"])
        epoch._batches_that_stepped = pending["epoch_loop.state_dict"]["_batches_that_stepped"]
        if epoch.batch_progress.current.completed < epoch.batch_progress.current.processed:
            epoch.batch_progress.increment_completed()
        fit.restarting = False
        epoch.restarting = False
        epoch.val_loop.restarting = False
        epoch._skip_next_val = self._pending_validation_finished
        fetcher.done = True
        fetcher.fetched = pending["epoch_loop.batch_progress"]["current"]["ready"]
        epoch.on_advance_end(fetcher)
        fit.on_advance_end()
        fit.reset_restart_stage()
        epoch.reset_restart_stage()
        state["rng"] = _capture_rng()
        state["loader_generators"] = [
            loader.generator.get_state() if loader.generator is not None else None for loader in combined.flattened
        ]
        self._pending_epoch_state = None
