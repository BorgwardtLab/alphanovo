"""callbacks.py.

This is a collection of custom callbacks for lightning.
"""

import tracemalloc
from typing import Any

import lightning.pytorch as pl
import pandas as pd
import psutil
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from lightning.pytorch.utilities.types import STEP_OUTPUT
from loguru import logger

from alphanovo.utils.ressources import compute_gpu_usage


def get_wandb_logger(trainer: Trainer) -> Logger | None:
    """Get the wandb logger from the trainer."""
    for pl_logger in trainer.loggers:
        if "wandb" in str(pl_logger):
            return pl_logger
    return None


class ResetEpochProgressOnLoad(pl.Callback):
    """Reset loop progress when loading a checkpoint to start a fresh epoch.

    When resuming training with a different ``world_size`` (e.g. scaling
    from 4 GPUs to 8 GPUs), the loop progress stored in the checkpoint
    becomes stale and causes Lightning 2.x to skip training entirely.

    Lightning's restart state machine uses ``batch_progress.total`` to
    detect which ``RestartStage`` applies, and ``batch_progress.current``
    counters are added to ``data_fetcher.fetched`` for fast-forwarding.
    Both mechanisms break when the GPU count changes mid-training:

    * **Counter-based fast-forward** — ``data_fetcher.fetched`` is
      initialised to ``batch_progress.current.ready``.  If the saved
      count exceeds the new (shorter) epoch length the epoch is marked
      done immediately.
    * **Restart-stage detection** — relationships between
      ``batch_progress.total.{ready,started,processed,completed}``
      determine whether Lightning enters
      ``RESTARTED_ON_TRAIN_BATCH_END``, ``RESTARTED_ON_LAST``, or
      ``RESTARTED_MID_EPOCH`` handling.  The wrong stage causes the
      ``advance()`` method to return without processing any batch.

    This callback reconstructs the checkpoint's loop state so that:

    * ``global_step`` (from ``optim_progress``) is preserved.
    * ``epoch_progress.total`` has all four counters equal → no
      ``FitLoop`` restart stage is triggered.
    * ``batch_progress.total`` has ``started < ready`` → no
      ``_TrainingEpochLoop`` restart stage is triggered.
    * All ``.current`` counters are zeroed so the epoch starts fresh.
    * Model weights, optimizer state, and LR-scheduler state (stored
      outside the ``loops`` key) are unaffected.

    Notes
    -----
    The trade-off is that a preemption restart will redo up to one epoch of
    work instead of fast-forwarding.  This is acceptable because the
    sampler generates a fresh, deterministic permutation for each epoch, so
    re-processing samples is safe for training.
    """

    def on_load_checkpoint(
        self,
        trainer: "Trainer",
        pl_module: "LightningModule",
        checkpoint: dict,
    ) -> None:
        loops = checkpoint.get("loops")
        if loops is None:
            return
        fit_loop = loops.get("fit_loop")
        if fit_loop is None:
            return

        # ── Extract values that must be preserved ────────────────────────
        optim_data = fit_loop.get("epoch_loop.automatic_optimization.optim_progress", {})
        step_total = optim_data.get("optimizer", {}).get("step", {}).get("total", {})
        global_step = step_total.get("completed", 0)

        zg_total = optim_data.get("optimizer", {}).get("zero_grad", {}).get("total", {})

        sched_total = fit_loop.get("epoch_loop.scheduler_progress", {}).get("total", {})

        state_dict = fit_loop.get("state_dict", {})
        batches_stepped = state_dict.get("_batches_that_stepped", 0)

        epoch_completed = fit_loop.get("epoch_progress", {}).get("total", {}).get("completed", 0)

        old_bp_current = fit_loop.get("epoch_loop.batch_progress", {}).get("current", {}).copy()
        old_ep_total = fit_loop.get("epoch_progress", {}).get("total", {}).copy()

        # ── Reconstruct epoch_progress ───────────────────────────────────
        # All four values equal → FitLoop.update_restart_stage() returns
        # RestartStage.NONE (none of the RESTARTED_* conditions match).
        fit_loop["epoch_progress"] = {
            "total": {
                "ready": epoch_completed,
                "completed": epoch_completed,
                "started": epoch_completed,
                "processed": epoch_completed,
            },
            "current": {
                "ready": epoch_completed,
                "completed": epoch_completed,
                "started": epoch_completed,
                "processed": epoch_completed,
            },
        }

        # ── Reconstruct batch_progress ───────────────────────────────────
        # started != ready avoids both RESTARTED_ON_TRAIN_BATCH_END
        # (requires started==ready) and RESTARTED_ON_LAST (also requires
        # started==ready).  Result: RestartStage.NONE for the epoch loop.
        fit_loop["epoch_loop.batch_progress"] = {
            "total": {
                "ready": 1,
                "completed": 0,
                "started": 0,
                "processed": 0,
            },
            "current": {
                "ready": 0,
                "completed": 0,
                "started": 0,
                "processed": 0,
            },
            "is_last_batch": False,
        }

        # ── Reconstruct optim_progress ───────────────────────────────────
        # Preserve .total (determines global_step); zero .current.
        fit_loop["epoch_loop.automatic_optimization.optim_progress"] = {
            "optimizer": {
                "step": {
                    "total": {
                        "ready": step_total.get("ready", global_step),
                        "completed": global_step,
                    },
                    "current": {"ready": 0, "completed": 0},
                },
                "zero_grad": {
                    "total": {
                        "ready": zg_total.get("ready", global_step),
                        "completed": zg_total.get("completed", global_step),
                        "started": zg_total.get("started", global_step),
                    },
                    "current": {"ready": 0, "completed": 0, "started": 0},
                },
            }
        }

        # ── Reconstruct scheduler_progress ───────────────────────────────
        fit_loop["epoch_loop.scheduler_progress"] = {
            "total": {
                "ready": sched_total.get("ready", global_step),
                "completed": sched_total.get("completed", global_step),
            },
            "current": {"ready": 0, "completed": 0},
        }

        # ── Reconstruct val_loop batch_progress ──────────────────────────
        fit_loop["epoch_loop.val_loop.batch_progress"] = {
            "total": {
                "ready": 0,
                "completed": 0,
                "started": 0,
                "processed": 0,
            },
            "current": {
                "ready": 0,
                "completed": 0,
                "started": 0,
                "processed": 0,
            },
            "is_last_batch": False,
        }

        # ── Preserve _batches_that_stepped ───────────────────────────────
        fit_loop["state_dict"] = {"_batches_that_stepped": batches_stepped}

        logger.info(
            f"ResetEpochProgressOnLoad: rewrote loop state for fresh epoch. "
            f"global_step={global_step}, epoch_completed={epoch_completed}, "
            f"batches_stepped={batches_stepped}. "
            f"Old batch_progress.current={old_bp_current}, "
            f"old epoch_progress.total={old_ep_total}."
        )


class SetEpoch(pl.Callback):
    """A callback to set the epoch number for the dataset."""

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        epoch = trainer.current_epoch
        dataset = trainer.train_dataloader.dataset  # type: ignore[attr-defined]
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)


class PrintGPUUsage(pl.Callback):
    """Callback is mostly used for debugging and understanding the VRAM usage of the model."""

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Train -- on_train_start")

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Train -- on_train_epoch_start")

    def on_train_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        compute_gpu_usage("Train - on_train_batch_start")

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        compute_gpu_usage("Train - on_train_batch_end")

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Train - on_train_epoch_end")

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Train - on_train_end")

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Validation - on_validation_start")

    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Validation - on_validation_epoch_start")

    def on_validation_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        compute_gpu_usage("Validation - on_validation_batch_start")

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        compute_gpu_usage("Validation - on_validation_batch_end")

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Validation - on_validation_epoch_end")

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Validation - on_validation_end")


class SystemResourceLogger(pl.Callback):
    """Callback to log system resource usage."""

    def on_train_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, outputs: STEP_OUTPUT, batch: Any, batch_idx: int
    ) -> None:
        cpu_usage = psutil.cpu_percent()
        ram_usage = psutil.virtual_memory().percent
        vram_usage, vram_max = compute_gpu_usage(return_max=True)

        pl_module.log_dict(
            {
                "percent_cpu": cpu_usage,
                "percent_ram": ram_usage,
                "percent_vram": vram_usage,
                "percent_vram_max": vram_max,
            },
            on_epoch=False,
            on_step=True,
            sync_dist=True,
            prog_bar=False,
        )

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        torch.cuda.reset_peak_memory_stats()

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        cpu_usage = psutil.cpu_percent()
        ram_usage = psutil.virtual_memory().percent
        vram_usage, vram_max = compute_gpu_usage(return_max=True)

        pl_module.log_dict(
            {
                "percent_cpu": cpu_usage,
                "percent_ram": ram_usage,
                "percent_vram": vram_usage,
                "percent_vram_max": vram_max,
            },
            on_epoch=True,
            on_step=False,
            sync_dist=True,
            prog_bar=False,
        )

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        torch.cuda.reset_peak_memory_stats()


class EmptyCache(pl.Callback):
    """Callback to empty the cache after each batch."""

    def __init__(self, limit_rows: int = 10, *, verbose: bool = False) -> None:
        super().__init__()
        self.verbose = verbose

    def on_train_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if self.verbose:
            step = "on_train_batch_start"
            vram_before = compute_gpu_usage()
            torch.cuda.empty_cache()
            vram_after = compute_gpu_usage()
            pl_module.log(f"{step}_before", vram_before)
            pl_module.log(f"{step}_after", vram_after)
        else:
            torch.cuda.empty_cache()

    def on_train_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, outputs: STEP_OUTPUT, batch: Any, batch_idx: int
    ) -> None:
        torch.cuda.empty_cache()

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.verbose:
            step = "on_train_epoch_end"
            vram_before = compute_gpu_usage()
            torch.cuda.empty_cache()
            vram_after = compute_gpu_usage()
            pl_module.log(f"{step}_before", vram_before)
            pl_module.log(f"{step}_after", vram_after)
        else:
            torch.cuda.empty_cache()

    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.verbose:
            step = "on_validation_epoch_start"
            vram_before = compute_gpu_usage()
            torch.cuda.empty_cache()
            vram_after = compute_gpu_usage()
            pl_module.log(f"{step}_before", vram_before)
            pl_module.log(f"{step}_after", vram_after)
        else:
            torch.cuda.empty_cache()

    def on_validation_batch_end(  # noqa: PLR0913 # Too many arguments
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if self.verbose:
            step = "on_validation_batch_end"
            vram_before = compute_gpu_usage()
            torch.cuda.empty_cache()
            vram_after = compute_gpu_usage()
            pl_module.log(f"{step}_before", vram_before)
            pl_module.log(f"{step}_after", vram_after)
        else:
            torch.cuda.empty_cache()

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.verbose:
            step = "on_validation_epoch_end"
            vram_before = compute_gpu_usage()
            torch.cuda.empty_cache()
            vram_after = compute_gpu_usage()
            pl_module.log(f"{step}_before", vram_before)
            pl_module.log(f"{step}_after", vram_after)
        else:
            torch.cuda.empty_cache()

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.verbose:
            step = "on_validation_end"
            vram_before = compute_gpu_usage()
            torch.cuda.empty_cache()
            vram_after = compute_gpu_usage()
            print(f"{step}_before: {vram_before}")
            print(f"{step}_after: {vram_after}")
        else:
            torch.cuda.empty_cache()


class CheckUnusedParameters(pl.Callback):
    """Callback to check for unused parameters after backward pass."""

    def on_after_backward(self, trainer: Trainer, pl_module: LightningModule) -> None:
        logger.info("Checking for unused parameters")
        for name, param in pl_module.named_parameters():
            if param.grad is None:
                logger.info(f"Parameter {name} has no gradient")


class LogDecodedPeptides(pl.Callback):
    """Callback to log decoded peptide sequences during training at specified intervals."""

    def __init__(self, limit_rows: int = 10) -> None:
        super().__init__()
        self.limit_rows = limit_rows

    def on_validation_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, outputs: STEP_OUTPUT, batch: Any, batch_idx: int
    ) -> None:
        """Log the decoded peptides for debugging."""
        if trainer.log_every_n_steps is not None:
            # Assuming outputs is logits from the model
            spectra = batch["spectra"]
            truth = batch["gt_tokens"]

            batch_size = spectra.shape[0]
            seq_len = truth.shape[1]
            pred = outputs["pred"]

            eos_idx = pl_module.alphabet.eos_idx  # type: ignore[attr-defined]
            seq_len = pred.shape[1]
            batch_size = pred.shape[0]

            device = pred.device

            eos_mask = pred == eos_idx

            positions = (
                torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
            )  # [batch_size, seq_len]

            seq_len_tensor = torch.tensor(seq_len, device=device)

            eos_positions = torch.where(eos_mask, positions, seq_len_tensor)
            first_eos_positions = eos_positions.min(dim=1)[0]

            valid_mask = positions <= first_eos_positions.unsqueeze(1)

            pred_masked = pred.masked_fill(~valid_mask, pl_module.alphabet.padding_idx)  # type: ignore[attr-defined]

            predictions = []
            for seq in pred_masked:
                peptide = "".join(
                    [
                        pl_module.alphabet.idx_to_tok[idx.item()]  # type: ignore[attr-defined]
                        for idx in seq
                        if idx.item() != pl_module.alphabet.padding_idx  # type: ignore[attr-defined]
                    ]
                )
                predictions.append(peptide)

            truths = []
            for seq in truth:
                peptide = "".join(
                    [
                        pl_module.alphabet.idx_to_tok[idx.item()]  # type: ignore[attr-defined]
                        for idx in seq
                        if idx.item() != pl_module.alphabet.padding_idx  # type: ignore[attr-defined]
                    ]
                )
                truths.append(peptide)

            data = [[truths[i], predictions[i]] for i in range(len(predictions))]
            df = pd.DataFrame(data, columns=["truth", "prediction"])

            logger.trace("df")
            logger.trace(df)
            wandb_logger = get_wandb_logger(trainer)
            if wandb_logger is not None:
                wandb_logger.log_text(
                    key="decoded validation peptides",
                    dataframe=df[: self.limit_rows],
                )
                logger.trace("Logged decoded peptides to wandb")


class GradCheck(pl.Callback):
    """A callback to monitor gradient norms during training.

    This callback computes and logs the gradient norms for model parameters at specified
    intervals during training. It can help detect issues like vanishing or exploding
    gradients.

    This callback is compatible with mixed precision (AMP) training. When AMP is enabled,
    gradients are scaled after backward pass. This callback accounts for the scale factor
    to report the true (unscaled) gradient norms.
    """

    def __init__(self) -> None:
        super().__init__()

    def _get_grad_scale(self, trainer: Trainer) -> float:
        """Get the current gradient scale factor from the precision plugin.

        Parameters
        ----------
        trainer : Trainer
            The PyTorch Lightning trainer instance.

        Returns
        -------
        float
            The gradient scale factor. Returns 1.0 if not using mixed precision
            or if scaler is not available.
        """
        precision_plugin = trainer.precision_plugin
        # Check if we have a scaler (mixed precision)
        if hasattr(precision_plugin, "scaler") and precision_plugin.scaler is not None:
            return precision_plugin.scaler.get_scale()
        return 1.0

    def _compute_grad_norm(self, trainer: Trainer, *, unscale: bool = False) -> float:
        """Compute the total L2 norm of all gradients.

        Parameters
        ----------
        trainer : Trainer
            The PyTorch Lightning trainer instance.
        unscale : bool, default=False
            If True, divide the computed norm by the AMP scale factor to get
            the true gradient norm. This is needed when computing norms before
            the optimizer step unscales the gradients.

        Returns
        -------
        float
            The L2 norm of all gradients.
        """
        total_norm = 0.0
        for param in trainer.lightning_module.parameters():
            if param.grad is not None:
                param_norm = param.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
        grad_norm = total_norm ** (1.0 / 2)

        if unscale:
            scale = self._get_grad_scale(trainer)
            grad_norm = grad_norm / scale

        return grad_norm

    def on_after_backward(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Log gradient norm before clipping.

        When using mixed precision, gradients are scaled at this point.
        We unscale them to report the true gradient norm.

        Parameters
        ----------
        trainer : Trainer
            The PyTorch Lightning trainer instance.
        pl_module : LightningModule
            The Lightning module instance.
        """
        # Only log if we should log at this step (respects log_every_n_steps)
        if trainer.log_every_n_steps is None or trainer.global_step % trainer.log_every_n_steps == 0:
            grad_norm = self._compute_grad_norm(trainer, unscale=True)
            trainer.lightning_module.log_dict({"train/grad_norm_before_clip": grad_norm}, on_step=True, on_epoch=False)

    def on_before_zero_grad(
        self, trainer: Trainer, pl_module: LightningModule, optimizer: torch.optim.Optimizer
    ) -> None:
        """Log gradient norm after clipping.

        This hook is called after gradient clipping and the optimizer step,
        but before gradients are zeroed. This allows us to capture the
        clipped gradient norms.

        Parameters
        ----------
        trainer : Trainer
            The PyTorch Lightning trainer instance.
        pl_module : LightningModule
            The Lightning module instance.
        optimizer : torch.optim.Optimizer
            The optimizer used for the step.
        """
        # Only log if we should log at this step (respects log_every_n_steps)
        if trainer.log_every_n_steps is None or trainer.global_step % trainer.log_every_n_steps == 0:
            grad_norm = self._compute_grad_norm(trainer, unscale=False)
            trainer.lightning_module.log_dict({"train/grad_norm_after_clip": grad_norm}, on_step=True, on_epoch=False)


class MemoryUsage(pl.Callback):
    """A callback to log memory usage during training."""

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Start memory tracing at the beginning of each training batch."""
        if not hasattr(tracemalloc, "is_tracing") and not tracemalloc.is_tracing():
            tracemalloc.start()

    def on_train_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, outputs: STEP_OUTPUT, batch: Any, batch_idx: int
    ) -> None:
        """Log memory usage at the end of each training batch."""
        current, peak = tracemalloc.get_traced_memory()
        current_mb = current / 10**6
        peak_mb = peak / 10**6
        pl_module.log("batch_memory_usage_current", current_mb)
        pl_module.log("batch_memory_usage_peak", peak_mb)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Stop memory tracing at the end of each training epoch."""
        tracemalloc.stop()

    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Start memory tracing at the beginning of each validation epoch."""
        tracemalloc.start()

    def on_validation_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, outputs: STEP_OUTPUT, batch: Any, batch_idx: int
    ) -> None:
        """Log memory usage at the end of each validation batch."""
        current, peak = tracemalloc.get_traced_memory()
        current_mb = current / 10**6
        peak_mb = peak / 10**6
        pl_module.log("batch_memory_usage_current", current_mb)
        pl_module.log("batch_memory_usage_peak", peak_mb)

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Stop memory tracing at the end of each validation epoch."""
        tracemalloc.stop()
