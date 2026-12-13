"""callbacks.py.

This is a collection of custom callbacks for lightning.
"""

import tracemalloc
from pathlib import Path
from typing import Any, cast

import lightning.pytorch as pl
import pandas as pd
import psutil
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import Logger
from lightning.pytorch.utilities.types import STEP_OUTPUT
from loguru import logger

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.ressources import compute_gpu_usage


def get_wandb_logger(trainer: Trainer) -> Logger | None:
    """Get the wandb logger from the trainer."""
    for pl_logger in trainer.loggers:
        if "wandb" in str(pl_logger):
            return pl_logger
    return None


class FinalLastModelCheckpoint(ModelCheckpoint):
    """Model checkpoint whose ``last.ckpt`` holds the weights from the end of training.

    Lightning only writes ``last.ckpt`` at this callback's own save points, so a run that stops
    between two of them would leave ``last.ckpt`` holding older weights.
    """

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Write the final weights to ``last.ckpt``."""
        trainer.save_checkpoint(Path(cast("str", self.dirpath)) / f"{self.CHECKPOINT_NAME_LAST}{self.FILE_EXTENSION}")


class SetEpoch(pl.Callback):
    """Seed the training dataset's per-epoch shuffle with the trainer's current epoch.

    A checkpoint taken inside an epoch resumes with that epoch's seed: Lightning creates the
    resumed epoch's dataloader iterator before any training hook and skips
    ``on_train_epoch_start`` for it, so the seed is set while the checkpoint loads. The
    resumed epoch restarts its shuffle order from the beginning.
    """

    def on_load_checkpoint(self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]) -> None:
        self._set_epoch(trainer.datamodule.train_dataset, checkpoint["epoch"])

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._set_epoch(trainer.train_dataloader.dataset, trainer.current_epoch)

    @staticmethod
    def _set_epoch(dataset: object, epoch: int) -> None:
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
        dataloader_idx: int = 0,
    ) -> None:
        compute_gpu_usage("Validation - on_validation_batch_start")

    def on_validation_batch_end(  # noqa: PLR0913 # Lightning's hook signature
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        compute_gpu_usage("Validation - on_validation_batch_end")

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Validation - on_validation_epoch_end")

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Validation - on_validation_end")


class SystemResourceLogger(pl.Callback):
    """Callback to log system resource usage."""

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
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
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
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

    def on_validation_batch_end(  # noqa: PLR0913 # Lightning's hook signature
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Log the decoded peptides for debugging."""
        if trainer.log_every_n_steps is None:
            return

        wandb_logger = get_wandb_logger(trainer)
        if wandb_logger is None:
            return

        if not isinstance(outputs, dict):
            raise TypeError(f"LogDecodedPeptides needs dict validation outputs, got {type(outputs).__name__}.")

        pred = outputs["pred"]
        truth = outputs["gt_tokens"]
        if pred is None or truth is None:
            raise RuntimeError("Decoded-peptide logging requires predictions and canonical ground truth.")

        alphabet = cast("Alphabet", pl_module.alphabet)
        predictions = self._decode_rows(pred, alphabet, self.limit_rows)
        truths = self._decode_rows(truth, alphabet, self.limit_rows)
        df = pd.DataFrame({"truth": truths, "prediction": predictions})

        logger.trace("Decoded validation peptides:\n{}", df)
        wandb_logger.log_text(key="decoded validation peptides", dataframe=df)

    @staticmethod
    def _decode_rows(tokens: torch.Tensor, alphabet: Alphabet, limit_rows: int) -> list[str]:
        """Decode token rows after one batched device-to-host transfer."""
        rows = tokens[:limit_rows].detach().cpu().tolist()
        return ["".join(alphabet.idx_to_tok[idx] for idx in row if idx != alphabet.padding_idx) for row in rows]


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
        """Start memory tracing at the beginning of each training epoch."""
        if not hasattr(tracemalloc, "is_tracing") and not tracemalloc.is_tracing():
            tracemalloc.start()

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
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

    def on_validation_batch_end(  # noqa: PLR0913 # Lightning's hook signature
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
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
