"""callbacks.py

This is a collection of custom callbacks for lightning.
"""

from typing import Any

import lightning.pytorch as pl
import psutil
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.utilities.types import STEP_OUTPUT

from alphapeptseq.utils.ressources import compute_gpu_usage


class SetEpoch(pl.Callback):
    def on_train_epoch_start(self, trainer, pl_module) -> None:
        epoch = trainer.current_epoch
        dataset = trainer.train_dataloader.dataset
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)


class PrintGPUUsage(pl.Callback):
    """This callback is mostly used for debugging and understanding the VRAM usage of the model."""

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Train -- on_train_start")
        return None

    def on_train_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        compute_gpu_usage("Train -- on_train_epoch_start")
        return None

    def on_train_batch_start(
        self, trainer: Trainer, pl_module: LightningModule, batch: Any, batch_idx: int
    ) -> None:
        compute_gpu_usage("Train - on_train_batch_start")
        return None

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        compute_gpu_usage("Train - on_train_batch_end")
        return None

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Train - on_train_epoch_end")
        return None

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Train - on_train_end")
        return None

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Validation - on_validation_start")
        return None

    def on_validation_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        compute_gpu_usage("Validation - on_validation_epoch_start")
        return None

    def on_validation_batch_start(
        self, trainer: Trainer, pl_module: LightningModule, batch: Any, batch_idx: int
    ) -> None:
        compute_gpu_usage("Validation - on_validation_batch_start")
        return None

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        compute_gpu_usage("Validation - on_validation_batch_end")
        return None

    def on_validation_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        compute_gpu_usage("Validation - on_validation_epoch_end")
        return None

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        compute_gpu_usage("Validation - on_validation_end")
        return None


class SystemResourceLogger(pl.Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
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
            on_step=True,
            sync_dist=True,
            prog_bar=False,
        )

    def on_train_end(self, trainer, pl_module):
        torch.cuda.reset_peak_memory_stats()

    def on_validation_epoch_end(self, trainer, pl_module):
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

    def on_validation_end(self, trainer, pl_module):
        torch.cuda.reset_peak_memory_stats()


class EmptyCache(pl.Callback):
    def __init__(self, verbose: bool = False) -> None:
        super().__init__()
        self.verbose = verbose

    def on_train_batch_start(
        self, trainer: Trainer, pl_module: LightningModule, batch: Any, batch_idx: int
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
        return None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        torch.cuda.empty_cache()
        return None

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if self.verbose:
            step = "on_train_epoch_end"
            vram_before = compute_gpu_usage()
            torch.cuda.empty_cache()
            vram_after = compute_gpu_usage()
            pl_module.log(f"{step}_before", vram_before)
            pl_module.log(f"{step}_after", vram_after)
        else:
            torch.cuda.empty_cache()
        return None

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        if self.verbose:
            step = "on_validation_epoch_start"
            vram_before = compute_gpu_usage()
            torch.cuda.empty_cache()
            vram_after = compute_gpu_usage()
            pl_module.log(f"{step}_before", vram_before)
            pl_module.log(f"{step}_after", vram_after)
        else:
            torch.cuda.empty_cache()
        return None

    def on_validation_batch_end(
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
        return None

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if self.verbose:
            step = "on_validation_epoch_end"
            vram_before = compute_gpu_usage()
            torch.cuda.empty_cache()
            vram_after = compute_gpu_usage()
            pl_module.log(f"{step}_before", vram_before)
            pl_module.log(f"{step}_after", vram_after)
        else:
            torch.cuda.empty_cache()
        return None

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
        return None


class CheckUnusedParameters(pl.Callback):
    def on_after_backward(self, trainer: Trainer, pl_module: LightningModule) -> None:
        print("Checking for unused parameters")
        for name, param in pl_module.named_parameters():
            if param.grad is None:
                print(f"Parameter {name} has no gradient")
        return None
