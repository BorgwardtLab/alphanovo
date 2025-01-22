"""callbacks.py

This is a collection of custom callbacks for lightning.
"""

from typing import Any, Optional

import lightning.pytorch as pl
import pandas as pd
import psutil
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities import grad_norm
from lightning.pytorch.utilities.types import STEP_OUTPUT
from loguru import logger

from alphapeptseq.utils.ressources import compute_gpu_usage


def get_wandb_logger(trainer: Trainer) -> Optional[WandbLogger]:
    """Get the wandb logger from the trainer."""
    for pl_logger in trainer.loggers:
        if "wandb" in str(pl_logger):
            return pl_logger
    return None


class SetEpoch(pl.Callback):
    """A callback to set the epoch number for the dataset."""

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        epoch = trainer.current_epoch
        dataset = trainer.train_dataloader.dataset
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)


class PrintGPUUsage(pl.Callback):
    """Callback is mostly used for debugging and understanding the VRAM usage of the model."""

    def on_train_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        compute_gpu_usage("Train -- on_train_start")
        return None

    def on_train_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        compute_gpu_usage("Train -- on_train_epoch_start")
        return None

    def on_train_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Any,
        batch_idx: int,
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

    def on_train_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        compute_gpu_usage("Train - on_train_epoch_end")
        return None

    def on_train_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        compute_gpu_usage("Train - on_train_end")
        return None

    def on_validation_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        compute_gpu_usage("Validation - on_validation_start")
        return None

    def on_validation_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        compute_gpu_usage("Validation - on_validation_epoch_start")
        return None

    def on_validation_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Any,
        batch_idx: int,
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

    def on_validation_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        compute_gpu_usage("Validation - on_validation_end")
        return None


class SystemResourceLogger(pl.Callback):
    """Callback to log system resource usage."""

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
    """Callback to empty the cache after each batch."""

    def __init__(self, verbose: bool = False, limit_rows: int = 10) -> None:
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

    def on_validation_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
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
    """Callback to check for unused parameters after backward pass."""

    def on_after_backward(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        print("Checking for unused parameters")
        for name, param in pl_module.named_parameters():
            if param.grad is None:
                print(f"Parameter {name} has no gradient")
        return None


class LogDecodedPeptides(pl.Callback):
    """Callback to log decoded peptide sequences during training at specified intervals."""

    def __init__(self, limit_rows: int = 10):
        super().__init__()
        self.limit_rows = limit_rows

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx
    ):
        """Log the decoded peptides for debugging."""
        if trainer.log_every_n_steps is not None:
            # Assuming outputs is logits from the model
            spectra, precursor, truth = batch
            batch_size = spectra.shape[0]
            seq_len = truth.shape[1]
            vocab_size = len(pl_module.decoder.alphabet.tok_to_idx)
            pred = outputs.reshape(batch_size, seq_len, vocab_size)
            pred_tokens = torch.argmax(pred, dim=-1)
            if pl_module.decoder.reverse:
                pred_tokens = pred_tokens.flip(dims=[1])

            eos_idx = pl_module.decoder.alphabet.eos_idx
            seq_len = pred_tokens.shape[1]
            batch_size = pred_tokens.shape[0]

            # Ensure that all tensors are on the same device
            device = pred_tokens.device

            eos_mask = pred_tokens == eos_idx  # Shape: [batch_size, seq_len]

            positions = (
                torch.arange(seq_len, device=device)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )  # [batch_size, seq_len]

            seq_len_tensor = torch.tensor(seq_len, device=device)

            # Set positions where EOS occurs, else seq_len
            eos_positions = torch.where(
                eos_mask, positions, seq_len_tensor
            )  # [batch_size, seq_len]

            # Find the position of the first EOS token in each sequence
            first_eos_positions = eos_positions.min(dim=1)[0]  # [batch_size]

            # Create a valid_mask that includes tokens up to and including the first EOS token
            valid_mask = positions <= first_eos_positions.unsqueeze(
                1
            )  # [batch_size, seq_len]

            # Mask the tokens
            pred_tokens_masked = pred_tokens.masked_fill(
                ~valid_mask, pl_module.decoder.alphabet.padding_idx
            )

            # Now, detokenize each sequence
            predictions = []
            for seq in pred_tokens_masked:
                # Remove padding tokens
                # seq = seq[seq != pl_module.decoder.alphabet.padding_idx]
                # predictions.append(pl_module.decoder.detokenize(seq))
                peptide = "".join(
                    [
                        pl_module.decoder.alphabet.idx_to_tok[idx.item()]
                        for idx in seq
                        if idx.item() != pl_module.decoder.alphabet.padding_idx
                    ]
                )
                predictions.append(peptide)

            # Detokenize truths (same as before)
            truths = []
            for seq in truth:
                peptide = "".join(
                    [
                        pl_module.decoder.alphabet.idx_to_tok[idx.item()]
                        for idx in seq
                        if idx.item() != pl_module.decoder.alphabet.padding_idx
                    ]
                )
                truths.append(peptide)

            # Prepare data for logging (same as before)
            data = []
            for i in range(len(predictions)):
                data.append([truths[i], predictions[i]])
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

    Parameters
    ----------
    check_frequency : int, default=1
        How often to check gradients, in number of optimizer steps. Set to 0 to disable
        gradient checking.
    """

    def __init__(self):
        super().__init__()

    def on_before_optimizer_step(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, optimizer
    ):
        """Check the gradient norm of the model parameters.

        Parameters
        ----------
        trainer : pl.Trainer
            The PyTorch Lightning trainer instance
        pl_module : pl.LightningModule
            The PyTorch Lightning module being trained
        optimizer : torch.optim.Optimizer
            The optimizer performing the parameter update
        """
        # Compute the 2-norm for each layer
        # If using mixed precision, the gradients are already unscaled here
        # Check  if self.log_every_n_steps is set
        if trainer.log_every_n_steps is not None:
            if (trainer.global_step + 1) % trainer.log_every_n_steps == 0:
                encoder_norms = grad_norm(pl_module.encoder, norm_type=2)
                decoder_norms = grad_norm(pl_module.decoder, norm_type=2)
                norms = {
                    "grad_norm/encoder": encoder_norms,
                    "grad_norm/decoder": decoder_norms,
                }
                # logger.trace(f"Logged gradient norms")
                trainer.logger.log_metrics(norms, step=trainer.global_step)
