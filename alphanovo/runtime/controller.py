"""Training and testing functionality for the de novo peptide sequencing model."""

import os
import signal
import time
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.plugins.environments import SLURMEnvironment
from loguru import logger
from omegaconf import DictConfig

from alphanovo.model.distributed import get_world_size_and_rank, log_rank_zero
from alphanovo.runtime.mixins import InferenceMixin, SetupMixin, TrainingMixin
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.callbacks import SetEpoch
from alphanovo.utils.data import Results


def find_latest_checkpoint(checkpoint_dir: str | Path) -> str | None:
    """Find the latest checkpoint in a directory.

    Searches for checkpoints in priority order:
    1. last.ckpt (preferred - saved by ModelCheckpoint with save_last=True)
    2. hpc_ckpt_*.ckpt (Lightning's preemption checkpoints from SLURMEnvironment)
    3. model-*.ckpt (regular model checkpoints, sorted by name descending)

    Parameters
    ----------
    checkpoint_dir : str | Path
        Directory to search for checkpoints.

    Returns
    -------
    str | None
        Path to the latest checkpoint, or None if no checkpoint found.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None

    # Priority 1: last.ckpt (ModelCheckpoint with save_last=True)
    last_ckpt = checkpoint_dir / "last.ckpt"
    if last_ckpt.exists():
        return str(last_ckpt)

    # Priority 2: hpc_ckpt_*.ckpt (Lightning's SLURM preemption checkpoints)
    hpc_ckpts = sorted(checkpoint_dir.glob("hpc_ckpt_*.ckpt"), reverse=True)
    if hpc_ckpts:
        return str(hpc_ckpts[0])

    # Priority 3: model-*.ckpt (regular checkpoints, newest first)
    model_ckpts = sorted(checkpoint_dir.glob("model-*.ckpt"), reverse=True)
    if model_ckpts:
        return str(model_ckpts[0])

    return None


class ModelController(SetupMixin, TrainingMixin, InferenceMixin):
    """A class to run models with logging integration."""

    def __init__(
        self,
        config: DictConfig,
    ) -> None:
        """Initialize a ModelController with WandB support.

        Parameters
        ----------
        config : DictConfig object
            The casanovo configuration.
        model_filename : str, optional
            The model filename is required for eval and de novo modes,
            but not for training a model from scratch.
        """
        self.config = config
        self.alphabet = Alphabet(reverse=self.config.preprocessing.reverse)

        # Initialized later:
        self.tmp_dir = None
        self.trainer = None
        self.model = None
        self.datamodule = None
        self.writer = None

        # Configure loggers
        self.loggers = []
        os.makedirs(config.logs.path, exist_ok=True)
        self._setup_loggers()

        # Configure callbacks
        self.callbacks = [
            SetEpoch(),
        ]
        if self.loggers:
            self.callbacks.append(LearningRateMonitor(logging_interval="step"))
        self._setup_callbacks()

        if torch.cuda.is_available():
            device_properties = torch.cuda.get_device_properties(0)
            if (
                hasattr(device_properties, "major")
                and device_properties.major >= 8
                and (str(self.config.training.precision) in {"16-mixed", "32", "32-true"})
            ):
                logger.info("Ampere+ GPU detected, setting float32 matmul precision to 'medium' (TF32)")
                torch.set_float32_matmul_precision("medium")

    def _resolve_checkpoint_path(self, resume_from_checkpoint: str | None = None) -> str | None:
        """Resolve the checkpoint path for resumption.

        Parameters
        ----------
        resume_from_checkpoint : str | None
            - None or "auto": Auto-discover latest checkpoint in checkpoint directory
            - "none" or "false": Explicitly don't resume (start fresh)
            - Any other string: Use as checkpoint path

        Returns
        -------
        str | None
            Resolved checkpoint path, or None if not resuming.
        """
        # Check explicit argument first, then config
        ckpt_value = resume_from_checkpoint
        if ckpt_value is None:
            ckpt_value = self.config.training.resume_from_checkpoint

        # Explicit no-resume
        if ckpt_value in ("none", "false", False):
            log_rank_zero("info", "Checkpoint resumption explicitly disabled")
            return None

        # Explicit path
        if ckpt_value is not None and ckpt_value != "auto":
            if Path(ckpt_value).exists():
                log_rank_zero("info", f"Resuming from specified checkpoint: {ckpt_value}")
                return ckpt_value
            log_rank_zero("warning", f"Specified checkpoint not found: {ckpt_value}")
            return None

        # Auto-discover
        checkpoint_dir = self.config.training.checkpoint.model_save_folder_path
        ckpt_path = find_latest_checkpoint(checkpoint_dir)
        if ckpt_path:
            log_rank_zero("info", f"Auto-discovered checkpoint: {ckpt_path}")
        else:
            log_rank_zero("info", f"No checkpoint found in {checkpoint_dir}, starting fresh")
        return ckpt_path

    def train(
        self,
        train_peak_path: Iterable[str],
        valid_peak_path: Iterable[str],
        resume_from_checkpoint: str | None = None,
    ) -> None:
        """Train the model with WandB logging enabled.

        Checkpoint resumption behavior:
        - If resume_from_checkpoint is a path, use that checkpoint
        - If resume_from_checkpoint is None or "auto", auto-discover the latest
          checkpoint in the checkpoint directory
        - If resume_from_checkpoint is "none" or False, explicitly don't resume
        """
        ckpt_path = self._resolve_checkpoint_path(resume_from_checkpoint)

        self.initialize_trainer()
        self.initialize_data_module(train_peak_path, valid_peak_path)
        self.datamodule.setup()

        self.initialize_model(load_weights=False)

        if self.config.training.validate_before_training:
            log_rank_zero("info", "Running validation loop first to check the weight initialization performance.")
            self.trainer.validate(self.model, datamodule=self.datamodule)

        log_rank_zero("info", "Starting training loop.")

        self.trainer.fit(
            self.model,
            datamodule=self.datamodule,
            ckpt_path=ckpt_path,
        )
        log_rank_zero("info", "Wrapped up training loop.")

    def evaluate(self, peak_path: Iterable[str | Path], name: str | None = None) -> Results | None:
        """Evaluate peptide sequence predictions from a trained model.

        This method requires annotated data (ground truth peptide sequences) to compute
        performance metrics. Use `predict()` instead for unannotated data where no
        ground truth is available.

        Parameters
        ----------
        peak_path : iterable of str
            The path with MS data files for predicting peptide sequences.
            The data must include ground truth peptide sequence annotations.
        name : str, optional
            Name for this evaluation run, used in the returned Results object.

        Returns
        -------
        Results | None
            On rank 0, an object containing:
            - metrics: Dictionary of performance metrics (precision, recall, etc.)
            - predictions: DataFrame with predicted sequences and ground truth
            - name: The name provided or None
            - runtime: Time taken for prediction
            Returns ``None`` on non-rank-0 processes in distributed settings.

        See Also
        --------
        predict : For making predictions on unannotated data without computing metrics.
        """
        self.initialize_trainer()
        self.initialize_model(load_weights=True)
        self.initialize_data_module(test_paths=peak_path)

        self.datamodule.setup(stage="test", annotated=True)
        tic = time.time()
        predictions = self.trainer.predict(self.model, self.datamodule)
        toc = time.time()

        _, rank = get_world_size_and_rank()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

        if rank != 0:
            return None

        predictions_df = self._process_predictions(predictions)

        if "truth" in predictions_df.columns and self.config.inference.compute_metrics:
            metrics = self._compute_dataset_metrics(predictions_df)
            return Results(
                metrics=metrics,
                predictions=predictions_df,
                name=name,
                runtime=timedelta(seconds=toc - tic),
            )
        return Results(
            metrics=None,
            predictions=predictions_df,
            name=name,
            runtime=timedelta(seconds=toc - tic),
        )

    def predict(self, peak_path: Iterable[str], output: str) -> None:
        """Predict peptide sequences with a trained model.

        This method works with unannotated data (no ground truth required) and does not
        compute performance metrics. Use `evaluate()` instead if you have annotated data
        and want to assess model performance.

        Parameters
        ----------
        peak_path : iterable of str
            The path with the MS data files for predicting peptide sequences.
            Ground truth annotations are not required.
        output : str
            Where the predictions should be saved.

        Returns
        -------
        None

        See Also
        --------
        evaluate : For evaluating model performance on annotated data with metrics.
        """
        self.initialize_trainer()
        self.initialize_model(load_weights=True)
        self.initialize_data_module(test_paths=peak_path)
        self.datamodule.setup(stage="test", annotated=False)
        predictions = self.trainer.predict(self.model, self.datamodule)

        _, rank = get_world_size_and_rank()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

        if rank == 0:
            predictions_df = self._process_predictions(predictions)
            predictions_df.to_csv(output, index=False)

    def initialize_trainer(self) -> None:
        """Initialize the lightning Trainer."""
        trainer_cfg = {
            "accelerator": self.config.compute.accelerator,
            "devices": 1,
            "logger": self.loggers,
            "callbacks": self.callbacks,
            "log_every_n_steps": self.config.logs.log_every_n_steps,
            "default_root_dir": self.config.logs.path,
        }

        devices = "auto" if self.config.compute.devices is None else self.config.compute.devices

        additional_cfg = {
            "devices": devices,
            "num_nodes": self.config.compute.num_nodes,
            "callbacks": self.callbacks,
            "limit_train_batches": self.config.debug.limit_train_batches if self.config.debug.enable else None,
            "limit_val_batches": self.config.debug.limit_val_batches if self.config.debug.enable else None,
            "limit_test_batches": self.config.debug.limit_test_batches if self.config.debug.enable else None,
            "limit_predict_batches": self.config.debug.limit_predict_batches if self.config.debug.enable else None,
            "enable_checkpointing": self.config.training.checkpoint.save_top_k is not None,
            "max_steps": self.config.training.max_steps,
            "max_epochs": self.config.training.max_epochs,
            "num_sanity_val_steps": self.config.training.num_sanity_val_steps,
            "strategy": self._get_strategy(),
            "val_check_interval": self.config.training.val_check_interval,
            "check_val_every_n_epoch": self.config.training.check_val_every_n_epoch,
            "deterministic": self.config.training.deterministic,
            "precision": self.config.training.precision,
            "gradient_clip_val": self.config.training.gradient_clip_val,
            "gradient_clip_algorithm": self.config.training.gradient_clip_algorithm,
            "accumulate_grad_batches": self.config.training.accumulate_grad_batches,
            "reload_dataloaders_every_n_epochs": self.config.training.reload_dataloaders_every_n_epochs,
            "use_distributed_sampler": True,
        }
        trainer_cfg.update(additional_cfg)
        plugins = []

        if os.environ.get("SLURM_JOB_ID"):
            plugins.append(SLURMEnvironment(auto_requeue=True, requeue_signal=signal.SIGUSR1))
        if plugins:
            trainer_cfg["plugins"] = plugins

        logger.trace(f"Trainer configured with:\n{trainer_cfg}")
        self.trainer = pl.Trainer(**trainer_cfg)
