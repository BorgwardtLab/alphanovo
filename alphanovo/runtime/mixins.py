"""Mixin classes for the ModelController."""

# Allow numpy scalar types for checkpoint loading (PyTorch 2.x security feature)
import contextlib
import math
import os
from collections.abc import Callable, Sequence
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import omegaconf
import pandas as pd
import torch
from lightning.pytorch.callbacks import ModelCheckpoint, RichModelSummary, RichProgressBar

with contextlib.suppress(AttributeError, TypeError):
    torch.serialization.add_safe_globals([np._core.multiarray.scalar])
from lightning.pytorch.loggers import CometLogger, CSVLogger, TensorBoardLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from loguru import logger
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.model.alphanovo import AlphaNovo, InferenceOutput
from alphanovo.model.casanovo import Casanovo
from alphanovo.model.context import ContextConfig
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.model.evaluate import get_batchable_metrics, get_unbatchable_metrics
from alphanovo.model.schedulers import CosineWarmupScheduler, LinearWarmupScheduler
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.callbacks import GradCheck, LogDecodedPeptides, MemoryUsage, SystemResourceLogger
from alphanovo.utils.data import _tensor_to_list, coerce_token_sequences, flatten_lists
from alphanovo.utils.progress import create_progress_bar


def supports_compilation() -> bool:
    """Check if the hardware supports PyTorch compilation.

    PyTorch's torch.compile requires CUDA compute capability 7.0 or higher
    (Volta architecture and newer).

    Returns
    -------
    bool
        True if compilation is supported, False otherwise.
    """
    if not torch.cuda.is_available():
        return False
    try:
        # Get compute capability of the first available GPU
        capability = torch.cuda.get_device_capability(0)
        # Check if compute capability is >= 7.0 (Volta and newer)
        return capability[0] >= 7
    except (RuntimeError, IndexError):
        # RuntimeError: device not available or other CUDA errors
        # IndexError: device index out of range
        return False


def is_compiled(module: torch.nn.Module) -> bool:
    """Check if a module is already compiled.

    Compiled modules in PyTorch have an `_orig_mod` attribute or state dict
    keys prefixed with `_orig_mod.`. This function checks both to determine
    if a module is already compiled.

    Parameters
    ----------
    module : torch.nn.Module
        Module to check

    Returns
    -------
    bool
        True if the module is already compiled, False otherwise
    """
    if not isinstance(module, torch.nn.Module):
        return False
    return hasattr(module, "_orig_mod") or any("_orig_mod." in k for k in module.state_dict())


class SetupMixin:
    """Mixin class for logger and callback setup methods."""

    config: Any
    loggers: list
    callbacks: list

    def _resolve_config_container(self) -> dict[str, Any]:
        """Resolve the config to a plain dict for hyperparameter logging.

        Attempts full resolution first.  Falls back to an unresolved
        container when custom resolvers (e.g. ``wandb_id``, ``comet_key``)
        cannot be resolved.
        """
        try:
            return omegaconf.OmegaConf.to_container(
                self.config,
                resolve=True,
                throw_on_missing=False,
            )
        except (
            omegaconf.errors.UnsupportedInterpolationType,
            omegaconf.errors.InterpolationResolutionError,
        ):
            logger.warning(
                "Could not fully resolve config interpolations for "
                "hyperparameter logging; falling back to unresolved values."
            )
            return omegaconf.OmegaConf.to_container(
                self.config,
                resolve=False,
                throw_on_missing=False,
            )

    def _setup_loggers(self) -> None:
        """Initialize all configured loggers.

        Loggers whose optional dependencies are missing (e.g. ``comet_ml``,
        ``wandb``) are silently skipped with a warning so the rest of the
        pipeline can proceed.
        """
        optional_loggers: list[tuple[str, Callable]] = []
        # CSV logger has no optional dependencies; always safe to create directly.
        if self.config.logs.csv.enable:
            self.loggers.append(self._create_csv_logger())
        if self.config.logs.tb.enable:
            optional_loggers.append(("TensorBoard", self._create_tensorboard_logger))
        if self.config.logs.wandb.enable:
            optional_loggers.append(("W&B", self._create_wandb_logger))
        if self.config.logs.comet.enable:
            optional_loggers.append(("Comet", self._create_comet_logger))

        for name, factory in optional_loggers:
            try:
                self.loggers.append(factory())
            except ImportError:
                logger.warning(f"{name} logger enabled but its dependency is not installed; skipping.")

    def _create_csv_logger(self) -> CSVLogger:
        """Create and return a CSV logger."""
        return CSVLogger(
            save_dir=self.config.logs.csv.save_dir,
            name=self.config.logs.csv.name,
        )

    def _create_tensorboard_logger(self) -> TensorBoardLogger:
        """Create and return a TensorBoard logger."""
        tb_logger = TensorBoardLogger(
            save_dir=self.config.logs.tb.save_dir,
            name=self.config.logs.tb.name,
            version=self.config.logs.tb.version,
        )
        tb_logger.log_hyperparams(self._resolve_config_container())
        return tb_logger

    def _create_wandb_logger(self) -> WandbLogger:
        """Create and return a Weights & Biases logger."""
        return WandbLogger(
            project=self.config.logs.wandb.project,
            entity=self.config.logs.wandb.entity,
            name=self.config.logs.wandb.name,
            id=self.config.logs.wandb.id,
            tags=self.config.logs.wandb.tags,
            notes=self.config.logs.wandb.notes,
            config=self._resolve_config_container(),
            log_model=self.config.logs.wandb.log_model,
            save_dir=self.config.logs.wandb.save_dir,
            resume=self.config.logs.wandb.resume,
        )

    def _create_comet_logger(self) -> CometLogger:
        """Create and return a Comet ML logger."""
        comet_logger = CometLogger(
            api_key=os.environ.get("COMET_API_KEY"),
            offline_directory=self.config.logs.comet.offline_directory,
            project=self.config.logs.comet.project,
            workspace=self.config.logs.comet.workspace,
            name=self.config.logs.comet.name,
            experiment_key=self.config.logs.comet.experiment_key,
            online=self.config.logs.comet.online,
            prefix=self.config.logs.comet.prefix,
        )
        comet_logger.experiment.log_parameters(self._resolve_config_container())
        if self.config.logs.comet.tags:
            comet_logger.experiment.add_tags(list(self.config.logs.comet.tags))
        return comet_logger

    def _setup_callbacks(self) -> None:
        """Initialize all configured callbacks."""
        if self.config.logs.wandb.log_decoded_peptides.enable:
            self.callbacks.append(LogDecodedPeptides(limit_rows=self.config.logs.wandb.log_decoded_peptides.limit_rows))
        if self.config.logs.system_resource_logger:
            self.callbacks.append(SystemResourceLogger())
        # Note: Preemption checkpoint saving is handled by Lightning's SLURMEnvironment(auto_requeue=True)
        # which saves hpc_ckpt_*.ckpt files and calls scontrol requeue automatically.
        if self.config.logs.model_summary.enable:
            self.callbacks.append(RichModelSummary(max_depth=self.config.logs.model_summary.max_depth))
        if self.config.logs.grad_check.enable:
            self.callbacks.append(GradCheck())
        if self.config.training.checkpoint.save_top_k is not None:
            self.callbacks.extend(self._create_checkpoint_callback())
        if self.config.logs.memory_usage.enable:
            self.callbacks.append(MemoryUsage())
        if self.config.logs.rich_progress_bar:
            self.callbacks.append(RichProgressBar())

    def _create_checkpoint_callback(self) -> list[ModelCheckpoint]:
        """Create and return model checkpoint callbacks.

        Returns two callbacks:
        1. A monitored callback that saves the best models based on peptide recall
        2. A periodic callback that saves every N steps regardless of validation
           (ensures checkpoints exist before first validation runs)
        """
        callbacks = []

        # Periodic checkpoint callback - saves every N steps WITHOUT monitoring
        # This ensures we have checkpoints even before validation runs
        if self.config.training.checkpoint.every_n_train_steps:
            periodic_callback = ModelCheckpoint(
                dirpath=self.config.training.checkpoint.model_save_folder_path,
                monitor=None,  # No monitoring - save unconditionally
                save_top_k=-1,  # Keep all periodic checkpoints
                filename="periodic-epoch{epoch:02d}-step{step:06d}",
                save_last=True,
                auto_insert_metric_name=False,
                enable_version_counter=False,
                every_n_train_steps=self.config.training.checkpoint.every_n_train_steps,
            )
            callbacks.append(periodic_callback)

        # Best model callback - saves top K based on validation peptide recall
        best_callback = ModelCheckpoint(
            dirpath=self.config.training.checkpoint.model_save_folder_path,
            monitor="val/pep_recall",
            mode="max",
            save_top_k=self.config.training.checkpoint.save_top_k,
            filename="model-epoch{epoch:02d}-step{step:06d}-peprecall{val/pep_recall:.4f}",
            auto_insert_metric_name=False,
            enable_version_counter=False,
            save_on_train_epoch_end=self.config.training.checkpoint.save_on_train_epoch_end,
        )
        callbacks.append(best_callback)

        return callbacks


class TrainingMixin:
    """Mixin class for training-related methods including scheduler and model initialization."""

    config: Any
    trainer: Any
    model: Any
    datamodule: Any
    alphabet: "Alphabet"

    @property
    def effective_batch_size(self) -> int:
        """Calculate the effective batch size."""
        if self.trainer is None:
            raise RuntimeError("Trainer must be initialized to calculate effective batch size.")

        return (
            self.config.loaders.train.batch_size
            * self.config.training.accumulate_grad_batches
            * self.trainer.num_devices
            * self.trainer.num_nodes
        )

    def _get_schedule_params(self) -> tuple[float, float]:
        """Compute warmup iterations and decay iterations.

        Computes warmup iterations and decay (non-warmup) iterations for both
        cosine and linear schedules.

        If max_steps > 0, it takes precedence over max_epochs for determining
        total training iterations.

        Returns
        -------
        tuple[float, float]
            (warmup_iters, non_warmup_iters)
        """
        # Determine total iterations: max_steps takes precedence if positive
        max_steps = self.config.training.max_steps
        if max_steps > 0:
            total_iters = max_steps
            logger.info(f"Using max_steps={max_steps} to determine total iterations")
        elif self.datamodule is not None and self.datamodule.train_dataset is not None:
            total_iters = math.ceil(
                len(self.datamodule.train_dataset) * self.config.training.max_epochs / self.effective_batch_size
            )
        else:
            total_iters = 1.0

        if self.config.training.warmup_iters < 1.0:
            warmup_iters = self.config.training.warmup_iters * total_iters
        else:
            warmup_iters = self.config.training.warmup_iters
            if warmup_iters > total_iters:
                raise ValueError(
                    f"Warmup iterations ({warmup_iters}) cannot exceed total iterations ({total_iters}). "
                    f"Adjust warmup_iters in config or increase dataset size/max_steps."
                )

        non_warmup_iters = total_iters - warmup_iters
        logger.info(f"Total iterations: {total_iters}, Warmup: {warmup_iters}, Decay: {non_warmup_iters}")
        return warmup_iters, non_warmup_iters

    def _compute_training_schedule(self) -> Callable[[Optimizer], LRScheduler]:
        """Compute the learning rate scheduler factory.

        Returns
        -------
        Callable[[Optimizer], LRScheduler]
            scheduler_factory
        """
        warmup_iters, non_warmup_iters = self._get_schedule_params()

        logger.info(f"Schedule type: {self.config.training.schedule_type}")
        logger.info(f"Warmup iterations: {warmup_iters}")
        if self.config.training.schedule_type == "cosine":
            return partial(
                CosineWarmupScheduler,
                warmup_iters=warmup_iters,
                decay_iters=non_warmup_iters,
            )
        if self.config.training.schedule_type == "linear":
            return partial(
                LinearWarmupScheduler,
                warmup_iters=warmup_iters,
                start_factor=self.config.training.linear.start_factor,
            )

        raise ValueError(f"Invalid schedule type: {self.config.training.schedule_type}")

    def _initialize_casanovo_model(self) -> Casanovo:
        """Initialize Casanovo model with configuration.

        Returns
        -------
        Casanovo
            Initialized Casanovo model
        """
        model_params = {
            "dim_model": self.config.model.dim_model,
            "n_head": self.config.model.n_head,
            "dim_feedforward": self.config.model.dim_feedforward,
            "n_layers": self.config.model.n_layers,
            "activation": self.config.model.activation,
            "norm_first": self.config.model.norm_first,
            "dropout": self.config.model.dropout,
            "dim_intensity": self.config.model.dim_intensity,
            "max_length": self.config.model.max_length,
            "max_charge": self.config.model.max_charge,
            "precursor_mass_tol": self.config.inference.precursor_mass_tol,
            "isotope_error_range": self.config.inference.isotope_error_range,
            "min_peptide_len": self.config.inference.min_peptide_len,
            "n_beams": self.config.model.n_beams,
            "top_match": self.config.model.top_match,
            "train_label_smoothing": self.config.training.train_label_smoothing,
            "schedule_type": self.config.training.schedule_type,
            "warmup_iters": self.config.training.warmup_iters,
            "polynomial_power": self.config.training.polynomial_power,
            "lr": self.config.training.learning_rate,
            "weight_decay": self.config.training.weight_decay,
            "alphabet": self.alphabet,
        }
        return Casanovo(**model_params)

    def _initialize_alphanovo_model(self) -> AlphaNovo:
        """Initialize AlphaNovo model with configuration.

        Returns
        -------
        AlphaNovo
            Initialized AlphaNovo model
        """
        context_config = ContextConfig(
            enabled=self.config.model.context_conditioning.enabled,
            dim=self.config.model.context_conditioning.dim,
            location=self.config.model.context_conditioning.location,
            dropout=self.config.model.context_conditioning.dropout,
        )

        model_params = {
            "dim_model": self.config.model.dim_model,
            "n_head": self.config.model.n_head,
            "dim_feedforward": self.config.model.dim_feedforward,
            "n_layers": self.config.model.n_layers,
            "activation": self.config.model.activation,
            "dropout": self.config.model.dropout,
            "dim_intensity": self.config.model.dim_intensity,
            "max_length": self.config.model.max_length,
            "max_charge": self.config.model.max_charge,
            "precursor_mass_tol": self.config.inference.precursor_mass_tol,
            "isotope_error_range": self.config.inference.isotope_error_range,
            "min_peptide_len": self.config.inference.min_peptide_len,
            "train_label_smoothing": self.config.training.train_label_smoothing,
            "schedule_type": self.config.training.schedule_type,
            "polynomial_power": self.config.training.polynomial_power,
            "warmup_iters": self.config.training.warmup_iters,
            "lr": self.config.training.learning_rate,
            "weight_decay": self.config.training.weight_decay,
            "norm_first": self.config.model.norm_first,
            "do_sample": self.config.model.do_sample,
            "alphabet": self.alphabet,
            "n_beams": self.config.model.n_beams,
            "top_k": self.config.model.top_k,
            "top_p": self.config.model.top_p,
            "temperature": self.config.model.temperature,
            "num_return_sequences": self.config.model.num_return_sequences,
            "use_constraints": self.config.model.use_constraints,
            "prediction_method": self.config.model.prediction_method,
            "precursor_encoding_mode": self.config.model.precursor_encoding.mode,
            "include_rt": self.config.model.precursor_encoding.include_rt,
            "context_config": context_config,
        }
        return AlphaNovo(**model_params)

    def _compile_model(self, model: pl.LightningModule) -> None:
        """Compile model components if enabled in configuration.

        This method is idempotent - safe to call multiple times. It checks if
        modules are already compiled before attempting to compile them again.

        Parameters
        ----------
        model : pl.LightningModule
            Model to compile

        Notes
        -----
        Compiled modules in PyTorch have an `_orig_mod` attribute. This method
        checks for this attribute to determine if a module is already compiled,
        preventing errors from attempting to compile an already-compiled module.
        """
        if not self.config.compute.compile:
            return

        if not supports_compilation():
            logger.warning(
                "Model compilation requested but hardware does not support it "
                "(requires CUDA compute capability >= 7.0). Skipping compilation."
            )
            return

        if hasattr(model, "model"):
            if isinstance(model.model, torch.nn.Module) and not is_compiled(model.model):
                model.model = torch.compile(model.model)
        elif hasattr(model, "encoder") and hasattr(model, "decoder"):
            if isinstance(model.encoder, torch.nn.Module) and not is_compiled(model.encoder):
                model.encoder = torch.compile(model.encoder)
            if isinstance(model.decoder, torch.nn.Module) and not is_compiled(model.decoder):
                model.decoder = torch.compile(model.decoder)

    def initialize_model(self, *, load_weights: bool = False) -> None:
        """Initialize the model based on configuration."""
        pl.seed_everything(
            self.config.training.seed.random_seed,
            workers=self.config.training.seed.workers,
        )

        if self.config.model.name == "casanovo":
            self.model = self._initialize_casanovo_model()
        elif "alphanovo" in self.config.model.name:  # Can be different variants of the model, e.g. alphanovo_reducer
            self.model = self._initialize_alphanovo_model()
        else:
            raise ValueError(f"Unknown model name: {self.config.model.name}")

        self._compile_model(self.model)

        if load_weights:
            self._load_model()

    def initialize_data_module(
        self,
        train_paths: str | None = None,
        valid_paths: str | None = None,
        test_paths: str | None = None,
    ) -> None:
        """Initialize the data module.

        Parameters
        ----------
        train_paths : str, optional
            A spectrum index for model training.
        valid_paths : str, optional
            A spectrum index for validation.
        test_paths : AnnotatedSpectrumIndex or SpectrumIndex, optional
            A spectrum index for evaluation or inference.
        """
        hf_shuffle_buffer_size = (
            int(self.config.data.hf_streaming.shuffle_buffer_size)
            if self.config.data.dataset_type == "streaming"
            else 1
        )
        preprocessing = PreprocessingConfig(
            n_peaks=int(self.config.preprocessing.n_peaks),
            min_mz=float(self.config.preprocessing.min_mz),
            max_mz=float(self.config.preprocessing.max_mz),
            min_intensity=float(self.config.preprocessing.min_intensity),
            remove_precursor_tol=float(self.config.preprocessing.remove_precursor_tol),
        )
        self.datamodule = DeNovoDataModule(
            train_paths=train_paths,
            valid_paths=valid_paths,
            test_paths=test_paths,
            limit_loaded_files=self.config.data.limit_loaded_files,
            preprocessing=preprocessing,
            n_workers=self.config.compute.n_workers,
            train_batch_size=self.config.loaders.train.batch_size,
            eval_batch_size=self.config.loaders.val.batch_size,
            dataset_type=self.config.data.dataset_type,
            is_preprocessed=self.config.loaders.is_preprocessed,
            min_sequence_coverage=self.config.preprocessing.min_sequence_coverage,
            alphabet=self.alphabet,
            seed=self.config.training.seed.random_seed,
            include_rt=self.config.model.precursor_encoding.include_rt,
            context_path=(self.config.data.context_path if self.config.model.context_conditioning.enabled else None),
            context_dim=self.config.model.context_conditioning.dim,
            shuffle_train=self.config.loaders.train.shuffle,
            shuffle_val=self.config.loaders.val.shuffle,
            hf_shuffle_buffer_size=hf_shuffle_buffer_size,
        )

    def _get_strategy(self) -> str | DDPStrategy:
        """Get the strategy for the Trainer.

        The DDP strategy works best when multiple GPUs are used. It can work
        for CPU-only, but definitely fails using MPS (the Apple Silicon chip)
        due to Gloo.

        For SLURM jobs with multiple tasks (srun), each task sees only 1 GPU
        via CUDA_VISIBLE_DEVICES, but we still need DDP for cross-task
        communication.

        Returns
        -------
        str | lightning.pytorch.strategies.DDPStrategy
            The strategy parameter for the Trainer.
        """
        timeout_s = int(os.environ.get("DDP_TIMEOUT_SECONDS", "1800"))
        ddp = DDPStrategy(timeout=timedelta(seconds=timeout_s))

        # CPU/MPS never use DDP
        if self.config.compute.accelerator in ("cpu", "mps"):
            return "auto"

        # Check for SLURM multi-task jobs (srun with multiple tasks)
        # Each task may only see 1 GPU, but we still need DDP for coordination
        slurm_ntasks = os.environ.get("SLURM_NTASKS")
        if slurm_ntasks is not None and int(slurm_ntasks) > 1:
            return ddp

        # Local multi-GPU: use DDP if multiple devices configured
        # Handle different device config formats:
        # - int (e.g., 2, -1 for all GPUs)
        # - list (e.g., [0], [0, 1])
        # - "auto" string
        devices = self.config.compute.devices
        n_configured_devices = 1
        if isinstance(devices, int):
            if devices == -1:
                n_configured_devices = torch.cuda.device_count()
            else:
                n_configured_devices = devices
        elif isinstance(devices, (list, tuple)):
            n_configured_devices = len(devices)
        elif devices == "auto":
            n_configured_devices = torch.cuda.device_count() if torch.cuda.is_available() else 1

        if n_configured_devices > 1 and torch.cuda.device_count() > 1:
            return ddp

        return "auto"

    @staticmethod
    def _is_compiled_checkpoint(weights: dict[str, Any]) -> bool:
        """Check if the weights are compiled."""
        if "state_dict" in weights:
            state_dict = weights["state_dict"]
            return any("_orig_mod." in k for k in state_dict)
        return False

    def _get_n_devices(self) -> int:
        devices = self.config.compute.devices
        if devices == "auto":
            n_devices = torch.cuda.device_count() if torch.cuda.is_available() else 1
        elif devices == -1:
            n_devices = torch.cuda.device_count()
        elif isinstance(devices, Sequence) and not isinstance(devices, str):
            n_devices = len(devices)
        elif devices in {"cpus", "mps"}:
            n_devices = 1
        else:
            n_devices = devices

        return n_devices

    @staticmethod
    def _get_latest_checkpoint(checkpoint_path: str | Path) -> str:
        """Get the latest checkpoint from a checkpoint directory.

        Sometimes the checkpoint dir looks like this:
        .
        ├── last.ckpt
        ├── last-v1.ckpt
        ├── model-epoch06-step186750-vloss1.3842.ckpt
        └── model-epoch09-step295687-vloss1.2790.ckpt.

        This function returns the real last checkpoint.
        """
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        other_lasts = sorted(checkpoint_path.parent.glob("last*.ckpt"), reverse=True)
        if len(other_lasts) == 0:
            return str(checkpoint_path)
        if len(other_lasts) == 1:
            return str(other_lasts[0])
        return str(other_lasts[1])

    def _load_model(self) -> None:
        """Load the model from the checkpoint."""
        check_point_path = self._get_latest_checkpoint(self.config.inference.model.checkpoint)
        logger.info(f"Loading model from {check_point_path}")
        checkpoint = torch.load(check_point_path, weights_only=False)

        state_dict = checkpoint["state_dict"]
        checkpoint_is_compiled = self._is_compiled_checkpoint(checkpoint)
        model_is_compiled = is_compiled(self.model)

        if checkpoint_is_compiled and not model_is_compiled:
            logger.info("Detected compiled checkpoint, stripping _orig_mod. prefix from keys")
            state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        elif not checkpoint_is_compiled and model_is_compiled:
            logger.info("Detected non-compiled checkpoint but compiled model, adding _orig_mod. prefix to keys")
            state_dict = {
                k.replace("encoder.", "encoder._orig_mod.").replace("decoder.", "decoder._orig_mod.")
                if k.startswith(("encoder.", "decoder."))
                else k: v
                for k, v in state_dict.items()
            }

        # Move state dict to CPU to avoid device mismatch in DDP setup
        # This ensures PyTorch Lightning can properly place tensors on correct devices
        state_dict = {k: v.cpu() for k, v in state_dict.items()}

        result = self.model.load_state_dict(state_dict)
        logger.info(f"Missing keys: {result.missing_keys}")
        logger.info(f"Unexpected keys: {result.unexpected_keys}")


class InferenceMixin:
    """Mixin class for inference-related methods."""

    config: Any
    model: Any
    alphabet: "Alphabet"

    def _process_predictions(self, predictions: list) -> pd.DataFrame:
        """Process raw predictions into a DataFrame.

        Parameters
        ----------
        predictions : list
            Raw predictions from trainer.predict()

        Returns
        -------
        pd.DataFrame
            Processed predictions with predicted_mz and tensors converted to lists
        """
        if self.config.model.name == "alphanovo":
            predictions = InferenceOutput.concat(predictions, self.model.alphabet)
            if predictions.prediction.dim() == 2:
                predictions.prediction = predictions.prediction.unsqueeze(1)
            # Take the first sequence for each spectrum for now
            predictions.prediction = predictions.prediction[:, 0, :]
            if predictions.conf is not None and predictions.conf.dim() > 1:
                predictions.conf = predictions.conf[:, 0]
            predictions_df = InferenceOutput.to_df(predictions)
            predictions_df.rename(columns={"conf": "score"}, inplace=True)
        else:
            predictions = flatten_lists(predictions)
            predictions_df = pd.DataFrame(
                predictions,
                columns=["truth", "prec_charge", "prec_mz", "peptide_prediction", "score", "aa_scores", "spec_idx"],
            )

        if "peptide_prediction" in predictions_df.columns and "prec_charge" in predictions_df.columns:
            predictions_df["predicted_mz"] = [
                self.alphabet.get_sequence_mass(seq, int(charge))
                for seq, charge in zip(
                    predictions_df["peptide_prediction"], predictions_df["prec_charge"], strict=False
                )
            ]

        return predictions_df.map(_tensor_to_list)

    def _compute_dataset_metrics(self, predictions_df: pd.DataFrame) -> dict[str, float]:
        """Compute metrics for the dataset predictions."""
        metric_values = {}
        logger.info(f"Computing metrics for {len(predictions_df)} predictions")
        batchable_metrics = get_batchable_metrics("test", self.alphabet)
        unbatchable_metrics = get_unbatchable_metrics("test", self.alphabet)

        pred_sequences = coerce_token_sequences(predictions_df["peptide_prediction"].tolist())
        target_sequences = coerce_token_sequences(predictions_df["truth"].tolist())
        prec_mz = torch.tensor(predictions_df["prec_mz"].values)
        prec_charge = torch.tensor(predictions_df["prec_charge"].values)
        scores = torch.as_tensor(pd.to_numeric(predictions_df["score"], errors="coerce").to_numpy())

        with create_progress_bar(show_progress=True) as progress:
            task = progress.add_task(
                "[cyan]Computing metrics...",
                total=len(batchable_metrics) + len(unbatchable_metrics),
            )
            for metric in batchable_metrics:
                progress.update(task, advance=1, description=f"[cyan]Computing {metric}...")
                batchable_metrics[metric].update(
                    preds=pred_sequences,
                    targets=target_sequences,
                    prec_mz=prec_mz,
                    prec_charge=prec_charge,
                    conf=scores,
                )
                metric_values[metric] = batchable_metrics[metric].compute()
            for metric in unbatchable_metrics:
                progress.update(
                    task,
                    advance=1,
                    description=f"[cyan]Computing {metric}...",
                )
                metric_values[metric] = unbatchable_metrics[metric].compute(
                    preds=pred_sequences,
                    targets=target_sequences,
                    prec_mz=prec_mz,
                    prec_charge=prec_charge,
                    conf=scores,
                )
        return metric_values
