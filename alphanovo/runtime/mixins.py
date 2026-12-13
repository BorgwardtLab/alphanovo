"""Mixin classes for the ModelController."""

import os
from collections.abc import Callable, Iterator, Sequence
from datetime import timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import lightning.pytorch as pl
import omegaconf
import pandas as pd
import torch
from lightning.pytorch.callbacks import ModelCheckpoint, RichModelSummary, RichProgressBar
from lightning.pytorch.loggers import CometLogger, CSVLogger, TensorBoardLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from loguru import logger
from torch.nn.utils.rnn import pad_sequence

from alphanovo.dataset.augmentation import AugmentationConfig
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.model.alphanovo import AlphaNovo, InferenceOutput
from alphanovo.model.confidence_head import ConfidenceHead
from alphanovo.model.context import ContextConfig
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.model.evaluate import get_batchable_metrics, get_unbatchable_metrics
from alphanovo.model.optimizers import AdamWConfig, MuonConfig
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.callbacks import (
    FinalLastModelCheckpoint,
    GradCheck,
    LogDecodedPeptides,
    MemoryUsage,
    SystemResourceLogger,
)
from alphanovo.utils.data import PREDICTION_COLUMN_UNCALIBRATED_SCORE, canonicalize_predictions
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.metrics import MassAlignment, MassMetrics
from alphanovo.utils.progress import create_progress_bar
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS, validate_isolation_window_completeness

# Prediction columns read by InferenceMixin.compute_dataset_metrics.
DATASET_METRIC_COLUMNS = (
    "peptide_prediction",
    "truth",
    "prec_mz",
    "prec_charge",
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
    *ISOLATION_WINDOW_COLUMNS,
)

_INFERENCE_IGNORED_CHECKPOINT_PREFIXES = (
    "peptide_encoder.",
    "contrastive_loss.",
    "spectrum_pooler.",
    "peptide_pooler.",
    "fragment_annotation_head.",
    "composition_pooler.",
    "encoder_composition_head.",
    "decoder_composition_heads.",
)


class SetupMixin:
    """Mixin class for logger and callback setup methods."""

    config: Any
    loggers: list
    callbacks: list

    def _resolve_config_container(self) -> dict[str, Any]:
        """Resolve the config to a plain dict for hyperparameter logging."""
        return cast(
            "dict[str, Any]",
            omegaconf.OmegaConf.to_container(
                self.config,
                resolve=True,
                throw_on_missing=False,
            ),
        )

    def _setup_loggers(self) -> None:
        """Initialize all configured loggers."""
        factories: list[Callable] = []
        if self.config.logs.csv.enable:
            factories.append(self._create_csv_logger)
        if self.config.logs.tb.enable:
            factories.append(self._create_tensorboard_logger)
        if self.config.logs.wandb.enable:
            factories.append(self._create_wandb_logger)
        if self.config.logs.comet.enable:
            factories.append(self._create_comet_logger)

        for factory in factories:
            self.loggers.append(factory())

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

        Always returns the monitored callback that saves the best models based
        on validation peptide recall. When
        ``config.training.checkpoint.every_n_train_steps`` is set, a periodic
        callback that saves every N steps regardless of validation is prepended
        (so the returned order is ``[periodic, best]``), ensuring checkpoints
        exist before the first validation runs. Its ``last.ckpt`` holds the final weights.
        """
        callbacks = []

        # Periodic checkpoint callback - saves every N steps WITHOUT monitoring
        # This ensures we have checkpoints even before validation runs
        if self.config.training.checkpoint.every_n_train_steps:
            periodic_callback = FinalLastModelCheckpoint(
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
    resolved_training_schedule: Any = None

    @property
    def effective_batch_size(self) -> int:
        """Calculate the effective batch size."""
        if self.trainer is None:
            raise RuntimeError("Trainer must be initialized to calculate effective batch size.")

        return (
            self.config.loaders.train_batch_size
            * self.config.training.accumulate_grad_batches
            * self.trainer.num_devices
            * self.trainer.num_nodes
        )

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
        opt_cfg = self.config.optimizer
        if opt_cfg.type == "adamw":
            optimizer_config = AdamWConfig(
                lr=opt_cfg.lr,
                betas=(float(opt_cfg.betas[0]), float(opt_cfg.betas[1])),
                eps=opt_cfg.eps,
                weight_decay=opt_cfg.weight_decay,
                amsgrad=opt_cfg.amsgrad,
            )
        elif opt_cfg.type == "muon":
            optimizer_config = MuonConfig(
                lr=opt_cfg.lr,
                momentum=opt_cfg.momentum,
                nesterov=opt_cfg.nesterov,
                ns_steps=opt_cfg.ns_steps,
                weight_decay=opt_cfg.weight_decay,
                adjust_lr_fn=opt_cfg.adjust_lr_fn,
                adamw_lr=opt_cfg.adamw_lr,
                adamw_betas=(float(opt_cfg.adamw_betas[0]), float(opt_cfg.adamw_betas[1])),
                adamw_eps=opt_cfg.adamw_eps,
                adamw_weight_decay=opt_cfg.adamw_weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer type: {opt_cfg.type}")

        model_params = {
            "dim_model": self.config.model.dim_model,
            "decode_direction": self.config.model.decode_direction,
            "n_head": self.config.model.n_head,
            "dim_feedforward": self.config.model.dim_feedforward,
            "n_layers": self.config.model.n_layers,
            "encoder_n_layers": self.config.model.encoder_n_layers,
            "decoder_n_layers": self.config.model.decoder_n_layers,
            "activation": self.config.model.activation,
            "dropout": self.config.model.dropout,
            "dim_intensity": self.config.model.dim_intensity,
            "max_length": self.config.model.max_length,
            "max_charge": self.config.model.max_charge,
            "precursor_mass_tol": self.config.inference.precursor_mass_tol,
            "precursor_match_mode": self.config.inference.precursor_match_mode,
            "isotope_error_range": tuple(self.config.inference.isotope_error_range),
            "min_peptide_len": self.config.inference.min_peptide_len,
            "train_label_smoothing": self.config.training.train_label_smoothing,
            "schedule_type": self.config.training.schedule_type,
            "polynomial_power": self.config.training.polynomial_power,
            "cosine_end_lr_factor": self.config.training.cosine_end_lr_factor,
            "warmup_iters": self.config.training.warmup_iters,
            "override_checkpoint_lr": self.config.training.override_checkpoint_lr,
            "optimizer_config": optimizer_config,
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
            "encoder_use_precursor_pseudo_peak": self.config.model.precursor_encoding.encoder_pseudo_peak,
            "encoder_pseudo_peak_charge2": self.config.model.precursor_encoding.encoder_pseudo_peak_charge2,
            "rope_lambda_max": self.config.model.rope_lambda_max,
            "rope_lambda_min": self.config.model.rope_lambda_min,
            "partial_rotary_factor": self.config.model.partial_rotary_factor,
            "context_config": context_config,
            "token_dropout": self.config.model.token_dropout,
            "token_dropout_row_fraction": self.config.model.token_dropout_row_fraction,
            "varlen": self.config.model.varlen,
            "use_kv_cache": self.config.model.use_kv_cache,
            "enable_peak_features": self.config.model.enable_peak_features,
            "gradient_cosine_interval": self.config.training.gradient_cosine_interval,
            "multi_objective_config": omegaconf.OmegaConf.to_container(
                self.config.training.multi_objective, resolve=True
            ),
        }
        return AlphaNovo(**model_params)

    def initialize_model(self, *, load_weights: bool = False) -> None:
        """Initialize the model based on configuration."""
        pl.seed_everything(
            self.config.training.seed.random_seed,
            workers=self.config.training.seed.workers,
        )

        if "alphanovo" not in self.config.model.name:  # Can be different variants of the model, e.g. alphanovo_reducer
            raise ValueError(f"Unknown model name: {self.config.model.name}")

        if load_weights:
            self._load_model()
        else:
            self.model = self._initialize_alphanovo_model()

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
        test_paths : str, optional
            A spectrum index for evaluation or inference.
        """
        streaming = self.config.data.dataset_type == "streaming"
        hf_shuffle_buffer_size = int(self.config.data.hf_streaming.shuffle_buffer_size) if streaming else 1
        precursor_input = str(self.config.data.hf_streaming.precursor_input) if streaming else "observed"
        preprocessing = PreprocessingConfig(
            n_peaks=int(self.config.preprocessing.n_peaks),
            min_mz=float(self.config.preprocessing.min_mz),
            max_mz=float(self.config.preprocessing.max_mz),
            min_intensity=float(self.config.preprocessing.min_intensity),
            remove_precursor_tol=float(self.config.preprocessing.remove_precursor_tol),
        )
        augmentation_config = AugmentationConfig.from_mapping(self.config.augmentation)

        mo_cfg = self.config.training.multi_objective
        frag_enabled = mo_cfg.enabled and mo_cfg.fragment_annotation.enabled
        requires_fragment_labels = train_paths is not None and frag_enabled

        if requires_fragment_labels and self.config.data.dataset_type != "streaming":
            raise ValueError(
                "Fragment annotation labels required by the training configuration need dataset_type='streaming'. "
                "InMemoryDataset does not support peak field columns."
            )

        train_peak_field_columns = (
            ("fragment_types", "fragment_charges", "fragment_numbers")
            if train_paths is not None and frag_enabled
            else ()
        )

        self.datamodule = DeNovoDataModule(
            train_paths=train_paths,
            valid_paths=valid_paths,
            test_paths=test_paths,
            limit_loaded_files=self.config.data.limit_loaded_files,
            preprocessing=preprocessing,
            n_workers=self.config.compute.n_workers,
            train_batch_size=self.config.loaders.train_batch_size,
            eval_batch_size=self.config.loaders.val_batch_size,
            dataset_type=self.config.data.dataset_type,
            is_preprocessed=self.config.loaders.is_preprocessed,
            min_sequence_coverage=self.config.preprocessing.min_sequence_coverage,
            alphabet=self.alphabet,
            seed=self.config.training.seed.random_seed,
            precursor_match_mode=self.config.inference.precursor_match_mode,
            sort_by_precursor_mass=self.config.inference.sort_by_precursor_mass,
            include_rt=self.config.model.precursor_encoding.include_rt,
            context_path=(self.config.data.context_path if self.config.model.context_conditioning.enabled else None),
            context_dim=self.config.model.context_conditioning.dim,
            shuffle_train=self.config.loaders.train_shuffle,
            shuffle_val=self.config.loaders.val_shuffle,
            hf_shuffle_buffer_size=hf_shuffle_buffer_size,
            precursor_input=precursor_input,
            augmentation_config=augmentation_config,
            train_peak_field_columns=train_peak_field_columns,
            enable_peak_features=self.config.model.enable_peak_features,
            max_length=self.config.model.max_length,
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
        """Build the model with the checkpoint's vocabulary and load its weights, with its confidence head if any."""
        check_point_path = self._get_latest_checkpoint(self.config.inference.model.checkpoint)
        logger.info(f"Loading model from {check_point_path}")
        checkpoint = torch.load(check_point_path, map_location="cpu", weights_only=False)
        AlphaNovo.validate_checkpoint_decoder_directions(checkpoint, check_point_path)
        self.alphabet = Alphabet.from_checkpoint(checkpoint, check_point_path)
        self.model = self._initialize_alphanovo_model()

        state_dict = checkpoint["state_dict"]
        if self._is_compiled_checkpoint(checkpoint):
            logger.info("Detected compiled checkpoint, stripping _orig_mod. prefix from keys")
            state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}

        # Move state dict to CPU to avoid device mismatch in DDP setup
        # This ensures PyTorch Lightning can properly place tensors on correct devices
        state_dict = {k: v.cpu() for k, v in state_dict.items()}

        self.model.confidence_head = ConfidenceHead.from_checkpoint(checkpoint, state_dict=state_dict)
        result = self.model.load_state_dict(state_dict, strict=False)
        if result.missing_keys:
            raise RuntimeError(f"Checkpoint is missing required model weights: {result.missing_keys}")

        unexpected_required = [
            key for key in result.unexpected_keys if not key.startswith(_INFERENCE_IGNORED_CHECKPOINT_PREFIXES)
        ]
        if unexpected_required:
            raise RuntimeError(f"Checkpoint contains unexpected model weights: {unexpected_required}")
        if result.unexpected_keys:
            logger.info(
                "Skipped {} training-only auxiliary checkpoint tensors during inference.",
                len(result.unexpected_keys),
            )


class InferenceMixin:
    """Mixin class for inference-related methods."""

    config: Any
    model: Any
    alphabet: "Alphabet"

    def _split_prediction_blocks(self, predictions: list, spectra_per_block: int) -> Iterator[pd.DataFrame]:
        """Process raw predictions into DataFrames of at most ``spectra_per_block`` spectra.

        Beam-search outputs are expanded so that each beam becomes a separate
        row. A ``beam_rank`` column (0 = best) identifies the beam within each
        spectrum. Converting tokens to Python lists dominates memory after decoding,
        so spectra are converted block by block. Blocks follow ``spec_idx``, and
        all rows of one ``spec_idx``, including duplicates gathered from several
        ranks, share a block, so the concatenated blocks equal processing all
        spectra at once. Once the caller has finished a block, the spectra done and
        remaining are logged, so an interrupted run shows how far its outputs got.

        Parameters
        ----------
        predictions : list
            Raw predictions from trainer.predict(). The list is emptied once its
            outputs are concatenated, so that the per-batch tensors can be freed.
        spectra_per_block : int
            Distinct ``spec_idx`` values per block.

        Yields
        ------
        pd.DataFrame
            Processed predictions with predicted_mz and tensors converted to lists
        """
        output = InferenceOutput.concat(predictions, self.model.alphabet)
        predictions.clear()
        if output.prediction.dim() == 2:
            output.prediction = output.prediction.unsqueeze(1)
        if output.conf is not None and output.conf.dim() == 1:
            output.conf = output.conf.unsqueeze(1)
        if output.chosen_direction is not None and output.chosen_direction.dim() == 1:
            output.chosen_direction = output.chosen_direction.unsqueeze(1)
        if output.token_scores is not None and output.token_scores.dim() == 2:
            output.token_scores = output.token_scores.unsqueeze(1)
        if output.calibrated_score is not None and output.calibrated_score.dim() == 1:
            output.calibrated_score = output.calibrated_score.unsqueeze(1)
        if output.spec_idx is None:
            raise ValueError("Predictions without spec_idx cannot be split into blocks of spectra.")
        order = torch.argsort(output.spec_idx, stable=True)
        _, rows_per_spectrum = torch.unique_consecutive(output.spec_idx[order], return_counts=True)
        block_ends = rows_per_spectrum.cumsum(0)[spectra_per_block - 1 :: spectra_per_block].tolist()
        if not block_ends or block_ends[-1] != len(order):
            block_ends.append(len(order))
        n_spectra = len(rows_per_spectrum)
        for number, (start, stop) in enumerate(pairwise([0, *block_ends]), start=1):
            yield self._expand_beams(output.select(order[start:stop]))
            # The caller has finished the block when the generator resumes.
            spectra_done = min(number * spectra_per_block, n_spectra)
            logger.info(
                f"Finished block {number} of {len(block_ends)}: {spectra_done} of {n_spectra} spectra "
                f"post-processed, {n_spectra - spectra_done} remaining."
            )

    def _expand_beams(self, output: InferenceOutput) -> pd.DataFrame:
        num_beams = output.prediction.shape[1]
        batch_size = output.prediction.shape[0]

        pred_flat = output.prediction.reshape(batch_size * num_beams, -1)
        conf_flat = output.conf.reshape(batch_size * num_beams) if output.conf is not None else None
        chosen_direction_flat = (
            output.chosen_direction.reshape(batch_size * num_beams) if output.chosen_direction is not None else None
        )
        token_scores_flat = (
            output.token_scores.reshape(batch_size * num_beams, -1) if output.token_scores is not None else None
        )
        calibrated_score_flat = (
            output.calibrated_score.reshape(batch_size * num_beams) if output.calibrated_score is not None else None
        )
        spec_idx_flat = output.spec_idx.repeat_interleave(num_beams)
        gt_flat = output.gt_tokens.repeat_interleave(num_beams, dim=0) if output.gt_tokens is not None else None
        prec_flat = output.precursors.repeat_interleave(num_beams, dim=0)
        isolation_windows_flat = (
            output.isolation_windows.repeat_interleave(num_beams, dim=0)
            if output.isolation_windows is not None
            else None
        )
        beam_ranks = torch.arange(num_beams).repeat(batch_size)

        flat_output = InferenceOutput(
            prediction=pred_flat,
            conf=conf_flat,
            spec_idx=spec_idx_flat,
            gt_tokens=gt_flat,
            precursors=prec_flat,
            isolation_windows=isolation_windows_flat,
            chosen_direction=chosen_direction_flat,
            token_scores=token_scores_flat,
            calibrated_score=calibrated_score_flat,
        )
        predicted_mz = self.alphabet.calc_mass_batch_from_tokens(pred_flat, prec_flat[:, 1].long())
        predictions_df = InferenceOutput.to_df(flat_output)
        predictions_df["beam_rank"] = beam_ranks.tolist()
        predictions_df.rename(columns={"conf": PREDICTION_COLUMN_UNCALIBRATED_SCORE}, inplace=True)
        predictions_df["predicted_mz"] = predicted_mz.tolist()
        return canonicalize_predictions(predictions_df, beam_zero_only=False)

    def compute_dataset_metrics(self, predictions_df: pd.DataFrame) -> dict[str, Any]:
        """Compute the dataset metrics of the top-ranked candidates.

        Parameters
        ----------
        predictions_df : pd.DataFrame
            Labelled predictions with ``DATASET_METRIC_COLUMNS``; rows with a
            ``beam_rank`` other than 0 are ignored.

        Returns
        -------
        dict[str, Any]
            Metric values by name, as scalars or, for metrics with several
            outputs, dicts of scalars; ``format_metrics`` flattens them.
        """
        if "beam_rank" in predictions_df.columns:
            predictions_df = predictions_df[predictions_df["beam_rank"] == 0].reset_index(drop=True)
        metric_values = {}
        logger.info(f"Computing metrics for {len(predictions_df)} predictions")
        metrics = get_batchable_metrics(
            "test",
            self.alphabet,
            precursor_mass_tol=self.config.inference.precursor_mass_tol,
            precursor_match_mode=self.config.inference.precursor_match_mode,
            isotope_error_range=(
                int(self.config.inference.isotope_error_range[0]),
                int(self.config.inference.isotope_error_range[1]),
            ),
        )
        metrics.update(get_unbatchable_metrics("test", self.alphabet))

        def padded_tokens(column: str) -> torch.Tensor:
            sequences = coerce_token_sequences(predictions_df[column])
            return pad_sequence(sequences, batch_first=True, padding_value=self.alphabet.padding_idx)

        pred_sequences = padded_tokens("peptide_prediction")
        target_sequences = padded_tokens("truth")
        prec_mz = torch.tensor(predictions_df["prec_mz"].values)
        prec_charge = torch.tensor(predictions_df["prec_charge"].values)
        scores = torch.as_tensor(
            pd.to_numeric(predictions_df[PREDICTION_COLUMN_UNCALIBRATED_SCORE], errors="coerce").to_numpy()
        )
        iso_cols = list(ISOLATION_WINDOW_COLUMNS)
        isolation_windows = (
            torch.tensor(predictions_df[iso_cols].to_numpy(dtype=float))
            if validate_isolation_window_completeness(set(predictions_df.columns), where="predictions dataframe")
            else None
        )

        inputs: dict[str, torch.Tensor | MassAlignment | None] = {
            "preds": pred_sequences,
            "targets": target_sequences,
            "prec_mz": prec_mz,
            "prec_charge": prec_charge,
            "conf": scores,
        }
        alignments: dict[tuple[int, float, float], MassAlignment] = {}
        with create_progress_bar(show_progress=True) as progress:
            task = progress.add_task("[cyan]Computing metrics...", total=len(metrics))
            for name, metric in metrics.items():
                progress.update(task, advance=1, description=f"[cyan]Computing {name}...")
                kwargs = inputs.copy()
                if metric.isolation_windows_required:
                    kwargs["isolation_windows"] = isolation_windows
                if isinstance(metric, MassMetrics) and metric.accepts_alignment:
                    kwargs["alignment"] = metric.cached_alignment(pred_sequences, target_sequences, alignments)
                if metric.is_batchable:
                    metric.update(**kwargs)
                    metric_values[name] = metric.compute()
                else:
                    metric_values[name] = metric.compute_unbatched(**kwargs)
        return metric_values
