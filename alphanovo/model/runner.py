"""Training and testing functionality for the de novo peptide sequencing
model.
"""

import math
import os
import signal
import time
from collections.abc import Callable, Iterable
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import omegaconf
import pandas as pd
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, RichModelSummary, RichProgressBar
from lightning.pytorch.loggers import CometLogger, CSVLogger, TensorBoardLogger, WandbLogger
from lightning.pytorch.plugins.environments import SLURMEnvironment
from lightning.pytorch.strategies import DDPStrategy
from loguru import logger
from omegaconf import DictConfig
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from alphanovo.model.alphanovo import AlphaNovo, InferenceOutput
from alphanovo.model.casanovo import Casanovo
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.model.evaluate import get_batchable_metrics, get_unbatchable_metrics
from alphanovo.model.schedulers import CosineWarmupScheduler
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.callbacks import (
    GradCheck,
    LogDecodedPeptides,
    MemoryUsage,
    SaveOnPreemption,
    SetEpoch,
    SystemResourceLogger,
)
from alphanovo.utils.data import Results, _tensor_to_list, coerce_token_sequences, flatten_lists
from alphanovo.utils.progress import create_progress_bar


class ModelRunner:
    """A class to run models with logging integration."""

    def __init__(
        self,
        config: DictConfig,
    ) -> None:
        """Initialize a ModelRunner with WandB support.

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
            LearningRateMonitor(logging_interval="step"),
            SetEpoch(),
        ]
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

    def _setup_loggers(self) -> None:
        """Initialize all configured loggers."""
        if self.config.logs.csv.enable:
            self.loggers.append(self._create_csv_logger())
        if self.config.logs.tb.enable:
            self.loggers.append(self._create_tensorboard_logger())
        if self.config.logs.wandb.enable:
            self.loggers.append(self._create_wandb_logger())
        if self.config.logs.comet.enable:
            self.loggers.append(self._create_comet_logger())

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
        tb_logger.log_hyperparams(
            omegaconf.OmegaConf.to_container(
                self.config,
                resolve=True,
                throw_on_missing=True,
            )
        )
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
            config=omegaconf.OmegaConf.to_container(
                self.config,
                resolve=True,
                throw_on_missing=True,
            ),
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
        comet_logger.experiment.log_parameters(
            omegaconf.OmegaConf.to_container(
                self.config,
                resolve=True,
                throw_on_missing=True,
            )
        )
        if self.config.logs.comet.tags:
            comet_logger.experiment.add_tags(list(self.config.logs.comet.tags))
        return comet_logger

    def _setup_callbacks(self) -> None:
        """Initialize all configured callbacks."""
        if self.config.logs.wandb.log_decoded_peptides.enable:
            self.callbacks.append(LogDecodedPeptides(limit_rows=self.config.logs.wandb.log_decoded_peptides.limit_rows))
        if self.config.logs.system_resource_logger:
            self.callbacks.append(SystemResourceLogger())
        if self.config.training.checkpoint.save_on_preemption:
            self.callbacks.append(SaveOnPreemption())
        if self.config.logs.model_summary.enable:
            self.callbacks.append(RichModelSummary(max_depth=self.config.logs.model_summary.max_depth))
        if self.config.logs.grad_check.enable:
            self.callbacks.append(GradCheck())
        if self.config.training.checkpoint.save_top_k is not None:
            self.callbacks.append(self._create_checkpoint_callback())
        if self.config.logs.memory_usage.enable:
            self.callbacks.append(MemoryUsage())
        if not self.config.debug.enable:
            self.callbacks.append(RichProgressBar())

    def _create_checkpoint_callback(self) -> ModelCheckpoint:
        """Create and return a model checkpoint callback."""
        return ModelCheckpoint(
            dirpath=self.config.training.checkpoint.model_save_folder_path,
            monitor="pep_recall",
            mode="max",
            save_top_k=self.config.training.checkpoint.save_top_k,
            filename="model-epoch{epoch:02d}-step{step:06d}-pep_recall{pep_recall:.4f}",
            save_last=True,
            auto_insert_metric_name=False,
            enable_version_counter=False,
            every_n_train_steps=self.config.training.checkpoint.every_n_train_steps,
            save_on_train_epoch_end=self.config.training.checkpoint.save_on_train_epoch_end,
        )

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

    def train(
        self,
        train_peak_path: Iterable[str],
        valid_peak_path: Iterable[str],
        resume_from_checkpoint: str | None = None,
    ) -> None:
        """Train the model with WandB logging enabled."""
        self.initialize_trainer()
        self.initialize_data_module(train_peak_path, valid_peak_path)
        self.datamodule.setup()

        self.initialize_model(load_weights=False)
        if self.config.training.validate_before_training:
            logger.info("Running validation loop first to check the weight initialization performance.")
            self.trainer.validate(self.model, datamodule=self.datamodule)

        logger.info("Starting training loop.")

        self.trainer.fit(
            self.model,
            datamodule=self.datamodule,
            ckpt_path=resume_from_checkpoint,
        )
        logger.info("Wrapped up training loop. Running validation loop again to check trained model performance.")
        self.trainer.validate(self.model, datamodule=self.datamodule)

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
            if predictions.prediction.dim() == 2:
                predictions.prediction = predictions.prediction.unsqueeze(1)
            # Take the first sequence for each spectrum for now
            # TODO: add a way to change this if needed.
            predictions.prediction = predictions.prediction[:, 0, :]
            if predictions.conf is not None and predictions.conf.dim() > 1:
                predictions.conf = predictions.conf[:, 0]
            if predictions.conf is not None and predictions.conf.dim() > 1:
                predictions.conf = predictions.conf[:, 0]
            predictions_df = InferenceOutput.to_df(predictions)
            predictions_df.rename(columns={"conf": "score"}, inplace=True)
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

        return predictions_df.applymap(_tensor_to_list)

    def evaluate(self, peak_path: Iterable[str | Path], name: str | None = None) -> Results:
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
        Results
            Object containing:
            - metrics: Dictionary of performance metrics (precision, recall, etc.)
            - predictions: DataFrame with predicted sequences and ground truth
            - name: The name provided or None
            - runtime: Time taken for prediction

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
        }

        devices = "auto" if self.config.compute.devices is None else self.config.compute.devices

        additional_cfg = {
            "devices": devices,
            "callbacks": self.callbacks,
            "limit_train_batches": self.config.debug.limit_train_batches if self.config.debug.enable else None,
            "limit_val_batches": self.config.debug.limit_val_batches if self.config.debug.enable else None,
            "limit_test_batches": self.config.debug.limit_test_batches if self.config.debug.enable else None,
            "limit_predict_batches": self.config.debug.limit_predict_batches if self.config.debug.enable else None,
            "enable_checkpointing": self.config.training.checkpoint.save_top_k is not None,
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
        }
        trainer_cfg.update(additional_cfg)
        plugins = []

        if os.environ.get("SLURM_JOB_ID"):
            plugins.append(SLURMEnvironment(auto_requeue=True, requeue_signal=signal.SIGUSR1))
        if plugins:
            trainer_cfg["plugins"] = plugins

        logger.trace(f"Trainer configured with:\n{trainer_cfg}")
        self.trainer = pl.Trainer(**trainer_cfg)
        self._log_hardware_configuration()

    def _compute_non_warmup_iters(self) -> float:
        """Compute the number of non-warmup iterations."""
        training_cfg = self.config.training

        if "cosine" in training_cfg and "cosine_schedule_period_iters" in training_cfg.cosine:
            return training_cfg.cosine.cosine_schedule_period_iters

        if "cosine_schedule_period_iters" in training_cfg:
            logger.warning(
                "Found training.cosine_schedule_period_iters at the training root; prefer "
                "training.cosine.cosine_schedule_period_iters for new configs."
            )
            return training_cfg.cosine_schedule_period_iters

        raise ValueError("cosine_schedule_period_iters must be set under training.cosine")

    def _get_schedule_params(self) -> tuple[float, float]:
        """
        Compute warmup iterations and cosine schedule period.

        Computes warmup iterations for both cosine and linear schedules.
        Only computes cosine_schedule_period_iters when schedule_type is "cosine".
        For linear schedules, cosine_schedule_period_iters is set to 0.0 (unused).

        Returns
        -------
        tuple[float, float]
            (warmup_iters, cosine_schedule_period_iters)
        """
        if self.datamodule is not None and self.datamodule.train_dataset is not None:
            total_iters = math.ceil(
                len(self.datamodule.train_dataset) * self.config.training.max_epochs / self.effective_batch_size
            )
        else:
            total_iters = 1.0

        if self.config.training.warmup_iters < 1.0:
            warmup_iters = self.config.training.warmup_iters * total_iters
        else:
            warmup_iters = self.config.training.warmup_iters

        if self.config.training.schedule_type == "cosine":
            non_warmup_iters = self._compute_non_warmup_iters()
            if non_warmup_iters <= 1.0:
                non_warmup_iters = non_warmup_iters * total_iters
            logger.info(f"Non-warmup iterations: {non_warmup_iters}")
        return warmup_iters, non_warmup_iters

    def _compute_training_schedule(self) -> Callable[[Optimizer], LRScheduler]:
        """
        Compute the learning rate scheduler factory.

        Returns
        -------
        Callable[[Optimizer], LRScheduler]
            scheduler_factory
        """
        warmup_iters, cosine_schedule_period_iters = self._get_schedule_params()

        if self.config.training.schedule_type == "cosine":
            return partial(
                CosineWarmupScheduler,
                warmup_iters=warmup_iters,
                cosine_schedule_period_iters=cosine_schedule_period_iters,
            )
        if self.config.training.schedule_type == "linear":
            return partial(
                torch.optim.lr_scheduler.LinearLR,
                start_factor=self.config.training.linear.start_factor,
                end_factor=self.config.training.linear.end_factor,
                total_iters=cosine_schedule_period_iters,
            )

        logger.info(f"Schedule type: {self.config.training.schedule_type}")
        logger.info(f"Warmup iterations: {warmup_iters}")

        raise ValueError(f"Invalid schedule type: {self.config.training.schedule_type}")

    def _initialize_casanovo_model(self, scheduler_factory: Callable[[Optimizer], LRScheduler]) -> Casanovo:
        """
        Initialize Casanovo model with configuration.

        Parameters
        ----------
        scheduler_factory : Callable[[Optimizer], LRScheduler]
            Factory function to create the learning rate scheduler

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
            "scheduler_factory": scheduler_factory,
            "lr": self.config.training.learning_rate,
            "weight_decay": self.config.training.weight_decay,
            "alphabet": self.alphabet,
        }
        return Casanovo(**model_params)

    def _initialize_alphanovo_model(self, scheduler_factory: Callable[[Optimizer], LRScheduler]) -> AlphaNovo:
        """
        Initialize AlphaNovo model with configuration.

        Parameters
        ----------
        scheduler_factory : Callable[[Optimizer], LRScheduler]
            Factory function to create the learning rate scheduler

        Returns
        -------
        AlphaNovo
            Initialized AlphaNovo model
        """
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
            "scheduler_factory": scheduler_factory,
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
        }
        return AlphaNovo(**model_params)

    def _compile_model(self, model: pl.LightningModule) -> None:
        """
        Compile model components if enabled in configuration.

        Parameters
        ----------
        model : pl.LightningModule
            Model to compile
        """
        if not self.config.compute.compile:
            return

        if hasattr(model, "model"):
            model.model = torch.compile(model.model)
        elif hasattr(model, "encoder") and hasattr(model, "decoder"):
            model.encoder = torch.compile(model.encoder)
            model.decoder = torch.compile(model.decoder)

    def initialize_model(self, *, load_weights: bool = False) -> None:
        """Initialize the model based on configuration."""
        pl.seed_everything(
            self.config.training.seed.random_seed,
            workers=self.config.training.seed.workers,
        )

        scheduler_factory = self._compute_training_schedule()

        if self.config.model.name == "casanovo":
            self.model = self._initialize_casanovo_model(scheduler_factory)
        elif self.config.model.name in ["llama", "gpt2"]:
            self.model = self._initialize_spectrum_decoder_model()
        elif "alphanovo" in self.config.model.name:  # Can be different variants of the model, e.g. alphanovo_reducer
            self.model = self._initialize_alphanovo_model(scheduler_factory)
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
        self._get_loader_state_from_ckpt()

        self.datamodule = DeNovoDataModule(
            train_paths=train_paths,
            valid_paths=valid_paths,
            test_paths=test_paths,
            limit_loaded_files=self.config.data.limit_loaded_files,
            min_mz=self.config.preprocessing.min_mz,
            max_mz=self.config.preprocessing.max_mz,
            min_intensity=self.config.preprocessing.min_intensity,
            remove_precursor_tol=self.config.preprocessing.remove_precursor_tol,
            n_workers=self.config.compute.n_workers,
            train_batch_size=self.config.loaders.train.batch_size,
            eval_batch_size=self.config.loaders.val.batch_size,
            dataset_type=self.config.data.dataset_type,
            is_preprocessed=self.config.loaders.is_preprocessed,
            min_sequence_coverage=self.config.preprocessing.min_sequence_coverage,
            alphabet=self.alphabet,
            n_peaks=self.config.preprocessing.n_peaks,
            seed=self.config.training.seed.random_seed,
            fit_epoch_progress=self.fit_epoch_progress,
            fit_step_progress=self.fit_step_progress,
        )

    def _get_loader_state_from_ckpt(self) -> None:
        """Get the state of the dataloader."""
        if self.config.training.resume_from_checkpoint is None:
            self.fit_epoch_progress = 0
            self.fit_step_progress = 0
        else:
            checkpoint = torch.load(self.config.training.resume_from_checkpoint, weights_only=False)
            self.fit_epoch_progress = checkpoint["epoch"]
            self.fit_step_progress = checkpoint["loops"]["fit_loop"]["epoch_loop.batch_progress"]["current"][
                "processed"
            ]

    def _get_strategy(self) -> str | DDPStrategy:
        """Get the strategy for the Trainer.

        The DDP strategy works best when multiple GPUs are used. It can work
        for CPU-only, but definitely fails using MPS (the Apple Silicon chip)
        due to Gloo.

        Returns
        -------
        Union[str, DDPStrategy]
            The strategy parameter for the Trainer.

        """
        if self.config.compute.accelerator in ("cpu", "mps") or self.config.compute.devices == 1:
            return "auto"
        if torch.cuda.device_count() > 1:
            return "ddp"
            # return DDPStrategy(find_unused_parameters=True, static_graph=True)
        return "auto"

    @staticmethod
    def _is_compiled_checkpoint(weights: dict[str, Any]) -> bool:
        """Check if the weights are compiled."""
        if "state_dict" in weights:
            state_dict = weights["state_dict"]
            return any("_orig_mod." in k for k in state_dict)
        return False

    def _compute_dataset_metrics(self, predictions_df: pd.DataFrame) -> dict[str, float]:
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

    def _get_n_devices(self) -> int:
        if self.config.compute.devices == "auto":
            n_devices = torch.cuda.device_count() if torch.cuda.is_available() else 1
        elif self.config.compute.devices == -1:
            n_devices = torch.cuda.device_count()
        elif self.config.compute.devices in {"cpus", "mps"}:
            n_devices = 1
        else:
            n_devices = self.config.compute.devices

        return n_devices

    def _get_full_config(self) -> dict[str, Any]:
        """Get full configuration for WandB logging."""
        return {
            "model": {
                "dim_model": self.config.model.dim_model,
                "n_head": self.config.model.n_head,
                "dim_feedforward": self.config.model.dim_feedforward,
                "n_layers": self.config.model.n_layers,
                "dropout": self.config.model.dropout,
                "max_length": self.config.model.max_length,
                "max_charge": self.config.model.max_charge,
            },
            "training": {
                "batch_size": self.config.loaders.train.batch_size,
                "eval_batch_size": self.config.loaders.val.batch_size,
                "max_epochs": self.config.training.max_epochs,
                "learning_rate": self.config.training.learning_rate,
                "weight_decay": self.config.training.weight_decay,
                "warmup_steps": self.config.training.warmup_iters,
                "cosine_period": self.config.training.cosine_schedule_period_iters,
            },
            "data": {
                "min_mz": self.config.preprocessing.min_mz,
                "max_mz": self.config.preprocessing.max_mz,
                "min_intensity": self.config.preprocessing.min_intensity,
                "remove_precursor_tol": self.config.preprocessing.remove_precursor_tol,
            },
        }

    @staticmethod
    def _get_latest_checkpoint(checkpoint_path: str | Path) -> str:
        """
        Sometimes the checkpoint dir looks like this:
        .
        ├── last.ckpt
        ├── last-v1.ckpt
        ├── model-epoch06-step186750-vloss1.3842.ckpt
        ├── model-epoch06-step194531-vloss1.3738.ckpt
        ├── model-epoch06-step202312-vloss1.3541.ckpt
        ├── ...
        └── model-epoch09-step295687-vloss1.2790.ckpt.

        This function essentially returns the real last checkpoint.

        ["last.ckpt", "last-v1.ckpt", "last-v2.ckpt", "last-v3.ckpt"]
        gets sorted to
        ["last.ckpt", "last-v3.ckpt", "last-v2.ckpt", "last-v1.ckpt"]

        So we need to return the second checkpoint when there are more
        than 1.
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

        # Handle compiled model/checkpoint mismatch
        state_dict = checkpoint["state_dict"]
        checkpoint_is_compiled = self._is_compiled_checkpoint(checkpoint)
        model_is_compiled = any("_orig_mod." in k for k in self.model.state_dict())

        if checkpoint_is_compiled and not model_is_compiled:
            # Checkpoint is compiled but model is not -> strip _orig_mod.
            logger.info("Detected compiled checkpoint, stripping _orig_mod. prefix from keys")
            state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        elif not checkpoint_is_compiled and model_is_compiled:
            # Checkpoint is not compiled but model is -> add _orig_mod.
            logger.info("Detected non-compiled checkpoint but compiled model, adding _orig_mod. prefix to keys")
            state_dict = {
                k.replace("encoder.", "encoder._orig_mod.").replace("decoder.", "decoder._orig_mod.")
                if k.startswith(("encoder.", "decoder."))
                else k: v
                for k, v in state_dict.items()
            }

        result = self.model.load_state_dict(state_dict)
        logger.info(f"Missing keys: {result.missing_keys}")
        logger.info(f"Unexpected keys: {result.unexpected_keys}")

    def _log_hardware_configuration(self) -> None:
        """Log the hardware configuration."""
        logger.info("Training run configuration:")
        logger.info(f"Effective batch size: {self.effective_batch_size}")
        logger.info(f"Number of devices: {self.trainer.num_devices}")
        logger.info(f"Number of nodes: {self.trainer.num_nodes}")
        logger.info(f"Number of GPUs: {self.trainer.world_size}")
