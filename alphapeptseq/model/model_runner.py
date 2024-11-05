"""Training and testing functionality for the de novo peptide sequencing
model."""

import glob
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import lightning.pytorch as pl
import omegaconf
import torch
import wandb
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    RichProgressBar,
)
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from loguru import logger
from omegaconf import DictConfig

from alphapeptseq.model.dataloader import DeNovoDataModule
from alphapeptseq.model.model import Spec2Pep
from alphapeptseq.utils.callbacks import SystemResourceLogger


class ModelRunner:
    """A class to run Casanovo models with WandB integration."""

    def __init__(
        self,
        config: DictConfig,
        model_filename: Optional[str] = None,
    ) -> None:
        """Initialize a ModelRunner with WandB support

        Parameters
        ----------
        config : DictConfig object
            The casanovo configuration.
        model_filename : str, optional
            The model filename is required for eval and de novo modes,
            but not for training a model from scratch.
        """
        self.config = config
        self.model_filename = model_filename

        # Initialized later:
        self.tmp_dir = None
        self.trainer = None
        self.model = None
        self.loaders = None
        self.writer = None

        # Configure loggers
        self.loggers = []

        if config.logs.csv.enable:
            csv_logger = CSVLogger(
                save_dir=config.logs.csv.save_dir,
                name=config.logs.csv.name,
            )
            self.loggers.append(csv_logger)

        if config.logs.tb.enable:
            tb_logger = TensorBoardLogger(
                save_dir=config.logs.tb.save_dir,
                name=config.logs.tb.name,
            )
            self.loggers.append(tb_logger)

        if self.config.logs.wandb.enable:
            wandb_logger = WandbLogger(
                project=config.logs.wandb.project,
                entity=config.logs.wandb.entity,
                name=config.logs.wandb.name,
                tags=config.logs.wandb.tags,
                notes=config.logs.wandb.notes,
                config=omegaconf.OmegaConf.to_container(
                    self.config,
                    resolve=True,
                    throw_on_missing=True,
                ),
                log_model=config.logs.wandb.log_model,
                save_dir=config.logs.wandb.save_dir,
            )
            self.loggers.append(wandb_logger)

        # Configure callbacks
        self.callbacks = [
            LearningRateMonitor(logging_interval="epoch"),
            SystemResourceLogger(),
        ]

        if not config.debug.enable:
            # * Note: RichProgressBar is not playing nice with ipython's embed function.
            self.callbacks.append(RichProgressBar())

        if config.save_top_k is not None:
            checkpoint_callback = ModelCheckpoint(
                dirpath=config.model_save_folder_path,
                monitor="valid_loss",
                mode="min",
                save_top_k=config.save_top_k,
                filename="model-{epoch:02d}-{valid_loss:.4f}",
            )
            self.callbacks.append(checkpoint_callback)

    def __enter__(self):
        """Enter the context manager"""
        self.tmp_dir = tempfile.TemporaryDirectory()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Cleanup on exit"""
        self.tmp_dir.cleanup()
        self.tmp_dir = None
        if self.writer is not None:
            self.writer.save()
        if wandb.run is not None:
            wandb.finish()

    def _get_full_config(self) -> Dict[str, Any]:
        """
        Get full configuration for WandB logging.
        """
        config_dict = {
            "model": {
                "dim_model": self.config.dim_model,
                "n_head": self.config.n_head,
                "dim_feedforward": self.config.dim_feedforward,
                "n_layers": self.config.n_layers,
                "dropout": self.config.dropout,
                "max_length": self.config.max_length,
                "residues": str(self.config.residues),
                "max_charge": self.config.max_charge,
            },
            "training": {
                "batch_size": self.config.batch_size.train,
                "eval_batch_size": self.config.batch_size.val,
                "max_epochs": self.config.max_epochs,
                "learning_rate": self.config.learning_rate,
                "weight_decay": self.config.weight_decay,
                "warmup_steps": self.config.warmup_iters,
                "cosine_period": self.config.cosine_schedule_period_iters,
            },
            "data": {
                "min_mz": self.config.min_mz,
                "max_mz": self.config.max_mz,
                "min_intensity": self.config.min_intensity,
                "remove_precursor_tol": self.config.remove_precursor_tol,
            },
        }
        return config_dict

    def train(
        self,
        train_peak_path: Iterable[str],
        valid_peak_path: Iterable[str],
    ) -> None:
        """Train the model with WandB logging enabled."""
        self.initialize_trainer(train=True)
        self.initialize_model(train=True)
        self.initialize_data_module(train_peak_path, valid_peak_path)
        self.loaders.setup()
        logger.info("Running validation loop first to check random weight init performance.")
        self.trainer.validate(self.model, self.loaders.val_dataloader())
        logger.info("Starting training loop.")
        self.trainer.fit(
            self.model,
            self.loaders.train_dataloader(),
            self.loaders.val_dataloader(),
        )
        logger.info("Wrapped up training loop. Running validation loop again to check trained model performance.")
        self.trainer.validate(self.model, self.loaders.val_dataloader())

    def evaluate(self, peak_path: Iterable[str]) -> None:
        """Evaluate peptide sequence preditions from a trained Casanovo model.

        Parameters
        ----------
        peak_path : iterable of str
            The path with MS data files for predicting peptide sequences.

        Returns
        -------
        self
        """
        self.initialize_trainer(train=False)
        self.initialize_model(train=False)

        self.initialize_data_module(test_index=peak_path)
        self.loaders.setup(stage="test", annotated=True)

        self.trainer.validate(self.model, self.loaders.test_dataloader())

    def predict(self, peak_path: Iterable[str], output: str) -> None:
        """Predict peptide sequences with a trained Casanovo model.

        Parameters
        ----------
        peak_path : iterable of str
            The path with the MS data files for predicting peptide sequences.
        output : str
            Where should the output be saved?

        Returns
        -------
        self
        """

        self.initialize_trainer(train=False)
        self.initialize_model(train=False)

        self.initialize_data_module(test_paths=peak_path)
        self.loaders.setup(stage="test", annotated=False)
        self.trainer.predict(self.model, self.loaders.test_dataloader())

    def initialize_trainer(self, train: bool) -> None:
        """Initialize the lightning Trainer.

        Parameters
        ----------
        train : bool
            Determines whether to set the trainer up for model training
            or evaluation / inference.
        """
        trainer_cfg = dict(
            accelerator=self.config.accelerator,
            devices=1,
            logger=self.loggers,
            callbacks=self.callbacks,
            log_every_n_steps=self.config.logs.log_every_n_steps,
        )

        if train:
            if self.config.devices is None:
                devices = "auto"
            else:
                devices = self.config.devices

            additional_cfg = dict(
                devices=devices,
                callbacks=self.callbacks,
                limit_train_batches=self.config.debug.limit_train_batches if self.config.debug.enable else None,
                limit_val_batches=self.config.debug.limit_val_batches if self.config.debug.enable else None,
                # plugins=LightningEnvironment(),
                enable_checkpointing=self.config.save_top_k is not None,
                max_epochs=self.config.max_epochs,
                num_sanity_val_steps=self.config.num_sanity_val_steps,
                strategy=self._get_strategy(),
                val_check_interval=self.config.val_check_interval,
                check_val_every_n_epoch=self.config.check_val_every_n_epoch,
            )
            trainer_cfg.update(additional_cfg)

        self.trainer = pl.Trainer(**trainer_cfg)

    def initialize_model(self, train: bool) -> None:
        """Initialize the Casanovo model.

        Parameters
        ----------
        train : bool
            Determines whether to set the model up for model training or
            evaluation / inference.
        """
        model_params = dict(
            dim_model=self.config.dim_model,
            n_head=self.config.n_head,
            dim_feedforward=self.config.dim_feedforward,
            n_layers=self.config.n_layers,
            dropout=self.config.dropout,
            dim_intensity=self.config.dim_intensity,
            max_length=self.config.max_length,
            residues=self.config.residues,
            max_charge=self.config.max_charge,
            precursor_mass_tol=self.config.precursor_mass_tol,
            isotope_error_range=self.config.isotope_error_range,
            min_peptide_len=self.config.min_peptide_len,
            n_beams=self.config.n_beams,
            top_match=self.config.top_match,
            train_label_smoothing=self.config.train_label_smoothing,
            warmup_iters=self.config.warmup_iters,
            cosine_schedule_period_iters=self.config.cosine_schedule_period_iters,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Reconfigurable non-architecture related parameters for a loaded model.
        loaded_model_params = dict(
            max_length=self.config.max_length,
            precursor_mass_tol=self.config.precursor_mass_tol,
            isotope_error_range=self.config.isotope_error_range,
            n_beams=self.config.n_beams,
            min_peptide_len=self.config.min_peptide_len,
            top_match=self.config.top_match,
            train_label_smoothing=self.config.train_label_smoothing,
            warmup_iters=self.config.warmup_iters,
            cosine_schedule_period_iters=self.config.cosine_schedule_period_iters,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        if self.model_filename is None:
            if train:
                self.model = Spec2Pep(**model_params)
                logger.info("Initialized a new Spec2Pep model from scratch.")
                return
            else:
                logger.error(
                    "A model file must be provided for evaluation or prediction."
                )
                raise ValueError("A model file must be provided")

        # Else a model file is provided (to continue training or for inference).

        if not Path(self.model_filename).exists():
            logger.error(
                f"Could not find the model weights at file {self.model_filename}"
            )
            raise FileNotFoundError(
                f"Could not find the model weights file at {self.model_filename}"
            )
        else:
            logger.info(f"Loading model from {self.model_filename}")

        # First try loading model details from the weights file, otherwise use
        # the provided configuration.
        device = torch.empty(1).device  # Use the default device.
        try:
            self.model = Spec2Pep.load_from_checkpoint(
                self.model_filename, map_location=device, **loaded_model_params
            )

            architecture_params = set(model_params.keys()) - set(
                loaded_model_params.keys()
            )
            for param in architecture_params:
                if model_params[param] != self.model.hparams[param]:
                    warnings.warn(
                        f"Mismatching {param} parameter in "
                        f"model checkpoint ({self.model.hparams[param]}) "
                        f"vs config file ({model_params[param]}); "
                        "using the checkpoint."
                    )
        except RuntimeError:
            # This only doesn't work if the weights are from an older version
            try:
                self.model = Spec2Pep.load_from_checkpoint(
                    self.model_filename,
                    map_location=device,
                    **model_params,
                )
            except RuntimeError:
                raise RuntimeError(
                    "Weights file incompatible with the current version of " "Casanovo."
                )

    def initialize_data_module(
        self,
        train_paths: Optional[str] = None,
        valid_paths: Optional[str] = None,
        test_paths: Optional[str] = None,
    ) -> None:
        """Initialize the data module

        Parameters
        ----------
        train_paths : str, optional
            A spectrum index for model training.
        valid_paths : str, optional
            A spectrum index for validation.
        test_paths : AnnotatedSpectrumIndex or SpectrumIndex, optional
            A spectrum index for evaluation or inference.
        """
        try:
            n_devices = self.trainer.num_devices
            train_bs = self.config.batch_size.train // n_devices
            eval_bs = self.config.batch_size.val // n_devices
        except AttributeError:
            raise RuntimeError("Please use `initialize_trainer()` first.")

        self.loaders = DeNovoDataModule(
            train_paths=train_paths,
            valid_paths=valid_paths,
            test_paths=test_paths,
            min_mz=self.config.min_mz,
            max_mz=self.config.max_mz,
            min_intensity=self.config.min_intensity,
            remove_precursor_tol=self.config.remove_precursor_tol,
            n_workers=self.config.compute.n_workers,
            train_batch_size=train_bs,
            eval_batch_size=eval_bs,
        )

    def _get_strategy(self) -> Union[str, DDPStrategy]:
        """Get the strategy for the Trainer.

        The DDP strategy works best when multiple GPUs are used. It can work
        for CPU-only, but definitely fails using MPS (the Apple Silicon chip)
        due to Gloo.

        Returns
        -------
        Union[str, DDPStrategy]
            The strategy parameter for the Trainer.

        """
        if self.config.accelerator in ("cpu", "mps"):
            return "auto"
        elif self.config.devices == 1:
            return "auto"
        elif torch.cuda.device_count() > 1:
            return DDPStrategy(find_unused_parameters=False, static_graph=True)
        else:
            return "auto"


def _get_peak_filenames(
    paths: Iterable[str], supported_ext: Iterable[str]
) -> List[str]:
    """
    Get all matching peak file names from the path pattern.

    Performs cross-platform path expansion akin to the Unix shell (glob, expand
    user, expand vars).

    Parameters
    ----------
    paths : Iterable[str]
        The path pattern(s).
    supported_ext : Iterable[str]
        Extensions of supported peak file formats.

    Returns
    -------
    List[str]
        The peak file names matching the path pattern.
    """
    found_files = set()
    print("paths", paths, supported_ext)
    for path in paths:
        path = os.path.expanduser(path)
        path = os.path.expandvars(path)
        for fname in glob.glob(path, recursive=True):
            if Path(fname).suffix.lower() in supported_ext:
                found_files.add(fname)
    print("found_files", found_files)
    return sorted(list(found_files))
