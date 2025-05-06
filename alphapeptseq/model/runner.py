"""Training and testing functionality for the de novo peptide sequencing
model.
"""

import glob
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Type, Union

import lightning.pytorch as pl
import omegaconf
import torch
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    RichModelSummary,
    RichProgressBar,
)
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from loguru import logger
from omegaconf import DictConfig

from alphapeptseq.constants import (
    MASS_EQUIVALENCES,
    SMILES_EQUIVALENCES,
    TOKENS,
)
from alphapeptseq.model.casanovo import Casanovo
from alphapeptseq.model.datamodule import DeNovoDataModule
from alphapeptseq.model.decoder import SpectrumDecoder
from alphapeptseq.tokenizers import (
    Alphabet,
)
from alphapeptseq.utils.callbacks import (
    LogDecodedPeptides,
    MemoryUsage,
    SetEpoch,
    SystemResourceLogger,
)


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
        self.alphabet = Alphabet(
            tokens=TOKENS,
            reverse=self.config.preprocessing.reverse,
            smiles_equivalences=SMILES_EQUIVALENCES,
            mass_equivalences=MASS_EQUIVALENCES,
        )

        # Initialized later:
        self.tmp_dir = None
        self.trainer = None
        self.model = None
        self.loaders = None
        self.writer = None

        # Configure loggers
        self.loggers = []

        # Create logs directory if it doesn't exist
        os.makedirs(config.logs.path, exist_ok=True)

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
            LearningRateMonitor(logging_interval="step"),
            SetEpoch(),
        ]

        if self.config.logs.wandb.log_decoded_peptides.enable:
            self.callbacks.append(
                LogDecodedPeptides(
                    limit_rows=self.config.logs.wandb.log_decoded_peptides.limit_rows
                )
            )
        if self.config.logs.system_resource_logger:
            self.callbacks.append(SystemResourceLogger())

        if not config.debug.enable:
            # * Note: RichProgressBar is not playing nice with ipython's embed function.n
            self.callbacks.append(RichProgressBar())

        if self.config.logs.model_summary.enable:
            self.callbacks.append(
                RichModelSummary(
                    max_depth=self.config.logs.model_summary.max_depth
                )
            )

        if self.config.checkpoint.save_top_k is not None:
            checkpoint_callback = ModelCheckpoint(
                dirpath=self.config.checkpoint.model_save_folder_path,
                monitor="valid_loss",
                mode="min",
                save_top_k=self.config.checkpoint.save_top_k,
                filename="model-{epoch:02d}-{val_acc:.4f}",
                save_last=True,
            )
            self.callbacks.append(checkpoint_callback)

        if self.config.logs.memory_usage.enable:
            self.callbacks.append(MemoryUsage())

        if torch.cuda.is_available():
            device_properties = torch.cuda.get_device_properties(0)
            if (
                hasattr(device_properties, "major")
                and device_properties.major >= 7
                and self.config.training.precision == "16-mixed"
            ):
                logger.info(
                    "Tensor cores detected, setting float32 precision to 'medium'"
                )
                if self.config.training.precision == 32:
                    torch.set_float32_matmul_precision("medium")

    def _get_full_config(self) -> Dict[str, Any]:
        """
        Get full configuration for WandB logging.
        """
        config_dict = {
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
        return config_dict

    def train(
        self,
        train_peak_path: Iterable[str],
        valid_peak_path: Iterable[str],
    ) -> None:
        """Train the model with WandB logging enabled."""
        self.initialize_trainer()
        self.initialize_data_module(train_peak_path, valid_peak_path)
        self.loaders.setup()
        val_loader = self.loaders.val_dataloader(
            shuffle=self.config.loaders.val.shuffle
        )
        train_loader = self.loaders.train_dataloader(
            shuffle=self.config.loaders.train.shuffle
        )
        self.initialize_model()
        if self.config.training.validate_before_training:
            logger.info(
                "Running validation loop first to check random weight init "
                "performance."
            )
            self.trainer.validate(self.model, val_loader)
        logger.info("Starting training loop.")

        self.trainer.fit(
            self.model,
            train_loader,
            val_loader,
        )
        logger.info(
            "Wrapped up training loop. Running validation loop again to check trained model performance."
        )
        self.trainer.validate(self.model, val_loader)

    def evaluate(self, peak_path: Iterable[str]) -> Dict[str, float]:
        """Evaluate peptide sequence predictions from a trained model.

        Parameters
        ----------
        peak_path : iterable of str
            The path with MS data files for predicting peptide sequences.

        Returns
        -------
        Dict[str, float]
            Dictionary containing the evaluation metrics
        """
        self.initialize_trainer()
        self.initialize_model()
        self.initialize_data_module(test_paths=peak_path)
        self.loaders.setup(stage="test", annotated=True)
        test_loader = self.loaders.test_dataloader(shuffle=False)
        results = self.trainer.test(self.model, test_loader)
        return results[0] if results else {}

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
        self.initialize_trainer()
        self.initialize_model()

        self.initialize_data_module(test_paths=peak_path)
        self.loaders.setup(stage="test", annotated=False)
        self.trainer.predict(self.model, self.loaders.test_dataloader())

    def initialize_trainer(self) -> None:
        """Initialize the lightning Trainer."""
        trainer_cfg = dict(
            accelerator=self.config.compute.accelerator,
            devices=1,
            logger=self.loggers,
            callbacks=self.callbacks,
            log_every_n_steps=self.config.logs.log_every_n_steps,
        )

        if self.config.compute.devices is None:
            devices = "auto"
        else:
            devices = self.config.compute.devices

        additional_cfg = dict(
            devices=devices,
            callbacks=self.callbacks,
            limit_train_batches=self.config.debug.limit_train_batches
            if self.config.debug.enable
            else None,
            limit_val_batches=self.config.debug.limit_val_batches
            if self.config.debug.enable
            else None,
            limit_test_batches=self.config.debug.limit_test_batches
            if self.config.debug.enable
            else None,
            enable_checkpointing=self.config.checkpoint.save_top_k is not None,
            max_epochs=self.config.training.max_epochs,
            num_sanity_val_steps=self.config.training.num_sanity_val_steps,
            strategy=self._get_strategy(),
            val_check_interval=self.config.training.val_check_interval,
            check_val_every_n_epoch=self.config.training.check_val_every_n_epoch,
            deterministic=self.config.training.deterministic,
            precision=self.config.training.precision,
            gradient_clip_val=self.config.training.gradient_clip_val,
            gradient_clip_algorithm=self.config.training.gradient_clip_algorithm,
            accumulate_grad_batches=self.config.training.accumulate_grad_batches,
        )
        trainer_cfg.update(additional_cfg)
        logger.trace(f"Trainer configured with:\n{trainer_cfg}")
        self.trainer = pl.Trainer(**trainer_cfg)

    def _get_n_devices(self) -> int:
        if self.config.compute.devices == "auto":
            n_devices = (
                torch.cuda.device_count() if torch.cuda.is_available() else 1
            )
        elif self.config.compute.devices == -1:
            n_devices = torch.cuda.device_count()
        elif self.config.compute.devices == "cpus":
            n_devices = 1
        elif self.config.compute.devices == "mps":
            n_devices = 1
        else:
            n_devices = self.config.compute.devices

        return n_devices

    def initialize_model(self) -> None:
        """Initialize the Casanovo model."""
        pl.seed_everything(
            self.config.training.seed.random_seed,
            workers=self.config.training.seed.workers,
        )

        # If warmup_iters is set as a fraction of the total training iters,
        # calculate the total number of training iters and update the warmup_iters
        # parameter.
        n_devices = self._get_n_devices()
        if self.loaders is not None and self.loaders.train_dataset is not None:
            total_iters = math.ceil(
                (
                    len(self.loaders.train_dataset)
                    * self.config.training.max_epochs
                    / (
                        (
                            self.config.loaders.train.batch_size
                            * self.config.training.accumulate_grad_batches
                        )
                        // n_devices
                    )
                )
            )
        else:
            total_iters = 1.0

        if self.config.training.warmup_iters < 1.0:
            warmup_iters = self.config.training.warmup_iters * total_iters
        else:
            warmup_iters = self.config.training.warmup_iters

        if self.config.training.cosine_schedule_period_iters <= 1.0:
            cosine_schedule_period_iters = (
                self.config.training.cosine_schedule_period_iters * total_iters
            )
        else:
            cosine_schedule_period_iters = (
                self.config.training.cosine_schedule_period_iters
            )

        if self.config.model.name == "casanovo":
            model_params = dict(
                dim_model=self.config.model.dim_model,
                n_head=self.config.model.n_head,
                dim_feedforward=self.config.model.dim_feedforward,
                n_layers=self.config.model.n_layers,
                activation=self.config.model.activation,
                norm_first=self.config.model.norm_first,
                dropout=self.config.model.dropout,
                dim_intensity=self.config.model.dim_intensity,
                max_length=self.config.model.max_length,
                max_charge=self.config.model.max_charge,
                precursor_mass_tol=self.config.inference.precursor_mass_tol,
                isotope_error_range=self.config.inference.isotope_error_range,
                min_peptide_len=self.config.inference.min_peptide_len,
                n_beams=self.config.model.n_beams,
                top_match=self.config.model.top_match,
                train_label_smoothing=self.config.training.train_label_smoothing,
                warmup_iters=warmup_iters,
                cosine_schedule_period_iters=cosine_schedule_period_iters,
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
                alphabet=self.alphabet,
            )

            # Reconfigurable non-architecture related parameters for a loaded model.
            loaded_model_params = dict(
                max_length=self.config.model.max_length,
                precursor_mass_tol=self.config.inference.precursor_mass_tol,
                isotope_error_range=self.config.inference.isotope_error_range,
                n_beams=self.config.model.n_beams,
                min_peptide_len=self.config.inference.min_peptide_len,
                top_match=self.config.model.top_match,
                train_label_smoothing=self.config.training.train_label_smoothing,
                warmup_iters=self.config.training.warmup_iters,
                cosine_schedule_period_iters=self.config.training.cosine_schedule_period_iters,
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
            )
            model_class = Casanovo
        elif self.config.model.name in ["llama", "gpt2"]:
            # TODO: add llama logic here
            model_class = SpectrumDecoder
            model_params = dict(
                # dim_intensity=self.config.model.dim_intensity,
                max_length=self.config.model.max_length,
                max_charge=self.config.model.max_charge,
                precursor_mass_tol=self.config.inference.precursor_mass_tol,
                isotope_error_range=self.config.inference.isotope_error_range,
                min_peptide_len=self.config.inference.min_peptide_len,
                model_size_params=self.config.model.model_size_params[
                    self.config.model.size
                ],
                model_params=self.config.model.model_params,
                model_name=self.config.model.name,
                n_peaks=self.config.preprocessing.n_peaks,
                full_validation_inference=self.config.training.full_validation_inference,
                alphabet=self.alphabet,
            )
            loaded_model_params = dict()
        else:
            raise ValueError(f"Unknown model name: {self.config.model.name}")

        if self.model_filename is None:
            self.model = model_class(**model_params)
            if self.config.compute.compile and hasattr(self.model, "model"):
                self.model.model = torch.compile(self.model.model)
            elif (
                self.config.compute.compile
                and hasattr(self.model, "encoder")
                and hasattr(self.model, "decoder")
            ):
                self.model.encoder = torch.compile(self.model.encoder)
                self.model.decoder = torch.compile(self.model.decoder)
            logger.info("Initialized a new Spec2Pep model from scratch.")
            return

        if not Path(self.model_filename).exists():
            msg = f"Could not find the model weights at file {self.model_filename}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        else:
            logger.info(f"Loading model from {self.model_filename}")

        self._load_weights(model_class, loaded_model_params)

        architecture_params = set(model_params.keys()) - set(
            loaded_model_params.keys()
        )
        for param in architecture_params:
            if model_params[param] != self.model.hparams[param]:
                logger.warning(
                    f"Mismatching {param} parameter in "
                    f"model checkpoint ({self.model.hparams[param]}) "
                    f"vs config file ({model_params[param]}); "
                    "using the checkpoint."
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
        n_devices = self.trainer.num_devices
        train_bs = self.config.loaders.train.batch_size // n_devices
        eval_bs = self.config.loaders.val.batch_size // n_devices

        self.loaders = DeNovoDataModule(
            train_paths=train_paths,
            valid_paths=valid_paths,
            test_paths=test_paths,
            limit_loaded_files=self.config.data.limit_loaded_files,
            min_mz=self.config.preprocessing.min_mz,
            max_mz=self.config.preprocessing.max_mz,
            min_intensity=self.config.preprocessing.min_intensity,
            remove_precursor_tol=self.config.preprocessing.remove_precursor_tol,
            n_workers=self.config.compute.n_workers,
            train_batch_size=train_bs,
            eval_batch_size=eval_bs,
            dataset_type=self.config.data.dataset_type,
            is_preprocessed=self.config.loaders.is_preprocessed,
            min_sequence_coverage=self.config.preprocessing.min_sequence_coverage,
            alphabet=self.alphabet,
            n_peaks=self.config.preprocessing.n_peaks,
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
        if self.config.compute.accelerator in ("cpu", "mps"):
            return "auto"
        elif self.config.compute.devices == 1:
            return "auto"
        elif torch.cuda.device_count() > 1:
            return "ddp"
            # return DDPStrategy(find_unused_parameters=True, static_graph=True)
        else:
            return "auto"

    def _load_weights(
        self,
        model_class: Type[pl.LightningModule],
        loaded_model_params: Dict[str, Any],
    ) -> None:
        """Preprocess the weights to be loaded into the model."""
        try:
            self.model = model_class.load_from_checkpoint(
                self.model_filename, **loaded_model_params
            )
            logger.success(
                "Model weights loaded successfully from checkpoint "
                f"{self.model_filename}."
            )
        except RuntimeError:
            logger.warning(
                "Model weights are not in the correct format. Attempting to "
                "preprocess compiled weights into the correct layout..."
            )
            weights = torch.load(self.model_filename)
            weights["state_dict"] = {
                k.replace("_orig_mod.", ""): v
                for k, v in weights["state_dict"].items()
            }
            with tempfile.NamedTemporaryFile(
                suffix=".pt", delete=True
            ) as tmp_file:
                tmp_weights_path = tmp_file.name
                torch.save(weights, tmp_weights_path)
                self.model = model_class.load_from_checkpoint(
                    tmp_weights_path, **loaded_model_params
                )
                logger.success(
                    "Model weights preprocessed successfully and loaded into "
                    "the model."
                )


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
    logger.info("paths", paths, supported_ext)
    for path in paths:
        path = os.path.expanduser(path)
        path = os.path.expandvars(path)
        for fname in glob.glob(path, recursive=True):
            if Path(fname).suffix.lower() in supported_ext:
                found_files.add(fname)
    logger.info("found_files", found_files)
    return sorted(list(found_files))
