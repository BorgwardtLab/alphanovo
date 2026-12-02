"""Training and testing functionality for the de novo peptide sequencing model."""

import os
import signal
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import timedelta
from pathlib import Path

import lightning.pytorch as pl
import pandas as pd
import torch
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.plugins.environments import SLURMEnvironment
from loguru import logger
from omegaconf import DictConfig

from alphanovo.dataset.arrow_dataset import read_hf_split_num_examples
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.model.confidence_head import (
    ConfidenceHead,
    ConfidenceHeadConfig,
    candidate_labels,
    checkpoint_with_head,
    concatenated,
    cut_list_features,
    fit,
    stacked,
    validation_spectra,
)
from alphanovo.model.distributed import gather_all_predictions, log_rank_zero
from alphanovo.runtime.mixins import InferenceMixin, SetupMixin, TrainingMixin
from alphanovo.runtime.schedule import TrainingSchedule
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


def _validate_hf_schedule_inputs(  # noqa: PLR0913
    *,
    train_examples: int,
    max_epochs: int,
    val_check_interval: float,
    train_batch_size: int,
    accumulate_grad_batches: int,
    world_size: int,
) -> None:
    if train_examples <= 0:
        raise ValueError("HF scheduling requires train_examples > 0.")
    if max_epochs <= 0:
        raise ValueError("HF scheduling requires max_epochs > 0.")
    if train_batch_size <= 0:
        raise ValueError("HF scheduling requires train_batch_size > 0.")
    if accumulate_grad_batches <= 0:
        raise ValueError("HF scheduling requires accumulate_grad_batches > 0.")
    if world_size <= 0:
        raise ValueError("HF scheduling requires world_size > 0.")
    if type(val_check_interval) is not float:
        raise ValueError(
            "For HF datasets, training.val_check_interval must be a float in (0, 1]. "
            "Integer batch-count intervals are not supported."
        )
    if val_check_interval <= 0 or val_check_interval > 1.0:
        raise ValueError("For HF datasets, training.val_check_interval must be a float in (0, 1].")


def _resolve_hf_train_batches_per_epoch(
    *,
    train_examples: int,
    train_batch_size: int,
    accumulate_grad_batches: int,
    world_size: int,
) -> tuple[int, int]:
    global_examples_per_step = train_batch_size * world_size * accumulate_grad_batches
    steps_per_epoch = train_examples // global_examples_per_step
    if steps_per_epoch <= 0:
        raise ValueError(
            "HF scheduling produced zero steps_per_epoch. Decrease effective batch size or use a larger training split."
        )
    train_batches_per_epoch = steps_per_epoch * accumulate_grad_batches
    return steps_per_epoch, train_batches_per_epoch


def _resolve_effective_hf_train_batches(
    *,
    train_batches_per_epoch: int,
    limit_train_batches: float | None,
) -> int:
    if limit_train_batches is None:
        return train_batches_per_epoch

    if isinstance(limit_train_batches, int):
        if limit_train_batches <= 0:
            raise ValueError("For HF datasets, debug.limit_train_batches integer must be > 0.")
        return min(train_batches_per_epoch, limit_train_batches)

    if isinstance(limit_train_batches, float):
        if limit_train_batches <= 0 or limit_train_batches > 1.0:
            raise ValueError("For HF datasets, debug.limit_train_batches float must be in (0, 1].")
        return max(1, round(limit_train_batches * train_batches_per_epoch))

    raise ValueError("For HF datasets, debug.limit_train_batches must be an int, float, or null.")


def resolve_hf_training_schedule(  # noqa: PLR0913
    *,
    train_examples: int,
    max_epochs: int,
    val_check_interval: float,
    train_batch_size: int,
    accumulate_grad_batches: int,
    world_size: int,
    limit_train_batches: float | None = None,
) -> tuple[int, int]:
    """Resolve HF iterable training schedule from epoch-style inputs.

    Parameters
    ----------
    train_examples : int
        Number of global examples in the HF training split.
    max_epochs : int
        Number of effective epochs to run.
    val_check_interval : float
        Validation interval as fraction of train batches per effective epoch.
        Must be in ``(0, 1]`` for HF datasets.
    train_batch_size : int
        Per-device train batch size.
    accumulate_grad_batches : int
        Gradient accumulation factor.
    world_size : int
        Number of distributed worker processes.
    limit_train_batches : float | None
        Optional train-batch cap from debug config. Integer limits absolute
        number of batches, float in ``(0, 1]`` limits by fraction.

    Returns
    -------
    tuple[int, int]
        ``(steps_per_epoch, resolved_val_check_interval_batches)``. ``steps_per_epoch`` counts
        the optimizer steps of an epoch shortened by ``limit_train_batches``.
    """
    _validate_hf_schedule_inputs(
        train_examples=train_examples,
        max_epochs=max_epochs,
        val_check_interval=val_check_interval,
        train_batch_size=train_batch_size,
        accumulate_grad_batches=accumulate_grad_batches,
        world_size=world_size,
    )
    _, train_batches_per_epoch = _resolve_hf_train_batches_per_epoch(
        train_examples=train_examples,
        train_batch_size=train_batch_size,
        accumulate_grad_batches=accumulate_grad_batches,
        world_size=world_size,
    )
    effective_train_batches = _resolve_effective_hf_train_batches(
        train_batches_per_epoch=train_batches_per_epoch,
        limit_train_batches=limit_train_batches,
    )
    steps_per_epoch = max(1, effective_train_batches // accumulate_grad_batches)
    val_check_steps = max(1, round(val_check_interval * effective_train_batches / accumulate_grad_batches))

    return steps_per_epoch, val_check_steps * accumulate_grad_batches


class ModelController(SetupMixin, TrainingMixin, InferenceMixin):
    """A class to run models with logging integration."""

    class _ValidatePlannedWorldSizeOnFitStart(pl.Callback):
        """Fail fast if planned and runtime world size differ at fit start."""

        def __init__(self, planned_world_size: int, compute_devices: int, compute_num_nodes: int) -> None:
            super().__init__()
            self.planned_world_size = int(planned_world_size)
            self.compute_devices = int(compute_devices)
            self.compute_num_nodes = int(compute_num_nodes)

        def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            runtime_world_size = int(trainer.world_size)
            if runtime_world_size != self.planned_world_size:
                raise RuntimeError(
                    "Distributed topology mismatch at fit start: "
                    f"planned_world_size={self.planned_world_size} "
                    f"(compute.devices={self.compute_devices}, compute.num_nodes={self.compute_num_nodes}) "
                    f"!= runtime_world_size={runtime_world_size}. "
                    "Align launcher task/process setup with compute.devices and compute.num_nodes."
                )

    def __init__(
        self,
        config: DictConfig,
    ) -> None:
        """Initialize a ModelController with WandB support.

        Parameters
        ----------
        config : DictConfig object
            The alphanovo Hydra configuration.
        """
        self.config = config
        self.alphabet = Alphabet()

        # Initialized later:
        self.tmp_dir = None
        self.trainer = None
        self.model = None
        self.datamodule = None
        self.writer = None
        self.planned_world_size = self._resolve_planned_world_size()
        self.resolved_training_schedule: TrainingSchedule | None = None

        # Configure loggers
        self.loggers = []
        os.makedirs(config.logs.path, exist_ok=True)
        self._setup_loggers()

        # Configure callbacks
        self.callbacks = [
            SetEpoch(),
            self._ValidatePlannedWorldSizeOnFitStart(
                planned_world_size=self.planned_world_size,
                compute_devices=int(self._get_n_devices()),
                compute_num_nodes=int(self.config.compute.num_nodes),
            ),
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

    def _resolve_planned_world_size(self) -> int:
        """Resolve world size from configured topology for schedule planning.

        This is intentionally independent of launcher environment variables so
        HF scheduling remains stable in SLURM modes where one task can spawn
        multiple GPU worker processes.
        """
        return max(1, int(self._get_n_devices()) * int(self.config.compute.num_nodes))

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

        self._initialize_training_trainer()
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
            weights_only=False,
        )
        log_rank_zero("info", "Wrapped up training loop.")

    def _resolve_single_device(self) -> torch.device:
        """Resolve a single compute device from ``config.compute`` for single-process workflows."""
        if int(self.config.compute.num_nodes) > 1:
            raise ValueError(
                "Confidence-head fitting runs on a single device; set compute.num_nodes=1 "
                f"(got {self.config.compute.num_nodes})."
            )
        accelerator = str(self.config.compute.accelerator).lower()
        devices = self.config.compute.devices
        device_index = (
            int(devices[0]) if isinstance(devices, Sequence) and not isinstance(devices, str) and devices else 0
        )
        if accelerator == "cpu":
            return torch.device("cpu")
        if accelerator == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("compute.accelerator='mps' requested, but MPS is not available.")
            return torch.device("mps")
        if accelerator in {"gpu", "cuda"}:
            if not torch.cuda.is_available():
                raise RuntimeError(f"compute.accelerator={accelerator!r} requested, but CUDA is not available.")
            return torch.device("cuda", device_index)
        if accelerator == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda", device_index)
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        raise ValueError(f"Unsupported compute.accelerator for confidence-head fitting: {accelerator!r}.")

    def fit_confidence_head(
        self,
        spectra: str | Path | Iterable[str | Path],
        output_path: str | Path,
        head_config: ConfidenceHeadConfig | None = None,
    ) -> tuple[ConfidenceHead, float]:
        """Fit a confidence head post-training on labelled spectra and write the updated checkpoint.

        Parameters
        ----------
        spectra : str | Path | Iterable[str | Path]
            Labelled HDF spectrum library path(s) or Arrow split directory.
        output_path : str | Path
            Destination Lightning checkpoint path with the fitted head added or replaced.
        head_config : ConfidenceHeadConfig | None, optional
            Feature, labeling, and training configuration. Defaults to ``self.config.confidence_head``.

        Returns
        -------
        head : ConfidenceHead
            The fitted confidence head on CPU in evaluation mode.
        validation_loss : float
            Weighted candidate loss on the held-out validation spectra, or NaN without any.
        """
        resolved_config = (
            head_config if head_config is not None else ConfidenceHeadConfig.from_mapping(self.config.confidence_head)
        )
        test_paths = [str(spectra)] if isinstance(spectra, (str, Path)) else [str(path) for path in spectra]
        self.initialize_model(load_weights=True)
        self.initialize_data_module(test_paths=test_paths)
        self.datamodule.setup(stage="test")
        device = self._resolve_single_device()
        model = self.model.to(device).eval()
        alphabet = model.alphabet

        parts: defaultdict[str, list[torch.Tensor]] = defaultdict(list)
        for batch in self.datamodule.predict_dataloader(include_labels=True):
            targets = batch["gt_tokens"]
            if targets is None:
                raise ValueError(
                    f"Fitting the confidence head requires labelled spectra. Found missing labels in {spectra}."
                )
            decode_batch = model.transfer_batch_to_device({**batch, "gt_tokens": None}, device, dataloader_idx=0)
            decoded, evidence = model.decode_with_evidence(
                decode_batch,
                resolved_config.n_candidates,
                log_probability_min=resolved_config.features.log_probability_min,
            )
            tokens = evidence.tokens.cpu()
            n_spectra, best = tokens.shape[:2]
            residue_correct, correct = candidate_labels(alphabet, tokens, targets, label_config=resolved_config.labels)
            parts["tokens"].append(tokens)
            parts["states"].append(evidence.states[evidence.tokens != alphabet.padding_idx].half().cpu())
            parts["token_features"].append(evidence.token_features.float().cpu())
            parts["residue_correct"].append(residue_correct)
            parts["correct"].append(correct)
            parts["conf"].append(decoded.conf.reshape(n_spectra, -1)[:, :best].float().cpu())
            parts["generating_direction"].append(decoded.chosen_direction.reshape(n_spectra, -1)[:, :best].cpu())
            parts["precursors"].append(batch["precursors"])
            parts["validation"].append(validation_spectra(alphabet, targets, label_config=resolved_config.labels))

        if not parts["tokens"]:
            raise ValueError(f"No labelled spectra found in {spectra}.")

        tokens = stacked(parts["tokens"], alphabet.padding_idx)
        states = concatenated(parts["states"])
        token_features = stacked(parts["token_features"], 0.0)
        residue_correct = stacked(parts["residue_correct"], padding_value=False)
        conf, generating_direction, precursors, correct, validation = (
            torch.cat(parts[name]) for name in ("conf", "generating_direction", "precursors", "correct", "validation")
        )
        parts.clear()

        features, rank = cut_list_features(
            tokens,
            token_features,
            conf,
            generating_direction,
            precursors[:, 1],
            precursors[:, 2],
            alphabet,
            model.isotope_error_range,
            feature_config=resolved_config.features,
        )
        fit_callbacks = [LearningRateMonitor(logging_interval="step")] if self.loggers else None
        head, validation_loss = fit(
            tokens,
            states,
            token_features,
            features.to(device),
            rank,
            residue_correct,
            correct,
            validation.to(device),
            alphabet,
            resolved_config.seed,
            feature_config=resolved_config.features,
            training_config=resolved_config.training,
            loggers=self.loggers or False,
            callbacks=fit_callbacks,
            default_root_dir=self.config.logs.path,
        )
        checkpoint_path = self._get_latest_checkpoint(self.config.inference.model.checkpoint)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        head = head.cpu().eval()
        torch.save(checkpoint_with_head(checkpoint, head), destination)
        logger.info(
            "Fitted on {:,} spectra, {:,} more left out; validation loss {:.4f}; written to {}",
            int((~validation).sum()),
            int(validation.sum()),
            validation_loss,
            destination,
        )
        return head, validation_loss

    def evaluate(self, peak_path: Iterable[str | Path], name: str | None = None) -> Results | None:
        """Evaluate peptide sequence predictions from a trained model.

        This method requires annotated data (ground truth peptide sequences) to compute
        performance metrics. Use `predict()` instead for unannotated data where no
        ground truth is available.

        In DDP, each rank only holds predictions for its own data shard. This
        method gathers predictions from all ranks so that rank 0 can build the
        full DataFrame and compute metrics. Non-rank-0 processes receive an
        empty prediction list and return ``None``.

        Parameters
        ----------
        peak_path : iterable of str or Path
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
        prepare_inference, evaluate_prepared : For running many evaluation passes
            without reloading the checkpoint each time.
        """
        self.prepare_inference()
        return self.evaluate_prepared(peak_path, name=name)

    def prepare_inference(self) -> None:
        """Initialize the inference trainer and load model weights once.

        Call this before repeated ``evaluate_prepared`` passes to amortize
        checkpoint loading; ``evaluate`` and ``predict`` call it themselves.
        """
        self._initialize_inference_trainer()
        self.initialize_model(load_weights=True)

    def evaluate_prepared(self, peak_path: Iterable[str | Path], name: str | None = None) -> Results | None:
        """Run one evaluation pass with an already-prepared trainer and model.

        Rebuilds the data module for ``peak_path`` and runs the same
        predict-gather-metrics pipeline as ``evaluate``, but assumes
        ``prepare_inference`` has already run so the checkpoint is not reloaded.

        Parameters
        ----------
        peak_path : iterable of str or Path
            The path with MS data files for predicting peptide sequences.
        name : str, optional
            Name for this evaluation run, used in the returned Results object.

        Returns
        -------
        Results | None
            Metrics (when ``inference.compute_metrics`` is set), predictions,
            name, and runtime on rank 0; ``None`` on
            non-rank-0 processes in distributed settings.
        """
        self.initialize_data_module(test_paths=peak_path)

        stage = "test" if self.config.inference.compute_metrics else "predict"
        self.datamodule.setup(stage=stage)
        loader = self.datamodule.predict_dataloader(include_labels=self.config.inference.compute_metrics)
        tic = time.time()
        predictions = self.trainer.predict(self.model, dataloaders=loader)
        toc = time.time()

        predictions = gather_all_predictions(predictions)
        if not predictions:
            return None

        predictions_df = self._restore_spectrum_identity(self._process_predictions(predictions))

        metrics = None
        if "truth" in predictions_df.columns and self.config.inference.compute_metrics:
            metrics = self._compute_dataset_metrics(predictions_df)
        return Results(
            metrics=metrics,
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
        self.prepare_inference()
        self.initialize_data_module(test_paths=peak_path)
        self.datamodule.setup(stage="predict")
        predictions = self.trainer.predict(self.model, dataloaders=self.datamodule.predict_dataloader())

        # Gather from all DDP ranks; see comment in evaluate().
        predictions = gather_all_predictions(predictions)
        if predictions:
            predictions_df = self._restore_spectrum_identity(self._process_predictions(predictions))
            predictions_df.to_csv(output, index=False)

    def _restore_spectrum_identity(self, predictions_df: pd.DataFrame) -> pd.DataFrame:
        """Replace the row positions in ``spec_idx`` by the stored spectrum identity.

        ``InMemoryDataset`` items carry their row position as ``spec_idx`` so that spectra
        from several files stay distinguishable through prediction gathering and
        deduplication. The predictions get the ``source_file`` and ``spec_idx`` the
        converter stored; streaming datasets already emit a unique ``spec_idx``.
        """
        dataset = self.datamodule.test_dataset
        if not isinstance(dataset, InMemoryDataset):
            return predictions_df
        identity = dataset.spectrum_identity(predictions_df["spec_idx"].to_numpy())
        predictions_df["spec_idx"] = identity["spec_idx"].to_numpy()
        predictions_df.insert(
            predictions_df.columns.get_loc("spec_idx"), "source_file", identity["source_file"].to_numpy()
        )
        return predictions_df

    def release_inference_data(self) -> None:
        """Drop the current data module and rebuild the inference trainer.

        Frees the previous pass's dataset before ``evaluate_prepared`` loads
        the next one; the fresh trainer also drops the dataloader references
        Lightning keeps after ``predict``. The loaded model is untouched.
        """
        self.datamodule = None
        self._initialize_inference_trainer()

    def _initialize_training_trainer(self) -> None:
        """Resolve training-only schedule values and initialize the trainer."""
        self.resolved_training_schedule = self._resolve_training_schedule()
        self.initialize_trainer()

    def _initialize_inference_trainer(self) -> None:
        """Initialize an inference trainer without any fit-time schedule state."""
        self.resolved_training_schedule = None
        self.trainer = self._build_trainer(deterministic=self.config.inference.deterministic)

    def _resolve_training_schedule(self) -> TrainingSchedule | None:
        """Resolve runtime-only training schedule values.

        A streaming epoch ends a few batches short of ``steps_per_epoch`` because every loader
        worker drops its last partial batch, so validation counts batches across epochs and
        ``max_steps`` alone ends the run. ``max_steps`` is cut to a whole number of validation
        intervals when at least one fits, so the final weights are validated.
        """
        if self.config.data.dataset_type != "streaming":
            return None

        world_size = self.planned_world_size
        train_examples = read_hf_split_num_examples(self.config.data.training_data_path)
        limit_train_batches = self.config.debug.limit_train_batches if self.config.debug.enable else None
        steps_per_epoch, val_check_interval = resolve_hf_training_schedule(
            train_examples=train_examples,
            max_epochs=int(self.config.training.max_epochs),
            val_check_interval=self.config.training.val_check_interval,
            train_batch_size=int(self.config.loaders.train_batch_size),
            accumulate_grad_batches=int(self.config.training.accumulate_grad_batches),
            world_size=world_size,
            limit_train_batches=limit_train_batches,
        )
        computed_max_steps = int(steps_per_epoch * self.config.training.max_epochs)
        cfg_max_steps = int(self.config.training.max_steps)
        max_steps = min(cfg_max_steps, computed_max_steps) if cfg_max_steps > 0 else computed_max_steps
        val_check_steps = val_check_interval // int(self.config.training.accumulate_grad_batches)
        if max_steps >= val_check_steps:
            max_steps -= max_steps % val_check_steps
        schedule = TrainingSchedule(
            max_steps=max_steps,
            val_check_interval=int(val_check_interval),
        )
        logger.info(
            "Resolved HF schedule: "
            f"train_examples={train_examples}, world_size={world_size}, "
            f"steps_per_epoch={steps_per_epoch}, max_epochs={self.config.training.max_epochs}, "
            f"max_steps={schedule.max_steps}, "
            f"val_check_interval={schedule.val_check_interval} (train batches)"
        )
        return schedule

    def initialize_trainer(self) -> None:
        """Initialize the Lightning trainer with the training determinism setting."""
        self.trainer = self._build_trainer(deterministic=self.config.training.deterministic)

    def _build_trainer(self, *, deterministic: bool) -> pl.Trainer:
        trainer_val_check_interval = self.config.training.val_check_interval
        trainer_max_steps = self.config.training.max_steps
        trainer_max_epochs = self.config.training.max_epochs
        trainer_check_val_every_n_epoch = self.config.training.check_val_every_n_epoch
        if self.resolved_training_schedule is not None:
            trainer_val_check_interval = self.resolved_training_schedule.val_check_interval
            trainer_max_steps = self.resolved_training_schedule.max_steps
            trainer_max_epochs = -1
            trainer_check_val_every_n_epoch = None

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
            "max_steps": trainer_max_steps,
            "max_epochs": trainer_max_epochs,
            "num_sanity_val_steps": self.config.training.num_sanity_val_steps,
            "strategy": self._get_strategy(),
            "val_check_interval": trainer_val_check_interval,
            "check_val_every_n_epoch": trainer_check_val_every_n_epoch,
            "deterministic": deterministic,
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
            plugins.append(SLURMEnvironment(auto_requeue=True, requeue_signal=signal.SIGUSR2))
        if plugins:
            trainer_cfg["plugins"] = plugins

        logger.trace(f"Trainer configured with:\n{trainer_cfg}")
        return pl.Trainer(**trainer_cfg)
