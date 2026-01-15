"""Data loaders for the de novo sequencing task."""

import functools
import os
from collections.abc import Callable

import lightning.pytorch as pl
import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import (
    SpectraDataset,
    SpectraIterableDataset,
    UniformSpectraDataset,
)
from alphanovo.model.samplers import ResumableRandomSampler
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.io import seed_worker


class DeNovoDataModule(pl.LightningDataModule):
    """
    Data loader to prepare MS/MS spectra for a Casanovo predictor.

    Parameters
    ----------
    train_paths : Optional[str]
        Path to the directory containing spectral library files corresponding to the training data.
    valid_paths : Optional[str]
        Path to the directory containing spectral library files corresponding to the validation data.
    test_paths : Optional[str]
        Path to the directory containing spectral library files corresponding to the testing data.
    train_batch_size : int
        The batch size to use for training.
    eval_batch_size : int
        The batch size to use for inference.
    n_peaks : Optional[int]
        The number of top-n most intense peaks to keep in each spectrum. `None`
        retains all peaks.
    min_mz : float
        The minimum m/z to include. The default is 140 m/z, in order to exclude
        TMT and iTRAQ reporter ions.
    max_mz : float
        The maximum m/z to include.
    min_intensity : float
        Remove peaks whose intensity is below `min_intensity` percentage of the
        base peak intensity.
    remove_precursor_tol : float
        Remove peaks within the given mass tolerance in Dalton around the
        precursor mass.
    n_workers : int, optional
        The number of workers to use for data loading. By default, the number of
        available CPU cores on the current machine is used.
    random_state : Optional[int]
        The NumPy random state. ``None`` leaves mass spectra in the order they
        were parsed.
    is_preprocessed : bool
        Whether the data is preprocessed.
    min_sequence_coverage : float
        The minimum sequence coverage to include, ranges from 0 to 1.
    seed : int
        The seed to use for the random number generator.
    fit_epoch_progress : int
        The epoch to resume from.
    fit_step_progress : int
        The step to resume from.
    accumulate_grad_batches : int, default=1
        Number of gradient accumulation steps. Used by the sampler to compute
        global micro-batch size for proper sharding across ranks.
    context_path : str | None
        Path to JSON file containing instrument context vectors. If provided,
        context vectors will be looked up and included in each batch.
    context_dim : int
        Dimension of the context vectors stored in the JSON file.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        train_paths: str | None = None,
        valid_paths: str | None = None,
        test_paths: str | None = None,
        limit_loaded_files: int | None = None,
        train_batch_size: int = 128,
        eval_batch_size: int = 1028,
        n_peaks: int | None = 150,
        min_mz: float = 50.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        dataset_type: str = "uniform",
        n_workers: int | None = None,
        random_state: int | None = None,
        min_sequence_coverage: float = 0.0,
        alphabet: Alphabet | None = None,
        seed: int = 42,
        fit_epoch_progress: int = 0,
        fit_step_progress: int = 0,
        accumulate_grad_batches: int = 1,
        context_path: str | None = None,
        context_dim: int = 16,
        *,
        shuffle_train: bool = True,
        shuffle_val: bool = False,
        is_preprocessed: bool = False,
        include_rt: bool = False,
    ) -> None:
        super().__init__()
        self.train_paths = train_paths
        self.valid_paths = valid_paths
        self.test_paths = test_paths
        self.limit_loaded_files = limit_loaded_files
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.n_peaks = n_peaks
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.min_intensity = min_intensity
        self.remove_precursor_tol = remove_precursor_tol
        self.n_workers = n_workers if n_workers is not None else os.cpu_count()
        self.rng = np.random.default_rng(random_state)
        self.train_dataset = None
        self.valid_dataset = None
        self.test_dataset = None
        self.shuffle_train = shuffle_train
        self.shuffle_val = shuffle_val
        self.dataset_type = dataset_type
        if alphabet is None:
            raise ValueError("Alphabet is required")
        if context_path is not None and dataset_type != "spectra":
            raise ValueError(
                f"Context conditioning is only supported with dataset_type='spectra', got '{dataset_type}'"
            )
        self.context_path = context_path
        self.context_dim = context_dim
        self.collate_fn = Collator(
            alphabet=alphabet,
            include_rt=include_rt,
            include_context=context_path is not None,
        )
        self.is_preprocessed = is_preprocessed
        self.min_sequence_coverage = min_sequence_coverage
        self.seed = seed
        self.fit_epoch_progress = fit_epoch_progress
        self.fit_step_progress = fit_step_progress
        self.include_rt = include_rt
        self.accumulate_grad_batches = accumulate_grad_batches

        # Samplers are created in setup() where trainer.world_size is available
        self._train_sampler: torch.utils.data.Sampler | None = None

        # Create a generator for reproducible DataLoader behavior
        self._generator = torch.Generator()
        self._generator.manual_seed(seed)

    def setup(self, stage: str | None = None, *, annotated: bool = True) -> None:
        """
        Set up the PyTorch Datasets.

        Parameters
        ----------
        stage : str {"fit", "validate", "test", "predict"}
            The stage indicating which Datasets to prepare. All are prepared by
            default if stage is None (manual call).
        annotated: bool
            True if peptide sequence annotations are available for the test
            data.
        """
        dataset_class = self._resolve_dataset_class()
        dataset_kwargs = self._build_dataset_kwargs()
        make_dataset_fn = functools.partial(dataset_class, **dataset_kwargs)

        if self._needs_setup(stage, {"fit"}, self.train_paths, self.train_dataset):
            self._setup_train_dataset(make_dataset_fn)

        if self._needs_setup(stage, {"fit", "validate"}, self.valid_paths, self.valid_dataset):
            self._setup_valid_dataset(make_dataset_fn)

        if self._needs_setup(stage, {"test", "predict"}, self.test_paths, self.test_dataset):
            self._setup_test_dataset(make_dataset_fn)

    def _resolve_dataset_class(self) -> type[torch.utils.data.Dataset]:
        dataset_map: dict[str, type[torch.utils.data.Dataset]] = {
            "uniform": UniformSpectraDataset,
            "spectra": SpectraDataset,
            "spectra_iterable": SpectraIterableDataset,
        }
        if self.dataset_type not in dataset_map:
            raise ValueError(
                f"Unknown dataset type: {self.dataset_type}, must be one of ['uniform', 'spectra', 'spectra_iterable']"
            )
        return dataset_map[self.dataset_type]

    def _build_dataset_kwargs(self) -> dict[str, object]:
        dataset_kwargs: dict[str, object] = {
            "limit_loaded_files": self.limit_loaded_files,
            "n_peaks": self.n_peaks,
            "min_mz": self.min_mz,
            "max_mz": self.max_mz,
            "min_intensity": self.min_intensity,
            "remove_precursor_tol": self.remove_precursor_tol,
            "is_preprocessed": self.is_preprocessed,
        }

        if self.dataset_type in {"spectra", "spectra_iterable"}:
            dataset_kwargs["min_sequence_coverage"] = self.min_sequence_coverage
        if self.dataset_type == "spectra":
            dataset_kwargs["context_path"] = self.context_path
            dataset_kwargs["context_dim"] = self.context_dim
        return dataset_kwargs

    def _needs_setup(
        self,
        stage: str | None,
        allowed_stages: set[str],
        paths: str | None,
        dataset: torch.utils.data.Dataset | None,
    ) -> bool:
        return (stage is None or stage in allowed_stages) and paths is not None and dataset is None

    def _setup_train_dataset(
        self,
        make_dataset_fn: Callable[[str], torch.utils.data.Dataset],
    ) -> None:
        logger.trace("Creating training dataset")
        self.train_dataset = make_dataset_fn(
            self.train_paths,
            random_state=self.rng,
        )
        logger.info(f"Training dataset: {len(self.train_dataset)}")

        # Create train sampler here where trainer.world_size is available
        # (Lightning guarantees trainer attributes are set in setup())
        if not isinstance(self.train_dataset, torch.utils.data.IterableDataset):
            self._train_sampler = ResumableRandomSampler(
                data_source=self.train_dataset,
                trainer=self.trainer,
                seed=self.seed,
                batch_size=self.train_batch_size,
                accumulate_grad_batches=self.accumulate_grad_batches,
                skip_batches=self.fit_step_progress,
                epoch_to_resume_from=self.fit_epoch_progress,
            )

    def _setup_valid_dataset(
        self,
        make_dataset_fn: Callable[[str], torch.utils.data.Dataset],
    ) -> None:
        logger.trace("Creating validation dataset")
        self.valid_dataset = make_dataset_fn(self.valid_paths)
        logger.info(f"Validation dataset: {len(self.valid_dataset)}")

    def _setup_test_dataset(
        self,
        make_dataset_fn: Callable[[str], torch.utils.data.Dataset],
    ) -> None:
        logger.trace("Creating test/predict dataset")
        self.test_dataset = make_dataset_fn(self.test_paths)
        if hasattr(self.test_dataset, "__len__"):  # Iterable datasets might not have len immediately
            logger.info(f"Test/Predict dataset: {len(self.test_dataset)}")
        else:
            logger.info("Test/Predict dataset (Iterable) created.")

    def _get_eval_sampler(
        self, dataset: torch.utils.data.Dataset, *, drop_last: bool = True
    ) -> torch.utils.data.Sampler | None:
        """Get sampler for evaluation (validation/test/predict).

        Parameters
        ----------
        dataset : torch.utils.data.Dataset
            The dataset to sample from.
        drop_last : bool, default=True
            If True, drop leftover samples that don't form a complete micro-batch.
            Use True for validation (metrics need accurate counts).
            Use False for prediction (want all samples, will deduplicate after).

        Returns
        -------
        torch.utils.data.Sampler | None
            Sampler instance, or None for IterableDatasets.
        """
        if isinstance(dataset, torch.utils.data.IterableDataset):
            return None

        return ResumableRandomSampler(
            data_source=dataset,
            trainer=self.trainer,
            seed=self.seed,
            batch_size=self.eval_batch_size,
            accumulate_grad_batches=1,  # Evaluation doesn't use gradient accumulation
            skip_batches=0,
            epoch_to_resume_from=0,
            drop_last=drop_last,
        )

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the training DataLoader.

        The sampler is created in setup() where trainer.world_size is available,
        following Lightning's recommended pattern for distributed training.
        """
        if isinstance(self.train_dataset, torch.utils.data.IterableDataset):
            if self.shuffle_train:
                logger.warning(
                    "For IterableDatasets, shuffling is typically handled within the "
                    "dataset's __iter__ method. The `shuffle_train` flag of the "
                    "DataModule indicates intent but doesn't directly map to "
                    "DataLoader's shuffle parameter for IterableDatasets."
                )
            if self.n_workers > 4:
                logger.warning(
                    "Large number of workers degrades the performance of "
                    "IterableDatasets. Number of workers is set to 4. Consider reducing."
                )

        return DataLoader(
            self.train_dataset,
            sampler=self._train_sampler,
            batch_size=self.train_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
            worker_init_fn=seed_worker,
            generator=self._generator,
        )

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the validation DataLoader.

        Uses drop_last=False to ensure all samples are validated.
        Metrics should be computed after deduplication at epoch end.
        """
        sampler = self._get_eval_sampler(self.valid_dataset, drop_last=False)
        return DataLoader(
            self.valid_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
            sampler=sampler,
            shuffle=False if sampler is None else None,
            worker_init_fn=seed_worker,
            generator=self._generator,
        )

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the test DataLoader.

        Uses drop_last=False to ensure all samples are tested.
        Metrics should be computed after deduplication at epoch end.
        """
        sampler = self._get_eval_sampler(self.test_dataset, drop_last=False)
        return DataLoader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
            sampler=sampler,
            shuffle=False if sampler is None else None,
            worker_init_fn=seed_worker,
            generator=self._generator,
        )

    def predict_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the predict DataLoader.

        Uses drop_last=False to ensure all samples are predicted.
        Call InferenceOutput.deduplicate() after gathering predictions
        to remove padding duplicates.
        """
        sampler = self._get_eval_sampler(self.test_dataset, drop_last=False)
        return DataLoader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
            sampler=sampler,
            shuffle=False if sampler is None else None,
            worker_init_fn=seed_worker,
            generator=self._generator,
        )
