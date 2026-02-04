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
    """Data module for preparing MS/MS spectra for de novo peptide sequencing.

    Parameters
    ----------
    train_paths : str, optional
        Path to the directory containing spectral library files for training.
    valid_paths : str, optional
        Path to the directory containing spectral library files for validation.
    test_paths : str, optional
        Path to the directory containing spectral library files for testing.
    train_batch_size : int, default=128
        The batch size to use for training.
    eval_batch_size : int, default=1028
        The batch size to use for validation/testing.
    n_peaks : int, optional
        The number of top-n most intense peaks to keep in each spectrum.
        None retains all peaks.
    min_mz : float, default=50.0
        The minimum m/z to include.
    max_mz : float, default=2500.0
        The maximum m/z to include.
    min_intensity : float, default=0.01
        Remove peaks whose intensity is below this percentage of base peak.
    remove_precursor_tol : float, default=2.0
        Remove peaks within this mass tolerance (Da) around the precursor mass.
    n_workers : int, optional
        The number of workers for data loading. Defaults to CPU count.
    random_state : int, optional
        NumPy random state for reproducibility. None preserves file order.
    is_preprocessed : bool, default=False
        Whether the data has been preprocessed.
    min_sequence_coverage : float, default=0.0
        Minimum sequence coverage to include (0 to 1).
    seed : int, default=42
        Seed for random number generation.
    accumulate_grad_batches : int, default=1
        Gradient accumulation steps for computing global micro-batch size.
    context_path : str, optional
        Path to JSON file with instrument context vectors.
    context_dim : int, default=16
        Dimension of context vectors in the JSON file.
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
        self.n_workers = n_workers if n_workers is not None else (os.cpu_count() or 1)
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
        self.include_rt = include_rt
        self.accumulate_grad_batches = accumulate_grad_batches

        # Create a generator for reproducible DataLoader behavior
        self._generator = torch.Generator()
        self._generator.manual_seed(seed)

    def setup(self, stage: str | None = None, *, annotated: bool = True) -> None:
        """Set up the PyTorch Datasets.

        Parameters
        ----------
        stage : str, optional
            The stage indicating which Datasets to prepare. One of "fit",
            "validate", "test", or "predict". All are prepared if None.
        annotated : bool, default=True
            Whether peptide sequence annotations are available for test data.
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
            drop_last=drop_last,
        )

    def _get_train_sampler(self) -> torch.utils.data.Sampler | None:
        """Get sampler for training.

        The sampler is created here (in train_dataloader) rather than in setup()
        because Lightning restores checkpoint state after setup() but before
        train_dataloader() is called. This allows the sampler to read the
        restored epoch/step from the trainer for proper mid-epoch resumption.

        Returns
        -------
        torch.utils.data.Sampler | None
            Sampler instance, or None for IterableDatasets.
        """
        if isinstance(self.train_dataset, torch.utils.data.IterableDataset):
            return None

        return ResumableRandomSampler(
            data_source=self.train_dataset,
            trainer=self.trainer,
            seed=self.seed,
            batch_size=self.train_batch_size,
            accumulate_grad_batches=self.accumulate_grad_batches,
            drop_last=True,
        )

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the training DataLoader.

        The sampler is created here rather than in setup() because Lightning
        restores checkpoint state after setup(). Creating the sampler here
        allows it to read the restored epoch/step from the trainer.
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
            sampler=self._get_train_sampler(),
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
