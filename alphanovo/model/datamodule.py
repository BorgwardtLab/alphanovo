"""Data loaders for the de novo sequencing task."""

import functools
import os
from collections.abc import Callable

import lightning.pytorch as pl
import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import (
    SpectraDataset,
    SpectraIterableDataset,
    UniformSpectraDataset,
)
from alphanovo.model.distributed import get_world_size_and_rank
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

    def _build_dataloader(
        self,
        dataset: torch.utils.data.Dataset,
        *,
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
        sampler: torch.utils.data.Sampler | None = None,
    ) -> DataLoader:
        """Build a DataLoader with phase-specific shuffle/drop policies.

        For map-style datasets, shuffling is handled by the DataLoader.
        Depending on stage and provided sampler, Lightning may inject a
        distributed sampler.
        For iterable datasets, shuffle is ignored by DataLoader and expected to
        be handled inside the dataset iterator.
        """
        dataloader_kwargs: dict[str, object] = {
            "batch_size": batch_size,
            "collate_fn": self.collate_fn,
            "pin_memory": True,
            "num_workers": self.n_workers,
            "persistent_workers": self.n_workers > 0,
            "worker_init_fn": seed_worker,
            "generator": self._generator,
            "drop_last": drop_last,
            "sampler": sampler,
        }

        if sampler is None and not isinstance(dataset, torch.utils.data.IterableDataset):
            dataloader_kwargs["shuffle"] = shuffle

        return DataLoader(
            dataset,
            **dataloader_kwargs,
        )

    def _distributed_sampler(
        self,
        dataset: torch.utils.data.Dataset,
        *,
        shuffle: bool,
        drop_last: bool,
    ) -> DistributedSampler | None:
        """Create a native ``DistributedSampler`` for map-style datasets.

        This keeps the sampling policy explicit and phase-dependent:
        - training: ``drop_last=True`` to avoid padded duplicates
        - evaluation: ``drop_last=False`` to cover all samples
        """
        if isinstance(dataset, torch.utils.data.IterableDataset):
            return None

        world_size, rank = get_world_size_and_rank(self.trainer)
        if world_size <= 1:
            return None

        return DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            seed=self.seed,
            drop_last=drop_last,
        )

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the training DataLoader.

        Uses ``shuffle=True`` and ``drop_last=True`` for stable training steps.
        In distributed runs, this method explicitly uses
        ``torch.utils.data.distributed.DistributedSampler``.
        """
        if self.train_dataset is None:
            raise RuntimeError(
                "Training dataset is not initialized. Call setup(stage='fit') before train_dataloader()."
            )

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

        train_sampler = self._distributed_sampler(
            self.train_dataset,
            shuffle=self.shuffle_train,
            drop_last=True,
        )
        return self._build_dataloader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=self.shuffle_train,
            drop_last=True,
            sampler=train_sampler,
        )

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the validation DataLoader.

        Uses ``drop_last=False`` so the full validation split is evaluated.
        Metrics are deduplicated at epoch end in distributed runs.
        """
        if self.valid_dataset is None:
            raise RuntimeError("Validation dataset is not initialized. Call setup(stage='fit'|'validate') first.")

        val_sampler = self._distributed_sampler(
            self.valid_dataset,
            shuffle=self.shuffle_val,
            drop_last=False,
        )
        return self._build_dataloader(
            self.valid_dataset,
            batch_size=self.eval_batch_size,
            shuffle=self.shuffle_val,
            drop_last=False,
            sampler=val_sampler,
        )

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the test DataLoader.

        Uses ``drop_last=False`` so the full test split is evaluated.
        Metrics are deduplicated at epoch end in distributed runs.
        """
        if self.test_dataset is None:
            raise RuntimeError("Test dataset is not initialized. Call setup(stage='test') before test_dataloader().")

        test_sampler = self._distributed_sampler(
            self.test_dataset,
            shuffle=False,
            drop_last=False,
        )
        return self._build_dataloader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            drop_last=False,
            sampler=test_sampler,
        )

    def predict_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the predict DataLoader.

        Uses ``drop_last=False`` to process every sample at inference time.
        We intentionally do not set an explicit distributed sampler here so
        Lightning can inject ``UnrepeatedDistributedSamplerWrapper`` in
        multi-device prediction.
        """
        if self.test_dataset is None:
            raise RuntimeError("Predict dataset is not initialized. Call setup(stage='predict') first.")

        return self._build_dataloader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            drop_last=False,
            sampler=None,
        )
