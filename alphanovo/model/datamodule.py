"""Data loaders for the de novo sequencing task."""

import functools
import os
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from alphanovo.dataset.arrow_dataset import (
    DEFAULT_SHUFFLE_BUFFER_SIZE,
    HFSpectraStreamingDataset,
)
from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import SpectraDataset
from alphanovo.model.distributed import get_world_size_and_rank
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.io import seed_worker

DATASET_CLASSES = {
    "spectra": SpectraDataset,
    "spectra_hf": HFSpectraStreamingDataset,
}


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
        dataset_type: str = "spectra",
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
        hf_shuffle_buffer_size: int = DEFAULT_SHUFFLE_BUFFER_SIZE,
        hf_shuffle_seed: int | None = None,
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
        if self.dataset_type not in DATASET_CLASSES:
            raise ValueError(f"Unsupported dataset type: {self.dataset_type}, must be one of {sorted(DATASET_CLASSES)}")
        if alphabet is None:
            raise ValueError("Alphabet is required")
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
        self.hf_shuffle_buffer_size = hf_shuffle_buffer_size
        self.hf_shuffle_seed = hf_shuffle_seed

        self._generator = torch.Generator()
        self._generator.manual_seed(seed)

    def setup(self, stage: str | None = None, *, annotated: bool = True) -> None:  # noqa: C901, PLR0912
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
        dataset_class = DATASET_CLASSES[self.dataset_type]

        # Build common arguments for all dataset types
        dataset_kwargs: dict[str, Any] = {
            "limit_loaded_files": self.limit_loaded_files,
            "n_peaks": self.n_peaks,
            "min_mz": self.min_mz,
            "max_mz": self.max_mz,
            "min_intensity": self.min_intensity,
            "remove_precursor_tol": self.remove_precursor_tol,
            "is_preprocessed": self.is_preprocessed,
            "min_sequence_coverage": self.min_sequence_coverage,
            "context_path": self.context_path,
            "context_dim": self.context_dim,
        }

        if self.dataset_type == "spectra_hf":
            dataset_kwargs["shuffle_buffer_size"] = self.hf_shuffle_buffer_size
            dataset_kwargs["seed"] = self.seed if self.hf_shuffle_seed is None else self.hf_shuffle_seed

        make_dataset_fn = functools.partial(dataset_class, **dataset_kwargs)

        if (stage == "fit" or stage is None) and self.train_paths is not None and self.train_dataset is None:
            logger.trace("Creating training dataset")
            train_kwargs = {"random_state": self.rng}
            if self.dataset_type == "spectra_hf":
                train_kwargs["shuffle"] = self.shuffle_train
            self.train_dataset = make_dataset_fn(self.train_paths, **train_kwargs)
            if self.dataset_type == "spectra_hf":
                logger.info(f"Training dataset (global examples): {self.train_dataset.global_num_examples}")
            else:
                logger.info(f"Training dataset: {len(self.train_dataset)}")

        if (stage in ("fit", "validate") or stage is None) and (
            self.valid_paths is not None and self.valid_dataset is None
        ):
            logger.trace("Creating validation dataset")
            valid_kwargs: dict[str, Any] = {}
            if self.dataset_type == "spectra_hf":
                valid_kwargs["shuffle"] = self.shuffle_val
            self.valid_dataset = make_dataset_fn(self.valid_paths, **valid_kwargs)
            if self.dataset_type == "spectra_hf":
                logger.info(f"Validation dataset (global examples): {self.valid_dataset.global_num_examples}")
            else:
                logger.info(f"Validation dataset: {len(self.valid_dataset)}")

        if (stage in ("test", "predict") or stage is None) and (
            self.test_paths is not None and self.test_dataset is None
        ):
            logger.trace("Creating test/predict dataset")
            test_kwargs: dict[str, Any] = {}
            if self.dataset_type == "spectra_hf":
                test_kwargs["shuffle"] = self.shuffle_val
            self.test_dataset = make_dataset_fn(self.test_paths, **test_kwargs)
            if self.dataset_type == "spectra_hf":
                logger.info(f"Test/Predict dataset (global examples): {self.test_dataset.global_num_examples}")
            elif hasattr(self.test_dataset, "__len__"):  # Iterable datasets might not have len immediately
                logger.info(f"Test/Predict dataset: {len(self.test_dataset)}")
            else:
                logger.info("Test/Predict dataset (Iterable) created.")

    def _distributed_sampler(
        self,
        dataset: torch.utils.data.Dataset,
        *,
        shuffle: bool,
        drop_last: bool,
    ) -> DistributedSampler | None:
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

    def _resolve_num_workers(self, dataset: torch.utils.data.Dataset) -> int:
        """Return an effective worker count for the given dataset type."""
        num_workers = self.n_workers
        if isinstance(dataset, torch.utils.data.IterableDataset) and num_workers > 4:
            logger.warning(
                "Large number of workers degrades the performance of "
                "IterableDatasets. Number of workers is set to 4. Consider reducing."
            )
            num_workers = 4
        return num_workers

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the training DataLoader."""
        if self.train_dataset is None:
            raise RuntimeError(
                "Training dataset is not initialized. Call setup(stage='fit') before train_dataloader()."
            )

        sampler = self._distributed_sampler(self.train_dataset, shuffle=self.shuffle_train, drop_last=True)
        num_workers = self._resolve_num_workers(self.train_dataset)

        return DataLoader(
            self.train_dataset,
            sampler=sampler,
            batch_size=self.train_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            worker_init_fn=seed_worker,
            generator=self._generator,
            drop_last=True,
            shuffle=self.shuffle_train
            if sampler is None and not isinstance(self.train_dataset, torch.utils.data.IterableDataset)
            else False,
        )

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the validation DataLoader."""
        if self.valid_dataset is None:
            raise RuntimeError("Validation dataset is not initialized. Call setup(stage='fit'|'validate') first.")

        sampler = self._distributed_sampler(self.valid_dataset, shuffle=self.shuffle_val, drop_last=False)
        num_workers = self._resolve_num_workers(self.valid_dataset)
        return DataLoader(
            self.valid_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            sampler=sampler,
            worker_init_fn=seed_worker,
            generator=self._generator,
            drop_last=False,
            shuffle=self.shuffle_val
            if sampler is None and not isinstance(self.valid_dataset, torch.utils.data.IterableDataset)
            else False,
        )

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the test DataLoader."""
        if self.test_dataset is None:
            raise RuntimeError("Test dataset is not initialized. Call setup(stage='test') before test_dataloader().")

        sampler = self._distributed_sampler(self.test_dataset, shuffle=False, drop_last=False)
        num_workers = self._resolve_num_workers(self.test_dataset)
        return DataLoader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            sampler=sampler,
            worker_init_fn=seed_worker,
            generator=self._generator,
            drop_last=False,
            shuffle=False,
        )

    def predict_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the predict DataLoader."""
        if self.test_dataset is None:
            raise RuntimeError("Predict dataset is not initialized. Call setup(stage='predict') first.")

        sampler = None
        num_workers = self._resolve_num_workers(self.test_dataset)
        return DataLoader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            sampler=sampler,
            worker_init_fn=seed_worker,
            generator=self._generator,
            drop_last=False,
            shuffle=False,
        )
