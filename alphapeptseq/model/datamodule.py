"""Data loaders for the de novo sequencing task."""

import functools
import os
from typing import Optional

import lightning.pytorch as pl
import numpy as np
import torch
from loguru import logger

from alphapeptseq.dataset.collate import custom_collate
from alphapeptseq.dataset.dataset import (
    SpectraDataset,
    SpectraIterableDataset,
    UniformSpectraDataset,
)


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
    """

    def __init__(
        self,
        train_paths: Optional[str] = None,
        valid_paths: Optional[str] = None,
        test_paths: Optional[str] = None,
        limit_loaded_files: Optional[int] = None,
        train_batch_size: int = 128,
        eval_batch_size: int = 1028,
        n_peaks: Optional[int] = 150,
        min_mz: float = 50.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        dataset_type: str = "uniform",
        n_workers: Optional[int] = None,
        random_state: Optional[int] = None,
        shuffle_train: bool = True,
        shuffle_val: bool = False,
        reverse: bool = False,
        is_preprocessed: bool = False,
        min_sequence_coverage: float = 0.0,
    ):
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
        self.collate_fn = functools.partial(custom_collate, reverse=reverse)
        self.is_preprocessed = is_preprocessed
        self.min_sequence_coverage = min_sequence_coverage

    def setup(self, stage: str = None, annotated: bool = True) -> None:
        """
        Set up the PyTorch Datasets.

        Parameters
        ----------
        stage : str {"fit", "validate", "test"}
            The stage indicating which Datasets to prepare. All are prepared by
            default.
        annotated: bool
            True if peptide sequence annotations are available for the test
            data.
        """
        if self.dataset_type == "uniform":
            dataset = UniformSpectraDataset
        elif self.dataset_type == "spectra":
            dataset = SpectraDataset
        elif self.dataset_type == "spectra_iterable":
            dataset = SpectraIterableDataset
        else:
            raise ValueError(
                f"Unknown dataset type: {self.dataset_type}, "
                "must be one of ['uniform', 'spectra', "
                "'spectra_iterable']"
            )

        if stage in (None, "fit", "validate"):
            logger.trace("Creating training and validation datasets")

            make_dataset = functools.partial(
                dataset,
                limit_loaded_files=self.limit_loaded_files,
                n_peaks=self.n_peaks,
                min_mz=self.min_mz,
                max_mz=self.max_mz,
                min_intensity=self.min_intensity,
                remove_precursor_tol=self.remove_precursor_tol,
                is_preprocessed=self.is_preprocessed,
                min_sequence_coverage=self.min_sequence_coverage,
            )
            if self.train_paths is not None:
                logger.info(f"Setting up training data from {self.train_paths}")
                self.train_dataset = make_dataset(
                    self.train_paths,
                    random_state=self.rng,
                )
                logger.info(f"Training dataset size: {len(self.train_dataset)}")
            if self.valid_paths is not None:
                logger.info(
                    f"Setting up validation data from {self.valid_paths}"
                )
                self.valid_dataset = make_dataset(self.valid_paths)
                logger.info(
                    f"Validation dataset size: {len(self.valid_dataset)}"
                )

        if stage in (None, "test"):
            make_dataset = functools.partial(
                dataset,
                limit_loaded_files=self.limit_loaded_files,
                n_peaks=self.n_peaks,
                min_mz=self.min_mz,
                max_mz=self.max_mz,
                min_intensity=self.min_intensity,
                remove_precursor_tol=self.remove_precursor_tol,
                is_preprocessed=self.is_preprocessed,
                min_sequence_coverage=self.min_sequence_coverage,
            )
            if self.test_paths is not None:
                logger.info(f"Setting up test data from {self.test_paths}")
                self.test_dataset = make_dataset(self.test_paths)

    def _make_loader(
        self,
        dataset: torch.utils.data.Dataset,
        batch_size: int,
        shuffle: bool,
    ) -> torch.utils.data.DataLoader:
        """
        Create a PyTorch DataLoader.

        Parameters
        ----------
        dataset : torch.utils.data.Dataset
            A PyTorch Dataset.
        batch_size : int
            The batch size to use.
        shuffle : bool
            Option to shuffle the batches.

        Returns
        -------
        torch.utils.data.DataLoader
            A PyTorch DataLoader.
        """
        if isinstance(dataset, torch.utils.data.IterableDataset):
            if shuffle:
                shuffle = False
                logger.warning(
                    "Shuffling is not supported for IterableDatasets, "
                    "although it implemented internally. "
                    "Shuffling flag is switched to False."
                )
            if self.n_workers > 4:
                logger.warning(
                    "Large number of workers degrades the performance of "
                    "IterableDatasets. Number of workers is set to 4."
                )
                self.n_workers = 4
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            shuffle=shuffle,
        )

    def train_dataloader(self, shuffle: bool) -> torch.utils.data.DataLoader:
        """Get the training DataLoader."""
        return self._make_loader(
            self.train_dataset, self.train_batch_size, shuffle=shuffle
        )

    def val_dataloader(self, shuffle: bool) -> torch.utils.data.DataLoader:
        """Get the validation DataLoader."""
        return self._make_loader(
            self.valid_dataset, self.eval_batch_size, shuffle=shuffle
        )

    def test_dataloader(
        self, shuffle: bool = False
    ) -> torch.utils.data.DataLoader:
        """Get the test DataLoader."""
        return self._make_loader(
            self.test_dataset, self.eval_batch_size, shuffle=shuffle
        )

    def predict_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the predict DataLoader."""
        return self._make_loader(
            self.test_dataset, self.eval_batch_size, shuffle=False
        )
