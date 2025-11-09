"""Data loaders for the de novo sequencing task."""

import functools
import os
from collections.abc import Iterator

import lightning.pytorch as pl
import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader

from alphanovo.dataset.collate import custom_collate
from alphanovo.dataset.dataset import (
    SpectraDataset,
    SpectraIterableDataset,
    UniformSpectraDataset,
)
from alphanovo.tokenizers import Alphabet


class ResumableRandomSampler(torch.utils.data.Sampler):
    """Resumable random sampler with optional distributed sharding.

    This sampler creates a deterministic random permutation of dataset indices
    per epoch using a base ``seed`` offset by the current epoch. When resuming
    from a checkpoint, it skips the number of global samples corresponding to
    the provided ``skip_batches`` and ``epoch_to_resume_from``. In distributed
    settings, it shards indices across ranks so that each rank sees disjoint
    local batches.

    Notes
    -----
    - If multiple GPUs are used (``world_size > 1``), indices are partitioned
      by full global micro-batches of size ``batch_size * world_size``. Each
      rank receives a contiguous slice of length ``batch_size`` from every
      micro-batch. Any leftover samples that cannot form a full micro-batch
      across ranks are dropped to keep all ranks in sync.
    - For single-GPU runs (``world_size == 1``), no samples are dropped and the
      behavior matches a standard random sampler with resume support.

    Parameters
    ----------
    data_source : torch.utils.data.Dataset
        Dataset to sample from.
    trainer : pl.Trainer
        Lightning trainer used to query epoch, rank and world size. Only the
        relevant attributes are accessed; a lightweight stub with the same
        attributes also works for testing.
    seed : int
        Base seed for deterministic shuffling per epoch.
    batch_size : int, default=1
        Per-rank batch size (local batch size).
    skip_batches : int, default=0
        Number of optimizer steps already completed at ``epoch_to_resume_from``.
        The sampler uses this along with gradient accumulation and world size to
        compute how many global samples to skip when resuming.
    epoch_to_resume_from : int, default=0
        Epoch number to apply ``skip_batches``. In other epochs, no skipping is
        applied.

    Example
    -------
    >>> import torch
    >>> from types import SimpleNamespace
    >>> class DummyTrainer:
    ...     def __init__(self, rank, world_size=2):
    ...         self.current_epoch = 0
    ...         self.world_size = world_size
    ...         self.global_rank = rank
    ...         self.strategy = SimpleNamespace(world_size=world_size, global_rank=rank)
    ...         self.num_devices = world_size
    ...         self.num_nodes = 1
    ...         self.accumulate_grad_batches = 1
    >>> ds = torch.utils.data.TensorDataset(torch.arange(10))
    >>> s0 = ResumableRandomSampler(ds, DummyTrainer(0), seed=123, batch_size=2)
    >>> s1 = ResumableRandomSampler(ds, DummyTrainer(1), seed=123, batch_size=2)
    >>> idx0, idx1 = list(iter(s0)), list(iter(s1))
    >>> len(idx0) == len(idx1)
    True
    >>> set(idx0).isdisjoint(set(idx1))
    True
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        data_source: torch.utils.data.Dataset,
        trainer: pl.Trainer,
        seed: int,
        batch_size: int = 1,
        skip_batches: int = 0,
        epoch_to_resume_from: int = 0,
    ) -> None:
        self._data_source = data_source
        self._num_samples = len(self._data_source)
        self._trainer = trainer
        self._seed = seed
        self._batch_size = batch_size
        self._skip_batches = skip_batches
        self._epoch_to_resume_from = epoch_to_resume_from
        self._indices: list[int] = []
        self._epoch_override: int | None = None
        self._update_indices_for_epoch()

    def _get_world_size(self) -> int:
        """Infer world_size from Trainer/strategy or torch.distributed."""
        world_size = getattr(self._trainer, "world_size", None)
        if world_size is not None:
            return int(world_size)

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_world_size())
        return 1

    def _get_rank(self) -> int:
        """Infer rank from Trainer/strategy or torch.distributed."""
        rank = getattr(self._trainer, "global_rank", None)
        if rank is not None:
            return int(rank)

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
        return 0

    def _accumulation_for_epoch(self, epoch: int) -> int:
        accum = getattr(self._trainer, "accumulate_grad_batches", 1)
        # This is when one sets a different accumulation schedule per epoch
        if isinstance(accum, dict):
            accum = accum.get(epoch, 1)
        return max(1, accum)

    def _current_epoch(self) -> int:
        return int(self._trainer.current_epoch if self._epoch_override is None else self._epoch_override)

    def _update_indices_for_epoch(self) -> None:
        epoch = self._current_epoch()

        # Deterministic shuffle per epoch
        g = torch.Generator()
        g.manual_seed(self._seed + epoch)
        all_indices = torch.randperm(self._num_samples, generator=g).tolist()

        # Compute how many samples to skip when resuming
        samples_to_skip_count = 0
        if epoch == self._epoch_to_resume_from and self._skip_batches > 0:
            world_size = self._get_world_size(), self._get_rank()
            accum = self._accumulation_for_epoch(epoch)
            global_microbatch = self._batch_size * max(1, world_size)
            samples_to_skip_count = self._skip_batches * accum * global_microbatch
            samples_to_skip_count = min(samples_to_skip_count, self._num_samples)

        remaining = all_indices[samples_to_skip_count:]

        world_size, rank = self._get_world_size(), self._get_rank()
        if world_size <= 1:
            self._indices = remaining
            return

        # Multi-rank behavior: partition by global micro-batches, drop tail to stay in sync
        local_batch_size = self._batch_size
        chunk = local_batch_size * world_size
        if chunk <= 0:
            self._indices = remaining
            return
        num_full_chunks = len(remaining) // chunk
        total = num_full_chunks * chunk
        if total < len(remaining):
            logger.debug(
                f"Dropping {len(remaining) - total} leftover samples that do not form a full global micro-batch "
                f"(chunk={chunk})",
            )
        trimmed = remaining[:total]
        # Select this rank's contiguous slice from each global micro-batch
        start_offset = rank * local_batch_size
        rank_indices: list[int] = []
        for base in range(0, total, chunk):
            start = base + start_offset
            end = start + local_batch_size
            rank_indices.extend(trimmed[start:end])

        self._indices = rank_indices

    def __iter__(self) -> Iterator[int]:
        # Lightning may call set_epoch externally; ensure indices reflect latest epoch
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)

    # Ensure Lightning refreshes shuffling each epoch if it calls set_epoch
    def set_epoch(self, epoch: int) -> None:
        """Update internal state for a new epoch and reshuffle indices."""
        self._epoch_override = int(epoch)
        self._update_indices_for_epoch()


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
        *,
        shuffle_train: bool = True,
        shuffle_val: bool = False,
        is_preprocessed: bool = False,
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
        self.collate_fn = functools.partial(custom_collate, alphabet=alphabet)
        self.is_preprocessed = is_preprocessed
        self.min_sequence_coverage = min_sequence_coverage
        self.seed = seed
        self.fit_epoch_progress = fit_epoch_progress
        self.fit_step_progress = fit_step_progress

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
        if self.dataset_type == "uniform":
            dataset_class = UniformSpectraDataset
        elif self.dataset_type == "spectra":
            dataset_class = SpectraDataset
        elif self.dataset_type == "spectra_iterable":
            dataset_class = SpectraIterableDataset
        else:
            raise ValueError(
                f"Unknown dataset type: {self.dataset_type}, must be one of ['uniform', 'spectra', 'spectra_iterable']"
            )

        make_dataset_fn = functools.partial(
            dataset_class,
            limit_loaded_files=self.limit_loaded_files,
            n_peaks=self.n_peaks,
            min_mz=self.min_mz,
            max_mz=self.max_mz,
            min_intensity=self.min_intensity,
            remove_precursor_tol=self.remove_precursor_tol,
            is_preprocessed=self.is_preprocessed,
            min_sequence_coverage=self.min_sequence_coverage,
        )

        if (stage == "fit" or stage is None) and self.train_paths is not None and self.train_dataset is None:
            logger.trace("Creating training dataset")
            self.train_dataset = make_dataset_fn(
                self.train_paths,
                random_state=self.rng,
            )
            logger.info(f"Training dataset: {len(self.train_dataset)}")

        if (stage in ("fit", "validate") or stage is None) and (
            self.valid_paths is not None and self.valid_dataset is None
        ):
            logger.trace("Creating validation dataset")
            self.valid_dataset = make_dataset_fn(self.valid_paths)
            logger.info(f"Validation dataset: {len(self.valid_dataset)}")

        if (stage in ("test", "predict") or stage is None) and (
            self.test_paths is not None and self.test_dataset is None
        ):
            logger.trace("Creating test/predict dataset")
            self.test_dataset = make_dataset_fn(self.test_paths)
            if hasattr(self.test_dataset, "__len__"):  # Iterable datasets might not have len immediately
                logger.info(f"Test/Predict dataset: {len(self.test_dataset)}")
            else:
                logger.info("Test/Predict dataset (Iterable) created.")

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the training DataLoader."""
        sampler = None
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
        elif self.shuffle_train:
            sampler = ResumableRandomSampler(
                data_source=self.train_dataset,
                trainer=self.trainer,
                seed=self.seed,
                batch_size=self.train_batch_size,
                skip_batches=self.fit_step_progress,
                epoch_to_resume_from=self.fit_epoch_progress,
            )
        else:
            if self.fit_step_progress > 0 or self.fit_epoch_progress > 0:
                raise ValueError(
                    "Shuffling is not supported when resuming from a "
                    "checkpoint. Please shuffle the dataset or implement a "
                    "custom resumable sequential sampler."
                )
            sampler = torch.utils.data.SequentialSampler(
                data_source=self.train_dataset,
            )

        return DataLoader(
            self.train_dataset,
            sampler=sampler,
            batch_size=self.train_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
        )

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the validation DataLoader."""
        return DataLoader(
            self.valid_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=True,
            shuffle=False,
        )

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the test DataLoader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=True,
            shuffle=False,
        )

    def predict_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the predict DataLoader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
            shuffle=False,
        )
