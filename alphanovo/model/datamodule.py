"""Data loaders for the de novo sequencing task."""

import functools
import os
from collections.abc import Sequence
from typing import Any

import lightning.pytorch as pl
import torch
import torch.distributed as dist
from loguru import logger
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from alphanovo.dataset.arrow_dataset import StreamingDataset
from alphanovo.dataset.augmentation import AugmentationConfig, build_augmentation
from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.dataset.transforms import seed_worker
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.window_metadata import validate_precursor_match_mode

DATASET_CLASSES = {
    "in_memory": InMemoryDataset,
    "streaming": StreamingDataset,
}

PREDICTION_GROUP_BATCHES = 8
"""Prediction batches per group of similar precursor mass that is ordered by peak count.

Larger groups leave less padding but mix more precursor masses, and so peptide lengths, into a batch, whose
beams all wait for its longest peptide.
"""


class DeNovoDataModule(pl.LightningDataModule):
    """Prepare MS/MS data loaders for AlphaNovo training, evaluation, and prediction.

    Parameters
    ----------
    train_paths : Optional[str]
        Path to the directory containing spectral library files corresponding to the training data.
    valid_paths : Optional[str]
        Path to the directory containing spectral library files corresponding to the validation data.
    test_paths : Optional[str]
        Path to the directory containing spectral library files corresponding to the testing data.
        Test and prediction loaders skip spectra with missing or zero precursor
        charge without changing the stored inputs.
    train_batch_size : int
        The batch size to use for training.
    eval_batch_size : int
        The batch size to use for inference.
    preprocessing : PreprocessingConfig
        Shared spectrum preprocessing parameters.
    n_workers : int, optional
        The number of workers to use for data loading. By default, the number of
        available CPU cores on the current machine is used.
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
    precursor_match_mode : str
        Precursor matching mode (``'ppm'`` or ``'window'``). Isolation windows are
        loaded for the validation/test splits only when this is ``'window'``; the
        training split never loads them.
    sort_by_precursor_mass : bool
        Batch spectra of similar neutral precursor mass and peak count for prediction:
        the spectra in increasing mass are split into groups of
        ``PREDICTION_GROUP_BATCHES`` batches, each ordered by peak count. Needs an
        in-memory dataset: the prediction loader raises for streaming input.
    precursor_input : {"observed", "ms1_peak", "instrument"}
        Streaming datasets only: which stored value becomes the observed precursor m/z in
        every split, see ``StreamingDataset``. Only the training split draws the isolation
        centre swap of ``augmentation_config``.

    Notes
    -----
    Ground-truth peptide tokens are always collated in canonical N-to-C order.
    Direction-specific training targets are constructed by the model.
    Prediction omits peptide labels and label-based filters, returning
    ``gt_tokens=None``. Training, validation and testing retain strict encoding.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        train_paths: str | None = None,
        valid_paths: str | None = None,
        test_paths: str | None = None,
        limit_loaded_files: int | None = None,
        train_batch_size: int = 128,
        eval_batch_size: int = 128,
        preprocessing: PreprocessingConfig = PreprocessingConfig(),
        dataset_type: str = "in_memory",
        n_workers: int | None = None,
        min_sequence_coverage: float = 0.0,
        alphabet: Alphabet | None = None,
        seed: int = 42,
        context_path: str | None = None,
        context_dim: int = 16,
        *,
        precursor_match_mode: str,
        shuffle_train: bool = True,
        shuffle_val: bool = False,
        sort_by_precursor_mass: bool = True,
        is_preprocessed: bool = False,
        include_rt: bool = False,
        hf_shuffle_buffer_size: int,
        precursor_input: str = "observed",
        augmentation_config: AugmentationConfig | None = None,
        train_peak_field_columns: tuple[str, ...] = (),
        enable_peak_features: bool = False,
        max_length: int | None = None,
    ) -> None:
        super().__init__()
        self.augmentation_config = augmentation_config
        self.train_paths = self._normalize_paths(train_paths, dataset_type)
        self.valid_paths = self._normalize_paths(valid_paths, dataset_type)
        self.test_paths = self._normalize_paths(test_paths, dataset_type)
        self.limit_loaded_files = limit_loaded_files
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.preprocessing = preprocessing
        self.n_workers = n_workers if n_workers is not None else (os.cpu_count() or 1)
        self.train_dataset = None
        self.valid_dataset = None
        self.test_dataset = None
        self._test_include_labels: bool | None = None
        self.shuffle_train = shuffle_train
        self.shuffle_val = shuffle_val
        self.sort_by_precursor_mass = sort_by_precursor_mass
        self.dataset_type = dataset_type
        if self.dataset_type not in DATASET_CLASSES:
            raise ValueError(f"Unsupported dataset type: {self.dataset_type}, must be one of {sorted(DATASET_CLASSES)}")
        if alphabet is None:
            raise ValueError("Alphabet is required")
        self.alphabet = alphabet
        self.precursor_match_mode = validate_precursor_match_mode(precursor_match_mode)
        self.max_length = max_length
        self.context_path = context_path
        self.context_dim = context_dim
        self.collate_fn = Collator(
            alphabet=alphabet,
            include_rt=include_rt,
            include_context=context_path is not None,
            max_length=max_length,
        )
        self.predict_collate_fn = Collator(
            alphabet=alphabet,
            include_rt=include_rt,
            include_context=context_path is not None,
            include_labels=False,
        )
        self.is_preprocessed = is_preprocessed
        self.min_sequence_coverage = min_sequence_coverage
        self.seed = seed
        self.include_rt = include_rt
        self.hf_shuffle_buffer_size = hf_shuffle_buffer_size
        self.precursor_input = precursor_input
        self.train_peak_field_columns = train_peak_field_columns
        self.enable_peak_features = enable_peak_features

        self._generator = torch.Generator()
        self._generator.manual_seed(seed)

    @staticmethod
    def _normalize_paths(
        paths: str | Sequence[str] | None,
        dataset_type: str,
    ) -> str | Sequence[str] | None:
        """Normalize dataset path inputs for the selected backend.

        Streaming datasets consume a single split directory, while in-memory
        datasets can accept one or more HDF files.
        """

        if paths is None or dataset_type != "streaming" or isinstance(paths, str):
            return paths

        normalized = list(paths)
        if len(normalized) != 1:
            raise ValueError("Streaming datasets require exactly one split directory path.")
        return normalized[0]

    # TODO: Refactor setup into smaller helpers so C901, PLR0912 and PLR0915 suppressions can be removed.
    def setup(self, stage: str | None = None) -> None:  # noqa: C901, PLR0912, PLR0915
        """
        Set up the PyTorch Datasets.

        Parameters
        ----------
        stage : str {"fit", "validate", "test", "predict"}
            The stage indicating which Datasets to prepare. All are prepared by
            default if stage is None (manual call).
        """
        dataset_class = DATASET_CLASSES[self.dataset_type]

        dataset_kwargs: dict[str, Any] = {
            "preprocessing": self.preprocessing,
            "is_preprocessed": self.is_preprocessed,
            "min_sequence_coverage": self.min_sequence_coverage,
            "context_path": self.context_path,
            "context_dim": self.context_dim,
            "enable_peak_features": self.enable_peak_features,
        }
        if self.max_length is not None:
            dataset_kwargs["alphabet"] = self.alphabet
            dataset_kwargs["max_length"] = self.max_length
        if self.dataset_type == "streaming":
            dataset_kwargs["shuffle_buffer_size"] = self.hf_shuffle_buffer_size
            dataset_kwargs["seed"] = self.seed
            dataset_kwargs["precursor_input"] = self.precursor_input
        else:
            dataset_kwargs["limit_loaded_files"] = self.limit_loaded_files

        make_dataset_fn = functools.partial(dataset_class, **dataset_kwargs)

        if (stage == "fit" or stage is None) and self.train_paths is not None and self.train_dataset is None:
            logger.trace("Creating training dataset")
            # Isolation windows are not needed during training.
            train_kwargs: dict[str, Any] = {"load_isolation_windows": False}
            if self.dataset_type == "streaming":
                train_kwargs["shuffle"] = self.shuffle_train
                train_kwargs["peak_field_columns"] = self.train_peak_field_columns
            if self.augmentation_config is not None:
                train_kwargs["augmentation"] = build_augmentation(self.augmentation_config)
                train_kwargs["precursor_mz_noise_ppm"] = (
                    self.augmentation_config.precursor_mz_noise_sigma_ppm if self.augmentation_config.enabled else 0.0
                )
                if self.dataset_type == "streaming" and self.augmentation_config.enabled:
                    train_kwargs["isolation_centre_swap_prob"] = self.augmentation_config.isolation_centre_swap_prob
                elif self.augmentation_config.enabled and self.augmentation_config.isolation_centre_swap_prob > 0.0:
                    logger.warning(
                        f"Ignoring isolation_centre_swap_prob={self.augmentation_config.isolation_centre_swap_prob}: "
                        f"the swap needs streaming data, got dataset_type={self.dataset_type!r}."
                    )
            self.train_dataset = make_dataset_fn(self.train_paths, **train_kwargs)
            if self.dataset_type == "streaming":
                logger.info(f"Training dataset (global examples): {self.train_dataset.global_num_examples}")
            else:
                logger.info(f"Training dataset: {len(self.train_dataset)}")

        if (stage in ("fit", "validate") or stage is None) and (
            self.valid_paths is not None and self.valid_dataset is None
        ):
            logger.trace("Creating validation dataset")
            valid_kwargs: dict[str, Any] = {"load_isolation_windows": self.precursor_match_mode == "window"}
            if self.dataset_type == "streaming":
                valid_kwargs["shuffle"] = self.shuffle_val
            self.valid_dataset = make_dataset_fn(self.valid_paths, **valid_kwargs)
            if self.dataset_type == "streaming":
                logger.info(f"Validation dataset (global examples): {self.valid_dataset.global_num_examples}")
            else:
                logger.info(f"Validation dataset: {len(self.valid_dataset)}")

        include_labels = stage != "predict"
        if (
            (stage in ("test", "predict") or stage is None)
            and self.test_paths is not None
            and (self.test_dataset is None or self._test_include_labels != include_labels)
        ):
            logger.trace("Creating test/predict dataset")
            test_kwargs: dict[str, Any] = {
                "load_isolation_windows": self.precursor_match_mode == "window",
                "skip_unavailable_charge": True,
                "include_labels": include_labels,
            }
            if self.dataset_type == "streaming":
                test_kwargs["shuffle"] = self.shuffle_val
            self.test_dataset = make_dataset_fn(self.test_paths, **test_kwargs)
            self._test_include_labels = include_labels
            if self.dataset_type == "streaming":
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

        if dist.is_initialized():
            world_size = int(dist.get_world_size())
            rank = int(dist.get_rank())
        elif self.trainer is not None:
            world_size = int(self.trainer.world_size)
            rank = int(self.trainer.global_rank)
            if world_size > 1:
                raise RuntimeError(
                    "Distributed sampler requested before torch.distributed initialization. "
                    "World size must come from initialized distributed runtime."
                )
        else:
            return None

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

    def _resolve_num_workers(self, dataset: torch.utils.data.Dataset, *, evaluation: bool = False) -> int:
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
        num_workers = self._resolve_num_workers(self.train_dataset, evaluation=False)

        return DataLoader(
            self.train_dataset,
            sampler=sampler,
            batch_size=self.train_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=num_workers,
            persistent_workers=False,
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
        num_workers = self._resolve_num_workers(self.valid_dataset, evaluation=True)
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
        if self.test_dataset is None or not self._test_include_labels:
            raise RuntimeError("Test dataset is not initialized. Call setup(stage='test') before test_dataloader().")

        sampler = self._distributed_sampler(self.test_dataset, shuffle=False, drop_last=False)
        num_workers = self._resolve_num_workers(self.test_dataset, evaluation=True)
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

    def predict_dataloader(self, *, include_labels: bool = False) -> torch.utils.data.DataLoader:
        """Build a prediction loader, optionally retaining targets for evaluation.

        Parameters
        ----------
        include_labels : bool
            Encode labels from ``setup('test')`` for explicit metric evaluation.
            The default consumes label-free data from ``setup('predict')``.

        Returns
        -------
        torch.utils.data.DataLoader
            Prediction batches. Lightning supplies the prediction sampler so
            distributed evaluation does not pad the input with repeated spectra.
        """
        if self.test_dataset is None or self._test_include_labels != include_labels:
            stage = "test" if include_labels else "predict"
            raise RuntimeError(f"Predict dataset is not initialized. Call setup(stage={stage!r}) first.")

        dataset = self.test_dataset
        if self.sort_by_precursor_mass:
            if not isinstance(dataset, InMemoryDataset):
                raise ValueError(
                    f"inference.sort_by_precursor_mass needs spectra in memory, but {type(dataset).__name__} "
                    "does not hold them. Set inference.sort_by_precursor_mass=false for streaming input."
                )
            dataset = Subset(dataset, dataset.prediction_order(PREDICTION_GROUP_BATCHES * self.eval_batch_size))
        num_workers = self._resolve_num_workers(dataset, evaluation=True)
        return DataLoader(
            dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn if include_labels else self.predict_collate_fn,
            pin_memory=True,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            worker_init_fn=seed_worker,
            generator=self._generator,
            drop_last=False,
            shuffle=False,
        )
