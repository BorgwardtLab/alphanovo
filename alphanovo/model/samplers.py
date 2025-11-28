"""Samplers for the de novo sequencing task."""

from collections.abc import Iterator

import lightning.pytorch as pl
import torch
from loguru import logger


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
        The sampler uses this along with the world size to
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
            world_size, _rank = self._get_world_size(), self._get_rank()
            global_microbatch = self._batch_size * max(1, world_size)
            samples_to_skip_count = self._skip_batches * global_microbatch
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
