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
      micro-batch.
    - When ``drop_last=True`` (default), leftover samples that cannot form a
      full micro-batch across ranks are dropped to keep all ranks in sync.
    - When ``drop_last=False``, leftover samples are distributed across ranks
      and indices are padded (by wrapping) so that all ranks have equal length.
      This is useful for validation/test where you want to process all samples.
    - For single-GPU runs (``world_size == 1``), no samples are dropped regardless
      of the ``drop_last`` setting.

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
    drop_last : bool, default=True
        If True, drop leftover samples that don't form a complete micro-batch
        across all ranks. If False, pad indices so all ranks have equal length.
        Set to False for validation/test to process all samples.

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
        *,
        drop_last: bool = True,
    ) -> None:
        self._data_source = data_source
        self._num_samples = len(self._data_source)
        self._trainer = trainer
        self._seed = seed
        self._batch_size = batch_size
        self._skip_batches = skip_batches
        self._epoch_to_resume_from = epoch_to_resume_from
        self._drop_last = drop_last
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

    def _get_accumulate_grad_batches(self) -> int:
        """Get gradient accumulation steps from trainer if drop_last is True."""
        if not self._drop_last:
            return 1
        accum = getattr(self._trainer, "accumulate_grad_batches", 1)
        return accum if isinstance(accum, int) else 1

    def _compute_samples_to_skip(self, epoch: int, all_indices: list[int]) -> list[int]:
        """Compute how many samples to skip when resuming from checkpoint."""
        if epoch != self._epoch_to_resume_from or self._skip_batches <= 0:
            return all_indices

        world_size = self._get_world_size()
        accumulate_grad_batches = self._get_accumulate_grad_batches()
        global_microbatch = self._batch_size * max(1, world_size) * accumulate_grad_batches
        samples_to_skip_count = self._skip_batches * global_microbatch
        samples_to_skip_count = min(samples_to_skip_count, self._num_samples)
        return all_indices[samples_to_skip_count:]

    def _partition_indices_for_multi_rank(
        self,
        remaining: list[int],
        world_size: int,
        rank: int,
        accumulate_grad_batches: int,
    ) -> list[int]:
        """Partition indices across multiple ranks with gradient accumulation."""
        local_batch_size = self._batch_size
        chunk = local_batch_size * world_size * accumulate_grad_batches

        if chunk <= 0:
            return remaining

        num_full_chunks = len(remaining) // chunk
        total_full = num_full_chunks * chunk
        leftover_count = len(remaining) - total_full

        if self._drop_last and leftover_count > 0:
            logger.debug(
                f"Dropping {leftover_count} leftover samples that do not form a full global micro-batch "
                f"(chunk={chunk})",
            )
            padded = remaining[:total_full]
        elif leftover_count > 0:
            padding_needed = chunk - leftover_count
            logger.debug(
                f"Padding {padding_needed} samples to include all {leftover_count} leftover samples "
                f"(chunk={chunk}, drop_last=False)",
            )
            padded = remaining + remaining[:padding_needed]
        else:
            padded = remaining

        samples_per_rank = local_batch_size * accumulate_grad_batches
        start_offset = rank * samples_per_rank

        rank_indices: list[int] = []
        for base in range(0, len(padded), chunk):
            start = base + start_offset
            end = start + samples_per_rank
            rank_indices.extend(padded[start:end])

        return rank_indices

    def _update_indices_for_epoch(self) -> None:
        epoch = self._current_epoch()

        # Deterministic shuffle per epoch
        g = torch.Generator()
        g.manual_seed(self._seed + epoch)
        all_indices = torch.randperm(self._num_samples, generator=g).tolist()

        remaining = self._compute_samples_to_skip(epoch, all_indices)

        world_size, rank = self._get_world_size(), self._get_rank()
        accumulate_grad_batches = self._get_accumulate_grad_batches()

        # Optimization for single GPU without accumulation: use exact dataset
        if world_size <= 1 and accumulate_grad_batches == 1:
            self._indices = remaining
            return

        self._indices = self._partition_indices_for_multi_rank(
            remaining,
            world_size,
            rank,
            accumulate_grad_batches,
        )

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
