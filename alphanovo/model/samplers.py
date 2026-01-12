"""Samplers for the de novo sequencing task."""

from collections.abc import Iterator

import lightning.pytorch as pl
import torch
import torch.distributed as dist
from loguru import logger

from alphanovo.model.distributed import get_world_size_and_rank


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
    - Index computation is deferred until first iteration to ensure correct
      world_size from torch.distributed when used with Lightning's DDP.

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
    accumulate_grad_batches : int, default=1
        Number of gradient accumulation steps. Used to compute global micro-batch
        size for proper sharding across ranks.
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
    >>> ds = torch.utils.data.TensorDataset(torch.arange(10))
    >>> s0 = ResumableRandomSampler(ds, DummyTrainer(0), seed=123, batch_size=2, accumulate_grad_batches=1)
    >>> s1 = ResumableRandomSampler(ds, DummyTrainer(1), seed=123, batch_size=2, accumulate_grad_batches=1)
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
        accumulate_grad_batches: int = 1,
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
        self._accumulate_grad_batches = accumulate_grad_batches
        self._skip_batches = skip_batches
        self._epoch_to_resume_from = epoch_to_resume_from
        self._drop_last = drop_last
        self._indices: list[int] | None = None  # Lazy initialization
        self._epoch_override: int | None = None

    def _current_epoch(self) -> int:
        """Get the current epoch for index computation.

        Returns the epoch override if set, otherwise queries the trainer.
        When trainer is None (e.g., during Lightning's estimated_stepping_batches
        calculation before training starts), defaults to epoch 0.
        """
        if self._epoch_override is not None:
            return int(self._epoch_override)
        if self._trainer is None:
            return 0
        return int(self._trainer.current_epoch)

    def _get_accumulate_grad_batches(self) -> int:
        """Get gradient accumulation steps."""
        if not self._drop_last:
            return 1
        return self._accumulate_grad_batches

    def _compute_samples_to_skip(self, epoch: int, all_indices: list[int]) -> list[int]:
        """Compute how many samples to skip when resuming from checkpoint."""
        if epoch != self._epoch_to_resume_from or self._skip_batches <= 0:
            return all_indices

        world_size, _ = get_world_size_and_rank(self._trainer)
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
        """Partition indices across multiple ranks.

        Note: accumulate_grad_batches is kept for API compatibility but does NOT
        affect how samples are divided across ranks. Each rank should see
        dataset_size/world_size samples per epoch regardless of gradient
        accumulation settings. Gradient accumulation only affects when
        optimizer steps happen, not how many samples each rank processes.
        """
        local_batch_size = self._batch_size
        # Chunk size is just batch_size * world_size (one batch per rank)
        chunk = local_batch_size * world_size

        if chunk <= 0:
            return remaining

        num_full_chunks = len(remaining) // chunk
        total_full = num_full_chunks * chunk
        leftover_count = len(remaining) - total_full

        if self._drop_last and leftover_count > 0:
            logger.debug(
                f"Dropping {leftover_count} leftover samples that do not form a full global batch (chunk={chunk})",
            )
            padded = remaining[:total_full]
        elif leftover_count > 0:
            padding_needed = chunk - leftover_count
            logger.debug(
                f"Padding {padding_needed} samples to include all {leftover_count} leftover samples "
                f"(chunk={chunk}, drop_last=False)",
            )
            padded = list(remaining)
            while padding_needed > 0:
                take = min(padding_needed, len(remaining))
                padded.extend(remaining[:take])
                padding_needed -= take
        else:
            padded = remaining

        # Each rank gets `local_batch_size` samples per chunk.
        #
        # IMPORTANT (DDP): Do NOT assign contiguous blocks per rank within a chunk.
        # When we pad the tail (drop_last=False), contiguous assignment can lead to
        # later ranks receiving *only* padding duplicates (see validation hang repro:
        # ranks 2/3 owned 0 deduplicated samples and raced ahead into collectives).
        #
        # Instead, interleave indices within each chunk so every rank receives a
        # mix of real samples and padding, keeping work balanced.
        rank_indices: list[int] = []
        for base in range(0, len(padded), chunk):
            chunk_indices = padded[base : base + chunk]
            rank_indices.extend(chunk_indices[rank::world_size])

        # Defensive: ensure we always return exactly the expected number of indices
        # (helps catch bugs early if chunk math changes).
        expected = len(padded) // world_size
        if len(rank_indices) != expected:
            msg = f"Rank {rank}: expected {expected} indices, got {len(rank_indices)}"
            raise RuntimeError(msg)

        return rank_indices

    def _update_indices_for_epoch(self) -> None:
        epoch = self._current_epoch()

        # Deterministic shuffle per epoch
        g = torch.Generator()
        g.manual_seed(self._seed + epoch)
        all_indices = torch.randperm(self._num_samples, generator=g).tolist()

        remaining = self._compute_samples_to_skip(epoch, all_indices)

        world_size, rank = get_world_size_and_rank(self._trainer)

        logger.debug(
            f"Sampler update: world_size={world_size}, rank={rank}, dist.is_initialized={dist.is_initialized()}"
        )

        # Optimization for single GPU: use exact dataset
        if world_size <= 1:
            self._indices = remaining
            return

        # Note: accumulate_grad_batches doesn't affect sharding, only resumption
        self._indices = self._partition_indices_for_multi_rank(
            remaining,
            world_size,
            rank,
            accumulate_grad_batches=1,  # Not used for sharding
        )

    def _ensure_indices_computed(self) -> None:
        """Compute indices if not already done (lazy initialization)."""
        if self._indices is None:
            self._update_indices_for_epoch()

    def __iter__(self) -> Iterator[int]:
        self._ensure_indices_computed()
        return iter(self._indices)

    def __len__(self) -> int:
        """Return the number of samples this rank will iterate over.

        This is called by Lightning for estimated_stepping_batches before
        __iter__, so we compute the expected length without materializing
        full indices, using torch.distributed for accurate world_size.
        """
        if self._indices is None:
            world_size, _ = get_world_size_and_rank(self._trainer)

            if world_size <= 1:
                return self._num_samples

            # Compute expected length after sharding across ranks
            # Each rank sees dataset_size / world_size samples per epoch
            chunk = self._batch_size * world_size
            num_full_chunks = self._num_samples // chunk
            samples_per_rank = self._batch_size

            if self._drop_last:
                return num_full_chunks * samples_per_rank
            # With padding, all samples are included (rounded up to full chunk)
            total_padded = ((self._num_samples + chunk - 1) // chunk) * chunk
            return (total_padded // chunk) * samples_per_rank

        return len(self._indices)

    def set_epoch(self, epoch: int) -> None:
        """Update internal state for a new epoch and reshuffle indices."""
        self._epoch_override = int(epoch)
        self._update_indices_for_epoch()
