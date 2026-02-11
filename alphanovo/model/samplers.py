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
    from a checkpoint, it automatically reads the batch progress from the
    trainer's fit loop and skips already-processed samples. In distributed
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
    - Resumption state is read directly from the trainer after Lightning
      restores the checkpoint, so no manual state passing is needed.

    Parameters
    ----------
    data_source : torch.utils.data.Dataset
        Dataset to sample from.
    trainer : pl.Trainer
        Lightning trainer used to query epoch, rank, world size, and batch
        progress for resumption. Only the relevant attributes are accessed;
        a lightweight stub with the same attributes also works for testing.
    seed : int
        Base seed for deterministic shuffling per epoch.
    batch_size : int, default=1
        Per-rank batch size (local batch size).
    accumulate_grad_batches : int, default=1
        Number of gradient accumulation steps, used for computing samples
        to skip when resuming from checkpoint.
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
    >>> s0 = ResumableRandomSampler(ds, DummyTrainer(0), seed=123, batch_size=2)
    >>> s1 = ResumableRandomSampler(ds, DummyTrainer(1), seed=123, batch_size=2)
    >>> idx0, idx1 = list(iter(s0)), list(iter(s1))
    >>> len(idx0) == len(idx1)
    True
    >>> set(idx0).isdisjoint(set(idx1))
    True
    """

    def __init__(  # noqa: PLR0913
        self,
        data_source: torch.utils.data.Dataset,
        trainer: pl.Trainer,
        seed: int,
        batch_size: int = 1,
        accumulate_grad_batches: int = 1,
        *,
        drop_last: bool = True,
    ) -> None:
        self._data_source = data_source
        self._num_samples = len(self._data_source)
        self._trainer = trainer
        self._seed = seed
        self._batch_size = batch_size
        self._accumulate_grad_batches = accumulate_grad_batches
        self._drop_last = drop_last
        self._indices: list[int] | None = None  # Lazy initialization
        self._epoch_override: int | None = None
        # Track global_step at creation to detect fresh sampler vs mid-epoch resume
        self._created_at_global_step: int = self._get_trainer_global_step()

    def _current_epoch(self) -> int:
        """Get the current epoch number for shuffling and skip logic.

        The epoch number determines the random seed used for shuffling
        (seed + epoch), ensuring reproducible but different orderings each epoch.

        Priority order:
        1. ``_epoch_override`` if set via ``set_epoch()``
        2. ``trainer.current_epoch`` if trainer is available
        3. 0 if trainer is not yet attached

        Returns
        -------
        int
            Current epoch number (0-indexed).
        """
        if self._epoch_override is not None:
            return int(self._epoch_override)
        if self._trainer is None:
            return 0
        return int(self._trainer.current_epoch)

    def _get_trainer_global_step(self) -> int:
        """Get the trainer's current global step.

        Returns
        -------
        int
            Current global step, or 0 if trainer is not available.
        """
        if self._trainer is None:
            return 0
        try:
            return int(self._trainer.global_step)
        except AttributeError:
            return 0

    def _get_batches_completed_in_epoch(self) -> int:
        """Get the number of micro-batches already completed in the current epoch.

        When resuming from a checkpoint, Lightning restores the batch progress.
        This method reads that progress from the trainer's fit loop state.

        Important: This method must distinguish between:
        1. Genuine mid-epoch resume where some batches were processed with THIS
           sampler instance (global_step advanced after creation, NOT from 0).
        2. Fresh epoch start with stale batch_progress: When
           ``reload_dataloaders_every_n_epochs=1``, a new sampler is created at
           each epoch boundary.  The batch_progress may not be reset yet,
           containing values from the previous epoch.
        3. Checkpoint loaded AFTER sampler creation: The sampler was created at
           ``global_step=0`` (before ``trainer.fit`` loads the checkpoint), then
           the step jumped to the checkpoint value.  The batch_progress is stale
           from the checkpoint, not from this sampler.

        Cases 2 and 3 should return 0 (no skip).

        We detect case (2)/(3) by comparing the trainer's current global_step to
        the global_step when this sampler was created:
        - If they're equal → case 2 (epoch boundary, no change) → return 0
        - If ``_created_at_global_step == 0`` and ``current > 0`` → case 3
          (checkpoint loaded after sampler creation) → return 0.  The sampler
          was created before any checkpoint was loaded, so the jump in
          global_step is from checkpoint restoration, not actual training with
          this sampler instance.  On a genuine mid-epoch preemption restart the
          epoch will simply restart from the beginning, which is safe.

        Returns
        -------
        int
            Number of micro-batches (forward passes) completed in current epoch.
            This counts individual DataLoader iterations, NOT optimizer steps.
            With ``accumulate_grad_batches=K``, there are K micro-batches per
            optimizer step.
            Returns 0 if trainer is not available, not resuming, or
            batch_progress is stale.
        """
        if self._trainer is None:
            return 0

        current_global_step = self._get_trainer_global_step()

        # Case 2: global_step hasn't changed → epoch boundary, no batches
        # processed with this sampler yet.
        if current_global_step == self._created_at_global_step:
            return 0

        # Case 3: sampler was created at global_step=0 (before checkpoint
        # load) and the step jumped due to checkpoint restoration.  The
        # batch_progress is from the checkpoint, not from this sampler.
        if self._created_at_global_step == 0 and current_global_step > 0:
            return 0

        try:
            batch_progress = self._trainer.fit_loop.epoch_loop.batch_progress
        except AttributeError:
            return 0
        else:
            # Additional check: if started==0, we haven't begun this epoch yet.
            if batch_progress.current.started == 0:
                return 0
            return batch_progress.current.processed

    def _samples_to_skip(self, epoch: int) -> int:
        """Return the number of samples to skip for resume logic.

        Only skips samples when resuming mid-epoch. After the first epoch
        completes, no more skipping is needed.

        Notes
        -----
        ``_get_batches_completed_in_epoch()`` returns the number of
        micro-batches (individual forward passes), not optimizer steps.
        Each micro-batch processes ``batch_size`` samples per rank, so
        the global samples processed per micro-batch is
        ``batch_size * world_size``.  The ``accumulate_grad_batches``
        factor must NOT be included here because the batch progress
        counter already counts every forward pass, not every optimizer
        step.
        """
        skip_batches = self._get_batches_completed_in_epoch()
        if skip_batches <= 0:
            return 0
        world_size, _ = get_world_size_and_rank(self._trainer)
        # Each micro-batch processes batch_size samples per rank.
        # skip_batches counts individual forward passes (micro-batches),
        # NOT optimizer steps, so do NOT multiply by accumulate_grad_batches.
        samples_per_microbatch = self._batch_size * max(1, world_size)
        samples_to_skip = skip_batches * samples_per_microbatch
        return min(samples_to_skip, self._num_samples)

    def _compute_samples_to_skip(self, epoch: int, all_indices: list[int]) -> list[int]:
        """Slice off already-processed samples when resuming mid-epoch.

        When resuming from a checkpoint, we need to skip the samples that were
        already seen. The number of samples to skip is computed from the
        trainer's batch progress::

            samples_to_skip = batches_completed x batch_size x world_size x accumulate_grad_batches

        Parameters
        ----------
        epoch : int
            Current epoch number (unused, kept for API compatibility).
        all_indices : list[int]
            Full shuffled index list for this epoch.

        Returns
        -------
        list[int]
            Remaining indices after skipping. Returns ``all_indices`` unchanged
            if not resuming or no batches have been processed.
        """
        samples_to_skip_count = self._samples_to_skip(epoch)
        if samples_to_skip_count == 0:
            return all_indices
        return all_indices[samples_to_skip_count:]

    def _partition_indices_for_multi_rank(
        self,
        remaining: list[int],
        world_size: int,
        rank: int,
    ) -> list[int]:
        """Divide indices across GPUs so each rank gets disjoint samples.

        In distributed training, we need each GPU (rank) to process different
        samples. This method partitions the global index list into equal chunks,
        one per rank.

        Partitioning strategy (interleaved, not contiguous)
        ---------------------------------------------------
        Given indices [0,1,2,3,4,5,6,7] with world_size=2 and batch_size=2:

        - Chunk size = batch_size x world_size = 4
        - Chunk 0: [0,1,2,3] → rank 0 gets [0,2], rank 1 gets [1,3]
        - Chunk 1: [4,5,6,7] → rank 0 gets [4,6], rank 1 gets [5,7]

        We use interleaved (not contiguous) assignment within each chunk. This
        ensures that when padding is added (drop_last=False), the padding samples
        are spread across all ranks rather than concentrated on later ranks.
        This prevents DDP hangs where some ranks finish early.

        Handling leftovers
        ------------------
        - ``drop_last=True``: Discard samples that don't fill a complete chunk.
        - ``drop_last=False``: Pad with wrapped indices so all ranks have equal
          work. Essential for validation/test to process every sample.

        Parameters
        ----------
        remaining : list[int]
            Global indices to partition (already shuffled and resume-skipped).
        world_size : int
            Number of distributed processes (GPUs).
        rank : int
            This process's rank (0-indexed).

        Returns
        -------
        list[int]
            Indices assigned to this rank.

        Raises
        ------
        RuntimeError
            If the computed indices don't match the expected count (indicates
            a bug in the chunking logic).
        """
        local_batch_size = self._batch_size
        # Chunk size is just batch_size * world_size (one batch per rank)
        chunk = local_batch_size * world_size

        if chunk <= 0:
            raise ValueError(
                f"Invalid chunk size: {chunk}. batch_size ({self._batch_size}) and world_size ({world_size}) "
                f"must be positive integers."
            )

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
        """Recompute shuffled indices for the current epoch.

        This is the main index computation method. It:

        1. Creates a deterministic random permutation using ``seed + epoch``
        2. Skips already-processed samples if resuming mid-epoch
        3. Partitions indices across ranks for distributed training

        The resulting indices are stored in ``self._indices`` and will be
        iterated over by the DataLoader.

        Notes
        -----
        Called automatically on first iteration (lazy init) and explicitly
        by ``set_epoch()`` when transitioning between epochs.
        """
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

        self._indices = self._partition_indices_for_multi_rank(
            remaining,
            world_size,
            rank,
        )

    def _ensure_indices_computed(self) -> None:
        """Lazily compute indices on first access.

        Index computation is deferred until iteration starts because
        ``torch.distributed`` may not be initialized when the sampler is
        created. By waiting until ``__iter__`` is called, we ensure accurate
        ``world_size`` and ``rank`` values from the distributed backend.
        """
        if self._indices is None:
            self._update_indices_for_epoch()

    def __iter__(self) -> Iterator[int]:
        """Iterate over dataset indices assigned to this rank.

        Yields
        ------
        int
            Dataset index for each sample this rank should process.

        Notes
        -----
        Indices are computed lazily on first call to ensure ``torch.distributed``
        is initialized. Subsequent calls within the same epoch reuse cached indices.
        Call ``set_epoch()`` between epochs to reshuffle.
        """
        self._ensure_indices_computed()
        return iter(self._indices)

    def __len__(self) -> int:
        """Return number of samples this rank will process.

        Returns
        -------
        int
            Number of indices this rank will iterate over.

        Notes
        -----
        Lightning calls this before ``__iter__`` for progress bar estimation
        (``estimated_stepping_batches``). We compute the expected length
        without fully materializing indices to avoid premature initialization.

        Length calculation:
        - Single GPU: returns full dataset size
        - Multi-GPU with ``drop_last=True``: drops incomplete chunks
        - Multi-GPU with ``drop_last=False``: pads to include all samples
        """
        if self._indices is None:
            world_size, _ = get_world_size_and_rank(self._trainer)
            epoch = self._current_epoch()
            remaining_samples = self._num_samples - self._samples_to_skip(epoch)

            if world_size <= 1:
                return remaining_samples

            # Compute expected length after sharding across ranks
            # Each rank sees dataset_size / world_size samples per epoch
            chunk = self._batch_size * world_size
            num_full_chunks = remaining_samples // chunk
            samples_per_rank = self._batch_size

            if self._drop_last:
                return num_full_chunks * samples_per_rank
            # With padding, all samples are included (rounded up to full chunk)
            total_padded = ((remaining_samples + chunk - 1) // chunk) * chunk
            return (total_padded // chunk) * samples_per_rank

        return len(self._indices)

    def set_epoch(self, epoch: int) -> None:
        """Advance to a new epoch and reshuffle indices.

        Must be called at the start of each epoch in distributed training to
        ensure all ranks use the same shuffled order. The new shuffle is
        deterministic: ``seed + epoch`` produces the same permutation across
        all ranks.

        Parameters
        ----------
        epoch : int
            Epoch number to set (0-indexed).

        Example
        -------
        >>> # In your training loop:
        >>> for epoch in range(num_epochs):
        ...     sampler.set_epoch(epoch)
        ...     for batch in dataloader:
        ...         ...  # train
        """
        self._epoch_override = int(epoch)
        self._update_indices_for_epoch()
