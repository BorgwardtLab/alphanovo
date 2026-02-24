"""Utilities for distributed training."""

import functools
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from loguru import logger

if TYPE_CHECKING:
    import lightning.pytorch as pl


def get_world_size_and_rank(trainer: "pl.Trainer | None" = None) -> tuple[int, int]:
    """Get world_size and rank for distributed training.

    This function provides a reliable way to get distributed training information
    that works both before and after DDP initialization.

    Priority order:
    1. torch.distributed (most reliable when initialized)
    2. SLURM environment variables (available before DDP init in SLURM jobs)
    3. Trainer configuration (if provided, for non-SLURM environments)
    4. Single-process fallback (world_size=1, rank=0)

    Parameters
    ----------
    trainer : pl.Trainer, optional
        Lightning trainer instance. If provided and running in a non-SLURM
        environment, uses trainer.num_devices * trainer.num_nodes as fallback.

    Returns
    -------
    tuple[int, int]
        (world_size, rank) tuple.

    Notes
    -----
    Why not use Lightning's built-in methods?

    - ``trainer.world_size`` delegates to ``strategy.world_size``, which in DDP
      calls ``torch.distributed.get_world_size()``. Before the process group is
      initialized (i.e., before ``trainer.fit()`` setup completes), this returns
      1 regardless of the actual distributed configuration.

    - ``trainer.global_rank`` similarly returns 0 before DDP initialization,
      making it unreliable for samplers/datasets that need rank information
      during ``__init__`` or before training starts.

    - ``trainer.num_devices`` only reflects devices configured for *this process*,
      not the total across SLURM tasks. In a SLURM job with 2 tasks x 2 GPUs
      each, ``num_devices=2`` but actual ``world_size=4``.

    - SLURM environment variables (``SLURM_NTASKS``, ``SLURM_PROCID``) are set
      by the scheduler before the Python process starts, making them the most
      reliable source for distributed info before ``torch.distributed`` init.

    SLURM handling details:

    - ``SLURM_NTASKS``/``SLURM_PROCID`` already describe process-level parallelism
      when SLURM launches one task per process (common for DDP). Multiplying by
      ``trainer.num_devices`` is incorrect in that setup and can lead to
      inconsistent sharding across ranks and eventual collective hangs.

    - In the "single SLURM task + Lightning spawns per device" setup,
      ``SLURM_NTASKS`` is 1 while the effective world size is the number of
      spawned processes. In that case, use trainer config and a local-rank
      env var as best-effort before ``torch.distributed`` init.

    Example
    -------
    >>> from alphanovo.model.distributed import get_world_size_and_rank
    >>> world_size, rank = get_world_size_and_rank()
    >>> world_size >= 1
    True
    >>> rank >= 0
    True
    """
    if dist.is_initialized():
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        logger.debug("Using torch.distributed: world_size={}, rank={}", world_size, rank)
        return world_size, rank

    # SLURM environment variables are set before process starts
    slurm_ntasks = os.environ.get("SLURM_NTASKS")
    if slurm_ntasks is not None:
        slurm_ntasks_i = int(slurm_ntasks)
        slurm_procid = os.environ.get("SLURM_PROCID", "0")
        slurm_procid_i = int(slurm_procid)

        if trainer is not None and slurm_ntasks_i == 1:
            world_size = max(1, trainer.num_devices * trainer.num_nodes)
            local_rank_env = os.environ.get("LOCAL_RANK") or os.environ.get("SLURM_LOCALID")
            rank = int(local_rank_env) if local_rank_env is not None else 0
        else:
            world_size = max(1, slurm_ntasks_i)
            rank = slurm_procid_i
        logger.debug(
            "Using SLURM env vars: SLURM_NTASKS={}, SLURM_PROCID={}, world_size={}, rank={}",
            slurm_ntasks,
            slurm_procid,
            world_size,
            rank,
        )
        return world_size, rank

    # Fallback for non-SLURM environments (e.g., local multi-GPU)
    if trainer is not None:
        world_size = trainer.num_devices * trainer.num_nodes
        rank = trainer.global_rank
        logger.debug(
            "Using trainer config: num_devices={}, num_nodes={}, world_size={}, rank={}",
            trainer.num_devices,
            trainer.num_nodes,
            world_size,
            rank,
        )
        return max(1, world_size), rank

    # Single-process fallback
    logger.debug("Single-process fallback: world_size=1, rank=0")
    return 1, 0


def teardown_distributed() -> int:
    """Capture the current rank and destroy the distributed process group.

    This must be called **after** all distributed collective operations
    (e.g., ``trainer.predict``) have finished. It records the rank *before*
    tearing down the process group so that callers can gate post-processing
    on rank 0.

    Returns
    -------
    int
        The rank of this process (0 for rank-0, >0 for workers).
        Always returns 0 when no distributed backend is active.
    """
    _, rank = get_world_size_and_rank()
    if dist.is_initialized():
        dist.destroy_process_group()
    return rank


def all_gather_variable_tensor(
    tensor: torch.Tensor, world_size: int, device: torch.device
) -> tuple[torch.Tensor, list[int]]:
    """
    Gather a tensor that might have different sizes across ranks.

    Returns a single concatenated tensor of shape (total_size,) and a list of
    sizes from each rank.

    Parameters
    ----------
    tensor : torch.Tensor
        Local tensor to gather.
    world_size : int
        Number of processes.
    device : torch.device
        Device where the tensor is.

    Returns
    -------
    torch.Tensor
        Concatenated tensor containing data from all ranks.
    list[int]
        List of sizes from each rank.
    """
    if world_size <= 1:
        return tensor.flatten(), [tensor.numel()]

    # 1. Gather sizes (fixed-size tensor across ranks)
    local_size = torch.tensor([tensor.numel()], device=device, dtype=torch.long)
    size_list = [torch.zeros(1, device=device, dtype=torch.long) for _ in range(world_size)]
    dist.all_gather(size_list, local_size)
    sizes = [int(s.item()) for s in size_list]

    # 2. Gather data with padding to a common max size.
    #
    # torch.distributed.all_gather requires the *same* input tensor shape on all ranks.
    # If some ranks have fewer elements (or even zero), calling all_gather directly can
    # deadlock or time out. We therefore pad to max_size and trim after gathering.
    local_tensor = tensor.flatten().to(device)
    max_size = max(sizes) if sizes else 0
    # NCCL can be finicky with empty tensors; ensure at least 1 element participates.
    padded_size = max(1, max_size)

    if local_tensor.numel() < padded_size:
        pad = torch.zeros(padded_size - local_tensor.numel(), device=device, dtype=local_tensor.dtype)
        local_tensor = torch.cat([local_tensor, pad], dim=0)
    elif local_tensor.numel() > padded_size:
        # Should not happen (padded_size is derived from gathered sizes), but keep it safe.
        logger.warning(
            "Local tensor size ({}) is greater than padded size ({}), trimming to {} elements",
            local_tensor.numel(),
            padded_size,
            padded_size,
        )
        local_tensor = local_tensor[:padded_size]

    gathered_padded = [torch.empty(padded_size, device=device, dtype=local_tensor.dtype) for _ in range(world_size)]
    dist.all_gather(gathered_padded, local_tensor)

    gathered = [t[:size] for t, size in zip(gathered_padded, sizes, strict=False)]
    return torch.cat(gathered, dim=0), sizes


def rank_zero_only(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator that executes a function only on rank 0.

    This is useful for logging, printing, or any operation that should
    only happen once in a distributed setting.

    Why not use Lightning's ``rank_zero_only``?
    -------------------------------------------
    Lightning's ``lightning.pytorch.utilities.rank_zero_only`` relies on
    ``torch.distributed.get_rank()`` which requires the process group to be
    initialized. Our implementation uses ``get_world_size_and_rank()`` which
    works before DDP initialization via SLURM environment variables, making
    it suitable for logging during setup phases before ``trainer.fit()`` starts.

    Parameters
    ----------
    fn : Callable
        The function to wrap.

    Returns
    -------
    Callable
        Wrapped function that only executes on rank 0.

    Example
    -------
    >>> @rank_zero_only
    ... def log_message(msg):
    ...     print(msg)
    >>> log_message('Only printed on rank 0')
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        _, rank = get_world_size_and_rank()
        if rank == 0:
            return fn(*args, **kwargs)
        return None

    return wrapper


def log_rank_zero(level: str, message: str, *args: Any, **kwargs: Any) -> None:
    """Log a message only on rank 0.

    This is a convenience function for logging in distributed settings
    without needing to check rank manually.

    Why not use Lightning's ``rank_zero_info``/``rank_zero_warn``?
    --------------------------------------------------------------
    Similar to ``rank_zero_only``, Lightning's logging utilities require
    ``torch.distributed`` to be initialized. Our implementation works during
    setup phases before DDP initialization via SLURM environment variables.

    Parameters
    ----------
    level : str
        The log level ('debug', 'info', 'warning', 'error', 'critical').
    message : str
        The message to log (supports loguru formatting).
    *args : Any
        Positional arguments passed to loguru.
    **kwargs : Any
        Keyword arguments passed to loguru.

    Raises
    ------
    ValueError
        If the log level is not one of 'debug', 'info', 'warning', 'error', 'critical'.

    Example
    -------
    >>> log_rank_zero('info', 'Training started with {} GPUs', 4)
    """
    _, rank = get_world_size_and_rank()
    if rank == 0:
        level_funcs = {
            "debug": logger.debug,
            "info": logger.info,
            "warning": logger.warning,
            "error": logger.error,
            "critical": logger.critical,
        }
        if level not in level_funcs:
            raise ValueError(f"Unknown log level: {level}. Must be one of {list(level_funcs.keys())}")
        level_funcs[level](message, *args, **kwargs)
