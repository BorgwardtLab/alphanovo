"""Utilities for distributed training."""

import functools
import os
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from loguru import logger


def get_rank() -> int:
    """Get process rank that also works before DDP initialization.

    Returns
    -------
    int
        Global rank for the current process.
    """
    if dist.is_initialized():
        return dist.get_rank()

    for env_var in ("SLURM_PROCID", "RANK", "LOCAL_RANK", "SLURM_LOCALID"):
        env_value = os.environ.get(env_var)
        if env_value is not None:
            return int(env_value)

    return 0


def gather_all_predictions(predictions: list[Any]) -> list[Any]:
    """Gather predictions from all DDP ranks onto rank 0.

    After ``trainer.predict()`` each rank holds only its own data shard's
    predictions. This function collects predictions from every rank onto
    rank 0 so it can perform post-processing. Non-rank-0 processes receive
    an empty list.

    Parameters
    ----------
    predictions : list[Any]
        Local predictions from this rank's shard.

    Returns
    -------
    list[Any]
        On rank 0, the combined predictions from all ranks.
        On other ranks, an empty list.
        Returns the input unchanged when no distributed backend is active.
    """
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return predictions

    if dist.get_rank() == 0:
        gathered: list[list[Any] | None] = [None] * dist.get_world_size()
        dist.gather_object(predictions, gathered, dst=0)
        return [p for rank_preds in gathered if rank_preds is not None for p in rank_preds]
    dist.gather_object(predictions, dst=0)
    return []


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
    rank = get_rank()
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
    initialized. Our implementation uses ``get_rank()`` which also checks
    scheduler-provided environment variables before initialization.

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
    Only printed on rank 0
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        rank = get_rank()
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
        On rank 0, if the log level is not one of 'debug', 'info', 'warning',
        'error', 'critical'. The level is only validated on rank 0.

    Example
    -------
    >>> log_rank_zero('info', 'Training started with {} GPUs', 4)
    """
    rank = get_rank()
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
