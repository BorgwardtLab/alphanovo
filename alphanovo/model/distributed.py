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


def get_world_size_and_rank(
    *,
    num_devices: int = 1,
    num_nodes: int = 1,
) -> tuple[int, int]:
    """Get world_size and rank for distributed training.

    This function provides a reliable way to get distributed training information
    that works both before and after DDP initialization.

    Priority order:
    1. torch.distributed (most reliable when initialized)
    2. SLURM environment variables (available before DDP init in SLURM jobs)

    When neither ``torch.distributed`` nor SLURM variables are available, this
    function raises because world size cannot be reliably inferred at runtime.

    Parameters
    ----------
    num_devices : int, optional
        Number of devices per node used to decode SLURM spawn topology.
        Defaults to 1.
    num_nodes : int, optional
        Number of nodes configured for the run. Defaults to 1.

    Returns
    -------
    tuple[int, int]
        (world_size, rank) tuple.

    Raises
    ------
    RuntimeError
        If world size cannot be inferred from distributed runtime state or
        SLURM environment variables.

    Notes
    -----
    Why not use Lightning's built-in methods?

    - ``trainer.world_size`` delegates to ``strategy.world_size``, which in DDP
      calls ``torch.distributed.get_world_size()``. Before the process group is
      initialized (i.e., before ``trainer.fit()`` setup completes), this returns
      1 regardless of the actual distributed configuration.

    - SLURM environment variables (``SLURM_NTASKS``, ``SLURM_PROCID``) are set
      by the scheduler before the Python process starts, making them the most
      reliable source for distributed info before ``torch.distributed`` init.

    SLURM handling details:

    - In SLURM "task-per-process" launches, ``SLURM_NTASKS``/``SLURM_PROCID``
      are already global process topology.

    - In SLURM "task-per-node + spawned local workers" launches, local workers
      expose ``LOCAL_RANK`` (or ``SLURM_LOCALID``). When available and
      ``num_devices > 1``, this function derives global rank as:
      ``SLURM_PROCID * num_devices + LOCAL_RANK`` and world size as
      ``SLURM_NTASKS * num_devices``.

    Example
    -------
    >>> from alphanovo.model.distributed import get_world_size_and_rank
    >>> resolved = None
    >>> try:
    ...     resolved = get_world_size_and_rank(num_devices=1, num_nodes=1)
    ... except RuntimeError:
    ...     resolved = (1, 0)
    >>> isinstance(resolved, tuple)
    True
    """
    if dist.is_initialized():
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        logger.debug("Using torch.distributed: world_size={}, rank={}", world_size, rank)
        return world_size, rank

    num_devices_i = max(1, int(num_devices))
    num_nodes_i = max(1, int(num_nodes))

    # SLURM environment variables are set before process starts
    slurm_ntasks = os.environ.get("SLURM_NTASKS")
    if slurm_ntasks is not None:
        slurm_ntasks_i = max(1, int(slurm_ntasks))
        slurm_procid = os.environ.get("SLURM_PROCID", "0")
        slurm_procid_i = int(slurm_procid)
        local_rank_env = os.environ.get("LOCAL_RANK") or os.environ.get("SLURM_LOCALID")

        # SLURM task-per-node with spawned local workers.
        if local_rank_env is not None and num_devices_i > 1:
            local_rank_i = int(local_rank_env)
            world_size = max(1, slurm_ntasks_i * num_devices_i)
            rank = slurm_procid_i * num_devices_i + local_rank_i
            logger.debug(
                "Using SLURM spawn topology: SLURM_NTASKS={}, SLURM_PROCID={}, LOCAL_RANK={}, "
                "num_devices={}, world_size={}, rank={}",
                slurm_ntasks,
                slurm_procid,
                local_rank_env,
                num_devices_i,
                world_size,
                rank,
            )
            return world_size, rank

        if slurm_ntasks_i > 1:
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

        if local_rank_env is not None:
            local_rank_i = int(local_rank_env)
            world_size = num_devices_i
            rank = local_rank_i
            logger.debug(
                "Using SLURM single-task local rank: SLURM_NTASKS=1, LOCAL_RANK={}, "
                "num_devices={}, world_size={}, rank={}",
                local_rank_env,
                num_devices_i,
                world_size,
                rank,
            )
            return world_size, rank

        if num_devices_i == 1 and num_nodes_i == 1:
            return 1, slurm_procid_i

        raise RuntimeError(
            "Cannot infer distributed world size for SLURM_NTASKS=1 without LOCAL_RANK/SLURM_LOCALID. "
            "Initialize torch.distributed before requesting runtime world size, or provide SLURM local rank."
        )

    raise RuntimeError(
        "Cannot infer distributed world size outside torch.distributed or SLURM. "
        "Use configured topology for planning and query runtime world size after distributed initialization."
    )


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
        If the log level is not one of 'debug', 'info', 'warning', 'error', 'critical'.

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
