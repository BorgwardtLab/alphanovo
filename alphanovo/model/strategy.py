"""Strategy selection and gradient reduction hooks for distributed training."""

import torch
import torch.distributed as dist
from lightning.pytorch.strategies import DDPStrategy
from loguru import logger
from omegaconf import DictConfig


def allreduce_sum_hook(process_group: dist.ProcessGroup, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    """Sum gradients across all workers without averaging.

    This hook performs an all-reduce operation that sums gradients across all
    workers, unlike the default DDP behavior which averages them. This is useful
    when you want gradient behavior similar to gradient accumulation across GPUs.

    Note: When using this hook, you may need to adjust your learning rate or
    gradient clipping values since the gradient magnitudes will scale with
    the number of GPUs.

    Parameters
    ----------
    process_group : dist.ProcessGroup
        The process group to use for distributed communication.
    bucket : dist.GradBucket
        The gradient bucket containing tensors to be reduced.

    Returns
    -------
    torch.futures.Future[torch.Tensor]
        A future that will contain the summed gradient tensor.

    See Also
    --------
    torch.distributed.algorithms.ddp_comm_hooks.default_hooks.allreduce_hook
        The default averaging hook that this is based on.
    """
    group_to_use = process_group if process_group is not None else dist.group.WORLD
    # Perform all-reduce (sum) without dividing by world size
    return (
        dist.all_reduce(bucket.buffer(), group=group_to_use, async_op=True)
        .get_future()
        .then(lambda fut: fut.value()[0])
    )


def get_strategy(config: DictConfig) -> str | DDPStrategy:
    """Get the strategy for the Trainer.

    The DDP strategy works best when multiple GPUs are used. It can work
    for CPU-only, but definitely fails using MPS (the Apple Silicon chip)
    due to Gloo.

    Parameters
    ----------
    config : DictConfig
        The configuration object containing compute and training settings.

    Returns
    -------
    Union[str, DDPStrategy]
        The strategy parameter for the Trainer.

    """
    if config.compute.accelerator in ("cpu", "mps") or config.compute.devices == 1:
        return "auto"
    if torch.cuda.device_count() > 1:
        if config.training.gradient_reduction not in ("sum", "average"):
            raise ValueError(
                f"Invalid gradient_reduction: {config.training.gradient_reduction!r}. Must be 'sum' or 'average'."
            )
        if config.training.gradient_reduction == "sum":
            logger.info("Using gradient SUMMING across GPUs (ddp_comm_hook=allreduce_sum_hook)")
            return DDPStrategy(ddp_comm_hook=allreduce_sum_hook)
        logger.info("Using gradient averaging across GPUs (default DDP behavior)")
        return "ddp"
    return "auto"
