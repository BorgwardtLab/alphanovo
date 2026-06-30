"""ressources.py.

Helpers for measuring model/tensor footprint, GPU usage, timing, and memory.

"""

import functools
import time
import tracemalloc
from collections.abc import Callable
from typing import Any

import GPUtil
import torch
from loguru import logger


def compute_model_footprint(model: torch.nn.Module) -> float:
    mem_params = sum([param.nelement() * param.element_size() for param in model.parameters()])
    mem_bufs = sum([buf.nelement() * buf.element_size() for buf in model.buffers()])
    mem = mem_params + mem_bufs
    return mem * 1e-9


def compute_tensor_footprint(tensor: torch.Tensor) -> float:
    """Calculates the size of a PyTorch tensor in gigabytes (GB).

    Args:
        tensor (torch.Tensor): The tensor whose size to calculate.

    Returns
    -------
        float: The size of the tensor in GB.
    """
    num_elements = tensor.numel()  # Number of elements in the tensor
    element_size_bytes = tensor.element_size()  # Size of each element in bytes
    tensor_size_bytes = num_elements * element_size_bytes
    return tensor_size_bytes * 1e-9


def compute_gpu_usage(
    timestamp_label: str | None = None, *, return_max: bool = False
) -> float | tuple[float, float] | None:
    gpus = GPUtil.getGPUs()
    total, _free = torch.cuda.mem_get_info()
    if gpus and torch.cuda.device_count() == 1:
        vram_usage = gpus[0].memoryUtil * 100  # assuming single GPU
        vram_max = (torch.cuda.max_memory_allocated() / total) * 100
    elif gpus and torch.cuda.device_count() > 1:  # still needs testing
        vram_usage = sum([gpu.memoryUtil for gpu in gpus]) / torch.cuda.device_count()
        vram_max = (torch.cuda.max_memory_allocated() / total) * 100
    else:
        vram_usage = 0

    if timestamp_label:
        logger.info(f"Timestamp: {timestamp_label} -- VRAM usage: {vram_usage} -- Max {vram_max}")

    if return_max:
        return vram_usage, vram_max
    return vram_usage  # TODO: stick to one method signature, e.g. by adding ,-1


def timeit(func: Callable) -> Callable:
    """Timeit decorator.

    Args:
        func (Callable): function to time

    Returns
    -------
        Callable: function used to time
    """

    @functools.wraps(func)
    def time_closure(*args, **kwargs) -> Any:
        """time_wrapper's doc string."""
        start = time.perf_counter()
        result = func(*args, **kwargs)
        time_elapsed = time.perf_counter() - start
        logger.info(f"Function: {func.__name__}, Time: {time_elapsed} seconds")
        return result

    return time_closure


def measure_memory(func: Callable) -> Callable:  # TODO: (types) fix this function signature
    """Decorator used to measure memory footprint
    Partly from: https://gist.github.com/davidbegin/d24e25847a952441b62583d973b6c62e.

    Args:
        func (Callable): function to measure memory footprint of.
    """

    @functools.wraps(func)
    def memory_closure(*args, **kwargs) -> Any:
        tracemalloc.start()

        result = func(*args, **kwargs)

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        logger.info(f"Function: {func.__name__}, Current memory usage: {current / 10**6}MB, Peak: {peak / 10**6}MB")
        return result

    return memory_closure
