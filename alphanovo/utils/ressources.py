"""ressources.py.

Helpers for measuring model/tensor footprint, GPU usage, timing, and memory.

"""

import functools
import time
import tracemalloc
from collections.abc import Callable
from typing import Any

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


def compute_gpu_usage(timestamp_label: str | None = None, *, return_max: bool = False) -> float | tuple[float, float]:
    """Measure the memory in use on this process's GPU, in percent of the device's memory.

    The usage covers every process on the device, as ``nvidia-smi`` reports it. The maximum is the peak that
    torch allocated in this process. Only the current device is queried, so ranks of a distributed run do not
    create contexts on each other's GPUs. Without CUDA, both are 0.

    Parameters
    ----------
    timestamp_label : str, optional
        If given, log the measurement under this label.
    return_max : bool
        Also return the peak allocated by this process.

    Returns
    -------
    float or tuple[float, float]
        Memory in use, and with ``return_max`` the peak allocated by this process, in percent.
    """
    if torch.cuda.is_available():
        memory_free, memory_total = torch.cuda.mem_get_info()
        vram_usage = 100 * (1 - memory_free / memory_total)
        vram_max = 100 * torch.cuda.max_memory_allocated() / memory_total
    else:
        vram_usage = vram_max = 0.0

    if timestamp_label:
        logger.info(f"Timestamp: {timestamp_label} -- VRAM usage: {vram_usage} -- Max {vram_max}")

    if return_max:
        return vram_usage, vram_max
    return vram_usage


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
