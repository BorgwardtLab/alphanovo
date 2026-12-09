"""Inference settings for the GPU, Mac or CPU that a run lands on.

The default inference preset, ``hardware=auto``, leaves the batch size and precision as ``auto``, and so does the model
default for varlen attention under any preset. :func:`resolve_hardware` fills them in on the machine that runs the
job, so a SLURM task, a notebook and a laptop each get settings for their own device. Values set on the command line
replace ``auto`` before it is resolved and are kept.
"""

import math
import re
from dataclasses import dataclass

import torch
from lightning.pytorch.accelerators import CUDAAccelerator
from loguru import logger
from omegaconf import DictConfig, ListConfig, OmegaConf

from alphanovo.model.encoder import _FLASH_ATTN_AVAILABLE

AUTO = "auto"
"""Value of a hardware setting that :func:`resolve_hardware` fills in."""

AUTO_KEYS = ("loaders.val_batch_size", "model.varlen", "training.precision")
"""Settings that ``config/hardware/auto.yaml`` and the model default leave as ``auto``."""

SPECTRA_PER_GIB = 16
"""Inference batch per GiB of GPU memory at ``TUNED_BEAMS``, in steps of ``BATCH_STEP`` spectra.

It leaves most of the memory free at the heaviest batches, for heavier files.
"""

BATCH_STEP = 16

MAX_BATCH = 512
"""Largest GPU batch: beyond it, larger groups of similar precursor mass mix more peptide lengths into a batch,
whose beams all wait for its longest peptide.
"""

TUNED_BEAMS = 2
"""Beams per decode direction that the batch rule and ``MAC_SETTINGS`` were chosen for.

Memory per spectrum grows with the beams, but less than in proportion because the encoder does not, so
:func:`batch_for_beams` shrinks larger beam counts by the square root.
"""

CPU_SETTINGS = {"loaders.val_batch_size": 32, "model.varlen": False, "training.precision": "32-true"}
"""Half-precision autocast is much slower than float32 on the CPU, and flash-attn needs a CUDA GPU."""

MAC_SETTINGS = {"loaders.val_batch_size": 96, "model.varlen": False, "training.precision": "bf16-mixed"}
"""The batch fits the GPU memory limit of an 8 GB Mac at the heaviest batches, with room for more beams."""

AMPERE = (8, 0)
"""First compute capability with bfloat16 and flash-attn support."""


@dataclass(frozen=True)
class CudaDevice:
    """Name, memory in GiB and compute capability of a CUDA device."""

    name: str
    gib: float
    capability: tuple[int, int]


@dataclass(frozen=True)
class HardwareChoice:
    """Settings for the detected device; ``flash_attn_missing`` marks a GPU that would use varlen with flash-attn."""

    device: str
    settings: dict[str, int | bool | str]
    flash_attn_missing: bool = False


def runs_on(capability: tuple[int, int], arch_list: list[str]) -> bool:
    """Return whether a PyTorch build compiled for ``arch_list`` has kernels for a GPU of ``capability``.

    Machine code for ``sm_XY`` runs on capability X.Y and later minor versions of X, and PTX for ``compute_XY`` is
    compiled for any later capability. A build that lists no CUDA architectures, such as a ROCm build, is not judged.

    Parameters
    ----------
    capability : tuple[int, int]
        Major and minor compute capability of the GPU.
    arch_list : list[str]
        Architectures of the build, as ``torch.cuda.get_arch_list`` gives them.

    Returns
    -------
    bool
        False only if the build has CUDA kernels and none of them runs on the GPU.

    Examples
    --------
    >>> from alphanovo.runtime.hardware import runs_on
    >>> runs_on((8, 9), ["sm_80", "sm_86", "sm_90"])
    True
    >>> runs_on((6, 1), ["sm_75", "sm_80", "sm_90"])
    False
    """
    built = [match for arch in arch_list if (match := re.fullmatch(r"(sm|compute)_(\d+)(\d)[a-z]?", arch))]
    if not built:
        return True
    for match in built:
        kind, version = match.group(1), (int(match.group(2)), int(match.group(3)))
        if (kind == "sm" and version[0] == capability[0] and version[1] <= capability[1]) or (
            kind == "compute" and version <= capability
        ):
            return True
    return False


def cuda_settings(devices: list[CudaDevice], *, flash_attn: bool) -> dict[str, int | bool | str]:
    """Return settings for CUDA devices that all run the same batch.

    The batch follows the smallest memory, at ``TUNED_BEAMS``. Precision is bfloat16 from Ampere on and float16
    before, and varlen attention is on from Ampere on when flash-attn is installed.

    Parameters
    ----------
    devices : list[CudaDevice]
        The devices the run uses.
    flash_attn : bool
        Whether flash-attn can be imported.

    Returns
    -------
    dict[str, int | bool | str]
        A value for every key of ``AUTO_KEYS``.

    Examples
    --------
    >>> from alphanovo.runtime.hardware import CudaDevice, cuda_settings
    >>> cuda_settings([CudaDevice("Tesla T4", 14.6, (7, 5))], flash_attn=True)
    {'loaders.val_batch_size': 224, 'model.varlen': False, 'training.precision': '16-mixed'}
    """
    gib = min(device.gib for device in devices)
    ampere = min(device.capability for device in devices) >= AMPERE
    batch = int(gib * SPECTRA_PER_GIB) // BATCH_STEP * BATCH_STEP
    return {
        "loaders.val_batch_size": min(MAX_BATCH, max(BATCH_STEP, batch)),
        "model.varlen": flash_attn and ampere,
        "training.precision": "bf16-mixed" if ampere else "16-mixed",
    }


def batch_for_beams(batch: int, n_beams: int) -> int:
    """Shrink a batch chosen for ``TUNED_BEAMS`` to the square root of the ratio for more beams per direction.

    Parameters
    ----------
    batch : int
        Batch size at ``TUNED_BEAMS``.
    n_beams : int
        Beams per decode direction of the run.

    Returns
    -------
    int
        ``batch`` for ``TUNED_BEAMS`` or fewer, otherwise the shrunk batch in steps of ``BATCH_STEP``.

    Examples
    --------
    >>> from alphanovo.runtime.hardware import batch_for_beams
    >>> batch_for_beams(512, 2), batch_for_beams(512, 10), batch_for_beams(32, 10)
    (512, 224, 16)
    """
    if n_beams <= TUNED_BEAMS:
        return batch
    return max(BATCH_STEP, int(batch * math.sqrt(TUNED_BEAMS / n_beams)) // BATCH_STEP * BATCH_STEP)


def cuda_device_indices(devices: object) -> list[int]:
    """Return the CUDA devices that Lightning uses for a ``compute.devices`` value.

    Parameters
    ----------
    devices : object
        Configured ``compute.devices``: ``auto``, a count, a comma-separated string or GPU indices.

    Returns
    -------
    list[int]
        Indices of the CUDA devices in use, empty if the value requests no GPU.
    """
    requested = list(devices) if isinstance(devices, ListConfig) else devices
    if requested == AUTO:
        requested = CUDAAccelerator.auto_device_count()
    return CUDAAccelerator.parse_devices(requested) or []  # type: ignore[arg-type]


def detect_hardware(accelerator: str, devices: object) -> HardwareChoice:
    """Return settings for the devices that Lightning runs on.

    Parameters
    ----------
    accelerator : str
        Configured ``compute.accelerator``.
    devices : object
        Configured ``compute.devices``: ``auto``, a count, or GPU indices.

    Returns
    -------
    HardwareChoice
        Settings for the CUDA devices in use, the Apple GPU or the CPU.

    Raises
    ------
    RuntimeError
        If a CUDA device in use has no kernels in this PyTorch build, such as a Pascal card under a CUDA 12.8 build.
    """
    indices = cuda_device_indices(devices) if accelerator in {AUTO, "gpu", "cuda"} and torch.cuda.is_available() else []
    if indices:
        properties = [torch.cuda.get_device_properties(i) for i in indices]
        used = [CudaDevice(p.name, p.total_memory / 2**30, (p.major, p.minor)) for p in properties]
        for device in used:
            if not runs_on(device.capability, torch.cuda.get_arch_list()):
                raise RuntimeError(
                    f"PyTorch {torch.__version__} has no kernels for {device.name} (compute capability "
                    f"{device.capability[0]}.{device.capability[1]}). Install a PyTorch build that supports it, or "
                    "pass compute.accelerator=cpu."
                )
        description = ", ".join(f"{d.name} ({d.gib:.0f} GiB, sm_{d.capability[0]}{d.capability[1]})" for d in used)
        settings = cuda_settings(used, flash_attn=_FLASH_ATTN_AVAILABLE)
        flash_attn_missing = not _FLASH_ATTN_AVAILABLE and min(d.capability for d in used) >= AMPERE
        return HardwareChoice(description, settings, flash_attn_missing=flash_attn_missing)
    if accelerator in {AUTO, "gpu", "mps"} and torch.backends.mps.is_available():
        return HardwareChoice("Apple GPU (MPS)", MAC_SETTINGS)
    return HardwareChoice("CPU", CPU_SETTINGS)


def resolve_hardware(config: DictConfig) -> None:
    """Fill in the hardware settings that are still ``auto`` for the devices this process runs on.

    An automatic batch shrinks for more beams than ``TUNED_BEAMS``. Settings given on the command line are kept, and
    nothing is detected when no setting is ``auto``, so a second call changes nothing.

    Parameters
    ----------
    config : DictConfig
        Composed AlphaNovo configuration, updated in place.

    Raises
    ------
    RuntimeError
        If a setting is ``auto`` and a CUDA device in use has no kernels in this PyTorch build.
    """
    pending = [key for key in AUTO_KEYS if OmegaConf.select(config, key) == AUTO]
    if not pending:
        return
    choice = detect_hardware(str(config.compute.accelerator), config.compute.devices)
    settings = {key: choice.settings[key] for key in pending}
    if "loaders.val_batch_size" in settings:
        batch = int(settings["loaders.val_batch_size"])
        settings["loaders.val_batch_size"] = batch_for_beams(batch, config.model.n_beams)
    for key, value in settings.items():
        OmegaConf.update(config, key, value)
    if "model.varlen" in pending and choice.flash_attn_missing:
        logger.warning("flash-attn is not installed, so varlen attention is off: `uv sync --extra flash` adds it.")
    logger.info(f"Hardware settings for {choice.device}: " + ", ".join(f"{k}={v}" for k, v in settings.items()))
