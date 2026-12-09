"""Inference settings for the GPU, Mac or CPU that a run lands on.

The default inference preset, ``hardware=auto``, leaves the batch size and precision as ``auto``, and so does the model
default for varlen attention under any preset. :func:`resolve_hardware` fills them in on the machine that runs the
job, so a SLURM task, a notebook and a laptop each get settings for their own device. Values set on the command line
or by a named preset replace ``auto`` before it is resolved and are kept.
"""

import re
from dataclasses import dataclass

import torch
from lightning.pytorch.accelerators import CUDAAccelerator
from loguru import logger
from omegaconf import DictConfig, ListConfig, OmegaConf
from pyprojroot import here

from alphanovo.model.encoder import _FLASH_ATTN_AVAILABLE

AUTO = "auto"
"""Value of a hardware setting that :func:`resolve_hardware` fills in."""

AUTO_KEYS = ("loaders.val_batch_size", "model.varlen", "training.precision")
"""Settings that ``config/hardware/auto.yaml`` and the model default leave as ``auto``."""

SPECTRA_PER_GIB = 8
"""Inference batch per GiB of GPU memory on cards without a tuned preset, in steps of ``BATCH_STEP`` spectra.

It leaves most of the memory free at the heaviest batches of the default decoding, for heavier files.
"""

BATCH_STEP = 16

MAX_DERIVED_BATCH = 256
"""Largest derived batch: beyond it, larger groups of similar precursor mass mix more peptide lengths into a batch,
whose beams all wait for its longest peptide.
"""

CPU_SETTINGS = {"loaders.val_batch_size": 32, "model.varlen": False, "training.precision": "32-true"}
"""Half-precision autocast is much slower than float32 on the CPU, and flash-attn needs a CUDA GPU."""

AMPERE = (8, 0)
"""First compute capability with bfloat16 and flash-attn support."""


@dataclass(frozen=True)
class KnownCard:
    """A GPU with a tuned preset: its device name matches ``pattern`` and it has at least ``min_gib`` of memory.

    The memory bound keeps a card with less memory than the preset was tuned on, such as a MIG slice, from matching.
    """

    pattern: str
    min_gib: float
    preset: str


KNOWN_CARDS = (
    KnownCard(r"\bMIG 1g\.", 0, "mig_1g"),
    KnownCard(r"\bMIG 2g\.", 0, "mig_2g"),
    KnownCard(r"\bH200\b", 130, "h200"),
    KnownCard(r"\bB200\b", 170, "b200"),
    KnownCard(r"\bH100\b", 75, "h100"),
    KnownCard(r"\bA100\b", 38, "a100"),
    KnownCard(r"\bL40S\b", 42, "l40s"),
    KnownCard(r"\bQuadro RTX 5000\b", 14, "rtx5000"),
    KnownCard(r"\bRTX PRO 6000\b", 90, "rtx_pro_6000"),
)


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
    settings: dict[str, object]
    flash_attn_missing: bool = False


def preset_settings(preset: str) -> dict[str, object]:
    """Return the settings of a hardware preset as dotted keys.

    Parameters
    ----------
    preset : str
        Name of a file in ``config/hardware/``, without the extension.

    Returns
    -------
    dict[str, object]
        Values keyed like ``loaders.val_batch_size``.
    """
    groups = OmegaConf.load(here("config/hardware") / f"{preset}.yaml")
    return {f"{group}.{key}": value for group, values in groups.items() for key, value in values.items()}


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


def cuda_settings(devices: list[CudaDevice], *, flash_attn: bool) -> dict[str, object]:
    """Return settings for CUDA devices that all run the same batch.

    A known card gets its tuned preset. Other cards, and nodes with mixed cards, get a batch from the smallest
    memory. Both use bfloat16 from Ampere on (float16 before) and varlen attention from Ampere on when flash-attn is
    installed, unless the preset sets them.

    Parameters
    ----------
    devices : list[CudaDevice]
        The devices the run uses.
    flash_attn : bool
        Whether flash-attn can be imported.

    Returns
    -------
    dict[str, object]
        A value for every key of ``AUTO_KEYS``.
    """
    gib = min(device.gib for device in devices)
    ampere = min(device.capability for device in devices) >= AMPERE
    batch = int(gib * SPECTRA_PER_GIB) // BATCH_STEP * BATCH_STEP
    derived: dict[str, object] = {
        "loaders.val_batch_size": min(MAX_DERIVED_BATCH, max(BATCH_STEP, batch)),
        "model.varlen": flash_attn and ampere,
        "training.precision": "bf16-mixed" if ampere else "16-mixed",
    }
    for card in KNOWN_CARDS:
        if gib >= card.min_gib and all(re.search(card.pattern, device.name) for device in devices):
            return derived | preset_settings(card.preset)
    return derived


def cuda_device_indices(devices: object) -> list[int]:
    """Return the CUDA devices that Lightning uses for a ``compute.devices`` value, none if it requests no GPU."""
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
        flash_attn_missing = not _FLASH_ATTN_AVAILABLE and bool(cuda_settings(used, flash_attn=True)["model.varlen"])
        return HardwareChoice(description, settings, flash_attn_missing=flash_attn_missing)
    if accelerator in {AUTO, "gpu", "mps"} and torch.backends.mps.is_available():
        return HardwareChoice("Apple GPU (MPS)", {"training.precision": "bf16-mixed"} | preset_settings("mac"))
    return HardwareChoice("CPU", CPU_SETTINGS)


def resolve_hardware(config: DictConfig) -> None:
    """Fill in the hardware settings that are still ``auto`` for the devices this process runs on.

    Settings given on the command line or by a named preset are kept, and a second call changes nothing.

    Parameters
    ----------
    config : DictConfig
        Composed AlphaNovo configuration, updated in place.

    Raises
    ------
    RuntimeError
        If a CUDA device in use has no kernels in this PyTorch build.
    """
    choice = detect_hardware(str(config.compute.accelerator), config.compute.devices)
    pending = [key for key in AUTO_KEYS if OmegaConf.select(config, key) == AUTO]
    if not pending:
        return
    for key in pending:
        OmegaConf.update(config, key, choice.settings[key])
    if "model.varlen" in pending and choice.flash_attn_missing:
        logger.warning("flash-attn is not installed, so varlen attention is off: `uv sync --extra flash` adds it.")
    logger.info(f"Hardware settings for {choice.device}: " + ", ".join(f"{k}={choice.settings[k]}" for k in pending))
