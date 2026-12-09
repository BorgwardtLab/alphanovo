"""Inference settings for the GPU, Mac or CPU that a run lands on.

The default inference preset, ``hardware=auto``, leaves the batch size and precision as ``auto``, and so does the model
default for varlen attention under any preset. :func:`resolve_hardware` fills them in on the machine that runs the
job, so a SLURM task, a notebook and a laptop each get settings for their own device. Values set on the command line
or by a named preset replace ``auto`` before it is resolved and are kept.
"""

import re
from dataclasses import dataclass

import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.model.encoder import _FLASH_ATTN_AVAILABLE

AUTO = "auto"
"""Value of a hardware setting that :func:`resolve_hardware` fills in."""

AUTO_KEYS = ("loaders.val_batch_size", "model.varlen", "training.precision")
"""Settings that ``config/hardware/auto.yaml`` and the model default leave as ``auto``."""

SPECTRA_PER_GIB = 8
"""Inference batch per GiB of GPU memory on cards without a tuned preset, in steps of ``BATCH_STEP`` spectra.

The heaviest batches of the default decoding then allocate about a third of the memory, leaving room for heavier
files.
"""

BATCH_STEP = 16

MAX_DERIVED_BATCH = 256
"""Largest derived batch: beyond it, larger groups of similar precursor mass mix more peptide lengths into a batch,
and throughput falls even on cards with memory to spare.
"""

CPU_SETTINGS = {"loaders.val_batch_size": 32, "model.varlen": False, "training.precision": "32-true"}
"""Half-precision autocast is much slower than float32 on the CPU, and flash-attn needs a CUDA GPU."""

AMPERE = (8, 0)
"""First compute capability with bfloat16 and flash-attn support."""


@dataclass(frozen=True)
class KnownCard:
    """A GPU with a tuned preset: its device name matches ``pattern`` and it has at least ``min_gib`` of memory.

    The memory bound keeps a MIG slice, which reports the name of its whole card, on the derived settings.
    """

    pattern: str
    min_gib: float
    preset: str


KNOWN_CARDS = (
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
    """Name, memory in GiB and compute capability of a visible CUDA device."""

    name: str
    gib: float
    capability: tuple[int, int]


@dataclass(frozen=True)
class HardwareChoice:
    """Settings for the detected device.

    ``accelerator`` replaces ``compute.accelerator=auto`` when Lightning's own choice cannot run, and
    ``flash_attn_missing`` marks a GPU that would use varlen attention if flash-attn were installed.
    """

    device: str
    settings: dict[str, object]
    accelerator: str | None = None
    flash_attn_missing: bool = False


def preset_settings(preset: str) -> dict[str, object]:
    """Return the settings of ``config/hardware/<preset>.yaml`` as dotted keys."""
    groups = OmegaConf.load(here("config/hardware") / f"{preset}.yaml")
    return {f"{group}.{key}": value for group, values in groups.items() for key, value in values.items()}


def runs_on(capability: tuple[int, int], arch_list: list[str]) -> bool:
    """Return whether a PyTorch build compiled for ``arch_list`` has kernels for a GPU of ``capability``.

    Machine code for ``sm_XY`` runs on capability X.Y and later minor versions of X, and PTX for ``compute_XY`` is
    compiled for any later capability. An empty list is taken to run.

    Examples
    --------
    >>> from alphanovo.runtime.hardware import runs_on
    >>> runs_on((8, 9), ["sm_80", "sm_86", "sm_90"])
    True
    >>> runs_on((6, 1), ["sm_75", "sm_80", "sm_90"])
    False
    """
    if not arch_list:
        return True
    for arch in arch_list:
        match = re.fullmatch(r"(sm|compute)_(\d+)(\d)[a-z]?", arch)
        if match is None:
            continue
        kind, built = match.group(1), (int(match.group(2)), int(match.group(3)))
        if (kind == "sm" and built[0] == capability[0] and built[1] <= capability[1]) or (
            kind == "compute" and built <= capability
        ):
            return True
    return False


def cuda_settings(devices: list[CudaDevice], *, flash_attn: bool) -> dict[str, object]:
    """Return settings for CUDA devices that all run the same batch.

    A known card gets its tuned preset. Other cards, and nodes with mixed cards, get a batch from the smallest
    memory. Both use bfloat16 from Ampere on (float16 before) and varlen attention from Ampere on when flash-attn is
    installed, unless the preset sets them.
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


def detect_hardware(accelerator: str) -> HardwareChoice:
    """Return settings for the device that Lightning picks for ``accelerator``.

    With ``auto``, a CUDA GPU that this PyTorch build has no kernels for, such as a Pascal card under a CUDA 12.8
    build, falls back to the CPU with a warning.
    """
    if accelerator in {AUTO, "gpu", "cuda"} and torch.cuda.is_available():
        properties = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
        devices = [CudaDevice(p.name, p.total_memory / 2**30, (p.major, p.minor)) for p in properties]
        description = ", ".join(f"{d.name} ({d.gib:.0f} GiB, sm_{d.capability[0]}{d.capability[1]})" for d in devices)
        unsupported = [d for d in devices if not runs_on(d.capability, torch.cuda.get_arch_list())]
        if unsupported and accelerator == AUTO:
            logger.warning(
                f"PyTorch {torch.__version__} has no kernels for {unsupported[0].name} (compute capability "
                f"{unsupported[0].capability[0]}.{unsupported[0].capability[1]}), so this run uses the CPU. "
                "A PyTorch build for an older CUDA version can run on it."
            )
            return HardwareChoice("CPU", CPU_SETTINGS, accelerator="cpu")
        settings = cuda_settings(devices, flash_attn=_FLASH_ATTN_AVAILABLE)
        flash_attn_missing = not _FLASH_ATTN_AVAILABLE and bool(cuda_settings(devices, flash_attn=True)["model.varlen"])
        return HardwareChoice(description, settings, flash_attn_missing=flash_attn_missing)
    if accelerator in {AUTO, "gpu", "mps"} and torch.backends.mps.is_available():
        return HardwareChoice("Apple GPU (MPS)", {"training.precision": "bf16-mixed"} | preset_settings("mac"))
    return HardwareChoice("CPU", CPU_SETTINGS)


def resolve_hardware(config: DictConfig) -> None:
    """Fill in the hardware settings that are still ``auto`` for the device this process runs on.

    Settings given on the command line or by a named preset are kept, and a second call changes nothing.

    Parameters
    ----------
    config : DictConfig
        Composed AlphaNovo configuration, updated in place.
    """
    pending = [key for key in AUTO_KEYS if OmegaConf.select(config, key) == AUTO]
    if not pending:
        return
    choice = detect_hardware(str(config.compute.accelerator))
    if choice.accelerator is not None:
        config.compute.accelerator = choice.accelerator
    for key in pending:
        OmegaConf.update(config, key, choice.settings[key])
    if "model.varlen" in pending and choice.flash_attn_missing:
        logger.warning("flash-attn is not installed, so varlen attention is off: `uv sync --extra flash` adds it.")
    logger.info(f"hardware=auto on {choice.device}: " + ", ".join(f"{key}={choice.settings[key]}" for key in pending))
