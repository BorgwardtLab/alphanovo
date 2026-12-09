"""Tests for the inference settings that ``hardware=auto`` picks for the machine a run lands on."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from alphanovo.runtime import hardware
from alphanovo.runtime.hardware import (
    AUTO,
    AUTO_KEYS,
    CPU_SETTINGS,
    MAC_SETTINGS,
    CudaDevice,
    cuda_settings,
    detect_hardware,
    resolve_hardware,
    runs_on,
)

CU128_ARCHES = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120", "compute_120"]
H100 = CudaDevice("NVIDIA H100 80GB HBM3", 79.2, (9, 0))
L40S = CudaDevice("NVIDIA L40S", 44.4, (8, 9))
QUADRO_RTX_5000 = CudaDevice("Quadro RTX 5000", 15.7, (7, 5))
T4 = CudaDevice("Tesla T4", 14.6, (7, 5))
GTX_1080 = CudaDevice("NVIDIA GeForce GTX 1080", 7.9, (6, 1))


@pytest.fixture
def machine(monkeypatch):
    """Make PyTorch see the given CUDA devices, an Apple GPU, and flash-attn as installed or not."""

    def _machine(devices: tuple[CudaDevice, ...] = (), *, mps: bool = False, flash_attn: bool = True) -> None:
        def properties(index: int) -> SimpleNamespace:
            device = devices[index]
            major, minor = device.capability
            return SimpleNamespace(name=device.name, total_memory=int(device.gib * 2**30), major=major, minor=minor)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(devices))
        monkeypatch.setattr(torch.cuda, "device_count", lambda: len(devices))
        monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
        monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: CU128_ARCHES)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        monkeypatch.setattr(hardware, "_FLASH_ATTN_AVAILABLE", flash_attn)

    return _machine


@pytest.mark.parametrize(
    ("device", "flash_attn", "expected"),
    [
        (L40S, True, (512, True, "bf16-mixed")),
        (QUADRO_RTX_5000, True, (240, False, "16-mixed")),
        (T4, True, (224, False, "16-mixed")),
        (CudaDevice("NVIDIA L4", 22.0, (8, 9)), False, (352, False, "bf16-mixed")),
        (CudaDevice("NVIDIA H100 PCIe MIG 1g.10gb", 9.5, (9, 0)), True, (144, True, "bf16-mixed")),
        (CudaDevice("NVIDIA GeForce GTX 1650", 3.8, (7, 5)), True, (48, False, "16-mixed")),
    ],
    ids=["l40s_at_the_cap", "rtx5000", "t4", "l4_without_flash_attn", "mig_slice", "4gb_card"],
)
def test_cuda_settings_follow_memory_and_capability(device, flash_attn, expected) -> None:
    assert cuda_settings([device], flash_attn=flash_attn) == dict(zip(AUTO_KEYS, expected, strict=True))


def test_mixed_node_runs_the_settings_of_its_smallest_and_oldest_card() -> None:
    assert cuda_settings([H100, T4], flash_attn=True) == dict(zip(AUTO_KEYS, (224, False, "16-mixed"), strict=True))


@pytest.mark.parametrize(
    ("capability", "arch_list", "expected"),
    [
        ((6, 1), CU128_ARCHES, False),
        ((7, 0), CU128_ARCHES, False),
        ((8, 9), CU128_ARCHES, True),
        ((12, 1), CU128_ARCHES, True),
        ((13, 0), CU128_ARCHES, True),
        ((9, 0), ["gfx90a", "gfx942"], True),
    ],
    ids=["pascal", "volta", "ada", "blackwell_minor", "newer_major_via_ptx", "rocm_build"],
)
def test_runs_on_needs_machine_code_of_the_same_major_or_older_ptx(capability, arch_list, expected) -> None:
    assert runs_on(capability, arch_list) is expected


@pytest.mark.parametrize("accelerator", [AUTO, "gpu"])
def test_gpu_without_kernels_names_the_card(machine, accelerator) -> None:
    machine((GTX_1080,))

    with pytest.raises(RuntimeError, match="no kernels for NVIDIA GeForce GTX 1080"):
        detect_hardware(accelerator, AUTO)


@pytest.mark.parametrize(
    ("devices", "expected_batch"),
    [([0], 512), (1, 512), ("0,", 512)],
    ids=["index_list", "count", "index_string"],
)
def test_only_the_selected_gpus_count(machine, devices, expected_batch) -> None:
    machine((H100, GTX_1080))

    choice = detect_hardware(AUTO, devices)

    assert choice.settings["loaders.val_batch_size"] == expected_batch


@pytest.mark.parametrize(
    ("devices", "mps", "accelerator", "expected"),
    [
        ((), True, AUTO, MAC_SETTINGS),
        ((), False, AUTO, CPU_SETTINGS),
        ((H100,), False, "cpu", CPU_SETTINGS),
    ],
    ids=["mac", "cpu", "cpu_requested_on_a_gpu_machine"],
)
def test_macs_and_cpus_get_their_settings(machine, devices, mps, accelerator, expected) -> None:
    machine(devices, mps=mps)

    assert detect_hardware(accelerator, AUTO).settings == expected


def test_inference_resolves_auto_settings_once(machine, hydra_config) -> None:
    machine((T4,))
    config = hydra_config(config_name="inference")
    assert [OmegaConf.select(config, key) for key in AUTO_KEYS] == [AUTO] * len(AUTO_KEYS)

    resolve_hardware(config)
    resolved = OmegaConf.to_container(config)
    resolve_hardware(config)

    assert [OmegaConf.select(config, key) for key in AUTO_KEYS] == [224, False, "16-mixed"]
    assert OmegaConf.to_container(config) == resolved


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (["loaders.val_batch_size=7", "model.varlen=true"], [7, True, "bf16-mixed"]),
        (["hardware=debug"], [8, True, "bf16-mixed"]),
        (["loaders.val_batch_size=64", "model.n_beams=10", "model.num_return_sequences=20"], [64, True, "bf16-mixed"]),
    ],
    ids=["command_line", "debug_preset", "batch_with_more_beams"],
)
def test_explicit_settings_are_kept(machine, hydra_config, overrides, expected) -> None:
    machine((L40S,))
    config = hydra_config(config_name="inference", overrides=overrides)

    resolve_hardware(config)

    assert [OmegaConf.select(config, key) for key in AUTO_KEYS] == expected


@pytest.mark.parametrize(
    ("devices", "mps", "n_beams", "expected_batch"),
    [((L40S,), False, 2, 512), ((L40S,), False, 10, 224), ((L40S,), False, 1, 512), ((), True, 10, 32)],
    ids=["l40s_default_beams", "l40s_ten_beams", "l40s_one_beam", "mac_ten_beams"],
)
def test_automatic_batch_shrinks_for_more_beams(machine, hydra_config, devices, mps, n_beams, expected_batch) -> None:
    machine(devices, mps=mps)
    config = hydra_config(
        config_name="inference", overrides=[f"model.n_beams={n_beams}", f"model.num_return_sequences={2 * n_beams}"]
    )

    resolve_hardware(config)

    assert config.loaders.val_batch_size == expected_batch


def test_training_keeps_its_batch_and_precision(hydra_config) -> None:
    config = hydra_config(config_name="train")

    assert [OmegaConf.select(config, key) == AUTO for key in AUTO_KEYS] == [False, True, False]


def test_debug_preset_turns_varlen_off_without_flash_attn(machine, hydra_config) -> None:
    machine((H100,), flash_attn=False)
    config = hydra_config(config_name="inference", overrides=["hardware=debug"])

    resolve_hardware(config)

    assert [OmegaConf.select(config, key) for key in AUTO_KEYS] == [8, False, "bf16-mixed"]


def test_gpu_without_kernels_raises_even_when_nothing_is_auto(machine, hydra_config) -> None:
    machine((GTX_1080,))
    config = hydra_config(
        config_name="inference",
        overrides=["loaders.val_batch_size=64", "model.varlen=false", "training.precision=16-mixed"],
    )

    with pytest.raises(RuntimeError, match=r"compute\.accelerator=cpu"):
        resolve_hardware(config)


def test_missing_flash_attn_on_an_ampere_gpu_warns(machine, hydra_config, caplog) -> None:
    machine((L40S,), flash_attn=False)
    config = hydra_config(config_name="inference")

    resolve_hardware(config)

    assert config.model.varlen is False
    assert "flash-attn is not installed" in caplog.text
