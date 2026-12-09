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
    KNOWN_CARDS,
    CudaDevice,
    cuda_settings,
    detect_hardware,
    preset_settings,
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


@pytest.mark.parametrize("card", KNOWN_CARDS, ids=lambda card: card.preset)
def test_known_cards_name_existing_presets(card) -> None:
    assert "loaders.val_batch_size" in preset_settings(card.preset)


@pytest.mark.parametrize(
    ("device", "preset", "expected"),
    [
        (H100, "h100", {"model.varlen": True, "training.precision": "bf16-mixed"}),
        (QUADRO_RTX_5000, "rtx5000", {}),
        (
            CudaDevice("NVIDIA RTX PRO 6000 Blackwell Server Edition", 95.6, (12, 0)),
            "rtx_pro_6000",
            {"model.varlen": True, "training.precision": "bf16-mixed"},
        ),
    ],
)
def test_known_card_gets_its_tuned_preset(device, preset, expected) -> None:
    assert cuda_settings([device], flash_attn=True) == {
        "model.varlen": False,
        "training.precision": "16-mixed",
    } | expected | preset_settings(preset)


@pytest.mark.parametrize(
    ("device", "flash_attn", "expected"),
    [
        (CudaDevice("NVIDIA H100 80GB HBM3", 9.8, (9, 0)), True, (64, True, "bf16-mixed")),
        (T4, True, (112, False, "16-mixed")),
        (CudaDevice("NVIDIA L4", 22.0, (8, 9)), False, (176, False, "bf16-mixed")),
        (CudaDevice("NVIDIA GeForce RTX 3080", 9.8, (8, 6)), True, (64, True, "bf16-mixed")),
    ],
    ids=["mig_slice", "t4", "l4_without_flash_attn", "rtx3080"],
)
def test_other_cards_get_settings_from_memory_and_capability(device, flash_attn, expected) -> None:
    assert cuda_settings([device], flash_attn=flash_attn) == dict(zip(AUTO_KEYS, expected, strict=True))


def test_mixed_node_runs_the_batch_of_its_smallest_card() -> None:
    assert cuda_settings([H100, L40S], flash_attn=True)["loaders.val_batch_size"] == 256


@pytest.mark.parametrize(
    ("capability", "expected"),
    [((6, 1), False), ((7, 0), False), ((8, 9), True), ((12, 1), True), ((13, 0), True)],
)
def test_runs_on_needs_machine_code_of_the_same_major_or_older_ptx(capability, expected) -> None:
    assert runs_on(capability, CU128_ARCHES) is expected


def test_gpu_without_kernels_falls_back_to_the_cpu(machine) -> None:
    machine((GTX_1080,))

    choice = detect_hardware(AUTO)

    assert (choice.accelerator, choice.settings) == ("cpu", CPU_SETTINGS)


def test_requested_gpu_is_kept_even_without_kernels(machine) -> None:
    machine((GTX_1080,))

    choice = detect_hardware("gpu")

    assert choice.accelerator is None
    assert choice.settings["training.precision"] == "16-mixed"


@pytest.mark.parametrize(
    ("devices", "mps", "accelerator", "expected"),
    [
        ((), True, AUTO, {"training.precision": "bf16-mixed"} | preset_settings("mac")),
        ((), False, AUTO, CPU_SETTINGS),
        ((H100,), False, "cpu", CPU_SETTINGS),
    ],
    ids=["mac", "cpu", "cpu_requested_on_a_gpu_machine"],
)
def test_macs_and_cpus_get_their_settings(machine, devices, mps, accelerator, expected) -> None:
    machine(devices, mps=mps)

    assert detect_hardware(accelerator).settings == expected


def test_inference_resolves_auto_settings_once(machine, hydra_config) -> None:
    machine((T4,))
    config = hydra_config(config_name="inference")
    assert [OmegaConf.select(config, key) for key in AUTO_KEYS] == [AUTO] * len(AUTO_KEYS)

    resolve_hardware(config)
    resolved = OmegaConf.to_container(config)
    resolve_hardware(config)

    assert [OmegaConf.select(config, key) for key in AUTO_KEYS] == [112, False, "16-mixed"]
    assert OmegaConf.to_container(config) == resolved


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (["loaders.val_batch_size=7", "model.varlen=true"], [7, True, "bf16-mixed"]),
        (["hardware=rtx5000"], [128, False, "16-mixed"]),
    ],
)
def test_explicit_settings_are_kept(machine, hydra_config, overrides, expected) -> None:
    machine((L40S,))
    config = hydra_config(config_name="inference", overrides=overrides)

    resolve_hardware(config)

    assert [OmegaConf.select(config, key) for key in AUTO_KEYS] == expected


def test_training_keeps_its_batch_and_precision(hydra_config) -> None:
    config = hydra_config(config_name="train")

    assert [OmegaConf.select(config, key) == AUTO for key in AUTO_KEYS] == [False, True, False]


def test_named_preset_turns_varlen_off_without_flash_attn(machine, hydra_config) -> None:
    machine((H100,), flash_attn=False)
    config = hydra_config(config_name="inference", overrides=["hardware=h100"])

    resolve_hardware(config)

    assert [OmegaConf.select(config, key) for key in AUTO_KEYS] == [256, False, "bf16-mixed"]


def test_gpu_without_kernels_switches_inference_to_the_cpu(machine, hydra_config) -> None:
    machine((GTX_1080,))
    config = hydra_config(config_name="inference")

    resolve_hardware(config)

    assert config.compute.accelerator == "cpu"
    assert [OmegaConf.select(config, key) for key in AUTO_KEYS] == list(CPU_SETTINGS.values())


def test_missing_flash_attn_on_an_ampere_gpu_warns(machine, hydra_config, caplog) -> None:
    machine((L40S,), flash_attn=False)
    config = hydra_config(config_name="inference")

    resolve_hardware(config)

    assert config.model.varlen is False
    assert "flash-attn is not installed" in caplog.text
