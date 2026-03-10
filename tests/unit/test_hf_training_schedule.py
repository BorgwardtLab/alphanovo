"""Tests for HF iterable schedule resolution in the runtime controller."""

from types import SimpleNamespace

import lightning.pytorch as pl
import pandas as pd
import pytest
import torch
from datasets import DatasetInfo
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, IterableDataset

from alphanovo.runtime.controller import ModelController, resolve_hf_training_schedule


class _StepDataset(IterableDataset):
    def __iter__(self):
        yield from (torch.ones(1) for _ in range(4))


class _StepOnlyModel(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.batches_seen = 0

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        self.batches_seen += 1
        return (self.weight * batch).square().mean()

    def configure_optimizers(self) -> torch.optim.SGD:
        return torch.optim.SGD(self.parameters(), lr=0.1)


@pytest.fixture
def hf_schedule_inputs() -> dict[str, int | float]:
    """Provide reusable numeric inputs for HF schedule tests."""
    return {
        "train_examples": 47_828_470,
        "max_epochs": 10,
        "train_batch_size": 128,
        "accumulate_grad_batches": 8,
        "world_size": 4,
    }


def test_resolve_hf_schedule_fractional_val_interval(hf_schedule_inputs: dict[str, int | float]) -> None:
    steps_per_epoch, val_check_interval = resolve_hf_training_schedule(
        train_examples=int(hf_schedule_inputs["train_examples"]),
        max_epochs=int(hf_schedule_inputs["max_epochs"]),
        max_steps=-1,
        val_check_interval=0.25,
        train_batch_size=int(hf_schedule_inputs["train_batch_size"]),
        accumulate_grad_batches=int(hf_schedule_inputs["accumulate_grad_batches"]),
        world_size=int(hf_schedule_inputs["world_size"]),
    )

    assert steps_per_epoch == 11_676
    assert val_check_interval == 23_352


def test_resolve_hf_schedule_rejects_integer_val_interval(hf_schedule_inputs: dict[str, int | float]) -> None:
    with pytest.raises(ValueError, match="must be a float"):
        resolve_hf_training_schedule(
            train_examples=int(hf_schedule_inputs["train_examples"]),
            max_epochs=int(hf_schedule_inputs["max_epochs"]),
            max_steps=-1,
            val_check_interval=500,  # type: ignore[arg-type]
            train_batch_size=int(hf_schedule_inputs["train_batch_size"]),
            accumulate_grad_batches=int(hf_schedule_inputs["accumulate_grad_batches"]),
            world_size=int(hf_schedule_inputs["world_size"]),
        )


def test_resolve_hf_schedule_respects_limit_train_batches() -> None:
    steps_per_epoch, val_check_interval = resolve_hf_training_schedule(
        train_examples=30,
        max_epochs=1,
        max_steps=-1,
        val_check_interval=1.0,
        train_batch_size=1,
        accumulate_grad_batches=1,
        world_size=1,
        limit_train_batches=20,
    )

    assert steps_per_epoch == 30
    assert val_check_interval == 20


def test_resolve_hf_schedule_limit_train_batches_none_uses_full_epoch() -> None:
    """Null limit_train_batches should preserve full train-batch count."""
    steps_per_epoch, val_check_interval = resolve_hf_training_schedule(
        train_examples=100,
        max_epochs=1,
        max_steps=-1,
        val_check_interval=0.5,
        train_batch_size=1,
        accumulate_grad_batches=1,
        world_size=1,
        limit_train_batches=None,
    )

    assert steps_per_epoch == 100
    assert val_check_interval == 50


def test_resolve_hf_schedule_limit_train_batches_float_fraction() -> None:
    """Fractional limit_train_batches should cap effective train batches."""
    steps_per_epoch, val_check_interval = resolve_hf_training_schedule(
        train_examples=100,
        max_epochs=1,
        max_steps=-1,
        val_check_interval=1.0,
        train_batch_size=1,
        accumulate_grad_batches=1,
        world_size=1,
        limit_train_batches=0.25,
    )

    assert steps_per_epoch == 100
    assert val_check_interval == 25


@pytest.mark.parametrize("limit_train_batches", [0, -1])
def test_resolve_hf_schedule_limit_train_batches_invalid_int_raises(limit_train_batches: int) -> None:
    with pytest.raises(ValueError, match="integer must be > 0"):
        resolve_hf_training_schedule(
            train_examples=100,
            max_epochs=1,
            max_steps=-1,
            val_check_interval=0.5,
            train_batch_size=1,
            accumulate_grad_batches=1,
            world_size=1,
            limit_train_batches=limit_train_batches,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("limit_train_batches", [0.0, 1.5])
def test_resolve_hf_schedule_limit_train_batches_invalid_float_raises(limit_train_batches: float) -> None:
    with pytest.raises(ValueError, match="float must be in \\(0, 1\\]"):
        resolve_hf_training_schedule(
            train_examples=100,
            max_epochs=1,
            max_steps=-1,
            val_check_interval=0.5,
            train_batch_size=1,
            accumulate_grad_batches=1,
            world_size=1,
            limit_train_batches=limit_train_batches,
        )


def test_resolve_hf_schedule_limit_train_batches_invalid_type_raises() -> None:
    with pytest.raises(ValueError, match="must be an int, float, or null"):
        resolve_hf_training_schedule(
            train_examples=100,
            max_epochs=1,
            max_steps=-1,
            val_check_interval=0.5,
            train_batch_size=1,
            accumulate_grad_batches=1,
            world_size=1,
            limit_train_batches="0.5",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("max_epochs", [-1, 0])
def test_resolve_hf_schedule_step_only_mode(max_epochs: int) -> None:
    """Step-only training (max_epochs <= 0, max_steps > 0) should work."""
    steps_per_epoch, val_check_interval = resolve_hf_training_schedule(
        train_examples=100,
        max_epochs=max_epochs,
        max_steps=500,
        val_check_interval=0.5,
        train_batch_size=1,
        accumulate_grad_batches=1,
        world_size=1,
    )

    assert steps_per_epoch == 100
    assert val_check_interval == 50


@pytest.mark.parametrize(("max_epochs", "max_steps"), [(-1, -1), (0, 0), (0, -1), (-1, 0)])
def test_resolve_hf_schedule_rejects_both_non_positive(max_epochs: int, max_steps: int) -> None:
    """Both max_epochs <= 0 and max_steps <= 0 should raise."""
    with pytest.raises(ValueError, match="max_epochs > 0 or max_steps > 0"):
        resolve_hf_training_schedule(
            train_examples=100,
            max_epochs=max_epochs,
            max_steps=max_steps,
            val_check_interval=0.5,
            train_batch_size=1,
            accumulate_grad_batches=1,
            world_size=1,
        )


@pytest.mark.parametrize("max_epochs", [-1, 0])
def test_model_controller_step_only_mode_stops_after_optimizer_steps(
    test_config, tmp_path, monkeypatch: pytest.MonkeyPatch, max_epochs: int
) -> None:
    """Native training crosses an iterable epoch and stops on optimizer steps."""
    config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=default"])
    config.compute.accelerator = "cpu"
    config.compute.devices = 1
    config.loaders.train_batch_size = 1
    config.training.accumulate_grad_batches = 2
    config.training.max_epochs = max_epochs
    config.training.max_steps = 3
    config.training.val_check_interval = 1.0
    config.training.precision = "32-true"
    config.logs.path = str(tmp_path)
    config.logs.csv.enable = False
    config.logs.tb.enable = False
    config.logs.grad_check.enable = False
    original_training = OmegaConf.to_container(config.training, resolve=True)

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("SLURM_NTASKS", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)

    monkeypatch.setattr("alphanovo.runtime.controller.read_hf_split_num_examples", lambda _path: 4)

    controller = ModelController(config)
    controller._initialize_training_trainer()
    first_schedule = controller.resolved_training_schedule
    controller._initialize_training_trainer()
    model = _StepOnlyModel()
    loader = DataLoader(_StepDataset(), batch_size=1, num_workers=0, drop_last=True)
    controller.trainer.fit(model, train_dataloaders=loader)

    assert controller.resolved_training_schedule == first_schedule
    assert controller.trainer.global_step == 3
    assert controller.trainer.max_epochs == -1
    assert model.batches_seen == 6
    assert OmegaConf.to_container(config.training, resolve=True) == original_training


@pytest.mark.parametrize(
    ("devices", "num_nodes", "cuda_available", "device_count", "expected_world_size"),
    [
        (4, 2, False, 0, 8),
        ([0, 1, 3], 2, False, 0, 6),
        ("auto", 2, True, 3, 6),
        (-1, 2, True, 5, 10),
    ],
)
def test_model_controller_resolves_planned_world_size_from_device_shapes(
    test_config,
    monkeypatch: pytest.MonkeyPatch,
    devices,
    num_nodes: int,
    cuda_available: bool,  # noqa: FBT001
    device_count: int,
    expected_world_size: int,
) -> None:
    config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=default"])
    config.compute.devices = devices
    config.compute.num_nodes = num_nodes
    config.logs.wandb.enable = False
    config.logs.comet.enable = False

    monkeypatch.setattr("alphanovo.runtime.mixins.torch.cuda.is_available", lambda: cuda_available)
    monkeypatch.setattr("alphanovo.runtime.mixins.torch.cuda.device_count", lambda: device_count)

    controller = ModelController.__new__(ModelController)
    controller.config = config
    assert controller._resolve_planned_world_size() == expected_world_size


def test_model_controller_initializes_hf_schedule_from_world_size(test_config, monkeypatch: pytest.MonkeyPatch) -> None:
    config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=default"])
    config.compute.accelerator = "gpu"
    config.compute.devices = 4
    config.loaders.train_batch_size = 128
    config.training.accumulate_grad_batches = 8
    config.training.max_epochs = 10
    config.training.max_steps = -1
    config.training.val_check_interval = 0.25
    config.logs.wandb.enable = False
    config.logs.comet.enable = False

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("SLURM_NTASKS", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)

    monkeypatch.setattr("alphanovo.runtime.controller.read_hf_split_num_examples", lambda _path: 47_828_470)

    captured_kwargs: dict = {}

    def _trainer_stub(**kwargs):
        captured_kwargs.update(kwargs)
        return SimpleNamespace(num_devices=kwargs["devices"], num_nodes=1, world_size=kwargs["devices"])

    monkeypatch.setattr("alphanovo.runtime.controller.pl.Trainer", _trainer_stub)

    controller = ModelController(config)

    controller._initialize_training_trainer()

    assert config.training.val_check_interval == 0.25
    assert config.training.max_steps == -1
    assert int(captured_kwargs["max_epochs"]) == 10
    assert int(captured_kwargs["val_check_interval"]) == 23_352


def test_model_controller_hf_initialize_trainer_is_idempotent(test_config, monkeypatch: pytest.MonkeyPatch) -> None:
    config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=default"])
    config.compute.accelerator = "gpu"
    config.compute.devices = 4
    config.loaders.train_batch_size = 128
    config.training.accumulate_grad_batches = 8
    config.training.max_epochs = 10
    config.training.max_steps = -1
    config.training.val_check_interval = 0.25
    config.logs.wandb.enable = False
    config.logs.comet.enable = False

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("SLURM_NTASKS", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)

    monkeypatch.setattr("alphanovo.runtime.controller.read_hf_split_num_examples", lambda _path: 47_828_470)

    captured_kwargs: list[dict] = []

    def _trainer_stub(**kwargs):
        captured_kwargs.append(kwargs)
        return SimpleNamespace(num_devices=kwargs["devices"], num_nodes=1, world_size=kwargs["devices"])

    monkeypatch.setattr("alphanovo.runtime.controller.pl.Trainer", _trainer_stub)

    controller = ModelController(config)

    controller._initialize_training_trainer()
    controller.initialize_trainer()

    assert config.training.val_check_interval == 0.25
    assert config.training.max_steps == -1
    assert len(captured_kwargs) == 2
    assert int(captured_kwargs[0]["val_check_interval"]) == 23_352
    assert int(captured_kwargs[1]["val_check_interval"]) == 23_352


def test_initialize_trainer_does_not_resolve_hf_training_schedule(test_config, monkeypatch: pytest.MonkeyPatch) -> None:
    config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=default"])
    config.data.training_data_path = "/definitely/missing/train"
    config.compute.accelerator = "gpu"
    config.compute.devices = 2
    config.logs.wandb.enable = False
    config.logs.comet.enable = False

    def _unexpected_schedule_read(_path: str) -> int:
        raise AssertionError("Standalone inference should not read the HF training split metadata.")

    captured_kwargs: dict = {}

    def _trainer_stub(**kwargs):
        captured_kwargs.update(kwargs)
        return SimpleNamespace(num_devices=kwargs["devices"], num_nodes=1, world_size=kwargs["devices"])

    monkeypatch.setattr("alphanovo.runtime.controller.read_hf_split_num_examples", _unexpected_schedule_read)
    monkeypatch.setattr("alphanovo.runtime.controller.pl.Trainer", _trainer_stub)

    controller = ModelController(config)
    controller.initialize_trainer()

    assert captured_kwargs["devices"] == 2
    assert captured_kwargs["val_check_interval"] == 0.25


def test_evaluate_does_not_resolve_hf_training_schedule(test_config, monkeypatch: pytest.MonkeyPatch) -> None:
    config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=default"])
    config.data.training_data_path = "/definitely/missing/train"
    config.compute.accelerator = "gpu"
    config.compute.devices = 2
    config.logs.wandb.enable = False
    config.logs.comet.enable = False

    def _unexpected_schedule_read(_path: str) -> int:
        raise AssertionError("Evaluation should not read the HF training split metadata.")

    class _TrainerStub:
        def predict(self, model, datamodule):
            return ["batch"]

    class _DataModuleStub:
        def setup(self, stage: str | None = None) -> None:
            assert stage == "test"

    def _trainer_stub(**kwargs):
        return _TrainerStub()

    monkeypatch.setattr("alphanovo.runtime.controller.read_hf_split_num_examples", _unexpected_schedule_read)
    monkeypatch.setattr("alphanovo.runtime.controller.pl.Trainer", _trainer_stub)

    controller = ModelController(config)
    controller.initialize_model = lambda *, load_weights: setattr(controller, "model", object())
    controller.initialize_data_module = lambda test_paths: setattr(controller, "datamodule", _DataModuleStub())
    controller._process_predictions = lambda predictions: pd.DataFrame({"spec_idx": [0]})

    result = controller.evaluate(["/test/split"], name="test")

    assert result is not None
    assert result.name == "test"


def test_model_controller_hf_schedule_uses_devices_and_num_nodes(test_config, monkeypatch: pytest.MonkeyPatch) -> None:
    config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=default"])
    config.compute.accelerator = "gpu"
    config.compute.devices = 4
    config.compute.num_nodes = 2
    config.loaders.train_batch_size = 128
    config.training.accumulate_grad_batches = 8
    config.training.max_epochs = 10
    config.training.val_check_interval = 0.25
    config.logs.wandb.enable = False
    config.logs.comet.enable = False

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("SLURM_NTASKS", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_PROCID", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("SLURM_LOCALID", raising=False)

    monkeypatch.setattr("alphanovo.runtime.controller.read_hf_split_num_examples", lambda _path: 47_828_470)

    captured_kwargs: dict = {}

    def _trainer_stub(**kwargs):
        captured_kwargs.update(kwargs)
        return SimpleNamespace(num_devices=kwargs["devices"], num_nodes=kwargs["num_nodes"], world_size=8)

    monkeypatch.setattr("alphanovo.runtime.controller.pl.Trainer", _trainer_stub)

    controller = ModelController(config)
    controller._initialize_training_trainer()

    assert int(captured_kwargs["val_check_interval"]) == 11_676


def test_model_controller_hf_schedule_ignores_slurm_ntasks_for_planning(
    test_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HF planning should use configured topology, not SLURM task count."""
    config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=default"])
    config.compute.accelerator = "gpu"
    config.compute.devices = 4
    config.compute.num_nodes = 2
    config.loaders.train_batch_size = 128
    config.training.accumulate_grad_batches = 8
    config.training.max_epochs = 10
    config.training.val_check_interval = 0.25
    config.logs.wandb.enable = False
    config.logs.comet.enable = False

    # Simulate SLURM multi-node with one task per node.
    monkeypatch.setenv("SLURM_NTASKS", "2")
    monkeypatch.setenv("SLURM_PROCID", "1")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("LOCAL_RANK", "0")

    monkeypatch.setattr("alphanovo.runtime.controller.read_hf_split_num_examples", lambda _path: 47_828_470)

    captured_kwargs: dict = {}

    def _trainer_stub(**kwargs):
        captured_kwargs.update(kwargs)
        return SimpleNamespace(num_devices=kwargs["devices"], num_nodes=kwargs["num_nodes"], world_size=8)

    monkeypatch.setattr("alphanovo.runtime.controller.pl.Trainer", _trainer_stub)

    controller = ModelController(config)
    controller._initialize_training_trainer()

    # world_size=8 => train_batches_per_epoch=46_704 => 0.25 interval => 11_676
    assert int(captured_kwargs["val_check_interval"]) == 11_676


def test_planned_world_size_guard_raises_on_runtime_mismatch() -> None:
    guard = ModelController._ValidatePlannedWorldSizeOnFitStart(
        planned_world_size=8,
        compute_devices=4,
        compute_num_nodes=2,
    )
    trainer = SimpleNamespace(world_size=2)
    pl_module = SimpleNamespace()

    with pytest.raises(RuntimeError, match=r"planned_world_size=8.*runtime_world_size=2"):
        guard.on_fit_start(trainer=trainer, pl_module=pl_module)  # type: ignore[arg-type]


def test_planned_world_size_guard_allows_matching_runtime() -> None:
    guard = ModelController._ValidatePlannedWorldSizeOnFitStart(
        planned_world_size=8,
        compute_devices=4,
        compute_num_nodes=2,
    )
    trainer = SimpleNamespace(world_size=8)
    pl_module = SimpleNamespace()

    guard.on_fit_start(trainer=trainer, pl_module=pl_module)  # type: ignore[arg-type]


def test_model_controller_reads_hf_train_examples_from_metadata(
    tmp_path, test_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_root = tmp_path / "hf_dataset"
    train_split = train_root / "train"
    train_split.mkdir(parents=True)
    dataset_info = DatasetInfo(splits={"train": {"name": "train", "num_examples": 12_345, "num_bytes": 0}})
    dataset_info.write_to_directory(str(train_root))

    config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=default"])
    config.data.training_data_path = str(train_split)
    config.compute.accelerator = "cpu"
    config.compute.devices = 1
    config.training.max_epochs = 1
    config.training.val_check_interval = 1.0
    config.loaders.train_batch_size = 10
    config.training.accumulate_grad_batches = 1
    config.logs.wandb.enable = False
    config.logs.comet.enable = False

    captured_kwargs: dict = {}

    def _trainer_stub(**kwargs):
        captured_kwargs.update(kwargs)
        return SimpleNamespace(num_devices=kwargs["devices"], num_nodes=1, world_size=kwargs["devices"])

    monkeypatch.setattr("alphanovo.runtime.controller.pl.Trainer", _trainer_stub)

    controller = ModelController(config)
    controller._initialize_training_trainer()

    assert int(captured_kwargs["val_check_interval"]) == 1234
