"""Compare native Accelerate recovery with uninterrupted shuffled training."""

import json
import random
import signal
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from accelerate.utils import set_seed
from datasets import Dataset
from experiments.instanovo_metaptcm.checkpoint_store import CheckpointStore
from experiments.instanovo_metaptcm.train_resumable import (
    CONFIG_PATH,
    ProductionTrainer,
    StopRequest,
    batch_identity,
    capture_rng,
    execute,
    provenance,
    repair_progress,
    rng_receipt,
    validate_training_budget,
)
from omegaconf import OmegaConf
from omegaconf.errors import ConfigAttributeError
from torch.utils.data import DataLoader


def collate(rows: list[dict]) -> dict:
    return {
        "x": torch.tensor([row["x"] for row in rows]),
        "spectra": torch.tensor([row["x"] for row in rows]),
        "target": torch.tensor([row["target"] for row in rows]),
        "spectrum_id": [row["spectrum_id"] for row in rows],
    }


class TinyTrainer(ProductionTrainer):
    """Exercise the actual released trainer/optimizer/Accelerate checkpoint path."""

    def load_datasets(self):
        rows = {
            "x": [[index / 20, 0.5, 1.0] for index in range(20)],
            "target": [[index / 30] for index in range(20)],
            "spectrum_id": list(range(20)),
        }
        dataset = Dataset.from_dict(rows)
        self.using_validation_groups = False
        return dataset.to_iterable_dataset(num_shards=4), dataset, 20, 20

    def build_dataloaders(self, train, valid):
        train = train.shuffle(buffer_size=7, seed=42)
        return (
            DataLoader(train, batch_size=2, num_workers=2, drop_last=True, collate_fn=collate),
            DataLoader(valid, batch_size=2, collate_fn=collate),
        )

    def setup_model(self):
        self.seen = []
        self.signal_at = None
        return torch.nn.Sequential(
            torch.nn.Linear(3, 7), torch.nn.Dropout(0.3), torch.nn.Linear(7, 1)
        )

    def setup_decoder(self):
        return None

    def setup_metrics(self):
        return None

    def forward(self, batch):
        if self.model.training:
            self.before_forward()
            self.seen.extend(batch_identity(batch))
            if self.signal_at == self.recovery.values["attempted_batches"]:
                self.stop_request.receive(signal.SIGTERM, None)
        multiplier = random.random() + float(np.random.uniform(0.5, 1.0))
        loss = torch.nn.functional.mse_loss(self.model(batch["x"] * multiplier), batch["target"])
        if self.model.training:
            self.recovery.values["last_loss"] = float(loss.detach())
        return loss, {"loss": loss}


class CpuScalerTrainer(TinyTrainer):
    """Exercise real overflow detection through Accelerate's native scaler path."""

    def setup_accelerator(self):
        accelerator = super().setup_accelerator()
        accelerator.scaler = torch.amp.GradScaler(
            "cpu",
            init_scale=1.0,
            growth_factor=2.0,
            backoff_factor=0.5,
            growth_interval=2000,
            enabled=True,
        )
        return accelerator

    def setup_model(self):
        model = super().setup_model()

        def overflow(gradient):
            if self.recovery.values["attempted_batches"] in {2, 13}:
                return torch.full_like(gradient, float("inf"))
            return gradient

        next(model.parameters()).register_hook(overflow)
        return model


def tiny_config(output: Path):
    config = OmegaConf.load(CONFIG_PATH)
    config.force_cpu = True
    config.num_sanity_val_steps = 0
    config.validate_before_training = False
    config.checkpoint_metric = None
    config.training_steps = 13
    config.train_batch_size = 2
    config.warmup_iters = 2
    config.recovery.output_dir = str(output)
    config.recovery.progress_interval = 1
    config.recovery.checkpoint_seconds = 900
    config.residues = {"residues": {"A": 71.037114}}
    config.tb_summarywriter = str(output / "tensorboard") + "/"
    config.model_save_folder_path = str(output / "checkpoints")
    output.mkdir()
    return config


def trainer_at(output: Path, seed: int = 101, config=None, trainer_type=TinyTrainer):
    torch.set_num_threads(1)
    set_seed(seed)
    config = tiny_config(output) if config is None else config
    store = CheckpointStore(output / "checkpoints", {"fixture": "native_cpu_v1"})
    trainer = trainer_type(config, store, StopRequest())
    trainer.best_checkpoint_metric = 0.123
    trainer.last_validation_metric = 0.234
    return trainer


def presentation_trainer_at(output: Path, seed: int = 101, config=None):
    config = tiny_config(output) if config is None else config
    config.recovery.target_presentations = 26
    config.gradient_clip_val = 1.0e20
    return trainer_at(output, seed, config, trainer_type=CpuScalerTrainer)


def assert_same(first, second):
    pending = [(first, second)]
    for _ in range(1000000):
        if not pending:
            return
        left, right = pending.pop()
        assert type(left) is type(right)
        if isinstance(left, torch.Tensor):
            assert left.dtype == right.dtype and left.shape == right.shape
            if left.is_floating_point() or left.is_complex():
                equal = (left == right) | (torch.isnan(left) & torch.isnan(right))
                assert bool(equal.all())
            else:
                assert torch.equal(left, right)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            pending.extend((left[key], right[key]) for key in left)
        elif isinstance(left, (tuple, list)):
            assert len(left) == len(right)
            pending.extend(zip(left, right, strict=True))
        elif isinstance(left, np.ndarray):
            assert left.dtype == right.dtype and left.shape == right.shape
            assert np.array_equal(left, right, equal_nan=True)
        else:
            assert left == right
    raise AssertionError("Native state exceeds its comparison bound")


@pytest.mark.parametrize("pause_at", [3, 9, 10, 11])
def test_native_recovery_matches_uninterrupted(tmp_path, pause_at):
    baseline = trainer_at(tmp_path / "baseline")
    assert baseline.run(None, None)["exit_code"] == 0
    expected_model = deepcopy(baseline.accelerator.unwrap_model(baseline.model).state_dict())
    expected_optimizer = deepcopy(baseline.optimizer.state_dict())
    expected_scheduler = deepcopy(baseline.lr_scheduler.state_dict())
    expected_rng = rng_receipt()
    paused = trainer_at(tmp_path / "interrupted")
    assert paused.run(pause_at, None)["exit_code"] == 75
    assert paused.recovery.values["completed_updates"] == pause_at
    first_samples = list(paused.seen)
    resumed = trainer_at(tmp_path / "interrupted", seed=999, config=paused.config)
    resumed.resume("auto")
    assert resumed.best_checkpoint_metric == 0.123
    assert resumed.run(None, None)["exit_code"] == 0
    assert first_samples + resumed.seen == baseline.seen
    assert_same(expected_model, resumed.accelerator.unwrap_model(resumed.model).state_dict())
    assert_same(expected_optimizer, resumed.optimizer.state_dict())
    assert_same(expected_scheduler, resumed.lr_scheduler.state_dict())
    assert resumed.running_loss == baseline.running_loss
    assert rng_receipt() == expected_rng
    assert resumed.global_step == resumed.recovery.values["attempted_batches"] == 13
    assert resumed.recovery.values["completed_updates"] == 13
    assert baseline.peek_next_batch() == resumed.peek_next_batch()


def test_signal_saves_at_completed_native_boundary(tmp_path):
    trainer = trainer_at(tmp_path / "signal")
    trainer.signal_at = 3
    result = trainer.run(None, None)
    assert result["exit_code"] == 75
    assert result["reason"] == "SIGTERM"
    assert result["global_step"] == 3
    assert trainer.checkpoint_store.load("auto") is not None
    assert trainer.checkpoint_store.completed_updates == 3


def test_native_rng_restore_failure_is_not_swallowed(tmp_path, monkeypatch):
    trainer = trainer_at(tmp_path / "rng")
    trainer.run(3, None)
    resumed = trainer_at(tmp_path / "rng", seed=999, config=trainer.config)
    monkeypatch.setattr(random, "setstate", lambda state: None)
    with pytest.raises(ValueError, match="restore all checkpoint RNG"):
        resumed.resume("auto")


def test_failed_native_writer_does_not_mutate_live_counters(tmp_path, monkeypatch):
    trainer = trainer_at(tmp_path / "failed")
    trainer._training_state._global_step = 7
    trainer._training_state._epoch = 2
    monkeypatch.setattr(
        trainer.accelerator,
        "save_state",
        lambda folder: (_ for _ in ()).throw(OSError("torn write")),
    )
    with pytest.raises(OSError, match="torn write"):
        trainer.save_accelerator_state()
    assert trainer.global_step == 7
    assert trainer.epoch == 2


def test_repair_torn_progress_before_appending(tmp_path):
    path = tmp_path / "progress.jsonl"
    path.write_bytes(b'{"global_step": 2}\n{"global_')
    repair_progress(path)
    assert path.read_bytes() == b'{"global_step": 2}\n'


def test_repair_progress_reads_only_bounded_tail(tmp_path):
    path = tmp_path / "progress.jsonl"
    complete = b'{"global_step": 2}\n' * 1000
    path.write_bytes(complete + b'{"global_')
    repair_progress(path)
    assert path.read_bytes() == complete
    path.write_bytes(complete + b"x" * 4097)
    with pytest.raises(ValueError, match="4096-byte bound"):
        repair_progress(path)


def test_native_state_comparison_rejects_dtype_and_preserves_nan():
    assert_same({"x": torch.tensor([float("nan"), 1.0])}, {"x": torch.tensor([float("nan"), 1.0])})
    with pytest.raises(AssertionError):
        assert_same(torch.tensor([1.0]), torch.tensor([1.0], dtype=torch.float64))


@pytest.mark.parametrize("via_symlink", [False, True])
def test_output_overlap_fails_before_any_training_writes(tmp_path, via_symlink):
    source = tmp_path / "converted"
    source.mkdir()
    (source / "train.parquet").touch()
    (source / "valid.parquet").touch()
    residues = source / "residues.yaml"
    residues.write_text("residues: {A: 71.037114}\n")
    parent = source
    if via_symlink:
        parent = tmp_path / "linked_source"
        parent.symlink_to(source, target_is_directory=True)
    output = parent / "must_not_exist"
    config = OmegaConf.create(
        {
            "recovery": {"output_dir": str(output)},
            "dataset": {
                "train_path": str(source / "train.parquet"),
                "valid_path": {"Species": str(source / "valid.parquet")},
            },
            "trial": {"residues_path": str(residues)},
        }
    )
    with pytest.raises(ValueError, match="overlap"):
        execute(config, "none", None, None, None)
    assert not output.exists()
    assert not (source / "training.log").exists()


def inject_one_scaler_skip(trainer, monkeypatch, skip_at=2):
    native_step = trainer.optimizer.step

    def step(*args, **kwargs):
        skip = trainer.recovery.values["attempted_batches"] == skip_at
        trainer.optimizer._is_overflow = skip
        if not skip:
            return native_step(*args, **kwargs)

    monkeypatch.setattr(trainer.optimizer, "step", step)


@pytest.mark.parametrize("skip_at", [2, 13])
def test_native_skipped_optimizer_attempt_keeps_exact_resume(tmp_path, monkeypatch, skip_at):
    baseline = trainer_at(tmp_path / "skip_baseline")
    inject_one_scaler_skip(baseline, monkeypatch, skip_at)
    baseline.run(None, None)
    expected_model = deepcopy(baseline.accelerator.unwrap_model(baseline.model).state_dict())
    expected_optimizer = deepcopy(baseline.optimizer.state_dict())
    expected_scheduler = deepcopy(baseline.lr_scheduler.state_dict())
    expected_rng = rng_receipt()
    paused = trainer_at(tmp_path / "skip_resumed")
    inject_one_scaler_skip(paused, monkeypatch, skip_at)
    paused.run(3, None)
    assert paused.recovery.values["attempted_batches"] == (4 if skip_at == 2 else 3)
    first_samples = list(paused.seen)
    resumed = trainer_at(tmp_path / "skip_resumed", seed=999, config=paused.config)
    resumed.resume("auto")
    inject_one_scaler_skip(resumed, monkeypatch, skip_at)
    resumed.run(None, None)
    assert first_samples + resumed.seen == baseline.seen
    assert_same(expected_model, resumed.accelerator.unwrap_model(resumed.model).state_dict())
    assert_same(expected_optimizer, resumed.optimizer.state_dict())
    assert_same(expected_scheduler, resumed.lr_scheduler.state_dict())
    assert rng_receipt() == expected_rng
    assert resumed.global_step == resumed.recovery.values["attempted_batches"] == 14
    assert resumed.recovery.values["completed_updates"] == 13


@pytest.mark.parametrize("pause_at", [1, 3, 9])
def test_presentation_stop_with_real_scaler_skips_keeps_exact_resume(tmp_path, pause_at):
    baseline = presentation_trainer_at(tmp_path / "baseline")
    result = baseline.run(None, None)
    assert result["exit_code"] == 0
    assert result["budget_criterion"] == "spectrum_presentations"
    assert result["examples_consumed"] == result["target_presentations"] == 26
    assert result["completed_updates"] == 11
    assert result["amp_skipped_batches"] == 2
    assert baseline.optimizer.step_was_skipped
    assert baseline.global_step == result["attempted_batches"] == 13
    assert baseline.lr_scheduler.scheduler.last_epoch == 11
    expected_model = deepcopy(baseline.model.state_dict())
    expected_optimizer = deepcopy(baseline.optimizer.state_dict())
    expected_scheduler = deepcopy(baseline.lr_scheduler.state_dict())
    expected_scaler = deepcopy(baseline.accelerator.scaler.state_dict())
    expected_rng = rng_receipt()
    paused = presentation_trainer_at(tmp_path / "resumed")
    assert paused.run(pause_at, None)["exit_code"] == 75
    first_samples = list(paused.seen)
    resumed = presentation_trainer_at(tmp_path / "resumed", seed=999, config=paused.config)
    resumed.resume("auto")
    assert resumed.run(None, None)["exit_code"] == 0
    assert first_samples + resumed.seen == baseline.seen
    assert len(baseline.seen) == 26
    assert_same(expected_model, resumed.model.state_dict())
    assert_same(expected_optimizer, resumed.optimizer.state_dict())
    assert_same(expected_scheduler, resumed.lr_scheduler.state_dict())
    assert_same(expected_scaler, resumed.accelerator.scaler.state_dict())
    assert rng_receipt() == expected_rng
    progress = [
        json.loads(line)
        for line in (tmp_path / "resumed" / "progress.jsonl").read_text().splitlines()
    ]
    assert progress[-1]["examples_consumed"] == 26
    assert progress[-1]["amp_skipped_batches"] == 2
    assert progress[-1]["target_updates"] == 13


def test_resume_completed_presentation_target_does_no_training(tmp_path, monkeypatch):
    completed = presentation_trainer_at(tmp_path / "completed")
    completed.run(None, None)
    resumed = presentation_trainer_at(tmp_path / "completed", seed=999, config=completed.config)
    resumed.resume("auto")
    before = deepcopy(resumed.recovery.values)
    model = deepcopy(resumed.model.state_dict())
    optimizer = deepcopy(resumed.optimizer.state_dict())
    scheduler = deepcopy(resumed.lr_scheduler.state_dict())
    scaler = deepcopy(resumed.accelerator.scaler.state_dict())
    rng = rng_receipt()

    def extra_training():
        raise AssertionError("Completed presentation budget invoked native training")

    monkeypatch.setattr(resumed, "train", extra_training)
    assert resumed.run(None, None)["exit_code"] == 0
    assert resumed.seen == []
    assert_same(before, resumed.recovery.values)
    assert_same(model, resumed.model.state_dict())
    assert_same(optimizer, resumed.optimizer.state_dict())
    assert_same(scheduler, resumed.lr_scheduler.state_dict())
    assert_same(scaler, resumed.accelerator.scaler.state_dict())
    assert rng_receipt() == rng


@pytest.mark.parametrize("target", [0, -2, True, 2.0, 3])
def test_invalid_presentation_budget_is_rejected(tmp_path, target):
    config = tiny_config(tmp_path / "invalid")
    config.recovery.target_presentations = target
    with pytest.raises(ValueError, match="Presentation target"):
        validate_training_budget(config)


def test_presentation_budget_option_is_required(tmp_path):
    config = tiny_config(tmp_path / "missing")
    del config.recovery.target_presentations
    with pytest.raises(ConfigAttributeError, match="target_presentations"):
        validate_training_budget(config)


def test_partial_batch_rejected_before_consumption_and_optimizer_work(tmp_path):
    config = tiny_config(tmp_path / "partial")
    config.train_batch_size = 4
    config.recovery.target_presentations = 28
    trainer = trainer_at(tmp_path / "partial", config=config)
    with pytest.raises(ValueError, match="complete native batches"):
        trainer.run(None, None)
    assert trainer.recovery.values["examples_consumed"] == 0
    assert trainer.recovery.values["attempted_batches"] == 0
    assert trainer.recovery.values["completed_updates"] == 0
    assert trainer.seen == []


def test_presentation_budget_is_bound_to_checkpoint_provenance(tmp_path):
    config = tiny_config(tmp_path / "binding")
    receipt = {
        "residues": {},
        "config_fingerprint": "fixture",
        "validation_groups": {},
        "training": {"files": []},
        "validation": {"files": []},
    }
    update_budget = provenance(config, receipt)
    config.recovery.target_presentations = 26
    presentation_budget = provenance(config, receipt)
    assert update_budget["configuration"] == presentation_budget["configuration"]
    assert update_budget["training_budget"]["budget_criterion"] == "successful_optimizer_updates"
    assert presentation_budget["training_budget"]["target_presentations"] == 26
    store = CheckpointStore(tmp_path / "bound_state", presentation_budget)

    def writer(folder):
        (folder / "native_state.bin").write_bytes(b"fixture state")

    store.save(writer, 0)
    with pytest.raises(ValueError, match="changed"):
        CheckpointStore(store.root, update_budget).load("auto")


def test_wall_checkpoint_does_not_select_stale_validation(tmp_path):
    trainer = trainer_at(tmp_path / "stale")
    trainer.config.checkpoint_metric = "valid_loss"
    trainer.best_checkpoint_metric = 0.5
    trainer.last_validation_metric = 0.1
    trainer.recovery.values["completed_updates"] = 4
    trainer.recovery.values["last_validated_step"] = 0
    assert not trainer.check_if_best_checkpoint()
    assert trainer.best_checkpoint_metric == 0.5
    trainer.recovery.values["last_validated_step"] = 4
    assert trainer.check_if_best_checkpoint()
    assert trainer.best_checkpoint_metric == 0.1


@pytest.mark.parametrize("fail_replay", [False, True])
def test_peek_at_epoch_end_preserves_all_recovery_state(tmp_path, monkeypatch, fail_replay):
    trainer = trainer_at(tmp_path / "epoch_end")
    trainer.run(10, None)
    trainer.restore_running_loss = True
    trainer.recovery.resume_rng = capture_rng()
    before_values = deepcopy(trainer.recovery.values)
    before_resume_rng = deepcopy(trainer.recovery.resume_rng)
    before_rng = rng_receipt()
    before_epoch = trainer.epoch
    before_running_loss = trainer.running_loss
    if fail_replay:
        native_replay = trainer.train_dataloader.replay

        def replay():
            iterator, _ = native_replay()
            iterator.close()
            raise ValueError("verification replay failed")

        monkeypatch.setattr(trainer.train_dataloader, "replay", replay)
        with pytest.raises(ValueError, match="verification replay failed"):
            trainer.peek_next_batch()
    else:
        assert trainer.peek_next_batch()["next_batch_rows"] == 2
    assert_same(before_values, trainer.recovery.values)
    assert_same(before_resume_rng, trainer.recovery.resume_rng)
    assert rng_receipt() == before_rng
    assert trainer.epoch == before_epoch
    assert trainer.running_loss == before_running_loss
    assert trainer.restore_running_loss is True
