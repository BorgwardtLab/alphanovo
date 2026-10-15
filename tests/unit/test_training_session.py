"""Training sessions restore real Lightning training and stream progress."""

import importlib
import json
import random
import signal
from datetime import timedelta
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
import torch.distributed as dist
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import OmegaConf
from torch.utils.data import IterableDataset, get_worker_info
from torchdata.stateful_dataloader import StatefulDataLoader

from alphanovo.dataset.arrow_dataset import StreamingDataset
from alphanovo.dataset.augmentation import AugmentationConfig
from alphanovo.model.datamodule import DeNovoDataModule, StreamingDataLoader
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.callbacks import SetEpoch
from alphanovo.utils.io import seed_worker
from tests.test_hf_streaming_dataset import _make_hf_split, _sample_shard_data_many


class SessionModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        with torch.no_grad():
            self.linear.weight.fill_(0.5)
            self.linear.bias.fill_(0.1)
        self.consumed = []
        self.consumed_batch_indices = []

    def training_step(self, batch, batch_idx):
        self.consumed.extend(batch.flatten().int().tolist())
        self.consumed_batch_indices.append(batch_idx)
        prediction = self.linear(batch)
        noise = torch.rand_like(prediction) + random.random() + float(np.random.rand())  # noqa: S311, NPY002
        return (prediction + noise - batch * 0.25).square().mean()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=0.05)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def on_save_checkpoint(self, checkpoint):
        checkpoint["test_consumed"] = self.consumed
        checkpoint["test_batch_indices"] = self.consumed_batch_indices


class HFSessionModel(SessionModel):
    def training_step(self, batch, batch_idx):
        return super().training_step(batch["spec_idx"].float().reshape(-1, 1), batch_idx)


class AugmentedSessionModel(HFSessionModel):
    def __init__(self):
        super().__init__()
        self.spectra = []
        self.precursors = []

    def training_step(self, batch, batch_idx):
        self.spectra.append(batch["spectra"].detach().cpu().clone())
        self.precursors.append(batch["precursors"].detach().cpu().clone())
        loss = super().training_step(batch, batch_idx)
        values = (batch["spectra"].sum(dim=(1, 2)) + batch["precursors"].sum(dim=1)) * 1e-3
        return loss + self.linear(values[:, None]).square().mean() * 1e-3

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["test_spectra"] = self.spectra
        checkpoint["test_precursors"] = self.precursors


class SignalSessionModel(SessionModel):
    def __init__(self, requested_signal, *, fail=False):
        super().__init__()
        self.requested_signal = requested_signal
        self.fail = fail

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)
        if batch_idx == 0 and self.global_rank == 0:
            signal.raise_signal(self.requested_signal)
            if self.fail:
                raise RuntimeError("Injected failure after signal request")
        return loss


class ValidatingSessionModel(AugmentedSessionModel):
    def __init__(self):
        super().__init__()
        self.validation_ids = []
        self.ended_epochs = []

    def validation_step(self, batch, batch_idx):
        self.validation_ids.extend(batch["spec_idx"].tolist())
        torch.rand(1)
        random.random()  # noqa: S311
        np.random.rand()  # noqa: NPY002

    def on_train_epoch_end(self):
        self.ended_epochs.append(self.current_epoch)
        torch.rand(1)
        random.random()  # noqa: S311
        np.random.rand()  # noqa: NPY002

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["test_validation_ids"] = self.validation_ids
        checkpoint["test_ended_epochs"] = self.ended_epochs


class PartialCheckpoint(pl.Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx == 0:
            trainer.save_checkpoint(Path(trainer.default_root_dir) / "partial.ckpt")


class StopAfterStep(pl.Callback):
    def __init__(self, step):
        self.step = step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step >= self.step:
            trainer.should_stop = True


def collate_hf_samples(samples):
    return {"spec_idx": torch.tensor([sample["spec_idx"] for sample in samples])}


class RankStream(IterableDataset):
    def __init__(self, num_workers=0):
        super().__init__()
        self.cursor = 0
        self.num_workers = num_workers

    def __len__(self):
        return 12 * max(1, self.num_workers)

    def __iter__(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        workers = worker.num_workers if worker is not None else 1
        while self.cursor < 12:
            index = self.cursor
            self.cursor += 1
            yield torch.tensor([float(index * workers + worker_id + 100 * rank)])

    def state_dict(self):
        return {"cursor": self.cursor, "rank": dist.get_rank() if dist.is_initialized() else 0}

    def load_state_dict(self, state):
        rank = dist.get_rank() if dist.is_initialized() else 0
        if state["rank"] != rank:
            raise ValueError("Stream snapshot belongs to a different rank.")
        self.cursor = state["cursor"]


@pytest.fixture
def session_config(tmp_path):
    return OmegaConf.create(
        {
            "model": {"dropout": 0.1},
            "data": {"dataset_type": "streaming", "version": "tiny"},
            "augmentation": {"enabled": True},
            "preprocessing": {"n_peaks": 10},
            "inference": {"precursor_mass_tol": 20.0},
            "optimizer": {"lr": 0.05},
            "loaders": {"train_batch_size": 1, "num_workers": 0},
            "compute": {"accelerator": "cpu", "devices": 1, "num_nodes": 1},
            "debug": {"limit_train_batches": 1.0},
            "training": {
                "max_steps": 4,
                "accumulate_grad_batches": 2,
                "resume_from_checkpoint": "auto",
                "checkpoint": {"model_save_folder_path": str(tmp_path / "checkpoints")},
                "session": {
                    "enabled": True,
                    "session_seconds": None,
                    "session_steps": 2,
                    "require_resume": False,
                    "verify_restoration": True,
                },
            },
            "logs": {"path": str(tmp_path)},
        }
    )


def run_session(
    config,
    checkpoint=None,
    *,
    stream=False,
    hf_split=None,
    periodic=False,
    requested_signal=None,
    fail=False,
    partial=False,
    augmented_split=None,
    stop_step=None,
    validation=False,
    validation_checkpoint=False,
):
    module = importlib.import_module("alphanovo.runtime.resume")
    callback = module.TrainingSession(config)
    distributed = config.compute.devices > 1
    strategy = "auto"
    if distributed:
        strategy = DDPStrategy(
            start_method="fork" if config.compute.accelerator == "cpu" else "spawn",
            process_group_backend="gloo" if config.compute.accelerator == "cpu" else "nccl",
            timeout=timedelta(seconds=30),
            find_unused_parameters=False,
        )
    callbacks = [SetEpoch(), callback]
    if stop_step is not None:
        callbacks.append(StopAfterStep(stop_step))
    if partial:
        callbacks.append(PartialCheckpoint())
    if periodic:
        callbacks.append(
            ModelCheckpoint(
                dirpath=config.training.checkpoint.model_save_folder_path,
                filename="periodic-{step:06d}",
                auto_insert_metric_name=False,
                every_n_train_steps=2,
                save_top_k=-1,
                save_on_train_epoch_end=False,
            )
        )
    if validation_checkpoint:
        callbacks.append(
            ModelCheckpoint(
                dirpath=config.training.checkpoint.model_save_folder_path,
                filename="validation-{step:06d}",
                auto_insert_metric_name=False,
                every_n_epochs=1,
                save_top_k=-1,
                save_on_train_epoch_end=False,
            )
        )
    trainer = pl.Trainer(
        accelerator=config.compute.accelerator,
        devices=config.compute.devices,
        strategy=strategy,
        max_steps=config.training.max_steps,
        max_epochs=-1,
        accumulate_grad_batches=config.training.accumulate_grad_batches,
        callbacks=callbacks,
        logger=False,
        enable_checkpointing=periodic or validation_checkpoint,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=config.logs.path,
    )
    if augmented_split is not None:
        model = ValidatingSessionModel() if validation else AugmentedSessionModel()
        augmentation = AugmentationConfig(
            enabled=True,
            peak_mask_prob=0.3,
            peak_mask_min_peaks=2,
            intensity_noise_sigma=0.1,
            mz_jitter_sigma_ppm=5.0,
            precursor_mz_noise_sigma_ppm=2.5,
        )
        datamodule = DeNovoDataModule(
            train_paths=str(augmented_split),
            valid_paths=str(augmented_split) if validation else None,
            dataset_type="streaming",
            alphabet=Alphabet(),
            precursor_match_mode="ppm",
            train_batch_size=2,
            eval_batch_size=2,
            is_preprocessed=True,
            shuffle_train=True,
            hf_shuffle_buffer_size=3,
            n_workers=config.loaders.num_workers,
            augmentation_config=augmentation,
        )
        trainer.fit(model, datamodule=datamodule, ckpt_path=checkpoint, weights_only=False)
        return trainer, model
    if requested_signal is not None:
        model = SignalSessionModel(requested_signal, fail=fail)
    else:
        model = HFSessionModel() if hf_split is not None else SessionModel()
    if hf_split is not None:
        dataset = StreamingDataset(hf_split, is_preprocessed=True, shuffle=False, shuffle_buffer_size=3, seed=42)
    else:
        dataset = (
            RankStream(config.loaders.num_workers)
            if distributed or stream
            else torch.arange(12, dtype=torch.float32).reshape(-1, 1)
        )
    loader_options = {"collate_fn": collate_hf_samples} if hf_split is not None else {}
    loader_class = StreamingDataLoader if hf_split is not None else StatefulDataLoader
    loader = loader_class(
        dataset, batch_size=1, num_workers=config.loaders.num_workers, worker_init_fn=seed_worker, **loader_options
    )
    trainer.fit(model, train_dataloaders=loader, ckpt_path=checkpoint, weights_only=False)
    return trainer, model


@pytest.mark.parametrize("move_output_directory", [False, True])
def test_two_sessions_match_uninterrupted_optimizer_scheduler_rng_and_stream(
    session_config, tmp_path, move_output_directory
):
    baseline_config = OmegaConf.create(OmegaConf.to_container(session_config, resolve=True))
    baseline_config.logs.path = str(tmp_path / "baseline")
    baseline_config.training.checkpoint.model_save_folder_path = str(tmp_path / "baseline" / "checkpoints")
    baseline_config.training.session.session_steps = None
    pl.seed_everything(42)
    baseline_trainer, baseline_model = run_session(baseline_config)
    pl.seed_everything(42)
    first_trainer, first_model = run_session(session_config)
    assert first_trainer.global_step == 2
    checkpoint_path = tmp_path / "checkpoints" / "last.ckpt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["global_step"] == 2
    assert len(checkpoint["alphanovo_training_session"]["rank_states"]) == 1
    assert checkpoint["alphanovo_training_session"]["rank_states"][0]["loader_states"]
    proof_paths = [tmp_path / "resume.jsonl"]
    if move_output_directory:
        session_config.logs.path = str(tmp_path / "continued")
        session_config.training.checkpoint.model_save_folder_path = str(tmp_path / "continued/checkpoints")
        proof_paths.append(tmp_path / "continued/resume.jsonl")
    session_config.training.session.require_resume = True
    session_config.training.resume_from_checkpoint = str(checkpoint_path)
    pl.seed_everything(999)
    resumed_trainer, resumed_model = run_session(session_config, str(checkpoint_path))
    assert resumed_trainer.global_step == baseline_trainer.global_step == 4
    assert first_model.consumed == [0, 1, 2, 3]
    assert resumed_model.consumed == [4, 5, 6, 7]
    assert baseline_model.consumed == first_model.consumed + resumed_model.consumed
    for name, value in baseline_model.state_dict().items():
        torch.testing.assert_close(resumed_model.state_dict()[name], value, rtol=0, atol=0)
    expected_optimizer = baseline_trainer.optimizers[0].state_dict()
    actual_optimizer = resumed_trainer.optimizers[0].state_dict()
    assert actual_optimizer["param_groups"] == expected_optimizer["param_groups"]
    for key, state in expected_optimizer["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(actual_optimizer["state"][key][name], value, rtol=0, atol=0)
    assert (
        resumed_trainer.lr_scheduler_configs[0].scheduler.state_dict()
        == baseline_trainer.lr_scheduler_configs[0].scheduler.state_dict()
    )
    final_checkpoint = torch.load(
        Path(session_config.training.checkpoint.model_save_folder_path) / "last.ckpt",
        map_location="cpu",
        weights_only=False,
    )
    assert (
        final_checkpoint["alphanovo_training_session"]["config_digest"]
        == checkpoint["alphanovo_training_session"]["config_digest"]
    )
    records = [json.loads(line) for path in proof_paths for line in path.read_text().splitlines()]
    starts = [record for record in records if record["event"] == "train_start"]
    stops = [record for record in records if record["event"] == "train_end"]
    assert [record["global_step"] for record in starts] == [0, 2]
    assert [record["global_step"] for record in stops] == [2, 4]
    assert starts[1]["resumed"] is True
    assert starts[1]["restoration_verified"] is True
    assert starts[1]["digests"] == starts[1]["checkpoint_digests"]
    assert starts[1]["rank_state_count"] == 1
    assert starts[1]["loader_state_digest"]


def test_changed_scientific_config_is_rejected(session_config, tmp_path):
    run_session(session_config)
    session_config.model.dropout = 0.2
    with pytest.raises(ValueError, match="scientific config"):
        run_session(session_config, str(tmp_path / "checkpoints" / "last.ckpt"))


def test_resume_preserves_native_epochs_with_different_worker_batch_counts(session_config, tmp_path):
    data = _sample_shard_data_many(26)
    data["sequence"] = ["PEPTIDE"] * 26
    data["nAA"] = [7] * 26
    boundaries = ((0, 3), (3, 11), (11, 16), (16, 26))
    split = _make_hf_split(
        tmp_path,
        "changing_epoch_lengths",
        [{key: values[start:stop] for key, values in data.items()} for start, stop in boundaries],
    )
    probe = StreamingDataset(split, is_preprocessed=True, shuffle=True, shuffle_buffer_size=3, seed=42)
    lengths = []
    for epoch in range(3):
        probe.set_epoch(epoch)
        lengths.append(probe.loader_batch_count(batch_size=2, num_workers=2))
    assert lengths == [13, 13, 12]
    session_config.training.max_steps = 20
    session_config.loaders.num_workers = 2
    baseline_config = OmegaConf.create(OmegaConf.to_container(session_config, resolve=True))
    baseline_config.logs.path = str(tmp_path / "baseline")
    baseline_config.training.checkpoint.model_save_folder_path = str(tmp_path / "baseline/checkpoints")
    baseline_config.training.session.session_steps = None
    pl.seed_everything(42)
    run_session(baseline_config, augmented_split=split)
    baseline = torch.load(tmp_path / "baseline/checkpoints/last.ckpt", weights_only=False)
    pl.seed_everything(42)
    run_session(session_config, augmented_split=split)
    path = tmp_path / "checkpoints/last.ckpt"
    first = torch.load(path, weights_only=False)
    session_config.training.session.session_steps = None
    session_config.training.session.require_resume = True
    pl.seed_everything(999)
    run_session(session_config, str(path), augmented_split=split)
    resumed = torch.load(path, weights_only=False)
    assert first["test_consumed"] + resumed["test_consumed"] == baseline["test_consumed"]
    assert resumed["alphanovo_training_session"]["digests"] == baseline["alphanovo_training_session"]["digests"]
    assert baseline["alphanovo_training_session"]["epoch_finished"] is True
    assert resumed["alphanovo_training_session"]["epoch_finished"] is True


def test_changed_inference_settings_are_rejected(session_config, tmp_path):
    run_session(session_config)
    session_config.inference.precursor_mass_tol *= 2
    with pytest.raises(ValueError, match="scientific config"):
        run_session(session_config, str(tmp_path / "checkpoints/last.ckpt"))


def test_changed_debug_training_limit_is_rejected(session_config, tmp_path):
    run_session(session_config)
    session_config.debug.limit_train_batches = 0.5
    with pytest.raises(ValueError, match="scientific config"):
        run_session(session_config, str(tmp_path / "checkpoints" / "last.ckpt"))


def test_required_resume_without_checkpoint_fails(session_config):
    session_config.training.session.require_resume = True
    with pytest.raises(RuntimeError, match="require_resume"):
        run_session(session_config)


def test_bounded_session_rejects_in_memory_data_before_training(session_config):
    session_config.data.dataset_type = "in_memory"
    module = importlib.import_module("alphanovo.runtime.resume")
    with pytest.raises(ValueError, match=r"Bounded training sessions require data\.dataset_type='streaming'"):
        module.TrainingSession(session_config)


def test_tampered_optimizer_state_fails_restoration_verification(session_config, tmp_path):
    run_session(session_config)
    path = tmp_path / "checkpoints" / "last.ckpt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["optimizer_states"][0]["state"][0]["exp_avg"].add_(1)
    torch.save(checkpoint, path)
    with pytest.raises(RuntimeError, match=r"optimizer.*restoration"):
        run_session(session_config, str(path))


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("session_steps", 0),
        ("session_seconds", -1),
        ("session_seconds", True),
        ("session_seconds", float("nan")),
        ("session_seconds", float("inf")),
    ],
)
def test_invalid_session_limits_fail(session_config, setting, value):
    session_config.training.session[setting] = value
    with pytest.raises(ValueError, match=setting):
        run_session(session_config)


def test_session_timer_stops_after_a_complete_optimizer_step(session_config):
    session_config.training.session.session_steps = None
    session_config.training.session.session_seconds = 1e-9
    trainer, model = run_session(session_config)
    assert trainer.global_step == 1
    assert model.consumed == [0, 1]


@pytest.mark.parametrize("requested_signal", [signal.SIGUSR1, signal.SIGUSR2])
def test_scheduler_signal_stops_at_optimizer_boundary_and_restores_handler(session_config, tmp_path, requested_signal):
    previous = signal.getsignal(requested_signal)
    native_calls = []

    def native_handler(signum, frame):
        native_calls.append(signum)

    signal.signal(requested_signal, native_handler)
    session_config.training.session.session_steps = None
    session_config.loaders.num_workers = 2
    try:
        trainer, model = run_session(session_config, stream=True, requested_signal=requested_signal)
        assert trainer.global_step == 1
        assert model.consumed == [0, 1]
        assert native_calls == []
        assert signal.getsignal(requested_signal) is native_handler
        checkpoint = torch.load(tmp_path / "checkpoints/last.ckpt", map_location="cpu", weights_only=False)
        assert checkpoint["epoch"] == 0
        assert checkpoint["global_step"] == 1
        records = [json.loads(line) for line in (tmp_path / "resume.jsonl").read_text().splitlines()]
        assert records[-1]["stop_reason"] == "signal"
        assert records[-1]["requested_signal"] == requested_signal.name
    finally:
        signal.signal(requested_signal, previous)


def test_scheduler_signal_handler_is_restored_after_training_failure(session_config):
    requested_signal = signal.SIGUSR1
    previous = signal.getsignal(requested_signal)
    native_calls = []

    def native_handler(signum, frame):
        native_calls.append(signum)

    signal.signal(requested_signal, native_handler)
    try:
        with pytest.raises(RuntimeError, match="Injected failure"):
            run_session(session_config, stream=True, requested_signal=requested_signal, fail=True)
        assert native_calls == []
        assert signal.getsignal(requested_signal) is native_handler
    finally:
        signal.signal(requested_signal, previous)


def test_rank_zero_signal_coordinates_ddp_stop_and_exact_resume(session_config, tmp_path):
    requested_signal = signal.SIGUSR1
    previous = signal.getsignal(requested_signal)

    def native_handler(signum, frame):
        raise AssertionError("Native immediate signal handler must not run")

    signal.signal(requested_signal, native_handler)
    session_config.compute.devices = 2
    session_config.loaders.num_workers = 2
    session_config.training.session.session_steps = None
    baseline_config = OmegaConf.create(OmegaConf.to_container(session_config, resolve=True))
    baseline_config.logs.path = str(tmp_path / "baseline")
    baseline_config.training.checkpoint.model_save_folder_path = str(tmp_path / "baseline/checkpoints")
    try:
        pl.seed_everything(42)
        run_session(baseline_config, stream=True)
        baseline = torch.load(tmp_path / "baseline/checkpoints/last.ckpt", map_location="cpu", weights_only=False)
        pl.seed_everything(42)
        run_session(session_config, stream=True, requested_signal=requested_signal)
        path = tmp_path / "checkpoints/last.ckpt"
        first = torch.load(path, map_location="cpu", weights_only=False)
        assert first["global_step"] == 1
        assert first["test_consumed"] == [0, 1]
        assert len(first["alphanovo_training_session"]["rank_states"]) == 2
        assert first["alphanovo_training_session"]["optimizer_boundary"] is True
        session_config.training.session.require_resume = True
        pl.seed_everything(999)
        run_session(session_config, str(path), stream=True)
        resumed = torch.load(path, map_location="cpu", weights_only=False)
        assert resumed["global_step"] == 4
        assert first["test_consumed"] + resumed["test_consumed"] == baseline["test_consumed"]
        assert resumed["alphanovo_training_session"]["digests"] == baseline["alphanovo_training_session"]["digests"]
        records = [json.loads(line) for line in (tmp_path / "resume.jsonl").read_text().splitlines()]
        ends = [record for record in records if record["event"] == "train_end"]
        assert ends[0]["stop_reason"] == "signal"
        assert ends[0]["requested_signal"] == "SIGUSR1"
    finally:
        signal.signal(requested_signal, previous)


def test_partial_accumulation_checkpoint_is_saved_but_rejected_for_resume(session_config, tmp_path):
    run_session(session_config, stream=True, partial=True)
    path = tmp_path / "partial.ckpt"
    partial = torch.load(path, map_location="cpu", weights_only=False)
    complete = torch.load(tmp_path / "checkpoints/last.ckpt", map_location="cpu", weights_only=False)
    assert partial["global_step"] == 0
    assert partial["alphanovo_training_session"]["optimizer_boundary"] is False
    assert complete["alphanovo_training_session"]["optimizer_boundary"] is True
    with pytest.raises(ValueError, match="gradient accumulation"):
        run_session(session_config, str(path), stream=True)


@pytest.mark.parametrize("devices", [1, 2])
def test_periodic_checkpoint_replays_accumulated_worker_batches_exactly(session_config, tmp_path, devices):
    session_config.compute.devices = devices
    session_config.loaders.num_workers = 2
    session_config.training.session.session_steps = None
    baseline_config = OmegaConf.create(OmegaConf.to_container(session_config, resolve=True))
    baseline_config.logs.path = str(tmp_path / "baseline")
    baseline_config.training.checkpoint.model_save_folder_path = str(tmp_path / "baseline/checkpoints")
    pl.seed_everything(42)
    run_session(baseline_config, stream=True)
    baseline = torch.load(tmp_path / "baseline/checkpoints/last.ckpt", map_location="cpu", weights_only=False)
    pl.seed_everything(42)
    run_session(session_config, stream=True, periodic=True)
    periodic_path = tmp_path / "checkpoints/periodic-000002.ckpt"
    periodic_checkpoint = torch.load(periodic_path, map_location="cpu", weights_only=False)
    assert periodic_checkpoint["global_step"] == 2
    assert periodic_checkpoint["epoch"] == 0
    session_config.training.session.require_resume = True
    pl.seed_everything(999)
    run_session(session_config, str(periodic_path), stream=True, periodic=True)
    resumed = torch.load(tmp_path / "checkpoints/last.ckpt", map_location="cpu", weights_only=False)
    assert resumed["global_step"] == 4
    assert periodic_checkpoint["test_consumed"] + resumed["test_consumed"] == baseline["test_consumed"]
    assert periodic_checkpoint["test_batch_indices"] + resumed["test_batch_indices"] == list(range(8))
    assert resumed["alphanovo_training_session"]["digests"] == baseline["alphanovo_training_session"]["digests"]


@pytest.fixture
def augmented_split(tmp_path):
    data = _sample_shard_data_many(40)
    data["sequence"] = ["PEPTIDE"] * 40
    data["nAA"] = [7] * 40
    data["mzs"] = [[100.0 + index, 200.0 + index, 300.0 + index, 400.0 + index] for index in range(40)]
    data["intensities"] = [[0.1, 0.2, 0.4, 0.8]] * 40
    shards = [{key: values[:20] for key, values in data.items()}, {key: values[20:] for key, values in data.items()}]
    return _make_hf_split(tmp_path, "augmented", shards)


@pytest.mark.parametrize("recovery", ["graceful", "periodic"])
@pytest.mark.parametrize(
    ("accelerator", "devices"),
    [
        ("cpu", 1),
        ("cpu", 2),
        pytest.param(
            "gpu",
            2,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or torch.cuda.device_count() < 2 or not dist.is_nccl_available(),
                reason="Two CUDA GPUs and NCCL required",
            ),
        ),
    ],
)
def test_shuffled_augmented_resume_is_exact_across_epoch_boundary(
    session_config, tmp_path, augmented_split, recovery, accelerator, devices
):
    session_config.training.max_steps = 12
    session_config.compute.accelerator = accelerator
    session_config.compute.devices = devices
    session_config.loaders.num_workers = 2
    session_config.training.session.session_steps = None
    baseline_config = OmegaConf.create(OmegaConf.to_container(session_config, resolve=True))
    baseline_config.logs.path = str(tmp_path / "baseline")
    baseline_config.training.checkpoint.model_save_folder_path = str(tmp_path / "baseline/checkpoints")
    pl.seed_everything(42)
    run_session(baseline_config, augmented_split=augmented_split)
    baseline = torch.load(tmp_path / "baseline/checkpoints/last.ckpt", map_location="cpu", weights_only=False)
    if recovery == "graceful":
        session_config.training.session.session_steps = 2
    pl.seed_everything(42)
    run_session(session_config, augmented_split=augmented_split, periodic=recovery == "periodic")
    checkpoint_path = tmp_path / "checkpoints" / ("last.ckpt" if recovery == "graceful" else "periodic-000002.ckpt")
    first = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    session_config.training.session.session_steps = None
    session_config.training.session.require_resume = True
    pl.seed_everything(999)
    run_session(session_config, str(checkpoint_path), augmented_split=augmented_split, periodic=recovery == "periodic")
    resumed = torch.load(tmp_path / "checkpoints/last.ckpt", map_location="cpu", weights_only=False)
    assert resumed["global_step"] == 12
    assert first["test_consumed"] + resumed["test_consumed"] == baseline["test_consumed"]
    for name in ("test_spectra", "test_precursors"):
        combined = first[name] + resumed[name]
        assert len(combined) == len(baseline[name])
        for actual, expected in zip(combined, baseline[name], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert resumed["alphanovo_training_session"]["digests"] == baseline["alphanovo_training_session"]["digests"]


@pytest.mark.parametrize(
    ("recovery", "validation"),
    [("graceful", False), ("periodic", False), ("graceful", True), ("periodic", True), ("validation", True)],
)
@pytest.mark.parametrize("workers", [0, 2])
def test_completed_epoch_resume_preserves_next_epochs_batches_rng_and_updates(
    session_config, tmp_path, augmented_split, workers, recovery, validation
):
    session_config.training.max_steps = 22
    session_config.loaders.num_workers = workers
    session_config.training.session.session_steps = 10 if recovery == "graceful" else None
    baseline_config = OmegaConf.create(OmegaConf.to_container(session_config, resolve=True))
    baseline_config.logs.path = str(tmp_path / "baseline")
    baseline_config.training.checkpoint.model_save_folder_path = str(tmp_path / "baseline/checkpoints")
    baseline_config.training.session.session_steps = None
    pl.seed_everything(42)
    seed_worker(0)
    run_session(baseline_config, augmented_split=augmented_split, validation=validation)
    baseline = torch.load(tmp_path / "baseline/checkpoints/last.ckpt", weights_only=False)
    pl.seed_everything(42)
    seed_worker(0)
    run_session(
        session_config,
        augmented_split=augmented_split,
        periodic=recovery == "periodic",
        validation=validation,
        validation_checkpoint=recovery == "validation",
    )
    name = "last.ckpt" if recovery == "graceful" else f"{recovery}-000010.ckpt"
    path = tmp_path / "checkpoints" / name
    first = torch.load(path, weights_only=False)
    assert first["global_step"] == 10
    assert first["epoch"] == (1 if recovery == "graceful" else 0)
    assert first["alphanovo_training_session"]["epoch_finished"] is (recovery == "graceful")
    assert first["alphanovo_training_session"]["validation_finished"] is (recovery == "validation")
    assert first["alphanovo_training_session"]["rank_states"][0]["loader_states"]
    session_config.training.session.session_steps = None
    session_config.training.session.require_resume = True
    pl.seed_everything(999)
    seed_worker(0)
    run_session(session_config, str(path), augmented_split=augmented_split, validation=validation)
    resumed = torch.load(tmp_path / "checkpoints/last.ckpt", weights_only=False)
    assert first["test_consumed"] + resumed["test_consumed"] == baseline["test_consumed"]
    assert first["test_batch_indices"] + resumed["test_batch_indices"] == baseline["test_batch_indices"]
    for name in ("test_spectra", "test_precursors"):
        for actual, expected in zip(first[name] + resumed[name], baseline[name], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert (
        first["alphanovo_training_session"]["config_digest"] == resumed["alphanovo_training_session"]["config_digest"]
    )
    assert resumed["alphanovo_training_session"]["digests"] == baseline["alphanovo_training_session"]["digests"]
    if validation:
        assert first["test_validation_ids"] + resumed["test_validation_ids"] == baseline["test_validation_ids"]
        assert first["test_ended_epochs"] + resumed["test_ended_epochs"] == baseline["test_ended_epochs"]
    for name in (
        "epoch_progress",
        "epoch_loop.batch_progress",
        "epoch_loop.scheduler_progress",
        "epoch_loop.automatic_optimization.optim_progress",
        "epoch_loop.state_dict",
    ):
        assert resumed["loops"]["fit_loop"][name] == baseline["loops"]["fit_loop"][name]


@pytest.mark.parametrize(
    "accelerator",
    [
        "cpu",
        pytest.param(
            "gpu",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or torch.cuda.device_count() < 2 or not dist.is_nccl_available(),
                reason="Two CUDA GPUs and NCCL required",
            ),
        ),
    ],
)
def test_unbounded_streaming_ddp_resume_restores_each_ranks_loader_and_updates(
    session_config, tmp_path, augmented_split, accelerator
):
    session_config.compute.accelerator = accelerator
    session_config.compute.devices = 2
    session_config.loaders.num_workers = 0
    session_config.training.session.enabled = False
    session_config.training.session.session_seconds = 1e-9
    baseline_config = OmegaConf.create(OmegaConf.to_container(session_config, resolve=True))
    baseline_config.logs.path = str(tmp_path / "baseline")
    baseline_config.training.checkpoint.model_save_folder_path = str(tmp_path / "baseline/checkpoints")
    pl.seed_everything(42)
    seed_worker(0)
    run_session(baseline_config, augmented_split=augmented_split)
    baseline = torch.load(tmp_path / "baseline/checkpoints/last.ckpt", weights_only=False)
    pl.seed_everything(42)
    seed_worker(0)
    run_session(session_config, augmented_split=augmented_split, stop_step=2)
    path = tmp_path / "checkpoints/last.ckpt"
    first = torch.load(path, weights_only=False)
    assert first["global_step"] == 2
    states = first["alphanovo_training_session"]["rank_states"]
    assert [state["rank"] for state in states] == [0, 1]
    assert [state["loader_states"][0]["dataset_state"]["iterable"]["identity"]["rank"] for state in states] == [0, 1]
    session_config.training.session.require_resume = True
    pl.seed_everything(999)
    seed_worker(0)
    run_session(session_config, str(path), augmented_split=augmented_split)
    resumed = torch.load(path, weights_only=False)
    assert resumed["global_step"] == baseline["global_step"] == 4
    assert first["test_consumed"] + resumed["test_consumed"] == baseline["test_consumed"]
    assert resumed["alphanovo_training_session"]["digests"] == baseline["alphanovo_training_session"]["digests"]


@pytest.mark.parametrize(
    "accelerator",
    [
        "cpu",
        pytest.param(
            "gpu",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or torch.cuda.device_count() < 2 or not dist.is_nccl_available(),
                reason="Two CUDA GPUs and NCCL required",
            ),
        ),
    ],
)
def test_distributed_resume_selects_each_ranks_stream_snapshot(session_config, tmp_path, accelerator):
    session_config.compute.accelerator = accelerator
    session_config.compute.devices = 2
    run_session(session_config)
    path = tmp_path / "checkpoints" / "last.ckpt"
    first = torch.load(path, map_location="cpu", weights_only=False)
    states = first["alphanovo_training_session"]["rank_states"]
    assert first["global_step"] == 2
    assert [state["rank"] for state in states] == [0, 1]
    assert [state["loader_states"][0]["dataset_state"] for state in states] == [
        {"cursor": 4, "rank": 0},
        {"cursor": 4, "rank": 1},
    ]
    assert first["test_consumed"] == [0, 1, 2, 3]
    assert first["test_batch_indices"] == [0, 1, 2, 3]
    assert [state["loader_states"][0]["_num_yielded"] for state in states] == [4, 4]
    session_config.training.session.require_resume = True
    run_session(session_config, str(path))
    resumed = torch.load(path, map_location="cpu", weights_only=False)
    states = resumed["alphanovo_training_session"]["rank_states"]
    assert resumed["global_step"] == 4
    assert [state["loader_states"][0]["dataset_state"] for state in states] == [
        {"cursor": 8, "rank": 0},
        {"cursor": 8, "rank": 1},
    ]
    assert resumed["test_consumed"] == [4, 5, 6, 7]
    assert resumed["test_batch_indices"] == [4, 5, 6, 7]
    assert [state["loader_states"][0]["_num_yielded"] for state in states] == [8, 8]


@pytest.mark.parametrize("workers", [0, 2])
def test_unsized_stream_resume_keeps_prefetched_samples(session_config, tmp_path, workers):
    session_config.loaders.num_workers = workers
    first_trainer, first_model = run_session(session_config, stream=True)
    path = tmp_path / "checkpoints" / "last.ckpt"
    assert first_trainer.global_step == 2
    assert first_model.consumed == [0, 1, 2, 3]
    session_config.training.session.require_resume = True
    resumed_trainer, resumed_model = run_session(session_config, str(path), stream=True)
    assert resumed_trainer.global_step == 4
    assert resumed_model.consumed == [4, 5, 6, 7]


@pytest.mark.parametrize("workers", [0, 2])
def test_hf_stream_session_resume_preserves_partial_epoch_with_set_epoch(session_config, tmp_path, workers):
    data = _sample_shard_data_many(12)
    data["sequence"] = ["PEPTIDE"] * 12
    data["nAA"] = [7] * 12
    shards = [{key: values[:6] for key, values in data.items()}, {key: values[6:] for key, values in data.items()}]
    split = _make_hf_split(tmp_path, "stream", shards)
    session_config.training.max_steps = 7
    session_config.training.accumulate_grad_batches = 1
    session_config.loaders.num_workers = workers
    session_config.training.session.session_steps = 3
    baseline_config = OmegaConf.create(OmegaConf.to_container(session_config, resolve=True))
    baseline_config.training.session.session_steps = None
    baseline_config.logs.path = str(tmp_path / "baseline")
    baseline_config.training.checkpoint.model_save_folder_path = str(tmp_path / "baseline" / "checkpoints")
    pl.seed_everything(42)
    baseline_trainer, baseline_model = run_session(baseline_config, hf_split=split)
    pl.seed_everything(42)
    first_trainer, first_model = run_session(session_config, hf_split=split)
    assert first_trainer.global_step == 3
    path = tmp_path / "checkpoints" / "last.ckpt"
    first = torch.load(path, map_location="cpu", weights_only=False)
    assert first["epoch"] == 0
    progress = first["loops"]["fit_loop"]["epoch_progress"]["current"]
    assert progress == {"ready": 1, "started": 1, "processed": 0, "completed": 0}
    session_config.training.session.session_steps = 4
    session_config.training.session.require_resume = True
    pl.seed_everything(999)
    resumed_trainer, resumed_model = run_session(session_config, str(path), hf_split=split)
    assert resumed_trainer.global_step == 7
    expected = [0, 1, 2, 3, 4, 5, 6] if workers == 0 else [0, 6, 1, 7, 2, 8, 3]
    assert first_model.consumed + resumed_model.consumed == expected
    assert first_model.consumed_batch_indices == [0, 1, 2]
    assert resumed_model.consumed_batch_indices == [3, 4, 5, 6]
    for name, value in baseline_model.state_dict().items():
        torch.testing.assert_close(resumed_model.state_dict()[name], value, rtol=0, atol=0)
    assert (
        resumed_trainer.lr_scheduler_configs[0].scheduler.state_dict()
        == baseline_trainer.lr_scheduler_configs[0].scheduler.state_dict()
    )
    resumed = torch.load(path, map_location="cpu", weights_only=False)
    assert resumed["epoch"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rng_restoration_accepts_rng_tensors_loaded_onto_cuda():
    module = importlib.import_module("alphanovo.runtime.resume")
    state = module._capture_rng()
    expected_cpu = torch.rand(3)
    expected_cuda = torch.rand(3, device="cuda")
    state["torch"] = state["torch"].cuda()
    state["cuda"] = [rng.cuda() for rng in state["cuda"]]
    module._restore_rng(state)
    torch.testing.assert_close(torch.rand(3), expected_cpu, rtol=0, atol=0)
    torch.testing.assert_close(torch.rand(3, device="cuda"), expected_cuda, rtol=0, atol=0)
