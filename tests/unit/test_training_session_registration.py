"""Register per-rank checkpoint restoration outside experiment presets."""

import lightning.pytorch as pl
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from alphanovo.runtime.mixins import SetupMixin
from alphanovo.runtime.resume import TrainingSession


@pytest.mark.parametrize(
    ("dataset_type", "enabled", "expected"),
    [("streaming", False, 1), ("streaming", True, 1), ("in_memory", False, 0)],
)
def test_training_session_registration_without_ablation_config(minimal_config, dataset_type, enabled, expected):
    minimal_config.data.dataset_type = dataset_type
    minimal_config.training.session.enabled = enabled
    setup = SetupMixin()
    setup.config = minimal_config
    setup.callbacks = []

    setup._setup_callbacks()

    sessions = [callback for callback in setup.callbacks if isinstance(callback, TrainingSession)]
    assert len(sessions) == expected
    assert "ablation" not in minimal_config


class _CheckpointModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def training_step(self, batch, batch_idx):
        return self.weight.square()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def test_periodic_checkpoint_files_remain_bounded(minimal_config, tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    minimal_config.training.checkpoint.model_save_folder_path = str(checkpoint_dir)
    minimal_config.training.checkpoint.every_n_train_steps = 1
    minimal_config.training.checkpoint.save_top_k = 3
    setup = SetupMixin()
    setup.config = minimal_config
    periodic, best = setup._create_checkpoint_callback()
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=4,
        logger=False,
        callbacks=[periodic],
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
    )

    trainer.fit(_CheckpointModel(), DataLoader(TensorDataset(torch.arange(8)), batch_size=1))
    checkpoints = list(checkpoint_dir.glob("*.ckpt"))

    assert sorted(path.name for path in checkpoints) == ["last.ckpt", "periodic-epoch00-step000004.ckpt"]
    assert best.monitor == "val/pep_recall"
    assert best.save_top_k == minimal_config.training.checkpoint.save_top_k
