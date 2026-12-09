"""Smoke tests for the multi-objective training preset."""

import torch
from omegaconf import OmegaConf

from alphanovo.model.alphanovo import AlphaNovo


def _add_fragment_annotations(batch, alphabet) -> None:
    """Attach minimal valid fragment annotations to an in-memory test batch."""
    batch_size, n_peaks = batch["spectra"].shape[:2]
    batch["fragment_types"] = torch.full((batch_size, n_peaks), 255, dtype=torch.long)
    batch["fragment_charges"] = torch.full((batch_size, n_peaks), 255, dtype=torch.long)
    batch["fragment_numbers"] = torch.full((batch_size, n_peaks), 255, dtype=torch.long)

    batch["fragment_types"][:, :3] = 98
    batch["fragment_charges"][:, :3] = 1
    batch["fragment_types"][:, 3:6] = 121
    batch["fragment_charges"][:, 3:6] = 2

    for idx, token_row in enumerate(batch["gt_tokens"]):
        residue_count = int(
            ((token_row != alphabet.cls_idx) & (token_row != alphabet.eos_idx) & (token_row != alphabet.padding_idx))
            .sum()
            .item()
        )
        batch["fragment_numbers"][idx, :3] = 1
        batch["fragment_numbers"][idx, 3:6] = max(residue_count - 1, 1)


def test_default_config_uses_winning_multi_objective_setup(hydra_config):
    cfg = hydra_config()

    assert cfg.model.token_dropout == 0.2
    assert cfg.model.token_dropout_row_fraction == 0.5
    assert cfg.model.varlen == "auto"
    assert cfg.model.precursor_encoding.encoder_pseudo_peak is True
    assert cfg.model.precursor_encoding.encoder_pseudo_peak_charge2 is True
    assert cfg.augmentation.enabled is True
    assert cfg.augmentation.peak_mask_prob == 0.1
    assert cfg.model.context_conditioning.enabled is False
    assert cfg.training.max_epochs == 8
    assert cfg.training.max_steps == 115000
    assert cfg.training.accumulate_grad_batches == 1
    assert cfg.training.checkpoint.save_top_k == 5
    assert cfg.training.multi_objective.enabled is True
    assert cfg.training.multi_objective.contrastive.enabled is False
    assert cfg.training.multi_objective.fragment_annotation.enabled is True
    assert cfg.training.multi_objective.fragment_annotation.retrieval_enabled is True
    assert cfg.training.multi_objective.composition.enabled is True
    assert cfg.training.multi_objective.composition.weight == 0.2


def test_winning_multi_objective_losses_train_step_smoke(
    hydra_config,
    tiny_model_kwargs,
    mock_trainer,
    create_test_batch,
    alphabet,
    monkeypatch,
):
    cfg = hydra_config()
    mo_config = OmegaConf.to_container(cfg.training.multi_objective, resolve=True)
    mo_config["contrastive"]["peptide_encoder_layers"] = 1

    model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": mo_config})
    mock_trainer.estimated_stepping_batches = 1000
    mock_trainer.global_step = 0
    model._trainer = mock_trainer

    logged = {}

    def capture_log(name, value, **kwargs):
        logged[name] = value

    monkeypatch.setattr(model, "log", capture_log)
    batch = create_test_batch(batch_size=2)
    _add_fragment_annotations(batch, alphabet)

    loss = model.training_step(batch)

    assert loss.dim() == 0
    assert loss.requires_grad
    for key in (
        "train/fragment_ion",
        "train/fragment_charge",
        "train/fragment_open_set",
        "train/fragment_retrieval",
        "train/composition",
    ):
        assert key in logged
        assert torch.isfinite(logged[key])
