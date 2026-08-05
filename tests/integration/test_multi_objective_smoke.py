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
    assert cfg.model.varlen is True
    assert cfg.model.precursor_encoding.encoder_pseudo_peak is True
    assert cfg.model.precursor_encoding.encoder_pseudo_peak_charge2 is True
    assert cfg.augmentation.enabled is True
    assert cfg.augmentation.peak_mask_mode == "uniform"
    assert cfg.augmentation.peak_mask_prob == 0.2
    assert cfg.training.max_epochs == 15
    assert cfg.training.max_steps == 58020
    assert cfg.training.accumulate_grad_batches == 2
    assert cfg.training.checkpoint.save_top_k == 5
    assert cfg.training.multi_objective.enabled is True
    assert cfg.training.multi_objective.contrastive.enabled is False
    assert cfg.training.multi_objective.fragment_annotation.enabled is True
    assert cfg.training.multi_objective.fragment_annotation.retrieval_enabled is True
    assert cfg.training.multi_objective.composition.enabled is True
    assert cfg.training.multi_objective.composition.weight == 0.2


def test_peak_mask_ablation_presets_are_matched(hydra_config):
    uniform = hydra_config(overrides=["augmentation=noise"])
    intensity_aware = hydra_config(overrides=["augmentation=intensity_aware"])
    annotation_aware = hydra_config(overrides=["augmentation=annotation_aware"])

    assert uniform.augmentation.peak_mask_mode == "uniform"
    assert uniform.augmentation.peak_mask_prob == 0.2
    assert intensity_aware.augmentation.peak_mask_mode == "intensity_aware"
    assert intensity_aware.augmentation.peak_mask_prob is None
    assert intensity_aware.augmentation.peak_mask_target_keep_rate == 0.8
    assert list(intensity_aware.augmentation.peak_mask_intensity_bin_edges) == [
        1e-6,
        0.005,
        0.01,
        0.02,
        0.05,
        0.1,
        0.2,
        0.5,
    ]
    assert list(intensity_aware.augmentation.peak_mask_intensity_keep_probs) == [
        0.170,
        0.170,
        0.261,
        0.346,
        0.477,
        0.622,
        0.740,
        0.839,
        0.903,
    ]
    assert intensity_aware.augmentation.peak_mask_noise_keep_probs is None

    assert annotation_aware.augmentation.peak_mask_mode == "annotation_aware"
    assert annotation_aware.augmentation.peak_mask_prob is None
    assert annotation_aware.augmentation.peak_mask_target_keep_rate == 0.8
    assert list(annotation_aware.augmentation.peak_mask_intensity_keep_probs) == [
        0.581,
        0.581,
        0.663,
        0.738,
        0.832,
        0.905,
        0.949,
        0.978,
        0.991,
    ]
    assert list(annotation_aware.augmentation.peak_mask_noise_keep_probs) == [
        0.184,
        0.184,
        0.264,
        0.338,
        0.451,
        0.572,
        0.666,
        0.751,
        0.814,
    ]

    for field in (
        "peak_mask_min_peaks",
        "intensity_noise_sigma",
        "mz_jitter_sigma_ppm",
        "precursor_mz_noise_sigma_ppm",
    ):
        assert uniform.augmentation[field] == intensity_aware.augmentation[field]
        assert uniform.augmentation[field] == annotation_aware.augmentation[field]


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
