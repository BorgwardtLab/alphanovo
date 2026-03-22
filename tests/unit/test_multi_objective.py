"""Tests for multi-objective training integration."""

from unittest.mock import patch

import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo


def _mo_config(
    *,
    enabled=True,
    contrastive=True,
    fragment_annotation=True,
    precursor_mass=True,
    charge_prediction=True,
    masked_peak=True,
    precursor_detection=False,
):
    """Build a multi-objective config dict for testing."""
    return {
        "enabled": enabled,
        "stage2_start_fraction": 0.8,
        "contrastive": {"enabled": contrastive, "proj_dim": 8, "peptide_encoder_layers": 1},
        "fragment_annotation": {"enabled": fragment_annotation, "noise_weight": 0.1},
        "precursor_mass": {
            "enabled": precursor_mass,
            "n_bins": 16,
            "min_mass": 300.0,
            "max_mass": 5000.0,
            "sigma": 10.0,
            "trim_fraction": 0.9,
        },
        "charge_prediction": {"enabled": charge_prediction},
        "masked_peak": {"enabled": masked_peak, "mask_ratio": 0.5, "ema_decay": 0.999},
        "kendall_weighting": {"enabled": True},
        "precursor_detection": {
            "enabled": precursor_detection,
            "n_queries": 2,
            "n_layers": 1,
            "n_bins": 16,
            "min_mz": 300.0,
            "max_mz": 2000.0,
            "hl_gauss_sigma": 5.0,
            "confidence_threshold": 0.5,
            "loss_weight": 0.1,
            "no_object_weight": 0.1,
        },
    }


@pytest.fixture
def create_annotated_test_batch(create_test_batch):
    """Create a test batch with fragment annotation fields."""

    def _create(batch_size=2, n_peaks=100):
        batch = create_test_batch(batch_size=batch_size, n_peaks=n_peaks)
        n_peaks_padded = batch["spectra"].shape[1]
        batch["fragment_types"] = torch.full((batch_size, n_peaks_padded), 255, dtype=torch.long)
        batch["fragment_types"][:, :3] = 98
        batch["fragment_types"][:, 3:6] = 121
        batch["fragment_charges"] = torch.ones(batch_size, n_peaks_padded, dtype=torch.long)
        batch["fragment_numbers"] = torch.ones(batch_size, n_peaks_padded, dtype=torch.long)
        return batch

    return _create


@pytest.fixture
def mo_model(tiny_model_kwargs, mock_trainer):
    """Create a tiny AlphaNovo model with multi-objective enabled."""
    model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": _mo_config()})
    model._trainer = mock_trainer
    model.trainer.estimated_stepping_batches = 1000
    model.trainer.global_step = 0
    return model


class TestMultiObjectiveDisabled:
    def test_no_extra_modules(self, tiny_model_kwargs, mock_trainer):
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": None})
        model._trainer = mock_trainer
        assert not model._mo_enabled
        assert not hasattr(model, "loss_weighter")
        assert not hasattr(model, "peptide_encoder")

    def test_disabled_flag(self, tiny_model_kwargs, mock_trainer):
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": _mo_config(enabled=False)})
        model._trainer = mock_trainer
        assert not model._mo_enabled

    def test_training_step_returns_ce_loss(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": None})
        model._trainer = mock_trainer
        batch = create_test_batch(batch_size=2)
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad


class TestMultiObjectiveEnabled:
    def test_modules_created(self, mo_model):
        assert mo_model._mo_enabled
        assert hasattr(mo_model, "loss_weighter")
        assert hasattr(mo_model, "peptide_encoder")
        assert hasattr(mo_model, "contrastive_loss")
        assert hasattr(mo_model, "fragment_annotation_head")
        assert hasattr(mo_model, "precursor_mass_head")
        assert hasattr(mo_model, "charge_head")
        assert hasattr(mo_model, "masked_peak_predictor")
        assert hasattr(mo_model, "ema_encoder")

    def test_training_step_scalar_with_grad(self, mo_model, create_annotated_test_batch):
        batch = create_annotated_test_batch(batch_size=2)
        loss = mo_model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_individual_losses_logged(self, mo_model, create_annotated_test_batch):
        batch = create_annotated_test_batch(batch_size=2)
        logged = {}
        original_log = mo_model.log

        def capture_log(name, value, **kwargs):
            logged[name] = value

        mo_model.log = capture_log
        mo_model.training_step(batch)
        mo_model.log = original_log

        assert "train/ce_loss" in logged
        assert "train/contrastive" in logged
        assert "train/fragment_annotation" in logged
        assert "train/precursor_mass" in logged
        assert "train/charge_prediction" in logged
        assert "train/masked_peak" in logged

    def test_ema_updated(self, mo_model, create_annotated_test_batch):
        batch = create_annotated_test_batch(batch_size=2)
        ema_params_before = [p.clone() for p in mo_model.ema_encoder.ema_model.parameters()]

        loss = mo_model.training_step(batch)
        loss.backward()

        with torch.no_grad():
            for p in mo_model.encoder.parameters():
                if p.grad is not None:
                    p.add_(-0.01 * p.grad)

        mo_model.on_train_batch_end(loss, batch, 0)

        changed = False
        for before, after in zip(ema_params_before, mo_model.ema_encoder.ema_model.parameters(), strict=False):
            if not torch.equal(before, after):
                changed = True
                break

        assert changed

    def test_kendall_weighting_not_simple_sum(self, mo_model, create_annotated_test_batch):
        batch = create_annotated_test_batch(batch_size=2)
        logged = {}

        def capture_log(name, value, **kwargs):
            logged[name] = value

        mo_model.log = capture_log
        total_loss = mo_model.training_step(batch)

        individual_sum = logged["train/ce_loss"]
        for k, v in logged.items():
            if k.startswith("train/") and k not in {"train/ce_loss", "train/train_teacher_forcing_loss"}:
                individual_sum = individual_sum + v

        assert not torch.isclose(total_loss.detach(), individual_sum, atol=1e-6)

    def test_fragment_loss_uses_batch_annotations(self, mo_model, create_annotated_test_batch):
        """Fragment annotation loss reads directly from batch, not gt_tokens."""
        batch = create_annotated_test_batch(batch_size=2)
        memories = torch.randn(2, 101, mo_model.dim_model)
        mem_masks = torch.zeros(2, 101, dtype=torch.bool)
        encoder_mz = torch.rand(2, 101) * 1000
        gt_tokens = batch["gt_tokens"]
        precursors = batch["precursors"]
        logits = torch.randn(2, gt_tokens.shape[1], mo_model.decoder.aa_encoder.num_embeddings)

        losses = mo_model._compute_multi_objective_losses(
            batch, memories, mem_masks, encoder_mz, gt_tokens, precursors, logits
        )
        assert "fragment_annotation" in losses
        assert losses["fragment_annotation"].dim() == 0


class TestPrecursorDetectionStage2:
    def test_not_computed_before_threshold(self, tiny_model_kwargs, mock_trainer, create_annotated_test_batch):
        config = _mo_config(
            contrastive=False,
            fragment_annotation=False,
            precursor_mass=False,
            charge_prediction=False,
            masked_peak=False,
            precursor_detection=True,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        model.trainer.estimated_stepping_batches = 1000

        batch = create_annotated_test_batch(batch_size=2)
        memories = torch.randn(2, 101, model.dim_model)
        mem_masks = torch.zeros(2, 101, dtype=torch.bool)
        encoder_mz = torch.rand(2, 101) * 1000
        gt_tokens = batch["gt_tokens"]
        precursors = batch["precursors"]
        logits = torch.randn(2, gt_tokens.shape[1], model.decoder.aa_encoder.num_embeddings)

        with patch.object(type(model), "global_step", new_callable=lambda: property(lambda s: 100)):
            losses = model._compute_multi_objective_losses(
                batch, memories, mem_masks, encoder_mz, gt_tokens, precursors, logits
            )

        assert "precursor_detection" not in losses

    def test_computed_after_threshold(self, tiny_model_kwargs, mock_trainer, create_annotated_test_batch):
        config = _mo_config(
            contrastive=False,
            fragment_annotation=False,
            precursor_mass=False,
            charge_prediction=False,
            masked_peak=False,
            precursor_detection=True,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        model.trainer.estimated_stepping_batches = 1000

        batch = create_annotated_test_batch(batch_size=2)
        memories = torch.randn(2, 101, model.dim_model)
        mem_masks = torch.zeros(2, 101, dtype=torch.bool)
        encoder_mz = torch.rand(2, 101) * 1000
        gt_tokens = batch["gt_tokens"]
        precursors = batch["precursors"]
        logits = torch.randn(2, gt_tokens.shape[1], model.decoder.aa_encoder.num_embeddings)

        with patch.object(type(model), "global_step", new_callable=lambda: property(lambda s: 900)):
            losses = model._compute_multi_objective_losses(
                batch, memories, mem_masks, encoder_mz, gt_tokens, precursors, logits
            )

        assert "precursor_detection" in losses
        assert losses["precursor_detection"].dim() == 0


class TestSelectiveLosses:
    def test_only_contrastive(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        config = _mo_config(
            contrastive=True,
            fragment_annotation=False,
            precursor_mass=False,
            charge_prediction=False,
            masked_peak=False,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        model.trainer.estimated_stepping_batches = 1000

        batch = create_test_batch(batch_size=2)
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad
        assert not hasattr(model, "charge_head")
        assert not hasattr(model, "masked_peak_predictor")
