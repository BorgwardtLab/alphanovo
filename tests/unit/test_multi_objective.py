"""Tests for multi-objective training integration."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.pooling import MaskedMeanPooler, QueryPooler


def _mo_config(
    *,
    enabled=True,
    contrastive=True,
    contrastive_pooling="cls",
    fragment_annotation=True,
    precursor_mass=True,
    charge_prediction=True,
    spectrum_consistency=True,
    precursor_detection=False,
):
    """Build a multi-objective config dict for testing."""
    return {
        "enabled": enabled,
        "stage2_start_fraction": 0.8,
        "contrastive": {
            "enabled": contrastive,
            "weight": 1.0,
            "proj_dim": 8,
            "peptide_encoder_layers": 1,
            "pooling": contrastive_pooling,
            "logit_bias_init": -2.71,
            "use_projection": True,
        },
        "fragment_annotation": {"enabled": fragment_annotation, "weight": 1.0, "noise_weight": 0.1},
        "precursor_mass": {
            "enabled": precursor_mass,
            "weight": 1.0,
            "n_bins": 16,
            "min_mass": 300.0,
            "max_mass": 5000.0,
            "sigma": 10.0,
            "trim_fraction": 0.9,
        },
        "charge_prediction": {"enabled": charge_prediction, "weight": 1.0},
        "spectrum_consistency": {
            "enabled": spectrum_consistency,
            "weight": 0.25,
            "drop_ratio": 0.15,
            "ema_decay": 0.999,
            "min_surviving_peaks": 5,
            "projector_hidden_dim": 32,
            "projector_out_dim": 8,
            "predictor_hidden_dim": 16,
        },
        "precursor_detection": {
            "enabled": precursor_detection,
            "weight": 0.1,
            "n_queries": 2,
            "n_layers": 1,
            "n_bins": 16,
            "min_mz": 300.0,
            "max_mz": 2000.0,
            "hl_gauss_sigma": 5.0,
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


@pytest.fixture
def contrastive_routing_inputs(alphabet):
    """Create deterministic inputs for contrastive routing tests."""
    dim_model = 16
    batch = {}
    memories = torch.zeros(2, 4, dim_model)
    memories[0, 0, :3] = torch.tensor([10.0, 1.0, 0.0])
    memories[1, 0, :3] = torch.tensor([20.0, 2.0, 0.0])
    memories[0, 1, :3] = torch.tensor([1.0, 0.0, 0.0])
    memories[0, 2, :3] = torch.tensor([3.0, 0.0, 0.0])
    memories[0, 3, :3] = torch.tensor([100.0, 0.0, 0.0])
    memories[1, 1, :3] = torch.tensor([2.0, 2.0, 0.0])
    memories[1, 2, :3] = torch.tensor([4.0, 4.0, 0.0])
    memories[1, 3, :3] = torch.tensor([6.0, 6.0, 0.0])

    mem_masks = torch.tensor(
        [
            [False, False, False, True],
            [False, False, False, False],
        ]
    )
    encoder_mz = torch.ones(2, 4)
    gt_tokens = torch.tensor(
        [
            [
                alphabet.cls_idx,
                alphabet.tok_to_idx["P"],
                alphabet.tok_to_idx["E"],
                alphabet.eos_idx,
                alphabet.padding_idx,
            ],
            [
                alphabet.cls_idx,
                alphabet.tok_to_idx["A"],
                alphabet.tok_to_idx["C"],
                alphabet.eos_idx,
                alphabet.padding_idx,
            ],
        ]
    )
    precursors = torch.tensor(
        [
            [500.0, 2.0, 250.0],
            [800.0, 3.0, 266.7],
        ]
    )
    pep_out = torch.zeros(2, 6, dim_model)
    pep_out[0, 0, :3] = torch.tensor([7.0, 0.0, 0.0])
    pep_out[1, 0, :3] = torch.tensor([8.0, 0.0, 0.0])
    pep_out[0, 1, :3] = torch.tensor([50.0, 0.0, 0.0])  # CLS token, should be masked
    pep_out[0, 2, :3] = torch.tensor([1.0, 1.0, 0.0])
    pep_out[0, 3, :3] = torch.tensor([3.0, 3.0, 0.0])
    pep_out[0, 4, :3] = torch.tensor([100.0, 0.0, 0.0])  # EOS token, should be masked
    pep_out[0, 5, :3] = torch.tensor([200.0, 0.0, 0.0])  # PAD token, should be masked
    pep_out[1, 1, :3] = torch.tensor([60.0, 0.0, 0.0])  # CLS token, should be masked
    pep_out[1, 2, :3] = torch.tensor([2.0, 2.0, 0.0])
    pep_out[1, 3, :3] = torch.tensor([4.0, 4.0, 0.0])
    pep_out[1, 4, :3] = torch.tensor([101.0, 0.0, 0.0])  # EOS token, should be masked
    pep_out[1, 5, :3] = torch.tensor([201.0, 0.0, 0.0])  # PAD token, should be masked
    logits = torch.zeros(2, gt_tokens.shape[1], 32)

    return {
        "batch": batch,
        "memories": memories,
        "mem_masks": mem_masks,
        "encoder_mz": encoder_mz,
        "gt_tokens": gt_tokens,
        "precursors": precursors,
        "pep_out": pep_out,
        "logits": logits,
    }


class TestMultiObjectiveDisabled:
    def test_no_extra_modules(self, tiny_model_kwargs, mock_trainer):
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": None})
        model._trainer = mock_trainer
        assert not model._mo_enabled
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
        assert hasattr(mo_model, "peptide_encoder")
        assert hasattr(mo_model, "contrastive_loss")
        assert hasattr(mo_model, "fragment_annotation_head")
        assert hasattr(mo_model, "precursor_mass_head")
        assert hasattr(mo_model, "charge_head")
        assert hasattr(mo_model, "spectrum_consistency_loss")
        assert hasattr(mo_model, "ema_teacher")
        assert not hasattr(mo_model, "spectrum_pooler")
        assert not hasattr(mo_model, "peptide_pooler")

    @pytest.mark.parametrize(
        ("pooling", "expected_pooler_type"),
        [
            ("cls", None),
            ("mean", MaskedMeanPooler),
            ("query", QueryPooler),
        ],
    )
    def test_contrastive_pooling_modules_created(
        self,
        tiny_model_kwargs,
        mock_trainer,
        pooling,
        expected_pooler_type,
    ):
        config = _mo_config(contrastive_pooling=pooling)
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer

        if expected_pooler_type is None:
            assert not hasattr(model, "spectrum_pooler")
            assert not hasattr(model, "peptide_pooler")
        else:
            assert isinstance(model.spectrum_pooler, expected_pooler_type)
            assert isinstance(model.peptide_pooler, expected_pooler_type)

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
        assert "train/spectrum_consistency" in logged

    def test_ema_updated(self, mo_model, create_annotated_test_batch):
        batch = create_annotated_test_batch(batch_size=2)
        ema_params_before = [p.clone() for p in mo_model.ema_teacher.ema_model.parameters()]

        loss = mo_model.training_step(batch)
        loss.backward()

        with torch.no_grad():
            for p in mo_model.encoder.parameters():
                if p.grad is not None:
                    p.add_(-0.01 * p.grad)

        mo_model.on_train_batch_end(loss, batch, 0)

        changed = False
        for before, after in zip(ema_params_before, mo_model.ema_teacher.ema_model.parameters(), strict=False):
            if not torch.equal(before, after):
                changed = True
                break

        assert changed

    def test_fragment_loss_uses_batch_annotations(self, mo_model, create_annotated_test_batch):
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

    @pytest.mark.parametrize("pooling", ["cls", "mean", "query"])
    def test_contrastive_pooling_routes_expected_embeddings(
        self,
        tiny_model_kwargs,
        mock_trainer,
        contrastive_routing_inputs,
        pooling,
    ):
        config = _mo_config(
            contrastive=True,
            contrastive_pooling=pooling,
            fragment_annotation=False,
            precursor_mass=False,
            charge_prediction=False,
            spectrum_consistency=False,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        inputs = contrastive_routing_inputs

        if pooling == "query":
            with torch.no_grad():
                model.spectrum_pooler.query.copy_(torch.tensor([1.0] + [0.0] * (model.dim_model - 1)))
                model.peptide_pooler.query.copy_(torch.tensor([1.0] + [0.0] * (model.dim_model - 1)))

        captured: dict[str, torch.Tensor] = {}

        def capture_forward(
            spectrum_embed: torch.Tensor,
            peptide_embed: torch.Tensor,
            gt_tokens: torch.Tensor,
            charge: torch.Tensor,
        ) -> torch.Tensor:
            captured["spectrum_embed"] = spectrum_embed.detach().clone()
            captured["peptide_embed"] = peptide_embed.detach().clone()
            captured["gt_tokens"] = gt_tokens.detach().clone()
            captured["charge"] = charge.detach().clone()
            return spectrum_embed.sum() * 0.0

        with (
            patch.object(model.peptide_encoder, "forward", return_value=inputs["pep_out"]),
            patch.object(model.contrastive_loss, "forward", side_effect=capture_forward),
        ):
            losses = model._compute_multi_objective_losses(
                inputs["batch"],
                inputs["memories"],
                inputs["mem_masks"],
                inputs["encoder_mz"],
                inputs["gt_tokens"],
                inputs["precursors"],
                inputs["logits"],
            )

        assert "contrastive" in losses
        assert torch.equal(captured["gt_tokens"], inputs["gt_tokens"])
        assert torch.equal(captured["charge"], inputs["precursors"][:, 1])

        if pooling == "cls":
            expected_spectrum = inputs["memories"][:, 0]
            expected_peptide = inputs["pep_out"][:, 0]
        else:
            peptide_mask = model._build_peptide_pool_mask(inputs["gt_tokens"])
            expected_spectrum = model.spectrum_pooler(inputs["memories"][:, 1:], inputs["mem_masks"][:, 1:])
            expected_peptide = model.peptide_pooler(inputs["pep_out"][:, 1:], peptide_mask)

        assert torch.allclose(captured["spectrum_embed"], expected_spectrum)
        assert torch.allclose(captured["peptide_embed"], expected_peptide)

    def test_query_pool_diagnostics_logged(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        config = _mo_config(
            contrastive=True,
            contrastive_pooling="query",
            fragment_annotation=False,
            precursor_mass=False,
            charge_prediction=False,
            spectrum_consistency=False,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        model.trainer.estimated_stepping_batches = 1000
        batch = create_test_batch(batch_size=2)

        logged: dict[str, torch.Tensor] = {}

        def capture_log(name, value, **kwargs):
            logged[name] = value

        model.log = MagicMock(side_effect=capture_log)
        model.training_step(batch)

        expected_keys = {
            "train/contrastive_spectrum_pool_entropy",
            "train/contrastive_spectrum_pool_max_weight",
            "train/contrastive_peptide_pool_entropy",
            "train/contrastive_peptide_pool_max_weight",
        }
        assert expected_keys.issubset(logged)
        for key in expected_keys:
            assert torch.isfinite(logged[key])

    def test_contrastive_pooling_skips_encoder_precursor_pseudo_peak(
        self,
        tiny_model_kwargs,
        mock_trainer,
        contrastive_routing_inputs,
    ):
        config = _mo_config(
            contrastive=True,
            contrastive_pooling="mean",
            fragment_annotation=False,
            precursor_mass=False,
            charge_prediction=False,
            spectrum_consistency=False,
        )
        model = AlphaNovo(
            **{
                **tiny_model_kwargs,
                "encoder_use_precursor_pseudo_peak": True,
                "multi_objective_config": config,
            }
        )
        model._trainer = mock_trainer
        inputs = contrastive_routing_inputs

        captured: dict[str, torch.Tensor] = {}

        def capture_forward(
            spectrum_embed: torch.Tensor,
            peptide_embed: torch.Tensor,
            gt_tokens: torch.Tensor,
            charge: torch.Tensor,
        ) -> torch.Tensor:
            captured["spectrum_embed"] = spectrum_embed.detach().clone()
            return spectrum_embed.sum() * 0.0

        with (
            patch.object(model.peptide_encoder, "forward", return_value=inputs["pep_out"]),
            patch.object(model.contrastive_loss, "forward", side_effect=capture_forward),
        ):
            model._compute_multi_objective_losses(
                inputs["batch"],
                inputs["memories"],
                inputs["mem_masks"],
                inputs["encoder_mz"],
                inputs["gt_tokens"],
                inputs["precursors"],
                inputs["logits"],
            )

        expected_spectrum = model.spectrum_pooler(inputs["memories"][:, 2:], inputs["mem_masks"][:, 2:])
        assert torch.allclose(captured["spectrum_embed"], expected_spectrum)

    def test_peptide_pool_mask_excludes_special_tokens(
        self,
        tiny_model_kwargs,
        mock_trainer,
        contrastive_routing_inputs,
    ):
        config = _mo_config(
            contrastive=True,
            contrastive_pooling="mean",
            fragment_annotation=False,
            precursor_mass=False,
            charge_prediction=False,
            spectrum_consistency=False,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer

        mask = model._build_peptide_pool_mask(contrastive_routing_inputs["gt_tokens"])
        expected = torch.tensor(
            [
                [True, False, False, True, True],
                [True, False, False, True, True],
            ]
        )
        assert torch.equal(mask, expected)


class TestEMATeacher:
    def test_eval_mode_after_init(self, mo_model):
        assert not mo_model.ema_teacher.ema_model.training

    def test_eval_mode_after_train_call(self, mo_model):
        mo_model.train()
        assert not mo_model.ema_teacher.ema_model.training

    def test_deterministic_outputs(self, mo_model, create_annotated_test_batch):
        batch = create_annotated_test_batch(batch_size=2)
        peak_features = batch["peak_features"] if mo_model.enable_peak_features else None
        with torch.no_grad():
            out1 = mo_model.ema_teacher.ema_model["encoder"](batch["spectra"], peak_features=peak_features)[0]
            out2 = mo_model.ema_teacher.ema_model["encoder"](batch["spectra"], peak_features=peak_features)[0]
        assert torch.equal(out1, out2)

    def test_ema_covers_projector(self, mo_model):
        proj_params = list(mo_model.ema_teacher.ema_model["projector"].parameters())
        assert len(proj_params) > 0


class TestSpectrumConsistency:
    def test_student_sees_dropped_peaks(self, mo_model, create_annotated_test_batch):
        batch = create_annotated_test_batch(batch_size=2)
        spectra = batch["spectra"]
        full_out = mo_model.encoder(spectra)[0][:, 0]

        drop_mask = torch.zeros(spectra.shape[0], spectra.shape[1], dtype=torch.bool)
        drop_mask[:, 5:15] = True
        dropped = spectra.clone()
        dropped[drop_mask] = 0.0
        dropped_out = mo_model.encoder(dropped)[0][:, 0]

        assert not torch.equal(full_out, dropped_out)

    def test_loss_is_scalar(self, mo_model, create_annotated_test_batch):
        batch = create_annotated_test_batch(batch_size=2)
        loss = mo_model._compute_spectrum_consistency(batch)
        assert loss.dim() == 0
        assert loss.requires_grad


class TestPrecursorDetectionStage2:
    def test_not_computed_before_threshold(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        config = _mo_config(
            contrastive=False,
            fragment_annotation=False,
            precursor_mass=False,
            charge_prediction=False,
            spectrum_consistency=False,
            precursor_detection=True,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        model.trainer.estimated_stepping_batches = 1000

        batch = create_test_batch(batch_size=2)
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

    def test_computed_after_threshold(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        config = _mo_config(
            contrastive=False,
            fragment_annotation=False,
            precursor_mass=False,
            charge_prediction=False,
            spectrum_consistency=False,
            precursor_detection=True,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        model.trainer.estimated_stepping_batches = 1000

        batch = create_test_batch(batch_size=2)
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

    def test_training_step_before_threshold_no_crash(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        config = _mo_config(
            contrastive=False,
            fragment_annotation=False,
            precursor_mass=True,
            charge_prediction=True,
            spectrum_consistency=False,
            precursor_detection=True,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        model.trainer.estimated_stepping_batches = 1000

        batch = create_test_batch(batch_size=2)
        with patch.object(type(model), "global_step", new_callable=lambda: property(lambda s: 100)):
            loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad


class TestSelectiveLosses:
    def test_only_contrastive(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        config = _mo_config(
            contrastive=True,
            fragment_annotation=False,
            precursor_mass=False,
            charge_prediction=False,
            spectrum_consistency=False,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        model.trainer.estimated_stepping_batches = 1000

        batch = create_test_batch(batch_size=2)
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad
        assert not hasattr(model, "charge_head")
        assert not hasattr(model, "spectrum_consistency_loss")
