"""Tests for multi-objective training integration."""

import os
from datetime import timedelta
from statistics import mean
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.losses.composition import build_remaining_composition_targets
from alphanovo.model.peptide_corruptions import PeptideCorruptionResult
from alphanovo.model.pooling import MaskedMeanPooler, QueryPooler
from alphanovo.tokenizers import reverse_peptide_token_tensors
from tests.unit.distributed_utils import run_spawn_workers


def _tokens_by_direction(model: AlphaNovo, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "n_to_c": tokens,
        "c_to_n": reverse_peptide_token_tensors(tokens, model.alphabet),
    }


def _mo_config(
    *,
    enabled=True,
    contrastive=True,
    contrastive_pooling="cls",
    fragment_annotation=True,
    composition=False,
    composition_pooling="mean",
    contrastive_corruptions=None,
):
    """Build a multi-objective config dict for testing."""
    if contrastive_corruptions is None:
        contrastive_corruptions = {
            "enabled": False,
            "k": 1,
            "types": ["swap", "substitution", "mass_preserving", "local_shuffle", "shuffle"],
            "ensure_changed": True,
            "mass_tolerance_da": 0.01,
        }
    return {
        "enabled": enabled,
        "contrastive": {
            "enabled": contrastive,
            "weight": 1.0,
            "proj_dim": 8,
            "peptide_encoder_layers": 1,
            "pooling": contrastive_pooling,
            "logit_bias_init": -2.71,
            "use_projection": True,
            "corruptions": contrastive_corruptions,
        },
        "fragment_annotation": {
            "enabled": fragment_annotation,
            "weight": 1.0,
            "ion_weight": 1.0,
            "charge_weight": 1.0,
            "open_set_weight": 1.0,
            "retrieval_enabled": False,
            "retrieval_weight": 1.0,
            "retrieval_temperature": 1.0,
            "retrieval_prior_scale": 1.0,
            "open_set_margin": 0.0,
        },
        "composition": {
            "enabled": composition,
            "weight": 0.1,
            "pooling": composition_pooling,
            "smooth_l1_beta": 1.0,
        },
    }


@pytest.fixture
def create_annotated_test_batch(create_test_batch, alphabet):
    """Create a test batch with fragment annotation fields."""

    def _create(batch_size=2, n_peaks=100):
        batch = create_test_batch(batch_size=batch_size, n_peaks=n_peaks)
        n_peaks_padded = batch["spectra"].shape[1]
        batch["fragment_types"] = torch.full((batch_size, n_peaks_padded), 255, dtype=torch.long)
        batch["fragment_charges"] = torch.full((batch_size, n_peaks_padded), 255, dtype=torch.long)
        batch["fragment_numbers"] = torch.full((batch_size, n_peaks_padded), 255, dtype=torch.long)
        batch["fragment_types"][:, :3] = 98
        batch["fragment_charges"][:, :3] = 1
        batch["fragment_types"][:, 3:6] = 121
        batch["fragment_charges"][:, 3:6] = 2
        for idx in range(batch_size):
            token_row = batch["gt_tokens"][idx]
            residue_count = int(
                (
                    (token_row != alphabet.cls_idx)
                    & (token_row != alphabet.eos_idx)
                    & (token_row != alphabet.padding_idx)
                )
                .sum()
                .item()
            )
            batch["fragment_numbers"][idx, :3] = 1
            batch["fragment_numbers"][idx, 3:6] = max(residue_count - 1, 1)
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
def training_log_inputs(tiny_model_kwargs, create_annotated_test_batch):
    config = _mo_config(contrastive=False, composition=True)
    config["fragment_annotation"]["retrieval_enabled"] = True
    return {**tiny_model_kwargs, "multi_objective_config": config}, create_annotated_test_batch(n_peaks=12)


def _training_log_step(model, batch, expected_reductions):
    local = {}
    logged = {}
    progress = {}
    log_metrics = model._log_training_metrics

    def capture_local(metrics):
        local.update({f"train/{key}": value.detach().item() for key, value in metrics.items() if value is not None})
        log_metrics(metrics)

    def capture_log(name, value, *, prog_bar=False, sync_dist=False, on_step, on_epoch, **_kwargs):
        assert on_step
        assert not on_epoch
        assert not sync_dist
        if isinstance(value, torch.Tensor):
            assert not value.requires_grad
            logged[name] = value.item()
            if prog_bar:
                progress[name] = value.item()

    with (
        patch.object(model, "_log_training_metrics", side_effect=capture_local),
        patch.object(model, "log", side_effect=capture_log),
        patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
    ):
        loss = model.training_step(batch)

    assert reduce.call_count == expected_reductions
    assert local["train/train_teacher_forcing_loss"] == loss.detach().item()
    assert progress == {"train/train_teacher_forcing_loss": logged["train/train_teacher_forcing_loss"]}
    loss.backward()
    assert any(p.grad is not None for p in model.encoder.parameters())
    return local, logged


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))],
)
def test_training_log_scalar_means(training_log_inputs, mock_trainer, device):
    kwargs, batch = training_log_inputs
    model = AlphaNovo(**kwargs).to(device)
    model._trainer = mock_trainer
    batch = {name: value.to(device) for name, value in batch.items() if isinstance(value, torch.Tensor)}
    local, logged = _training_log_step(model, batch, expected_reductions=0)
    assert logged == local
    assert logged.keys() == {
        "train/ce_loss",
        "train/ce_loss_n_to_c",
        "train/ce_loss_c_to_n",
        "train/train_teacher_forcing_loss",
        "train/fragment_ion",
        "train/fragment_charge",
        "train/fragment_open_set",
        "train/fragment_retrieval",
        "train/fragment/ion_accuracy",
        "train/fragment/charge_accuracy",
        "train/fragment/open_set_support_gap",
        "train/fragment/retrieval_n_to_c",
        "train/fragment/retrieval_c_to_n",
        "train/composition",
        "train/composition/encoder",
        "train/composition/decoder_n_to_c",
        "train/composition/decoder_c_to_n",
    }


def _distributed_training_log_worker(rank, world_size, init_method, inputs, queue):
    kwargs, batch = inputs
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.manual_seed(42)
    model = AlphaNovo(**kwargs).to(device)
    model._trainer = MagicMock(world_size=world_size, global_step=0)
    batch = {
        name: value[rank : rank + 1].to(device) for name, value in batch.items() if isinstance(value, torch.Tensor)
    }
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=int(os.environ.get("DDP_TIMEOUT_SECONDS", "120"))),
    )
    try:
        fields = ("fragment_types", "fragment_charges", "fragment_numbers")
        for labeled_ranks, gap_ranks in ((2, 1), (1, 1), (0, 0)):
            step_batch = batch.copy()
            if rank >= gap_ranks:
                codes = (98, 1, 1) if rank < labeled_ranks else (255, 255, 255)
                for field, code in zip(fields, codes, strict=True):
                    step_batch[field] = torch.full_like(batch[field], code)
            local, logged = _training_log_step(model, step_batch, expected_reductions=1)
            references = [None] * world_size
            dist.all_gather_object(references, local)
            assert sum("train/fragment/ion_accuracy" in ref for ref in references) == labeled_ranks
            assert sum("train/fragment/open_set_support_gap" in ref for ref in references) == gap_ranks
            expected = {key: mean(ref[key] for ref in references if key in ref) for key in set().union(*references)}
            assert logged == pytest.approx(expected)
        queue.put(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not dist.is_available() or not dist.is_nccl_available(),
    reason="needs two GPUs and NCCL",
)
def test_distributed_training_log_scalar_means(training_log_inputs):
    ranks = run_spawn_workers(_distributed_training_log_worker, extra_args=(training_log_inputs,), timeout=180)
    assert sorted(ranks) == [0, 1]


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
    return {
        "batch": batch,
        "memories": memories,
        "mem_masks": mem_masks,
        "encoder_mz": encoder_mz,
        "gt_tokens": gt_tokens,
        "precursors": precursors,
        "pep_out": pep_out,
    }


class TestMultiObjectiveDisabled:
    def test_no_extra_modules(self, tiny_model_kwargs, mock_trainer):
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": None})
        model._trainer = mock_trainer
        assert not model._multi_objective_enabled
        assert not hasattr(model, "peptide_encoder")


class TestMultiObjectiveEnabled:
    def test_peptide_encoder_embedding_tied_to_canonical_decoder(self, mo_model):
        assert mo_model.peptide_encoder.vocab_embedding is mo_model.decoders["n_to_c"].aa_encoder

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

    @pytest.mark.parametrize(
        ("pooling", "expected_pooler_type"),
        [
            ("cls", None),
            ("mean", MaskedMeanPooler),
            ("query", QueryPooler),
        ],
    )
    def test_composition_modules_created(
        self,
        tiny_model_kwargs,
        mock_trainer,
        pooling,
        expected_pooler_type,
    ):
        config = _mo_config(
            contrastive=False,
            fragment_annotation=False,
            composition=True,
            composition_pooling=pooling,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer

        assert hasattr(model, "encoder_composition_head")
        assert set(model.decoder_composition_heads) == {"n_to_c", "c_to_n"}
        if expected_pooler_type is None:
            assert not hasattr(model, "composition_pooler")
        else:
            assert isinstance(model.composition_pooler, expected_pooler_type)

    def test_remaining_composition_targets_ignore_special_tokens(self, alphabet):
        special_ids = torch.tensor(
            sorted(alphabet.tok_to_idx[token] for token in alphabet.SPECIAL_TOKENS if token in alphabet.tok_to_idx),
            dtype=torch.long,
        )
        token_a = alphabet.tok_to_idx["A"]
        token_c = alphabet.tok_to_idx["C"]
        tokens = torch.tensor(
            [[alphabet.cls_idx, token_a, token_c, alphabet.eos_idx, alphabet.padding_idx]],
            dtype=torch.long,
        )

        targets, position_mask = build_remaining_composition_targets(
            tokens,
            alphabet.vocab_size,
            special_ids,
            alphabet.padding_idx,
        )

        expected = torch.zeros_like(targets)
        expected[0, 0, token_a] = 1.0
        expected[0, 0, token_c] = 1.0
        expected[0, 1, token_a] = 1.0
        expected[0, 1, token_c] = 1.0
        expected[0, 2, token_c] = 1.0

        torch.testing.assert_close(targets, expected)
        assert position_mask.tolist() == [[False, True, True, False, False]]

    def test_remaining_composition_follows_checkpoint_order(self, alphabet):
        special_ids = torch.tensor(sorted(alphabet.special_indices), dtype=torch.long)
        token_a = alphabet.tok_to_idx["A"]
        token_c = alphabet.tok_to_idx["C"]
        forward = torch.tensor([[alphabet.cls_idx, token_a, token_c, alphabet.eos_idx]])
        reverse = torch.tensor([[alphabet.cls_idx, token_c, token_a, alphabet.eos_idx]])

        forward_targets, _ = build_remaining_composition_targets(
            forward, alphabet.vocab_size, special_ids, alphabet.padding_idx
        )
        reverse_targets, _ = build_remaining_composition_targets(
            reverse, alphabet.vocab_size, special_ids, alphabet.padding_idx
        )

        assert forward_targets[0, 2, token_a] == 0
        assert forward_targets[0, 2, token_c] == 1
        assert reverse_targets[0, 2, token_a] == 1
        assert reverse_targets[0, 2, token_c] == 0

    def test_individual_losses_logged(self, mo_model, create_annotated_test_batch):
        batch = create_annotated_test_batch(batch_size=2)
        logged = {}
        original_log = mo_model.log

        def capture_log(name, value, **kwargs):
            logged[name] = value

        mo_model.log = capture_log
        loss = mo_model.training_step(batch)
        mo_model.log = original_log

        assert loss.dim() == 0
        assert loss.requires_grad
        assert "train/ce_loss" in logged
        assert "train/contrastive" in logged
        assert "train/fragment_ion" in logged
        assert "train/fragment_charge" in logged
        assert "train/fragment_open_set" in logged

    def test_fragment_retrieval_logged(self, tiny_model_kwargs, mock_trainer, create_annotated_test_batch):
        config = _mo_config(
            contrastive=False,
        )
        config["fragment_annotation"]["retrieval_enabled"] = True
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        model.trainer.estimated_stepping_batches = 1000

        logged: dict[str, torch.Tensor] = {}

        def capture_log(name, value, **kwargs):
            logged[name] = value

        model.log = capture_log
        batch = create_annotated_test_batch(batch_size=2)
        model.training_step(batch)

        assert "train/fragment_retrieval" in logged
        assert torch.isfinite(logged["train/fragment_retrieval"])

    def test_composition_loss_logged(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        config = _mo_config(
            contrastive=False,
            fragment_annotation=False,
            composition=True,
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        model.trainer.estimated_stepping_batches = 1000

        logged: dict[str, torch.Tensor] = {}

        def capture_log(name, value, **kwargs):
            logged[name] = value

        model.log = capture_log
        batch = create_test_batch(batch_size=2)
        model.training_step(batch)

        assert "train/composition" in logged
        assert "train/composition/encoder" in logged
        assert "train/composition/decoder_n_to_c" in logged
        assert "train/composition/decoder_c_to_n" in logged
        assert torch.isfinite(logged["train/composition"])
        assert torch.isfinite(logged["train/composition/encoder"])
        assert torch.isfinite(logged["train/composition/decoder_n_to_c"])
        assert torch.isfinite(logged["train/composition/decoder_c_to_n"])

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
        ) -> tuple[torch.Tensor, dict]:
            captured["spectrum_embed"] = spectrum_embed.detach().clone()
            captured["peptide_embed"] = peptide_embed.detach().clone()
            captured["gt_tokens"] = gt_tokens.detach().clone()
            captured["charge"] = charge.detach().clone()
            return spectrum_embed.sum() * 0.0, {}

        with (
            patch.object(model.peptide_encoder, "forward", return_value=inputs["pep_out"]),
            patch.object(model.contrastive_loss, "forward", side_effect=capture_forward),
        ):
            losses, _ = model._compute_multi_objective_losses(
                inputs["batch"],
                inputs["memories"],
                inputs["mem_masks"],
                inputs["encoder_mz"],
                _tokens_by_direction(model, inputs["gt_tokens"]),
                inputs["precursors"],
                {"n_to_c": None, "c_to_n": None},
            )

        assert "contrastive" in losses
        expected_tokens = model.alphabet.pad_to_length(inputs["gt_tokens"], model.max_length)
        assert torch.equal(captured["gt_tokens"], expected_tokens)
        assert torch.equal(captured["charge"], inputs["precursors"][:, 1])

        if pooling == "cls":
            expected_spectrum = inputs["memories"][:, 0]
            expected_peptide = inputs["pep_out"][:, 0]
        else:
            peptide_mask = model._build_peptide_pool_mask(inputs["gt_tokens"])
            expected_spectrum, _ = model.spectrum_pooler(inputs["memories"][:, 1:], inputs["mem_masks"][:, 1:])
            expected_peptide, _ = model.peptide_pooler(inputs["pep_out"][:, 1:], peptide_mask)

        assert torch.allclose(captured["spectrum_embed"], expected_spectrum)
        assert torch.allclose(captured["peptide_embed"], expected_peptide)

    def test_contrastive_corruptions_expand_peptide_encoder_inputs(
        self,
        tiny_model_kwargs,
        mock_trainer,
        contrastive_routing_inputs,
    ):
        config = _mo_config(
            contrastive=True,
            contrastive_pooling="cls",
            fragment_annotation=False,
            contrastive_corruptions={
                "enabled": True,
                "k": 2,
                "types": ["substitution"],
                "ensure_changed": True,
                "mass_tolerance_da": 0.01,
            },
        )
        model = AlphaNovo(**{**tiny_model_kwargs, "multi_objective_config": config})
        model._trainer = mock_trainer
        inputs = contrastive_routing_inputs
        corrupt_tokens = inputs["gt_tokens"].unsqueeze(1).repeat(1, 2, 1)
        corrupt_tokens[:, 0, 1] = inputs["gt_tokens"].flip(0)[:, 1]
        corrupt_tokens[:, 1, 2] = inputs["gt_tokens"].flip(0)[:, 2]
        corruptions = PeptideCorruptionResult(
            tokens=corrupt_tokens,
            changed=torch.ones(2, 2, dtype=torch.bool),
            fallback=torch.zeros(2, 2, dtype=torch.bool),
        )
        corrupt_pep_out = torch.zeros(4, 6, model.dim_model)
        corrupt_pep_out[:, 0, 0] = torch.arange(4, dtype=torch.float32) + 100.0
        encoder_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
        captured: dict[str, torch.Tensor] = {}

        def peptide_encoder_forward(tokens: torch.Tensor, precursors: torch.Tensor) -> torch.Tensor:
            encoder_calls.append((tokens.detach().clone(), precursors.detach().clone()))
            if tokens.shape[0] == inputs["gt_tokens"].shape[0]:
                return inputs["pep_out"]
            return corrupt_pep_out

        def capture_forward(
            spectrum_embed: torch.Tensor,
            peptide_embed: torch.Tensor,
            gt_tokens: torch.Tensor,
            charge: torch.Tensor,
            **kwargs,
        ) -> tuple[torch.Tensor, dict]:
            corruptions = kwargs["corruptions"]
            captured["corrupted_peptide_embed"] = corruptions.peptide_embed.detach().clone()
            captured["corrupted_tokens"] = corruptions.tokens.detach().clone()
            captured["corruption_changed"] = corruptions.changed.detach().clone()
            captured["corruption_fallback"] = corruptions.fallback.detach().clone()
            return spectrum_embed.sum() * 0.0, {}

        with (
            patch(
                "alphanovo.model.mixins.multi_objective.generate_peptide_corruptions",
                return_value=corruptions,
            ),
            patch.object(model.peptide_encoder, "forward", side_effect=peptide_encoder_forward),
            patch.object(model.contrastive_loss, "forward", side_effect=capture_forward),
        ):
            model._compute_multi_objective_losses(
                inputs["batch"],
                inputs["memories"],
                inputs["mem_masks"],
                inputs["encoder_mz"],
                _tokens_by_direction(model, inputs["gt_tokens"]),
                inputs["precursors"],
                {"n_to_c": None, "c_to_n": None},
            )

        assert len(encoder_calls) == 2
        assert torch.equal(encoder_calls[1][0], corrupt_tokens.reshape(4, corrupt_tokens.shape[-1]))
        assert torch.equal(encoder_calls[1][1], inputs["precursors"].repeat_interleave(2, dim=0))
        expected_corrupt_tokens = model.alphabet.pad_to_length(corrupt_tokens, model.max_length)
        assert torch.equal(captured["corrupted_tokens"], expected_corrupt_tokens)
        assert torch.equal(captured["corruption_changed"], corruptions.changed)
        assert torch.equal(captured["corruption_fallback"], corruptions.fallback)
        assert torch.equal(captured["corrupted_peptide_embed"], corrupt_pep_out[:, 0])

    def test_query_pool_diagnostics_logged(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        config = _mo_config(
            contrastive=True,
            contrastive_pooling="query",
            fragment_annotation=False,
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
            "train/contrastive/spectrum_pool_entropy",
            "train/contrastive/spectrum_pool_max_weight",
            "train/contrastive/peptide_pool_entropy",
            "train/contrastive/peptide_pool_max_weight",
        }
        assert expected_keys.issubset(logged)
        for key in expected_keys:
            assert torch.isfinite(logged[key])

    @pytest.mark.parametrize(
        ("model_overrides", "expected_peak_start"),
        [
            pytest.param(
                {"encoder_use_precursor_pseudo_peak": True},
                2,
                id="single_precursor_pseudo_peak",
            ),
            pytest.param(
                {
                    "n_head": 4,
                    "cross_attn_geometry_mode": "multislope",
                    "encoder_use_precursor_pseudo_peak": True,
                    "encoder_pseudo_peak_charge2": True,
                },
                3,
                id="multislope_two_precursor_pseudo_peaks",
            ),
        ],
    )
    def test_contrastive_pooling_skips_encoder_precursor_pseudo_peaks(
        self,
        tiny_model_kwargs,
        mock_trainer,
        contrastive_routing_inputs,
        model_overrides,
        expected_peak_start,
    ):
        config = _mo_config(
            contrastive=True,
            contrastive_pooling="mean",
            fragment_annotation=False,
        )
        model = AlphaNovo(
            **{
                **tiny_model_kwargs,
                **model_overrides,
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
        ) -> tuple[torch.Tensor, dict]:
            captured["spectrum_embed"] = spectrum_embed.detach().clone()
            return spectrum_embed.sum() * 0.0, {}

        with (
            patch.object(model.peptide_encoder, "forward", return_value=inputs["pep_out"]),
            patch.object(model.contrastive_loss, "forward", side_effect=capture_forward),
        ):
            model._compute_multi_objective_losses(
                inputs["batch"],
                inputs["memories"],
                inputs["mem_masks"],
                inputs["encoder_mz"],
                _tokens_by_direction(model, inputs["gt_tokens"]),
                inputs["precursors"],
                {"n_to_c": None, "c_to_n": None},
            )

        expected_spectrum, _ = model.spectrum_pooler(
            inputs["memories"][:, expected_peak_start:],
            inputs["mem_masks"][:, expected_peak_start:],
        )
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
