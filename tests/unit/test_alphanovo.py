"""Comprehensive tests for the AlphaNovo model and utility classes."""

import math
from collections.abc import Callable
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
import torch
from alphabase.constants.atom import MASS_PROTON
from lightning import __version__ as lightning_version
from loguru import logger
from transformers.modeling_outputs import BaseModelOutput
from transformers.utils.generic import ModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.context import ContextConfig
from alphanovo.model.optimizers import AdamWConfig, MuonConfig
from alphanovo.model.outputs import InferenceOutput
from alphanovo.model.schedulers import InverseSqrtWarmupScheduler, PolynomialWarmupScheduler
from alphanovo.tokenizers import Alphabet


def test_encode_inputs(alphanovo_model: AlphaNovo):
    """Test encode_inputs method."""
    batch_size = 4
    n_peaks = 150
    spectra = torch.randn(batch_size, n_peaks, 2)

    encoder_output, attention_mask, encoder_mz = alphanovo_model.encode_inputs(spectra)

    assert isinstance(encoder_output, BaseModelOutput)
    assert encoder_output.last_hidden_state.shape == (batch_size, n_peaks + 1, alphanovo_model.dim_model)
    assert attention_mask.shape == (batch_size, n_peaks + 1)
    assert encoder_mz.shape == (batch_size, n_peaks + 1)


def test_encode_inputs_with_encoder_precursor_pseudo_peak(tiny_model_kwargs: dict) -> None:
    """encode_inputs should thread precursors into the encoder pseudo-peak path."""
    model = AlphaNovo(**{**tiny_model_kwargs, "encoder_use_precursor_pseudo_peak": True})
    batch_size = 4
    n_peaks = 150
    spectra = torch.randn(batch_size, n_peaks, 2)
    precursors = torch.tensor(
        [
            [500.0, 2.0, 250.0],
            [600.0, 3.0, 200.0],
            [700.0, 2.0, 350.0],
            [800.0, 4.0, 200.0],
        ]
    )

    encoder_output, attention_mask, encoder_mz = model.encode_inputs(spectra, precursors=precursors)

    assert encoder_output.last_hidden_state.shape == (batch_size, n_peaks + 2, model.dim_model)
    assert attention_mask.shape == (batch_size, n_peaks + 2)
    assert encoder_mz.shape == (batch_size, n_peaks + 2)
    torch.testing.assert_close(encoder_mz[:, 1], precursors[:, 0] + MASS_PROTON)


def test_encode_inputs_with_neutral_and_charge2_encoder_precursor_pseudo_peaks(
    tiny_model_kwargs: dict,
) -> None:
    """encode_inputs should prepend both z=1 and synthetic z=2 precursor anchors."""
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "n_head": 4,
            "cross_attn_geometry_mode": "multislope",
            "encoder_use_precursor_pseudo_peak": True,
            "encoder_pseudo_peak_charge2": True,
        }
    )
    batch_size = 4
    n_peaks = 150
    spectra = torch.randn(batch_size, n_peaks, 2)
    precursors = torch.tensor(
        [
            [500.0, 2.0, 250.0],
            [600.0, 3.0, 200.0],
            [700.0, 2.0, 350.0],
            [800.0, 4.0, 200.0],
        ]
    )

    encoder_output, attention_mask, encoder_mz = model.encode_inputs(spectra, precursors=precursors)

    expected_charge2_anchor = (precursors[:, 0] + (2.0 * MASS_PROTON)) / 2.0
    assert encoder_output.last_hidden_state.shape == (batch_size, n_peaks + 3, model.dim_model)
    assert attention_mask.shape == (batch_size, n_peaks + 3)
    assert encoder_mz.shape == (batch_size, n_peaks + 3)
    torch.testing.assert_close(encoder_mz[:, 1], precursors[:, 0] + MASS_PROTON)
    torch.testing.assert_close(encoder_mz[:, 2], expected_charge2_anchor)


def test_charge2_encoder_precursor_pseudo_peak_requires_multislope(tiny_model_kwargs: dict) -> None:
    """Synthetic charge-2 precursor anchors require multislope cross-attention geometry."""
    with pytest.raises(
        ValueError,
        match="encoder_pseudo_peak_charge2 requires cross_attn_geometry_mode='multislope'",
    ):
        AlphaNovo(**{**tiny_model_kwargs, "encoder_pseudo_peak_charge2": True})


def test_prepare_inputs_for_generation(alphanovo_model: AlphaNovo):
    """Test prepare_inputs_for_generation method."""
    input_ids = torch.tensor([[1, 2, 3, 4]])
    encoder_output = BaseModelOutput(last_hidden_state=torch.randn(1, 100, alphanovo_model.dim_model))
    encoder_attention_mask = torch.ones(1, 100, dtype=torch.bool)
    precursors = torch.tensor([[500.0, 2.0, 250.0]])

    inputs = alphanovo_model.prepare_inputs_for_generation(
        input_ids,
        encoder_outputs=encoder_output,
        encoder_attention_mask=encoder_attention_mask,
        precursors=precursors,
    )

    assert "input_ids" in inputs
    assert torch.equal(inputs["encoder_outputs"].last_hidden_state, encoder_output.last_hidden_state)
    assert torch.equal(inputs["encoder_attention_mask"], encoder_attention_mask)
    assert torch.equal(inputs["precursors"], precursors)


def test_prepare_logits_for_generation(alphanovo_model: AlphaNovo):
    """Test prepare_logits_for_generation method."""
    logits = torch.randn(1, 10, alphanovo_model.alphabet.vocab_size)

    # Should return logits unchanged
    result = alphanovo_model.prepare_logits_for_generation(logits, cur_len=5)
    assert torch.equal(result, logits)


def test_expand_inputs_for_generation(alphanovo_model: AlphaNovo):
    """Test _expand_inputs_for_generation method."""
    input_ids = torch.tensor([[1, 2, 3]])
    encoder_output = BaseModelOutput(last_hidden_state=torch.randn(1, 50, alphanovo_model.dim_model))
    encoder_attention_mask = torch.ones(1, 50, dtype=torch.bool)
    precursors = torch.tensor([[500.0, 2.0, 250.0]])

    model_kwargs = {
        "encoder_outputs": encoder_output,
        "encoder_attention_mask": encoder_attention_mask,
        "precursors": precursors,
    }

    expanded_ids, expanded_kwargs = alphanovo_model._expand_inputs_for_generation(
        input_ids, expand_size=3, **model_kwargs
    )

    assert expanded_ids.shape == (3, 3)
    assert expanded_kwargs["encoder_outputs"].last_hidden_state.shape == (3, 50, alphanovo_model.dim_model)
    assert expanded_kwargs["encoder_attention_mask"].shape == (3, 50)
    assert expanded_kwargs["precursors"].shape == (3, 3)


def test_forward(alphanovo_model: AlphaNovo):
    """Test forward method."""
    batch_size = 2
    seq_len = 10

    input_ids = torch.randint(0, alphanovo_model.alphabet.vocab_size, (batch_size, seq_len))
    encoder_output = BaseModelOutput(last_hidden_state=torch.randn(batch_size, 50, alphanovo_model.dim_model))
    encoder_attention_mask = torch.ones(batch_size, 50, dtype=torch.bool)
    precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])

    encoder_mz = torch.randn(batch_size, 50)

    output = alphanovo_model.forward(
        input_ids,
        encoder_outputs=encoder_output,
        encoder_attention_mask=encoder_attention_mask,
        precursors=precursors,
        encoder_mz=encoder_mz,
    )

    assert isinstance(output, ModelOutput)
    # +1 for the precursor information
    assert output.logits.shape == (batch_size, seq_len + 1, alphanovo_model.alphabet.vocab_size)


def test_forward_missing_encoder_outputs(alphanovo_model: AlphaNovo):
    """Test forward raises error when encoder_outputs is None."""
    input_ids = torch.tensor([[1, 2, 3]])
    precursors = torch.tensor([[500.0, 2.0, 250.0]])

    with pytest.raises(ValueError, match="encoder_outputs must be provided"):
        alphanovo_model.forward(input_ids, encoder_outputs=None, precursors=precursors)


def test_forward_missing_precursors(alphanovo_model: AlphaNovo):
    """Test forward raises error when precursors is None."""
    input_ids = torch.tensor([[1, 2, 3]])
    encoder_output = BaseModelOutput(last_hidden_state=torch.randn(1, 50, alphanovo_model.dim_model))

    with pytest.raises(ValueError, match="precursors must be provided"):
        alphanovo_model.forward(input_ids, encoder_outputs=encoder_output, precursors=None)


def test_training_step(alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]) -> None:
    """Test training_step method."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    loss = alphanovo_model.training_step(batch, 0)
    assert isinstance(loss, torch.Tensor)
    assert loss.requires_grad


def test_validation_step(alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]) -> None:
    """Test validation_step method."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    result = alphanovo_model.validation_step(batch, 0)
    assert "val/valid_greedy_loss" in result, f"Loss should be in result, got {result.keys()}"
    assert "pred" in result, f"Prediction should be in result, got {result.keys()}"
    assert "gt_tokens" in result, f"Canonical ground truth should be in result, got {result.keys()}"
    assert isinstance(result["val/valid_greedy_loss"], torch.Tensor), (
        f"Loss should be a tensor, got {type(result['val/valid_greedy_loss'])}"
    )
    assert result["val/valid_greedy_loss"].requires_grad is False, (
        f"Loss should not require grad, got {result['val/valid_greedy_loss'].requires_grad}"
    )


def _create_identical_logits(
    val_targets: torch.Tensor,
    batch_size: int,
    target_len: int,
    vocab_size: int,
    padding_idx: int,
    device: torch.device,
) -> torch.Tensor:
    """Create logits for identical scenario (perfect predictions)."""
    logits = torch.full((batch_size, target_len, vocab_size), -100.0, device=device)
    for t in range(target_len):
        target_token = val_targets[0, t].item()
        if target_token != padding_idx:
            logits[0, t, target_token] = 100.0
    return logits


def _create_random_logits(batch_size: int, target_len: int, vocab_size: int, device: torch.device) -> torch.Tensor:
    """Create logits for random scenario (random predictions)."""
    return torch.randn(batch_size, target_len, vocab_size, device=device)


def _create_disjoint_logits(
    alphabet: Alphabet,
    encode_peptides,
    target_len: int,
    batch_size: int,
    vocab_size: int,
    padding_idx: int,
    device: torch.device,
) -> torch.Tensor:
    """Create logits for disjoint scenario (wrong but valid predictions)."""
    wrong_peptide = "ALANINE"
    wrong_tokens = encode_peptides([wrong_peptide]).to(device)
    wrong_targets = wrong_tokens[:, 1:]

    # Pad or truncate to match target_len
    if wrong_targets.shape[1] < target_len:
        padding = torch.full(
            (batch_size, target_len - wrong_targets.shape[1]),
            padding_idx,
            device=device,
            dtype=wrong_targets.dtype,
        )
        wrong_targets = torch.cat([wrong_targets, padding], dim=1)
    elif wrong_targets.shape[1] > target_len:
        wrong_targets = wrong_targets[:, :target_len]

    logits = torch.full((batch_size, target_len, vocab_size), -100.0, device=device)
    for t in range(target_len):
        wrong_token = wrong_targets[0, t].item()
        if wrong_token != padding_idx:
            logits[0, t, wrong_token] = 100.0
    return logits


@pytest.mark.parametrize(
    ("scenario", "expected_loss_max", "expected_loss_min"),
    [
        ("identical", 1e-6, None),  # Loss should be ≈ 0
        ("random", None, None),  # Loss should be high (random predictions)
        ("disjoint", None, 2.0),  # Loss should be high (wrong but valid peptides)
    ],
)
def test_validation_step_loss_scenarios(
    alphanovo_model: AlphaNovo,
    alphabet: Alphabet,
    encode_peptides,
    scenario: str,
    expected_loss_max: float | None,
    expected_loss_min: float | None,
) -> None:
    """Test validation_step loss computation with different peptide scenarios.

    Tests three scenarios:
    - Identical: Predictions match ground truth exactly → loss ≈ 0
    - Random: Predictions are random tokens → loss should be high (~ln(vocab_size))
    - Disjoint: Predictions are completely different valid peptides → loss should be high

    Parameters
    ----------
    alphanovo_model : AlphaNovo
        The AlphaNovo model instance.
    alphabet : Alphabet
        The alphabet instance for tokenization (from conftest fixture).
    scenario : str
        The test scenario: "identical", "random", or "disjoint".
    expected_loss_max : float | None
        Maximum expected loss value (for identical scenario).
    expected_loss_min : float | None
        Minimum expected loss value (for random/disjoint scenarios).
    """
    device = next(alphanovo_model.parameters()).device
    vocab_size = alphabet.vocab_size
    padding_idx = alphabet.padding_idx

    if scenario == "random":
        expected_loss_min = math.log(vocab_size) - 1.0
        logger.info(f"Expected loss min: {expected_loss_min}")

    # Create a simple peptide and encode it
    peptide = "PEPTIDE"
    gt_tokens = encode_peptides([peptide]).to(device)

    # After removing CLS token, targets are gt_tokens[:, 1:]
    val_targets = gt_tokens[:, 1:]
    batch_size, target_len = val_targets.shape

    # Create logits based on scenario
    scenario_creators = {
        "identical": lambda: _create_identical_logits(
            val_targets, batch_size, target_len, vocab_size, padding_idx, device
        ),
        "random": lambda: _create_random_logits(batch_size, target_len, vocab_size, device),
        "disjoint": lambda: _create_disjoint_logits(
            alphabet, encode_peptides, target_len, batch_size, vocab_size, padding_idx, device
        ),
    }

    if scenario not in scenario_creators:
        msg = f"Unknown scenario: {scenario}"
        raise ValueError(msg)

    logits = scenario_creators[scenario]()
    predictions = logits.argmax(dim=-1)

    def mock_inference_step(batch: BatchDict, **kwargs) -> InferenceOutput:
        return InferenceOutput(
            logits=logits,
            logits_decode_direction=alphanovo_model.decode_direction,
            prediction=predictions,
            conf=torch.ones(batch_size, device=device),
            spec_idx=batch["spec_idx"],
            gt_tokens=batch["gt_tokens"].to(device),
            precursors=batch["precursors"].to(device),
        )

    # Create minimal batch
    batch: BatchDict = {
        "spectra": torch.zeros(batch_size, 10, 2),
        "precursors": torch.tensor([[500.0, 2.0, 250.0]] * batch_size, dtype=torch.float32),
        "gt_tokens": gt_tokens,
        "spec_idx": torch.arange(batch_size, dtype=torch.long),
    }

    with patch.object(alphanovo_model, "inference_step", side_effect=mock_inference_step):
        result = alphanovo_model.validation_step(batch, 0)

    loss = result["val/valid_greedy_loss"].item()

    if expected_loss_max is not None:
        assert loss < expected_loss_max, (
            f"{scenario.capitalize()} peptides should have loss < {expected_loss_max}, got {loss}"
        )
    if expected_loss_min is not None:
        assert loss > expected_loss_min, (
            f"{scenario.capitalize()} peptides should have loss > {expected_loss_min}, got {loss}"
        )


def test_test_step(alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]) -> None:
    """Test test_step method."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = alphanovo_model.test_step(batch, 0)

    assert isinstance(output, InferenceOutput)
    assert output.gt_tokens is not None
    assert output.precursors is not None
    assert output.prediction is not None
    assert output.conf is not None


@pytest.mark.parametrize("step_method", ["validation_step", "test_step"])
def test_eval_steps_do_not_recanonicalize_inference_ground_truth(
    alphanovo_model: AlphaNovo,
    create_test_batch: Callable[[int, int], BatchDict],
    step_method: str,
) -> None:
    """Inference owns canonicalization; evaluation wrappers must reuse its ground truth."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    canonical_gt = batch["gt_tokens"].clone()
    output = InferenceOutput(
        logits=torch.zeros(2, canonical_gt.shape[1], alphanovo_model.alphabet.vocab_size),
        logits_decode_direction=alphanovo_model.decode_direction,
        prediction=canonical_gt[:, 1:],
        conf=torch.ones(2),
        spec_idx=batch["spec_idx"],
        gt_tokens=canonical_gt,
        precursors=batch["precursors"],
    )

    with (
        patch.object(alphanovo_model, "inference_step", return_value=output),
        patch.object(alphanovo_model, "_store_eval_outputs"),
        patch("alphanovo.model.alphanovo.to_canonical_token_order") as canonicalize,
    ):
        getattr(alphanovo_model, step_method)(batch, 0)

    canonicalize.assert_not_called()
    assert output.gt_tokens is canonical_gt


def test_validation_rejects_logits_from_wrong_coordinate_system(
    alphanovo_model: AlphaNovo,
    create_test_batch: Callable[[int, int], BatchDict],
) -> None:
    batch = create_test_batch(batch_size=2, n_peaks=10)
    gt_tokens = batch["gt_tokens"]
    output = InferenceOutput(
        logits=torch.zeros(2, gt_tokens.shape[1], alphanovo_model.alphabet.vocab_size),
        logits_decode_direction="c_to_n",
        prediction=gt_tokens[:, 1:],
        conf=torch.ones(2),
        spec_idx=batch["spec_idx"],
        gt_tokens=gt_tokens,
        precursors=batch["precursors"],
    )

    with (
        patch.object(alphanovo_model, "inference_step", return_value=output),
        pytest.raises(RuntimeError, match="wrong coordinate system"),
    ):
        alphanovo_model.validation_step(batch, 0)


def test_inference_step_with_logits(
    alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test inference_step with prediction_method='greedy'."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = alphanovo_model.inference_step(batch, prediction_method="greedy")

    assert isinstance(output, InferenceOutput)
    assert output.logits is not None
    assert output.conf is not None
    assert output.prediction is not None


def test_reverse_greedy_inference_returns_canonical_tokens(tiny_model_kwargs: dict) -> None:
    """C-to-N decoding is converted back to N-to-C at the inference boundary."""
    model = AlphaNovo(**{**tiny_model_kwargs, "decode_direction": "c_to_n", "use_kv_cache": False}).eval()
    alphabet = model.alphabet
    token_a = alphabet.tok_to_idx["A"]
    token_e = alphabet.tok_to_idx["E"]
    token_p = alphabet.tok_to_idx["P"]
    model_order = [token_p, token_e, token_a, alphabet.eos_idx]
    gt_model_order = torch.tensor([[alphabet.cls_idx, *model_order]])
    batch = {
        "spectra": torch.zeros(1, 2, 2),
        "precursors": torch.tensor([[300.0, 2.0, 151.0]]),
        "gt_tokens": gt_model_order,
        "spec_idx": torch.tensor([7]),
    }
    encoder_outputs = BaseModelOutput(last_hidden_state=torch.zeros(1, 3, model.dim_model))
    encoder_mask = torch.zeros(1, 3, dtype=torch.bool)
    encoder_mz = torch.zeros(1, 3)

    def decoder_forward(input_ids, *_args, **_kwargs):
        next_token = model_order[input_ids.shape[1] - 1]
        logits = torch.full((1, input_ids.shape[1] + 1, alphabet.vocab_size), -20.0)
        logits[:, -1, next_token] = 20.0
        return ModelOutput(logits=logits)

    with patch.object(model.decoder, "forward", side_effect=decoder_forward):
        output = model._autoregressive_greedy_decode(
            encoder_outputs,
            encoder_mask,
            batch,
            encoder_mz=encoder_mz,
        )

    assert output.prediction.tolist() == [[token_a, token_e, token_p, alphabet.eos_idx, alphabet.padding_idx]]
    assert output.gt_tokens.tolist() == [[alphabet.cls_idx, token_a, token_e, token_p, alphabet.eos_idx]]


def test_inference_step_with_generation(
    alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test inference_step with prediction_method='constrained'."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = alphanovo_model.inference_step(batch, prediction_method="constrained")

    assert isinstance(output, InferenceOutput)
    assert output.logits is None
    assert output.prediction is not None
    assert output.gen_config is not None
    # Should have confidence scores for beam search
    assert output.conf is not None
    # Conf should be 2D: (batch_size, num_return_sequences)
    assert output.conf.dim() == 2
    assert output.conf.shape[0] == batch["spectra"].shape[0]
    assert output.conf.shape[1] == alphanovo_model.generation_config.num_return_sequences
    # Prediction should be 3D: (batch_size, num_return_sequences, seq_len)
    assert output.prediction.dim() == 3
    assert output.prediction.shape[0] == batch["spectra"].shape[0]
    assert output.prediction.shape[1] == alphanovo_model.generation_config.num_return_sequences
    # Conf and prediction should have matching batch and sequence dimensions
    assert output.conf.shape[0] == output.prediction.shape[0]
    assert output.conf.shape[1] == output.prediction.shape[1]


def test_inference_step_with_both(
    alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test inference_step can run both greedy and constrained separately."""
    batch = create_test_batch(batch_size=2, n_peaks=10)

    # Test greedy
    output_greedy = alphanovo_model.inference_step(batch, prediction_method="greedy")
    assert output_greedy.logits is not None
    assert output_greedy.prediction is not None

    # Test constrained
    output_constrained = alphanovo_model.inference_step(batch, prediction_method="constrained")
    assert output_constrained.prediction is not None
    assert output_constrained.gen_config is not None


def test_predict_step(alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]) -> None:
    """Test predict_step method."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    expected_gt_tokens = batch["gt_tokens"].clone()

    output = alphanovo_model.predict_step(batch, 0)

    assert isinstance(output, InferenceOutput)
    torch.testing.assert_close(output.gt_tokens, expected_gt_tokens)
    torch.testing.assert_close(batch["gt_tokens"], expected_gt_tokens)


def test_configure_optimizers(alphanovo_model: AlphaNovo):
    """Test configure_optimizers method."""
    # Set up mock trainer with estimated_stepping_batches for scheduler creation
    alphanovo_model.trainer.estimated_stepping_batches = 1000

    config = alphanovo_model.configure_optimizers()

    assert isinstance(config["optimizer"], torch.optim.Optimizer)
    schedulers = config["lr_scheduler"]
    assert "scheduler" in schedulers
    assert schedulers["interval"] == "step"
    assert schedulers["scheduler"] is not None


def test_on_validation_epoch_end(alphanovo_model: AlphaNovo):
    """Test on_validation_epoch_end completes without raising."""
    alphanovo_model.on_validation_epoch_end()


def test_on_test_epoch_end(alphanovo_model: AlphaNovo):
    """Test on_test_epoch_end completes without raising."""
    alphanovo_model.on_test_epoch_end()


def test_on_train_epoch_end(alphanovo_model: AlphaNovo):
    """Test on_train_epoch_end completes without raising."""
    alphanovo_model.on_train_epoch_end()


def test_inference_step_spec_idx_preserved(
    alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test that spec_idx is preserved in inference output."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = alphanovo_model.inference_step(batch, prediction_method="constrained")

    assert output.spec_idx is not None
    assert torch.equal(output.spec_idx, batch["spec_idx"])


def test_inference_step_precursors_preserved(
    alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test that precursors are preserved in inference output."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = alphanovo_model.inference_step(batch, prediction_method="constrained")

    assert output.precursors is not None
    assert torch.equal(output.precursors, batch["precursors"])


def test_validation_step_logs_metrics(
    alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test that validation_step logs metrics properly."""
    batch = create_test_batch(batch_size=2, n_peaks=10)

    # Mock the log method to track calls
    log_calls = []
    original_log = alphanovo_model.log

    def mock_log(*args, **kwargs):
        log_calls.append((args, kwargs))
        return original_log(*args, **kwargs)

    alphanovo_model.log = mock_log

    alphanovo_model.validation_step(batch, 0)

    # Should log valid_loss
    log_names = [args[0] if args else kwargs.get("name") for args, kwargs in log_calls]
    assert "val/valid_greedy_loss" in log_names


def test_beam_search_confidence_scores_multiple_sequences(
    alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test that beam search with num_return_sequences > 1 returns 2D confidence matching predictions."""
    # Set num_return_sequences > 1
    alphanovo_model.generation_config.num_return_sequences = 3
    alphanovo_model.generation_config.num_beams = 5

    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = alphanovo_model.inference_step(batch, prediction_method="constrained")

    assert output.conf is not None
    assert output.conf.dim() == 2
    assert output.conf.shape == (2, 3)  # (batch_size, num_return_sequences)
    assert output.prediction.shape[:2] == output.conf.shape  # Matching batch and sequence dimensions


def test_beam_search_confidence_scores_single_sequence(
    alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test that beam search with num_return_sequences = 1 returns 2D confidence (batch, 1)."""
    # Set num_return_sequences = 1
    alphanovo_model.generation_config.num_return_sequences = 1
    alphanovo_model.generation_config.num_beams = 5

    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = alphanovo_model.inference_step(batch, prediction_method="constrained")

    assert output.conf is not None
    assert output.conf.dim() == 2
    assert output.conf.shape == (2, 1)  # (batch_size, 1)
    assert output.prediction.shape[:2] == output.conf.shape


def test_weight_initialization_with_init_std(tiny_model_kwargs: dict, mock_trainer: MagicMock) -> None:
    """Test that BART-style weight initialization (N(0, init_std)) is applied correctly.

    When init_std is provided, all Linear weights should be initialized from N(0, init_std),
    biases should be zero, LayerNorm weights should be 1, and LayerNorm biases should be 0.
    """
    init_std = 0.02  # BART default
    model = AlphaNovo(**{**tiny_model_kwargs, "init_std": init_std})
    model._trainer = mock_trainer

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            weight_std = module.weight.data.std().item()
            assert 0.5 * init_std < weight_std < 2.0 * init_std, (
                f"Linear {name} weight std {weight_std} not close to init_std {init_std}"
            )
            if module.bias is not None:
                assert torch.allclose(module.bias.data, torch.zeros_like(module.bias.data)), (
                    f"Linear {name} bias should be zero"
                )
        elif isinstance(module, torch.nn.LayerNorm):
            assert torch.allclose(module.weight.data, torch.ones_like(module.weight.data)), (
                f"LayerNorm {name} weight should be ones"
            )
            assert torch.allclose(module.bias.data, torch.zeros_like(module.bias.data)), (
                f"LayerNorm {name} bias should be zeros"
            )


def test_weight_initialization_default_none(tiny_model_kwargs: dict, mock_trainer: MagicMock) -> None:
    """Test that when init_std=None, PyTorch default initialization is used."""
    model = AlphaNovo(**{**tiny_model_kwargs, "init_std": None})
    model._trainer = mock_trainer

    assert model is not None
    assert model.init_std is None


def test_configure_optimizers_with_polynomial_schedule(tiny_model_kwargs: dict, mock_trainer: MagicMock) -> None:
    """Test configure_optimizers with polynomial schedule (BART-style)."""
    model = AlphaNovo(
        **{**tiny_model_kwargs, "schedule_type": "polynomial", "polynomial_power": 1.0, "warmup_iters": 100}
    )
    mock_trainer.estimated_stepping_batches = 1000
    model._trainer = mock_trainer

    config = model.configure_optimizers()

    schedulers = config["lr_scheduler"]
    assert isinstance(schedulers["scheduler"], PolynomialWarmupScheduler)
    assert schedulers["scheduler"].power == 1.0


def test_configure_optimizers_with_lr_scaling(tiny_model_kwargs: dict) -> None:
    """Test configure_optimizers with LR scaling based on effective batch size.

    Note: The scheduler sets initial LR to 0 at step 0 (warmup phase). We check
    the scheduler's base_lrs which stores the computed scaled LR.
    """
    base_lr = 1e-4
    reference_batch_size = 256
    batch_size = 64
    accumulate_grad_batches = 1
    num_devices = 2
    num_nodes = 2  # world_size = num_devices * num_nodes = 4

    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "optimizer_config": AdamWConfig(lr=base_lr),
            "lr_scaling": True,
            "reference_batch_size": reference_batch_size,
        }
    )

    trainer = MagicMock()
    trainer.precision = "32-true"
    type(trainer).world_size = PropertyMock(return_value=num_devices * num_nodes)
    trainer.estimated_stepping_batches = 1000
    trainer.accumulate_grad_batches = accumulate_grad_batches
    trainer.num_devices = num_devices
    trainer.num_nodes = num_nodes
    mock_datamodule = MagicMock()
    mock_datamodule.train_batch_size = batch_size
    trainer.datamodule = mock_datamodule
    model._trainer = trainer

    config = model.configure_optimizers()
    schedulers = config["lr_scheduler"]

    world_size = num_devices * num_nodes
    expected_lr = base_lr * (batch_size * accumulate_grad_batches * world_size) / reference_batch_size

    scheduler = schedulers["scheduler"]
    actual_base_lr = scheduler.base_lrs[0]
    assert abs(actual_base_lr - expected_lr) < 1e-10, f"Expected base_lr {expected_lr}, got {actual_base_lr}"

    for _ in range(scheduler.warmup_iters):
        scheduler.step()
    peak_lr = scheduler.get_lr()[0]
    assert abs(peak_lr - expected_lr) < 1e-10, f"Expected peak_lr {expected_lr}, got {peak_lr}"


def test_configure_optimizers_with_inverse_sqrt_schedule(tiny_model_kwargs: dict, mock_trainer: MagicMock) -> None:
    """Test configure_optimizers with inverse-sqrt schedule and AdamW."""
    model = AlphaNovo(**{**tiny_model_kwargs, "schedule_type": "inverse_sqrt", "warmup_iters": 100})
    mock_trainer.estimated_stepping_batches = 1000
    model._trainer = mock_trainer

    config = model.configure_optimizers()

    optimizer = config["optimizer"]
    schedulers = config["lr_scheduler"]
    assert isinstance(optimizer, torch.optim.AdamW), f"Expected AdamW, got {type(optimizer)}"
    assert schedulers["interval"] == "step"
    assert isinstance(schedulers["scheduler"], InverseSqrtWarmupScheduler), (
        f"Expected InverseSqrtWarmupScheduler, got {type(schedulers['scheduler'])}"
    )


def test_configure_optimizers_inverse_sqrt_uses_configured_lr(tiny_model_kwargs: dict, mock_trainer: MagicMock) -> None:
    """Test that inverse-sqrt schedule uses AdamW with configured learning rate."""
    base_lr = 2e-4
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "optimizer_config": AdamWConfig(lr=base_lr),
            "schedule_type": "inverse_sqrt",
            "warmup_iters": 100,
        }
    )
    mock_trainer.estimated_stepping_batches = 1000
    model._trainer = mock_trainer

    config = model.configure_optimizers()

    optimizer = config["optimizer"]
    scheduler = config["lr_scheduler"]["scheduler"]
    assert isinstance(optimizer, torch.optim.AdamW)
    assert scheduler.base_lrs[0] == pytest.approx(base_lr)


def test_final_layer_norm_encoder(tiny_model_kwargs: dict) -> None:
    """Test that final_layer_norm adds LayerNorm to encoder output."""
    model_with_norm = AlphaNovo(**{**tiny_model_kwargs, "final_layer_norm": True})
    model_without_norm = AlphaNovo(**{**tiny_model_kwargs, "final_layer_norm": False})

    assert model_with_norm.encoder.final_norm is not None, (
        "Encoder should have final LayerNorm when final_layer_norm=True"
    )
    assert model_without_norm.encoder.final_norm is None, (
        "Encoder should NOT have final LayerNorm when final_layer_norm=False"
    )


def test_final_layer_norm_decoder(tiny_model_kwargs: dict) -> None:
    """Test that final_layer_norm adds LayerNorm to decoder output."""
    model_with_norm = AlphaNovo(**{**tiny_model_kwargs, "final_layer_norm": True})
    model_without_norm = AlphaNovo(**{**tiny_model_kwargs, "final_layer_norm": False})

    assert model_with_norm.decoder.final_norm is not None, (
        "Decoder should have final LayerNorm when final_layer_norm=True"
    )
    assert model_without_norm.decoder.final_norm is None, (
        "Decoder should NOT have final LayerNorm when final_layer_norm=False"
    )


def test_scale_embeddings(tiny_model_kwargs: dict) -> None:
    """Test that scale_embeddings scales decoder embeddings by sqrt(dim_model)."""
    dim_model = 64
    kwargs = {**tiny_model_kwargs, "dim_model": dim_model, "dim_feedforward": 128}

    model_with_scale = AlphaNovo(**{**kwargs, "scale_embeddings": True})
    model_without_scale = AlphaNovo(**{**kwargs, "scale_embeddings": False})

    expected_scale = math.sqrt(dim_model)
    assert abs(model_with_scale.decoder.embed_scale - expected_scale) < 1e-6, (
        f"Decoder should have embed_scale={expected_scale} when scale_embeddings=True"
    )
    assert model_without_scale.decoder.embed_scale == 1.0, (
        "Decoder should have embed_scale=1.0 when scale_embeddings=False"
    )


def test_tie_embeddings(tiny_model_kwargs: dict) -> None:
    """Test that tie_embeddings ties decoder input/output embeddings."""
    model_with_tie = AlphaNovo(**{**tiny_model_kwargs, "tie_embeddings": True})
    model_without_tie = AlphaNovo(**{**tiny_model_kwargs, "tie_embeddings": False})

    assert model_with_tie.decoder.final.weight is model_with_tie.decoder.aa_encoder.weight, (
        "Decoder final.weight should be same object as aa_encoder.weight when tie_embeddings=True"
    )
    assert model_without_tie.decoder.final.weight is not model_without_tie.decoder.aa_encoder.weight, (
        "Decoder final.weight should NOT be same object as aa_encoder.weight when tie_embeddings=False"
    )


def test_bart_style_config(alphabet: Alphabet) -> None:
    """Test BART-style configuration with all features enabled."""
    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=768,
        n_head=12,
        n_layers=6,
        dim_feedforward=3072,
        dropout=0.1,
        activation="gelu",
        final_layer_norm=True,
        scale_embeddings=True,
        tie_embeddings=True,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        schedule_type="polynomial",
        polynomial_power=1.0,
        context_config=ContextConfig(enabled=False),
    )

    assert model.decoder.embed_scale == math.sqrt(768), "BART scales embeddings"
    assert model.decoder.final.weight is model.decoder.aa_encoder.weight, "BART ties embeddings"
    assert model.encoder.final_norm is not None, "BART has final LN"
    assert model.decoder.final_norm is not None, "BART has final LN"


def test_t5_style_config(alphabet: Alphabet) -> None:
    """Test T5-style configuration."""
    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=512,
        n_head=8,
        n_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        final_layer_norm=True,
        scale_embeddings=False,
        tie_embeddings=True,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        context_config=ContextConfig(enabled=False),
    )

    assert model.decoder.embed_scale == 1.0, "T5 does NOT scale embeddings"
    assert model.decoder.final.weight is model.decoder.aa_encoder.weight, "T5 ties embeddings"
    assert model.encoder.final_norm is not None, "T5 has final LN"
    assert model.decoder.final_norm is not None, "T5 has final LN"


@pytest.fixture
def adamw_checkpoint(tiny_model_kwargs: dict, mock_trainer: MagicMock) -> tuple[AlphaNovo, dict]:
    """Model with AdamW + a fake checkpoint whose optimizer LR differs."""
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "optimizer_config": AdamWConfig(lr=1e-4),
            "override_checkpoint_lr": True,
        }
    )
    model._trainer = mock_trainer

    checkpoint = {
        "alphanovo_decode_direction": "n_to_c",
        "hyper_parameters": {"decode_direction": "n_to_c"},
        "optimizer_states": [{"param_groups": [{"lr": 1e-3, "initial_lr": 1e-3}]}],
        "lr_schedulers": [{"base_lrs": [1e-3], "last_epoch": 5000}],
    }
    return model, checkpoint


@pytest.fixture
def muon_checkpoint(tiny_model_kwargs: dict, mock_trainer: MagicMock) -> tuple[AlphaNovo, dict]:
    """Model with MuonConfig + a fake CombinedMuonAdamW checkpoint."""
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "optimizer_config": MuonConfig(lr=1e-4, adamw_lr=3e-5),
            "override_checkpoint_lr": True,
        }
    )
    model._trainer = mock_trainer

    checkpoint = {
        "alphanovo_decode_direction": "n_to_c",
        "hyper_parameters": {"decode_direction": "n_to_c"},
        "optimizer_states": [
            {
                "muon": {
                    "param_groups": [{"lr": 1e-3, "initial_lr": 1e-3}],
                    "state": {},
                },
                "adamw": {
                    "param_groups": [{"lr": 3e-4, "initial_lr": 3e-4}],
                    "state": {},
                },
            }
        ],
        "lr_schedulers": [{"base_lrs": [1e-3, 3e-4], "last_epoch": 5000}],
    }
    return model, checkpoint


class TestCheckpointDecodeDirection:
    """Tests for fixed per-checkpoint decoding direction."""

    def test_direction_is_saved_in_hyperparameters(self, tiny_model_kwargs):
        model = AlphaNovo(**{**tiny_model_kwargs, "decode_direction": "c_to_n"})

        assert model.hparams.decode_direction == "c_to_n"
        assert model.decoder.decode_direction == "c_to_n"

    def test_direction_is_saved_as_immutable_checkpoint_metadata(self, tiny_model_kwargs):
        model = AlphaNovo(**{**tiny_model_kwargs, "decode_direction": "c_to_n"})
        checkpoint = {}

        model.on_save_checkpoint(checkpoint)

        assert checkpoint["alphanovo_decode_direction"] == "c_to_n"

    def test_mismatched_checkpoint_direction_is_rejected(self, tiny_model_kwargs):
        model = AlphaNovo(**{**tiny_model_kwargs, "decode_direction": "c_to_n"})

        with pytest.raises(ValueError, match="decode_direction mismatch"):
            model.validate_checkpoint_decode_direction({"alphanovo_decode_direction": "n_to_c"})

    def test_legacy_checkpoint_cannot_be_loaded_as_reverse(self, tiny_model_kwargs):
        model = AlphaNovo(**{**tiny_model_kwargs, "decode_direction": "c_to_n"})

        with pytest.raises(ValueError, match="Legacy checkpoints are n_to_c"):
            model.validate_checkpoint_decode_direction({"hyper_parameters": {}})

    def test_load_from_checkpoint_rejects_direction_override(self, tiny_model_kwargs, tmp_path):
        model = AlphaNovo(**{**tiny_model_kwargs, "decode_direction": "n_to_c"})
        checkpoint = {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": lightning_version,
        }
        model.on_save_checkpoint(checkpoint)
        checkpoint_path = tmp_path / "forward.ckpt"
        torch.save(checkpoint, checkpoint_path)

        with pytest.raises(ValueError, match="decode_direction mismatch"):
            AlphaNovo.load_from_checkpoint(
                checkpoint_path,
                alphabet=model.alphabet,
                decode_direction="c_to_n",
                weights_only=False,
            )


class TestOnLoadCheckpointLROverride:
    """Tests for the on_load_checkpoint LR override mechanism."""

    def test_noop_when_disabled(self, adamw_checkpoint):
        """Hook is a no-op when override_checkpoint_lr is False."""
        model, checkpoint = adamw_checkpoint
        model.override_checkpoint_lr = False
        old_lr = checkpoint["optimizer_states"][0]["param_groups"][0]["lr"]

        model.on_load_checkpoint(checkpoint)

        assert checkpoint["optimizer_states"][0]["param_groups"][0]["lr"] == old_lr

    def test_adamw_optimizer_lrs_overwritten(self, adamw_checkpoint):
        """AdamW param-group lr and initial_lr are overwritten."""
        model, checkpoint = adamw_checkpoint

        model.on_load_checkpoint(checkpoint)

        pg = checkpoint["optimizer_states"][0]["param_groups"][0]
        assert pg["lr"] == pytest.approx(1e-4)
        assert pg["initial_lr"] == pytest.approx(1e-4)

    def test_adamw_scheduler_base_lrs_overwritten(self, adamw_checkpoint):
        """AdamW scheduler base_lrs are overwritten."""
        model, checkpoint = adamw_checkpoint

        model.on_load_checkpoint(checkpoint)

        assert checkpoint["lr_schedulers"][0]["base_lrs"] == [pytest.approx(1e-4)]

    def test_muon_optimizer_lrs_overwritten(self, muon_checkpoint):
        """CombinedMuonAdamW param-group LRs are overwritten."""
        model, checkpoint = muon_checkpoint

        model.on_load_checkpoint(checkpoint)

        muon_pg = checkpoint["optimizer_states"][0]["muon"]["param_groups"][0]
        adamw_pg = checkpoint["optimizer_states"][0]["adamw"]["param_groups"][0]
        assert muon_pg["lr"] == pytest.approx(1e-4)
        assert muon_pg["initial_lr"] == pytest.approx(1e-4)
        assert adamw_pg["lr"] == pytest.approx(3e-5)
        assert adamw_pg["initial_lr"] == pytest.approx(3e-5)

    def test_muon_scheduler_base_lrs_overwritten(self, muon_checkpoint):
        """CombinedMuonAdamW scheduler base_lrs are overwritten."""
        model, checkpoint = muon_checkpoint

        model.on_load_checkpoint(checkpoint)

        assert checkpoint["lr_schedulers"][0]["base_lrs"] == [
            pytest.approx(1e-4),
            pytest.approx(3e-5),
        ]

    def test_momentum_buffers_preserved(self, muon_checkpoint):
        """Optimizer momentum/state is not touched by the override."""
        model, checkpoint = muon_checkpoint
        checkpoint["optimizer_states"][0]["muon"]["state"] = {"foo": "bar"}
        checkpoint["optimizer_states"][0]["adamw"]["state"] = {"baz": 42}

        model.on_load_checkpoint(checkpoint)

        assert checkpoint["optimizer_states"][0]["muon"]["state"] == {"foo": "bar"}
        assert checkpoint["optimizer_states"][0]["adamw"]["state"] == {"baz": 42}

    def test_scheduler_last_epoch_preserved(self, muon_checkpoint):
        """Scheduler step counter is not touched by the override."""
        model, checkpoint = muon_checkpoint

        model.on_load_checkpoint(checkpoint)

        assert checkpoint["lr_schedulers"][0]["last_epoch"] == 5000
