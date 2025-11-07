"""Comprehensive tests for the AlphaNovo model and utility classes."""

from collections.abc import Callable

import pytest
import torch
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.dataclasses import ForwardOutput, InferenceOutput


def test_encode_inputs(alphanovo_model: AlphaNovo):
    """Test encode_inputs method."""
    batch_size = 4
    n_peaks = 150
    spectra = torch.randn(batch_size, n_peaks, 2)

    encoder_output, attention_mask = alphanovo_model.encode_inputs(spectra)

    assert isinstance(encoder_output, BaseModelOutput)
    assert encoder_output.last_hidden_state.shape == (batch_size, n_peaks + 1, alphanovo_model.dim_model)
    assert attention_mask.shape == (batch_size, n_peaks + 1)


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

    output = alphanovo_model.forward(
        input_ids,
        encoder_outputs=encoder_output,
        encoder_attention_mask=encoder_attention_mask,
        precursors=precursors,
    )

    assert isinstance(output, ForwardOutput)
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

    assert "valid_greedy_loss" in result
    assert "pred" in result
    assert isinstance(result["valid_greedy_loss"], torch.Tensor)
    assert result["valid_greedy_loss"].requires_grad is False


def test_test_step(alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]) -> None:
    """Test test_step method."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = alphanovo_model.test_step(batch, 0)

    assert isinstance(output, InferenceOutput)
    assert output.gt_tokens is not None
    assert output.precursors is not None
    assert output.prediction is not None
    assert output.conf is not None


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


def test_inference_step_with_generation(
    alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test inference_step with prediction_method='constrained'."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = alphanovo_model.inference_step(batch, prediction_method="constrained")

    assert isinstance(output, InferenceOutput)
    assert output.logits is None
    assert output.prediction is not None
    assert output.generate_prediction is not None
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
    assert output_constrained.generate_prediction is not None


def test_predict_step(alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]) -> None:
    """Test predict_step method."""
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = alphanovo_model.predict_step(batch, 0)

    assert isinstance(output, InferenceOutput)


def test_configure_optimizers(alphanovo_model: AlphaNovo):
    """Test configure_optimizers method."""
    optimizers, schedulers = alphanovo_model.configure_optimizers()

    assert len(optimizers) == 1
    assert isinstance(optimizers[0], torch.optim.Optimizer)
    assert "scheduler" in schedulers
    assert schedulers["interval"] == "step"


def test_on_validation_epoch_end(alphanovo_model: AlphaNovo):
    """Test on_validation_epoch_end resets metrics."""
    alphanovo_model.on_validation_epoch_end()
    # Should not raise any errors


def test_on_test_epoch_end(alphanovo_model: AlphaNovo):
    """Test on_test_epoch_end resets metrics."""
    alphanovo_model.on_test_epoch_end()
    # Should not raise any errors


def test_on_train_epoch_end(alphanovo_model: AlphaNovo):
    """Test on_train_epoch_end method."""
    alphanovo_model.on_train_epoch_end()
    # Should not raise any errors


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
    assert "valid_greedy_loss" in log_names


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
