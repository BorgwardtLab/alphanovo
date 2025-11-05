"""Comprehensive tests for the AlphaNovo model and utility classes."""

from collections.abc import Callable

import pytest
import torch
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.utils import ForwardOutput, InferenceOutput


def test_init_default(tiny_alphanovo_model: AlphaNovo):
    """Test initialization with default parameters."""
    model = tiny_alphanovo_model
    assert model.alphabet is not None
    assert model.encoder is not None
    assert model.decoder is not None


def test_init_custom_params(alphabet):
    """Test initialization with custom parameters."""
    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=256,
        n_head=4,
        n_layers=6,
        max_length=50,
        min_peptide_len=8,
    )
    assert model.dim_model == 256
    assert model.n_head == 4
    assert model.max_length == 50
    assert model.min_peptide_len == 8


def test_get_encoder(tiny_alphanovo_model: AlphaNovo):
    """Test get_encoder method."""
    model = tiny_alphanovo_model
    encoder = model.get_encoder()
    assert encoder is not None
    assert encoder == model.encoder


def test_get_decoder(tiny_alphanovo_model: AlphaNovo):
    """Test get_decoder method."""
    model = tiny_alphanovo_model
    decoder = model.get_decoder()
    assert decoder is not None
    assert decoder == model.decoder


def test_encode_inputs(tiny_alphanovo_model: AlphaNovo):
    """Test encode_inputs method."""
    model = tiny_alphanovo_model
    batch_size = 4
    n_peaks = 150
    spectra = torch.randn(batch_size, n_peaks, 2)

    encoder_output, attention_mask = model.encode_inputs(spectra)

    assert isinstance(encoder_output, BaseModelOutput)
    assert encoder_output.last_hidden_state.shape == (batch_size, n_peaks + 1, model.dim_model)
    assert attention_mask.shape == (batch_size, n_peaks + 1)


def test_prepare_inputs_for_generation(tiny_alphanovo_model: AlphaNovo):
    """Test prepare_inputs_for_generation method."""
    model = tiny_alphanovo_model
    input_ids = torch.tensor([[1, 2, 3, 4]])
    encoder_output = BaseModelOutput(last_hidden_state=torch.randn(1, 100, model.dim_model))
    encoder_attention_mask = torch.ones(1, 100, dtype=torch.bool)
    precursors = torch.tensor([[500.0, 2.0, 250.0]])

    inputs = model.prepare_inputs_for_generation(
        input_ids,
        encoder_outputs=encoder_output,
        encoder_attention_mask=encoder_attention_mask,
        precursors=precursors,
    )

    assert "input_ids" in inputs
    assert torch.equal(inputs["encoder_outputs"].last_hidden_state, encoder_output.last_hidden_state)
    assert torch.equal(inputs["encoder_attention_mask"], encoder_attention_mask)
    assert torch.equal(inputs["precursors"], precursors)


def test_prepare_logits_for_generation(tiny_alphanovo_model: AlphaNovo):
    """Test prepare_logits_for_generation method."""
    model = tiny_alphanovo_model
    logits = torch.randn(1, 10, model.alphabet.vocab_size)

    # Should return logits unchanged
    result = model.prepare_logits_for_generation(logits, cur_len=5)
    assert torch.equal(result, logits)


def test_expand_inputs_for_generation(tiny_alphanovo_model: AlphaNovo):
    """Test _expand_inputs_for_generation method."""
    model = tiny_alphanovo_model
    input_ids = torch.tensor([[1, 2, 3]])
    encoder_output = BaseModelOutput(last_hidden_state=torch.randn(1, 50, model.dim_model))
    encoder_attention_mask = torch.ones(1, 50, dtype=torch.bool)
    precursors = torch.tensor([[500.0, 2.0, 250.0]])

    model_kwargs = {
        "encoder_outputs": encoder_output,
        "encoder_attention_mask": encoder_attention_mask,
        "precursors": precursors,
    }

    expanded_ids, expanded_kwargs = model._expand_inputs_for_generation(input_ids, expand_size=3, **model_kwargs)

    assert expanded_ids.shape == (3, 3)
    assert expanded_kwargs["encoder_outputs"].last_hidden_state.shape == (3, 50, model.dim_model)
    assert expanded_kwargs["encoder_attention_mask"].shape == (3, 50)
    assert expanded_kwargs["precursors"].shape == (3, 3)


def test_forward(tiny_alphanovo_model: AlphaNovo):
    """Test forward method."""
    model = tiny_alphanovo_model
    batch_size = 2
    seq_len = 10

    input_ids = torch.randint(0, model.alphabet.vocab_size, (batch_size, seq_len))
    encoder_output = BaseModelOutput(last_hidden_state=torch.randn(batch_size, 50, model.dim_model))
    encoder_attention_mask = torch.ones(batch_size, 50, dtype=torch.bool)
    precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])

    output = model.forward(
        input_ids,
        encoder_outputs=encoder_output,
        encoder_attention_mask=encoder_attention_mask,
        precursors=precursors,
    )

    assert isinstance(output, ForwardOutput)
    # +1 for the precursor information
    assert output.logits.shape == (batch_size, seq_len + 1, model.alphabet.vocab_size)


def test_forward_missing_encoder_outputs(tiny_alphanovo_model: AlphaNovo):
    """Test forward raises error when encoder_outputs is None."""
    model = tiny_alphanovo_model
    input_ids = torch.tensor([[1, 2, 3]])
    precursors = torch.tensor([[500.0, 2.0, 250.0]])

    with pytest.raises(ValueError, match="encoder_outputs must be provided"):
        model.forward(input_ids, encoder_outputs=None, precursors=precursors)


def test_forward_missing_precursors(tiny_alphanovo_model: AlphaNovo):
    """Test forward raises error when precursors is None."""
    model = tiny_alphanovo_model
    input_ids = torch.tensor([[1, 2, 3]])
    encoder_output = BaseModelOutput(last_hidden_state=torch.randn(1, 50, model.dim_model))

    with pytest.raises(ValueError, match="precursors must be provided"):
        model.forward(input_ids, encoder_outputs=encoder_output, precursors=None)


def test_training_step(tiny_alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]) -> None:
    """Test training_step method."""
    model = tiny_alphanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=10)
    loss = model.training_step(batch, 0)

    assert isinstance(loss, torch.Tensor)
    assert loss.requires_grad


def test_validation_step(tiny_alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]) -> None:
    """Test validation_step method."""
    model = tiny_alphanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=10)
    result = model.validation_step(batch, 0)

    assert "valid_greedy_loss" in result
    assert "pred" in result
    assert isinstance(result["valid_greedy_loss"], torch.Tensor)
    assert result["valid_greedy_loss"].requires_grad is False


def test_test_step(tiny_alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]) -> None:
    """Test test_step method."""
    model = tiny_alphanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = model.test_step(batch, 0)

    assert isinstance(output, InferenceOutput)
    assert output.gt_tokens is not None
    assert output.precursors is not None
    assert output.greedy_prediction is not None
    assert output.conf is not None


def test_inference_step_with_logits(
    tiny_alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test inference_step with return_logits=True."""
    model = tiny_alphanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = model.inference_step(batch, predict_greedy=True, predict_generate=False)

    assert isinstance(output, InferenceOutput)
    assert output.logits is not None
    assert output.conf is not None
    assert output.greedy_prediction is not None
    assert output.gen_pred is None


def test_inference_step_with_generation(
    tiny_alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test inference_step with return_gen=True."""
    model = tiny_alphanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = model.inference_step(batch, predict_greedy=False, predict_generate=True)

    assert isinstance(output, InferenceOutput)
    assert output.logits is None
    assert output.gen_pred is not None


def test_inference_step_with_both(
    tiny_alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test inference_step with both return_logits and return_gen."""
    model = tiny_alphanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = model.inference_step(batch, predict_greedy=True, predict_generate=True)

    assert output.logits is not None
    assert output.gen_pred is not None


def test_predict_step(tiny_alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]) -> None:
    """Test predict_step method."""
    model = tiny_alphanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = model.predict_step(batch, 0)

    assert isinstance(output, InferenceOutput)


def test_configure_optimizers(tiny_alphanovo_model: AlphaNovo):
    """Test configure_optimizers method."""
    model = tiny_alphanovo_model
    optimizers, schedulers = model.configure_optimizers()

    assert len(optimizers) == 1
    assert isinstance(optimizers[0], torch.optim.Optimizer)
    assert "scheduler" in schedulers
    assert schedulers["interval"] == "step"


def test_on_validation_epoch_end(tiny_alphanovo_model: AlphaNovo):
    """Test on_validation_epoch_end resets metrics."""
    model = tiny_alphanovo_model
    model.on_validation_epoch_end()
    # Should not raise any errors


def test_on_test_epoch_end(tiny_alphanovo_model: AlphaNovo):
    """Test on_test_epoch_end resets metrics."""
    model = tiny_alphanovo_model
    model.on_test_epoch_end()
    # Should not raise any errors


def test_on_train_epoch_end(tiny_alphanovo_model: AlphaNovo):
    """Test on_train_epoch_end method."""
    model = tiny_alphanovo_model
    model.on_train_epoch_end()
    # Should not raise any errors


def test_inference_step_spec_idx_preserved(
    tiny_alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test that spec_idx is preserved in inference output."""
    model = tiny_alphanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = model.inference_step(batch, predict_greedy=False, predict_generate=True)

    assert output.spec_idx is not None
    assert torch.equal(output.spec_idx, batch["spec_idx"])


def test_inference_step_precursors_preserved(
    tiny_alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test that precursors are preserved in inference output."""
    model = tiny_alphanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = model.inference_step(batch, predict_greedy=False, predict_generate=True)

    assert output.precursors is not None
    assert torch.equal(output.precursors, batch["precursors"])


def test_validation_step_logs_metrics(
    tiny_alphanovo_model: AlphaNovo, create_test_batch: Callable[[int, int], BatchDict]
) -> None:
    """Test that validation_step logs metrics properly."""
    model = tiny_alphanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=10)

    # Mock the log method to track calls
    log_calls = []
    original_log = model.log

    def mock_log(*args, **kwargs):
        log_calls.append((args, kwargs))
        return original_log(*args, **kwargs)

    model.log = mock_log

    model.validation_step(batch, 0)

    # Should log valid_loss
    log_names = [args[0] if args else kwargs.get("name") for args, kwargs in log_calls]
    assert "valid_greedy_loss" in log_names
