"""Comprehensive tests for the AlphaNovo model and utility classes."""

import math
from collections.abc import Callable
from unittest.mock import patch

import pytest
import torch
from loguru import logger
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.outputs import ForwardOutput, InferenceOutput
from alphanovo.tokenizers import Alphabet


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
    assert "val/valid_greedy_loss" in result, f"Loss should be in result, got {result.keys()}"
    assert "pred" in result, f"Prediction should be in result, got {result.keys()}"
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
    output = alphanovo_model.predict_step(batch, 0)

    assert isinstance(output, InferenceOutput)


def test_configure_optimizers(alphanovo_model: AlphaNovo):
    """Test configure_optimizers method."""
    # Set up mock trainer with estimated_stepping_batches for scheduler creation
    alphanovo_model.trainer.estimated_stepping_batches = 1000

    optimizers, schedulers = alphanovo_model.configure_optimizers()

    assert len(optimizers) == 1
    assert isinstance(optimizers[0], torch.optim.Optimizer)
    assert "scheduler" in schedulers
    assert schedulers["interval"] == "step"
    assert schedulers["scheduler"] is not None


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


def test_weight_initialization_with_init_std(alphabet: Alphabet) -> None:
    """Test that BART-style weight initialization (N(0, init_std)) is applied correctly.

    When init_std is provided, all Linear weights should be initialized from N(0, init_std),
    biases should be zero, LayerNorm weights should be 1, and LayerNorm biases should be 0.
    """
    from unittest.mock import MagicMock

    from alphanovo.model.context import ContextConfig

    init_std = 0.02  # BART default

    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        init_std=init_std,
        context_config=ContextConfig(enabled=False),
    )

    mock_trainer = MagicMock()
    mock_trainer.precision = "32-true"
    mock_trainer.world_size = 1
    model._trainer = mock_trainer

    # Check that Linear layers have weights with reasonable std (close to init_std)
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            weight_std = module.weight.data.std().item()
            # Allow some tolerance since random initialization has variance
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


def test_weight_initialization_default_none(alphabet: Alphabet) -> None:
    """Test that when init_std=None, PyTorch default initialization is used."""
    from unittest.mock import MagicMock

    from alphanovo.model.context import ContextConfig

    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        init_std=None,  # PyTorch default (xavier_uniform)
        context_config=ContextConfig(enabled=False),
    )

    mock_trainer = MagicMock()
    mock_trainer.precision = "32-true"
    mock_trainer.world_size = 1
    model._trainer = mock_trainer

    # Just verify model is created without error - PyTorch defaults vary by layer type
    assert model is not None
    assert model.init_std is None


def test_configure_optimizers_with_polynomial_schedule(alphabet: Alphabet) -> None:
    """Test configure_optimizers with polynomial schedule (BART-style)."""
    from unittest.mock import MagicMock

    from alphanovo.model.context import ContextConfig
    from alphanovo.model.schedulers import PolynomialWarmupScheduler

    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        schedule_type="polynomial",
        polynomial_power=1.0,
        warmup_iters=100,
        context_config=ContextConfig(enabled=False),
    )

    mock_trainer = MagicMock()
    mock_trainer.precision = "32-true"
    mock_trainer.world_size = 1
    mock_trainer.estimated_stepping_batches = 1000
    model._trainer = mock_trainer

    optimizers, schedulers = model.configure_optimizers()

    assert len(optimizers) == 1
    assert isinstance(schedulers["scheduler"], PolynomialWarmupScheduler)
    assert schedulers["scheduler"].power == 1.0


def test_configure_optimizers_with_lr_scaling(alphabet: Alphabet) -> None:
    """Test configure_optimizers with LR scaling based on effective batch size.

    Note: The scheduler sets initial LR to 0 at step 0 (warmup phase). We check
    the scheduler's base_lrs which stores the computed scaled LR.
    """
    from unittest.mock import MagicMock, PropertyMock

    from alphanovo.model.context import ContextConfig

    base_lr = 1e-4
    reference_batch_size = 256
    batch_size = 64
    accumulate_grad_batches = 1
    num_devices = 2
    num_nodes = 2  # world_size = num_devices * num_nodes = 4

    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        lr=base_lr,
        lr_scaling=True,
        reference_batch_size=reference_batch_size,
        context_config=ContextConfig(enabled=False),
    )

    # Set up mock trainer with proper datamodule structure
    mock_trainer = MagicMock()
    mock_trainer.precision = "32-true"
    type(mock_trainer).world_size = PropertyMock(return_value=num_devices * num_nodes)
    mock_trainer.estimated_stepping_batches = 1000
    mock_trainer.accumulate_grad_batches = accumulate_grad_batches
    mock_trainer.num_devices = num_devices
    mock_trainer.num_nodes = num_nodes

    # Mock the dataloader to return batch_size
    mock_dataloader = MagicMock()
    mock_dataloader.batch_size = batch_size
    mock_datamodule = MagicMock()
    mock_datamodule.train_dataloader.return_value = mock_dataloader
    mock_trainer.datamodule = mock_datamodule

    model._trainer = mock_trainer

    optimizers, schedulers = model.configure_optimizers()

    assert len(optimizers) == 1

    # The scheduler base_lrs contains the scaled LR (before warmup adjustment)
    # effective_batch_size = batch_size * accumulate * devices * nodes = 64 * 1 * 2 * 2 = 256
    # scale_factor = 256 / 256 = 1.0
    # scaled_lr = 1e-4 * 1.0 = 1e-4
    world_size = num_devices * num_nodes
    expected_lr = base_lr * (batch_size * accumulate_grad_batches * world_size) / reference_batch_size

    # Check scheduler's base_lrs (the configured peak LR before warmup/decay adjustments)
    scheduler = schedulers["scheduler"]
    actual_base_lr = scheduler.base_lrs[0]
    assert abs(actual_base_lr - expected_lr) < 1e-10, f"Expected base_lr {expected_lr}, got {actual_base_lr}"

    # Also verify the LR at peak warmup (after warmup_iters steps)
    # Step the scheduler to warmup_iters to verify peak LR
    for _ in range(scheduler.warmup_iters):
        scheduler.step()
    peak_lr = scheduler.get_lr()[0]
    assert abs(peak_lr - expected_lr) < 1e-10, f"Expected peak_lr {expected_lr}, got {peak_lr}"


def test_configure_optimizers_with_adafactor(alphabet: Alphabet) -> None:
    """Test configure_optimizers with Adafactor optimizer (T5-style)."""
    from unittest.mock import MagicMock

    from transformers.optimization import Adafactor, AdafactorSchedule

    from alphanovo.model.context import ContextConfig

    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        optimizer_type="adafactor",
        schedule_type="inverse_sqrt",
        warmup_iters=100,
        context_config=ContextConfig(enabled=False),
    )

    mock_trainer = MagicMock()
    mock_trainer.precision = "32-true"
    mock_trainer.world_size = 1
    mock_trainer.estimated_stepping_batches = 1000
    model._trainer = mock_trainer

    optimizers, schedulers = model.configure_optimizers()

    assert len(optimizers) == 1
    assert isinstance(optimizers[0], Adafactor), f"Expected Adafactor, got {type(optimizers[0])}"
    assert schedulers["interval"] == "step"
    # When using inverse_sqrt schedule, AdafactorSchedule is used
    assert isinstance(schedulers["scheduler"], AdafactorSchedule), (
        f"Expected AdafactorSchedule, got {type(schedulers['scheduler'])}"
    )


def test_configure_optimizers_adafactor_with_relative_step(alphabet: Alphabet) -> None:
    """Test that Adafactor uses relative_step=True with inverse_sqrt schedule."""
    from unittest.mock import MagicMock

    from transformers.optimization import Adafactor, AdafactorSchedule

    from alphanovo.model.context import ContextConfig

    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        optimizer_type="adafactor",
        schedule_type="inverse_sqrt",
        warmup_iters=100,
        context_config=ContextConfig(enabled=False),
    )

    mock_trainer = MagicMock()
    mock_trainer.precision = "32-true"
    mock_trainer.world_size = 1
    mock_trainer.estimated_stepping_batches = 1000
    model._trainer = mock_trainer

    optimizers, schedulers = model.configure_optimizers()

    optimizer = optimizers[0]
    assert isinstance(optimizer, Adafactor)
    # Check that AdafactorSchedule is used (which handles relative_step internally)
    assert isinstance(schedulers["scheduler"], AdafactorSchedule), (
        "Adafactor with inverse_sqrt should use AdafactorSchedule"
    )
    # The optimizer should have relative_step enabled in its defaults
    assert optimizer.defaults.get("relative_step", False), "Adafactor should have relative_step=True in defaults"


def test_final_layer_norm_encoder(alphabet: Alphabet) -> None:
    """Test that final_layer_norm adds LayerNorm to encoder output."""

    from alphanovo.model.context import ContextConfig

    # Create model WITH final_layer_norm
    model_with_norm = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        final_layer_norm=True,
        context_config=ContextConfig(enabled=False),
    )

    # Create model WITHOUT final_layer_norm
    model_without_norm = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        final_layer_norm=False,
        context_config=ContextConfig(enabled=False),
    )

    # Check encoder norm is set correctly
    assert model_with_norm.encoder.transformer_encoder.norm is not None, (
        "Encoder should have final LayerNorm when final_layer_norm=True"
    )
    assert model_without_norm.encoder.transformer_encoder.norm is None, (
        "Encoder should NOT have final LayerNorm when final_layer_norm=False"
    )


def test_final_layer_norm_decoder(alphabet: Alphabet) -> None:
    """Test that final_layer_norm adds LayerNorm to decoder output."""
    from alphanovo.model.context import ContextConfig

    # Create model WITH final_layer_norm
    model_with_norm = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        final_layer_norm=True,
        context_config=ContextConfig(enabled=False),
    )

    # Create model WITHOUT final_layer_norm
    model_without_norm = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        final_layer_norm=False,
        context_config=ContextConfig(enabled=False),
    )

    # Check decoder norm is set correctly
    assert model_with_norm.decoder.transformer_decoder.norm is not None, (
        "Decoder should have final LayerNorm when final_layer_norm=True"
    )
    assert model_without_norm.decoder.transformer_decoder.norm is None, (
        "Decoder should NOT have final LayerNorm when final_layer_norm=False"
    )


def test_scale_embeddings(alphabet: Alphabet) -> None:
    """Test that scale_embeddings scales decoder embeddings by sqrt(dim_model)."""
    from alphanovo.model.context import ContextConfig

    dim_model = 64

    # Create model WITH scale_embeddings
    model_with_scale = AlphaNovo(
        alphabet=alphabet,
        dim_model=dim_model,
        n_head=2,
        n_layers=1,
        dim_feedforward=128,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        scale_embeddings=True,
        context_config=ContextConfig(enabled=False),
    )

    # Create model WITHOUT scale_embeddings
    model_without_scale = AlphaNovo(
        alphabet=alphabet,
        dim_model=dim_model,
        n_head=2,
        n_layers=1,
        dim_feedforward=128,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        scale_embeddings=False,
        context_config=ContextConfig(enabled=False),
    )

    # Check embed_scale is set correctly
    expected_scale = math.sqrt(dim_model)
    assert abs(model_with_scale.decoder.embed_scale - expected_scale) < 1e-6, (
        f"Decoder should have embed_scale={expected_scale} when scale_embeddings=True"
    )
    assert model_without_scale.decoder.embed_scale == 1.0, (
        "Decoder should have embed_scale=1.0 when scale_embeddings=False"
    )


def test_tie_embeddings(alphabet: Alphabet) -> None:
    """Test that tie_embeddings ties decoder input/output embeddings."""
    from alphanovo.model.context import ContextConfig

    # Create model WITH tie_embeddings
    model_with_tie = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        tie_embeddings=True,
        context_config=ContextConfig(enabled=False),
    )

    # Create model WITHOUT tie_embeddings
    model_without_tie = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        tie_embeddings=False,
        context_config=ContextConfig(enabled=False),
    )

    # Check that weights are tied (same object) when tie_embeddings=True
    assert model_with_tie.decoder.final.weight is model_with_tie.decoder.aa_encoder.weight, (
        "Decoder final.weight should be same object as aa_encoder.weight when tie_embeddings=True"
    )

    # Check that weights are NOT tied when tie_embeddings=False
    assert model_without_tie.decoder.final.weight is not model_without_tie.decoder.aa_encoder.weight, (
        "Decoder final.weight should NOT be same object as aa_encoder.weight when tie_embeddings=False"
    )


def test_bart_style_config(alphabet: Alphabet) -> None:
    """Test BART-style configuration with all features enabled."""
    from alphanovo.model.context import ContextConfig

    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=768,
        n_head=12,
        n_layers=6,
        dim_feedforward=3072,
        dropout=0.1,
        activation="gelu",
        norm_first=False,  # Post-LN
        final_layer_norm=True,
        scale_embeddings=True,
        tie_embeddings=True,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        optimizer_type="adamw",
        schedule_type="polynomial",
        polynomial_power=1.0,
        context_config=ContextConfig(enabled=False),
    )

    # Verify BART-style settings
    assert model.decoder.embed_scale == math.sqrt(768), "BART scales embeddings"
    assert model.decoder.final.weight is model.decoder.aa_encoder.weight, "BART ties embeddings"
    assert model.encoder.transformer_encoder.norm is not None, "BART has final LN"
    assert model.decoder.transformer_decoder.norm is not None, "BART has final LN"


def test_t5_style_config(alphabet: Alphabet) -> None:
    """Test T5-style configuration."""
    from alphanovo.model.context import ContextConfig

    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=512,
        n_head=8,
        n_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        norm_first=True,  # Pre-LN
        final_layer_norm=True,
        scale_embeddings=False,  # T5 doesn't scale embeddings
        tie_embeddings=True,
        num_return_sequences=1,
        n_beams=1,
        max_length=20,
        context_config=ContextConfig(enabled=False),
    )

    # Verify T5-style settings
    assert model.decoder.embed_scale == 1.0, "T5 does NOT scale embeddings"
    assert model.decoder.final.weight is model.decoder.aa_encoder.weight, "T5 ties embeddings"
    assert model.encoder.transformer_encoder.norm is not None, "T5 has final LN"
    assert model.decoder.transformer_decoder.norm is not None, "T5 has final LN"
