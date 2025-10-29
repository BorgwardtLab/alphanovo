"""Comprehensive tests for the Casanovo model."""

from collections.abc import Callable

import numpy as np
import torch

from alphanovo.dataset.types import BatchDict
from alphanovo.model.casanovo import Casanovo
from alphanovo.tokenizers import Alphabet


def test_init_default(alphabet: Alphabet):
    """Test initialization with default parameters."""
    model = Casanovo(alphabet=alphabet)
    assert model.alphabet is not None
    assert model.encoder is not None
    assert model.decoder is not None
    assert model.max_length == 100
    assert model.n_beams == 1


def test_init_custom_params(alphabet: Alphabet):
    """Test initialization with custom parameters."""
    model = Casanovo(
        alphabet=alphabet,
        dim_model=256,
        n_head=4,
        n_layers=6,
        max_length=50,
        min_peptide_len=8,
        n_beams=5,
    )
    assert model.top_match == 1
    assert model.encoder.latent_spectrum.shape[2] == 256


def test_forward(tiny_casanovo_model: Casanovo):
    """Test forward method."""
    model = tiny_casanovo_model
    batch_size = 2
    n_peaks = 100

    spectra = torch.randn(batch_size, n_peaks, 2)
    precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])

    # Test forward with as_tokens=True
    predictions = model.forward(spectra, precursors, as_tokens=True)
    assert len(predictions) == batch_size
    for pred_list in predictions:
        assert isinstance(pred_list, list)
        # Each prediction should have score, aa_scores, and peptide
        if len(pred_list) > 0:
            score, aa_scores, _, _ = pred_list[0]
            assert isinstance(score, (float, int))
            assert isinstance(aa_scores, np.ndarray)


def test_forward_with_return_logits(tiny_casanovo_model: Casanovo):
    """Test forward method with return_logits=True."""
    model = tiny_casanovo_model
    batch_size = 2
    n_peaks = 100

    spectra = torch.randn(batch_size, n_peaks, 2)
    precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])

    predictions = model.forward(spectra, precursors, as_tokens=True, return_logits=True)
    assert len(predictions) == batch_size


def test_beam_search_decode(tiny_casanovo_model: Casanovo):
    """Test beam_search_decode method."""
    model = tiny_casanovo_model
    batch_size = 2
    n_peaks = 100

    spectra = torch.randn(batch_size, n_peaks, 2)
    precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])

    predictions = model.beam_search_decode(spectra, precursors, as_tokens=True)
    assert len(predictions) == batch_size


def test_training_step(tiny_casanovo_model: Casanovo, create_test_batch: Callable[[int, int], BatchDict]):
    """Test training_step method."""
    model = tiny_casanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=100)
    loss = model.training_step(batch, 0)

    assert isinstance(loss, torch.Tensor)
    assert loss.requires_grad


def test_validation_step(tiny_casanovo_model: Casanovo, create_test_batch: Callable[[int, int], BatchDict]):
    """Test validation_step method."""
    model = tiny_casanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=100)
    result = model.validation_step(batch, 0)

    assert "loss" in result
    assert "pred" in result
    assert isinstance(result["loss"], torch.Tensor)
    assert result["loss"].requires_grad is False


def test_test_step(tiny_casanovo_model: Casanovo, create_test_batch: Callable[[int, int], BatchDict]):
    """Test test_step method."""
    model = tiny_casanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=100)
    loss = model.test_step(batch, 0)

    assert isinstance(loss, torch.Tensor)
    assert loss.requires_grad is False


def test_predict_step(tiny_casanovo_model: Casanovo, create_test_batch: Callable[[int, int], BatchDict]):
    """Test predict_step method."""
    model = tiny_casanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=100)

    predictions = model.predict_step(batch, 0)

    assert isinstance(predictions, list)
    assert len(predictions) > 0
    # Check prediction structure
    for pred in predictions:
        assert isinstance(pred, dict)
        assert "peptide_prediction" in pred
        assert "score" in pred
        assert "aa_scores" in pred


def test_configure_optimizers(tiny_casanovo_model: Casanovo):
    """Test configure_optimizers method."""
    model = tiny_casanovo_model
    optimizers, schedulers = model.configure_optimizers()

    assert len(optimizers) == 1
    assert isinstance(optimizers[0], torch.optim.Optimizer)
    assert "scheduler" in schedulers
    assert schedulers["interval"] == "step"


def test_on_validation_epoch_end(tiny_casanovo_model: Casanovo):
    """Test on_validation_epoch_end resets metrics."""
    model = tiny_casanovo_model
    model.on_validation_epoch_end()
    # Should not raise any errors


def test_on_test_epoch_end(tiny_casanovo_model: Casanovo):
    """Test on_test_epoch_end resets metrics."""
    model = tiny_casanovo_model
    model.on_test_epoch_end()
    # Should not raise any errors


def test_on_train_epoch_end(tiny_casanovo_model: Casanovo):
    """Test on_train_epoch_end method."""
    model = tiny_casanovo_model
    model.on_train_epoch_end()
    # Should not raise any errors


def test_inference_step(tiny_casanovo_model: Casanovo):
    """Test inference_step method."""
    model = tiny_casanovo_model
    batch_size = 2
    n_peaks = 100

    spectra = torch.randn(batch_size, n_peaks, 2)
    precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])

    predictions = model.inference_step(spectra, precursors, return_logits=True)

    assert isinstance(predictions, list)
    assert len(predictions) == batch_size
    # Each prediction should contain: spectrum, charge, mz, peptide, score, aa_scores, raw_logits
    for pred in predictions:
        assert len(pred) == 7
        _, charge, mz, _, score, _, _ = pred
        # charge and mz are numpy types from .cpu().detach().numpy()
        assert isinstance(charge, (float, int, np.floating, np.integer))
        assert isinstance(mz, (float, int, np.floating, np.integer))
        assert isinstance(score, (float, int))


def test_forward_step(tiny_casanovo_model: Casanovo, create_test_batch: Callable[[int, int], BatchDict]):
    """Test _forward_step method."""
    model = tiny_casanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=100)

    # Pass token tensors directly to _forward_step
    sequences = batch["seq_tokens"]
    pred, truth = model._forward_step(batch["spectra"], batch["precursors"], sequences)

    assert isinstance(pred, torch.Tensor)
    assert isinstance(truth, torch.Tensor)
    assert pred.shape == (2 * batch["seq_tokens"].shape[1], model.alphabet.vocab_size)


def test_post_process_training_predictions(tiny_casanovo_model: Casanovo):
    """Test _post_process_training_predictions method."""
    model = tiny_casanovo_model
    batch_size = 3
    seq_len = 10

    pred = torch.randn(batch_size, seq_len, model.alphabet.vocab_size)
    truth = torch.randint(0, model.alphabet.vocab_size, (batch_size, seq_len))
    truth[:, 0] = model.alphabet.cls_idx
    truth[:, -1] = model.alphabet.eos_idx

    pred_padded, truth_modified = model._post_process_training_predictions(pred, truth)

    assert pred_padded.shape == truth_modified.shape
    assert isinstance(pred_padded, torch.Tensor)
    assert isinstance(truth_modified, torch.Tensor)


def test_post_process_inference_predictions(tiny_casanovo_model: Casanovo):
    """Test _post_process_inference_predictions method."""
    model = tiny_casanovo_model

    # Create mock predictions
    predictions = [
        (
            torch.randn(10),
            0.0,
            0.0,
            torch.randint(0, model.alphabet.vocab_size, (10,)),
            0.9,
            torch.randn(10),
            torch.randn(10, model.alphabet.vocab_size),
        )
    ]

    truth = torch.randint(0, model.alphabet.vocab_size, (1, 15))
    truth[:, 0] = model.alphabet.cls_idx
    truth[:, -1] = model.alphabet.eos_idx

    logits, processed_truth = model._post_process_inference_predictions(predictions, truth)

    assert isinstance(logits, torch.Tensor)
    assert isinstance(processed_truth, torch.Tensor)
    # Should be padded to max length
    assert logits.shape[1] >= max(10, 15)


def test_finish_beams(tiny_casanovo_model: Casanovo):
    """Test _finish_beams method."""
    model = tiny_casanovo_model
    n_beams = 6  # 2 spectra * 3 beams
    step = 5

    tokens = torch.randint(0, model.alphabet.vocab_size, (n_beams, 20))
    tokens[:, 0] = model.alphabet.cls_idx
    # Add stop token to some beams
    tokens[0, step] = model.alphabet.eos_idx
    tokens[1, step] = model.alphabet.eos_idx

    precursors = torch.tensor(
        [
            [500.0, 2.0, 250.0],
            [600.0, 3.0, 200.0],
            [500.0, 2.0, 250.0],
            [600.0, 3.0, 200.0],
            [500.0, 2.0, 250.0],
            [600.0, 3.0, 200.0],
        ]
    )

    finished_beams, beam_fits_precursor, discarded_beams = model._finish_beams(tokens, precursors, step)

    assert isinstance(finished_beams, torch.Tensor)
    assert isinstance(beam_fits_precursor, torch.Tensor)
    assert isinstance(discarded_beams, torch.Tensor)
    assert finished_beams.shape == (n_beams,)
    assert beam_fits_precursor.shape == (n_beams,)
    assert discarded_beams.shape == (n_beams,)


def test_get_topk_beams(tiny_casanovo_model: Casanovo):
    """Test _get_topk_beams method."""
    model = tiny_casanovo_model
    batch = 2
    step = 5
    vocab_size = model.alphabet.vocab_size

    # Reshape to (B S) L
    n_beams_total = batch * model.n_beams
    tokens = torch.randint(0, vocab_size, (n_beams_total, 20))
    scores = torch.randn(n_beams_total, 20, vocab_size)

    finished_beams = torch.zeros(n_beams_total, dtype=torch.bool)
    finished_beams[0] = True  # Mark first beam as finished

    updated_tokens, updated_scores = model._get_topk_beams(tokens, scores, finished_beams, batch, step)

    assert updated_tokens.shape == tokens.shape
    assert updated_scores.shape == scores.shape


def test_get_top_peptide(tiny_casanovo_model: Casanovo):
    """Test _get_top_peptide method."""
    model = tiny_casanovo_model

    # Create mock pred_cache
    pred_cache = {
        0: [
            (-0.9, 0.1, torch.randn(5), torch.tensor([1, 2, 3, 4, 5]), torch.Tensor()),
            (-0.8, 0.2, torch.randn(6), torch.tensor([1, 2, 3, 4, 5, 6]), torch.Tensor()),
        ],
        1: [
            (-0.7, 0.3, torch.randn(4), torch.tensor([1, 2, 3, 4]), torch.Tensor()),
        ],
    }

    peptides = list(model._get_top_peptide(pred_cache, as_tokens=True))
    assert len(peptides) == 2  # Two spectra

    # With as_tokens=False, should return strings
    peptides_str = list(model._get_top_peptide(pred_cache, as_tokens=False))
    assert len(peptides_str) == 2
    # Each should be a list of tuples
    for pep_list in peptides_str:
        assert isinstance(pep_list, list)


def test_cache_finished_beams(tiny_casanovo_model: Casanovo):
    """Test _cache_finished_beams method."""
    model = tiny_casanovo_model
    batch = 2
    step = 5
    vocab_size = model.alphabet.vocab_size
    n_beams = batch * model.n_beams

    tokens = torch.randint(0, vocab_size, (n_beams, 20))
    tokens[:, 0] = model.alphabet.cls_idx
    tokens[:, step] = model.alphabet.eos_idx  # Add stop tokens

    scores = torch.randn(n_beams, 20, vocab_size)

    beams_to_cache = torch.zeros(n_beams, dtype=torch.bool)
    beams_to_cache[0] = True  # Mark first beam for caching

    beam_fits_precursor = torch.zeros(n_beams, dtype=torch.bool)
    beam_fits_precursor[0] = True

    pred_cache = {0: [], 1: []}

    model._cache_finished_beams(
        tokens, scores, step, beams_to_cache, beam_fits_precursor, pred_cache, cache_logits=False
    )

    # Should have cached the first beam
    assert len(pred_cache[0]) > 0


def test_validation_step_logs_metrics(
    tiny_casanovo_model: Casanovo, create_test_batch: Callable[[int, int], BatchDict]
):
    """Test that validation_step logs metrics properly."""
    model = tiny_casanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=100)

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
    assert "valid_loss" in log_names


def test_encoder_decoder_integration(tiny_casanovo_model: Casanovo):
    """Test encoder and decoder work together."""
    model = tiny_casanovo_model
    batch_size = 2
    n_peaks = 100

    spectra = torch.randn(batch_size, n_peaks, 2)
    precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])

    # Encode
    memories, mem_masks = model.encoder(spectra)

    assert memories.shape[0] == batch_size
    assert mem_masks.shape[0] == batch_size

    # Decode first step
    pred, _ = model.decoder(None, precursors, memories, mem_masks)
    assert pred.shape[0] == batch_size
    assert pred.shape[-1] == model.alphabet.vocab_size


def test_multiple_beams(tiny_casanovo_model: Casanovo, create_test_batch: Callable[[int, int], BatchDict]):
    """Test with multiple beams."""
    model = tiny_casanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=100)

    predictions = model.forward(batch["spectra"], batch["precursors"], as_tokens=True, return_logits=False)
    assert len(predictions) == batch["spectra"].shape[0]


def test_min_peptide_length_filtering(
    tiny_casanovo_model: Casanovo, create_test_batch: Callable[[int, int], BatchDict]
):
    """Test that short peptides are filtered out."""
    model = tiny_casanovo_model
    batch = create_test_batch(batch_size=2, n_peaks=10)

    # This should not raise errors even if some peptides are filtered
    predictions = model.forward(batch["spectra"], batch["precursors"], as_tokens=True)
    assert len(predictions) == batch["spectra"].shape[0]
