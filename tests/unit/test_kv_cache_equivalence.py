"""Compare peptide generation, beam ancestry and checkpoint weights across inference paths."""

import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.cache import DecoderCache
from alphanovo.model.outputs import InferenceOutput

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]


@pytest.fixture
def make_model(tiny_model_kwargs):
    def make(beams=3, activation="swiglu"):
        torch.manual_seed(4139)
        return AlphaNovo(
            **{
                **tiny_model_kwargs,
                "n_head": 4,
                "dim_model": 32,
                "n_layers": 3,
                "activation": activation,
                "n_beams": beams,
                "num_return_sequences": beams,
                "max_length": 12,
            }
        ).eval()

    return make


def assert_same_predictions(actual: InferenceOutput, expected: InferenceOutput) -> None:
    assert torch.equal(actual.prediction, expected.prediction)
    assert torch.equal(actual.chosen_direction, expected.chosen_direction)
    torch.testing.assert_close(actual.token_scores, expected.token_scores, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(actual.conf, expected.conf, atol=1e-5, rtol=0.0)


def batch_on_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()} | {"gt_tokens": None}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prediction_method", ["greedy", "constrained"])
@pytest.mark.parametrize("activation", ["swiglu", "gelu"])
@torch.inference_mode()
def test_kv_cache_does_not_change_inference(
    make_model, create_test_batch, monkeypatch, prediction_method, activation, device
):
    model = make_model(activation=activation).to(device)
    batch = batch_on_device(create_test_batch(batch_size=2, n_peaks=60), device)
    model.use_kv_cache = False
    reference = model.inference_step(batch, prediction_method=prediction_method)

    model.use_kv_cache = True
    checkpoint_keys = model.state_dict().keys()
    make_cache = model._create_kv_cache
    caches = []

    def capture_cache(beams):
        cache = make_cache(beams)
        caches.append(cache)
        return cache

    monkeypatch.setattr(model, "_create_kv_cache", capture_cache)
    assert_same_predictions(model.inference_step(batch, prediction_method=prediction_method), reference)

    spectra, beams = batch["spectra"].size(0), 3 if prediction_method == "constrained" else 1
    assert len(caches) == len(model.decoders)
    for cache in caches:
        assert cache.self_kv.shape[2] == spectra * beams
        assert cache.self_kv.shape[-2] == model.decoder.pos_embedding.num_embeddings
        assert cache.cross_kv.shape[2] == spectra
        assert cache.cross_mask.shape == (spectra, 1, 1, cache.cross_kv.size(-2))
    assert model.state_dict().keys() == checkpoint_keys


@torch.inference_mode()
def test_kv_cache_packs_weights_in_the_autocast_dtype(make_model, create_test_batch, monkeypatch):
    model = make_model()
    batch = batch_on_device(create_test_batch(batch_size=2, n_peaks=60), "cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model.use_kv_cache = False
        reference = model.inference_step(batch, prediction_method="constrained")
        model.use_kv_cache = True
        make_cache = model._create_kv_cache
        caches = []

        def capture_cache(beams):
            caches.append(make_cache(beams))
            return caches[-1]

        monkeypatch.setattr(model, "_create_kv_cache", capture_cache)
        cached = model.inference_step(batch, prediction_method="constrained")
    assert torch.equal(cached.prediction, reference.prediction)
    assert torch.equal(cached.chosen_direction, reference.chosen_direction)
    torch.testing.assert_close(cached.token_scores, reference.token_scores, atol=1e-2, rtol=0.0)
    torch.testing.assert_close(cached.conf, reference.conf, atol=1e-2, rtol=0.0)
    packed = [tensor for cache in caches for layer in cache.projections for tensor in layer]
    assert {tensor.dtype for tensor in packed} == {cache.cross_kv.dtype for cache in caches} == {torch.bfloat16}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("activation", ["swiglu", "gelu"])
@torch.no_grad()
def test_candidates_read_together_match_each_candidate_read_alone(make_model, create_test_batch, activation, device):
    model = make_model(activation=activation).to(device)
    batch = create_test_batch(batch_size=3, n_peaks=200)
    length = model.decoder.pos_embedding.num_embeddings - 1
    peptides = batch["gt_tokens"][:, :length]
    candidates = torch.stack([peptides.roll(shift, dims=0) for shift in range(3)], dim=1)
    residues = length - 3 * (torch.arange(3)[:, None] + torch.arange(3)).remainder(3)
    candidates[torch.arange(length) >= residues[..., None]] = model.padding_idx
    candidates = candidates.to(device)
    batch = batch_on_device(batch, device)
    encoder_output, context = model._encode_batch(batch)
    encoder = (encoder_output.last_hidden_state, encoder_output.attention_mask, encoder_output.encoder_mz)
    for direction, decoder in model.decoders.items():
        tokens = model._tokens_for_direction(candidates, direction)
        logits, hidden_states = decoder.forward_candidates(
            tokens, batch["precursors"], *encoder, context, mass_basis=model.mass_basis
        )
        alone = [
            decoder(
                candidate,
                batch["precursors"],
                *encoder,
                context=context,
                mass_basis=model.mass_basis,
                return_aux_cache=True,
            )
            for candidate in tokens.unbind(dim=1)
        ]
        torch.testing.assert_close(logits, torch.stack([output.logits for output in alone], dim=1).flatten(0, 1))
        torch.testing.assert_close(
            hidden_states, torch.stack([output.aux.hidden_states for output in alone], dim=1).flatten(0, 1)
        )


@pytest.mark.parametrize("device", DEVICES)
def test_reorder_preserves_live_history_and_storage(device):
    cache = DecoderCache(beams=3)
    cache.allocate(layers=2, capacity=8, cross_keys=torch.empty((2, 4, 7, 4), device=device))
    cache.length = 5
    cache.self_kv.copy_(torch.arange(cache.self_kv.numel(), device=device).view_as(cache.self_kv))
    before = cache.self_kv.clone()
    pointers = set()
    for parents in ([2, 0, 2, 4, 5, 4], [1, 2, 1, 4, 3, 5], [0, 0, 1, 3, 3, 3]):
        indices = torch.tensor(parents, device=device)
        cache.reorder_cache(indices)
        before = before.index_select(2, indices)
        assert torch.equal(cache.self_kv[..., :5, :], before[..., :5, :])
        pointers |= {cache.self_kv.data_ptr(), cache.reorder_scratch.data_ptr()}
    assert len(pointers) == 2


@CUDA
@torch.inference_mode()
def test_cuda_determinism_preserves_constrained_fixture(make_model, create_test_batch):
    model = make_model().cuda()
    batch = batch_on_device(create_test_batch(batch_size=2, n_peaks=60), "cuda")
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(mode=True)
        reference = model.inference_step(batch, prediction_method="constrained")
        torch.use_deterministic_algorithms(mode=False)
        assert_same_predictions(model.inference_step(batch, prediction_method="constrained"), reference)
    finally:
        torch.set_deterministic_debug_mode(previous)
