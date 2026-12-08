"""Compare peptide generation, beam ancestry and checkpoint weights across inference paths."""

import pytest
import torch

import alphanovo.model.cache as cache_module
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.cache import HISTORY_BLOCK_POSITIONS, DecoderCache
from alphanovo.model.outputs import InferenceOutput

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
MPS = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA), pytest.param("mps", marks=MPS)]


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
@pytest.mark.parametrize("block_positions", [HISTORY_BLOCK_POSITIONS, 2])
@torch.inference_mode()
def test_kv_cache_does_not_change_inference(
    make_model, create_test_batch, monkeypatch, prediction_method, activation, device, block_positions
):
    """Blocks of two positions make the history grow, and beams reorder it, several times within ``max_length``."""
    monkeypatch.setattr(cache_module, "HISTORY_BLOCK_POSITIONS", block_positions)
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
        assert len(cache.self_kv) == len(model.decoder.layers)
        assert {layer.shape[1] for layer in cache.self_kv} == {spectra * beams}
        assert {layer.shape[-2] for layer in cache.self_kv} == {-(-cache.length // block_positions) * block_positions}
        assert len(cache.cross_kv) == len(model.decoder.layers)
        assert {layer.shape[1] for layer in cache.cross_kv} == {spectra}
        assert cache.cross_mask.shape == (spectra, 1, 1, cache.cross_kv[0].size(-2))
    assert model.state_dict().keys() == checkpoint_keys
    if block_positions < HISTORY_BLOCK_POSITIONS:
        assert max(cache.length for cache in caches) > 2 * block_positions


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
    assert (
        {tensor.dtype for tensor in packed}
        == {layer.dtype for cache in caches for layer in cache.cross_kv}
        == {torch.bfloat16}
    )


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


@pytest.fixture
def history_cache(device):
    """A cache of 2 layers, 2 spectra and 3 beams whose first 5 positions hold distinct values."""
    cache = DecoderCache(beams=3)
    cross_kv = [torch.empty((2, 2, 4, 7, 4), device=device) for _ in range(2)]
    cache.allocate(cross_kv=cross_kv, padding_mask=torch.zeros((2, 7), dtype=torch.bool, device=device))
    cache.reserve(5)
    cache.length = 5
    for i, layer in enumerate(cache.self_kv):
        layer[..., :5, :] = torch.arange(2 * 6 * 4 * 5 * 4, device=device).view(2, 6, 4, 5, 4) + 1000 * i
    return cache


@pytest.mark.parametrize("device", DEVICES)
def test_reorder_preserves_live_history_and_storage(history_cache):
    expected = torch.stack([layer[..., :5, :] for layer in history_cache.self_kv])
    storage = [layer.data_ptr() for layer in history_cache.self_kv]
    for parents in ([2, 0, 2, 4, 5, 4], [1, 2, 1, 4, 3, 5], [0, 0, 1, 3, 3, 3]):
        indices = torch.tensor(parents, device=expected.device)
        history_cache.reorder_cache(indices)
        expected = expected.index_select(2, indices)
        assert torch.equal(torch.stack([layer[..., :5, :] for layer in history_cache.self_kv]), expected)
    assert [layer.data_ptr() for layer in history_cache.self_kv] == storage


@pytest.mark.parametrize("device", DEVICES)
def test_reserve_grows_history_in_blocks_and_keeps_live_positions(history_cache):
    expected = torch.stack([layer[..., :5, :] for layer in history_cache.self_kv])
    history_cache.reserve(HISTORY_BLOCK_POSITIONS)
    assert {layer.size(-2) for layer in history_cache.self_kv} == {HISTORY_BLOCK_POSITIONS}
    history_cache.reserve(HISTORY_BLOCK_POSITIONS + 1)
    assert {layer.size(-2) for layer in history_cache.self_kv} == {2 * HISTORY_BLOCK_POSITIONS}
    assert torch.equal(torch.stack([layer[..., :5, :] for layer in history_cache.self_kv]), expected)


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
