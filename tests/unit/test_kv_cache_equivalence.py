"""Compare peptide generation, beam ancestry and checkpoint weights across inference paths."""

from unittest.mock import Mock

import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.cache import DecoderCache
from alphanovo.model.outputs import InferenceOutput
from alphanovo.tokenizers import DECODER_DIRECTIONS, to_canonical_token_order

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]


@pytest.fixture
def make_model(tiny_model_kwargs):
    def make(beams=3):
        torch.manual_seed(4139)
        return AlphaNovo(
            **{
                **tiny_model_kwargs,
                "n_head": 4,
                "dim_model": 32,
                "activation": "swiglu",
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
@torch.inference_mode()
def test_kv_cache_does_not_change_inference(make_model, create_test_batch, monkeypatch, prediction_method, device):
    canonicalize = Mock(wraps=to_canonical_token_order)
    monkeypatch.setattr("alphanovo.model.mixins.inference.to_canonical_token_order", canonicalize)
    model = make_model().to(device)
    batch = batch_on_device(create_test_batch(batch_size=2, n_peaks=60), device)
    model.use_kv_cache = False
    reference = model.inference_step(batch, prediction_method=prediction_method)

    model.use_kv_cache = True
    checkpoint_keys = model.state_dict().keys()
    make_cache = model._create_kv_cache
    caches = []

    def capture_cache(beams=1):
        cache = make_cache(beams)
        caches.append(cache)
        return cache

    monkeypatch.setattr(model, "_create_kv_cache", capture_cache)
    assert_same_predictions(model.inference_step(batch, prediction_method=prediction_method), reference)

    spectra, beams = batch["spectra"].size(0), 3 if prediction_method == "constrained" else 1
    assert [call.args[1] for call in canonicalize.call_args_list] == list(DECODER_DIRECTIONS) * 2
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
        assert_same_predictions(model.inference_step(batch, prediction_method="constrained"), reference)
    packed = [tensor for cache in caches for layer in cache.projections for tensor in layer]
    assert {tensor.dtype for tensor in packed} == {cache.cross_kv.dtype for cache in caches} == {torch.bfloat16}


@pytest.mark.parametrize("device", DEVICES)
def test_reorder_preserves_live_history_and_storage(device):
    cache = DecoderCache(beams=3)
    cache.allocate(layers=2, capacity=8, cross_keys=torch.empty((2, 4, 7, 4), device=device))
    cache.length = 5
    cache.self_kv.copy_(torch.arange(cache.self_kv.numel(), device=device).view_as(cache.self_kv))
    before = cache.self_kv.clone()
    pointers = {t.data_ptr() for t in (cache.self_kv, cache.reorder_scratch)}
    for parents in ([2, 0, 2, 4, 5, 4], [1, 2, 1, 4, 3, 5]):
        indices = torch.tensor(parents, device=device)
        cache.reorder_cache(indices)
        before = before.index_select(2, indices)
        assert torch.equal(cache.self_kv[..., :5, :], before[..., :5, :])
        assert pointers == {t.data_ptr() for t in (cache.self_kv, cache.reorder_scratch)}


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
