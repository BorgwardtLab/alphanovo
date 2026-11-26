"""Compare peptide generation, beam ancestry and checkpoint weights across inference paths."""

from unittest.mock import Mock, patch
from weakref import ref

import pytest
import torch
from torch._dynamo.utils import counters

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.cache import DecoderBuffers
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
    model.compile_decoder = device == "cpu"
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
        assert not cache.compile_decoder
        buffers = cache.buffers
        assert buffers.self_kv.shape[2] == spectra * beams
        assert buffers.self_kv.shape[-2] == model.decoder.pos_embedding.num_embeddings
        assert buffers.cross_kv.shape[2] == spectra
        assert buffers.cross_mask.shape == (spectra, 1, 1, buffers.cross_kv.size(-2))


@pytest.mark.parametrize("device", DEVICES)
def test_reorder_preserves_live_history_and_storage(device):
    buffers = DecoderBuffers((2, 2, 4, 8, 4), 3, 7, torch.empty(0, device=device))
    buffers.self_kv.copy_(torch.arange(buffers.self_kv.numel(), device=device).view_as(buffers.self_kv))
    before = buffers.self_kv.clone()
    pointers = [t.data_ptr() for t in (buffers.self_kv, buffers.reorder_buffer)]
    for parents in ([2, 0, 2, 4, 5, 4], [1, 2, 1, 4, 3, 5]):
        indices = torch.tensor(parents, device=device)
        buffers.reorder(indices, 5)
        before[..., :5, :] = before.index_select(2, indices)[..., :5, :]
        assert torch.equal(buffers.self_kv, before)
        assert pointers == [t.data_ptr() for t in (buffers.self_kv, buffers.reorder_buffer)]


def test_packed_weights_refresh_without_changing_checkpoint(make_model, create_test_batch):
    model = make_model()
    original = {k: v.clone() for k, v in model.state_dict().items()}
    batch = create_test_batch(batch_size=2)
    layer = model.decoder.layers[0]
    model.inference_step(batch)
    assert layer.packed_self_weight is not None
    with torch.no_grad():
        layer.self_q.weight.add_(1)
        layer.ffn.w_gate.weight.mul_(-1)
    model.inference_step(batch)
    assert torch.equal(
        layer.packed_self_weight, torch.cat([m.weight for m in (layer.self_q, layer.self_k, layer.self_v)])
    )
    assert torch.equal(layer.packed_gate_up, torch.cat((layer.ffn.w_gate.weight, layer.ffn.w_up.weight)))
    assert model.state_dict().keys() == original.keys()
    model.load_state_dict(original, strict=True)
    model.inference_step(batch)
    assert torch.equal(layer.packed_self_weight[: layer.self_q.out_features], layer.self_q.weight)
    model.train()
    assert layer.packed_self_weight is None
    encoded, mask, mz = model.encode_inputs(batch["spectra"], batch["precursors"])
    tokens = batch["gt_tokens"][:, : model.max_length]
    decoded = model.decoder(
        tokens, batch["precursors"], encoded.last_hidden_state, mask, mz, mass_basis=model.mass_basis
    )
    decoded.logits.sum().backward()
    assert layer.self_q.weight.grad is not None
    assert layer.ffn.w_gate.weight.grad is not None


@CUDA
@pytest.mark.parametrize(
    ("method", "full_batch", "beams"),
    [("greedy", 2, 3), ("constrained", 2, 3), ("constrained", 1, 1)],
)
@torch.inference_mode()
def test_compiled_decoder_replays_after_peak_growth(make_model, create_test_batch, method, full_batch, beams):
    torch.compiler.reset()
    model = make_model(beams).cuda()
    pool = model.decoder._inference_buffers
    for batch_size, peaks, grow in (
        (full_batch, 7, True),
        (full_batch, 64, True),
        (full_batch, 23, False),
        (1, 19, False),
        (full_batch, 7, False),
    ):
        batch = batch_on_device(create_test_batch(batch_size=batch_size, n_peaks=peaks), "cuda")
        model.compile_decoder = False
        reference = model.inference_step(batch, prediction_method=method)
        model.compile_decoder = True
        previous_graphs = counters["stats"]["unique_graphs"]
        previous_projections = ref(pool.buffers.cross_kv) if pool.buffers is not None else None
        history = pool.buffers.self_kv if pool.buffers is not None else None
        with patch.object(
            torch.cuda.CUDAGraph, "replay", autospec=True, side_effect=torch.cuda.CUDAGraph.replay
        ) as replay:
            assert_same_predictions(model.inference_step(batch, prediction_method=method), reference)
        assert replay.called == (batch_size == full_batch)
        assert pool.buffers is not None
        assert history is None or pool.buffers.self_kv is history
        if grow:
            assert 0 < counters["stats"]["unique_graphs"] - previous_graphs <= len(model.decoders)
            assert previous_projections is None or previous_projections() is None
        else:
            assert counters["stats"]["unique_graphs"] == previous_graphs
            assert previous_projections is not None
            assert pool.buffers.cross_kv is previous_projections()
    for decoder in model.decoders.values():
        decoder.layers[0].self_v.weight.neg_()
        decoder.layers[0].ffn.w_gate.weight.zero_()
    model.compile_decoder = False
    updated = model.inference_step(batch, prediction_method=method)
    assert not torch.equal(updated.token_scores, reference.token_scores)
    model.compile_decoder = True
    assert_same_predictions(model.inference_step(batch, prediction_method=method), updated)
    assert all(decoder._compiled_increment is not None for decoder in model.decoders.values())
    buffers = model.decoder._inference_buffers.buffers
    assert buffers is not None
    assert all(decoder._inference_buffers.buffers is buffers for decoder in model.decoders.values())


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
