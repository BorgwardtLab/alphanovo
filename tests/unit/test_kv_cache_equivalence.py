"""Tests for KV cache inference equivalence."""

from typing import Literal

import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.tokenizers import to_canonical_token_order


@pytest.mark.parametrize("prediction_method", ["greedy", "constrained"])
@pytest.mark.parametrize("cross_attn_geometry_mode", ["parity", "multislope"])
def test_kv_cache_does_not_change_inference(
    tiny_model_kwargs: dict,
    create_test_batch,
    monkeypatch: pytest.MonkeyPatch,
    cross_attn_geometry_mode: str,
    prediction_method: Literal["greedy", "constrained"],
) -> None:
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "dim_feedforward": 16,
            "n_head": 4,
            "cross_attn_geometry_mode": cross_attn_geometry_mode,
            "n_beams": 5,
            "num_return_sequences": 5,
        }
    ).eval()
    model.precursor_match_mode = "ppm"
    batch = create_test_batch(batch_size=2, n_peaks=60)
    batch["gt_tokens"] = None

    canonicalization_directions = []

    def track_canonicalization(tokens, direction, alphabet):
        if tokens is not None:
            canonicalization_directions.append(direction)
        return to_canonical_token_order(tokens, direction, alphabet)

    monkeypatch.setattr(
        "alphanovo.model.mixins.inference.to_canonical_token_order",
        track_canonicalization,
    )

    model.use_kv_cache = False
    without_cache = model.inference_step(batch, prediction_method=prediction_method)

    create_kv_cache = model._create_kv_cache
    generation_caches = []

    def cache_factory():
        cache = create_kv_cache()
        monkeypatch.setattr(
            cache.cross_attention_cache,
            "reorder_cache",
            lambda _beam_idx: pytest.fail("cross cache reordered"),
        )
        generation_caches.append(cache)
        return cache

    monkeypatch.setattr(model, "_create_kv_cache", cache_factory)
    model.use_kv_cache = True
    with_cache = model.inference_step(batch, prediction_method=prediction_method)

    assert torch.equal(without_cache.prediction, with_cache.prediction)
    assert torch.equal(without_cache.conf.isnan(), (without_cache.prediction == model.alphabet.padding_idx).all(dim=-1))
    torch.testing.assert_close(without_cache.conf, with_cache.conf, atol=1e-5, rtol=0.0, equal_nan=True)
    assert canonicalization_directions == ["n_to_c", "c_to_n", "n_to_c", "c_to_n"]
    assert len(generation_caches) == 2

    batch_size = batch["spectra"].shape[0]
    beam_width = 5 if prediction_method == "constrained" else 1
    for generation_cache in generation_caches:
        assert generation_cache.self_attention_cache.layers[0].keys.shape[0] == batch_size * beam_width
        assert generation_cache.cross_attention_cache.layers[0].keys.shape[0] == batch_size * beam_width
