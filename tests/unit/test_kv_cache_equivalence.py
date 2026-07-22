"""Tests for KV cache inference equivalence."""

from typing import Literal

import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo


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

    model.use_kv_cache = False
    without_cache = model.inference_step(batch, prediction_method=prediction_method)

    generation_cache = model._create_kv_cache()
    monkeypatch.setattr(model, "_create_kv_cache", lambda: generation_cache)
    monkeypatch.setattr(
        generation_cache.cross_attention_cache, "reorder_cache", lambda _beam_idx: pytest.fail("cross cache reordered")
    )
    model.use_kv_cache = True
    with_cache = model.inference_step(batch, prediction_method=prediction_method)

    assert torch.equal(without_cache.prediction, with_cache.prediction)
    torch.testing.assert_close(without_cache.conf, with_cache.conf, atol=1e-5, rtol=0.0)

    batch_size = batch["spectra"].shape[0]
    beam_width = 5 if prediction_method == "constrained" else 1
    assert generation_cache.self_attention_cache.layers[0].keys.shape[0] == batch_size * beam_width
    assert generation_cache.cross_attention_cache.layers[0].keys.shape[0] == batch_size * beam_width
