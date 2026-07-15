"""Tests for KV cache inference equivalence."""

import torch

from alphanovo.model.alphanovo import AlphaNovo


def test_kv_cache_does_not_change_constrained_inference(
    alphanovo_model: AlphaNovo,
    create_test_batch,
) -> None:
    model = alphanovo_model.eval()
    model.precursor_match_mode = "ppm"
    batch = create_test_batch(batch_size=2, n_peaks=60)
    batch["gt_tokens"] = None

    model.use_kv_cache = False
    without_cache = model.inference_step(batch, prediction_method="constrained")

    model.use_kv_cache = True
    with_cache = model.inference_step(batch, prediction_method="constrained")

    assert torch.equal(without_cache.prediction, with_cache.prediction)
    torch.testing.assert_close(without_cache.conf, with_cache.conf, atol=1e-5, rtol=0.0)
