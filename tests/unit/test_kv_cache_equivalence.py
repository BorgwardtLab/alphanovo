"""KV cache decode path must match full-prefix recompute (tokens exact, logits close)."""

from unittest.mock import MagicMock

import pytest
import torch
from pyprojroot import here
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.context import ContextConfig
from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.rope import compute_cumulative_mass
from alphanovo.tokenizers import Alphabet

DECODER_ATOL = 1e-6
DECODER_RTOL = 1e-5
E2E_ATOL = 1e-5
GREEDY_ATOL = 1e-6
DECODER_DIM = 24
DECODER_HEADS = 4
CKPT_PATH = here() / "tests/test_data/tiny_alphanovo.ckpt"

_DECODER_DEFAULTS = {
    "partial_rotary_factor": 1.0,
    "geometry": "parity",
    "precursor_encoding_mode": "sum",
    "final_layer_norm": False,
    "include_rt": False,
    "use_context": False,
    "reverse": False,
}


def _build_decoder(alphabet: Alphabet, **overrides) -> PeptideDecoder:
    cfg = {**_DECODER_DEFAULTS, **overrides}
    return PeptideDecoder(
        dim_model=DECODER_DIM,
        n_head=DECODER_HEADS,
        n_layers=2,
        dim_feedforward=32,
        alphabet=alphabet,
        max_length=50,
        reverse=cfg["reverse"],
        partial_rotary_factor=cfg["partial_rotary_factor"],
        cross_attn_geometry_mode=cfg["geometry"],
        precursor_encoding_mode=cfg["precursor_encoding_mode"],
        final_layer_norm=cfg["final_layer_norm"],
        include_rt=cfg["include_rt"],
        use_context=cfg["use_context"],
    ).eval()


def _decoder_inputs(alphabet: Alphabet, *, include_rt: bool, use_context: bool) -> dict:
    batch, n_peaks, seq_len = 3, 7, 8
    memory = torch.randn(batch, n_peaks, DECODER_DIM)
    encoder_mz = torch.rand(batch, n_peaks) * 2000.0
    mask = torch.zeros(batch, n_peaks, dtype=torch.bool)
    mask[:, -1] = True
    memory[mask] = 0.0
    encoder_mz[mask] = 0.0

    n_cols = 4 if include_rt else 3
    precursors = torch.rand(batch, n_cols)
    precursors[:, 0] = precursors[:, 0] * 1000.0 + 500.0
    precursors[:, 1] = 2.0

    tokens = torch.randint(6, alphabet.vocab_size, (batch, seq_len))
    tokens[:, 0] = alphabet.cls_idx
    tokens[1, seq_len - 3] = alphabet.eos_idx
    tokens[1, seq_len - 2 :] = alphabet.padding_idx

    return {
        "tokens": tokens,
        "precursors": precursors,
        "memory": memory,
        "mask": mask,
        "encoder_mz": encoder_mz,
        "context": torch.randn(batch, DECODER_DIM) if use_context else None,
    }


def _incremental_logits(decoder: PeptideDecoder, inp: dict) -> torch.Tensor:
    tokens = inp["tokens"]
    cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
    with torch.no_grad():
        collected = [
            decoder(
                tokens[:, :1],
                inp["precursors"],
                inp["memory"],
                inp["mask"],
                inp["encoder_mz"],
                context=inp["context"],
                past_key_values=cache,
            ).logits
        ]
        for j in range(1, tokens.shape[1]):
            cum = compute_cumulative_mass(tokens[:, : j + 1], decoder.token_masses)
            collected.append(
                decoder(
                    tokens[:, j : j + 1],
                    inp["precursors"],
                    inp["memory"],
                    inp["mask"],
                    inp["encoder_mz"],
                    context=inp["context"],
                    past_key_values=cache,
                    step_mass_last=cum[:, -1:],
                ).logits
            )
    return torch.cat(collected, dim=1)


def _assert_decoder_equivalence(decoder: PeptideDecoder, inp: dict) -> None:
    with torch.no_grad():
        ref = decoder(
            inp["tokens"],
            inp["precursors"],
            inp["memory"],
            inp["mask"],
            inp["encoder_mz"],
            context=inp["context"],
        ).logits
    inc = _incremental_logits(decoder, inp)
    assert inc.shape == ref.shape
    assert torch.equal(inc.argmax(-1), ref.argmax(-1))
    torch.testing.assert_close(inc, ref, atol=DECODER_ATOL, rtol=DECODER_RTOL)


@pytest.mark.parametrize(
    ("overrides", "reject_cache"),
    [
        pytest.param({}, False, id="parity"),
        pytest.param({"geometry": "multislope"}, False, id="multislope"),
        pytest.param({"partial_rotary_factor": 0.5}, False, id="partial_rotary"),
        pytest.param(
            {"geometry": "multislope", "partial_rotary_factor": 0.5},
            False,
            id="production_geometry",
        ),
        pytest.param({"use_context": True}, False, id="context"),
        pytest.param({"reverse": True}, True, id="reverse"),
    ],
)
def test_decoder_cache_path(alphabet: Alphabet, overrides: dict, reject_cache: bool) -> None:  # noqa: FBT001
    torch.manual_seed(1234)
    cfg = {**_DECODER_DEFAULTS, **overrides}
    decoder = _build_decoder(alphabet, **overrides)
    inp = _decoder_inputs(alphabet, include_rt=cfg["include_rt"], use_context=cfg["use_context"])

    if reject_cache:
        assert decoder.supports_kv_cache is False
        cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
        with pytest.raises(RuntimeError, match="reverse"):
            decoder(
                inp["tokens"][:, :1],
                inp["precursors"],
                inp["memory"],
                inp["mask"],
                inp["encoder_mz"],
                past_key_values=cache,
            )
        return

    _assert_decoder_equivalence(decoder, inp)


def test_cached_prefill_returns_batch_aligned_empty_tokens(alphabet: Alphabet) -> None:
    decoder = _build_decoder(alphabet)
    inp = _decoder_inputs(alphabet, include_rt=False, use_context=False)
    cache = EncoderDecoderCache(DynamicCache(), DynamicCache())

    full = decoder(None, inp["precursors"], inp["memory"], inp["mask"], inp["encoder_mz"])
    cached = decoder(
        None,
        inp["precursors"],
        inp["memory"],
        inp["mask"],
        inp["encoder_mz"],
        past_key_values=cache,
    )

    expected_shape = (inp["precursors"].shape[0], 0)
    assert full.tokens.shape == expected_shape
    assert cached.tokens.shape == expected_shape
    assert full.tokens.dtype == torch.long
    assert cached.tokens.dtype == torch.long


def test_cached_cross_rope_keys_are_computed_only_during_prefill(alphabet: Alphabet) -> None:
    decoder = _build_decoder(alphabet)
    inp = _decoder_inputs(alphabet, include_rt=False, use_context=False)
    encoder_shape = inp["encoder_mz"].shape
    encoder_basis_calls = 0

    def count_encoder_basis(_module, args, _output) -> None:
        nonlocal encoder_basis_calls
        if args[0].shape == encoder_shape:
            encoder_basis_calls += 1

    handle = decoder.mass_basis.register_forward_hook(count_encoder_basis)
    try:
        _incremental_logits(decoder, inp)
    finally:
        handle.remove()

    assert encoder_basis_calls == 1


@pytest.mark.parametrize("prediction_method", ["greedy", "constrained"], ids=["greedy", "constrained"])
def test_reverse_inference_never_uses_cache(
    prediction_method: str,
    mock_trainer: MagicMock,
    create_test_batch,
) -> None:
    alphabet = Alphabet(reverse=True)
    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=16,
        n_head=4,
        n_layers=1,
        dim_feedforward=16,
        max_length=20,
        n_beams=10 if prediction_method == "constrained" else 1,
        num_return_sequences=2 if prediction_method == "constrained" else 1,
        use_constraints=prediction_method == "constrained",
        precursor_match_mode="ppm",
        context_config=ContextConfig(enabled=False),
    ).eval()
    model._trainer = mock_trainer
    batch = create_test_batch(batch_size=2, n_peaks=60)
    batch["gt_tokens"] = None

    off, captured_off = _run_inference(model, batch, prediction_method, use_cache=False)
    on, captured_on = _run_inference(model, batch, prediction_method, use_cache=True)

    assert torch.equal(off.prediction, on.prediction)
    torch.testing.assert_close(off.conf, on.conf, atol=E2E_ATOL, rtol=0.0)
    if prediction_method == "constrained":
        assert captured_off["past_key_values"] is None
        assert captured_on["past_key_values"] is None


def _build_tiny_inference_model(
    prediction_method: str,
    alphabet: Alphabet,
    mock_trainer: MagicMock,
    tiny_model_kwargs: dict,
) -> AlphaNovo:
    if prediction_method == "greedy":
        model = AlphaNovo(**{**tiny_model_kwargs, "dim_feedforward": 16, "num_return_sequences": 1, "n_beams": 1})
    else:
        context_config = ContextConfig(enabled=True, dim=16, location="decoder", dropout=0.0)
        model = AlphaNovo(
            alphabet=alphabet,
            dim_model=16,
            n_head=4,
            n_layers=1,
            dim_feedforward=16,
            max_length=20,
            n_beams=10,
            num_return_sequences=2,
            use_constraints=True,
            do_sample=False,
            precursor_match_mode="ppm",
            context_config=context_config,
        )
    model.eval()
    model._trainer = mock_trainer
    return model


def _inference_batch(prediction_method: str, create_test_batch) -> dict:
    batch_size = 4 if prediction_method == "greedy" else 2
    batch = create_test_batch(batch_size=batch_size, n_peaks=60)
    batch["gt_tokens"] = None
    if prediction_method == "constrained":
        batch["context"] = torch.randn(batch["precursors"].shape[0], 16)
    return batch


def _run_inference(model: AlphaNovo, batch: dict, prediction_method: str, *, use_cache: bool) -> tuple:
    captured: dict = {}
    original_generate = model.generate

    def spy(*args, **kwargs):
        captured["past_key_values"] = kwargs.get("past_key_values")
        out = original_generate(*args, **kwargs)
        captured["gen_output"] = out
        return out

    model.use_kv_cache = use_cache
    if prediction_method == "constrained":
        model.generate = spy
    try:
        result = model.inference_step(batch, prediction_method=prediction_method)
    finally:
        if prediction_method == "constrained":
            del model.generate
    return result, captured


def _assert_inference_equivalence(off, on, captured_off: dict, captured_on: dict, prediction_method: str) -> None:
    assert torch.equal(off.prediction, on.prediction)
    torch.testing.assert_close(off.conf, on.conf, atol=E2E_ATOL, rtol=0.0)

    if prediction_method == "greedy":
        assert on.logits.shape[1] > 1
        torch.testing.assert_close(off.logits, on.logits, atol=GREEDY_ATOL, rtol=DECODER_RTOL)
        return

    assert captured_off["past_key_values"] is None
    assert captured_on["past_key_values"] is not None
    assert captured_on["past_key_values"].get_seq_length() > 0

    gen_off, gen_on = captured_off["gen_output"], captured_on["gen_output"]
    assert torch.equal(gen_off.sequences, gen_on.sequences)
    assert torch.equal(gen_off.beam_indices, gen_on.beam_indices)
    scores_off = torch.stack(list(gen_off.scores))
    scores_on = torch.stack(list(gen_on.scores))
    finite = torch.isfinite(scores_off) & torch.isfinite(scores_on)
    assert torch.equal(torch.isfinite(scores_off), torch.isfinite(scores_on))
    torch.testing.assert_close(scores_off[finite], scores_on[finite], atol=E2E_ATOL, rtol=0.0)


@pytest.mark.parametrize("prediction_method", ["greedy", "constrained"], ids=["greedy", "constrained"])
def test_inference_cache_off_vs_on(
    prediction_method: str,
    alphabet: Alphabet,
    mock_trainer: MagicMock,
    tiny_model_kwargs: dict,
    create_test_batch,
) -> None:
    model = _build_tiny_inference_model(prediction_method, alphabet, mock_trainer, tiny_model_kwargs)
    batch = _inference_batch(prediction_method, create_test_batch)
    off, cap_off = _run_inference(model, batch, prediction_method, use_cache=False)
    on, cap_on = _run_inference(model, batch, prediction_method, use_cache=True)
    _assert_inference_equivalence(off, on, cap_off, cap_on, prediction_method)


def test_training_step_ignores_cache_flag(tiny_model_kwargs: dict, mock_trainer: MagicMock, create_test_batch) -> None:
    model = AlphaNovo(**tiny_model_kwargs)
    model._trainer = mock_trainer
    model.train()
    batch = create_test_batch(batch_size=4, n_peaks=60)

    model.use_kv_cache = False
    loss_off = model.training_step(batch)
    model.zero_grad()
    model.use_kv_cache = True
    loss_on = model.training_step(batch)
    assert torch.equal(loss_off.detach(), loss_on.detach())


@pytest.mark.skipif(not CKPT_PATH.exists(), reason="tiny_alphanovo.ckpt not present")
@pytest.mark.parametrize("prediction_method", ["greedy", "constrained"], ids=["greedy", "constrained"])
def test_real_checkpoint_cache_off_vs_on(
    prediction_method: str,
    alphabet: Alphabet,
    mock_trainer: MagicMock,
    create_test_batch,
) -> None:
    ckpt = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)
    hparams = dict(ckpt["hyper_parameters"])
    hparams.pop("alphabet", None)
    hparams["precursor_match_mode"] = "ppm"
    state_dict = {k.replace("_orig_mod.", ""): v for k, v in ckpt["state_dict"].items()}
    model = AlphaNovo(alphabet=alphabet, **hparams)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model._trainer = mock_trainer

    batch = create_test_batch(batch_size=3, n_peaks=60)
    batch["gt_tokens"] = None

    model.use_kv_cache = False
    off = model.inference_step(batch, prediction_method=prediction_method)
    model.use_kv_cache = True
    on = model.inference_step(batch, prediction_method=prediction_method)
    assert torch.equal(off.prediction, on.prediction)
    assert torch.equal(off.spec_idx, on.spec_idx)
    torch.testing.assert_close(off.conf, on.conf, atol=E2E_ATOL, rtol=0.0)
