"""Numerical-equivalence tests for the incremental KV cache decode path.

The KV cache must produce output that is *numerically identical* to the
full-recompute path: emitted/argmax tokens exactly equal, continuous quantities
(logits, confidences, beam scores) within a tight tolerance that only accounts
for benign SDPA reduction-order differences between a batched-full attention and
a single-row cached increment on CPU fp32.

Coverage:

- (a) decoder-level full-vs-incremental over the geometry/config product, plus a
  reverse-guard and a padding-stability check;
- (b) end-to-end greedy decoding, cache off vs on, asserting the increment path ran;
- (c) end-to-end constrained beam search (n_beams=10, num_return_sequences=2),
  comparing pre-sort sequences/beam_indices/scores and asserting the cache filled;
- (c') end-to-end constrained beam search with context conditioning enabled,
  validating context threading through generate()/prepare_inputs/forward/decoder;
- (d') end-to-end reverse decoding, proving the cache flag is inert (full-recompute
  fallback) when ``supports_kv_cache`` is False;
- (d) training-path + aux-cache regression, proving the cache is inert outside
  inference;
- (e) a real-checkpoint smoke test on ``tests/test_data/tiny_alphanovo.ckpt``.
"""

import itertools
from unittest.mock import MagicMock

import pytest
import torch
from pyprojroot import here
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.context import ContextConfig
from alphanovo.model.decoder import DecoderAuxCache, PeptideDecoder
from alphanovo.model.rope import compute_cumulative_mass
from alphanovo.tokenizers import Alphabet

DECODER_ATOL = 1e-6
DECODER_RTOL = 1e-5
E2E_ATOL = 1e-5
GREEDY_ATOL = 1e-6

# dim_model=24 / n_head=4 satisfies every parametrized combination at once:
# head_dim=6 is even (RoPE), 24 is divisible by 2 (concat, no RT) and 3
# (concat + RT), and n_head is divisible by 4 (multislope).
DECODER_DIM = 24
DECODER_HEADS = 4
CKPT_PATH = here() / "tests/test_data/tiny_alphanovo.ckpt"


def _build_decoder(
    alphabet: Alphabet,
    *,
    partial_rotary_factor: float,
    geometry: str,
    precursor_encoding_mode: str,
    final_layer_norm: bool,
    include_rt: bool,
    use_context: bool,
    reverse: bool = False,
    n_layers: int = 2,
) -> PeptideDecoder:
    return PeptideDecoder(
        dim_model=DECODER_DIM,
        n_head=DECODER_HEADS,
        n_layers=n_layers,
        dim_feedforward=32,
        alphabet=alphabet,
        max_length=50,
        reverse=reverse,
        partial_rotary_factor=partial_rotary_factor,
        cross_attn_geometry_mode=geometry,
        precursor_encoding_mode=precursor_encoding_mode,
        final_layer_norm=final_layer_norm,
        include_rt=include_rt,
        use_context=use_context,
    ).eval()


def _decoder_inputs(
    alphabet: Alphabet,
    *,
    include_rt: bool,
    use_context: bool,
    batch: int = 3,
    n_peaks: int = 7,
    seq_len: int = 8,
) -> dict:
    """Build deterministic decoder inputs with an EOS+pad tail on row 1."""
    memory = torch.randn(batch, n_peaks, DECODER_DIM)
    encoder_mz = torch.rand(batch, n_peaks) * 2000.0
    # One padded encoder column per row (the last one).
    mask = torch.zeros(batch, n_peaks, dtype=torch.bool)
    mask[:, -1] = True
    memory[mask] = 0.0
    encoder_mz[mask] = 0.0

    n_cols = 4 if include_rt else 3
    precursors = torch.rand(batch, n_cols)
    precursors[:, 0] = precursors[:, 0] * 1000.0 + 500.0  # neutral mass
    precursors[:, 1] = 2.0  # charge

    tokens = torch.randint(6, alphabet.vocab_size, (batch, seq_len))
    tokens[:, 0] = alphabet.cls_idx
    # Row 1: EOS mid-sequence followed by padding.
    tokens[1, seq_len - 3] = alphabet.eos_idx
    tokens[1, seq_len - 2] = alphabet.padding_idx
    tokens[1, seq_len - 1] = alphabet.padding_idx

    context = torch.randn(batch, DECODER_DIM) if use_context else None
    return {
        "tokens": tokens,
        "precursors": precursors,
        "memory": memory,
        "mask": mask,
        "encoder_mz": encoder_mz,
        "context": context,
    }


def _incremental_logits(decoder: PeptideDecoder, inp: dict) -> torch.Tensor:
    """Prefill on the first token, then feed the rest one at a time, with a cache."""
    tokens = inp["tokens"]
    seq_len = tokens.shape[1]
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
        for j in range(1, seq_len):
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


_DECODER_CASES = list(
    itertools.product(
        (1.0, 0.5),  # partial_rotary_factor
        ("parity", "multislope"),  # geometry
        ("sum", "concat"),  # precursor_encoding_mode
        (False, True),  # final_layer_norm
        (False, True),  # include_rt
        (False, True),  # use_context
    )
)


class TestDecoderLevelEquivalence:
    """(a) Full-vs-incremental decoder equivalence over the config product."""

    @pytest.mark.parametrize(
        ("prf", "geometry", "prec_mode", "final_ln", "include_rt", "use_context"),
        _DECODER_CASES,
    )
    def test_full_vs_incremental(
        self,
        alphabet: Alphabet,
        prf: float,
        geometry: str,
        prec_mode: str,
        final_ln: bool,  # noqa: FBT001
        include_rt: bool,  # noqa: FBT001
        use_context: bool,  # noqa: FBT001
    ) -> None:
        torch.manual_seed(1234)
        decoder = _build_decoder(
            alphabet,
            partial_rotary_factor=prf,
            geometry=geometry,
            precursor_encoding_mode=prec_mode,
            final_layer_norm=final_ln,
            include_rt=include_rt,
            use_context=use_context,
        )
        inp = _decoder_inputs(alphabet, include_rt=include_rt, use_context=use_context)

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

    def test_reverse_disables_cache(self, alphabet: Alphabet) -> None:
        torch.manual_seed(7)
        decoder = _build_decoder(
            alphabet,
            partial_rotary_factor=1.0,
            geometry="parity",
            precursor_encoding_mode="sum",
            final_layer_norm=False,
            include_rt=False,
            use_context=False,
            reverse=True,
        )
        assert decoder.supports_kv_cache is False

        inp = _decoder_inputs(alphabet, include_rt=False, use_context=False)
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

        # The no-cache fallback (which handles the reverse flip) still runs.
        with torch.no_grad():
            ref = decoder(
                inp["tokens"],
                inp["precursors"],
                inp["memory"],
                inp["mask"],
                inp["encoder_mz"],
            ).logits
        assert torch.isfinite(ref).all()

    def test_padding_after_eos_is_stable(self, alphabet: Alphabet) -> None:
        """Appending EOS + pads must not shift earlier mass or logits."""
        torch.manual_seed(21)
        decoder = _build_decoder(
            alphabet,
            partial_rotary_factor=1.0,
            geometry="parity",
            precursor_encoding_mode="sum",
            final_layer_norm=False,
            include_rt=False,
            use_context=False,
        )
        batch, n_peaks = 2, 7
        memory = torch.randn(batch, n_peaks, DECODER_DIM)
        encoder_mz = torch.rand(batch, n_peaks) * 2000.0
        mask = torch.zeros(batch, n_peaks, dtype=torch.bool)
        precursors = torch.rand(batch, 3)
        precursors[:, 0] = precursors[:, 0] * 1000.0 + 500.0
        precursors[:, 1] = 2.0

        real = torch.randint(6, alphabet.vocab_size, (batch, 4))
        real[:, 0] = alphabet.cls_idx
        tail = torch.tensor(
            [[alphabet.eos_idx, alphabet.padding_idx, alphabet.padding_idx, alphabet.padding_idx]]
        ).repeat(batch, 1)
        tokens = torch.cat([real, tail], dim=1)

        cum = compute_cumulative_mass(tokens, decoder.token_masses)
        # Mass frozen after the last real token (EOS and pad both have mass 0).
        assert torch.equal(cum[:, real.shape[1] - 1], cum[:, -1])

        inp = {
            "tokens": tokens,
            "precursors": precursors,
            "memory": memory,
            "mask": mask,
            "encoder_mz": encoder_mz,
            "context": None,
        }
        with torch.no_grad():
            ref = decoder(tokens, precursors, memory, mask, encoder_mz).logits
        inc = _incremental_logits(decoder, inp)
        assert torch.equal(inc.argmax(-1), ref.argmax(-1))
        torch.testing.assert_close(inc, ref, atol=DECODER_ATOL, rtol=DECODER_RTOL)


class TestGreedyEndToEnd:
    """(b) End-to-end greedy decoding, cache off vs on."""

    def test_greedy_cache_off_vs_on(self, greedy_alphanovo_model: AlphaNovo, create_test_batch) -> None:
        model = greedy_alphanovo_model
        assert model.decoder.supports_kv_cache is True
        batch = create_test_batch(batch_size=4, n_peaks=60)
        batch["gt_tokens"] = None

        model.use_kv_cache = False
        off = model.inference_step(batch, prediction_method="greedy")
        model.use_kv_cache = True
        on = model.inference_step(batch, prediction_method="greedy")

        # The cached path must have actually run at least one incremental step:
        # a batch that emitted EOS at step 0 would leave the increment branch
        # unexercised and let this test pass vacuously.
        assert on.logits.shape[1] > 1, "greedy decode did not run any cached increment step"

        assert torch.equal(off.prediction, on.prediction)
        torch.testing.assert_close(off.conf, on.conf, atol=GREEDY_ATOL, rtol=0.0)
        # rtol mirrors the decoder-level test: benign SDPA reduction-order noise
        # between batched-full and single-row cached attention on CPU fp32.
        torch.testing.assert_close(off.logits, on.logits, atol=GREEDY_ATOL, rtol=DECODER_RTOL)


def _run_constrained_capturing(model: AlphaNovo, batch: dict) -> tuple:
    """Run constrained decoding while spying on ``generate`` to capture the cache
    passed in and the raw ``gen_output`` returned."""
    captured: dict = {}
    original_generate = model.generate

    def spy(*args, **kwargs):
        captured["past_key_values"] = kwargs.get("past_key_values")
        out = original_generate(*args, **kwargs)
        captured["gen_output"] = out
        return out

    model.generate = spy
    try:
        result = model.inference_step(batch, prediction_method="constrained")
    finally:
        del model.generate
    return result, captured


class TestConstrainedBeamEndToEnd:
    """(c) End-to-end constrained beam search, cache off vs on."""

    @pytest.mark.parametrize("geometry", ["parity", "multislope"])
    @pytest.mark.parametrize("final_layer_norm", [False, True])
    @pytest.mark.parametrize("tie_embeddings", [False, True])
    @pytest.mark.parametrize("include_rt", [False, True])
    def test_constrained_cache_off_vs_on(
        self,
        alphabet: Alphabet,
        mock_trainer: MagicMock,
        create_test_batch,
        geometry: str,
        final_layer_norm: bool,  # noqa: FBT001
        tie_embeddings: bool,  # noqa: FBT001
        include_rt: bool,  # noqa: FBT001
    ) -> None:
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
            cross_attn_geometry_mode=geometry,
            final_layer_norm=final_layer_norm,
            tie_embeddings=tie_embeddings,
            include_rt=include_rt,
            context_config=ContextConfig(enabled=False),
        ).eval()
        model._trainer = mock_trainer

        batch = create_test_batch(batch_size=2, n_peaks=60)
        batch["gt_tokens"] = None
        if include_rt:
            rt = torch.rand(batch["precursors"].shape[0], 1)
            batch["precursors"] = torch.cat([batch["precursors"], rt], dim=1)

        model.use_kv_cache = False
        off, cap_off = _run_constrained_capturing(model, batch)
        model.use_kv_cache = True
        on, cap_on = _run_constrained_capturing(model, batch)

        # The cache was actually created and populated during generation.
        assert cap_off["past_key_values"] is None
        assert cap_on["past_key_values"] is not None
        assert cap_on["past_key_values"].get_seq_length() > 0

        gen_off = cap_off["gen_output"]
        gen_on = cap_on["gen_output"]

        # Pre-sort raw generation output must match exactly (decisions) / closely
        # (scores) before the confidence sort in _constrained_generation.
        assert torch.equal(gen_off.sequences, gen_on.sequences)
        assert torch.equal(gen_off.beam_indices, gen_on.beam_indices)
        assert len(gen_off.scores) == len(gen_on.scores)
        scores_off = torch.stack(list(gen_off.scores))
        scores_on = torch.stack(list(gen_on.scores))
        # Constraint processors push disallowed tokens to -inf; compare finite slots.
        finite = torch.isfinite(scores_off) & torch.isfinite(scores_on)
        assert torch.equal(torch.isfinite(scores_off), torch.isfinite(scores_on))
        torch.testing.assert_close(scores_off[finite], scores_on[finite], atol=E2E_ATOL, rtol=0.0)

        # Post-sort predictions and confidences match.
        assert torch.equal(off.prediction, on.prediction)
        torch.testing.assert_close(off.conf, on.conf, atol=E2E_ATOL, rtol=0.0)


class TestContextEndToEnd:
    """(c') Context threads through generate()->prepare_inputs->forward->decoder.

    A non-None projected context must survive beam expansion and per-step input
    preparation identically on the cached and full-recompute paths, so cache-on
    predictions/scores match cache-off exactly (decisions) and tightly (scores).
    """

    def test_constrained_with_context_cache_off_vs_on(
        self,
        alphabet: Alphabet,
        mock_trainer: MagicMock,
        create_test_batch,
    ) -> None:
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
        ).eval()
        model._trainer = mock_trainer
        assert model.use_context is True
        assert model.decoder.supports_kv_cache is True

        batch = create_test_batch(batch_size=2, n_peaks=60)
        batch["gt_tokens"] = None
        batch["context"] = torch.randn(batch["precursors"].shape[0], context_config.dim)

        model.use_kv_cache = False
        off, cap_off = _run_constrained_capturing(model, batch)
        model.use_kv_cache = True
        on, cap_on = _run_constrained_capturing(model, batch)

        # The cache genuinely ran with context conditioning active.
        assert cap_off["past_key_values"] is None
        assert cap_on["past_key_values"] is not None
        assert cap_on["past_key_values"].get_seq_length() > 0

        assert torch.equal(cap_off["gen_output"].sequences, cap_on["gen_output"].sequences)
        assert torch.equal(off.prediction, on.prediction)
        torch.testing.assert_close(off.conf, on.conf, atol=E2E_ATOL, rtol=0.0)


class TestReverseEndToEnd:
    """(d') Reverse decoding falls back to full recompute end-to-end.

    ``supports_kv_cache`` is False under a reverse alphabet, so ``use_kv_cache``
    is inert: toggling it must not change greedy predictions or confidences.
    """

    def test_reverse_greedy_cache_flag_inert(self, mock_trainer: MagicMock, create_test_batch) -> None:
        reverse_alphabet = Alphabet(reverse=True)
        model = AlphaNovo(
            alphabet=reverse_alphabet,
            dim_model=16,
            n_head=2,
            n_layers=1,
            dim_feedforward=16,
            max_length=20,
            n_beams=1,
            num_return_sequences=1,
            precursor_match_mode="ppm",
            context_config=ContextConfig(enabled=False),
        ).eval()
        model._trainer = mock_trainer
        assert model.decoder.supports_kv_cache is False

        batch = create_test_batch(batch_size=3, n_peaks=60)
        batch["gt_tokens"] = None

        model.use_kv_cache = False
        off = model.inference_step(batch, prediction_method="greedy")
        model.use_kv_cache = True
        on = model.inference_step(batch, prediction_method="greedy")

        # Both runs take the identical full-recompute path, so results are exact.
        assert torch.equal(off.prediction, on.prediction)
        torch.testing.assert_close(off.conf, on.conf, atol=GREEDY_ATOL, rtol=0.0)
        torch.testing.assert_close(off.logits, on.logits, atol=GREEDY_ATOL, rtol=0.0)


class TestTrainingPathRegression:
    """(d) The cache code is inert outside inference."""

    def test_training_step_unaffected_by_cache_flag(
        self, tiny_model_kwargs: dict, mock_trainer: MagicMock, create_test_batch
    ) -> None:
        model = AlphaNovo(**tiny_model_kwargs)
        model._trainer = mock_trainer
        model.train()
        batch = create_test_batch(batch_size=4, n_peaks=60)

        model.use_kv_cache = False
        loss_off = model.training_step(batch)
        model.zero_grad()
        model.use_kv_cache = True
        loss_on = model.training_step(batch)

        # Training never threads a cache, so the flag must not change anything.
        assert torch.equal(loss_off.detach(), loss_on.detach())

    def test_aux_cache_forward_intact(
        self, tiny_model_kwargs: dict, mock_trainer: MagicMock, create_test_batch
    ) -> None:
        model = AlphaNovo(**tiny_model_kwargs).eval()
        model._trainer = mock_trainer
        batch = create_test_batch(batch_size=3, n_peaks=60)

        with torch.no_grad():
            enc = model.encoder(batch["spectra"], precursors=batch["precursors"])
            memory, mask, enc_mz, _ = enc
            out_ref = model.decoder(batch["gt_tokens"], batch["precursors"], memory, mask, enc_mz)
            out_aux = model.decoder(
                batch["gt_tokens"],
                batch["precursors"],
                memory,
                mask,
                enc_mz,
                return_aux_cache=True,
            )

        assert isinstance(out_aux.aux, DecoderAuxCache)
        assert out_aux.aux.cross_tgt.shape == out_aux.aux.hidden_states.shape
        assert out_aux.aux.memory.shape == memory.shape
        # The aux-cache forward yields identical logits to the plain forward.
        assert torch.equal(out_ref.logits, out_aux.logits)

    def test_aux_cache_rejected_on_cache_path(
        self, tiny_model_kwargs: dict, mock_trainer: MagicMock, create_test_batch
    ) -> None:
        model = AlphaNovo(**tiny_model_kwargs).eval()
        model._trainer = mock_trainer
        batch = create_test_batch(batch_size=2, n_peaks=60)
        with torch.no_grad():
            enc = model.encoder(batch["spectra"], precursors=batch["precursors"])
            memory, mask, enc_mz, _ = enc
        cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
        with pytest.raises(ValueError, match="return_aux_cache"):
            model.decoder(
                batch["gt_tokens"][:, :1],
                batch["precursors"],
                memory,
                mask,
                enc_mz,
                past_key_values=cache,
                return_aux_cache=True,
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_training_varlen_path_intact(
        self, tiny_model_kwargs: dict, mock_trainer: MagicMock, create_test_batch
    ) -> None:
        pytest.importorskip("flash_attn", reason="flash_attn not installed")
        device = torch.device("cuda")
        model = AlphaNovo(**tiny_model_kwargs).to(device).train()
        model._trainer = mock_trainer
        batch = create_test_batch(batch_size=4, n_peaks=60)
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        enc = model.encoder(batch["spectra"], precursors=batch["precursors"])
        logits = model.decoder(
            batch["gt_tokens"],
            batch["precursors"],
            enc.last_hidden_state,
            enc.attention_mask,
            enc.encoder_mz,
            packed_encoder=enc.packed_encoder,
        ).logits
        assert torch.isfinite(logits).all()


@pytest.mark.skipif(not CKPT_PATH.exists(), reason="tiny_alphanovo.ckpt not present")
class TestRealCheckpointSmoke:
    """(e) Real-checkpoint smoke: greedy and constrained, cache off vs on."""

    @staticmethod
    def _load(alphabet: Alphabet, mock_trainer: MagicMock) -> AlphaNovo:
        ckpt = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)
        hparams = dict(ckpt["hyper_parameters"])
        hparams.pop("alphabet", None)
        hparams["precursor_match_mode"] = "ppm"
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in ckpt["state_dict"].items()}
        model = AlphaNovo(alphabet=alphabet, **hparams)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        model._trainer = mock_trainer
        return model

    def test_real_checkpoint_greedy_and_constrained(
        self, alphabet: Alphabet, mock_trainer: MagicMock, create_test_batch
    ) -> None:
        model = self._load(alphabet, mock_trainer)
        batch = create_test_batch(batch_size=3, n_peaks=60)
        batch["gt_tokens"] = None

        model.use_kv_cache = False
        g_off = model.inference_step(batch, prediction_method="greedy")
        model.use_kv_cache = True
        g_on = model.inference_step(batch, prediction_method="greedy")
        assert torch.equal(g_off.prediction, g_on.prediction)
        assert torch.equal(g_off.spec_idx, g_on.spec_idx)
        torch.testing.assert_close(g_off.conf, g_on.conf, atol=E2E_ATOL, rtol=0.0)

        model.use_kv_cache = False
        c_off = model.inference_step(batch, prediction_method="constrained")
        model.use_kv_cache = True
        c_on = model.inference_step(batch, prediction_method="constrained")
        assert torch.equal(c_off.prediction, c_on.prediction)
        assert torch.equal(c_off.spec_idx, c_on.spec_idx)
        torch.testing.assert_close(c_off.conf, c_on.conf, atol=E2E_ATOL, rtol=0.0)
