"""Tests for flash attention varlen packing equivalence.

Verifies that the varlen (packed) attention path produces the same results
as the padded SDPA path.  All tests require a CUDA GPU with flash_attn
installed and are skipped otherwise.
"""

import pytest
import torch

flash_attn = pytest.importorskip("flash_attn", reason="flash_attn not installed")
import einops  # noqa: E402
from flash_attn.bert_padding import pad_input, unpad_input  # noqa: E402

from alphanovo.model.alphanovo import AlphaNovo  # noqa: E402
from alphanovo.model.packing import PackedEncoderOutput, PackedQueries  # noqa: E402
from alphanovo.model.rope import (  # noqa: E402
    MassBasis,
    RoPEDecoderLayer,
    RoPEEncoderLayer,
    fragment_query_coordinates,
    peak_key_coordinates,
    signed_mass_coordinates,
    spectrum_query_coordinates,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")

DIM_MODEL = 64
N_HEAD = 4
HEAD_DIM = DIM_MODEL // N_HEAD
DIM_FF = 128
DROPOUT = 0.0
ACTIVATION = "gelu"


@pytest.fixture
def device():
    return torch.device("cuda")


@pytest.fixture
def mass_basis(device):
    return MassBasis(HEAD_DIM).to(device)


def _make_encoder_layer(device):
    layer = RoPEEncoderLayer(DIM_MODEL, N_HEAD, DIM_FF, DROPOUT, ACTIVATION)
    return layer.to(device).eval()


def _make_decoder_layer(device):
    layer = RoPEDecoderLayer(DIM_MODEL, N_HEAD, DIM_FF, DROPOUT, ACTIVATION)
    return layer.to(device).eval()


def _encoder_rope(mass_basis, mz):
    precursor_mass = torch.full((mz.shape[0], 1), 2500.0, device=mz.device)
    rope_q = mass_basis(spectrum_query_coordinates(mz, precursor_mass))
    return rope_q, rope_q[:, :, :1]


def _make_spectra_with_padding(batch_size, n_peaks_list, device):
    """Create spectra with variable lengths and padding masks.

    Parameters
    ----------
    batch_size : int
        Number of spectra.
    n_peaks_list : list[int]
        Number of real peaks per spectrum.
    device : torch.device
        Target device.

    Returns
    -------
    x : Tensor
        Hidden states, shape (B, max_peaks, D).
    mask : Tensor
        Padding mask, shape (B, max_peaks), True = padding.
    mz : Tensor
        m/z values, shape (B, max_peaks).
    """
    max_peaks = max(n_peaks_list)
    x = torch.randn(batch_size, max_peaks, DIM_MODEL, device=device)
    mask = torch.ones(batch_size, max_peaks, dtype=torch.bool, device=device)
    mz = torch.zeros(batch_size, max_peaks, device=device)

    for i, n in enumerate(n_peaks_list):
        mask[i, :n] = False
        mz[i, :n] = torch.rand(n, device=device) * 2000.0

    x[mask] = 0.0
    return x, mask, mz


@requires_cuda
class TestEncoderLayerEquivalence:
    def test_single_layer_fp32(self, device, mass_basis):
        """fp32 test — varlen path auto-casts to bf16 for flash, so tolerance is wider."""
        layer = _make_encoder_layer(device)

        n_peaks_list = [15, 10, 8]
        x, mask, mz = _make_spectra_with_padding(3, n_peaks_list, device)
        rope_q, rope_k = _encoder_rope(mass_basis, mz)

        ref = layer(x.clone(), rope_q, rope_k, padding_mask=mask)

        valid = ~mask
        x_packed, indices, cu_seqlens, max_seqlen, _ = unpad_input(x, valid)
        rope_q_packed = rope_q.flatten(0, 1)[indices]

        out_packed = layer.forward_varlen(x_packed, rope_q_packed, rope_q_packed[:, :1], cu_seqlens, max_seqlen)
        out_padded = pad_input(out_packed, indices, x.shape[0], x.shape[1])

        for i, n in enumerate(n_peaks_list):
            torch.testing.assert_close(
                out_padded[i, :n],
                ref[i, :n],
                atol=2e-2,
                rtol=2e-2,
                msg=f"Mismatch at batch {i} (fp32, bf16-cast varlen)",
            )

    def test_single_layer_bf16(self, device, mass_basis):
        layer = _make_encoder_layer(device).to(torch.bfloat16)
        mass_basis_bf16 = MassBasis(HEAD_DIM).to(device).to(torch.bfloat16)

        n_peaks_list = [15, 10, 8]
        x, mask, mz = _make_spectra_with_padding(3, n_peaks_list, device)
        x = x.to(torch.bfloat16)

        valid = ~mask
        x_packed, indices, cu_seqlens, max_seqlen, _ = unpad_input(x, valid)
        rope_q_packed = _encoder_rope(mass_basis_bf16, mz)[0].flatten(0, 1)[indices]

        out_packed = layer.forward_varlen(x_packed, rope_q_packed, rope_q_packed[:, :1], cu_seqlens, max_seqlen)
        out_padded = pad_input(out_packed, indices, x.shape[0], x.shape[1])

        assert out_padded.dtype == torch.bfloat16
        assert torch.isfinite(out_padded).all()


@requires_cuda
class TestDecoderCrossAttnEquivalence:
    def test_single_layer_cross_attn_with_q_padding(self, device, mass_basis):
        """Varlen cross-attn with real Q-side padding must match padded SDPA on valid positions."""
        layer = _make_decoder_layer(device)

        B, T, S = 2, 12, 20  # noqa: N806
        dec_n = [8, 5]  # valid decoder positions per sequence
        tgt = torch.randn(B, T, DIM_MODEL, device=device)
        memory = torch.randn(B, S, DIM_MODEL, device=device)

        enc_mask = torch.ones(B, S, dtype=torch.bool, device=device)
        enc_n = [15, 10]
        for i, n in enumerate(enc_n):
            enc_mask[i, :n] = False
        memory[enc_mask] = 0.0

        dec_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
        for i, n in enumerate(dec_n):
            dec_mask[i, :n] = True
        tgt[~dec_mask] = 0.0

        step_mass = torch.rand(B, T, device=device) * 500.0
        step_mass[~dec_mask] = 0.0
        enc_mz = torch.rand(B, S, device=device) * 2000.0
        enc_mz[enc_mask] = 0.0
        precursor_mass = torch.full((B, 1), 2500.0, device=device)

        self_rope_q = mass_basis(signed_mass_coordinates(step_mass))
        self_rope_k = self_rope_q[:, :, :1]
        cross_rope_q = mass_basis(fragment_query_coordinates(step_mass, precursor_mass, "n_to_c"))
        cross_rope_k = mass_basis(peak_key_coordinates(enc_mz))

        ref = layer(
            tgt.clone(),
            memory,
            self_rope_q,
            self_rope_k,
            cross_rope_q,
            cross_rope_k,
            memory_padding_mask=enc_mask,
        )

        valid_enc = ~enc_mask
        mem_packed, indices_k, cu_seqlens_k, max_seqlen_k, _ = unpad_input(memory, valid_enc)
        _, indices_q, cu_seqlens_q, max_seqlen_q, _ = unpad_input(tgt, dec_mask)

        packed = PackedEncoderOutput(
            memory_packed=mem_packed,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_k=max_seqlen_k,
            seq_len_k=S,
            indices_k=indices_k,
            mz_k_packed=enc_mz[valid_enc],
        )
        queries = PackedQueries(indices_q, cu_seqlens_q, max_seqlen_q)
        out = layer(
            tgt.clone(),
            (packed, queries),
            self_rope_q,
            self_rope_k,
            cross_rope_q.flatten(0, 1)[indices_q],
            cross_rope_k.flatten(0, 1)[indices_k],
        )

        for i, n in enumerate(dec_n):
            torch.testing.assert_close(
                out[i, :n], ref[i, :n], atol=2e-2, rtol=2e-2, msg=f"Mismatch at batch {i} (valid positions [:n={n}])"
            )


@requires_cuda
class TestFullModelEquivalence:
    @pytest.fixture
    def model_kwargs(self, alphabet):
        return {
            "alphabet": alphabet,
            "dim_model": DIM_MODEL,
            "n_head": N_HEAD,
            "n_layers": 2,
            "encoder_n_layers": 2,
            "decoder_n_layers": 2,
            "varlen": True,
            "dim_feedforward": DIM_FF,
            "dropout": 0.0,
            "max_length": 20,
            "n_beams": 1,
            "num_return_sequences": 1,
        }

    def test_training_forward_gradient_equivalence(self, device, model_kwargs, create_test_batch):
        model = AlphaNovo(**model_kwargs).to(device).train()

        batch = create_test_batch(batch_size=4, n_peaks=50)
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        spectra = batch["spectra"]
        precursors = batch["precursors"]
        gt_tokens = batch["gt_tokens"]

        memories_v, masks_v, enc_mz_v, packed_enc = model.encoder(spectra, precursors, mass_basis=model.mass_basis)
        assert packed_enc is not None
        aux_memory = packed_enc.auxiliary_memory(memories_v)
        assert aux_memory.data_ptr() == memories_v.data_ptr()
        expected = pad_input(packed_enc.memory_packed, packed_enc.indices_k, len(memories_v), packed_enc.seq_len_k)
        torch.testing.assert_close(aux_memory, expected, rtol=0, atol=0)
        logits_varlen = model.decoder(
            gt_tokens, precursors, memories_v, masks_v, enc_mz_v, packed_encoder=packed_enc, mass_basis=model.mass_basis
        ).logits
        valid = gt_tokens != model.padding_idx
        loss_varlen = logits_varlen[:, :-1][valid].sum()
        loss_varlen.backward()
        grads_varlen = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        model.zero_grad()

        logits_padded = model.decoder(
            gt_tokens, precursors, memories_v.detach(), masks_v, enc_mz_v, mass_basis=model.mass_basis
        ).logits
        loss_padded = logits_padded[:, :-1][valid].sum()
        loss_padded.backward()
        grads_padded = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        decoder_prefix = f"decoders.{model.decode_direction}."
        decoder_names = {name for name in grads_padded if name.startswith(decoder_prefix)} & grads_varlen.keys()
        assert decoder_names, "Expected gradients for the active direction-specific decoder."
        for name in decoder_names:
            g_v = grads_varlen[name]
            g_p = grads_padded[name]
            cos_sim = torch.nn.functional.cosine_similarity(g_v.flatten(), g_p.flatten(), dim=0)
            assert cos_sim > 0.95, f"Gradient cosine sim for {name}: {cos_sim:.4f}"

    def test_loss_equivalence(self, device, model_kwargs, create_test_batch):
        model = AlphaNovo(**model_kwargs).to(device).eval()
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=model.padding_idx, reduction="mean")

        batch = create_test_batch(batch_size=4, n_peaks=50)
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        spectra = batch["spectra"]
        precursors = batch["precursors"]
        gt_tokens = batch["gt_tokens"]

        with torch.no_grad():
            memories, masks, enc_mz, packed = model.encoder(spectra, precursors, mass_basis=model.mass_basis)

            assert packed is not None
            logits_v = model.decoder(
                gt_tokens, precursors, memories, masks, enc_mz, packed_encoder=packed, mass_basis=model.mass_basis
            ).logits
            logits_p = model.decoder(gt_tokens, precursors, memories, masks, enc_mz, mass_basis=model.mass_basis).logits

        loss_v = loss_fn(
            einops.rearrange(logits_v[:, :-1, :], "b t v -> (b t) v"),
            einops.rearrange(gt_tokens, "b t -> (b t)"),
        )
        loss_p = loss_fn(
            einops.rearrange(logits_p[:, :-1, :], "b t v -> (b t) v"),
            einops.rearrange(gt_tokens, "b t -> (b t)"),
        )

        rel_diff = (loss_v - loss_p).abs() / loss_p.abs().clamp(min=1e-8)
        assert rel_diff < 0.05, f"Loss relative diff: {rel_diff:.4f} (varlen={loss_v:.4f}, padded={loss_p:.4f})"


@requires_cuda
class TestEdgeCases:
    def test_no_padding_batch(self, device, mass_basis):
        layer = _make_encoder_layer(device)

        n_peaks_list = [10, 10, 10]
        x, mask, mz = _make_spectra_with_padding(3, n_peaks_list, device)
        assert not mask.any(), "Should have no padding"

        rope_q, rope_k = _encoder_rope(mass_basis, mz)

        ref = layer(x.clone(), rope_q, rope_k, padding_mask=mask)

        valid = ~mask
        x_packed, indices, cu_seqlens, max_seqlen, _ = unpad_input(x, valid)
        rope_q_packed = rope_q.flatten(0, 1)[indices]

        out_packed = layer.forward_varlen(x_packed, rope_q_packed, rope_q_packed[:, :1], cu_seqlens, max_seqlen)
        out = pad_input(out_packed, indices, x.shape[0], x.shape[1])

        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    def test_batch_size_one(self, device, mass_basis):
        layer = _make_encoder_layer(device)

        n_peaks_list = [8]
        x, mask, mz = _make_spectra_with_padding(1, n_peaks_list, device)

        rope_q, rope_k = _encoder_rope(mass_basis, mz)
        ref = layer(x.clone(), rope_q, rope_k, padding_mask=mask)

        valid = ~mask
        x_packed, indices, cu_seqlens, max_seqlen, _ = unpad_input(x, valid)
        rope_q_packed = rope_q.flatten(0, 1)[indices]

        out_packed = layer.forward_varlen(x_packed, rope_q_packed, rope_q_packed[:, :1], cu_seqlens, max_seqlen)
        out = pad_input(out_packed, indices, 1, x.shape[1])

        for n in n_peaks_list:
            torch.testing.assert_close(out[0, :n], ref[0, :n], atol=2e-2, rtol=2e-2)

    def test_max_padding_variance(self, device, mass_basis):
        layer = _make_encoder_layer(device)

        n_peaks_list = [3, 20]
        x, mask, mz = _make_spectra_with_padding(2, n_peaks_list, device)

        rope_q, rope_k = _encoder_rope(mass_basis, mz)
        ref = layer(x.clone(), rope_q, rope_k, padding_mask=mask)

        valid = ~mask
        x_packed, indices, cu_seqlens, max_seqlen, _ = unpad_input(x, valid)
        rope_q_packed = rope_q.flatten(0, 1)[indices]

        out_packed = layer.forward_varlen(x_packed, rope_q_packed, rope_q_packed[:, :1], cu_seqlens, max_seqlen)
        out = pad_input(out_packed, indices, 2, x.shape[1])

        for i, n in enumerate(n_peaks_list):
            torch.testing.assert_close(
                out[i, :n],
                ref[i, :n],
                atol=2e-2,
                rtol=2e-2,
                msg=f"Mismatch at batch {i} (n_peaks={n})",
            )
