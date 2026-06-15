"""Varlen packing data structures for flash attention."""

from typing import NamedTuple

from torch import Tensor


class PackedEncoderOutput(NamedTuple):
    """Packed encoder output for varlen flash attention in the decoder.

    Attributes
    ----------
    memory_packed : Tensor
        Packed encoder hidden states, shape ``(total_enc, D)``.
    cu_seqlens_k : Tensor
        Cumulative sequence lengths for keys, shape ``(B+1,)``, dtype int32.
    max_seqlen_k : int
        Maximum encoder sequence length in the batch (excluding padding).
    seq_len_k : int
        Original padded encoder sequence length before packing.
    indices_k : Tensor
        Indices into the flattened ``(B*S,)`` tensor for valid encoder tokens.
    rope_k_packed : Tensor
        Packed RoPE embeddings for cross-attention keys,
        shape ``(total_enc, rotary_dim)``.
    mz_k_packed : Tensor
        Packed encoder m/z values aligned with ``memory_packed``, shape
        ``(total_enc,)``.
    """

    memory_packed: Tensor
    cu_seqlens_k: Tensor
    max_seqlen_k: int
    seq_len_k: int
    indices_k: Tensor
    rope_k_packed: Tensor
    mz_k_packed: Tensor


class EncoderOutput(NamedTuple):
    """Spectrum encoder output.

    Attributes
    ----------
    last_hidden_state : Tensor
        Encoded spectrum memory, shape ``(B, S, D)``.
    attention_mask : Tensor
        Boolean key-padding mask, shape ``(B, S)``.
    encoder_mz : Tensor
        Encoder m/z anchors for RoPE, shape ``(B, S)``.
    packed_encoder : PackedEncoderOutput | None
        Packed representation for varlen decoder cross-attention.
    """

    last_hidden_state: Tensor
    attention_mask: Tensor
    encoder_mz: Tensor
    packed_encoder: PackedEncoderOutput | None
