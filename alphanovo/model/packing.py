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
    indices_k : Tensor
        Indices into the flattened ``(B*S,)`` tensor for valid encoder tokens.
    rope_k_packed : Tensor
        Packed RoPE embeddings for cross-attention keys,
        shape ``(total_enc, rotary_dim)``.
    """

    memory_packed: Tensor
    cu_seqlens_k: Tensor
    max_seqlen_k: int
    indices_k: Tensor
    rope_k_packed: Tensor
