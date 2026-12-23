"""Varlen packing data structures for flash attention."""

from typing import Any, NamedTuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable


class _MemoryView(torch.autograd.Function):
    """Reuse a read-only representation with a separate gradient edge to the packed memory.

    Accumulating each decoder branch directly into the packed tensor preserves
    the order and precision of the original independent casts and padding operations.
    """

    @staticmethod
    def forward(ctx: Any, packed: Tensor, values: Tensor, indices: Tensor | None) -> Tensor:
        ctx.save_for_backward(indices)
        ctx.dtype = packed.dtype
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None, None]:
        (indices,) = ctx.saved_tensors
        if indices is not None:
            grad = grad.flatten(0, 1).index_select(0, indices)
        return grad.to(ctx.dtype), None, None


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
        Positions of valid peaks in the flattened padded memory.
    mz_k_packed : Tensor
        Packed encoder m/z values aligned with ``memory_packed``, shape
        ``(total_enc,)``.
    projection_bf16 : Tensor or None
        One read-only cast for all decoder key and value projections.
    """

    memory_packed: Tensor
    cu_seqlens_k: Tensor
    max_seqlen_k: int
    indices_k: Tensor
    mz_k_packed: Tensor
    projection_bf16: Tensor | None = None

    def projection_input(self) -> Tensor:
        """Read the shared activation with an independent FP32 gradient for this projection."""
        if self.projection_bf16 is None:
            return self.memory_packed
        return _MemoryView.apply(self.memory_packed, self.projection_bf16, None)

    def auxiliary_memory(self, padded: Tensor) -> Tensor:
        """Share the padded encoder output across the two retrieval losses."""
        return _MemoryView.apply(self.memory_packed, padded.detach(), self.indices_k)


class PackedQueries(NamedTuple):
    """Decoder packing shared across layers. The inverse map uses -1 for padding."""

    indices: Tensor
    cu_seqlens: Tensor
    max_seqlen: int
    inverse: Tensor | None = None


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
