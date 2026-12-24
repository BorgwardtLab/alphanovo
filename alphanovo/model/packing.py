"""Varlen packing data structures for flash attention."""

from collections.abc import Sequence
from typing import Any, NamedTuple, Self

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor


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
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, None, None]:
        (grad,) = grad_outputs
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
    seq_len_k : int
        Padded encoder length, including the spectrum token.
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
    seq_len_k: int
    indices_k: Tensor
    mz_k_packed: Tensor
    projection_bf16: Tensor | None = None

    def projection_input(self) -> Tensor:
        """Read the shared activation with an independent FP32 gradient for this projection."""
        if self.projection_bf16 is None:
            return self.memory_packed
        return _MemoryView.apply(self.memory_packed, self.projection_bf16, None)

    def auxiliary_memory(self, padded: Tensor) -> Tensor:
        """Reuse the direct output of pad_input from SpectrumEncoder for each retrieval loss."""
        if padded.shape != (self.cu_seqlens_k.numel() - 1, self.seq_len_k, self.memory_packed.size(1)):
            raise ValueError("Padded memory does not match the packed encoder layout.")
        return _MemoryView.apply(self.memory_packed, padded.detach(), self.indices_k)


class PackedQueries(NamedTuple):
    """Decoder packing shared across layers. The inverse map uses -1 for padding."""

    indices: Tensor
    cu_seqlens: Tensor
    max_seqlen: int
    inverse: Tensor | None = None

    @classmethod
    def from_tokens(
        cls, tokens: Tensor, padding_idx: int, *, compact: bool, other_directions: Sequence[Tensor] = ()
    ) -> Self:
        """Pack valid positions and verify the shared mask before skipping causal feed-forward rows."""
        padding = F.pad(tokens.eq(padding_idx), (1, 0), value=False)
        valid = ~padding
        offsets = valid.flatten().cumsum(0, dtype=torch.int32)
        cu_seqlens = F.pad(offsets.view_as(valid)[:, -1], (1, 0))
        longest = cu_seqlens.diff().max()
        if compact:
            invalid = padding[:, :-1] & valid[:, 1:]
            for other in other_directions:
                if other.shape != tokens.shape:
                    raise ValueError("Shared decoder queries require matching token shapes.")
                invalid |= other.eq(padding_idx) != padding[:, 1:]
            if invalid.any():
                raise ValueError("Fast CUDA requires identical right-padded masks in both directions.")
        indices = valid.flatten().nonzero(as_tuple=True)[0]
        inverse = None
        # Short matrices can change cuBLAS reductions. Below 40% padding, the gathers can cost more than they save.
        if compact and 4096 <= indices.numel() <= 0.6 * valid.numel():
            inverse = offsets.sub_(1).masked_fill_(padding.flatten(), -1)
        return cls(indices, cu_seqlens, int(longest), inverse)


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
