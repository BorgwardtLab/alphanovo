"""Rotary Positional Embeddings (RoPE) for continuous mass values.

This module adapts RoPE to mass spectrometry, where positions are continuous
masses rather than integer token indices. Rotating a query by mass ``m`` and a
key by mass ``n`` makes their dot product depend on mass offsets, giving the
encoder a direct representation of fragment spacing.

The default encoder and cross-attention geometry uses a parity split. Even heads
rotate with ``+mass`` and encode differences such as ``m_i - m_j``; odd heads
rotate with ``-mass`` and encode sums such as ``m_i + m_j``. The difference heads
help read amino-acid-sized gaps between fragments, while the sum heads can detect
complementary ion pairs whose masses add to the precursor mass.

The optional multislope cross-attention geometry keeps the same mass-RoPE idea
but assigns heads cyclically to direct charge 1, direct charge 2, complementary
charge 1, and complementary charge 2 groups. Query heads select the mass relation
via ``+mass`` or ``-mass``; key heads select whether peak ``m/z`` is interpreted as
charge 1 or approximately doubled for charge 2. The fragment-retrieval auxiliary
loss maps these physical groups to biological N- and C-terminal rows according to
the checkpoint's decoding direction.

References
----------
- DIANovo (Yang et al., 2024): RoPE on continuous mass values for DIA
  de novo sequencing, including the even/odd head split.
- RoFormer (Su et al., 2021): Original RoPE formulation for integer
  positions.
"""

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from alphanovo.tokenizers.direction import DecodeDirection, validate_decode_direction

try:
    from flash_attn import flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input
except ImportError:
    flash_attn_varlen_func: None = None
    index_first_axis: None = None
    pad_input: None = None

_FLASH_ATTN_ERR = "flash_attn is required for varlen attention (uv sync --extra flash)"


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network (Shazeer, 2020).

    Computes ``W_down(SiLU(W_gate(x)) * W_up(x))`` with optional dropout.

    This uses three weight matrices (gate, up, down) instead of the standard
    FFN's two, so parameter count is 50% higher at the same ``dim_feedforward``.
    To match parameter count with a standard FFN, set ``dim_feedforward`` to
    roughly 2/3 of the value you would use otherwise (PaLM, LLaMA convention).

    Parameters
    ----------
    dim_model : int
        Input and output dimensionality.
    dim_feedforward : int
        Hidden dimensionality of the gate and up projections.
    dropout : float
        Dropout probability applied after the down projection.
    """

    def __init__(self, dim_model: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim_model, dim_feedforward, bias=False)
        self.w_up = nn.Linear(dim_model, dim_feedforward, bias=False)
        self.w_down = nn.Linear(dim_feedforward, dim_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


def _build_ffn(dim_model: int, dim_feedforward: int, dropout: float, activation: str) -> nn.Module:
    if activation == "swiglu":
        return SwiGLUFFN(dim_model, dim_feedforward, dropout)
    act_fn = {"gelu": nn.GELU, "relu": nn.ReLU}[activation]
    return nn.Sequential(
        nn.Linear(dim_model, dim_feedforward),
        act_fn(),
        nn.Dropout(dropout),
        nn.Linear(dim_feedforward, dim_model),
        nn.Dropout(dropout),
    )


def _reshape_rope_for_broadcast(x: Tensor, sin_cos: Tensor) -> Tensor:
    rotary_dim = sin_cos.shape[-1]
    return sin_cos.reshape(*sin_cos.shape[:-1], *((1,) * (x.ndim - sin_cos.ndim)), rotary_dim)


def apply_rope(x: Tensor, sin_cos: Tensor) -> Tensor:
    """Apply rotary positional embedding to queries or keys.

    Uses the interleaved-pair style where even/odd elements form rotation
    pairs (matching DIANovo).  When ``sin_cos`` covers fewer dimensions
    than ``x`` (partial RoPE), only the first ``rotary_dim`` elements are
    rotated and the remainder pass through unchanged.

    Parameters
    ----------
    x : Tensor
        Query or key tensor of shape ``(B, S, H, D)``.
    sin_cos : Tensor
        Precomputed ``[sin, cos]`` from :class:`MassBasis`, shape
        ``(B, S, rotary_dim)``.  ``rotary_dim`` may be less than or equal
        to ``D``.  Broadcast over the head dimension.

    Returns
    -------
    Tensor
        Rotated tensor, same shape as ``x``.
    """
    rotary_dim = sin_cos.shape[-1]
    sin_cos = _reshape_rope_for_broadcast(x, sin_cos)
    sin, cos = sin_cos.chunk(2, dim=-1)

    x_rot = x[..., :rotary_dim]
    x0 = x_rot[..., 0::2]
    x1 = x_rot[..., 1::2]
    x_rotated = torch.stack([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1).flatten(-2)

    if rotary_dim < x.shape[-1]:
        return torch.cat([x_rotated, x[..., rotary_dim:]], dim=-1).to(dtype=x.dtype)
    return x_rotated.to(dtype=x.dtype)


def negate_rope(sin_cos: Tensor) -> Tensor:
    """Negate the mass encoded in a RoPE embedding.

    Because ``sin(-m) = -sin(m)`` and ``cos(-m) = cos(m)``, flipping the
    sign of the sin half is equivalent to computing the basis from ``-mass``.

    Parameters
    ----------
    sin_cos : Tensor
        Concatenated ``[sin, cos]`` from :class:`MassBasis`, shape
        ``(..., dim)``.

    Returns
    -------
    Tensor
        ``[sin(-mass), cos(-mass)]``, same shape as input.
    """
    sin, cos = sin_cos.chunk(2, dim=-1)
    return torch.cat([-sin, cos], dim=-1)


def rotate_cross_q_parity(q: Tensor, rope_q_pos: Tensor, rope_q_neg: Tensor) -> Tensor:
    """Rotate parity-split queries by their per-head RoPE tables.

    Even-indexed heads are rotated by ``+mass`` (via *rope_q_pos*) and odd-indexed
    heads by ``-mass`` (via *rope_q_neg*). This is the query branch of
    :func:`apply_rope_split`, factored out so the KV-cache cross-attention
    increment (which rotates only the query, reusing cached keys) shares the exact
    head layout used when the keys were built.

    Parameters
    ----------
    q : Tensor
        Query tensor of shape ``(B, S_q, H, D)``.
    rope_q_pos : Tensor
        ``[sin(+mass), cos(+mass)]`` for query positions, shape ``(B, S_q, D)``.
    rope_q_neg : Tensor
        ``[sin(-mass), cos(-mass)]`` for query positions, same shape as
        *rope_q_pos*.

    Returns
    -------
    Tensor
        Rotated queries with the same shape as *q*.
    """
    q_even = apply_rope(q[:, :, 0::2, :], rope_q_pos)
    q_odd = apply_rope(q[:, :, 1::2, :], rope_q_neg)
    return torch.stack([q_even, q_odd], dim=3).reshape(q.shape)


def apply_rope_split(
    q: Tensor,
    k: Tensor,
    rope_q_pos: Tensor,
    rope_q_neg: Tensor,
    rope_k_pos: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Apply the even/odd head RoPE split to queries and keys.

    Even-indexed Q heads are rotated by ``+mass`` and odd-indexed Q heads
    by ``-mass``.  All K heads are rotated by ``+mass``.  This makes:

    * Even heads encode ``mass_i - mass_j`` (fragment-ion gaps).
    * Odd heads encode ``-(mass_i + mass_j)`` (complementary-ion sums).

    Parameters
    ----------
    q : Tensor
        Query tensor of shape ``(B, S_q, H, D)``.
    k : Tensor
        Key tensor of shape ``(B, S_k, H, D)``.
    rope_q_pos : Tensor
        ``[sin(+mass), cos(+mass)]`` for query positions, shape
        ``(B, S_q, D)``.
    rope_q_neg : Tensor
        ``[sin(-mass), cos(-mass)]`` for query positions, same shape as
        *rope_q_pos*.
    rope_k_pos : Tensor, optional
        ``[sin(+mass), cos(+mass)]`` for key positions, shape
        ``(B, S_k, D)``.  When *None* (self-attention), *rope_q_pos* is
        reused for keys.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(q_rotated, k_rotated)`` with the same shapes as the inputs.
    """
    q_out = rotate_cross_q_parity(q, rope_q_pos, rope_q_neg)

    k_out = apply_rope(k, rope_k_pos if rope_k_pos is not None else rope_q_pos)

    return q_out, k_out


def apply_rope_split_packed(
    q: Tensor,
    k: Tensor,
    rope_q_pos: Tensor,
    rope_q_neg: Tensor,
    rope_k_pos: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Apply the even/odd head RoPE split to packed (varlen) Q and K.

    Packed tensors have shape ``(total, H, D)`` (no batch dim).
    This wrapper unsqueezes a synthetic batch dim, delegates to
    :func:`apply_rope_split`, then squeezes back.

    Parameters
    ----------
    q : Tensor
        Packed query tensor, shape ``(total_q, H, D)``.
    k : Tensor
        Packed key tensor, shape ``(total_k, H, D)``.
    rope_q_pos : Tensor
        ``[sin(+mass), cos(+mass)]`` for queries, shape ``(total_q, rotary_dim)``.
    rope_q_neg : Tensor
        ``[sin(-mass), cos(-mass)]`` for queries, same shape.
    rope_k_pos : Tensor, optional
        ``[sin(+mass), cos(+mass)]`` for keys, shape ``(total_k, rotary_dim)``.
        When *None* (self-attention), *rope_q_pos* is reused.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(q_rotated, k_rotated)`` with the same shapes as the inputs.
    """
    q_out, k_out = apply_rope_split(
        q.unsqueeze(0),
        k.unsqueeze(0),
        rope_q_pos.unsqueeze(0),
        rope_q_neg.unsqueeze(0),
        rope_k_pos.unsqueeze(0) if rope_k_pos is not None else None,
    )
    return q_out.squeeze(0), k_out.squeeze(0)


def build_cross_attn_head_group_ids(n_head: int) -> Tensor:
    """Build balanced 4-way cross-attention head groups for multislope mode.

    Physical groups follow ``[direct1, direct2, complement1, complement2]`` and
    repeat cyclically across heads. For N-to-C decoding this also equals the
    semantic retrieval order ``[N1, N2, C1, C2]``.

    Parameters
    ----------
    n_head : int
        Number of decoder cross-attention heads.

    Returns
    -------
    Tensor
        Integer tensor of shape ``(n_head,)`` with values in ``[0, 3]``.

    Raises
    ------
    ValueError
        If ``n_head`` is not divisible by 4.
    """
    if n_head % 4 != 0:
        raise ValueError(f"multislope cross-attention requires n_head divisible by 4, got {n_head}")
    return torch.arange(n_head, dtype=torch.long) % 4


def build_retrieval_group_head_mask(
    n_head: int,
    geometry_mode: Literal["parity", "multislope"],
    decode_direction: DecodeDirection = "n_to_c",
) -> Tensor:
    """Build retrieval head masks for ``[N1, N2, C1, C2]`` group scoring.

    Parameters
    ----------
    n_head : int
        Number of attention heads.
    geometry_mode : {"parity", "multislope"}
        Decoder cross-attention geometry mode.
    decode_direction : DecodeDirection, optional
        Direction that determines whether N- or C-terminal retrieval rows use
        direct versus complementary mass geometry.

    Returns
    -------
    Tensor
        Boolean mask of shape ``(4, n_head)``. Row order is
        ``[N1, N2, C1, C2]``.
    """
    decode_direction = validate_decode_direction(decode_direction)
    head_idx = torch.arange(n_head, dtype=torch.long)
    if geometry_mode == "parity":
        direct = (head_idx % 2) == 0
        complement = ~direct
        nterm = direct if decode_direction == "n_to_c" else complement
        cterm = complement if decode_direction == "n_to_c" else direct
        return torch.stack((nterm, nterm, cterm, cterm), dim=0)
    if geometry_mode != "multislope":
        raise ValueError(f"Unknown cross-attention geometry mode: {geometry_mode}")

    head_group_ids = build_cross_attn_head_group_ids(n_head)
    semantic_group_ids = (0, 1, 2, 3) if decode_direction == "n_to_c" else (2, 3, 0, 1)
    return torch.stack([head_group_ids == group_idx for group_idx in semantic_group_ids], dim=0)


def _validate_multislope_head_group_ids(q: Tensor, head_group_ids: Tensor) -> Tensor:
    if head_group_ids.ndim != 1 or head_group_ids.shape[0] != q.shape[2]:
        raise ValueError(f"head_group_ids must have shape ({q.shape[2]},), got {tuple(head_group_ids.shape)}")
    return head_group_ids.to(device=q.device)


def _head_group_ids_are_cyclic(head_group_ids: Tensor) -> bool:
    expected = torch.arange(head_group_ids.shape[0], device=head_group_ids.device, dtype=head_group_ids.dtype) % 4
    return torch.equal(head_group_ids, expected)


def rotate_cross_q_multislope(q: Tensor, rope_q_pos: Tensor, rope_q_neg: Tensor) -> Tensor:
    """Rotate cyclic multislope cross-attention queries.

    Heads are grouped cyclically in blocks of four
    ``[direct1, direct2, complement1, complement2]``; the first two heads in each
    block rotate by ``+mass`` and the last two by ``-mass``. This is the query
    branch of :func:`_apply_multislope_cross_attn_rope_cyclic`, factored out so
    the KV-cache cross-attention increment shares the exact head layout used when
    the keys were built.

    Parameters
    ----------
    q : Tensor
        Query tensor of shape ``(B, S_q, H, D)`` with ``H`` divisible by 4.
    rope_q_pos : Tensor
        ``[sin(+mass), cos(+mass)]`` for query positions.
    rope_q_neg : Tensor
        ``[sin(-mass), cos(-mass)]`` for query positions.

    Returns
    -------
    Tensor
        Rotated queries with the same shape as *q*.
    """
    n_grouped_heads = q.shape[2] // 4
    q_grouped = q.reshape(q.shape[0], q.shape[1], n_grouped_heads, 4, q.shape[3])
    q_pos = apply_rope(q_grouped[:, :, :, 0:2, :], rope_q_pos)
    q_neg = apply_rope(q_grouped[:, :, :, 2:4, :], rope_q_neg)
    return torch.cat((q_pos, q_neg), dim=3).reshape_as(q)


def _apply_multislope_cross_attn_rope_cyclic(  # noqa: PLR0913
    q: Tensor,
    k: Tensor,
    rope_q_pos: Tensor,
    rope_q_neg: Tensor,
    rope_k_pos: Tensor,
    rope_k_pos_charge2: Tensor,
) -> tuple[Tensor, Tensor]:
    n_grouped_heads = q.shape[2] // 4
    k_grouped = k.reshape(k.shape[0], k.shape[1], n_grouped_heads, 4, k.shape[3])

    q_out = rotate_cross_q_multislope(q, rope_q_pos, rope_q_neg)

    k_charge1 = apply_rope(k_grouped[:, :, :, 0::2, :], rope_k_pos)
    k_charge2 = apply_rope(k_grouped[:, :, :, 1::2, :], rope_k_pos_charge2)
    k_out = torch.stack(
        (
            k_charge1[:, :, :, 0, :],
            k_charge2[:, :, :, 0, :],
            k_charge1[:, :, :, 1, :],
            k_charge2[:, :, :, 1, :],
        ),
        dim=3,
    ).reshape_as(k)

    return q_out, k_out


def apply_multislope_cross_attn_rope(  # noqa: PLR0913
    q: Tensor,
    k: Tensor,
    rope_q_pos: Tensor,
    rope_q_neg: Tensor,
    rope_k_pos: Tensor,
    rope_k_pos_charge2: Tensor,
    head_group_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply cyclic multislope RoPE to cross-attention queries and keys.

    Each group is a ``(query sign, key charge)`` pair, where the sign selects a
    direct (``+``) or complementary (``-``) relation to decoded cumulative mass
    and the charge selects the key rotation: charge 1 rotates keys by ``mz``,
    charge 2 by ``2*mz`` (a doubly-charged peak's neutral fragment mass is
    ``~2*mz``, which matches the neutral cumulative mass the query is rotated by).

    Physical group order is cyclic
    ``[direct1, direct2, complement1, complement2]`` across heads.

    Parameters
    ----------
    q : Tensor
        Query tensor of shape ``(B, S_q, H, D)``.
    k : Tensor
        Key tensor of shape ``(B, S_k, H, D)``.
    rope_q_pos : Tensor
        ``[sin(+mass), cos(+mass)]`` for query positions.
    rope_q_neg : Tensor
        ``[sin(-mass), cos(-mass)]`` for query positions.
    rope_k_pos : Tensor
        ``[sin(+mz), cos(+mz)]`` for charge-1 key positions.
    rope_k_pos_charge2 : Tensor
        ``[sin(+2*mz), cos(+2*mz)]`` for charge-2 key positions.
    head_group_ids : Tensor
        Integer tensor of shape ``(H,)``. Values must match the cyclic pattern
        produced by :func:`build_cross_attn_head_group_ids`.

    Returns
    -------
    tuple[Tensor, Tensor]
        Rotated ``(q, k)`` tensors with the same shapes as the inputs.
    """
    head_group_ids = _validate_multislope_head_group_ids(q, head_group_ids)
    if not _head_group_ids_are_cyclic(head_group_ids):
        raise ValueError("multislope cross-attention requires cyclic head groups from build_cross_attn_head_group_ids.")

    return _apply_multislope_cross_attn_rope_cyclic(
        q,
        k,
        rope_q_pos,
        rope_q_neg,
        rope_k_pos,
        rope_k_pos_charge2,
    )


def apply_multislope_cross_attn_rope_packed(  # noqa: PLR0913
    q: Tensor,
    k: Tensor,
    rope_q_pos: Tensor,
    rope_q_neg: Tensor,
    rope_k_pos: Tensor,
    rope_k_pos_charge2: Tensor,
    head_group_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    """Packed wrapper around :func:`apply_multislope_cross_attn_rope`."""
    q_out, k_out = apply_multislope_cross_attn_rope(
        q.unsqueeze(0),
        k.unsqueeze(0),
        rope_q_pos.unsqueeze(0),
        rope_q_neg.unsqueeze(0),
        rope_k_pos.unsqueeze(0),
        rope_k_pos_charge2.unsqueeze(0),
        head_group_ids,
    )
    return q_out.squeeze(0), k_out.squeeze(0)


def aggregate_grouped_head_scores(head_scores: Tensor, group_head_mask: Tensor) -> Tensor:
    """Aggregate per-head compatibility scores into retrieval group scores.

    Parameters
    ----------
    head_scores : Tensor
        Score tensor of shape ``(..., H)``.
    group_head_mask : Tensor
        Boolean tensor of shape ``(4, H)``. Row order is
        ``[N1, N2, C1, C2]``.

    Returns
    -------
    Tensor
        Grouped scores of shape ``(..., 4)`` obtained via ``logsumexp`` over
        the head axis within each group.
    """
    if group_head_mask.shape != (4, head_scores.shape[-1]):
        raise ValueError(
            f"group_head_mask must have shape (4, {head_scores.shape[-1]}), got {tuple(group_head_mask.shape)}"
        )

    mask = group_head_mask.to(device=head_scores.device, dtype=torch.bool)
    view_shape = (1,) * (head_scores.ndim - 1) + mask.shape
    masked_scores = head_scores.unsqueeze(-2).masked_fill(~mask.view(view_shape), float("-inf"))
    return torch.logsumexp(masked_scores, dim=-1)


def compute_cumulative_mass(tokens: Tensor, token_masses: Tensor) -> Tensor:
    """Compute cumulative mass at each position from token indices.

    Parameters
    ----------
    tokens : Tensor
        Token indices of shape ``(B, L)``.
    token_masses : Tensor
        Mass lookup table of shape ``(vocab_size,)``. Special tokens
        (cls, eos, pad) should have mass 0.

    Returns
    -------
    Tensor
        Cumulative mass at each position, shape ``(B, L)``.
    """
    per_token_mass = token_masses.to(tokens.device)[tokens]
    return torch.cumsum(per_token_mass, dim=1)


class MassBasis(nn.Module):
    """Compute sinusoidal RoPE basis from continuous mass values.

    Holds frequency divisors and maps any mass tensor to ``[sin, cos]``
    embeddings suitable for :func:`apply_rope`.

    Frequencies are stored in log-space as a learnable parameter so the
    optimiser can redistribute resolution across the mass spectrum.  The
    initial values follow the DIANovo log-uniform schedule::

        base = lambda_max / (2 * pi)
        scale = lambda_min / lambda_max
        div_term[i] = base * scale ** (2i / dim)    for i = 0 .. dim/2 - 1

    Parameters
    ----------
    dim : int
        Rotary embedding dimension (must be even).  For full RoPE this
        equals ``head_dim``; for partial RoPE it equals
        ``int(head_dim * partial_rotary_factor)``.
    lambda_max : float, optional
        Maximum wavelength parameter. Default: ``1e4``.
    lambda_min : float, optional
        Minimum wavelength parameter. Default: ``1e-5``.
    """

    def __init__(
        self,
        dim: int,
        lambda_max: float = 1e4,
        lambda_min: float = 1e-5,
    ) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"dim must be even, got {dim}")

        half_dim = dim // 2
        base = lambda_max / (2 * math.pi)
        scale = lambda_min / lambda_max
        exponents = torch.arange(half_dim, dtype=torch.float32) * (2.0 / dim)
        div_term = torch.as_tensor(base) * (scale**exponents)

        self.log_div_term = nn.Parameter(torch.log(div_term))

    def forward(self, mass: Tensor) -> Tensor:
        """Compute sin/cos embeddings for the given masses.

        Parameters
        ----------
        mass : Tensor
            Mass values of any shape ``(...)``.

        Returns
        -------
        Tensor
            Concatenated ``[sin, cos]`` of shape ``(..., dim)``.
        """
        angles = mass.unsqueeze(-1) / torch.exp(self.log_div_term)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class RoPEEncoderLayer(nn.Module):
    """Transformer encoder layer with Rotary Positional Embeddings.

    A flat, self-contained encoder layer that applies RoPE to Q and K
    before computing self-attention via ``F.scaled_dot_product_attention``.

    Uses Pre-LN (normalize before sub-layers).

    Parameters
    ----------
    dim_model : int
        Model dimensionality.
    n_head : int
        Number of attention heads.
    dim_feedforward : int
        Hidden size of the feed-forward network.
    dropout : float
        Dropout probability.
    activation : str
        Activation function name (``"swiglu"``, ``"gelu"``, or ``"relu"``).
    """

    def __init__(
        self,
        dim_model: int,
        n_head: int,
        dim_feedforward: int,
        dropout: float,
        activation: str,
    ) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = dim_model // n_head

        self.w_q = nn.Linear(dim_model, dim_model)
        self.w_k = nn.Linear(dim_model, dim_model)
        self.w_v = nn.Linear(dim_model, dim_model)
        self.w_o = nn.Linear(dim_model, dim_model)

        self.norm1 = nn.LayerNorm(dim_model)
        self.norm2 = nn.LayerNorm(dim_model)

        self.ffn = _build_ffn(dim_model, dim_feedforward, dropout, activation)
        self.attn_dropout_p = dropout
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        rope_embed: Tensor,
        rope_embed_neg: Tensor,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor
            Input of shape ``(B, S, D)``.
        rope_embed : Tensor
            RoPE sin/cos from :class:`MassBasis`, shape ``(B, S, head_dim)``.
        rope_embed_neg : Tensor
            Negated RoPE from :func:`negate_rope`, same shape as *rope_embed*.
        padding_mask : Tensor, optional
            Boolean mask of shape ``(B, S)``, True = masked (padding).

        Returns
        -------
        Tensor
            Output of shape ``(B, S, D)``.
        """
        x = x + self._sa_block(self.norm1(x), rope_embed, rope_embed_neg, padding_mask)
        return x + self.ffn(self.norm2(x))

    def forward_varlen(
        self,
        x: Tensor,
        rope_embed: Tensor,
        rope_embed_neg: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: int,
    ) -> Tensor:
        """Forward pass on packed (varlen) input.

        Parameters
        ----------
        x : Tensor
            Packed input of shape ``(total, D)``.
        rope_embed : Tensor
            Packed RoPE sin/cos, shape ``(total, rotary_dim)``.
        rope_embed_neg : Tensor
            Packed negated RoPE, same shape.
        cu_seqlens : Tensor
            Cumulative sequence lengths, shape ``(B+1,)``, dtype int32.
        max_seqlen : int
            Maximum sequence length in the batch.

        Returns
        -------
        Tensor
            Output of shape ``(total, D)``.
        """
        x = x + self._sa_block_varlen(self.norm1(x), rope_embed, rope_embed_neg, cu_seqlens, max_seqlen)
        return x + self.ffn(self.norm2(x))

    def _sa_block(
        self,
        x: Tensor,
        rope_embed: Tensor,
        rope_embed_neg: Tensor,
        padding_mask: Tensor | None,
    ) -> Tensor:
        b, s, _ = x.shape

        q = self.w_q(x).view(b, s, self.n_head, self.head_dim)
        k = self.w_k(x).view(b, s, self.n_head, self.head_dim)
        v = self.w_v(x).view(b, s, self.n_head, self.head_dim)

        q, k = apply_rope_split(q, k, rope_embed, rope_embed_neg)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if padding_mask is not None:
            attn_mask = torch.where(padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"), 0.0).to(dtype=q.dtype)

        dp = self.attn_dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        out = out.transpose(1, 2).contiguous().view(b, s, -1)
        return self.dropout(self.w_o(out))

    def _sa_block_varlen(
        self,
        x: Tensor,
        rope_embed: Tensor,
        rope_embed_neg: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: int,
    ) -> Tensor:
        if flash_attn_varlen_func is None:
            raise ImportError(_FLASH_ATTN_ERR)
        q = self.w_q(x).view(-1, self.n_head, self.head_dim)
        k = self.w_k(x).view(-1, self.n_head, self.head_dim)
        v = self.w_v(x).view(-1, self.n_head, self.head_dim)

        input_dtype = q.dtype
        q, k = apply_rope_split_packed(q, k, rope_embed, rope_embed_neg)

        compute_dtype = torch.bfloat16 if input_dtype == torch.float32 else input_dtype
        q, k, v = q.to(compute_dtype), k.to(compute_dtype), v.to(compute_dtype)

        dp = self.attn_dropout_p if self.training else 0.0
        out = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, dropout_p=dp)
        out = out.to(input_dtype).reshape(-1, self.n_head * self.head_dim)
        return self.dropout(self.w_o(out))


@dataclass(frozen=True)
class CachedDecoderState:
    """Shared state for a cached decoder step.

    Attributes
    ----------
    self_attention : Tensor
        RoPE sin/cos for self- and cross-attention queries.
    self_attention_neg : Tensor
        Negated query RoPE, with the same shape as ``self_attention``.
    cross_attention_key : Tensor or None
        RoPE sin/cos for cross-attention keys. ``None`` after the keys are cached.
    cross_attention_key_charge2 : Tensor or None
        Charge-2 key RoPE for multislope geometry. ``None`` when unused or cached.
    cache : EncoderDecoderCache
        Shared encoder-decoder KV cache.
    """

    self_attention: Tensor
    self_attention_neg: Tensor
    cross_attention_key: Tensor | None
    cross_attention_key_charge2: Tensor | None
    cache: EncoderDecoderCache


class RoPEDecoderLayer(nn.Module):
    """Transformer decoder layer with Rotary Positional Embeddings.

    Contains both causal self-attention and cross-attention, each with
    their own RoPE embeddings. Self-attention uses cumulative mass for Q
    and K; cross-attention uses cumulative mass for Q and peak m/z for K.

    Uses Pre-LN (normalize before sub-layers).

    Parameters
    ----------
    dim_model : int
        Model dimensionality.
    n_head : int
        Number of attention heads.
    dim_feedforward : int
        Hidden size of the feed-forward network.
    dropout : float
        Dropout probability.
    activation : str
        Activation function name (``"swiglu"``, ``"gelu"``, or ``"relu"``).
    """

    def __init__(  # noqa: PLR0913
        self,
        dim_model: int,
        n_head: int,
        dim_feedforward: int,
        dropout: float,
        activation: str,
        *,
        cross_attn_geometry_mode: Literal["parity", "multislope"] = "parity",
        decode_direction: DecodeDirection = "n_to_c",
    ) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = dim_model // n_head
        self.cross_attn_geometry_mode = cross_attn_geometry_mode
        self.decode_direction = validate_decode_direction(decode_direction)

        self.self_q = nn.Linear(dim_model, dim_model)
        self.self_k = nn.Linear(dim_model, dim_model)
        self.self_v = nn.Linear(dim_model, dim_model)
        self.self_o = nn.Linear(dim_model, dim_model)

        self.cross_q = nn.Linear(dim_model, dim_model)
        self.cross_k = nn.Linear(dim_model, dim_model)
        self.cross_v = nn.Linear(dim_model, dim_model)
        self.cross_o = nn.Linear(dim_model, dim_model)

        self.norm1 = nn.LayerNorm(dim_model)
        self.norm2 = nn.LayerNorm(dim_model)
        self.norm3 = nn.LayerNorm(dim_model)

        self.ffn = _build_ffn(dim_model, dim_feedforward, dropout, activation)
        self.attn_dropout_p = dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        head_group_ids = (
            build_cross_attn_head_group_ids(n_head)
            if cross_attn_geometry_mode == "multislope"
            else torch.empty(0, dtype=torch.long)
        )
        self.register_buffer("cross_attn_head_group_ids", head_group_ids, persistent=False)
        self.register_buffer(
            "retrieval_group_head_mask",
            build_retrieval_group_head_mask(n_head, cross_attn_geometry_mode, self.decode_direction),
            persistent=False,
        )

    def forward(  # noqa: PLR0913
        self,
        tgt: Tensor,
        memory: Tensor,
        self_rope: Tensor,
        self_rope_neg: Tensor,
        cross_rope_q: Tensor,
        cross_rope_q_neg: Tensor,
        cross_rope_k: Tensor,
        memory_padding_mask: Tensor | None = None,
        cross_rope_k_charge2: Tensor | None = None,
        *,
        return_cross_inputs: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Forward pass.

        Parameters
        ----------
        tgt : Tensor
            Target sequence of shape ``(B, T, D)``.
        memory : Tensor
            Encoder output of shape ``(B, S, D)``.
        self_rope : Tensor
            RoPE sin/cos for self-attention, shape ``(B, T, head_dim)``.
        self_rope_neg : Tensor
            Negated RoPE for self-attention, same shape as *self_rope*.
        cross_rope_q : Tensor
            RoPE sin/cos for cross-attention queries, shape ``(B, T, head_dim)``.
        cross_rope_q_neg : Tensor
            Negated RoPE for cross-attention queries, same shape as *cross_rope_q*.
        cross_rope_k : Tensor
            RoPE sin/cos for cross-attention keys, shape ``(B, S, head_dim)``.
        memory_padding_mask : Tensor, optional
            Boolean mask for encoder output, shape ``(B, S)``, True = masked.
        return_cross_inputs : bool, keyword-only, optional
            When True, also return the normalized cross-attention input
            ``cross_tgt``. Default: ``False``.

        Returns
        -------
        Tensor or tuple[Tensor, Tensor]
            Output of shape ``(B, T, D)``. When ``return_cross_inputs`` is True,
            returns ``(tgt, cross_tgt)`` where ``cross_tgt`` is the normalized
            cross-attention input of shape ``(B, T, D)``.
        """
        tgt = tgt + self._self_attn_block(self.norm1(tgt), self_rope, self_rope_neg)
        cross_tgt = self.norm2(tgt)
        tgt = tgt + self._cross_attn_block(
            cross_tgt,
            memory,
            cross_rope_q,
            cross_rope_q_neg,
            cross_rope_k,
            memory_padding_mask,
            cross_rope_k_charge2=cross_rope_k_charge2,
        )
        tgt = tgt + self.ffn(self.norm3(tgt))
        if return_cross_inputs:
            return tgt, cross_tgt
        return tgt

    def forward_varlen_cross(  # noqa: PLR0913
        self,
        tgt: Tensor,
        memory_packed: Tensor,
        self_rope: Tensor,
        self_rope_neg: Tensor,
        cross_rope_q_packed: Tensor,
        cross_rope_q_neg_packed: Tensor,
        cross_rope_k_packed: Tensor,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        indices_q: Tensor,
        seq_len_q: int,
        cross_rope_k_packed_charge2: Tensor | None = None,
        *,
        return_cross_inputs: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Forward pass with padded self-attention and varlen cross-attention.

        Self-attention uses the existing padded ``is_causal=True`` SDPA path.
        Cross-attention uses ``flash_attn_varlen_func`` on packed Q/K/V.

        Parameters
        ----------
        tgt : Tensor
            Padded target, shape ``(B, T, D)``.
        memory_packed : Tensor
            Packed encoder hidden states, shape ``(total_enc, D)``.
        self_rope : Tensor
            RoPE for self-attention, shape ``(B, T, rotary_dim)``.
        self_rope_neg : Tensor
            Negated RoPE for self-attention, same shape.
        cross_rope_q_packed : Tensor
            Packed RoPE for cross-attention queries, shape ``(total_q, rotary_dim)``.
        cross_rope_q_neg_packed : Tensor
            Packed negated RoPE for queries, same shape.
        cross_rope_k_packed : Tensor
            Packed RoPE for cross-attention keys, shape ``(total_enc, rotary_dim)``.
        cu_seqlens_q : Tensor
            Cumulative query lengths, shape ``(B+1,)``, dtype int32.
        cu_seqlens_k : Tensor
            Cumulative key lengths, shape ``(B+1,)``, dtype int32.
        max_seqlen_q : int
            Max query sequence length.
        max_seqlen_k : int
            Max key sequence length.
        indices_q : Tensor
            Indices of valid query tokens in flattened ``(B*T,)`` space.
        seq_len_q : int
            Padded query sequence length ``T``.

        Returns
        -------
        Tensor
            Output of shape ``(B, T, D)``.
        """
        tgt = tgt + self._self_attn_block(self.norm1(tgt), self_rope, self_rope_neg)
        cross_tgt = self.norm2(tgt)
        tgt = tgt + self._cross_attn_block_varlen(
            cross_tgt,
            memory_packed,
            cross_rope_q_packed,
            cross_rope_q_neg_packed,
            cross_rope_k_packed,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            indices_q,
            seq_len_q,
            cross_rope_k_packed_charge2=cross_rope_k_packed_charge2,
        )
        tgt = tgt + self.ffn(self.norm3(tgt))
        if return_cross_inputs:
            return tgt, cross_tgt
        return tgt

    def _self_attn_block(self, tgt: Tensor, self_rope: Tensor, self_rope_neg: Tensor) -> Tensor:
        b, t, _ = tgt.shape

        q = self.self_q(tgt).view(b, t, self.n_head, self.head_dim)
        k = self.self_k(tgt).view(b, t, self.n_head, self.head_dim)
        v = self.self_v(tgt).view(b, t, self.n_head, self.head_dim)

        q, k = apply_rope_split(q, k, self_rope, self_rope_neg)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        dp = self.attn_dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.dropout1(self.self_o(out))

    def _cross_attn_block(  # noqa: PLR0913
        self,
        tgt: Tensor,
        memory: Tensor,
        cross_rope_q: Tensor,
        cross_rope_q_neg: Tensor,
        cross_rope_k: Tensor,
        memory_padding_mask: Tensor | None,
        *,
        cross_rope_k_charge2: Tensor | None = None,
    ) -> Tensor:
        b, t, _ = tgt.shape
        s = memory.shape[1]

        q = self.cross_q(tgt).view(b, t, self.n_head, self.head_dim)
        k = self.cross_k(memory).view(b, s, self.n_head, self.head_dim)
        v = self.cross_v(memory).view(b, s, self.n_head, self.head_dim)

        if self.cross_attn_geometry_mode == "parity":
            q, k = apply_rope_split(q, k, cross_rope_q, cross_rope_q_neg, rope_k_pos=cross_rope_k)
        elif self.cross_attn_geometry_mode == "multislope":
            if cross_rope_k_charge2 is None:
                raise ValueError("multislope cross-attention requires cross_rope_k_charge2.")
            q, k = apply_multislope_cross_attn_rope(
                q,
                k,
                cross_rope_q,
                cross_rope_q_neg,
                cross_rope_k,
                cross_rope_k_charge2,
                self.cross_attn_head_group_ids,
            )
        else:
            raise ValueError(f"Unknown cross-attention geometry mode: {self.cross_attn_geometry_mode}")

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if memory_padding_mask is not None:
            attn_mask = torch.where(memory_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"), 0.0).to(dtype=q.dtype)

        dp = self.attn_dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.dropout2(self.cross_o(out))

    def _cross_attn_block_varlen(  # noqa: PLR0913
        self,
        tgt: Tensor,
        memory_packed: Tensor,
        cross_rope_q_packed: Tensor,
        cross_rope_q_neg_packed: Tensor,
        cross_rope_k_packed: Tensor,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        indices_q: Tensor,
        seq_len_q: int,
        *,
        cross_rope_k_packed_charge2: Tensor | None = None,
    ) -> Tensor:
        if flash_attn_varlen_func is None:
            raise ImportError(_FLASH_ATTN_ERR)
        b = tgt.shape[0]

        q = self.cross_q(tgt).view(b * seq_len_q, self.n_head, self.head_dim)
        q = index_first_axis(q, indices_q)

        k = self.cross_k(memory_packed).view(-1, self.n_head, self.head_dim)
        v = self.cross_v(memory_packed).view(-1, self.n_head, self.head_dim)

        input_dtype = q.dtype
        if self.cross_attn_geometry_mode == "parity":
            q, k = apply_rope_split_packed(
                q, k, cross_rope_q_packed, cross_rope_q_neg_packed, rope_k_pos=cross_rope_k_packed
            )
        elif self.cross_attn_geometry_mode == "multislope":
            if cross_rope_k_packed_charge2 is None:
                raise ValueError("multislope varlen cross-attention requires cross_rope_k_packed_charge2.")
            q, k = apply_multislope_cross_attn_rope_packed(
                q,
                k,
                cross_rope_q_packed,
                cross_rope_q_neg_packed,
                cross_rope_k_packed,
                cross_rope_k_packed_charge2,
                self.cross_attn_head_group_ids,
            )
        else:
            raise ValueError(f"Unknown cross-attention geometry mode: {self.cross_attn_geometry_mode}")

        compute_dtype = torch.bfloat16 if input_dtype == torch.float32 else input_dtype
        q, k, v = q.to(compute_dtype), k.to(compute_dtype), v.to(compute_dtype)

        dp = self.attn_dropout_p if self.training else 0.0
        out = flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=dp)

        out = pad_input(out.to(input_dtype).reshape(-1, self.n_head * self.head_dim), indices_q, b, seq_len_q)
        return self.dropout2(self.cross_o(out))

    def forward_cached(
        self,
        tgt: Tensor,
        memory: Tensor,
        state: CachedDecoderState,
        memory_padding_mask: Tensor | None,
        layer_idx: int,
    ) -> Tensor:
        """Forward pass with an incremental KV cache.

        Handles both the prefill step (``S_q >= 1``) and the single-token
        increment (``S_q == 1``). Self-attention appends post-RoPE keys and raw
        values to ``cache.self_attention_cache``; cross-attention computes its
        keys/values once (guarded by ``cache.is_updated[layer_idx]``) and reuses
        them on every increment.

        Parameters
        ----------
        tgt : Tensor
            Target sequence of shape ``(B, T, D)`` (``T == 1`` on increments).
        memory : Tensor
            Encoder output of shape ``(B, S, D)``.
        state : CachedDecoderState
            RoPE tensors and shared encoder-decoder KV cache.
        memory_padding_mask : Tensor, optional
            Boolean mask for encoder output, shape ``(B, S)``, True = masked.
        layer_idx : int
            Index of this layer within the decoder stack.

        Returns
        -------
        Tensor
            Output of shape ``(B, T, D)``.
        """
        tgt = tgt + self._self_attn_block_cached(
            self.norm1(tgt),
            state.self_attention,
            state.self_attention_neg,
            state.cache.self_attention_cache,
            layer_idx,
        )
        cross_tgt = self.norm2(tgt)
        tgt = tgt + self._cross_attn_block_cached(
            cross_tgt,
            memory,
            state.self_attention,
            state.self_attention_neg,
            state.cross_attention_key,
            memory_padding_mask,
            state.cache,
            layer_idx,
            cross_rope_k_charge2=state.cross_attention_key_charge2,
        )
        return tgt + self.ffn(self.norm3(tgt))

    def _self_attn_block_cached(
        self,
        tgt: Tensor,
        self_rope: Tensor,
        self_rope_neg: Tensor,
        self_cache: DynamicCache,
        layer_idx: int,
    ) -> Tensor:
        b, t, _ = tgt.shape

        q = self.self_q(tgt).view(b, t, self.n_head, self.head_dim)
        k = self.self_k(tgt).view(b, t, self.n_head, self.head_dim)
        v = self.self_v(tgt).view(b, t, self.n_head, self.head_dim)

        q, k = apply_rope_split(q, k, self_rope, self_rope_neg)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        k, v = self_cache.update(k, v, layer_idx)

        # Prefill (S_q == S_k) is a square causal block; the single-token increment
        # (S_q == 1 < S_k) must attend to every cached key, so is_causal must be
        # False there (SDPA aligns the causal diagonal top-left, which would leave a
        # 1xL query seeing only key 0).
        is_causal = q.shape[2] == k.shape[2]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.dropout1(self.self_o(out))

    def _cross_attn_block_cached(  # noqa: PLR0913
        self,
        tgt: Tensor,
        memory: Tensor,
        cross_rope_q: Tensor,
        cross_rope_q_neg: Tensor,
        cross_rope_k: Tensor | None,
        memory_padding_mask: Tensor | None,
        cache: EncoderDecoderCache,
        layer_idx: int,
        *,
        cross_rope_k_charge2: Tensor | None = None,
    ) -> Tensor:
        b, t, _ = tgt.shape

        q = self.cross_q(tgt).view(b, t, self.n_head, self.head_dim)

        if cache.is_updated.get(layer_idx, False):
            k = cache.cross_attention_cache.layers[layer_idx].keys
            v = cache.cross_attention_cache.layers[layer_idx].values
            if self.cross_attn_geometry_mode == "parity":
                q = rotate_cross_q_parity(q, cross_rope_q, cross_rope_q_neg)
            elif self.cross_attn_geometry_mode == "multislope":
                q = rotate_cross_q_multislope(q, cross_rope_q, cross_rope_q_neg)
            else:
                raise ValueError(f"Unknown cross-attention geometry mode: {self.cross_attn_geometry_mode}")
            q = q.transpose(1, 2)
        else:
            s = memory.shape[1]
            k = self.cross_k(memory).view(b, s, self.n_head, self.head_dim)
            v = self.cross_v(memory).view(b, s, self.n_head, self.head_dim)
            if self.cross_attn_geometry_mode == "parity":
                if cross_rope_k is None:
                    raise ValueError("Cross-attention key RoPE is required while populating the cache.")
                q, k = apply_rope_split(q, k, cross_rope_q, cross_rope_q_neg, rope_k_pos=cross_rope_k)
            elif self.cross_attn_geometry_mode == "multislope":
                if cross_rope_k is None or cross_rope_k_charge2 is None:
                    raise ValueError("Multislope cross-attention key RoPE is required while populating the cache.")
                q, k = apply_multislope_cross_attn_rope(
                    q,
                    k,
                    cross_rope_q,
                    cross_rope_q_neg,
                    cross_rope_k,
                    cross_rope_k_charge2,
                    self.cross_attn_head_group_ids,
                )
            else:
                raise ValueError(f"Unknown cross-attention geometry mode: {self.cross_attn_geometry_mode}")
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            cache.cross_attention_cache.update(k, v, layer_idx)
            cache.is_updated[layer_idx] = True

        attn_mask = None
        if memory_padding_mask is not None:
            attn_mask = torch.where(memory_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"), 0.0).to(dtype=q.dtype)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.dropout2(self.cross_o(out))
