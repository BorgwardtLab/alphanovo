"""Rotary Positional Embeddings (RoPE) for continuous mass values.

This module implements RoPE adapted for mass spectrometry, where positions
are continuous mass values rather than integer indices. When Q is rotated by
mass m and K by mass n, their dot product naturally encodes the mass
difference (m - n), giving the encoder awareness of peak spacing and the
decoder cross-attention a direct signal about which peaks are relevant at
each decoding step.

References
----------
- DIANovo (Yang et al., 2024): RoPE on continuous mass values for DIA
  de novo sequencing.
- RoFormer (Su et al., 2021): Original RoPE formulation for integer
  positions.
"""

import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


def apply_rope(x: Tensor, sin_cos: Tensor) -> Tensor:
    """Apply rotary positional embedding to queries or keys.

    Uses the interleaved-pair style where even/odd elements form rotation
    pairs (matching DIANovo).

    Parameters
    ----------
    x : Tensor
        Query or key tensor of shape ``(B, S, H, D)``.
    sin_cos : Tensor
        Precomputed ``[sin, cos]`` from :class:`MassBasis`, shape
        ``(B, S, D)``. Broadcast over the head dimension.

    Returns
    -------
    Tensor
        Rotated tensor, same shape as ``x``.
    """
    sin_cos = sin_cos.unsqueeze(2)  # (B, S, D) -> (B, S, 1, D) for head broadcast
    sin, cos = sin_cos.chunk(2, dim=-1)  # each (B, S, 1, D/2)

    x0 = x[..., 0::2]  # even elements
    x1 = x[..., 1::2]  # odd elements
    return torch.stack([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1).flatten(-2)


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

    Holds a buffer of frequency divisors and maps any mass tensor to
    ``[sin, cos]`` embeddings suitable for :func:`apply_rope`.

    The frequency formula follows DIANovo::

        base = lambda_max / (2 * pi)
        scale = lambda_min / lambda_max
        div_term[i] = base * scale ** (2i / dim)    for i = 0 .. dim/2 - 1

    This spans wavelengths from ~1600 Da (coarse peptide-level) down to
    sub-Dalton resolution.

    Parameters
    ----------
    dim : int
        Embedding dimension (must be even). This should be ``dim_model // n_head``
        (the per-head dimension).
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
        div_term = base * (scale**exponents)

        self.register_buffer("div_term", div_term)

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
        angles = mass.unsqueeze(-1) / self.div_term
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
        Activation function name (``"gelu"`` or ``"relu"``).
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

        act_fn = {"gelu": nn.GELU, "relu": nn.ReLU}[activation]
        self.ffn = nn.Sequential(
            nn.Linear(dim_model, dim_feedforward),
            act_fn(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, dim_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        rope_embed: Tensor,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor
            Input of shape ``(B, S, D)``.
        rope_embed : Tensor
            RoPE sin/cos from :class:`MassBasis`, shape ``(B, S, head_dim)``.
        padding_mask : Tensor, optional
            Boolean mask of shape ``(B, S)``, True = masked (padding).

        Returns
        -------
        Tensor
            Output of shape ``(B, S, D)``.
        """
        x = x + self._sa_block(self.norm1(x), rope_embed, padding_mask)
        return x + self.ffn(self.norm2(x))

    def _sa_block(
        self,
        x: Tensor,
        rope_embed: Tensor,
        padding_mask: Tensor | None,
    ) -> Tensor:
        b, s, _ = x.shape

        q = self.w_q(x).view(b, s, self.n_head, self.head_dim)
        k = self.w_k(x).view(b, s, self.n_head, self.head_dim)
        v = self.w_v(x).view(b, s, self.n_head, self.head_dim)

        q = apply_rope(q, rope_embed)
        k = apply_rope(k, rope_embed)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if padding_mask is not None:
            attn_mask = padding_mask.unsqueeze(1).unsqueeze(2).to(dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(b, s, -1)
        return self.dropout(self.w_o(out))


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
        Activation function name (``"gelu"`` or ``"relu"``).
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

        act_fn = {"gelu": nn.GELU, "relu": nn.ReLU}[activation]
        self.ffn = nn.Sequential(
            nn.Linear(dim_model, dim_feedforward),
            act_fn(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, dim_model),
            nn.Dropout(dropout),
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(  # noqa: PLR0913
        self,
        tgt: Tensor,
        memory: Tensor,
        self_rope: Tensor,
        cross_rope_q: Tensor,
        cross_rope_k: Tensor,
        memory_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        tgt : Tensor
            Target sequence of shape ``(B, T, D)``.
        memory : Tensor
            Encoder output of shape ``(B, S, D)``.
        self_rope : Tensor
            RoPE sin/cos for self-attention, shape ``(B, T, head_dim)``.
        cross_rope_q : Tensor
            RoPE sin/cos for cross-attention queries, shape ``(B, T, head_dim)``.
        cross_rope_k : Tensor
            RoPE sin/cos for cross-attention keys, shape ``(B, S, head_dim)``.
        memory_padding_mask : Tensor, optional
            Boolean mask for encoder output, shape ``(B, S)``, True = masked.

        Returns
        -------
        Tensor
            Output of shape ``(B, T, D)``.
        """
        tgt = tgt + self._self_attn_block(self.norm1(tgt), self_rope)
        tgt = tgt + self._cross_attn_block(self.norm2(tgt), memory, cross_rope_q, cross_rope_k, memory_padding_mask)
        return tgt + self.ffn(self.norm3(tgt))

    def _self_attn_block(self, tgt: Tensor, self_rope: Tensor) -> Tensor:
        b, t, _ = tgt.shape

        q = self.self_q(tgt).view(b, t, self.n_head, self.head_dim)
        k = self.self_k(tgt).view(b, t, self.n_head, self.head_dim)
        v = self.self_v(tgt).view(b, t, self.n_head, self.head_dim)

        q = apply_rope(q, self_rope)
        k = apply_rope(k, self_rope)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.dropout1(self.self_o(out))

    def _cross_attn_block(
        self,
        tgt: Tensor,
        memory: Tensor,
        cross_rope_q: Tensor,
        cross_rope_k: Tensor,
        memory_padding_mask: Tensor | None,
    ) -> Tensor:
        b, t, _ = tgt.shape
        s = memory.shape[1]

        q = self.cross_q(tgt).view(b, t, self.n_head, self.head_dim)
        k = self.cross_k(memory).view(b, s, self.n_head, self.head_dim)
        v = self.cross_v(memory).view(b, s, self.n_head, self.head_dim)

        q = apply_rope(q, cross_rope_q)
        k = apply_rope(k, cross_rope_k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if memory_padding_mask is not None:
            attn_mask = memory_padding_mask.unsqueeze(1).unsqueeze(2).to(dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(memory_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.dropout2(self.cross_o(out))
