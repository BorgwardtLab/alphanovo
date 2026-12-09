"""Rotary Positional Embeddings (RoPE) for continuous mass values.

This module adapts RoPE to mass spectrometry, where positions are continuous
masses rather than integer token indices. Rotating a query by mass ``m`` and a
key by mass ``n`` makes their dot product depend on ``m - n`` only, so an
attention head scores how far a key lies from the mass its query points at.

Every rotation comes from one :class:`MassBasis` shared by the encoder and the
decoders, and every attention block rotates through :func:`apply_rope`. What
differs between blocks is the mass coordinate a head group points at:

- Encoder self-attention (:func:`spectrum_query_coordinates`): one group points
  at the peak's own m/z and scores gaps between peaks, the other points at the
  m/z of the singly charged complementary fragment.
- Decoder cross-attention (:func:`fragment_query_coordinates` against
  :func:`peak_key_coordinates`): four groups point at the charge-scaled theoretical
  m/z of the N- and C-terminal fragments at charge 1 and 2 that end at the
  decoder position, so a matching peak has the same rotation as its query.
- Decoder and peptide-encoder self-attention (:func:`signed_mass_coordinates`):
  one group scores differences and one sums of cumulative residue mass.

References
----------
- DIANovo (Yang et al., 2024): RoPE on continuous mass values for DIA
  de novo sequencing, including the even/odd head split.
- RoFormer (Su et al., 2021): Original RoPE formulation for integer
  positions.
"""

import math

import torch
import torch.nn.functional as F  # noqa: N812
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from torch import Tensor, nn

from alphanovo.model.cache import DecoderCache, PackedProjections
from alphanovo.tokenizers.direction import DecodeDirection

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


N_FRAGMENT_GROUPS = 4


def apply_rope(x: Tensor, sin_cos: Tensor) -> Tensor:
    """Rotate queries or keys by the mass coordinate of their head group.

    Heads are assigned to groups cyclically: head ``h`` uses group ``h % G``.
    Uses the interleaved-pair style where even/odd elements form rotation
    pairs (matching DIANovo). When ``sin_cos`` covers fewer dimensions
    than ``x`` (partial RoPE), only the first ``rotary_dim`` elements are
    rotated and the remainder pass through unchanged.

    Parameters
    ----------
    x : Tensor
        Query or key tensor of shape ``(..., H, D)``.
    sin_cos : Tensor
        ``[sin, cos]`` from :class:`MassBasis`, shape ``(..., G, rotary_dim)``
        with ``H`` divisible by ``G`` and ``rotary_dim <= D``.

    Returns
    -------
    Tensor
        Rotated tensor, same shape as ``x``.

    Example
    -------
    >>> import torch
    >>> from alphanovo.model.rope import MassBasis, apply_rope
    >>> mass_basis = MassBasis(dim=8)
    >>> q = torch.randn(2, 5, 4, 16)
    >>> sin_cos = mass_basis(torch.rand(2, 5, 2))
    >>> apply_rope(q, sin_cos).shape
    torch.Size([2, 5, 4, 16])
    """
    n_head, head_dim = x.shape[-2:]
    n_group, rotary_dim = sin_cos.shape[-2:]
    assert n_head % n_group == 0, f"n_head ({n_head}) must be divisible by n_group ({n_group})"
    assert rotary_dim <= head_dim, f"rotary_dim ({rotary_dim}) exceeds head_dim ({head_dim})"
    sin, cos = sin_cos.unsqueeze(-3).chunk(2, dim=-1)

    # Each pair (x0, x1) is rotated as the complex number x0 + i x1 times cos + i sin. One complex product reads the
    # pairs contiguously, where strided even and odd elements are several times slower on GPUs. Complex tensors need
    # at least float32.
    dtype = torch.promote_types(torch.promote_types(x.dtype, sin_cos.dtype), torch.float32)
    x_grouped = x.unflatten(-2, (n_head // n_group, n_group))
    x_pairs = x_grouped[..., :rotary_dim].to(dtype=dtype).unflatten(-1, (-1, 2)).contiguous()
    rotation = torch.complex(cos.to(dtype=dtype), sin.to(dtype=dtype))
    x_rotated = torch.view_as_real(torch.view_as_complex(x_pairs) * rotation).flatten(-2).to(dtype=x.dtype)

    if rotary_dim < head_dim:
        x_rotated = torch.cat([x_rotated, x_grouped[..., rotary_dim:]], dim=-1)
    return x_rotated.flatten(-3, -2)


def signed_mass_coordinates(mass: Tensor) -> Tensor:
    """Query coordinates ``[mass, -mass]`` for self-attention over cumulative mass.

    Against keys at ``mass``, the first group scores mass differences and the
    second mass sums.

    Parameters
    ----------
    mass : Tensor
        Cumulative residue mass of any shape ``(...)``.

    Returns
    -------
    Tensor
        Coordinates of shape ``(..., 2)``.
    """
    return torch.stack((mass, -mass), dim=-1)


def spectrum_query_coordinates(mz: Tensor, precursor_mass: Tensor) -> Tensor:
    """Query coordinates of spectrum tokens for encoder self-attention.

    The first group holds the token's own m/z, so against keys at their m/z a
    head scores the gap between two peaks. The second group holds the m/z of the
    singly charged complementary fragment, ``precursor_mass + 2 * proton - mz``,
    so a head scores how far a key lies from the complement of its query.

    Parameters
    ----------
    mz : Tensor
        Token m/z of any shape ``(...)``.
    precursor_mass : Tensor
        Neutral precursor mass, broadcastable to ``mz``.

    Returns
    -------
    Tensor
        Coordinates of shape ``(..., 2)``.
    """
    return torch.stack((mz, precursor_mass + 2.0 * MASS_PROTON - mz), dim=-1)


def peak_key_coordinates(mz: Tensor) -> Tensor:
    """Key coordinates of spectrum tokens for decoder cross-attention.

    Charge-1 fragment groups read a peak at ``mz`` and charge-2 groups at
    ``2 * mz``, matching the charge-scaled m/z of
    :func:`fragment_query_coordinates`.

    Parameters
    ----------
    mz : Tensor
        Token m/z of any shape ``(...)``.

    Returns
    -------
    Tensor
        Coordinates of shape ``(..., 2)``.
    """
    return torch.stack((mz, 2.0 * mz), dim=-1)


def fragment_query_coordinates(
    step_mass: Tensor,
    precursor_mass: Tensor,
    decode_direction: DecodeDirection,
) -> Tensor:
    """Query coordinates of decoder positions for cross-attention.

    Each group holds the charge-scaled theoretical m/z of one fragment that ends
    at the decoder position, in the order ``[nterm_charge1, nterm_charge2,
    cterm_charge1, cterm_charge2]``. The decoded residue mass is the N-terminal
    fragment when decoding N-to-C and the C-terminal fragment when decoding
    C-to-N; the other fragment follows from the precursor mass.

    Parameters
    ----------
    step_mass : Tensor
        Cumulative residue mass decoded so far, any shape ``(...)``.
    precursor_mass : Tensor
        Neutral precursor mass, broadcastable to ``step_mass``.
    decode_direction : DecodeDirection
        Biological order in which ``step_mass`` accumulates.

    Returns
    -------
    Tensor
        Coordinates of shape ``(..., 4)``.

    Example
    -------
    >>> import torch
    >>> from alphanovo.model.rope import fragment_query_coordinates
    >>> step_mass = torch.tensor([0.0, 57.02146])
    >>> precursor_mass = torch.tensor(132.05349)
    >>> fragment_query_coordinates(step_mass, precursor_mass, "n_to_c").shape
    torch.Size([2, 4])
    """
    match decode_direction:
        case "n_to_c":
            nterm_mass = step_mass
            cterm_mass = precursor_mass - step_mass
        case "c_to_n":
            nterm_mass = precursor_mass - MASS_H2O - step_mass
            cterm_mass = step_mass + MASS_H2O
        case _:
            raise ValueError(f"Unknown decode direction: {decode_direction}")
    return torch.stack(
        (
            nterm_mass + MASS_PROTON,
            nterm_mass + 2.0 * MASS_PROTON,
            cterm_mass + MASS_PROTON,
            cterm_mass + 2.0 * MASS_PROTON,
        ),
        dim=-1,
    )


def aggregate_grouped_head_scores(head_scores: Tensor) -> Tensor:
    """Aggregate per-head compatibility scores into retrieval group scores.

    Parameters
    ----------
    head_scores : Tensor
        Score tensor of shape ``(..., H)`` with heads assigned cyclically to
        ``[N1, N2, C1, C2]``.

    Returns
    -------
    Tensor
        Grouped scores of shape ``(..., 4)`` obtained via ``logsumexp`` over
        the head axis within each group.

    Raises
    ------
    ValueError
        If ``H`` is not divisible by 4.
    """
    n_head = head_scores.shape[-1]
    if n_head % N_FRAGMENT_GROUPS != 0:
        raise ValueError(f"cross-attention requires n_head divisible by {N_FRAGMENT_GROUPS}, got {n_head}")
    return torch.logsumexp(head_scores.unflatten(-1, (n_head // N_FRAGMENT_GROUPS, N_FRAGMENT_GROUPS)), dim=-2)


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
        Rotary embedding dimension (must be even); zero disables rotation.
        For full RoPE this equals ``head_dim``; for partial RoPE it equals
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
        exponents = torch.arange(half_dim, dtype=torch.float32)
        # Zero rotary dimensions give an empty basis that leaves attention unrotated;
        # skip normalization so that case never divides by zero.
        if dim:
            exponents = exponents * (2.0 / dim)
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
        return self.from_divisors(mass, self.log_div_term.exp())

    @staticmethod
    def from_divisors(mass: Tensor, divisors: Tensor) -> Tensor:
        """Evaluate mass rotations using the frequency divisors for this forward pass."""
        angles = mass.unsqueeze(-1) / divisors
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
        rope_q: Tensor,
        rope_k: Tensor,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor
            Input of shape ``(B, S, D)``.
        rope_q : Tensor
            Query RoPE sin/cos per head group, shape ``(B, S, G_q, rotary_dim)``.
        rope_k : Tensor
            Key RoPE sin/cos per head group, shape ``(B, S, G_k, rotary_dim)``.
        padding_mask : Tensor, optional
            Boolean mask of shape ``(B, S)``, True = masked (padding).

        Returns
        -------
        Tensor
            Output of shape ``(B, S, D)``.
        """
        x = x + self._sa_block(self.norm1(x), rope_q, rope_k, padding_mask)
        return x + self.ffn(self.norm2(x))

    def forward_varlen(
        self,
        x: Tensor,
        rope_q: Tensor,
        rope_k: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: int,
    ) -> Tensor:
        """Forward pass on packed (varlen) input.

        Parameters
        ----------
        x : Tensor
            Packed input of shape ``(total, D)``.
        rope_q : Tensor
            Packed query RoPE sin/cos, shape ``(total, G_q, rotary_dim)``.
        rope_k : Tensor
            Packed key RoPE sin/cos, shape ``(total, G_k, rotary_dim)``.
        cu_seqlens : Tensor
            Cumulative sequence lengths, shape ``(B+1,)``, dtype int32.
        max_seqlen : int
            Maximum sequence length in the batch.

        Returns
        -------
        Tensor
            Output of shape ``(total, D)``.
        """
        x = x + self._sa_block_varlen(self.norm1(x), rope_q, rope_k, cu_seqlens, max_seqlen)
        return x + self.ffn(self.norm2(x))

    def _sa_block(
        self,
        x: Tensor,
        rope_q: Tensor,
        rope_k: Tensor,
        padding_mask: Tensor | None,
    ) -> Tensor:
        b, s, _ = x.shape

        q = apply_rope(self.w_q(x).view(b, s, self.n_head, self.head_dim), rope_q)
        k = apply_rope(self.w_k(x).view(b, s, self.n_head, self.head_dim), rope_k)
        v = self.w_v(x).view(b, s, self.n_head, self.head_dim)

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
        rope_q: Tensor,
        rope_k: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: int,
    ) -> Tensor:
        if flash_attn_varlen_func is None:
            raise ImportError(_FLASH_ATTN_ERR)
        q = self.w_q(x).view(-1, self.n_head, self.head_dim)
        k = self.w_k(x).view(-1, self.n_head, self.head_dim)
        v = self.w_v(x).view(-1, self.n_head, self.head_dim)

        input_dtype = q.dtype
        q = apply_rope(q, rope_q)
        k = apply_rope(k, rope_k)

        compute_dtype = torch.bfloat16 if input_dtype == torch.float32 else input_dtype
        q, k, v = q.to(compute_dtype), k.to(compute_dtype), v.to(compute_dtype)

        dp = self.attn_dropout_p if self.training else 0.0
        out = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, dropout_p=dp)
        out = out.to(input_dtype).reshape(-1, self.n_head * self.head_dim)
        return self.dropout(self.w_o(out))


class RoPEDecoderLayer(nn.Module):
    """Transformer decoder layer with Rotary Positional Embeddings.

    Contains both causal self-attention and cross-attention, each with
    their own RoPE embeddings. Self-attention uses cumulative mass for Q
    and K; cross-attention uses theoretical fragment m/z for Q and peak m/z
    for K.

    Uses Pre-LN (normalize before sub-layers).

    Parameters
    ----------
    dim_model : int
        Model dimensionality.
    n_head : int
        Number of attention heads. Must be divisible by 4.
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
        assert n_head % N_FRAGMENT_GROUPS == 0, (
            f"cross-attention requires n_head divisible by {N_FRAGMENT_GROUPS}, got {n_head}"
        )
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

        self.ffn = _build_ffn(dim_model, dim_feedforward, dropout, activation)
        self.attn_dropout_p = dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(  # noqa: PLR0913
        self,
        tgt: Tensor,
        memory: Tensor,
        self_rope_q: Tensor,
        self_rope_k: Tensor,
        cross_rope_q: Tensor,
        cross_rope_k: Tensor,
        memory_padding_mask: Tensor | None = None,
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
        self_rope_q : Tensor
            Self-attention query RoPE, shape ``(B, T, 2, rotary_dim)``.
        self_rope_k : Tensor
            Self-attention key RoPE, shape ``(B, T, 1, rotary_dim)``.
        cross_rope_q : Tensor
            Cross-attention query RoPE, shape ``(B, T, 4, rotary_dim)``.
        cross_rope_k : Tensor
            Cross-attention key RoPE, shape ``(B, S, 2, rotary_dim)``.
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
        tgt = tgt + self._self_attn_block(self.norm1(tgt), self_rope_q, self_rope_k)
        cross_tgt = self.norm2(tgt)
        tgt = tgt + self._cross_attn_block(cross_tgt, memory, cross_rope_q, cross_rope_k, memory_padding_mask)
        tgt = tgt + self.ffn(self.norm3(tgt))
        if return_cross_inputs:
            return tgt, cross_tgt
        return tgt

    def forward_varlen_cross(  # noqa: PLR0913
        self,
        tgt: Tensor,
        memory_packed: Tensor,
        self_rope_q: Tensor,
        self_rope_k: Tensor,
        cross_rope_q_packed: Tensor,
        cross_rope_k_packed: Tensor,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        indices_q: Tensor,
        seq_len_q: int,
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
        self_rope_q : Tensor
            Self-attention query RoPE, shape ``(B, T, 2, rotary_dim)``.
        self_rope_k : Tensor
            Self-attention key RoPE, shape ``(B, T, 1, rotary_dim)``.
        cross_rope_q_packed : Tensor
            Packed cross-attention query RoPE, shape ``(total_q, 4, rotary_dim)``.
        cross_rope_k_packed : Tensor
            Packed cross-attention key RoPE, shape ``(total_enc, 2, rotary_dim)``.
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
        return_cross_inputs : bool, keyword-only, optional
            When True, also return the normalized cross-attention input
            ``cross_tgt``. Default: ``False``.

        Returns
        -------
        Tensor or tuple[Tensor, Tensor]
            Output of shape ``(B, T, D)``, with ``cross_tgt`` when
            ``return_cross_inputs`` is True.
        """
        tgt = tgt + self._self_attn_block(self.norm1(tgt), self_rope_q, self_rope_k)
        cross_tgt = self.norm2(tgt)
        tgt = tgt + self._cross_attn_block_varlen(
            cross_tgt,
            memory_packed,
            cross_rope_q_packed,
            cross_rope_k_packed,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            indices_q,
            seq_len_q,
        )
        tgt = tgt + self.ffn(self.norm3(tgt))
        if return_cross_inputs:
            return tgt, cross_tgt
        return tgt

    def _self_attn_block(self, tgt: Tensor, self_rope_q: Tensor, self_rope_k: Tensor) -> Tensor:
        b, t, _ = tgt.shape

        q = apply_rope(self.self_q(tgt).view(b, t, self.n_head, self.head_dim), self_rope_q)
        k = apply_rope(self.self_k(tgt).view(b, t, self.n_head, self.head_dim), self_rope_k)
        v = self.self_v(tgt).view(b, t, self.n_head, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        dp = self.attn_dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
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

        q = apply_rope(self.cross_q(tgt).view(b, t, self.n_head, self.head_dim), cross_rope_q)
        k = apply_rope(self.cross_k(memory).view(b, s, self.n_head, self.head_dim), cross_rope_k)
        v = self.cross_v(memory).view(b, s, self.n_head, self.head_dim)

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
        cross_rope_k_packed: Tensor,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        indices_q: Tensor,
        seq_len_q: int,
    ) -> Tensor:
        if flash_attn_varlen_func is None:
            raise ImportError(_FLASH_ATTN_ERR)
        b = tgt.shape[0]

        q = self.cross_q(tgt).view(b * seq_len_q, self.n_head, self.head_dim)
        q = index_first_axis(q, indices_q)

        k = self.cross_k(memory_packed).view(-1, self.n_head, self.head_dim)
        v = self.cross_v(memory_packed).view(-1, self.n_head, self.head_dim)

        input_dtype = q.dtype
        q = apply_rope(q, cross_rope_q_packed)
        k = apply_rope(k, cross_rope_k_packed)

        compute_dtype = torch.bfloat16 if input_dtype == torch.float32 else input_dtype
        q, k, v = q.to(compute_dtype), k.to(compute_dtype), v.to(compute_dtype)

        dp = self.attn_dropout_p if self.training else 0.0
        out = flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=dp)

        out = pad_input(out.to(input_dtype).reshape(-1, self.n_head * self.head_dim), indices_q, b, seq_len_q)
        return self.dropout2(self.cross_o(out))

    @torch.no_grad()
    def pack_projections(self, dtype: torch.dtype) -> PackedProjections:
        """Cast the weights of the cached decoding steps to ``dtype`` once, concatenating the input projections.

        Parameters
        ----------
        dtype : torch.dtype
            Dtype the decoding steps compute in. Autocast recasts weights of other dtypes
            at every step, because it caches casts only for weights that require gradients.

        Returns
        -------
        PackedProjections
            Weights and biases in ``dtype``.
        """
        gate_up = down = None
        if isinstance(self.ffn, SwiGLUFFN):
            gate_up = torch.cat((self.ffn.w_gate.weight, self.ffn.w_up.weight)).to(dtype)
            down = self.ffn.w_down.weight.to(dtype)
        return PackedProjections(
            self_weight=torch.cat((self.self_q.weight, self.self_k.weight, self.self_v.weight)).to(dtype),
            self_bias=torch.cat((self.self_q.bias, self.self_k.bias, self.self_v.bias)).to(dtype),
            self_out_weight=self.self_o.weight.to(dtype),
            self_out_bias=self.self_o.bias.to(dtype),
            cross_query_weight=self.cross_q.weight.to(dtype),
            cross_query_bias=self.cross_q.bias.to(dtype),
            cross_out_weight=self.cross_o.weight.to(dtype),
            cross_out_bias=self.cross_o.bias.to(dtype),
            gate_up=gate_up,
            down=down,
        )

    def project_cross_keys(self, memory: Tensor, cross_rope_k: Tensor) -> Tensor:
        """Project and rotate encoder peaks once per spectrum.

        Returns the keys and values stacked, shape ``(2, spectra, heads, peaks, head_dim)``.
        """
        shape = (*memory.shape[:2], self.n_head, self.head_dim)
        keys = apply_rope(self.cross_k(memory).view(shape), cross_rope_k).transpose(1, 2)
        # Copying the transposed projections into one tensor is faster than stacking them, on MPS and CUDA alike.
        stacked = keys.new_empty((2, *keys.shape))
        stacked[0] = keys
        stacked[1] = self.cross_v(memory).view(shape).transpose(1, 2)
        return stacked

    def prefill_cached(
        self, tgt: Tensor, self_rope_q: Tensor, cross_rope_q: Tensor, cache: DecoderCache, layer: int
    ) -> Tensor:
        """Decode the seed once per spectrum and store its keys and values for every beam.

        Parameters
        ----------
        tgt : Tensor
            Precursor and seed embeddings of shape ``(spectra, steps, dim_model)``.
        self_rope_q, cross_rope_q : Tensor
            Signed cumulative mass and theoretical fragment m/z rotations at the seed positions.
        cache : DecoderCache
            Generation state with allocated storage and packed projections.
        layer : int
            Index of this layer in the decoder stack.

        Returns
        -------
        Tensor
            Layer output of the same shape as ``tgt``.
        """
        q, k, v = self._cached_self_projections(tgt, self_rope_q, cache.projections[layer])
        keys, values = cache.self_kv[layer]
        steps = tgt.size(1)
        # Each beam starts from the same seed. Broadcasting avoids an expanded prefill.
        for history, seed in ((keys, k), (values, v)):
            history[..., :steps, :].unflatten(0, (tgt.size(0), -1)).copy_(seed[:, None])
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self._finish_cached_layer(tgt, out, cross_rope_q, cache, layer)

    def step_cached(
        self, tgt: Tensor, self_rope_q: Tensor, cross_rope_q: Tensor, cache: DecoderCache, layer: int
    ) -> Tensor:
        """Append one position to each beam's history and attend over the populated prefix.

        Parameters
        ----------
        tgt : Tensor
            Embedding of each beam's newest token, shape ``(spectra * beams, 1, dim_model)``.
        self_rope_q, cross_rope_q : Tensor
            Signed cumulative mass and theoretical fragment m/z rotations at the new position.
        cache : DecoderCache
            Generation state whose ``length`` is the position being written.
        layer : int
            Index of this layer in the decoder stack.

        Returns
        -------
        Tensor
            Layer output of the same shape as ``tgt``.
        """
        q, k, v = self._cached_self_projections(tgt, self_rope_q, cache.projections[layer])
        keys, values = cache.self_kv[layer]
        position = cache.length
        keys[..., position : position + 1, :] = k
        values[..., position : position + 1, :] = v
        history = position + 1
        out = F.scaled_dot_product_attention(q, keys[..., :history, :], values[..., :history, :])
        return self._finish_cached_layer(tgt, out, cross_rope_q, cache, layer)

    def teacher_forced_cached(
        self, tgt: Tensor, self_rope_q: Tensor, cross_rope_q: Tensor, cache: DecoderCache, layer: int
    ) -> Tensor:
        """Attend over each row's own tokens and to its spectrum's cached encoder keys and values.

        Parameters
        ----------
        tgt : Tensor
            Precursor and token embeddings of shape ``(spectra * beams, steps, dim_model)``, the rows of a spectrum
            adjacent.
        self_rope_q, cross_rope_q : Tensor
            Signed cumulative mass and theoretical fragment m/z rotations at every position.
        cache : DecoderCache
            Encoder keys and values and packed projections. The peptide history is neither read nor written.
        layer : int
            Index of this layer in the decoder stack.

        Returns
        -------
        Tensor
            Layer output of the same shape as ``tgt``.
        """
        q, k, v = self._cached_self_projections(tgt, self_rope_q, cache.projections[layer])
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self._finish_cached_layer(tgt, out, cross_rope_q, cache, layer)

    def _cached_self_projections(
        self, tgt: Tensor, self_rope_q: Tensor, projections: PackedProjections
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Project queries, keys and values in one matrix multiply and rotate queries and keys."""
        rows, steps, _ = tgt.shape
        q, k, v = (
            F.linear(self.norm1(tgt), projections.self_weight, projections.self_bias)
            .reshape(rows, steps, 3, self.n_head, self.head_dim)
            .unbind(2)
        )
        q = apply_rope(q, self_rope_q)
        k = apply_rope(k, self_rope_q[:, :, :1])
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def _finish_cached_layer(
        self, tgt: Tensor, self_attention: Tensor, cross_rope_q: Tensor, cache: DecoderCache, layer: int
    ) -> Tensor:
        """Apply the self-attention output, cross-attention to the spectrum and the feed-forward block."""
        rows, steps, dim = tgt.shape
        projections = cache.projections[layer]
        self_attention = self_attention.transpose(1, 2).reshape_as(tgt)
        tgt = tgt + self.dropout1(F.linear(self_attention, projections.self_out_weight, projections.self_out_bias))

        # Stack each spectrum's beams along the query axis so they share its encoder keys and values.
        cross_keys, cross_values = cache.cross_kv[layer]
        q = F.linear(self.norm2(tgt), projections.cross_query_weight, projections.cross_query_bias)
        q = apply_rope(q.view(rows, steps, self.n_head, self.head_dim), cross_rope_q)
        q = q.reshape(cross_keys.size(0), -1, self.n_head, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, cross_keys, cross_values, attn_mask=cache.cross_mask)
        out = out.transpose(1, 2).reshape(rows, steps, dim)
        tgt = tgt + self.dropout2(F.linear(out, projections.cross_out_weight, projections.cross_out_bias))

        hidden = self.norm3(tgt)
        if projections.gate_up is not None:
            gate, up = F.linear(hidden, projections.gate_up).chunk(2, dim=-1)
            return tgt + self.ffn.dropout(F.linear(F.silu(gate) * up, projections.down))
        return tgt + self.ffn(hidden)
