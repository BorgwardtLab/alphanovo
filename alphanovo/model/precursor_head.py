"""DETR-style precursor detection head."""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from alphanovo.model.hl_gauss import make_bin_edges
from alphanovo.model.rope import MassBasis, _build_ffn, apply_rope


class PrecursorDecoderLayer(nn.Module):
    """Decoder layer for precursor detection queries.

    Self-attention among queries (no RoPE, no causal mask), followed by
    cross-attention to encoder memory (RoPE on keys from encoder m/z).

    Parameters
    ----------
    dim_model : int
        Model dimensionality.
    n_head : int
        Number of attention heads.
    dim_feedforward : int
        FFN hidden size.
    dropout : float
        Dropout probability.
    activation : str
        Activation function name.
    """

    def __init__(
        self,
        dim_model: int,
        n_head: int,
        dim_feedforward: int,
        dropout: float = 0.0,
        activation: str = "gelu",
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

        self.ffn = _build_ffn(dim_model, dim_feedforward, dropout, activation)
        self.attn_dropout_p = dropout

    def forward(
        self,
        queries: Tensor,
        memory: Tensor,
        cross_rope_k: Tensor,
        memory_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        queries : Tensor
            Detection queries of shape ``(B, K, D)``.
        memory : Tensor
            Encoder output of shape ``(B, S, D)``.
        cross_rope_k : Tensor
            RoPE for encoder keys, shape ``(B, S, rotary_dim)``.
        memory_padding_mask : Tensor, optional
            Boolean mask for memory, shape ``(B, S)``, True = padding.

        Returns
        -------
        Tensor
            Updated queries, shape ``(B, K, D)``.
        """
        queries = queries + self._self_attn(self.norm1(queries))
        queries = queries + self._cross_attn(self.norm2(queries), memory, cross_rope_k, memory_padding_mask)
        return queries + self.ffn(self.norm3(queries))

    def _self_attn(self, x: Tensor) -> Tensor:
        b, k, _ = x.shape
        q = self.self_q(x).view(b, k, self.n_head, self.head_dim).transpose(1, 2)
        k_ = self.self_k(x).view(b, k, self.n_head, self.head_dim).transpose(1, 2)
        v = self.self_v(x).view(b, k, self.n_head, self.head_dim).transpose(1, 2)

        dp = self.attn_dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k_, v, dropout_p=dp)
        out = out.transpose(1, 2).contiguous().view(b, k, -1)
        return self.self_o(out)

    def _cross_attn(
        self,
        queries: Tensor,
        memory: Tensor,
        cross_rope_k: Tensor,
        memory_padding_mask: Tensor | None,
    ) -> Tensor:
        b, k_q, _ = queries.shape
        s = memory.shape[1]

        q = self.cross_q(queries).view(b, k_q, self.n_head, self.head_dim)
        k = self.cross_k(memory).view(b, s, self.n_head, self.head_dim)
        v = self.cross_v(memory).view(b, s, self.n_head, self.head_dim)

        k = apply_rope(k, cross_rope_k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if memory_padding_mask is not None:
            attn_mask = torch.where(
                memory_padding_mask.unsqueeze(1).unsqueeze(2),
                float("-inf"),
                0.0,
            ).to(dtype=q.dtype)

        dp = self.attn_dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        out = out.transpose(1, 2).contiguous().view(b, k_q, -1)
        return self.cross_o(out)


class PrecursorDetectionHead(nn.Module):
    """DETR-style precursor detection with learned object queries.

    Parameters
    ----------
    dim_model : int
        Model dimensionality.
    n_head : int
        Number of attention heads.
    dim_feedforward : int
        FFN hidden size.
    n_queries : int
        Number of detection queries (max precursors per spectrum).
    n_layers : int
        Number of decoder layers.
    n_bins : int
        Number of m/z histogram bins.
    max_charge : int
        Maximum charge state.
    min_mz : float
        Lower bound of the m/z range.
    max_mz : float
        Upper bound of the m/z range.
    dropout : float
        Dropout probability.
    activation : str
        Activation function name.
    rope_lambda_max : float
        Maximum RoPE wavelength.
    rope_lambda_min : float
        Minimum RoPE wavelength.
    """

    def __init__(  # noqa: PLR0913
        self,
        dim_model: int,
        n_head: int,
        dim_feedforward: int,
        n_queries: int = 5,
        n_layers: int = 2,
        n_bins: int = 256,
        max_charge: int = 10,
        min_mz: float = 300.0,
        max_mz: float = 2000.0,
        dropout: float = 0.0,
        activation: str = "gelu",
        rope_lambda_max: float = 1e4,
        rope_lambda_min: float = 1e-5,
    ) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_queries, dim_model))

        self.layers = nn.ModuleList(
            [
                PrecursorDecoderLayer(
                    dim_model=dim_model,
                    n_head=n_head,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(n_layers)
            ]
        )

        head_dim = dim_model // n_head
        rotary_dim = head_dim // 2 * 2
        self.mass_basis = MassBasis(
            rotary_dim,
            lambda_max=rope_lambda_max,
            lambda_min=rope_lambda_min,
        )

        self.mz_head = nn.Linear(dim_model, n_bins)
        self.charge_head = nn.Linear(dim_model, max_charge)
        self.confidence_head = nn.Linear(dim_model, 1)
        self.sigma_head = nn.Linear(dim_model, 1)

        edges = make_bin_edges(min_mz, max_mz, n_bins)
        centers = (edges[:-1] + edges[1:]) / 2
        self.register_buffer("bin_edges", edges)
        self.register_buffer("bin_centers", centers)

    def forward(
        self,
        memory: Tensor,
        mem_mask: Tensor,
        encoder_mz: Tensor,
    ) -> dict[str, Tensor]:
        """Run precursor detection.

        Parameters
        ----------
        memory : Tensor
            Encoder output of shape ``(B, S, D)``.
        mem_mask : Tensor
            Boolean mask for memory, shape ``(B, S)``, True = padding.
        encoder_mz : Tensor
            Encoder peak m/z of shape ``(B, S)``.

        Returns
        -------
        dict[str, Tensor]
            ``"mz_logits"`` (B, K, n_bins), ``"charge_logits"`` (B, K,
            max_charge), ``"confidence"`` (B, K) in [0, 1],
            ``"sigma"`` (B, K) > 0.
        """
        b = memory.shape[0]
        q = self.queries.unsqueeze(0).expand(b, -1, -1)
        cross_rope_k = self.mass_basis(encoder_mz)

        for layer in self.layers:
            q = layer(q, memory, cross_rope_k, memory_padding_mask=mem_mask)

        return {
            "mz_logits": self.mz_head(q),
            "charge_logits": self.charge_head(q),
            "confidence": torch.sigmoid(self.confidence_head(q).squeeze(-1)),
            "sigma": F.softplus(self.sigma_head(q).squeeze(-1)),
        }
