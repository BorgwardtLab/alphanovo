"""Peptide encoder for contrastive learning."""

import torch
import torch.nn.functional as F  # noqa: N812
from depthcharge.components.encoders import FloatEncoder
from torch import Tensor, nn

from alphanovo.model.rope import (
    MassBasis,
    RoPEEncoderLayer,
    compute_cumulative_mass,
    negate_rope,
)


class PeptideEncoder(nn.Module):
    """Encode peptide sequences into fixed-size representations using RoPE.

    Prepends a learnable ``[PEP]`` token (conditioned on precursor mass
    and charge) to the sequence, runs through RoPE encoder layers, and
    returns full sequence embeddings. Position 0 is the global peptide
    representation.

    Parameters
    ----------
    dim_model : int
        Model dimensionality.
    n_head : int
        Number of attention heads.
    dim_feedforward : int
        FFN hidden size.
    n_layers : int
        Number of encoder layers.
    dropout : float
        Dropout probability.
    activation : str
        Activation function name.
    max_charge : int
        Maximum charge for the charge embedding.
    max_length : int
        Maximum peptide length for position embeddings.
    vocab_embedding : nn.Embedding, optional
        Shared vocabulary embedding (weight tying with decoder).
    token_masses : Tensor, optional
        Mass lookup of shape ``(vocab_size,)``.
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
        n_layers: int = 3,
        dropout: float = 0.0,
        activation: str = "gelu",
        max_charge: int = 10,
        max_length: int = 100,
        vocab_embedding: nn.Embedding | None = None,
        token_masses: Tensor | None = None,
        rope_lambda_max: float = 1e4,
        rope_lambda_min: float = 1e-5,
    ) -> None:
        super().__init__()

        if vocab_embedding is not None:
            self.vocab_embedding = vocab_embedding
        else:
            raise ValueError("vocab_embedding must be provided")

        if token_masses is not None:
            self.register_buffer("token_masses", token_masses.clone())
        else:
            raise ValueError("token_masses must be provided")

        self.peptide_token = nn.Parameter(torch.randn(1, 1, dim_model))
        self.pos_embedding = nn.Embedding(max_length + 2, dim_model)
        self.mass_encoder = FloatEncoder(dim_model)
        self.charge_encoder = nn.Embedding(max_charge, dim_model)

        head_dim = dim_model // n_head
        rotary_dim = head_dim // 2 * 2
        self.mass_basis = MassBasis(
            rotary_dim,
            lambda_max=rope_lambda_max,
            lambda_min=rope_lambda_min,
        )

        self.layers = nn.ModuleList(
            [
                RoPEEncoderLayer(
                    dim_model=dim_model,
                    n_head=n_head,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, gt_tokens: Tensor, precursors: Tensor) -> Tensor:
        """Encode a batch of peptide sequences.

        Parameters
        ----------
        gt_tokens : Tensor
            Token indices of shape ``(B, L)`` with CLS, EOS, PAD.
        precursors : Tensor
            Precursor info of shape ``(B, 3+)`` with columns
            ``[neutral_mass, charge, mz, ...]``.

        Returns
        -------
        Tensor
            Encoded representations of shape ``(B, L+1, D)``. Position 0
            is the global peptide representation.
        """
        b = gt_tokens.shape[0]

        token_embeds = self.vocab_embedding(gt_tokens)

        mass_embed = self.mass_encoder(precursors[:, None, 0])
        charge_int = precursors[:, 1].long().clamp(1, self.charge_encoder.num_embeddings) - 1
        charge_embed = self.charge_encoder(charge_int).unsqueeze(1)
        pep_token = self.peptide_token.expand(b, -1, -1) + mass_embed + charge_embed

        x = torch.cat([pep_token, token_embeds], dim=1)

        positions = torch.arange(x.shape[1], device=x.device)
        x = x + self.pos_embedding(positions)

        cum_mass = compute_cumulative_mass(gt_tokens, self.token_masses)
        rope_mass = F.pad(cum_mass, (1, 0), value=0.0)
        rope = self.mass_basis(rope_mass)
        rope_neg = negate_rope(rope)

        padding_mask = torch.zeros(b, x.shape[1], dtype=torch.bool, device=x.device)
        token_pad = gt_tokens == self.vocab_embedding.padding_idx
        padding_mask[:, 1:] = token_pad

        for layer in self.layers:
            x = layer(x, rope, rope_neg, padding_mask=padding_mask)

        return x
