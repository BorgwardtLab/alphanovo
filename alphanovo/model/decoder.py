"""Decoder module."""

import math
from typing import Literal

import torch
from depthcharge.components.encoders import FloatEncoder, PositionalEncoder
from torch import nn

from alphanovo.tokenizers.converters import BatchConverter
from alphanovo.tokenizers.tokenizers import Alphabet


def generate_tgt_mask(sz: int, device: torch.device | None = None) -> torch.Tensor:
    """Generate a square mask for the sequence.

    Parameters
    ----------
    sz : int
        The length of the target sequence.
    device : torch.device, optional
        Device to create the mask on. If None, creates on CPU.
    """
    return ~torch.triu(torch.ones(sz, sz, dtype=torch.bool, device=device)).transpose(0, 1)


class PeptideDecoder(nn.Module):
    """A transformer decoder for peptide sequences.

    Parameters
    ----------
    dim_model : int
        The latent dimensionality to represent the amino acids in a peptide sequence.
    n_head : int
        The number of attention heads in each layer. `dim_model` must be divisible by `n_head`.
    dim_feedforward : int
        The dimensionality of the fully connected layers in the Transformer layers of the model.
    n_layers : int
        The number of Transformer layers.
    activation : str, optional
        The activation function to use in the Transformer layers.
    norm_first : bool, optional
        If True, normalization is applied before each sub-layer.
    dropout : float
        The dropout probability for all layers.
    pos_encoder : bool
        Use positional encodings for the amino acid sequence.
    reverse : bool
        Sequence peptides from c-terminus to n-terminus.
    max_charge : int
        The maximum charge to embed.
    use_context : bool
        If True, accept optional context vectors for conditioning.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        dim_model: int = 128,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        activation: str = "gelu",
        dropout: float = 0,
        max_charge: int = 5,
        alphabet: Alphabet | None = None,
        *,
        norm_first: bool = True,
        pos_encoder: bool = True,
        reverse: bool = False,
        precursor_encoding_mode: Literal["sum", "concat"] = "sum",
        include_rt: bool = False,
        use_context: bool = False,
        final_layer_norm: bool = False,
        scale_embeddings: bool = False,
        tie_embeddings: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.alphabet = alphabet
        self.reverse = reverse
        self.use_context = use_context
        self.scale_embeddings = scale_embeddings
        self.embed_scale = math.sqrt(dim_model) if scale_embeddings else 1.0
        self.batch_converter = BatchConverter(self.alphabet, truncation_seq_length=100)

        if pos_encoder:
            self.pos_encoder = PositionalEncoder(dim_model)
        else:
            self.pos_encoder = nn.Identity()

        # Precursor encoding configuration
        self.precursor_encoding_mode = precursor_encoding_mode
        self.include_rt = include_rt
        valid_modes = {"sum", "concat"}
        if self.precursor_encoding_mode not in valid_modes:
            raise ValueError(
                f"precursor_encoding_mode must be one of {sorted(valid_modes)}, got '{self.precursor_encoding_mode}'"
            )

        # Calculate feature dimensions based on encoding mode
        n_precursor_features = 2 + (1 if include_rt else 0)  # mass + charge + (optional rt)

        if precursor_encoding_mode == "concat":
            if dim_model % n_precursor_features != 0:
                raise ValueError(
                    f"dim_model ({dim_model}) must be divisible by number of "
                    f"precursor features ({n_precursor_features}) in concat mode"
                )
            feature_dim = dim_model // n_precursor_features
        else:
            # Additive mode: each feature encodes to full dim_model
            feature_dim = dim_model

        self._feature_dim = feature_dim
        self._n_precursor_features = n_precursor_features

        # Precursor encoders
        self.charge_encoder = nn.Embedding(max_charge, feature_dim)
        self.max_charge = max_charge
        self.mass_encoder = FloatEncoder(feature_dim)
        self.rt_encoder = FloatEncoder(feature_dim) if include_rt else None

        if precursor_encoding_mode == "concat":
            self.precursor_projection = nn.Linear(dim_model, dim_model)
        else:
            self.precursor_projection = None

        # Amino acid encoder (always uses full dim_model)
        self.aa_encoder = nn.Embedding(
            self.alphabet.vocab_size,
            dim_model,
            padding_idx=self.alphabet.padding_idx,
        )
        layer = nn.TransformerDecoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
        )

        # Final layer norm (used by BART and T5)
        # Reference: https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerDecoder.html
        decoder_norm = nn.LayerNorm(dim_model) if final_layer_norm else None

        self.transformer_decoder = nn.TransformerDecoder(
            layer,
            num_layers=n_layers,
            norm=decoder_norm,
        )

        self.final = nn.Linear(dim_model, self.alphabet.vocab_size)

        # Tie decoder input/output embeddings (used by BART and T5)
        # This shares weights between aa_encoder and final projection
        # Reference: BART https://arxiv.org/abs/1910.13461, T5 https://arxiv.org/abs/1910.10683
        if tie_embeddings:
            self.final.weight = self.aa_encoder.weight

    def _encode_precursors(self, precursors: torch.Tensor) -> torch.Tensor:
        """Encode precursor features into embeddings.

        Parameters
        ----------
        precursors : torch.Tensor
            Precursor tensor with columns:
            - [:, 0]: neutral_mass
            - [:, 1]: charge
            - [:, 2]: precursor_mz (ignored)
            - [:, 3]: rt_norm (optional, only used if include_rt=True)

        Returns
        -------
        torch.Tensor
            Encoded precursor embedding of shape (batch, 1, dim_model)
        """
        # Encode mass
        masses = self.mass_encoder(precursors[:, None, 0])  # (batch, 1, feature_dim)

        # Encode charge
        charges_int = torch.clamp(precursors[:, 1].int(), 1, self.max_charge)
        charges = self.charge_encoder(charges_int - 1)[:, None, :]  # (batch, 1, feature_dim)

        if self.precursor_encoding_mode == "sum":
            encoded = masses + charges
            if self.include_rt:
                encoded = encoded + self.rt_encoder(precursors[:, None, 3])
        elif self.precursor_encoding_mode == "concat":
            embeddings = [masses, charges]
            if self.include_rt:
                embeddings.append(self.rt_encoder(precursors[:, None, 3]))
            encoded = torch.cat(embeddings, dim=-1)
            encoded = self.precursor_projection(encoded)
        else:
            raise ValueError(f"Unknown precursor_encoding_mode: {self.precursor_encoding_mode}")

        return encoded

    def forward(
        self,
        sequences: list[str] | torch.Tensor | None,
        precursors: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Generate amino acid predictions for all positions in the sequences.

        For each position in the sequence, predicts probabilities for the next amino acid,
        using only information from previous positions (via causal masking).

        Parameters
        ----------
        sequences : list[str] | torch.Tensor | None
            Input peptide sequences.
            - If a torch.Tensor of shape (B, L): token indices for the sequences.
            - If None: decoding is conditioned only on the precursor embedding (no sequence tokens).
              This is used by Casanovo for the initial beam search step.
            - Note: The list[str] case is not fully implemented in the current code.
        precursors : torch.Tensor
            Precursor features of shape (B, 3) or (B, 4) with columns:
            - [:, 0]: neutral_mass
            - [:, 1]: charge
            - [:, 2]: precursor_mz (ignored)
            - [:, 3]: rt_norm (optional, only used if include_rt=True)
        memory : torch.Tensor
            Encoder outputs of shape (B, P+1, D), where:
            - P+1 = n_peaks + 1 (the extra position is the learned latent spectrum token)
            - D = dim_model
        memory_key_padding_mask : torch.Tensor
            Boolean mask of shape (B, P+1), dtype=bool.
            True indicates positions in `memory` that should be masked (padding).
        context : torch.Tensor, optional
            Projected context vectors of shape (B, D) to add to precursor embedding.
            Only used if use_context=True was set during initialization.

        Returns
        -------
        scores : torch.Tensor
            Raw logits before softmax over the vocabulary, shape (V,).
            - If `sequences` is provided: (B, L+1, V) where:
              - position 0: precursor embedding
              - positions 1 to L: sequence positions
            - If `sequences` is None: (B, 1, V) for the precursor step only.
        tokens : torch.Tensor
            The input token tensor used by the decoder:
            - If `sequences` is provided: shape (B, L)
            - If `sequences` is None: shape (1, 0) - empty batch with no sequence
        """
        if sequences is None:
            tokens = torch.tensor([[]]).to(self.device)
        elif isinstance(sequences[0], str):
            _, tokens = self.batch_converter(sequences)
        elif isinstance(sequences[0], torch.Tensor):
            tokens = sequences
        else:
            raise ValueError("Invalid input type for sequences.")

        if self.reverse:
            tokens = tokens.flip(dims=[1])  # type: ignore[attr-defined]

        # Encode precursor features
        precursor_embedding = self._encode_precursors(precursors)  # (batch, 1, dim_model)

        # Add context to precursor embedding if provided and enabled
        if self.use_context and context is not None:
            # context: (B, D) -> (B, 1, D)
            precursor_embedding = precursor_embedding + context.unsqueeze(1)

        # Feed through model:
        # Apply embedding scaling if enabled (BART scales by sqrt(dim_model))
        aa_embeddings = self.aa_encoder(tokens) * self.embed_scale if sequences is not None else None
        tgt = precursor_embedding if sequences is None else torch.cat([precursor_embedding, aa_embeddings], dim=1)

        tgt_key_padding_mask = tgt.sum(axis=2) == 0
        tgt = self.pos_encoder(tgt)
        # Create mask directly on device to avoid CPU->GPU transfer issues with torch.compile
        tgt_mask = generate_tgt_mask(tgt.shape[1], device=self.device)
        preds = self.transformer_decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.final(preds), tokens  # type: ignore[invalid-return-type] # TODO: fix

    @property
    def device(self) -> torch.device:
        """The current device for the model."""
        return next(self.parameters()).device

    def tokenize(self, sequence: str) -> torch.Tensor:
        """Transform a peptide sequence into tokens."""
        return self.alphabet.encode(sequence)

    def detokenize(self, tokens: torch.Tensor) -> str:
        """Transform tokens back into a peptide sequence."""
        if self.reverse:
            tokens = tokens.flip(dims=[0])
        if tokens.dim() == 0:
            tokens = tokens.unsqueeze(0)
        return self.alphabet.decode(tokens)
