"""Decoder module."""

import torch
from depthcharge.components.encoders import FloatEncoder, PositionalEncoder
from torch import nn

from alphanovo.tokenizers.converters import BatchConverter
from alphanovo.tokenizers.tokenizers import Alphabet


def generate_tgt_mask(sz: int) -> torch.Tensor:
    """Generate a square mask for the sequence.

    Parameters
    ----------
    sz : int
        The length of the target sequence.
    """
    return ~torch.triu(torch.ones(sz, sz, dtype=torch.bool)).transpose(0, 1)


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
        **kwargs,
    ) -> None:
        super().__init__()
        self.alphabet = alphabet
        self.reverse = reverse
        self.batch_converter = BatchConverter(self.alphabet, truncation_seq_length=100)

        if pos_encoder:
            self.pos_encoder = PositionalEncoder(dim_model)
        else:
            self.pos_encoder = nn.Identity()

        self.charge_encoder = nn.Embedding(max_charge, dim_model)
        self.max_charge = max_charge
        self.aa_encoder = nn.Embedding(
            self.alphabet.vocab_size,
            dim_model,
            padding_idx=self.alphabet.padding_idx,
        )

        # Additional model components
        self.mass_encoder = FloatEncoder(dim_model)
        layer = nn.TransformerDecoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
        )

        self.transformer_decoder = nn.TransformerDecoder(
            layer,
            num_layers=n_layers,
        )

        self.final = nn.Linear(dim_model, self.alphabet.vocab_size)

    def forward(
        self,
        sequences: list[str] | torch.Tensor | None,
        precursors: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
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
            Precursor features of shape (B, 2+) with columns [mass, charge, ...].
            Only the first two columns (mass and charge) are used by the decoder.
            Additional columns (e.g., precursor_mz) are ignored but allowed.
        memory : torch.Tensor
            Encoder outputs of shape (B, P+1, D), where:
            - P+1 = n_peaks + 1 (the extra position is the learned latent spectrum token)
            - D = dim_model
        memory_key_padding_mask : torch.Tensor
            Boolean mask of shape (B, P+1), dtype=bool.
            True indicates positions in `memory` that should be masked (padding).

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

        # Prepare mass and charge (use only first 2 columns: mass and charge)
        precursors = precursors[:, :2]
        masses = self.mass_encoder(precursors[:, None, 0])
        # all peptides have a charge of at least one, otherwise they are not observable with MS
        charges_int = torch.clamp(precursors[:, 1].int(), 1, self.max_charge)
        charges = self.charge_encoder(charges_int - 1)
        precursors = masses + charges[:, None, :]  # Shape (batch_size, 1, dim_model)

        # Feed through model:
        tgt = precursors if sequences is None else torch.cat([precursors, self.aa_encoder(tokens)], dim=1)

        tgt_key_padding_mask = tgt.sum(axis=2) == 0
        tgt = self.pos_encoder(tgt)
        tgt_mask = generate_tgt_mask(tgt.shape[1]).to(self.device)
        preds = self.transformer_decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask.to(self.device),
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
