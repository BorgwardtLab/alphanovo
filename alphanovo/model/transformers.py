from __future__ import annotations

import torch
from depthcharge.components.encoders import FloatEncoder, PeakEncoder, PositionalEncoder
from torch import nn

from alphanovo.tokenizers import BatchConverter
from alphanovo.tokenizers.tokenizers import Alphabet


def generate_tgt_mask(sz: int) -> torch.Tensor:
    """Generate a square mask for the sequence.

    Parameters
    ----------
    sz : int
        The length of the target sequence.
    """
    return ~torch.triu(torch.ones(sz, sz, dtype=torch.bool)).transpose(0, 1)


def listify(obj: object) -> list[object]:  # TODO: (types) clarify type
    """Turn an object into a list, but don't split strings."""
    try:
        assert not isinstance(obj, str)
        iter(obj)
    except (AssertionError, TypeError):
        obj = [obj]

    return list(obj)


class SpectrumEncoder(torch.nn.Module):
    """A Transformer encoder for input mass spectra.

    Parameters
    ----------
    dim_model : int, optional
        The latent dimensionality to represent peaks in the mass spectrum.
    n_head : int, optional
        The number of attention heads in each layer. ``dim_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the Transformer
        layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    activation : str, optional
        The activation function to use in the Transformer layers.
    norm_first : bool, optional
        If True, normalization is applied before each sub-layer.
    dropout : float, optional
        The dropout probability for all layers.
    peak_encoder : bool, optional
        Use positional encodings m/z values of each peak.
    dim_intensity: int or None, optional
        The number of features to use for encoding peak intensity.
        The remaining (``dim_model - dim_intensity``) are reserved for
        encoding the m/z value.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        dim_model: int = 128,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        activation: str = "gelu",
        dropout: float = 0,
        dim_intensity: int | None = None,
        *,
        norm_first: bool = True,
        peak_encoder: bool = True,
    ) -> None:
        """Initialize a SpectrumEncoder."""
        super().__init__()

        self.latent_spectrum = torch.nn.Parameter(torch.randn(1, 1, dim_model))

        if peak_encoder:
            self.peak_encoder = PeakEncoder(
                dim_model,
                dim_intensity=dim_intensity,
            )
        else:
            self.peak_encoder = torch.nn.Linear(2, dim_model)

        # The Transformer layers:
        layer = torch.nn.TransformerEncoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
        )

        self.transformer_encoder = torch.nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
        )

    def forward(self, spectra: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The forward pass.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra to embed. Axis 0 represents a mass spectrum, axis 1
            contains the peaks in the mass spectrum, and axis 2 is essentially
            a 2-tuple specifying the m/z-intensity pair for each peak. These
            should be zero-padded, such that all of the spectra in the batch
            are the same length.

        Returns
        -------
        latent : torch.Tensor of shape (n_spectra, n_peaks + 1, dim_model)
            The latent representations for the spectrum and each of its
            peaks.
        mem_mask : torch.Tensor
            The memory mask specifying which elements were padding in X.
        """
        zeros = ~spectra.sum(dim=2).bool()
        mask = [
            torch.zeros((spectra.shape[0], 1), dtype=torch.bool, device=zeros.device),
            zeros,
        ]
        mask = torch.cat(mask, dim=1)
        peaks = self.peak_encoder(spectra)

        # Add the spectrum representation to each input:
        latent_spectra = self.latent_spectrum.expand(peaks.shape[0], -1, -1)

        peaks = torch.cat([latent_spectra, peaks], dim=1)
        return self.transformer_encoder(peaks, src_key_padding_mask=mask), mask

    @property
    def device(self) -> torch.device:
        """The current device for the model."""
        return next(self.parameters()).device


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
        reverse: bool = True,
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

        self.max_charge = max_charge
        self.aa_encoder = nn.Embedding(
            self.alphabet.vocab_size,
            dim_model,
            padding_idx=self.alphabet.padding_idx,
        )

        precursor_dim = dim_model // 3
        self.mass_encoder = FloatEncoder(precursor_dim)
        self.charge_encoder = nn.Embedding(max_charge, precursor_dim)
        self.rt_encoder = FloatEncoder(precursor_dim)

        self.precursor_projection = nn.Linear(3 * precursor_dim, dim_model)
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
        """Generate amino acid predictions for all positions in the sequences.

        For each position in the sequence, predicts probabilities for the next amino acid,
        using only information from previous positions (via causal masking).

        Parameters
        ----------
        sequences : list of str or torch.Tensor
            The input peptide sequences. Can be either string sequences or token indices.
        precursors : torch.Tensor of size (batch_size, 4)
            The measured precursor mass (axis 0), charge (axis 1), m/z (axis 2), and rt_norm (axis 3) of each tandem mass spectrum
        memory : torch.Tensor of shape (batch_size, n_peaks, dim_model)
            The representations from a `TransformerEncoder`, such as a `SpectrumEncoder`.
        memory_key_padding_mask : torch.Tensor of shape (batch_size, n_peaks)
            The mask that indicates which elements of `memory` are padding.

        Returns
        -------
        scores : torch.Tensor of size (batch_size, len_sequence, n_amino_acids)
            The raw output for the final linear layer. These can be Softmax
            transformed to yield the probability of each amino acid for the prediction.
        tokens : torch.Tensor of size (batch_size, len_sequence)
            The input padded tokens.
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

        masses = self.mass_encoder(precursors[:, None, 0])  # Shape (batch_size, 1, precursor_dim)
        # all peptides have a charge of at least one, otherwise they are not observable with MS
        charges_int = torch.clamp(precursors[:, 1].int(), 1, self.max_charge)
        charges = self.charge_encoder(charges_int - 1).unsqueeze(1)  # Shape (batch_size, 1, precursor_dim)
        rt_times = self.rt_encoder(precursors[:, None, 3])  # Shape (batch_size, 1, precursor_dim)

        precursor_concat = torch.cat([masses, charges, rt_times], dim=2)  # Shape (batch_size, 1, 3*precursor_dim)
        precursors = self.precursor_projection(precursor_concat)  # Shape (batch_size, 1, dim_model)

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
