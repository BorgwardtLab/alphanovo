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
    """A Transformer-based encoder for tandem mass spectra.

    This module embeds a batch of variable-length spectra into a fixed-width
    latent representation suitable for cross-attending peptide decoders.

    Each input spectrum is provided as a padded list of peaks with m/z and
    intensity. A learned "spectrum token" is prepended to the peak embeddings
    so the encoder output length becomes (n_peaks + 1). A boolean key-padding
    mask is returned alongside the latents to indicate padding positions.

    Parameters
    ----------
    dim_model : int, optional
        Latent dimensionality D for peak and spectrum embeddings. Default: 128.
    n_head : int, optional
        Number of attention heads per encoder layer. `dim_model` must be
        divisible by `n_head`. Default: 8.
    dim_feedforward : int, optional
        Hidden size of the feed-forward layers in Transformer blocks. Default: 1024.
    n_layers : int, optional
        Number of TransformerEncoder layers. Default: 1.
    activation : str, optional
        Activation used by TransformerEncoder layers (e.g., "gelu", "relu"). Default: "gelu".
    norm_first : bool, optional
        If True, apply Pre-LN (normalization before sub-layers). Default: True.
    dropout : float, optional
        Dropout probability for Transformer layers. Default: 0.0.
    peak_encoder : bool, optional
        If True, use a `PeakEncoder` to embed m/z and intensity; otherwise, use
        a linear layer over the raw 2D inputs. Default: True.
    dim_intensity : int | None, optional
        When using `PeakEncoder`, number of channels reserved for intensity
        features; the remainder of `dim_model` is used for m/z encoding. If None,
        intensity is projected to `dim_model` and combined with m/z internally.

    Attributes
    ----------
    latent_spectrum : torch.nn.Parameter
        Learnable spectrum token of shape (1, 1, D) that is prepended to peak
        embeddings for every spectrum in the batch.
    peak_encoder : torch.nn.Module
        Module that maps raw peak pairs (m/z, intensity) to D-dimensional embeddings.
    transformer_encoder : torch.nn.TransformerEncoder
        Stack of TransformerEncoder layers operating over the sequence
        [spectrum_token, peak_1, ..., peak_P].

    Input
    -----
    spectra : torch.Tensor
        Shape (B, P, 2). Padded peaks per spectrum. Padding
        positions must be all-zeros across both channels (m/z and intensity).

    Output
    ------
    latent : torch.Tensor
        Shape (B, P+1, D). Encoder representations for the spectrum token (index 0)
        followed by each peak.
    mem_mask : torch.Tensor
        Shape (B, P+1), dtype=bool. True indicates positions that should be
        masked (ignored) by attention. The prepended spectrum token is always
        unmasked (False). Padded peak positions are True.

    Notes
    -----
    - Padding detection uses `zeros = ~spectra.sum(dim=2).bool()`. Ensure padded
      peaks have both m/z and intensity equal to 0.
    - The returned `mem_mask` is suitable for PyTorch's `src_key_padding_mask`
      (True = masked) in `nn.TransformerEncoder`.

    Example
    -------
    >>> B, P, D = 8, 150, 128
    >>> spectra = torch.zeros(B, P, 2).float()         # (B, P, 2)
    >>> encoder = SpectrumEncoder(dim_model=D, n_layers=2, n_head=8)
    >>> latent, mem_mask = encoder(spectra)
    >>> latent.shape, mem_mask.shape
    (torch.Size([8, 151, 128]), torch.Size([8, 151]))
    """

    main_input_name = "spectra"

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
