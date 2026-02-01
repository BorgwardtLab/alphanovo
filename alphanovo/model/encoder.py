"""Encoder module."""

import torch
from depthcharge.components.encoders import PeakEncoder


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
    use_context : bool, optional
        If True, accept optional context vectors for conditioning. Default: False.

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
    context : torch.Tensor, optional
        Shape (B, D). Projected context vectors to add to the spectrum token.
        Only used if use_context=True.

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
        use_context: bool = False,
        final_layer_norm: bool = False,
    ) -> None:
        """Initialize a SpectrumEncoder."""
        super().__init__()

        self.use_context = use_context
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

        # Final layer norm (used by BART and T5)
        # Reference: https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoder.html
        encoder_norm = torch.nn.LayerNorm(dim_model) if final_layer_norm else None

        self.transformer_encoder = torch.nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            norm=encoder_norm,
        )

    def forward(self, spectra: torch.Tensor, context: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The forward pass.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra to embed. Axis 0 represents a mass spectrum, axis 1
            contains the peaks in the mass spectrum, and axis 2 is essentially
            a 2-tuple specifying the m/z-intensity pair for each peak. These
            should be zero-padded, such that all of the spectra in the batch
            are the same length.
        context : torch.Tensor of shape (n_spectra, dim_model), optional
            Projected context vectors to add to the spectrum token. Only used
            if use_context=True was set during initialization.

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

        # Add context to the spectrum token if provided and enabled
        if self.use_context and context is not None:
            # context: (B, D) -> (B, 1, D)
            latent_spectra = latent_spectra + context.unsqueeze(1)

        peaks = torch.cat([latent_spectra, peaks], dim=1)
        return self.transformer_encoder(peaks, src_key_padding_mask=mask), mask

    @property
    def device(self) -> torch.device:
        """The current device for the model."""
        return next(self.parameters()).device
